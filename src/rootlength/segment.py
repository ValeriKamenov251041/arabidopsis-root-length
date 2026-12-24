"""Root and shoot masks of a whole plate, predicted tile by tile."""

import cv2
import numpy as np
import torch

from .model import CLASSES
from .plate import crop, plate_box


def best_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def predict_probabilities(model, image, device, step=512, margin=128, batch_size=4, flip_tta=True):
    """Probability per class and pixel, shape (classes, H, W), for a grey uint8 image of any size.

    The image is cut into blocks of `step` px. Each block is predicted from a larger tile with `margin` px of
    context on every side, and only the block in its centre is kept, so no prediction comes from a tile edge.
    With flip_tta the mirrored tile is predicted too and the two are averaged.
    """
    tile = step + 2 * margin
    h, w = image.shape
    padded = np.pad(image, ((margin, margin + (-h % step)), (margin, margin + (-w % step))))
    blocks = [(r, c) for r in range(0, h, step) for c in range(0, w, step)]
    out = None
    use_amp = device.type == "cuda"
    for i in range(0, len(blocks), batch_size):
        batch = blocks[i:i + batch_size]
        x = torch.from_numpy(np.stack([padded[r:r + tile, c:c + tile] for r, c in batch]))
        x = x.unsqueeze(1).float().div(255).to(device)
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            p = torch.sigmoid(model(x).float())
            if flip_tta:
                p = (p + torch.sigmoid(model(x.flip(-1)).float()).flip(-1)) / 2
        p = p[:, :, margin:margin + step, margin:margin + step].float().cpu().numpy()
        if out is None:
            out = np.zeros((p.shape[1], h + step, w + step), np.float32)
        for (r, c), block in zip(batch, p):
            out[:, r:r + step, c:c + step] = block
    return out[:, :h, :w]


def remove_small_blobs(mask, min_size):
    """Remove connected regions (8-connectivity) smaller than min_size px."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_size
    keep[0] = False
    return keep[labels]


MIN_BLOB = {"root": 50, "main_root": 50, "shoot": 100, "start": 30}  # px: smaller regions are noise


def masks_from_probabilities(prob, threshold=0.5):
    """Boolean mask per output channel (dict by class name), small specks removed."""
    return {name: remove_small_blobs(p >= threshold, MIN_BLOB[name]) for name, p in zip(CLASSES, prob)}


def segment_plate(model, image, device, threshold=0.5, flip_tta=True):
    """Find the plate, crop it and predict its masks. Returns the crop box, the cropped image and the masks."""
    box = plate_box(image)
    plate = crop(image, box)
    prob = predict_probabilities(model, plate, device, flip_tta=flip_tta)
    return box, plate, masks_from_probabilities(prob, threshold)


def f1_score(predicted, actual):
    """Pixel F1 (Dice) of two boolean masks."""
    tp = np.count_nonzero(predicted & actual)
    fp = np.count_nonzero(predicted & ~actual)
    fn = np.count_nonzero(~predicted & actual)
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0
