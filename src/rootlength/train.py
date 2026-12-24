"""Train the U-Net on the ChronoRoot2 train split and keep the epoch with the best validation F1.

Every step draws random patches from the cropped training plates: half of them centred on a root pixel and some
on a root start, because roots cover only about 1% of a plate. Augmentation (random horizontal flip, gamma,
contrast and brightness) runs on the GPU. The loss is binary cross-entropy plus soft Dice for each of the four
masks. After every epoch the whole validation plates are predicted tile by tile, as in use.

    uv run rootlength-train --out models/root_shoot_unet.pt
"""

import argparse
import csv
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import data
from .model import CLASSES, RootShootUNet, save_model
from .plate import crop, plate_box
from .segment import masks_from_probabilities, predict_probabilities

MAX_SAMPLING_PX = 50_000   # per plate and class: pixel positions kept for drawing patch centres


def load_plate(sample):
    """Cropped plate (uint8), its four target masks packed into the bits of one uint8, and patch centres."""
    image = data.read_image(sample["image"])
    labels = data.read_labels(sample["labels"])
    box = plate_box(image)
    plate, plate_labels = crop(image, box), crop(labels, box)
    targets = data.targets_from_labels(plate_labels)
    packed = np.zeros(plate.shape, np.uint8)
    for bit, mask in enumerate(targets):
        packed |= mask.astype(np.uint8) << bit
    rng = np.random.default_rng(0)
    centres = {}
    for name, mask in (("root", targets[0]), ("start", targets[3])):
        idx = np.flatnonzero(mask)
        centres[name] = rng.choice(idx, MAX_SAMPLING_PX, replace=False) if len(idx) > MAX_SAMPLING_PX else idx
    return {"image": plate, "packed": packed, "centres": centres, "id": sample["id"]}


def load_plates(samples, workers=8):
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(load_plate, samples))


def draw_patches(plates, batch, patch, rng):
    """A batch of random patches: images (B, 1, P, P) and packed targets (B, P, P), both uint8."""
    images, packed = [], []
    for _ in range(batch):
        p = plates[rng.integers(len(plates))]
        h, w = p["image"].shape
        mode = rng.random()
        pool = p["centres"]["root"] if mode < 0.5 else p["centres"]["start"] if mode < 0.65 else None
        if pool is not None and len(pool):
            r, c = divmod(int(pool[rng.integers(len(pool))]), w)
            r += int(rng.integers(-patch // 4, patch // 4 + 1)) - patch // 2
            c += int(rng.integers(-patch // 4, patch // 4 + 1)) - patch // 2
        else:
            r, c = int(rng.integers(0, h - patch + 1)), int(rng.integers(0, w - patch + 1))
        r, c = int(np.clip(r, 0, h - patch)), int(np.clip(c, 0, w - patch))
        images.append(p["image"][r:r + patch, c:c + patch])
        packed.append(p["packed"][r:r + patch, c:c + patch])
    return torch.from_numpy(np.stack(images)).unsqueeze(1), torch.from_numpy(np.stack(packed))


def unpack(packed):
    """Packed uint8 targets (B, P, P) -> float masks (B, classes, P, P)."""
    bits = torch.arange(len(CLASSES), device=packed.device, dtype=torch.uint8).view(1, -1, 1, 1)
    return ((packed.unsqueeze(1) >> bits) & 1).float()


def augment(images, masks, generator):
    """Random horizontal flip, gamma, contrast and brightness per patch (images in [0, 1])."""
    n = images.shape[0]
    shape = (n, 1, 1, 1)
    flip = torch.rand(shape, device=images.device, generator=generator) < 0.5
    images = torch.where(flip, images.flip(-1), images)
    masks = torch.where(flip, masks.flip(-1), masks)
    gamma = torch.exp((torch.rand(shape, device=images.device, generator=generator) - 0.5) * 0.5)
    contrast = 0.8 + 0.4 * torch.rand(shape, device=images.device, generator=generator)
    brightness = (torch.rand(shape, device=images.device, generator=generator) - 0.5) * 0.16
    images = ((images.clamp(0, 1) ** gamma - 0.5) * contrast + 0.5 + brightness).clamp(0, 1)
    return images, masks


class BCEDiceLoss(nn.Module):
    """Binary cross-entropy plus soft Dice per mask (Dice rewards overlap with the rare foreground, like F1)."""

    def __init__(self, eps=1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.eps = eps

    def forward(self, logits, targets):
        logits = logits.float()
        probs = torch.sigmoid(logits)
        dims = (0, 2, 3)
        dice = (2 * (probs * targets).sum(dims) + self.eps) / (probs.sum(dims) + targets.sum(dims) + self.eps)
        return self.bce(logits, targets) + (1 - dice).mean()


def validate(model, plates, device):
    """Pixel F1 per mask over all validation plates (counts summed over the plates)."""
    model.eval()
    counts = np.zeros((len(CLASSES), 3))
    for p in plates:
        masks = masks_from_probabilities(predict_probabilities(model, p["image"], device, flip_tta=False))
        for k, name in enumerate(CLASSES):
            pred, true = masks[name], ((p["packed"] >> k) & 1).astype(bool)
            counts[k] += (np.count_nonzero(pred & true), np.count_nonzero(pred & ~true), np.count_nonzero(~pred & true))
    model.train()
    tp, fp, fn = counts.T
    return {name: float(2 * tp[k] / max(2 * tp[k] + fp[k] + fn[k], 1)) for k, name in enumerate(CLASSES)}


def main():
    parser = argparse.ArgumentParser(description="Train the root, main-root, shoot and start U-Net on ChronoRoot2.")
    parser.add_argument("--data", type=Path, default=data.DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=Path("models/root_shoot_unet.pt"))
    parser.add_argument("--encoder", default="resnet18")
    parser.add_argument("--encoder-weights", default="imagenet", help="weights the encoder starts from (none: random)")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--steps", type=int, default=300, help="batches per epoch")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--patch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-images", type=int, default=None, help="use only this many plates per split (a quick test)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    t0 = time.time()
    train_samples = data.find_samples(args.data, "train")[:args.max_images]
    val_samples = data.find_samples(args.data, "val")[:args.max_images]
    train, val = load_plates(train_samples), load_plates(val_samples)
    print(f"loaded {len(train)} training and {len(val)} validation plates in {time.time() - t0:.0f} s", flush=True)

    weights = None if args.encoder_weights.lower() == "none" else args.encoder_weights
    model = RootShootUNet(args.encoder, weights).to(device)
    loss_fn = BCEDiceLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.epochs * args.steps,
                                                    pct_start=0.1)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    history_file = args.out.with_name(args.out.stem + "_history.csv")
    history, best = [], -1.0
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        loss_sum = 0.0
        for step in range(1, args.steps + 1):
            images, packed = draw_patches(train, args.batch, args.patch, rng)
            x = images.to(device, non_blocking=True).float() / 255
            y = unpack(packed.to(device, non_blocking=True))
            x, y = augment(x, y, generator)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item()
            if epoch == 1 and step == 50:
                print(f"first 50 steps: {(time.time() - start) / 50:.2f} s per step on {device}", flush=True)
        f1 = validate(model, val, device)
        score = float(np.mean(list(f1.values())))
        row = {"epoch": epoch, "loss": round(loss_sum / args.steps, 5), **{f"val_{k}_f1": round(v, 4) for k, v in f1.items()},
               "val_mean_f1": round(score, 4), "seconds": round(time.time() - start)}
        history.append(row)
        with open(history_file, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        if score > best:
            best = score
            save_model(model, args.out, {"encoder": args.encoder}, epoch=epoch, val_f1=f1,
                       data=f"{data.REPO_ID}@{data.REVISION[:8]} {data.SUBSET}, train split",
                       train_plates=len(train), val_plates=len(val))
        print(f"epoch {epoch}: {row}{' (best)' if score == best else ''}", flush=True)
    print(f"best validation mean F1 {best:.4f}; model saved to {args.out}")


if __name__ == "__main__":
    main()
