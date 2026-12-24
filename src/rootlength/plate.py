"""Find the agar plate in a raw image and crop to it.

The plate is the large bright region; the camera box around it is dark. A blur, an Otsu threshold and a
morphological opening separate the two, and the bounding box of the largest bright region is the plate.
"""

import cv2
import numpy as np


def plate_box(image, margin=64, blur_sigma=5, open_size=25):
    """Bounding box (x, y, w, h) of the plate in a grey uint8 image, grown by `margin` px on every side.

    The margin keeps roots that grow down to the plate's dark bottom rim, just outside the bright region.
    """
    blurred = cv2.GaussianBlur(image, (0, 0), blur_sigma)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    if n_labels < 2:
        raise ValueError("no bright plate found in the image")
    plate = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = (int(stats[plate, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP,
                                                   cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
    height, width = image.shape
    x0, y0 = max(x - margin, 0), max(y - margin, 0)
    x1, y1 = min(x + w + margin, width), min(y + h + margin, height)
    return x0, y0, x1 - x0, y1 - y0


def crop(array, box):
    """Crop an image or mask (H, W, ...) to the box (x, y, w, h)."""
    x, y, w, h = box
    return array[y:y + h, x:x + w]
