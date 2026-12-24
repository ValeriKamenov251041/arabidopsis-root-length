"""Measure the primary roots on plate images and draw the result.

    uv run rootlength-demo                      # the example plate in examples/
    uv run rootlength-demo my_plate.png         # your own infrared plate photos (ChronoRoot-like)

For every image it writes a picture with the traced primary roots and a CSV with one row per seedling to
outputs/demo/, and prints the lengths.
"""

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from .data import read_image
from .model import DEFAULT_MODEL, load_model
from .roots import measure_seedlings
from .segment import best_device, segment_plate

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
COLOURS = {"root": (60, 200, 255), "shoot": (90, 200, 90)}   # BGR tints of the masks
PATH_COLOUR, START_COLOUR, TIP_COLOUR = (40, 40, 230), (255, 220, 0), (230, 0, 230)


def draw(plate, masks, seedlings, width=1400):
    """The cropped plate with the root and shoot masks tinted and every primary root drawn and numbered."""
    vis = cv2.cvtColor(plate, cv2.COLOR_GRAY2BGR).astype(np.float32)
    for name, colour in COLOURS.items():
        m = masks[name]
        vis[m] = 0.45 * vis[m] + 0.55 * np.array(colour, np.float32)
    vis = vis.astype(np.uint8)
    scale = width / plate.shape[1]
    thick = max(2, round(2 / scale))
    for k, s in enumerate(seedlings, 1):
        if s["start"] is None or not len(s["path"]):
            continue
        pts = s["path"][:, ::-1].reshape(-1, 1, 2).astype(np.int32)
        cv2.polylines(vis, [pts], False, PATH_COLOUR, thick, cv2.LINE_AA)
        cv2.circle(vis, s["start"][::-1], 4 * thick, START_COLOUR, -1, cv2.LINE_AA)
        cv2.circle(vis, s["tip"][::-1], 4 * thick, TIP_COLOUR, -1, cv2.LINE_AA)
        label = f"{k}: {s['length']:.0f} px"
        org = (s["start"][1] + 6 * thick, s["start"][0] + 30 * thick)
        cv2.putText(vis, label, org, cv2.FONT_HERSHEY_SIMPLEX, 1.1 * thick / 2, (0, 0, 0), 3 * thick, cv2.LINE_AA)
        cv2.putText(vis, label, org, cv2.FONT_HERSHEY_SIMPLEX, 1.1 * thick / 2, (255, 255, 255), thick, cv2.LINE_AA)
    return cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def run(image_path, model, device, out_dir, flip_tta=True):
    image = read_image(image_path)
    box, plate, masks = segment_plate(model, image, device, flip_tta=flip_tta)
    seedlings, _ = measure_seedlings(masks["root"], masks["start"], masks["main_root"])
    x0, y0 = box[0], box[1]
    rows = []
    for k, s in enumerate(seedlings, 1):
        start, tip = s["start"], s["tip"]
        rows.append({"image": image_path.name, "seedling": k,
                     "start_x": start[1] + x0 if start else "", "start_y": start[0] + y0 if start else "",
                     "tip_x": tip[1] + x0 if tip else "", "tip_y": tip[0] + y0 if tip else "",
                     "primary_root_length_px": round(s["length"], 1)})
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"{image_path.stem}_roots.jpg"), draw(plate, masks, seedlings),
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    with open(out_dir / f"{image_path.stem}_roots.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "seedling", "start_x", "start_y", "tip_x", "tip_y",
                                               "primary_root_length_px"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Measure primary root lengths on plate images.")
    parser.add_argument("images", nargs="*", type=Path, help="plate images (default: the examples/ folder)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=Path("outputs/demo"))
    parser.add_argument("--no-tta", action="store_true", help="skip the mirrored second prediction (twice as fast)")
    args = parser.parse_args()
    images = args.images or sorted(EXAMPLES.glob("*.png"))
    if not images:
        parser.error("no images given and none found in examples/")
    device = best_device()
    model, info = load_model(args.model, device)
    print(f"model: {args.model.name}, trained on {info.get('data', '?')}; running on {device}")
    for path in images:
        t0 = time.time()
        rows = run(path, model, device, args.out, flip_tta=not args.no_tta)
        print(f"\n{path.name} ({time.time() - t0:.0f} s): {len(rows)} seedlings")
        for r in rows:
            print(f"  seedling {r['seedling']}: primary root {r['primary_root_length_px']:.0f} px")
    print(f"\npictures and CSV files in {args.out}/")


if __name__ == "__main__":
    main()
