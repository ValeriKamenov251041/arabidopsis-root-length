"""Measure the pipeline on held-out ChronoRoot2 plates: pixel F1 of the masks and primary root length error.

The true length of a primary root is measured on the expert's main-root label (class 1) with the same skeleton
and path code, from its top to its farthest point. Found roots are matched to true roots by where they start.

Four tracings are compared on every plate:
- model: the pipeline. It traces the predicted mask of all roots from the predicted start discs; the tip is the
  farthest point along the root;
- model_main_root_rule: the same, but at most 150 px of the path to the tip may run off the predicted main root
  (meant to keep a lateral root that outgrows the primary root from being taken for it);
- model_main_root_only: tracing only the predicted main-root mask;
- labels_all_roots: the pipeline's rule on the expert's mask of all roots, from the true start discs. This shows
  what the tracing rule alone gets wrong when it cannot tell a main root from a lateral one.

The two main-root variants did worse than the plain rule on the validation plates, so the pipeline does not use
them; they are reported for comparison.

    uv run rootlength-evaluate --split test
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from . import data
from .model import CLASSES, DEFAULT_MODEL, load_model
from .plate import crop, plate_box
from .roots import bridge_gaps, join_root_ends, measure_seedlings, skeleton_of, trace_primary_roots
from .segment import best_device, f1_score, masks_from_probabilities, predict_probabilities

MATCH_PX = 100      # a found root and a true root are the same plant if their starts are this close
MIN_LENGTH = 20     # px: shorter true main roots are not counted, and shorter found roots are not "extra"


def true_primary_roots(labels, min_length=MIN_LENGTH):
    """Start, tip and length of every labelled main root (class 1) in a label map."""
    main = labels == data.MAIN_ROOT
    grown = cv2.dilate(main.astype(np.uint8), np.ones((7, 7), np.uint8))
    n, pieces = cv2.connectedComponents(grown, connectivity=8)
    roots = []
    for i in range(1, n):
        skeleton, _ = bridge_gaps(skeleton_of(main & (pieces == i)))
        skeleton, _ = join_root_ends(skeleton)
        rows, cols = np.nonzero(skeleton)
        if not len(rows):
            continue
        k = np.argmin(rows)
        root = trace_primary_roots(skeleton, [(int(rows[k]), int(cols[k]))])[0]
        if root["length"] >= min_length:
            roots.append(root)
    return roots


def match(found, true, max_px=MATCH_PX):
    """Pairs (i, j) of found and true roots whose starts are within max_px, matched one to one."""
    found_ok = [i for i, f in enumerate(found) if f["start"] is not None]
    if not found_ok or not true:
        return []
    cost = np.array([[np.hypot(found[i]["start"][0] - t["start"][0], found[i]["start"][1] - t["start"][1])
                      for t in true] for i in found_ok])
    rows, cols = linear_sum_assignment(np.where(cost <= max_px, cost, 1e9))
    return [(found_ok[r], c) for r, c in zip(rows, cols) if cost[r, c] <= max_px]


def compare(found, true, min_length=MIN_LENGTH):
    """Per true root: its length and the found length (0 if missed); and the number of extra found roots."""
    pairs = {j: i for i, j in match(found, true)}
    rows = [{"true": t["length"], "found": found[pairs[j]]["length"] if j in pairs else 0.0, "matched": j in pairs}
            for j, t in enumerate(true)]
    extra = sum(1 for i, f in enumerate(found) if i not in pairs.values() and f["length"] >= min_length)
    return rows, extra


def length_summary(rows, extra):
    t = np.array([r["true"] for r in rows])
    f = np.array([r["found"] for r in rows])
    rel = np.abs(f - t) / t
    return {"true_roots": len(rows), "matched": int(sum(r["matched"] for r in rows)), "extra": int(extra),
            "mae_px": round(float(np.mean(np.abs(f - t))), 1),
            "median_rel_error": round(float(np.median(rel)), 4), "mean_rel_error": round(float(np.mean(rel)), 4),
            "within_10pct": round(float(np.mean(rel <= 0.10)), 4),
            "pearson_r": round(float(np.corrcoef(t, f)[0, 1]), 4) if len(rows) > 1 and f.std() > 0 else None}


def evaluate(model, samples, device, flip_tta=True):
    """Summary, one row per image (F1 per mask) and one row per true primary root and tracing."""
    image_rows, plant_rows = [], []
    totals = {}
    for s in samples:
        image = data.read_image(s["image"])
        labels = data.read_labels(s["labels"])
        box = plate_box(image)
        plate, plate_labels = crop(image, box), crop(labels, box)
        masks = masks_from_probabilities(predict_probabilities(model, plate, device, flip_tta=flip_tta))
        targets = dict(zip(CLASSES, data.targets_from_labels(plate_labels)))
        row = {"id": s["id"], **{f"{name}_f1": round(f1_score(masks[name], targets[name]), 4) for name in CLASSES}}
        row["root_px_outside_crop"] = int(np.isin(labels, data.ROOT_CLASSES).sum() - targets["root"].sum())
        image_rows.append(row)
        true = true_primary_roots(plate_labels)
        tracings = {"model": (masks["root"], masks["start"], None),
                    "model_main_root_rule": (masks["root"], masks["start"], masks["main_root"]),
                    "model_main_root_only": (masks["main_root"], masks["start"], None),
                    "labels_all_roots": (targets["root"], targets["start"], None)}
        for source, (roots, starts, main) in tracings.items():
            found, _ = measure_seedlings(roots, starts, main)
            rows, extra = compare(found, true)
            done = totals.setdefault(source, ([], [0]))
            done[0].extend(rows)
            done[1][0] += extra
            plant_rows += [{"id": s["id"], "source": source, **r} for r in rows]
        print(f"{s['id']}: root F1 {row['root_f1']:.3f}, main root F1 {row['main_root_f1']:.3f}, "
              f"{len(true)} primary roots", flush=True)
    summary = {"images": len(samples)}
    for name in CLASSES:
        summary[f"mean_{name}_f1"] = round(float(np.mean([r[f"{name}_f1"] for r in image_rows])), 4)
    for source, (rows, extra) in totals.items():
        summary[f"length_{source}"] = length_summary(rows, extra[0]) if rows else None
    return summary, image_rows, plant_rows


def plot_lengths(plant_rows, path, sources=("model", "labels_all_roots")):
    """Found against true primary root length, one panel per tracing."""
    import os

    os.environ["MPLBACKEND"] = "Agg"  # files only; a notebook's inline backend in the environment would fail here
    import matplotlib.pyplot as plt

    titles = {"model": "Pipeline", "model_main_root_rule": "With the main-root rule",
              "model_main_root_only": "Main-root mask only", "labels_all_roots": "Expert masks, same rule"}
    fig, axes = plt.subplots(1, len(sources), figsize=(5.2 * len(sources), 5), sharex=True, sharey=True)
    top = max(max(r["true"], r["found"]) for r in plant_rows) * 1.05
    for ax, source in zip(np.atleast_1d(axes), sources):
        rows = [r for r in plant_rows if r["source"] == source]
        t = np.array([r["true"] for r in rows])
        f = np.array([r["found"] for r in rows])
        within = np.abs(f - t) <= 0.1 * t
        ax.plot([0, top], [0, top], color="0.6", lw=1)
        ax.fill_between([0, top], [0, 0.9 * top], [0, 1.1 * top], color="0.9", lw=0)
        ax.scatter(t[within], f[within], s=14, color="#2a6fb0", label=f"within 10% ({within.mean():.0%})")
        ax.scatter(t[~within], f[~within], s=14, color="#c0392b", label="off by more than 10%")
        ax.set(title=titles[source], xlabel="true primary root length (px)", xlim=(0, top), ylim=(0, top))
        ax.set_aspect("equal")
        ax.legend(loc="upper left", frameon=False)
    np.atleast_1d(axes)[0].set_ylabel("measured length (px)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Evaluate the pipeline on held-out ChronoRoot2 plates.")
    parser.add_argument("--data", type=Path, default=data.DEFAULT_DATA_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--out", type=Path, default=Path("outputs/evaluation"))
    parser.add_argument("--no-tta", action="store_true", help="skip the mirrored second prediction (faster)")
    args = parser.parse_args()
    device = best_device()
    model, _ = load_model(args.model, device)
    samples = data.find_samples(args.data, args.split)
    summary, image_rows, plant_rows = evaluate(model, samples, device, flip_tta=not args.no_tta)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / f"{args.split}_images.csv", image_rows)
    write_csv(args.out / f"{args.split}_plants.csv", plant_rows)
    (args.out / f"{args.split}_summary.json").write_text(json.dumps(summary, indent=2))
    plot_lengths(plant_rows, args.out / f"{args.split}_lengths.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
