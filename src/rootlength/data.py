"""ChronoRoot2 data: download, the train/validation/test split, and reading an image with its labels.

ChronoRoot2 (Gaggion et al., 2025) is a public CC0 dataset of infrared photos of Arabidopsis seedlings growing
on vertical agar plates, with expert labels for six classes. Only the `ArabidopsisDataset/Roots` part is used.
"""

import hashlib
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np

REPO_ID = "ngaggion/ChronoRoot2"
REVISION = "0ced86fdf8f41169143bf4893f84308568408af5"  # the dataset version the model was trained on (Nov 2026)
SUBSET = "ArabidopsisDataset/Roots"
DEFAULT_DATA_DIR = Path("data")

# ChronoRoot2 label values: 1 main root, 2 lateral root, 3 seed, 4 hypocotyl, 5 leaves, 6 petiole.
MAIN_ROOT = 1
ROOT_CLASSES = (1, 2)
SHOOT_CLASSES = (3, 4, 5, 6)  # "shoot" here means every part of the seedling that is not root
START_RADIUS = 24             # px: the "start" target is a disc of this radius on the top of every main root
MIN_MAIN_ROOT_AREA = 40       # px: smaller pieces of main-root label get no start disc

# The same plate is photographed many times while it grows, so the split is by experiment folder: no plate
# is in two splits. The test folders are the dataset's former test split (renamed rpi_a, rpi_b and rpi_c).
TEST_EXPERIMENTS = ("rpi_a", "rpi_b", "rpi_c")
VAL_EXPERIMENTS = ("rpi15_2020-05-24_10-21", "rpi9_2020-08-06_14-02")


def download(data_dir=DEFAULT_DATA_DIR):
    """Download ArabidopsisDataset/Roots (about 1.5 GB, no login needed) and return the folder it is in."""
    from huggingface_hub import snapshot_download

    local = Path(data_dir) / "ChronoRoot2"
    snapshot_download(repo_id=REPO_ID, repo_type="dataset", revision=REVISION,
                      allow_patterns=[f"{SUBSET}/**"], local_dir=local)
    return local / SUBSET


def roots_dir(data_dir=DEFAULT_DATA_DIR):
    return Path(data_dir) / "ChronoRoot2" / SUBSET


def split_of(experiment):
    if experiment in TEST_EXPERIMENTS:
        return "test"
    if experiment in VAL_EXPERIMENTS:
        return "val"
    return "train"


def find_samples(data_dir=DEFAULT_DATA_DIR, split=None):
    """Every image with a label file, as dicts with image, labels, experiment, split and a readable id."""
    base = roots_dir(data_dir)
    if not base.exists():
        raise FileNotFoundError(f"{base} not found: run `uv run rootlength-download` first")
    samples = []
    for image in sorted(base.rglob("*.png")):
        labels = image.with_suffix("").with_suffix(".nii.gz")
        if not labels.exists():
            continue
        parts = image.relative_to(base).with_suffix("").parts
        sample = {"image": image, "labels": labels, "experiment": parts[0], "split": split_of(parts[0]),
                  "id": "/".join(parts)}
        if split is None or sample["split"] == split:
            samples.append(sample)
    return samples


def read_image(path):
    """Grey image as uint8 (H, W)."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image


def read_labels(path):
    """Label map as uint8 (H, W), in the orientation of the image.

    The NIfTI files store the array transposed (width first). Some files have a flipped affine, but the
    array itself lines up with the image after a plain transpose in every file checked.
    """
    labels = np.squeeze(np.asarray(nib.load(str(path)).dataobj))
    return labels.T.astype(np.uint8)


def main_root_tops(labels, min_area=MIN_MAIN_ROOT_AREA):
    """(row, col) of the highest pixel of every labelled main root (pieces closer than 3 px count as one)."""
    main = (labels == MAIN_ROOT).astype(np.uint8)
    n, pieces, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(main, np.ones((7, 7), np.uint8)))
    tops = []
    for i in range(1, n):
        rows, cols = np.nonzero((pieces == i) & (main > 0))
        if len(rows) >= min_area:
            k = np.argmin(rows)
            tops.append((int(rows[k]), int(cols[k])))
    return tops


def targets_from_labels(labels, radius=START_RADIUS):
    """The model's four target masks from a ChronoRoot2 label map: root, main root, shoot and start.

    The labels have no class for where a primary root begins, and the hypocotyl above it is often hidden under
    the leaves. So the start target is drawn: a disc on the top of every labelled main root.
    """
    start = np.zeros(labels.shape, np.uint8)
    for r, c in main_root_tops(labels):
        cv2.circle(start, (c, r), radius, 1, -1)
    return np.isin(labels, ROOT_CLASSES), labels == MAIN_ROOT, np.isin(labels, SHOOT_CLASSES), start.astype(bool)


def file_hash(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def main():
    """`uv run rootlength-download`: get the data and check the split."""
    import argparse
    from collections import Counter, defaultdict

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    print(f"downloading {REPO_ID} ({SUBSET}) at revision {REVISION[:8]} into {args.data}")
    download(args.data)
    samples = find_samples(args.data)
    print("images per split:", dict(Counter(s["split"] for s in samples)))
    splits_of_hash = defaultdict(set)
    for s in samples:
        splits_of_hash[file_hash(s["image"])].add(s["split"])
    shared = sum(len(v) > 1 for v in splits_of_hash.values())
    duplicates = len(samples) - len(splits_of_hash)
    print(f"identical image files: {duplicates}, of which in more than one split: {shared}")


if __name__ == "__main__":
    main()
