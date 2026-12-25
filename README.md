<div align="center">

# Arabidopsis Root Length

**Measures the primary root of every seedling on an infrared plate photo, with a U-Net and graph-based root tracing.**

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.16](https://img.shields.io/badge/PyTorch-2.16-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)
[![Data: ChronoRoot2, CC0](https://img.shields.io/badge/data-ChronoRoot2%20%C2%B7%20CC0-6c757d)](https://huggingface.co/datasets/ngaggion/ChronoRoot2)

[Quick start](#quick-start) · [Results](#results) · [How it works](#how-it-works) · [Training](#training) · [Dataset](#dataset-and-citation)

<img src="docs/example_result.jpg" alt="Traced primary roots on a held-out test plate" width="600">

<sub>A held-out test plate. Red: the traced primary root, from its start (cyan) to its tip (magenta). Yellow: the root
mask. Green: the shoot mask.<br>Measured: 1124, 1160, 1679 and 1513 px. Expert labels: 1193, 1228, 1673 and 1543 px.</sub>

</div>

## Key results

On 55 held-out test plates (212 primary roots) from three experiments that were not used for training or model
selection:

| Within 10% of the expert length | Median length error | Primary roots found | F1, root / shoot | Time per photo (laptop CPU) |
|:---:|:---:|:---:|:---:|:---:|
| **84.4%** | **1.5%** | **198 / 212** | **0.69 / 0.85** | **≈ 25 s** |

## Overview

Plant scientists measure primary root length to compare how seedlings grow under different conditions. Doing that by
hand across hundreds of plate photos is slow work. This project does it from one photo: it finds the plate, segments
the roots and shoots, decides where each seedling's primary root starts, and traces the root to its tip.

**Highlights**

- **Full-resolution segmentation.** The roots are only 3–6 px wide on an 8-megapixel photo, so the image is never
  scaled down. The U-Net, with a pretrained ResNet-18 encoder, runs on overlapping tiles. Its output is averaged with
  its output on the mirrored image.
- **Graph-based tracing.** The root mask becomes a skeleton and then a pixel graph. A multi-source Dijkstra search
  from all the seedlings at once keeps roots that cross apart.
- **Careful evaluation.** The data is split by experiment, the tracing rule was chosen on validation, and the test
  split was run once. On the expert masks, the same tracing gets 99.5% of the roots within 10%, so the remaining error
  comes from the segmentation.
- **Reproducible.** The project has a uv lockfile, a pinned dataset revision, command-line tools for download,
  training, evaluation and the demo, and pytest tests.

**Tech stack:** Python · PyTorch · segmentation_models_pytorch · OpenCV · scikit-image · SciPy · uv · pytest

**Background.** I first built this pipeline in a second-year project of the Applied Data Science and AI programme at
Breda University of Applied Sciences, for a plant-phenotyping research client. The client's images cannot be shared,
so for this repository I rewrote the vision part and trained it from scratch on a public dataset of the same kind:
Arabidopsis seedlings on vertical plates, photographed from the front.

## Quick start

You need [uv](https://docs.astral.sh/uv/). The trained model (29 MB) and an example plate are in the repository, so
the demo needs no data download.

```bash
git clone https://github.com/ValeriKamenov251041/arabidopsis-root-length.git
cd arabidopsis-root-length
uv sync
uv run rootlength-demo
```

The demo writes an annotated picture and a CSV with one row per seedling to `outputs/demo/`. Each row has the start,
the tip and the length in pixels, in image coordinates. To measure your own plates, pass the images:

```bash
uv run rootlength-demo plate1.png plate2.png
uv run rootlength-demo --no-tta plate1.png     # twice as fast: skips the mirrored second pass
```

The model expects ChronoRoot-like images: single-channel infrared photos of a vertical plate at about the same
scale. On Windows, `uv sync` installs the CPU build of PyTorch. On Linux it installs the CUDA build.

## Results

Validation and test results. A missed root counts as 0 px, an error of 100%, in every number.

| Metric | Validation (42 plates) | Test (55 plates) |
|---|:---:|:---:|
| Primary roots found | 151 / 159 | 198 / 212 |
| Within 10% of the true length | 88.7% | 84.4% |
| Median relative error | 1.3% | 1.5% |
| Mean absolute error | 75 px | 122 px |
| Pearson *r*, measured against true length | 0.89 | 0.82 |
| Extra seedlings (no true root nearby) | 18 | 29 |
| F1: root / main root / shoot / start disc | 0.80 / 0.79 / 0.88 / 0.70 | 0.69 / 0.71 / 0.85 / 0.58 |

To reproduce the table:

```bash
uv run rootlength-download                  # about 1.5 GB into data/
uv run rootlength-evaluate --split test     # or --split val
```

<p align="center">
  <img src="docs/test_lengths.png" alt="Measured against true primary root length on the test split" width="820">
</p>

The left panel shows the pipeline. The dots on the x axis are the 14 roots it missed. The right panel shows the same
tracing run on the expert masks. The test experiments are segmented less well than the validation ones (root F1 0.69
against 0.80), and the length numbers follow.

**How the evaluation works.** The true length is the length of the expert main-root label, traced with the same
rule. Found and true roots are paired by their start points, with Hungarian matching at most 100 px apart. True roots
shorter than 20 px are left out.

### Ablation: using the main-root mask

Sometimes a lateral root grows longer than the primary root, and then the farthest point lies on the lateral. To
prevent that, I tried two rules that use the predicted main-root mask:

| Tracing rule | Validation, within 10% | Test, within 10% |
|---|:---:|:---:|
| All roots, farthest point **(used)** | **88.7%** | 84.4% |
| At most 150 px of the path off the predicted main root | 86.8% | 82.6% |
| Predicted main-root mask only | 82.4% | 86.3% |

Neither rule beat the plain rule on validation, so the pipeline does not use them. On test, the main-root-only rule
scores higher, but I kept the choice made on validation: changing it after seeing the test numbers would make the
test split a second validation split.

## How it works

```mermaid
flowchart LR
    A["Plate photo<br/>3280 × 2464, infrared"] --> B["Plate crop<br/>Otsu + morphology"]
    B --> C["U-Net, tiled<br/>4 masks"]
    C --> D["Start discs<br/>one per seedling"]
    C --> E["Root skeleton<br/>gaps bridged"]
    D --> F["Multi-source Dijkstra<br/>start to tip"]
    E --> F
    F --> G["Length per seedling<br/>CSV + picture"]
```

1. **Plate.** The plate is cropped from the photo with a blurred Otsu threshold, a morphological opening and the
   largest bright region, plus a margin.
2. **Segmentation.** The U-Net predicts four masks at full resolution: all roots, the main root, the shoot, and a
   start disc at the top of each primary root. The plate is cut into 768 px tiles, and only the 512 px centre of each
   tile is kept, so every pixel is predicted with context around it.
3. **Starts.** Each start disc is one seedling. The root starts on the largest piece of root skeleton within reach of
   the disc, at the pixel nearest the disc centre. A long root piece in the upper part of the plate with no disc near
   it also counts as a seedling, so a missed disc does not lose the plant.
4. **Tracing.** Gaps of up to 80 px in the skeleton are bridged, and loose root ends that point at each other are
   joined. The skeleton becomes a pixel graph, with extra edges over short gaps at three times the cost. A
   multi-source Dijkstra search gives every root pixel to the seedling that reaches it first. The tip is the
   seedling's farthest pixel that is not above its start, and the length is the length of the shortest path to it.

**Why start discs.** The first version found the seedlings from a seed and hypocotyl mask. On older plates the leaves
cover the hypocotyl, so that mask missed seedlings. The start disc is a 24 px disc drawn on the top of each labelled
main root, so it is defined in the same way on young and old plates.

## Training

```bash
uv run rootlength-train     # needs a CUDA GPU
```

| Setting | Value |
|---|---|
| Model | U-Net, ResNet-18 encoder pretrained on ImageNet, 4 output masks (segmentation_models_pytorch) |
| Input | random 512 × 512 patches at full resolution: 50% centred on a root pixel, 15% on a start disc, 35% anywhere |
| Augmentation | horizontal flip, gamma, contrast and brightness, on the GPU |
| Loss | binary cross-entropy + soft Dice, per mask |
| Optimiser | AdamW, learning rate 1e-3, weight decay 1e-4, one-cycle schedule, bfloat16 mixed precision |
| Schedule | 40 epochs × 300 steps × batch 8 |
| Model selection | best mean validation F1 (epoch 35) |
| Hardware and time | a 12 GB share of an NVIDIA RTX A6000, 23 min |

The trained model is `models/root_shoot_unet.pt` (float16, 29 MB). Its training curve is
`models/root_shoot_unet_history.csv`.

## Dataset and citation

[ChronoRoot2](https://huggingface.co/datasets/ngaggion/ChronoRoot2), subset `ArabidopsisDataset/Roots` at revision
`0ced86fdf8f41169143bf4893f84308568408af5`, released under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). It has 520 plates of 3280 × 2464 infrared images,
with expert masks of six classes: main root, lateral root, seed, hypocotyl, leaves and petiole.

| Split | Experiments | Plates |
|---|---|:---:|
| Train | all others | 423 |
| Validation | `rpi15_2020-05-24_10-21`, `rpi9_2020-08-06_14-02` | 42 |
| Test | `rpi_a`, `rpi_b`, `rpi_c` (the dataset's former test folders) | 55 |

No image occurs in two splits. The example plate in `examples/` is `rpi_b/1/2019-11-22_08-15-01_1`.

```bibtex
@article{gaggion2025chronoroot,
  title   = {ChronoRoot 2.0: An Open AI-Powered Platform for 2D Temporal Plant Phenotyping},
  author  = {Gaggion, Nicol{\'a}s and Bonazzola, Rodrigo and Legascue, Mar{\'i}a Florencia and others},
  journal = {arXiv preprint arXiv:2504.14736},
  year    = {2025}
}
```

## Project structure

```
src/rootlength/
├── data.py        download, splits, expert labels turned into the four training masks
├── plate.py       plate detection and crop
├── model.py       U-Net with four output masks; save and load
├── segment.py     tiled full-resolution prediction
├── roots.py       skeleton, gap bridging and shortest-path tracing
├── train.py       training
├── evaluate.py    segmentation F1 and root-length errors on a split
└── demo.py        measures the roots on your own images
models/            trained model and training curve
examples/          one test plate from ChronoRoot2
tests/             pytest tests (run with: uv run pytest)
docs/              pictures in this README
```

## Robot inoculation (same project)

In the second half of the project, the root tips went to a digital twin of an Opentrons OT-2 liquid-handling robot,
which put a droplet on each tip. I wrote a PID controller and trained a reinforcement learning controller (PPO,
Stable-Baselines3) for it.

| Metric | PID | RL (PPO) |
|---|:---:|:---:|
| Root tips within 1 mm, 50 tips on 10 plates | 50 / 50 | 50 / 50 |
| Mean drop error | 0.30 mm | 0.25 mm |
| 90th-percentile position error, 200 random goals | 0.003 mm | 0.41 mm |

<p align="center">
  <img src="docs/robot_pid_inoculation.gif" alt="PID controller inoculating root tips in the simulator" width="49%">
  <img src="docs/robot_rl_inoculation.gif" alt="RL controller inoculating root tips in the simulator" width="49%">
</p>

The controller code is not in this repository, because it depends on the course's simulator package and templates.

## Data and model provenance

The client's data and the models trained on it are intentionally not included: no plate images, masks,
measurements, sample names or client-trained weights, in the files or in the git history. The two robot GIFs are the
only exception: they show a plate photo as it appears in the course's robot simulator. The repository contains no
code from the course materials. The code is my own: parts of it come from my own work in the project, rewritten for
this repository. The model was trained only on ChronoRoot2.

## Acknowledgements

- The ChronoRoot2 authors, for releasing their annotated plates under CC0.
- [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch), for the U-Net and the
  pretrained encoders.

## License

The code and the trained model are released under the [MIT License](LICENSE). The example image is from ChronoRoot2
(CC0).

<div align="center"><sub>Valeri Kamenov · <a href="https://github.com/ValeriKamenov251041">GitHub</a></sub></div>
