# Arabidopsis primary root length from plate photos

This pipeline finds every seedling on an infrared photo of a growth plate and measures the length of its primary root.
It runs a U-Net that segments the roots, the shoots and the point where each root starts, and then traces each primary
root from that point to its tip along the skeleton of the root mask. The model is trained only on public data:
[ChronoRoot2](https://huggingface.co/datasets/ngaggion/ChronoRoot2) (CC0).

![Measured primary roots on a test plate](docs/example_result.jpg)

*A plate from the test split, which the model never saw during training or model selection. Red is the traced primary
root, running from the start point (cyan) to the tip (magenta); yellow is the root mask and green the shoot mask. The
four roots measure 1124, 1160, 1679 and 1513 px. Traced on the expert labels, they are 1193, 1228, 1673 and 1543 px.*

**Results on 55 held-out test plates (212 primary roots):**

- 84% of the primary roots measured within 10% of the expert length; the median error is 1.5%
- 93% of the primary roots found (198 of 212)
- Segmentation F1: 0.69 for the roots, 0.85 for the shoots
- About 25 s per 3280 x 2464 photo on a laptop CPU, and a few seconds on a GPU

**Skills shown:** image processing (OpenCV, scikit-image), segmentation with a pretrained U-Net (PyTorch,
segmentation_models_pytorch), tiled full-resolution inference, graph algorithms for root tracing (multi-source
Dijkstra, Hungarian matching), evaluation with splits by experiment, GPU training on a remote server, and a Python
package with uv, command-line tools and pytest.

## Background

I first built this pipeline in a second-year project of the Applied Data Science and AI programme at Breda University
of Applied Sciences. The project was for a plant-phenotyping research client. The task was to find the primary root
of each seedling on a plate photo, measure it, and then send a liquid-handling robot to the root tips. The client's
images cannot be shared, so for this repository I rewrote the vision part and trained it from scratch on a public
dataset with the same kind of task: Arabidopsis seedlings growing on vertical plates, photographed from the front.

## Run it

You need [uv](https://docs.astral.sh/uv/). The trained model (29 MB) and an example plate are in the repository, so
the demo needs no data download.

```bash
git clone https://github.com/ValeriKamenov251041/arabidopsis-root-length-pipeline.git
cd arabidopsis-root-length-pipeline
uv sync
uv run rootlength-demo
```

The demo writes a picture like the one above and a CSV with one row per seedling (start, tip and length in pixels,
in image coordinates) to `outputs/demo/`. To measure your own plates, add the images to the command:
`uv run rootlength-demo plate1.png plate2.png`. The `--no-tta` option skips the mirrored second prediction and
makes it twice as fast. The model expects ChronoRoot-like images: single-channel infrared photos of a vertical plate
at about the same scale.

The other commands:

| What | Command |
|---|---|
| Download ChronoRoot2 `ArabidopsisDataset/Roots` (about 1.5 GB) into `data/` and check the splits | `uv run rootlength-download` |
| Evaluate the model on a split (`train`, `val` or `test`) and write the CSVs, the summary and the plot to `outputs/evaluation/` | `uv run rootlength-evaluate --split test` |
| Train the model again (needs a CUDA GPU; took 23 min on a 12 GB share of an RTX A6000) | `uv run rootlength-train` |
| Tests of the tracing, the plate crop and the tiled prediction | `uv run pytest` |

On Windows, `uv sync` installs the CPU build of PyTorch, and the demo runs on the CPU. On Linux it installs the CUDA
build.

## How it works

1. **Plate.** The plate is cropped from the photo with a blurred Otsu threshold, a morphological opening and the
   largest bright region, plus a margin.
2. **Segmentation.** A U-Net with an ImageNet-pretrained ResNet-18 encoder predicts four masks at full resolution:
   all roots, the main root, the shoot, and a start disc at the top of each primary root. Roots are only 3 to 6 px
   wide, so the image is not scaled down. Instead, the plate is cut into 768 px tiles, and only the 512 px centre of
   each tile is kept, so that every pixel is predicted with context around it. The prediction is averaged with the
   prediction on the mirrored image.
3. **Starts.** Each start disc is one seedling. The root starts on the largest piece of root skeleton within reach of
   the disc, at the pixel nearest the disc centre. A long root piece in the upper part of the plate with no disc near
   it also counts as a seedling, so that a missed disc does not lose the plant.
4. **Tracing.** The root mask is skeletonised. Gaps of up to 80 px are bridged, and loose root ends that point at
   each other are joined. The skeleton becomes a pixel graph, with extra edges over short gaps at three times the
   cost. A multi-source Dijkstra search from all starts at once gives every root pixel to the seedling that reaches it
   first. That way, two roots that cross are not merged. The tip of each seedling is its farthest pixel that is not
   above its start, and the length is the length of the shortest path to it.

**Why start discs instead of the seed or the hypocotyl.** The first version found the seedlings from a seed and
hypocotyl mask. On older plates the leaves cover the hypocotyl, so that mask missed seedlings. The start disc is a
24 px disc drawn on the top of each labelled main root, so it is defined in the same way on young and old plates.

## Results

The data is split by experiment, so that no test plate comes from an experiment seen in training: the three former
test experiments (`rpi_a`, `rpi_b`, `rpi_c`, 55 plates) are the test split, two experiments (42 plates) are the
validation split, and the other 423 plates are for training. No image occurs in two splits. The true length of a
primary root is the length of the expert main-root label, traced with the same rule. Found and true roots are paired
by their start points (Hungarian matching, at most 100 px apart), and true roots shorter than 20 px are left out. A
missed root counts as 0 px, an error of 100%, in every number below.

| | Validation (42 plates) | Test (55 plates) |
|---|---|---|
| Primary roots found | 151 / 159 | 198 / 212 |
| Within 10% of the true length | 88.7% | 84.4% |
| Median relative error | 1.3% | 1.5% |
| Mean absolute error | 75 px | 122 px |
| Pearson r, measured against true length | 0.89 | 0.82 |
| Extra seedlings (no true root nearby) | 18 | 29 |
| F1: root / main root / shoot / start disc | 0.80 / 0.79 / 0.88 / 0.70 | 0.69 / 0.71 / 0.85 / 0.58 |

![Measured against true primary root length on the test split](docs/test_lengths.png)

The right panel runs the same tracing on the expert masks: 99.5% of the roots are within 10%. So the tracing rule
itself is not where the errors come from; they come from the segmentation. In the left panel, the dots on the
x axis are the 14 roots the pipeline missed. The test experiments are also segmented less well than the validation
ones (root F1 0.69 against 0.80), and the length numbers follow.

**A rule that did not help.** Sometimes a lateral root grows longer than the primary root, and then "farthest point"
ends on the lateral. To stop that, I added the main-root mask and tried two rules on the validation split. Neither one
beat the plain rule, so the pipeline does not use them. The evaluation still reports both for comparison:

| Tracing | Validation, within 10% | Test, within 10% |
|---|---|---|
| All roots, farthest point (the pipeline) | **88.7%** | 84.4% |
| At most 150 px of the path off the predicted main root | 86.8% | 82.6% |
| Predicted main-root mask only | 82.4% | 86.3% |

The rule was chosen on validation, before the test split was run once. On test, the main-root-only rule scores
higher. I left the choice as it was, because changing it after seeing the test numbers would turn the test split into
a second validation split.

## Training

- Random 512 px patches from the cropped training plates: half of them centred on a root pixel, 15% on a start disc
  and the rest anywhere on the plate. Batches of 8, 300 steps per epoch, 40 epochs.
- Augmentation on the GPU: horizontal flip, gamma, contrast and brightness.
- Loss: binary cross-entropy plus soft Dice, per mask. AdamW (learning rate 1e-3, weight decay 1e-4) with a one-cycle
  schedule, in bfloat16 mixed precision.
- The model kept is the epoch with the best mean validation F1 (epoch 35). The training curve is in
  `models/root_shoot_unet_history.csv`. The model is saved in float16.

## Dataset and licence

[ChronoRoot2](https://huggingface.co/datasets/ngaggion/ChronoRoot2), subset `ArabidopsisDataset/Roots`, revision
`0ced86fdf8f41169143bf4893f84308568408af5` (520 plates): 3280 x 2464 infrared images with expert masks of six
classes (main root, lateral root, seed, hypocotyl, leaves, petiole). It is released under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The example plate in `examples/` is
`rpi_b/1/2019-11-22_08-15-01_1` from this dataset.

> Gaggion, N., Bonazzola, R., Legascue, M. F., et al. (2025). ChronoRoot 2.0: An Open AI-Powered Platform for 2D
> Temporal Plant Phenotyping. arXiv:2504.14736.

## The robot part of the project

In the second half of the project, the root tips went to a digital twin of an Opentrons OT-2 liquid-handling robot,
which put a droplet on each tip. I wrote a PID controller and trained a reinforcement learning controller (PPO,
Stable-Baselines3) for it. On 50 root tips from 10 plates, both controllers landed every droplet within 1 mm of the
tip: the mean error was 0.30 mm with PID and 0.25 mm with RL. Without the vision part, on 200 random goals, the 90th
percentile of the position error was 0.003 mm with PID and 0.41 mm with RL. That code is not in this repository,
because it depends on the course's simulator package and templates.

![PID controller inoculating root tips in the simulator](docs/robot_pid_inoculation.gif)

![RL controller inoculating root tips in the simulator](docs/robot_rl_inoculation.gif)

## What is not in this repository

The client's data and the models trained on it are intentionally not included: no plate images, masks,
measurements, sample names or client-trained weights, in the files or in the git history. The two GIFs above are the
only exception: they show a plate photo as it appears in the course's robot simulator. The repository also contains
no code from the course materials. The code is my own: parts of it come from my own work in the project, rewritten
for this repository. The model was trained only on ChronoRoot2.

## Repository layout

```
src/rootlength/
  data.py       download, splits, and expert labels turned into the four training masks
  plate.py      finds the plate in the photo
  model.py      the U-Net with four output masks; save and load
  segment.py    tiled full-resolution prediction
  roots.py      skeleton, gap bridging and the shortest-path tracing
  train.py      training
  evaluate.py   segmentation F1 and root-length errors on a split
  demo.py       measures the roots on your own images
models/         the trained model and its training curve
examples/       one test plate from ChronoRoot2
tests/          pytest tests
docs/           the pictures in this README
```

## Licence

The code and the trained model are released under the MIT licence (see `LICENSE`). The example image is from
ChronoRoot2 (CC0).
