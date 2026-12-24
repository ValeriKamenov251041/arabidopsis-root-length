import numpy as np
import torch

from rootlength.data import targets_from_labels
from rootlength.plate import plate_box
from rootlength.segment import predict_probabilities


def test_plate_box_finds_the_bright_plate():
    image = np.full((1000, 1400), 20, np.uint8)
    image[100:900, 300:1100] = 180
    image[30:60, 50:80] = 200   # a small bright speck is not the plate
    x, y, w, h = plate_box(image, margin=10)
    assert abs(x - 290) <= 3 and abs(y - 90) <= 3 and abs(w - 820) <= 6 and abs(h - 820) <= 6


class Echo(torch.nn.Module):
    """Returns its input as the logit of every class, so the stitched output must equal sigmoid(image)."""

    def forward(self, x):
        return x.repeat(1, 4, 1, 1) * 10 - 5


def test_tiles_are_stitched_in_place():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (700, 1100), dtype=np.uint8)   # not a multiple of the tile step
    prob = predict_probabilities(Echo(), image, torch.device("cpu"), step=256, margin=64, flip_tta=True)
    assert prob.shape == (4, 700, 1100)
    expected = 1 / (1 + np.exp(-(image / 255 * 10 - 5)))
    assert np.allclose(prob[2], expected, atol=1e-5)


def test_start_disc_sits_on_the_top_of_the_main_root():
    labels = np.zeros((500, 500), np.uint8)
    labels[120:400, 248:253] = 1     # main root from row 120 down
    labels[200:205, 253:330] = 2     # a lateral root
    labels[90:120, 240:260] = 4      # hypocotyl
    root, main, shoot, start = targets_from_labels(labels)
    assert root.sum() == (labels == 1).sum() + (labels == 2).sum()
    assert main.sum() == (labels == 1).sum() and shoot.sum() == (labels == 4).sum()
    rows, cols = np.nonzero(start)
    assert abs(rows.mean() - 120) < 2 and abs(cols.mean() - 248) < 2
