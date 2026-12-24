import cv2
import numpy as np
import pytest

from rootlength.roots import measure_seedlings


def disc(shape, centre, radius=24):
    mask = np.zeros(shape, np.uint8)
    cv2.circle(mask, (centre[1], centre[0]), radius, 1, -1)
    return mask.astype(bool)


def line(mask, a, b, width=5):
    canvas = mask.astype(np.uint8)
    cv2.line(canvas, (a[1], a[0]), (b[1], b[0]), 1, width)
    return canvas.astype(bool)


def test_straight_root_length():
    roots = line(np.zeros((800, 400), bool), (100, 200), (600, 200))
    seedlings, _ = measure_seedlings(roots, disc(roots.shape, (100, 200)))
    assert len(seedlings) == 1
    assert seedlings[0]["length"] == pytest.approx(500, abs=6)


def test_diagonal_steps_count_sqrt2():
    roots = line(np.zeros((800, 800), bool), (100, 100), (500, 500))
    seedlings, _ = measure_seedlings(roots, disc(roots.shape, (100, 100)))
    assert seedlings[0]["length"] == pytest.approx(400 * np.sqrt(2), rel=0.02)


def test_gap_in_root_is_bridged():
    roots = line(np.zeros((900, 400), bool), (100, 200), (400, 200))
    roots = line(roots, (440, 205), (800, 205))   # a 40 px gap, slightly to the side
    seedlings, _ = measure_seedlings(roots, disc(roots.shape, (100, 200)))
    assert seedlings[0]["length"] == pytest.approx(700, abs=15)


def test_two_seedlings_each_get_their_own_root():
    roots = line(np.zeros((900, 900), bool), (100, 200), (700, 200))
    roots = line(roots, (100, 650), (400, 650))
    starts = disc(roots.shape, (100, 200)) | disc(roots.shape, (100, 650))
    seedlings, _ = measure_seedlings(roots, starts)
    assert [round(s["length"], -1) for s in seedlings] == [600, 300]


def test_tip_is_not_above_the_start():
    roots = line(np.zeros((900, 400), bool), (50, 200), (700, 200))   # the mask reaches 250 px above the start
    seedlings, _ = measure_seedlings(roots, disc(roots.shape, (300, 200)))
    assert seedlings[0]["tip"][0] > 600
    assert seedlings[0]["length"] == pytest.approx(400, abs=8)


def test_no_root_near_the_start():
    roots = line(np.zeros((900, 400), bool), (500, 200), (800, 200))
    seedlings, _ = measure_seedlings(roots, disc(roots.shape, (100, 200)))
    assert seedlings[0]["start"] is None and seedlings[0]["length"] == 0
