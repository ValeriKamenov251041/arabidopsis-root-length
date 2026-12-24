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


def test_start_is_on_the_root_not_on_a_closer_speck():
    roots = line(np.zeros((900, 400), bool), (110, 215), (700, 215))   # the root begins 15 px from the centre
    roots = line(roots, (112, 192), (124, 194), width=3)                 # a loose piece, closer to the centre
    seedlings, _ = measure_seedlings(roots, disc(roots.shape, (100, 200)))
    assert seedlings[0]["length"] == pytest.approx(590, abs=8)


def test_root_without_a_start_disc_is_still_found():
    roots = line(np.zeros((900, 900), bool), (100, 200), (700, 200))
    roots = line(roots, (120, 650), (500, 650))                          # the model drew no disc for this one
    seedlings, _ = measure_seedlings(roots, disc(roots.shape, (100, 200)))
    assert [round(s["length"], -1) for s in seedlings] == [600, 380]
    assert seedlings[1].get("unclaimed")


def test_cut_off_lateral_root_is_not_a_seedling():
    roots = line(np.zeros((900, 600), bool), (100, 200), (700, 200))
    roots = line(roots, (300, 230), (500, 320))                          # near the primary root, not joined
    seedlings, _ = measure_seedlings(roots, disc(roots.shape, (100, 200)))
    assert len(seedlings) == 1


def test_tip_on_the_main_root_when_a_lateral_is_longer():
    roots = line(np.zeros((900, 900), bool), (100, 300), (500, 300))     # primary root, 400 px
    roots = line(roots, (200, 300), (750, 700))                          # a lateral root, longer than the primary
    main = line(np.zeros(roots.shape, bool), (100, 300), (500, 300))
    farthest, _ = measure_seedlings(roots, disc(roots.shape, (100, 300)))
    on_main, _ = measure_seedlings(roots, disc(roots.shape, (100, 300)), main)
    assert farthest[0]["length"] > 700
    assert on_main[0]["length"] == pytest.approx(400, abs=8)
