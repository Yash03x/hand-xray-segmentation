"""Synthetic controls for the spatial comparison."""

import json
from pathlib import Path

import numpy as np

from handmask.classical import FRACTIONS, adaptive, choose, clean, largest_filled
from handmask.evaluate import otsu


def test_cleanup_keeps_edge_region_fills_holes_and_discards_specks():
    mask = np.zeros((10, 12), bool)
    mask[:7, 2:8] = True
    expected = mask.copy()
    mask[2:5, 3:6] = False
    mask[9, 11] = True
    np.testing.assert_array_equal(largest_filled(mask), expected)
    assert not largest_filled(np.zeros_like(mask)).any()
    assert largest_filled(np.ones_like(mask)).all()


def test_cleanup_uses_diagonal_connectivity_and_preserves_open_gaps():
    mask = np.eye(8, dtype=bool)
    np.testing.assert_array_equal(largest_filled(mask), mask)
    mask[:, 1:7] = True
    mask[:6, 3:5] = False
    np.testing.assert_array_equal(largest_filled(mask), mask)


def test_histogram_and_cleanup_ignore_padding():
    x = np.zeros((1, 8, 12), dtype=np.uint8)
    valid = np.zeros_like(x)
    valid[:, 1:7, 1:11] = 1
    x[valid > 0] = 10
    x[:, 2:6, 3:8] = 160
    x[:, 2, 3] = 40
    cutoff = otsu(x, valid)[:, None, None]
    np.testing.assert_array_equal(adaptive(x, valid, 1.0), (x > cutoff) & (valid > 0))
    pred = clean(adaptive(x, valid, 0.5), valid)
    assert pred[0, 2, 3]
    x[valid == 0] = 255
    np.testing.assert_array_equal(clean(adaptive(x, valid, 0.5), valid), pred)
    assert not pred[valid == 0].any()


def test_validation_ties_select_the_smallest_fraction():
    x = np.zeros((2, 8, 8), dtype=np.uint8)
    x[:, 2:6, 2:6] = 255
    chosen, scores = choose(x, x > 0, np.ones_like(x))
    assert chosen == FRACTIONS[0] == 0.1
    assert scores == [1.0] * 10


def test_followup_keeps_the_original_comparators_and_reports_the_full_grid():
    root = Path(__file__).resolve().parents[1] / "results"
    report = json.loads((root / "classical.json").read_text())
    original = json.loads((root / "evaluation.json").read_text())
    grid = report["validation"]
    assert tuple(grid["fractions"]) == FRACTIONS
    assert len(grid["mean_dice"]) == len(FRACTIONS)
    assert grid["selected_fraction"] == FRACTIONS[np.argmax(grid["mean_dice"])]
    assert all(grid[k] == v for k, v in original["validation_cutoffs"].items())
    for key in ("fixed_intensity", "unet"):
        assert report["metrics"][key] == original["metrics"][key]
    for name, item in report["paired_dice_gains"].items():
        a, b = name.split("_minus_")
        means = [report["metrics"][key]["dice"]["mean"] for key in (a, b)]
        assert abs(item["mean"] - (means[0] - means[1])) < 2e-6
