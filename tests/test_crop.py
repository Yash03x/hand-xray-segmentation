import json
from pathlib import Path

import numpy as np
import pytest

from handmask.crop import Box, bounds, crop_box, fit_padding, measure

ROOT = Path(__file__).resolve().parents[1]


def test_crop_respects_the_image_field_and_half_open_coordinates():
    valid = np.zeros((8, 12), dtype=np.uint8)
    valid[1:7, 2:11] = 1
    pred = np.zeros_like(valid)
    pred[3:6, 5:10] = 1
    pred[0, 0] = 1
    assert crop_box(pred, valid, 0) == Box(3, 5, 6, 10)
    assert crop_box(pred, valid, 2) == Box(1, 3, 7, 11)
    assert crop_box(pred, valid, 200) == bounds(valid)
    box = crop_box(pred, valid, 1)
    assert valid[box.slices].size == box.area == 35
    assert np.all(valid[box.slices])


def test_empty_prediction_uses_full_field_and_counts_fallback():
    v = np.zeros((1, 12, 6), dtype=bool)
    v[:, 2:10] = True
    y = np.zeros_like(v)
    y[0, 4, 5] = True
    assert crop_box(y[0], v[0], 0) == Box(4, 5, 5, 6)
    stats = measure(~v, y, v, [3], 0)
    assert stats["empty_fallbacks"] == stats["whole_images"] == 1
    assert stats["mean_area_kept"] == stats["mean_fraction_retained"] == 1.0


def test_calibration_uses_the_worst_gap_per_group():
    p = np.zeros((22, 8, 8), dtype=np.uint8)
    p[:, 5, 3] = 1
    ref = p.copy()
    ref[:2, 0, 3] = 1  # Two large errors in the same group count only once.
    ref[2, 2, 3] = 1
    g = [0, 0, 0] + list(range(1, 20))
    ref[3, 5, 5] = 1
    v = np.ones_like(p)
    chosen = fit_padding(p, ref, v, g)
    assert chosen == {
        "groups": 20,
        "required_groups": 19,
        "covered_groups": 19,
        "padding_pixels": 2,
    }
    assert measure(p, ref, v, g, 1)["whole_groups"] == 18
    a = measure(p, ref, v, g, 2)
    assert a["whole_groups"] == 19 and a["whole_images"] == 19
    assert a["worst_fraction_retained"] == 0.5


def test_rejects_probability_inputs_nonrectangular_fields_and_bad_padding():
    p = np.ones((4, 5), dtype=float)
    v = np.ones_like(p)
    for margin in (-1, 0.25, True):
        with pytest.raises(ValueError):
            crop_box(p, v, margin)
    for pred, ok in [
        (p[1:], v),
        (p * 0.5, v),
        (p, v * 0),
        (p, v * 2),
        (p, np.eye(4, 5)),
    ]:
        with pytest.raises(ValueError):
            crop_box(pred, ok, 1)
    with pytest.raises(ValueError):
        fit_padding([p], [np.zeros_like(p)], [v], [0])


def test_padding_cannot_remove_a_retained_pixel():
    rng = np.random.default_rng(49)
    valid = np.ones((16, 8, 9), dtype=bool)
    pred = rng.random(valid.shape) > 0.96
    y = rng.random(valid.shape) > 0.7
    a = [measure(pred, y, valid, list(range(16)), m) for m in range(10)]
    for key in (
        "whole_images",
        "whole_groups",
        "mean_fraction_retained",
        "worst_fraction_retained",
        "mean_area_kept",
    ):
        assert all(low[key] <= high[key] for low, high in zip(a, a[1:]))
        assert a[-1][key] == (16 if "whole" in key else 1)


def test_released_aggregate_counts():
    result = json.loads((ROOT / "results/crop.json").read_text())
    assert (result["test_images"], result["test_groups"]) == (59, 36)
    assert result["reference_box_diagnostic"]["whole_images"] == 59
    for key in ("brightness", "spatial", "unet"):
        v = result["validation"][key]
        assert v["covered_groups"] >= v["required_groups"] >= 0.95 * v["groups"]
        tight, padded = [result["results"][key][k] for k in ("tight", "padded")]
        assert padded["padding_pixels"] == v["padding_pixels"]
        assert 0 <= tight["whole_images"] <= padded["whole_images"] <= 59
        assert tight["mean_area_kept"] <= padded["mean_area_kept"] <= 1
        assert (
            0
            <= tight["mean_fraction_retained"]
            <= padded["mean_fraction_retained"]
            <= 1
        )
