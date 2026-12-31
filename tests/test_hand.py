"""Small, local tests. No radiographs or network access required."""

from base64 import b64decode
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from handmask.data import SIZE, letterbox, pairs, split_groups
from handmask.network import UNet, restore, predict, loss, save
from handmask.evaluate import (
    boundary_score,
    brightness_ceiling,
    overlap,
    select_threshold,
    paired_interval,
)
from handmask.export import curve
from handmask.phantom import simulations

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


def test_missing_records_never_shift_other_pairs():
    names = [
        "r/Data/Image/a.png",
        "r/Data/Image/b.png",
        "r/Data/Label/b.png",
        "r/Data/Label/d.png",
    ]
    matched, counts = pairs(names)
    assert [x[0] for x in matched] == ["b.png"]
    assert counts["image_only"] == counts["label_only"] == 1
    assert counts["positional_matches"] == 0
    with pytest.raises(ValueError):
        pairs(names + ["q/Data/Label/d.png"])


def test_grouping_survives_shuffle():
    names = [f"group{i}_time{j}.png" for i in range(50) for j in range(3)]
    groups, part = split_groups(names)
    assert set(part) == {0, 1, 2}
    assert all(len(set(part[groups == g])) == 1 for g in set(groups))
    _, rev = split_groups(names[::-1])
    np.testing.assert_array_equal(part, rev[::-1])
    with pytest.raises(ValueError):
        split_groups(["withoutprefix.png"])


def test_pixels_padding_and_mask_validation():
    a = np.arange(32, dtype=np.uint8).reshape(4, 8)
    m = (a > 12).astype("uint8") * 255
    x, y, v = letterbox(a, m, 8)
    assert v.sum() == 32 and y.sum() == (m > 0).sum()
    assert (x[2:6] == a).all()
    assert set(np.unique(y)) == {0, 1}
    for bad in [m[:-1], m // 2, np.zeros_like(m), np.ones_like(m) * 255]:
        with pytest.raises(ValueError):
            letterbox(a, bad)
    p = y.copy()
    p[v == 0] = 1
    assert overlap(p, y, v) == 1
    assert float(
        overlap(np.array([[1, 0]]), np.array([[1, 1]]), np.ones((1, 2)))
    ) == pytest.approx(2 / 3)


def test_boundary_tolerance_is_inclusive():
    a = np.zeros((12, 12), np.uint8)
    a[4:7, 4:7] = 1
    assert boundary_score(a, a) == 1
    assert boundary_score(a, np.roll(a, 2, axis=0)) == 1
    assert boundary_score(a, np.roll(a, 4, axis=0)) < 1
    assert boundary_score(a, np.zeros_like(a)) == 0


def test_curve_matches_brute_force_even_with_equal_scores():
    x = np.array([[[0, 1, 2, 3]], [[7, 5, 4, 3]]])
    y = np.array([[[0, 0, 1, 1]], [[1, 1, 0, 0]]])
    v = np.array([[[0, 1, 1, 1]], [[1, 1, 1, 0]]])
    cuts = list(range(1, 8))
    calc = [overlap(x >= t, y, v).mean() for t in cuts]
    np.testing.assert_allclose(curve(x, y, v, cuts), calc, atol=1e-6)
    assert select_threshold(x, y, v, cuts) == cuts[np.argmax(calc)]
    assert paired_interval(np.ones(3) * 0.15, np.array([1, 2, 2])) == [0.15, 0.15]


def test_brightness_ceiling_matches_exhaustive_per_image_search():
    # Padding, tied values, a zero-valued target and an empty target.
    x = np.array([[[0, 6, 6, 255]], [[0, 0, 0, 255]], [[1, 2, 3, 4]]], np.uint8)
    y = np.array([[[0, 0, 1, 1]], [[1, 1, 1, 0]], [[0, 0, 0, 0]]])
    v = np.ones_like(y)
    v[1, 0, -1] = 0
    cuts = [overlap(x.astype(int) >= t, y, v) for t in range(257)]
    best = brightness_ceiling(x, y, v)
    np.testing.assert_allclose(best, np.max(cuts, axis=0))
    np.testing.assert_allclose(best, [0.8, 1, 1])
    assert best.mean() > np.mean(cuts, axis=1).max()


def test_model_roundtrip_and_padding_gradients(tmp_path):
    net = UNet()
    save(net, tmp_path / "test.npz")
    net2 = restore(tmp_path / "test.npz")
    assert sum(p.numel() for p in net.parameters()) == 368649
    x = torch.rand(2, 1, 32, 32)
    with torch.inference_mode():
        torch.testing.assert_close(net(x), net2(x))
    valid = torch.ones_like(x)
    valid[:, :, :, 0] = 0
    logits = torch.zeros_like(x, requires_grad=True)
    loss(logits, (x > 0.6).float(), valid).backward()
    assert logits.grad[:, :, :, 0].abs().sum() == 0
    assert logits.grad[:, :, :, 1:].abs().sum() > 0


def test_stored_demo_contains_only_generated_cases_and_aggregate_curves():
    js = (ROOT / "demo/data.js").read_text().split("const handData = ")[-1]
    data = json.loads(js.strip().rstrip(";"))
    assert set(data) == {"size", "cases", "brightness", "unet", "cutoffs", "n"}
    assert data["n"] == 59
    net = restore(ROOT / "assets/weights.npz")
    assert len(data["cases"]) == 3
    for case, (name, x, y) in zip(data["cases"], simulations()):
        assert name == case["name"]
        assert set(case) == {"name", "image", "reference", "probability"}
        assert b64decode(case["image"]) == x.tobytes()
        assert b64decode(case["reference"]) == y.tobytes()
        saved = np.frombuffer(b64decode(case["probability"]), np.uint8).reshape(
            SIZE, SIZE
        )
        score = predict(net, x[None])[0]
        # CPU convolution roundoff can move a score over an exact bin edge.
        assert np.mean((saved >= 33) != (score >= 0.33)) < 0.0002
    report = json.loads((ROOT / "results/evaluation.json").read_text())
    for k, metric, t in zip(
        ["brightness", "unet"], ["fixed_intensity", "unet"], data["cutoffs"]
    ):
        assert data[k][t - 1] == pytest.approx(
            report["metrics"][metric]["dice"]["mean"], abs=1e-5
        )


def test_offline_benchmark_uses_real_weights_and_independent_rules():
    from handmask.sample import compare

    result = compare()
    assert result["cutoffs"] == {"gray": 46, "fraction": 0.2, "probability": 0.33}
    cases = result["simulated_dice"]
    assert len(cases) == 3
    assert cases["Neutral"]["brightness"] == pytest.approx(0.985, abs=0.0005)
    assert cases["Uneven light"]["unet"] == pytest.approx(0.975, abs=0.0007)
    assert all(0 <= v <= 1 for case in cases.values() for v in case.values())
    with pytest.raises(ValueError):
        compare(gray=-1)
