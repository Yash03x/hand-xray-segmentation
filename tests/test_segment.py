import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from handmask.crop import Box
from handmask.data import fit_image, letterbox
from handmask.evaluate import overlap
from handmask.network import restore
from handmask.phantom import simulations
from handmask.segment import project, read_png, save, segment

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "shape", [(147, 393), (601, 208), (256, 256), (500, 500), (32, 9)]
)
def test_training_and_inference_geometry_match(shape):
    x = np.random.default_rng(3).integers(0, 256, shape, dtype=np.uint8)
    y = np.where(x > 100, 255, 0).astype(np.uint8)
    training, label, valid = letterbox(x, y)
    fitted, field, area = fit_image(x)
    np.testing.assert_array_equal(training, fitted)
    np.testing.assert_array_equal(valid, field)
    h, w = fitted[area].shape
    np.testing.assert_array_equal(
        training[area], cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA)
    )
    np.testing.assert_array_equal(
        label[area], cv2.resize(y, (w, h), interpolation=cv2.INTER_NEAREST) // 255
    )
    # All content, no padding. Projection must cover the entire input.
    m, b = project(field, field, x.shape, 0)
    assert np.all(m == 255) and b == Box(0, 0, *shape)


def test_projection_removes_padding_and_uses_exclusive_ends():
    valid = np.zeros((12, 12), bool)
    valid[2:10, 2:11] = 1
    pred = ~valid
    pred[4:7, 4:8] = 1
    mask, box = project(pred, valid, (80, 90), 1)
    assert box == Box(10, 10, 60, 70)
    assert mask.shape == (80, 90)
    assert mask.dtype == np.uint8
    assert np.all(mask[20:50, 20:60] == 255)
    assert np.count_nonzero(mask) == 1200
    empty, full = project(~valid, valid, (80, 90), 0)
    assert not empty.any() and full == Box(0, 0, 80, 90)


def test_noninteger_projection_rounds_outwards():
    valid = np.ones((8, 8), np.uint8)
    pred = np.zeros_like(valid)
    pred[1:7, 3:5] = 1
    mask, box = project(pred, valid, (53, 75), 0)
    assert box == Box(6, 28, 47, 47)
    assert np.count_nonzero(mask) == np.count_nonzero(mask[box.slices])


def test_png_and_no_overwrite(tmp_path):
    image = np.arange(200, dtype=np.uint8).reshape(20, 10)
    path = tmp_path / "unrelated_name.png"
    assert cv2.imwrite(str(path), image)
    np.testing.assert_array_equal(read_png(path), image)
    for bad in (image.astype(np.uint16), np.stack([image] * 3, axis=2)):
        assert cv2.imwrite(str(path), bad)
        with pytest.raises(ValueError):
            read_png(path)
    path.write_bytes(b"wrong format")
    with pytest.raises(ValueError):
        read_png(path)
    with pytest.raises(ValueError):
        segment(np.zeros_like(image))
    with pytest.raises(ValueError):
        segment(image.astype(np.float32))
    with pytest.raises(ValueError):
        segment(np.zeros((0, 32), np.uint8))
    folder = tmp_path / "output"
    binary = (image > 60).astype(np.uint8) * 255
    save(folder, binary, {"height": 20})
    assert set(p.name for p in folder.iterdir()) == {"mask.png", "region.json"}
    with pytest.raises(FileExistsError):
        save(folder, 255 - binary, {"height": 10})
    np.testing.assert_array_equal(read_png(folder / "mask.png"), binary)
    assert json.loads((folder / "region.json").read_text()) == {"height": 20}


def test_offline_predictions_agree_with_released_simulations():
    torch.set_num_threads(2)
    model = restore(ROOT / "assets/weights.npz")
    expected = [0.979, None, 0.975]
    for (_, x, y), reference in zip(simulations(), expected, strict=True):
        out, box, meta = segment(x, model)
        assert out.shape == x.shape and set(np.unique(out)) == {0, 255}
        assert np.count_nonzero(out[box.slices]) == np.count_nonzero(out)
        assert meta["empty_mask"] is False and meta["padding_on_model_grid"] == 36
        assert meta["threshold"] == 0.33
        assert Box(**meta["crop"]) == box
        if reference is not None:
            score = overlap(out, y, np.ones_like(y))
            assert score == pytest.approx(reference, abs=0.00055)
