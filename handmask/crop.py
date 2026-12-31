"""How often does a rectangular crop lose part of the reference mask?"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import json
import math

import cv2
import numpy as np
import torch

from .classical import adaptive, clean
from .network import predict, restore
from .phantom import simulations

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Box:
    """Half-open bounds in array order. An image is indexed as image[box.slices]."""

    top: int
    left: int
    bottom: int
    right: int

    def __post_init__(self):
        if not (0 <= self.top < self.bottom and 0 <= self.left < self.right):
            raise ValueError("expected a nonempty rectangle")

    @property
    def slices(self):
        return np.s_[self.top : self.bottom, self.left : self.right]

    @property
    def area(self):
        return (self.bottom - self.top) * (self.right - self.left)

    def expand(self, margin, limit):
        if (
            isinstance(margin, bool)
            or not isinstance(margin, (int, np.integer))
            or margin < 0
        ):
            raise ValueError("padding must be a nonnegative whole number of pixels")
        return Box(
            max(limit.top, self.top - margin),
            max(limit.left, self.left - margin),
            min(limit.bottom, self.bottom + margin),
            min(limit.right, self.right + margin),
        )

    def needed(self, target):
        """Smallest symmetric margin that would include target."""
        return max(
            0,
            self.top - target.top,
            self.left - target.left,
            target.bottom - self.bottom,
            target.right - self.right,
        )


def bounds(binary):
    rows = np.flatnonzero(np.any(binary, axis=1))
    cols = np.flatnonzero(np.any(binary, axis=0))
    if len(rows) == 0:
        return None
    return Box(int(rows[0]), int(cols[0]), int(rows[-1]) + 1, int(cols[-1]) + 1)


def crop_box(mask, valid, padding):
    """Use only the predicted mask and valid field. Fall back to the whole field."""
    mask = np.asarray(mask)
    valid = np.asarray(valid)
    if mask.shape != valid.shape or mask.ndim != 2:
        raise ValueError("mask and valid field must be equally sized 2D arrays")
    if not (np.isin(mask, [0, 1]).all() and np.isin(valid, [0, 1]).all()):
        raise ValueError("expected binary input after thresholding")
    field = bounds(valid)
    if field is None or field.area != np.count_nonzero(valid):
        raise ValueError("expected a rectangular, nonempty valid field")
    box = bounds((mask > 0) & (valid > 0))
    return (box or field).expand(padding, field)


def fit_padding(predictions, truth, valid, groups):
    """Use the 95th percentile by group, rounding the required count upward."""
    worst = {}
    for mask, ref, ok, group in zip(predictions, truth, valid, groups, strict=True):
        target = bounds(ref)
        if target is None or np.any((ref > 0) & (ok == 0)):
            raise ValueError("invalid reference")
        gap = crop_box(mask, ok, 0).needed(target)
        worst[group] = max(gap, worst.get(group, 0))
    if not worst:
        raise ValueError("no calibration examples")
    count = math.ceil(0.95 * len(worst))
    margin = sorted(worst.values())[count - 1]
    return {
        "groups": len(worst),
        "required_groups": count,
        "covered_groups": sum(gap <= margin for gap in worst.values()),
        "padding_pixels": margin,
    }


def measure(predictions, truth, valid, groups, padding):
    missing, total, areas, empty = [], [], [], 0
    for mask, ref, ok in zip(predictions, truth, valid, strict=True):
        if not np.any(ref) or np.any((ref > 0) & (ok == 0)):
            raise ValueError("invalid reference")
        box = crop_box(mask, ok, padding)
        count = np.count_nonzero(ref)
        total.append(count)
        missing.append(count - np.count_nonzero(ref[box.slices]))
        areas.append(box.area / np.count_nonzero(ok))
        empty += int(not np.any((mask > 0) & (ok > 0)))
    if not total or len(total) != len(groups):
        raise ValueError("expected a group for each example")
    retained = 1 - np.divide(missing, total)
    failed = {g for g, n in zip(groups, missing, strict=True) if n}
    return {
        "padding_pixels": padding,
        "whole_images": missing.count(0),
        "whole_groups": len(set(groups)) - len(failed),
        "mean_fraction_retained": round(float(retained.mean()), 8),
        "worst_fraction_retained": round(float(retained.min()), 8),
        "mean_area_kept": round(float(np.mean(areas)), 8),
        "empty_fallbacks": empty,
    }


def masks(net, x, valid):
    cutoffs = json.loads((ROOT / "results/evaluation.json").read_text())[
        "validation_cutoffs"
    ]
    fraction = json.loads((ROOT / "results/classical.json").read_text())["validation"][
        "selected_fraction"
    ]
    return {
        "brightness": x >= cutoffs["gray"],
        "spatial": clean(adaptive(x, valid, fraction), valid),
        "unet": predict(net, x) >= cutoffs["probability"],
    }


def study(net, cache):
    with np.load(cache / "validation.npz", allow_pickle=False) as z:
        x, y, v, g = (z[k] for k in ("x", "y", "valid", "group"))
    settings = {
        key: fit_padding(pred, y, v, g) for key, pred in masks(net, x, v).items()
    }
    with np.load(cache / "test.npz", allow_pickle=False) as z:
        x, y, v, g = (z[k] for k in ("x", "y", "valid", "group"))
    results = {}
    for name, pred in masks(net, x, v).items():
        margin = settings[name]["padding_pixels"]
        results[name] = {
            "tight": measure(pred, y, v, g, 0),
            "padded": measure(pred, y, v, g, margin),
        }
    return {
        "exploratory_follow_up": True,
        "selection": "smallest margin covering all masks in at least 95% of validation groups",
        "validation": settings,
        "test_images": len(x),
        "test_groups": len(set(g)),
        "results": results,
        "reference_box_diagnostic": measure(y, y, v, g, 0),
    }


def sample(net):
    data = json.loads((ROOT / "results/crop.json").read_text())
    padding = data["validation"]["unet"]["padding_pixels"]
    examples = list(simulations())
    x = np.stack([e[1] for e in examples])
    y = np.stack([e[2] for e in examples])
    valid = np.ones_like(x)
    pred = masks(net, x, valid)["unet"]
    return {
        "simulation_count": len(examples),
        "tight": measure(pred, y, valid, range(len(x)), 0),
        "padded": measure(pred, y, valid, range(len(x)), padding),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache",
        type=Path,
        help="Validation and test arrays. Omit for the offline simulations.",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    net = restore(ROOT / "assets/weights.npz")
    report = study(net, args.cache) if args.cache else sample(net)
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(text + "\n")
    print(text)
