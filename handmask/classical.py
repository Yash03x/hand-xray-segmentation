"""Exploratory comparison after the original aggregate test results were known."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .evaluate import metrics, otsu, overlap, paired_interval, select_threshold
from .network import predict, restore

# One free parameter. Try 10 fractions on validation, breaking ties downward.
FRACTIONS = tuple(i / 10 for i in range(1, 11))


def adaptive(x, valid, fraction):
    """Move from the median of Otsu's dark class toward its histogram cutoff."""
    high = otsu(x, valid)
    low = []
    for image, ok, cutoff in zip(x, valid, high):
        dark = image[(ok > 0) & (image <= cutoff)]
        low.append(np.median(dark) if dark.size else cutoff)
    low = np.asarray(low)
    cut = low + fraction * (high - low)
    return (x > cut[:, None, None]) & (valid > 0)


def largest_filled(mask):
    """Keep the largest 8-connected region and fill enclosed background."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if n == 1:
        return np.zeros_like(mask, dtype=bool)
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    region = labels == largest
    # A rim lets the exterior flood reach every edge even if a wrist touches one.
    flooded = np.pad(region.astype(np.uint8), 1)
    cv2.floodFill(flooded, None, (0, 0), 1, flags=4)
    return region | (flooded[1:-1, 1:-1] == 0)


def clean(raw, valid):
    return np.stack([largest_filled(m) for m in raw]) & (valid > 0)


def choose(x, y, valid):
    scores = []
    for fraction in FRACTIONS:
        mask = clean(adaptive(x, valid, fraction), valid)
        scores.append(overlap(mask, y, valid).mean())
    return FRACTIONS[np.argmax(scores)], [round(float(s), 6) for s in scores]


def compare(cache):
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    root = Path(__file__).resolve().parents[1]
    net = restore(root / "assets/weights.npz")
    with np.load(cache / "validation.npz") as val:
        x, y, valid = val["x"], val["y"], val["valid"]
    fraction, sweep = choose(x, y, valid)
    gray = int(select_threshold(x, y, valid, np.arange(1, 256)))
    prob = select_threshold(predict(net, x), y, valid, np.arange(1, 100) / 100)
    validation = {
        "images": len(x),
        "fractions": FRACTIONS,
        "mean_dice": sweep,
        "selected_fraction": fraction,
        "gray": gray,
        "probability": prob,
    }

    # Freeze all choices above. The raw control uses the same fraction, so
    # its difference from the cleaned mask isolates the effect of cleanup.
    with np.load(cache / "test.npz") as test:
        x, y, valid, groups = (test[k] for k in ("x", "y", "valid", "group"))
    raw = adaptive(x, valid, fraction)
    masks = {
        "fixed_intensity": x >= gray,
        "adaptive_only": raw,
        "classical": clean(raw, valid),
        "unet": predict(net, x) >= prob,
    }
    dice = {k: overlap(m, y, valid) for k, m in masks.items()}
    gains = {}
    for a, b in (
        ("classical", "fixed_intensity"),
        ("classical", "adaptive_only"),
        ("unet", "classical"),
    ):
        diff = dice[a] - dice[b]
        gains[f"{a}_minus_{b}"] = {
            "mean": round(float(diff.mean()), 6),
            "bootstrap_95": paired_interval(diff, groups),
            "n_positive": int((diff > 0).sum()),
            "n_zero": int((diff == 0).sum()),
        }
    return {
        "exploratory_follow_up": True,
        "validation": validation,
        "test_images": len(x),
        "test_groups": len(np.unique(groups)),
        "metrics": {k: metrics(m, y, valid) for k, m in masks.items()},
        "paired_dice_gains": gains,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("private"))
    parser.add_argument("--out", type=Path, default=Path("runs/classical.json"))
    args = parser.parse_args()
    report = compare(args.cache)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print("Validation", report["validation"])
    for name, result in report["metrics"].items():
        print(name, result["dice"]["mean"])
    print(json.dumps(report["paired_dice_gains"], indent=2))
