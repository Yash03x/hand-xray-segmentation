"""Validation-only cutoff selection, followed by a fixed held-out comparison."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .network import predict, restore


def overlap(p, y, valid):
    p = (p > 0) & (valid > 0)
    y = (y > 0) & (valid > 0)
    tp = (p & y).sum((-2, -1))
    total = p.sum((-2, -1)) + y.sum((-2, -1))
    return np.divide(
        2 * tp, total, out=np.ones_like(total, dtype=float), where=total != 0
    )


def boundary_score(p, y, tolerance=2):
    """F-score of inner contour pixels within a Euclidean tolerance both ways."""
    kernel = np.ones((3, 3), np.uint8)

    def edge(a):
        a = a.astype(np.uint8)
        # Treat the outer edge and the edge of any letterbox as background.
        return a > cv2.erode(a, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)

    a, b = edge(p), edge(y)
    if not a.any() or not b.any():
        return float(a.any() == b.any())

    def hit(source, dest):
        dist = cv2.distanceTransform(
            (~dest).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )
        return (dist[source] <= tolerance).mean()

    pr, re = hit(a, b), hit(b, a)
    return float(2 * pr * re / (pr + re)) if pr + re else 0.0


def otsu(x, valid):
    # A separate histogram per image. Do not give Otsu the black padding.
    return np.array(
        [
            cv2.threshold(img[ok > 0], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
            for img, ok in zip(x, valid)
        ]
    )


def summary(values):
    return {
        name: round(float(v), 6)
        for name, v in zip(
            ["mean", "median", "p10", "p90", "minimum"],
            [np.mean(values), *np.percentile(values, [50, 10, 90, 0])],
        )
    }


def metrics(p, y, valid):
    p = p & valid.astype(bool)
    y = y.astype(bool) & valid.astype(bool)
    dice = overlap(p, y, valid)
    iou = dice / (2.0 - dice)
    boundary = [boundary_score(a, b) for a, b in zip(p, y)]
    return {
        "dice": summary(dice),
        "iou": summary(iou),
        "boundary_f1_2px": summary(boundary),
    }


def paired_interval(delta, groups, n=10000):
    """Percentiles of paired, image-weighted mean gains resampling whole groups."""
    names, index = np.unique(groups, return_inverse=True)
    sums = np.bincount(index, weights=delta)
    counts = np.bincount(index)
    ids = np.random.default_rng(9821).integers(0, len(names), (n, len(names)))
    gain = sums[ids].sum(1) / counts[ids].sum(1)
    return [round(float(x), 6) for x in np.percentile(gain, [2.5, 97.5])]


def select_threshold(values, y, v, cutoffs):
    scores = [overlap(values >= c, y, v).mean() for c in cutoffs]
    return float(cutoffs[np.argmax(scores)])


def brightness_ceiling(x, y, valid):
    """Best Dice for each image given its label. For analysis only.

    Reverse cumulative histograms count all included pixels and all true
    positives for every possible 8-bit brightness cutoff, from 255 down to 0.
    """
    best = []
    for img, mask, v in zip(x, y, valid):
        counts = np.bincount(img[v > 0], minlength=256)
        hits = np.bincount(img[(v > 0) & (mask > 0)], minlength=256)
        if not hits.sum():
            best.append(1.0)  # A cutoff above 255 predicts an empty mask.
            continue
        predicted = counts[::-1].cumsum()
        tp = hits[::-1].cumsum()
        best.append(np.max(2 * tp / (predicted + hits.sum())))
    return np.array(best)


def evaluate(cache, weights):
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    net = restore(weights)
    val = dict(np.load(cache / "validation.npz"))
    val_prob = predict(net, val["x"])
    quantiles = np.arange(1, 100) / 100
    cut = select_threshold(val_prob, val["y"], val["valid"], quantiles)
    gray = int(select_threshold(val["x"], val["y"], val["valid"], np.arange(1, 256)))
    # Load the test data only after both cutoffs have been fixed.
    data = dict(np.load(cache / "test.npz"))
    x, y, v, groups = (data[k] for k in ("x", "y", "valid", "group"))
    scores = predict(net, x)
    masks = {
        "otsu": x > otsu(x, v)[:, None, None],
        "fixed_intensity": x >= gray,
        "unet_half": scores >= 0.5,
        "unet": scores >= cut,
    }
    result = {
        "test_images": len(x),
        "test_groups": len(np.unique(groups)),
        "validation_cutoffs": {"gray": gray, "probability": cut},
        "metrics": {key: metrics(p, y, v) for key, p in masks.items()},
    }
    dice = {k: overlap(p, y, v) for k, p in masks.items()}
    for key in ("otsu", "fixed_intensity"):
        gain = dice["unet"] - dice[key]
        result[f"paired_dice_gain_over_{key}"] = {
            "mean": round(float(gain.mean()), 6),
            "bootstrap_95": paired_interval(gain, groups),
            "n_positive": int((gain > 0).sum()),
            "n_zero": int((gain == 0).sum()),
        }
    # This diagnostic needs the reference masks. Never use it to set a cutoff.
    ceiling = brightness_ceiling(x, y, v)
    result["diagnostic_best_brightness_per_image_using_test_labels"] = {
        "dice": summary(ceiling),
        "n_unet_higher": int((dice["unet"] > ceiling).sum()),
    }
    # A fixed stress check, never used to choose a checkpoint or cutoff.
    # Change only the image intensities; preserve zero padding and all labels.
    result["exposure"] = {}
    for name, scale in (("dim", 0.55), ("bright", 1.45)):
        img = (np.rint(x * scale).clip(0, 255) * v).astype(np.uint8)
        result["exposure"][name] = {
            "factor": scale,
            "fixed_intensity": summary(overlap(img >= gray, y, v)),
            "unet": summary(overlap(predict(net, img) >= cut, y, v)),
            "otsu": summary(overlap(img > otsu(img, v)[:, None, None], y, v)),
        }
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path("private"))
    ap.add_argument("--weights", type=Path, default=Path("assets/weights.npz"))
    ap.add_argument("--out", type=Path, default=Path("runs/evaluation.json"))
    cfg = ap.parse_args()
    report = evaluate(cfg.cache, cfg.weights)
    cfg.out.parent.mkdir(parents=True, exist_ok=True)
    cfg.out.write_text(json.dumps(report, indent=2) + "\n")
    print(
        "Test set", report["test_images"], "images in", report["test_groups"], "groups"
    )
    print("Selected on validation", report["validation_cutoffs"])
    for label, item in report["metrics"].items():
        print(label, {k: v["mean"] for k, v in item.items()})
    print("Gain over fixed brightness", report["paired_dice_gain_over_fixed_intensity"])
    best = report["diagnostic_best_brightness_per_image_using_test_labels"]
    print("Best brightness per image using test labels", best["dice"]["mean"])
    for name, scores in report["exposure"].items():
        print(name, {k: scores[k]["mean"] for k in ("fixed_intensity", "otsu", "unet")})
