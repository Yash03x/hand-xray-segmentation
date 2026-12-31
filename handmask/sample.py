"""Run all three synthetic examples through the released weights, offline."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .classical import adaptive, clean
from .evaluate import overlap
from .network import predict, restore
from .phantom import simulations

ROOT = Path(__file__).resolve().parents[1]


def compare(gray=None, probability=None):
    cutoffs = json.loads((ROOT / "results/evaluation.json").read_text())[
        "validation_cutoffs"
    ]
    fraction = json.loads((ROOT / "results/classical.json").read_text())["validation"][
        "selected_fraction"
    ]
    if gray is None:
        gray = cutoffs["gray"]
    if probability is None:
        probability = cutoffs["probability"]
    if not 0 <= gray <= 255 or not 0 <= probability <= 1:
        raise ValueError("brightness must be in [0,255] and probability in [0,1]")

    cases = list(simulations())
    x = np.stack([r[1] for r in cases])
    y = np.stack([r[2] for r in cases])
    valid = np.ones_like(x)
    net = restore(ROOT / "assets/weights.npz")
    methods = {
        "brightness": x >= gray,
        "spatial": clean(adaptive(x, valid, fraction), valid),
        "unet": predict(net, x) >= probability,
    }
    scores = {k: overlap(mask, y, valid) for k, mask in methods.items()}
    return {
        "cutoffs": {"gray": gray, "fraction": fraction, "probability": probability},
        "simulated_dice": {
            name: {k: round(float(dice[i]), 6) for k, dice in scores.items()}
            for i, (name, _, _) in enumerate(cases)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gray", type=int)
    parser.add_argument("--probability", type=float)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(compare(**vars(args)), indent=2))
