"""Repeat the fixed 32-epoch experiment with three training seeds."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from .data import SPLIT_SEED
from .evaluate import evaluate
from .train import train

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (73, 74, 75)
EPOCHS = 32


def check_split(cache):
    audit = json.loads((cache / "audit.json").read_text())
    if audit != json.loads((ROOT / "results/pairing.json").read_text()):
        raise ValueError("cache differs from the published split, rerun handmask.data")


def summarize(rows):
    """Keep every seed in protocol order. Each contributes one test mean."""
    if tuple(row["seed"] for row in rows) != SEEDS:
        raise ValueError(f"expected exactly one run per seed in order {SEEDS}")
    scores = [row["test_dice"] for row in rows]
    return {
        "split_seed": SPLIT_SEED,
        "epochs_per_fit": EPOCHS,
        "evaluation_device": "cpu",
        "runs": rows,
        "mean_test_dice": round(mean(scores), 6),
        "sample_sd_test_dice": round(stdev(scores), 6),
    }


def collect(cache, fits):
    """Use the same validation-only cutoff search and CPU evaluator for all fits."""
    check_split(cache)
    rows = []
    for seed, (history_path, weights) in zip(SEEDS, fits, strict=True):
        log = json.loads(history_path.read_text())
        epochs = [row["epoch"] for row in log["history"]]
        if log["seed"] != seed or epochs != list(range(1, EPOCHS + 1)):
            raise ValueError(f"missing or mismatched training history for seed {seed}")
        validation = [row["validation_dice"] for row in log["history"]]
        chosen = log["best_epoch"]
        if not 1 <= chosen <= EPOCHS or validation[chosen - 1] != max(validation):
            raise ValueError(
                f"checkpoint does not maximize validation Dice for seed {seed}"
            )
        report = evaluate(cache, weights)
        scores = report["metrics"]
        rows.append(
            {
                "seed": seed,
                "training_device": log["device"],
                "checkpoint_epoch": log["best_epoch"],
                "validation_cutoff": report["validation_cutoffs"]["probability"],
                "test_dice_at_half": scores["unet_half"]["dice"]["mean"],
                "test_dice": scores["unet"]["dice"]["mean"],
                "test_iou": scores["unet"]["iou"]["mean"],
                "test_min_dice": scores["unet"]["dice"]["minimum"],
            }
        )
    return summarize(rows)


def study(cache, out, device, refit_original=False):
    check_split(cache)
    # Refuse to replace any earlier experiment, including the bundled weights.
    out.mkdir(parents=True, exist_ok=False)
    fits = []
    for seed in SEEDS:
        if seed == 73 and not refit_original:
            fits.append((ROOT / "results/training.json", ROOT / "assets/weights.npz"))
            continue
        folder = out / f"seed-{seed}"
        train(cache, folder, device, epochs=EPOCHS, seed=seed)
        fits.append((folder / "training.json", folder / "weights.npz"))

    # Finish every fit before scoring any of them on the test split.
    results = collect(cache, fits)
    (out / "seeds.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("private"))
    parser.add_argument("--out", type=Path, default=Path("runs/seed-study"))
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--refit-original", action="store_true", help="retrain seed 73 too"
    )
    print(json.dumps(study(**vars(parser.parse_args())), indent=2))
