"""Exercise the study protocol with small synthetic inputs and no real scans."""

import json
from zipfile import ZipFile

import cv2
import numpy as np
import pytest

from handmask import seed_study
from handmask.data import REVISION, prepare


@pytest.mark.parametrize("refit", [False, True])
def test_all_seeds_scored_after_fitting_in_isolated_directories(
    tmp_path, monkeypatch, refit
):
    cache = tmp_path / "cache"
    cache.mkdir()
    audit = (seed_study.ROOT / "results/pairing.json").read_bytes()
    (cache / "audit.json").write_bytes(audit)
    out = tmp_path / "study"
    events = []

    def train(cache, folder, device, epochs, seed):
        events.append(("train", seed))
        assert folder == out / f"seed-{seed}"
        assert epochs == 32
        folder.mkdir()
        log = {
            "seed": seed,
            "device": device,
            "best_epoch": 17,
            "history": [
                {"epoch": e, "validation_dice": float(e == 17)} for e in range(1, 33)
            ],
        }
        (folder / "training.json").write_text(json.dumps(log))

    def evaluate(cache, weights):
        if weights == seed_study.ROOT / "assets/weights.npz":
            assert not refit
            seed = 73
        else:
            seed = int(weights.parent.name.split("-")[1])
        events.append(("evaluate", seed))
        metrics = {"dice": {"mean": seed / 100, "minimum": 0.5}, "iou": {"mean": 0.6}}
        return {
            "validation_cutoffs": {"probability": 0.33},
            "metrics": {"unet": metrics, "unet_half": metrics},
        }

    monkeypatch.setattr(seed_study, "train", train)
    monkeypatch.setattr(seed_study, "evaluate", evaluate)
    report = seed_study.study(cache, out, device="cpu", refit_original=refit)
    fitted = (73, 74, 75) if refit else (74, 75)
    assert events == [("train", seed) for seed in fitted] + [
        ("evaluate", seed) for seed in (73, 74, 75)
    ]
    assert [r["seed"] for r in report["runs"]] == [73, 74, 75]
    assert report["mean_test_dice"] == 0.74
    assert report["sample_sd_test_dice"] == 0.01
    assert json.loads((out / "seeds.json").read_text()) == report
    with pytest.raises(FileExistsError):
        seed_study.study(cache, out, "cpu")
    with pytest.raises(ValueError, match="one run per seed"):
        seed_study.summarize(report["runs"][1:])


def test_study_rejects_a_different_split(tmp_path):
    (tmp_path / "audit.json").write_text('{"split_seed": 2024}')
    with pytest.raises(ValueError, match="published split"):
        seed_study.study(tmp_path, tmp_path / "out", "cpu")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("revision", ["main", REVISION])
def test_archive_needs_matching_revision_and_contents(tmp_path, revision):
    path = tmp_path / "synthetic.zip"
    pattern = np.eye(8, dtype=np.uint8) * 255
    encoded = cv2.imencode(".png", pattern)[1].tobytes()
    with ZipFile(path, "w") as archive:
        for folder in ("Image", "Label"):
            archive.writestr(
                f"Hand-X-ray-Segmentation-Database-{revision}/Data/{folder}/toy_1.png",
                encoded,
            )
    message = (
        "differ from the pinned data" if revision == REVISION else "pinned CGMH archive"
    )
    with pytest.raises(ValueError, match=message):
        prepare(path, tmp_path / "cache")
    assert not (tmp_path / "cache").exists()


def test_released_scores_keep_original_demo_fit():
    root = seed_study.ROOT / "results"
    study = json.loads((root / "seeds.json").read_text())
    original = json.loads((root / "evaluation.json").read_text())
    row = study["runs"][0]
    assert row["seed"] == 73
    assert row["validation_cutoff"] == original["validation_cutoffs"]["probability"]
    assert row["test_dice"] == original["metrics"]["unet"]["dice"]["mean"]
    assert row["test_iou"] == original["metrics"]["unet"]["iou"]["mean"]
    assert study == seed_study.summarize(study["runs"])
