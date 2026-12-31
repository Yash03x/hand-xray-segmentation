"""Train using only the training and validation splits."""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from .network import UNet, loss, predict, save


def augment(x, y, valid, rng):
    """Apply matched geometry. Alter only the input when varying exposure."""
    bs, rows, cols = x.shape
    out = np.empty((bs, 3, rows, cols), np.float32)
    for k in range(bs):
        angle = rng.uniform(-10, 10)
        M = cv2.getRotationMatrix2D(
            (cols / 2, rows / 2), angle, rng.uniform(0.93, 1.06)
        )
        M[:, 2] += rng.uniform(-6, 6, 2)
        for i, a in enumerate((x, y, valid)):
            out[k, i] = cv2.warpAffine(
                a[k],
                M,
                (cols, rows),
                flags=cv2.INTER_LINEAR if i == 0 else cv2.INTER_NEAREST,
            )
        if rng.uniform() < 0.5:
            out[k] = out[k, :, :, ::-1].copy()
    brightness = rng.uniform(-0.055, 0.055, (bs, 1, 1))
    gain = rng.uniform(0.8, 1.2, (bs, 1, 1))
    gamma = rng.uniform(0.84, 1.17, (bs, 1, 1))
    out[:, 0] = (
        np.clip(gain * (out[:, 0] / 255) ** gamma + brightness, 0, 1) * out[:, 2]
    )
    return torch.from_numpy(out)


def train(cache, out, device, epochs=32, seed=73):
    torch.set_num_threads(5)
    cv2.setNumThreads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = UNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.0001)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00018)
    train_set = dict(np.load(cache / "train.npz"))
    val = dict(np.load(cache / "validation.npz"))
    size = len(train_set["x"])
    out.mkdir(exist_ok=True, parents=True)
    count = sum(p.numel() for p in net.parameters())
    print(f"Training {count:,} parameters on {device}", flush=True)
    best = -1
    history = {
        "seed": seed,
        "epochs": epochs,
        "parameters": count,
        "device": device,
        "torch": torch.__version__,
        "history": [],
    }
    start = time.monotonic()
    for epoch in range(1, epochs + 1):
        order = rng.permutation(size)
        net.train()
        losses = []
        for start_idx in range(0, size, 12):
            ids = order[start_idx : start_idx + 12]
            data = augment(*(train_set[n][ids] for n in ("x", "y", "valid")), rng=rng)
            img, y, valid = data.to(device).split(1, 1)
            opt.zero_grad(set_to_none=True)
            cost = loss(net(img), y, valid)
            cost.backward()
            opt.step()
            losses.append(cost.detach() * len(ids))
        lr.step()
        score = predict(net, val["x"], device)
        p = (score >= 0.5) & (val["valid"] > 0)
        truth = val["y"] > 0
        dice = (
            2 * (p & truth).sum((1, 2)) / (p.sum((1, 2)) + truth.sum((1, 2)))
        ).mean()
        row = {
            "epoch": epoch,
            "loss": float(torch.stack(losses).sum().item() / size),
            "validation_dice": round(float(dice), 7),
        }
        history["history"].append(row)
        if dice > best:
            save(net, out / "weights.npz")
            best = dice
            history["best_epoch"] = epoch
        (out / "training.json").write_text(json.dumps(history, indent=2) + "\n")
        print(
            f"{epoch:02d} | loss {row['loss']:.4f} | val {dice:.5f} | best {best:.5f} | {time.monotonic() - start:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("private"))
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=32)
    args = parser.parse_args()
    train(**vars(args))
