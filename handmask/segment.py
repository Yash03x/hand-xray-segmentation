"""Local foreground masks from 8-bit grayscale PNGs. For research only."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .crop import Box, bounds, crop_box
from .data import SIZE, fit_image
from .network import predict, restore
from .phantom import simulations

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ("neutral", "faint", "uneven")


def read_png(path):
    """Keep the native pixel values. Do not normalize RGB or 16-bit inputs."""
    data = Path(path).read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("expected a PNG")
    # Check the PNG header as decoders can expand lower bit depths to uint8.
    if len(data) < 33 or data[12:16] != b"IHDR" or data[24:26] != bytes([8, 0]):
        raise ValueError("expected an 8-bit, single-channel grayscale PNG")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("expected an 8-bit, single-channel grayscale PNG")
    return image


def native_box(box, field, shape):
    """Undo letterbox offsets. Round starts down and exclusive ends up."""
    h, w = shape
    gh, gw = field.bottom - field.top, field.right - field.left
    return Box(
        (box.top - field.top) * h // gh,
        (box.left - field.left) * w // gw,
        ((box.bottom - field.top) * h + gh - 1) // gh,
        ((box.right - field.left) * w + gw - 1) // gw,
    )


def project(predicted, valid, shape, padding):
    """Map one binary prediction and its padded crop back to the input grid."""
    padded = crop_box(predicted, valid, padding)
    field = bounds(valid)
    h, w = shape
    output = cv2.resize(
        predicted[field.slices].astype(np.uint8),
        (w, h),
        interpolation=cv2.INTER_NEAREST_EXACT,
    )
    box = native_box(padded, field, shape) if output.any() else Box(0, 0, h, w)
    return output * 255, box


def segment(image, net=None):
    """Return a binary uint8 mask, a Box in input coordinates and a small report."""
    x, valid, _ = fit_image(image)
    if image.min() == image.max():
        raise ValueError("no intensity variation in the input")
    threshold = json.loads((ROOT / "results/evaluation.json").read_text())[
        "validation_cutoffs"
    ]["probability"]
    padding = json.loads((ROOT / "results/crop.json").read_text())["validation"][
        "unet"
    ]["padding_pixels"]
    if net is None:
        net = restore(ROOT / "assets/weights.npz")
    scores = predict(net, x[None])[0]
    if scores.shape != x.shape or not np.isfinite(scores).all():
        raise ValueError("invalid probability map")
    mask, box = project(scores >= threshold, valid, image.shape, padding)
    report = {
        "height": image.shape[0],
        "width": image.shape[1],
        "model_grid": SIZE,
        "threshold": threshold,
        "padding_on_model_grid": padding,
        "empty_mask": not bool(mask.any()),
        "crop": asdict(box),
        "coordinates": "zero-based, bottom and right exclusive",
    }
    return mask, box, report


def save(folder, mask, report):
    """Create a private folder. Never replace an existing prediction or input."""
    ok, encoded = cv2.imencode(".png", mask)
    if not ok:
        raise ValueError("unable to encode the output mask")
    metadata = json.dumps(report, indent=2, allow_nan=False) + "\n"
    folder = Path(folder)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    (folder / "mask.png").write_bytes(encoded.tobytes())
    (folder / "region.json").write_text(metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="local 8-bit grayscale PNG")
    source.add_argument("--example", choices=EXAMPLES, help="use a simulated input")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    try:
        if args.image is not None:
            image = read_png(args.image)
        else:
            image = list(simulations())[EXAMPLES.index(args.example)][1]
        mask, _, report = segment(image)
        save(args.out, mask, report)
    except FileExistsError:
        parser.error("destination exists, choose a new directory")
    except (cv2.error, OSError):
        parser.error("could not read the input or write the prediction")
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
