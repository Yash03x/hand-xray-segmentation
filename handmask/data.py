"""Read a pinned, local CGMH archive without extracting or publishing filenames."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np

REVISION = "95067577f0d6121e85c31ea5b7b681b6be0c5db9"
PAIRS_SHA256 = "e4fd1676ffb6e5e4f4d762a125624e2d958bdddc5d4d4f72a47fcdf6e585e23b"
SIZE = 256
SPLIT_SEED = 2023
SPLITS = ("train", "validation", "test")


def pairs(paths):
    """Match complete basenames, never directory positions or partial stems."""
    files = {"Image": {}, "Label": {}}
    for path in paths:
        p = PurePosixPath(path)
        kind = p.parent.name
        if (
            p.suffix.lower() != ".png"
            or kind not in files
            or p.parent.parent.name != "Data"
        ):
            continue
        if p.name in files[kind]:
            raise ValueError(f"duplicate basename in {kind}")
        files[kind][p.name] = path
    x, y = files["Image"], files["Label"]
    names = sorted(x.keys() & y.keys())
    counts = {
        "images": len(x),
        "labels": len(y),
        "matched": len(names),
        "image_only": len(x) - len(names),
        "label_only": len(y) - len(names),
        "positional_matches": sum(a == b for a, b in zip(sorted(x), sorted(y))),
    }
    return [(name, x[name], y[name]) for name in names], counts


def split_groups(names):
    """Use the repeated prefix as a grouping proxy. Its semantics are not verified."""
    prefixes = [n.split("_")[0] for n in names]
    if any("_" not in n or not n.split("_")[0] for n in names):
        raise ValueError("missing group prefix")
    groups = sorted(set(prefixes))
    np.random.default_rng(SPLIT_SEED).shuffle(groups)
    number = {p: i for i, p in enumerate(groups)}
    g = np.array([number[p] for p in prefixes], dtype=np.int32)
    a = int(0.70 * len(groups))
    b = a + math.ceil((len(groups) - a) / 2)
    split = np.where(g < a, 0, np.where(g < b, 1, 2)).astype(np.uint8)
    return g, split


def fit_image(image, size=SIZE):
    """Use exactly the same area resampling and padding in training and inference."""
    if image.ndim != 2 or image.size == 0 or image.dtype != np.uint8:
        raise ValueError("expected nonempty 8-bit grayscale pixels")
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise ValueError("expected a positive grid size")
    h, w = image.shape
    scale = size / max(h, w)
    rows, cols = max(1, round(h * scale)), max(1, round(w * scale))
    top, left = (size - rows) // 2, (size - cols) // 2
    area = np.s_[top : top + rows, left : left + cols]
    x, valid = np.zeros((2, size, size), np.uint8)
    x[area] = cv2.resize(image, (cols, rows), interpolation=cv2.INTER_AREA)
    valid[area] = 1
    return x, valid, area


def letterbox(image, mask, size=SIZE):
    if image.ndim != 2 or image.shape != mask.shape:
        raise ValueError("mismatched image and mask dimensions")
    if np.any((mask != 0) & (mask != 255)) or not np.any(mask) or np.all(mask):
        raise ValueError("expected a nontrivial binary mask")
    x, valid, area = fit_image(image, size)
    rows, cols = x[area].shape
    y = np.zeros_like(x)
    y[area] = cv2.resize(mask, (cols, rows), interpolation=cv2.INTER_NEAREST) // 255
    return x, y, valid


def prepare(archive, cache):
    cv2.setNumThreads(1)
    with ZipFile(archive) as z:
        records, audit = pairs(z.namelist())
        if not records:
            raise ValueError("no matching files")
        prefix = f"Hand-X-ray-Segmentation-Database-{REVISION}/Data/"
        if not all(p.startswith(prefix) for _, x, y in records for p in (x, y)):
            raise ValueError("expected the pinned CGMH archive from the README")
        names = [rec[0] for rec in records]
        groups, split = split_groups(names)
        audit.update(
            {
                "archive_matches_revision_prefix": True,
                "size": SIZE,
                "split_seed": SPLIT_SEED,
                "groups": int(np.unique(groups).size),
                "splits": {
                    key: {
                        "pairs": int((split == i).sum()),
                        "groups": int(np.unique(groups[split == i]).size),
                    }
                    for i, key in enumerate(SPLITS)
                },
            }
        )
        # Bind each sorted name (used for grouping) to the PNGs it names.
        # ZIP compression, timestamps and member order may vary on download.
        digest = sha256()

        def read(path, mode):
            png = z.read(path)
            digest.update(len(png).to_bytes(8, "big"))
            digest.update(png)
            decoded = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), mode)
            if decoded is None:
                raise ValueError("could not decode PNG")
            return decoded

        arrays = np.empty((len(records), 3, SIZE, SIZE), dtype=np.uint8)
        for i, (name, image, mask) in enumerate(records):
            digest.update(name.encode() + b"\0")
            arrays[i] = letterbox(
                read(image, cv2.IMREAD_GRAYSCALE), read(mask, cv2.IMREAD_UNCHANGED)
            )
        if digest.hexdigest() != PAIRS_SHA256:
            raise ValueError("matched CGMH files differ from the pinned data")
        x, y, valid = arrays.transpose(1, 0, 2, 3)
        # Duplicate pixels across splits can give overly optimistic results.
        seen = {}
        for img, part in zip(x, split):
            if seen.setdefault(img.tobytes(), part) != part:
                raise ValueError("the same input appears across splits")
        audit["unique_resized_inputs"] = len(seen)
    cache.mkdir(exist_ok=True, parents=True)
    for i, name in enumerate(SPLITS):
        idx = np.flatnonzero(split == i)
        np.savez(
            cache / (name + ".npz"),
            x=x[idx],
            y=y[idx],
            valid=valid[idx],
            group=groups[idx],
        )
    (cache / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("private"))
    args = parser.parse_args()
    prepare(args.archive, args.cache)
