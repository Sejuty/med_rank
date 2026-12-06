"""Stream PNGs out of a .tar.gz, shrink them, and write them into the memmap.

The memmap is uint8, shape (n_images, size, size), row = CSV row. Images are
converted to 8-bit greyscale and resized with area averaging (PIL BOX)."""

import io
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

BATCH = 256


def open_memmap(path, n, size, mode=None):
    path = Path(path)
    if mode is None:
        mode = "r+" if path.exists() else "w+"
    return np.memmap(path, dtype=np.uint8, mode=mode, shape=(n, size, size))


def to_grey_square(data, size):
    """PNG bytes -> (size, size) uint8. Handles 8-bit, 16-bit and RGBA."""
    img = Image.open(io.BytesIO(data))
    if img.mode in ("I;16", "I;16B", "I"):
        arr = np.asarray(img, dtype=np.float32)
        lo, hi = arr.min(), arr.max()
        arr = (arr - lo) / max(hi - lo, 1.0) * 255.0
        img = Image.fromarray(arr.astype(np.uint8))
    else:
        img = img.convert("L")
    if img.size != (size, size):
        img = img.resize((size, size), Image.Resampling.BOX)
    return np.asarray(img, dtype=np.uint8)


def _decode_batch(items, size):
    return [(row, to_grey_square(data, size)) for row, data in items]


def process_part(cfg, paths, archive, meta, workers=6):
    """Returns the memmap rows written."""
    size = cfg["data"]["image_size"]
    rows = dict(zip(meta["image_id"], meta["row"]))
    mm = open_memmap(paths.images, len(meta), size)
    written, batch, futures = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool, \
            tarfile.open(archive, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".png"):
                continue
            name = Path(member.name).name
            if name not in rows:
                raise SystemExit(f"{name} in archive but not in the label CSV")
            batch.append((rows[name], tar.extractfile(member).read()))
            if len(batch) == BATCH:
                futures.append(pool.submit(_decode_batch, batch, size))
                batch = []
            if len(futures) >= 2 * workers:      # bound memory use
                written += _drain(futures[:workers], mm)
                futures = futures[workers:]
        if batch:
            futures.append(pool.submit(_decode_batch, batch, size))
        written += _drain(futures, mm)
    mm.flush()
    return written


def _drain(futures, mm):
    rows = []
    for f in futures:
        for row, arr in f.result():
            mm[row] = arr
            rows.append(row)
    return rows


def available_path(paths):
    return paths.processed / "available.npy"


def mark_available(paths, n, rows):
    p = available_path(paths)
    ok = np.load(p) if p.exists() else np.zeros(n, dtype=bool)
    ok[np.asarray(rows, dtype=int)] = True
    np.save(p, ok)


def available_rows(cfg, paths, meta):
    """Boolean mask over CSV rows: image written to the memmap."""
    p = available_path(paths)
    if not p.exists() or not paths.images.exists():
        return np.zeros(len(meta), dtype=bool)
    return np.load(p)


def report(cfg, paths, meta):
    ok = available_rows(cfg, paths, meta)
    print(f"images available: {ok.sum()} / {len(meta)}")
    if ok.sum() == len(meta):
        print("all images present")
