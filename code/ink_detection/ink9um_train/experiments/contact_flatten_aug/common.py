"""Shared bits of the verification scripts: the package path, the mini set's layout, window extraction, the raw batch
the curated graph receives (augment.raw_sample's fields), and small figure helpers.

The mini set (made by gap_collapse_thick.py from the depth-search archive, or any items in this layout):
    <mini>/<part>/base/surface.zarr     the item as the models read it (21 layers at 9.6 um, or 28 at 9.362 um)
    <mini>/<part>/base/valid.png
    <mini>/<part>/labels.npz            ink, scored (the held-out pixels the sentinel scores), K (the mesh layer)
    <mini>/<part>/ink.png, supervision.png   every labelled pixel (255 / 25)
    <mini>/<part>/k025, k000, ...       the same item with the real next winding moved in (gap_collapse_thick.py)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

RESULTS = HERE / "results"


def parts(mini: Path):
    return sorted(p for p in Path(mini).iterdir() if (p / "labels.npz").exists() and (p / "base").exists())


def load_item(part: Path, variant: str = "base"):
    import zarr
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    v = np.asarray(zarr.open_array(str(part / variant / "surface.zarr"), mode="r")[:])
    valid = np.asarray(Image.open(part / variant / "valid.png")) > 0
    z = np.load(part / "labels.npz")
    ink = np.asarray(Image.open(part / "ink.png")) > 0
    sup = np.asarray(Image.open(part / "supervision.png")) > 0
    return v, valid[:v.shape[1], :v.shape[2]], ink, sup, int(z["K"])


def windows(mini: Path, n: int, seed: int = 0, size: int = 256, depth: int = 17, jitter: int = 2, need_ink=True):
    """n training-like windows: (n, depth, size, size) uint8, ink / sup (n, size, size) bool, info. The window is the
    item's depth-centred `depth` layers shifted by U{-jitter..jitter} (the recipe's 17-of-21 jitter), at a random place
    fully inside the volume with at least half of it supervised (and some ink when need_ink)."""
    rng = np.random.default_rng(seed)
    items = [load_item(p) for p in parts(mini)]
    names = [p.name for p in parts(mini)]
    imgs, inks, sups, info = [], [], [], []
    tries = 0
    while len(imgs) < n and tries < 200 * n:
        tries += 1
        k = int(rng.integers(len(items)))
        v, valid, ink, sup, K = items[k]
        L, H, W = v.shape
        if H < size or W < size:
            continue
        y, x = int(rng.integers(0, H - size + 1)), int(rng.integers(0, W - size + 1))
        sl = (slice(y, y + size), slice(x, x + size))
        if not valid[sl].all() or sup[sl].mean() < 0.5 or (need_ink and ink[sl].mean() < 0.05):
            continue
        j = int(rng.integers(-jitter, jitter + 1))
        z0 = K - depth // 2 + j
        if z0 < 0 or z0 + depth > L:
            continue
        w = v[z0:z0 + depth, y:y + size, x:x + size]
        if (w == 0).any():
            continue
        imgs.append(w)
        inks.append(ink[sl])
        sups.append(sup[sl])
        info.append({"part": names[k], "y": y, "x": x, "z0": z0, "K": K, "mesh_in_window": K - z0})
    return np.stack(imgs), np.stack(inks), np.stack(sups), info


def raw_batch(imgs, inks, sups, device="cuda", slabs: int = 3):
    """The fields augment.raw_sample gives the curated graph, batched: image_u8 (B, 1, Z, Y, X), norm_const (B, 4)
    from the official constants, valid_box (whole windows), ink_slabs / sup_slabs (B, slabs, Y, X) uint8."""
    import torch

    from ink9um_train import augment

    B, Z, Y, X = imgs.shape
    const = torch.tensor([augment.normalization_constants(w) for w in imgs], dtype=torch.float64)
    box = torch.tensor([[0, Z, 0, Y, 0, X]] * B, dtype=torch.int64)
    ink = torch.from_numpy(np.repeat(inks[:, None].astype(np.uint8), slabs, 1))
    sup = torch.from_numpy(np.repeat(sups[:, None].astype(np.uint8), slabs, 1))
    return {"image_u8": torch.from_numpy(imgs)[:, None].to(device), "norm_const": const.to(device),
            "valid_box": box.to(device), "ink_slabs": ink.to(device), "sup_slabs": sup.to(device),
            "is_unlabeled": torch.zeros(B, dtype=torch.bool, device=device)}


def xsec(vol, row: int, scale: int = 6, mark: int | None = None, ink_row=None):
    """A depth cross-section (depth vertical, toward the scroll axis up, `scale`x in depth) through `row`; the mesh
    layer marked at the left edge, the row's ink as a bar on top."""
    v = np.asarray(vol[:, row, :]).astype(np.float32)
    im = np.repeat(v[::-1], scale, axis=0)
    im = np.clip(im, 0, 255).astype(np.uint8)
    if mark is not None:
        r0 = (v.shape[0] - 1 - mark) * scale
        im[r0:r0 + scale, :5] = 255
    if ink_row is not None:
        bar = np.where(ink_row[None, :], 255, 40).astype(np.uint8).repeat(4, 0)
        im = np.concatenate([bar, np.full((2, im.shape[1]), 0, np.uint8), im])
    return im


def stack_rows(rows, titles, width=None, font_size=14):
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size)
    except Exception:  # noqa: BLE001
        font = ImageFont.load_default()
    width = width or max(r.shape[1] for r in rows)
    out = []
    for r, t in zip(rows, titles):
        r = np.pad(r, ((0, 0), (0, width - r.shape[1])), constant_values=255) if r.shape[1] < width else r[:, :width]
        head = Image.new("L", (width, font_size + 8), 255)
        ImageDraw.Draw(head).text((4, 3), t, fill=0, font=font)
        out += [np.asarray(head), r, np.full((6, width), 255, np.uint8)]
    return np.concatenate(out, 0)
