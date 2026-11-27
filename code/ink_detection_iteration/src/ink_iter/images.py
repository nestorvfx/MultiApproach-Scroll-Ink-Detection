"""Image helpers. Every image a label can be drawn on is grayscale (or the label colours where labels are), so a
coloured pixel can only be a label mark. One colour scheme everywhere (drawings, the grids' rules panel, the training
views): green = certain ink, orange = very likely ink, red = no ink; blue = a whole letter (drawings only)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

GREEN = (0, 200, 0)             # certain ink
ORANGE = (255, 140, 0)          # very likely ink
RED = (255, 0, 0)               # no ink
BLUE = (0, 100, 255)            # a whole letter (drawings only)


def _pil():
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    return Image


def percentiles(img: np.ndarray, valid: np.ndarray, lo: float = 0.5, hi: float = 99.5) -> tuple[float, float]:
    v = img[valid]
    if not v.size:
        return 0.0, 1.0
    a, b = np.percentile(v[:: max(1, v.size // 2_000_000)], [lo, hi])
    return float(a), float(max(b, a + 1e-6))


def stretch(img: np.ndarray, valid: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Linear stretch of [lo, hi] to [0, 255]; 0 where not valid."""
    out = np.clip((img.astype(np.float32) - lo) / (hi - lo), 0, 1) * 255 + 0.5
    return np.where(valid, out, 0).astype(np.uint8)


def _save(im, path: Path, **kw) -> None:
    """Written to a temporary file beside it, then swapped into place; on Windows a file someone else holds for a moment
    (a viewer, the indexer, a virus scan) refuses both, so up to 10 tries 0.5 s apart."""
    import os
    import time

    tmp = path.with_name(f".{path.stem}.part{path.suffix}")
    for i in range(10):
        try:
            im.save(tmp, **kw)
            os.replace(tmp, path)
            return
        except OSError:
            if i == 9:
                raise
            time.sleep(0.5)


def save_gray(path: Path, a: np.ndarray) -> None:
    """8-bit grayscale: PNG (lossless), or JPEG (quality 90) when path ends in .jpg — for images only looked at."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    im = _pil().fromarray(np.ascontiguousarray(a.astype(np.uint8)))
    if path.suffix.lower() in (".jpg", ".jpeg"):
        _save(im, path, quality=90)
    else:
        _save(im, path, optimize=False, compress_level=6)


def save_rgb(path: Path, a: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _save(_pil().fromarray(np.ascontiguousarray(a.astype(np.uint8)), "RGB"), path, optimize=False, compress_level=6)


def load_gray(path: Path) -> np.ndarray:
    return np.asarray(_pil().open(path).convert("L"))


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(_pil().open(path).convert("RGB"))


def overlay(ct: np.ndarray, pred: np.ndarray, valid: np.ndarray, strength: float = 0.8) -> np.ndarray:
    """The CT surface view darkened where ink is predicted: ink reads as dark strokes on the papyrus texture."""
    out = ct.astype(np.float32) * (1 - strength * pred.astype(np.float32) / 255)
    return np.where(valid, out + 0.5, 0).astype(np.uint8)


def _font(size: int):
    from PIL import ImageFont

    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def with_scale_bar(img, pitch_um: float, mm: float = 10.0, scale: float = 1.0):
    """A PIL image with a `mm` scale bar (white on black) in its lower left corner; `scale` = displayed px per
    native px (downscaled previews)."""
    from PIL import ImageDraw

    img = img.convert("RGB")
    d = ImageDraw.Draw(img)
    length = mm * 1000 / pitch_um * scale
    if length > 0.8 * img.width:
        mm = 5.0 if mm > 5 else 1.0
        length = mm * 1000 / pitch_um * scale
    h = max(4, int(img.height * 0.006))
    x0, y0 = int(img.width * 0.02), img.height - int(img.height * 0.03) - h
    pad = max(2, h // 2)
    fs = max(10, int(h * 3))
    d.rectangle([x0 - pad, y0 - fs - 2 * pad, x0 + length + pad, y0 + h + pad], fill=(0, 0, 0))
    d.rectangle([x0, y0, x0 + length, y0 + h], fill=(255, 255, 255))
    d.text((x0, y0 - fs - pad), f"{mm:g} mm", fill=(255, 255, 255), font=_font(fs))
    return img


def titled(img, title: str, width: int):
    """img scaled to `width` with a title band above it (a montage tile)."""
    from PIL import ImageDraw

    Image = _pil()
    k = width / img.width
    body = img.convert("RGB").resize((width, max(1, int(img.height * k))), Image.BILINEAR)
    fs = max(12, width // 40)
    tile = Image.new("RGB", (width, body.height + fs + 12), (255, 255, 255))
    tile.paste(body, (0, fs + 12))
    ImageDraw.Draw(tile).text((6, 4), title, fill=(0, 0, 0), font=_font(fs))
    return tile


def montage(tiles: list, cols: int, gap: int = 8):
    Image = _pil()
    rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
    w = sum(t.width for t in rows[0]) + gap * (cols - 1)
    h = sum(max(t.height for t in r) for r in rows) + gap * (len(rows) - 1)
    out = Image.new("RGB", (w, h), (255, 255, 255))
    y = 0
    for r in rows:
        x = 0
        for t in r:
            out.paste(t, (x, y))
            x += t.width + gap
        y += max(t.height for t in r) + gap
    return out


def preview(panels: list[tuple[str, np.ndarray]], pitch_um: float, path: Path, max_width: int = 2400,
            cols: int | None = None) -> None:
    """Panels side by side, `cols` per row (default all), each downscaled to fit max_width, titled, with a 1 cm scale
    bar on the first; saved as JPEG (quality 90) when path ends in .jpg — previews are for looking, never for drawing."""
    Image = _pil()
    n = cols or len(panels)
    w = max(200, (max_width - 8 * (n - 1)) // n)
    tiles = []
    for i, (title, a) in enumerate(panels):
        im = Image.fromarray(a) if a.ndim == 2 else Image.fromarray(a, "RGB")
        k = w / im.width
        if i == 0:
            im = with_scale_bar(im.resize((w, max(1, int(im.height * k))), Image.BILINEAR), pitch_um, scale=k)
            tiles.append(titled(im, title, w))
        else:
            tiles.append(titled(im, title, w))
    m = montage(tiles, cols=n)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if Path(path).suffix.lower() in (".jpg", ".jpeg"):
        m.save(path, quality=90)
    else:
        m.save(path)
