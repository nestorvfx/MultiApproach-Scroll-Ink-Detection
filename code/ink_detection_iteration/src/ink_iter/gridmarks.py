"""`ink-iter grid-marks`: marks drawn on the iteration grid become the sheet's drawing.

You may draw on `latest/<split>/<sheet>/<short>__compare.jpg` with the drawing's colours (docs/METHOD.md: green =
certain ink, orange = very likely ink, red = no ink, blue = a whole letter), on its approaches' map panels (each
approach's first panel: A, B, C, D; the grid record's `drawable_panels`), and on the first panel (the fine-tuned A) of
an experiment's `experiments/<name>/<sheet>/<short>__ink9um_A_certain.jpg`. The rules' panels (themselves green,
orange and red; each approach's second panel) and the title bands are never read. Each panel shows the whole sheet at `compare.scale` image pixels per voxel (1/4), so a
mark's pixels map back to the sheet's grid as 4 × 4 voxel blocks. Marks on the held-out sheet are reported and
ignored: it is never labelled.

The marks are painted onto `latest/training/<sheet>/<short>__draw.png`, the drawing every later step reads
(`ink-iter labels`, `next`, `experiment`), beside any marks already there; every marked image is copied to
drawing_backups/. The grid's geometry is the one `approaches.compare_image` wrote (grid_layout; the title band's
height from the stored image, since the font set it).
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

from ink_iter import approaches, archive, config, images, iteration, labels
from ink_iter.log import log

EXPERIMENT_IMAGE = "__ink9um_A_certain.jpg"   # an experiment's 2-panel image: the fine-tuned A (read) | the rule (not)


def layout_from_image(n: int, cols: int, shape: tuple[int, int], size: tuple[int, int], scale: float) -> dict:
    """The grid's geometry (approaches.grid_layout) for n panels of a sheet of `shape`, with the title band's height
    taken from the stored image's size (the font set it); the size must match."""
    H, W = shape
    g = approaches.grid_layout([""] * n, H, W, scale=scale, cols=cols, band=0)
    band = int(round((size[1] - approaches.GAP * (g["rows"] - 1)) / g["rows"] - g["h"]))
    g = approaches.grid_layout([""] * n, H, W, scale=scale, cols=cols, band=band)
    if tuple(size) != tuple(g["size"]):
        raise ValueError(f"image {size[0]} x {size[1]} px does not match the grid's geometry {g['size']} — draw on "
                         f"the image as delivered, without resizing or cropping")
    return g


def marks_in_panels(rgb: np.ndarray, g: dict, panels: list[int], shape: tuple[int, int],
                    cfg: dict) -> tuple[labels.Marks, list]:
    """The marks on the sheet's grid from the given panels (0-based) of the grid image; per panel the pixels read."""
    H, W = shape
    out = labels.Marks.empty(shape)
    per = []
    ys = np.minimum((np.arange(H) * g["h"] / H).astype(int), g["h"] - 1)     # sheet row -> panel row
    xs = np.minimum((np.arange(W) * g["w"] / W).astype(int), g["w"] - 1)
    for i in panels:
        x, y, w, h = g["boxes"][i]
        m = labels.marks_in_rgb(rgb[y:y + h, x:x + w], cfg)
        per.append({"panel": i + 1, "partial_px": int(m.partial.sum()), "letter_px": int(m.letter.sum()),
                    "no_ink_px": int(m.no_ink.sum()), "likely_px": int(m.likely.sum())})
        if m.any():
            out = out | labels.Marks(m.partial[ys][:, xs], m.letter[ys][:, xs], m.no_ink[ys][:, xs], m.likely[ys][:, xs])
    return out, per


def _rgb(path: Path) -> np.ndarray:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    return np.asarray(Image.open(path).convert("RGB"))


def panel_marks(grid_path: Path, rec: dict, shape: tuple[int, int], cfg: dict) -> tuple[labels.Marks, list]:
    """The iteration grid: the marks on its approaches' map panels (the record's `drawable_panels`; grids made before
    it: all but the last, the rules'); per panel the pixels read, with its title."""
    rgb = _rgb(grid_path)
    g = layout_from_image(len(rec["panels"]), rec["image"]["grid"][1], shape, (rgb.shape[1], rgb.shape[0]),
                          rec["image"]["scale"])
    m, per = marks_in_panels(rgb, g, rec.get("drawable_panels", list(range(len(rec["panels"]) - 1))), shape, cfg)
    for p in per:
        p["title"] = rec["panels"][p["panel"] - 1]
    return m, per


def experiment_marks(image: Path, shape: tuple[int, int], cfg: dict) -> tuple[labels.Marks, list]:
    """An experiment's <short>__ink9um_A_certain.jpg (2 panels): the marks on its first panel, the fine-tuned A."""
    rgb = _rgb(image)
    g = layout_from_image(2, 2, shape, (rgb.shape[1], rgb.shape[0]), float(config.section("compare")["scale"]))
    m, per = marks_in_panels(rgb, g, [0], shape, cfg)
    per[0]["title"] = "A fine-tuned"
    return m, per


def _counts(p: dict) -> str:
    names = {"partial_px": "ink", "letter_px": "letter", "no_ink_px": "no ink", "likely_px": "likely"}
    return ", ".join(f"{names[k]} {p[k]} px" for k in names if p.get(k))


def transfer(sample: str, dry_run: bool = False) -> dict:
    """Runs on the GPU machine or on a local one: it reads only iterations/<sample>/ (state.json, latest/, experiments/)."""
    st = iteration.load_state(sample)
    cfg = config.section("labels")
    px_mm2 = (st["pitch_um"] / 1000) ** 2
    out = {}
    for split in ("validation", "training"):
        d = iteration.latest_dir(sample, split)
        for sd in sorted(d.glob("*/")) if d.exists() else ():
            name = sd.name
            short = archive.sheet_short(sample, name)
            grid, rec, pred = sd / f"{short}__compare.jpg", sd / f"{short}__approaches.json", sd / f"{short}__prediction.png"
            if not (grid.exists() and rec.exists() and pred.exists()):
                continue
            shape = images.load_gray(pred).shape
            sources = [(grid, panel_marks(grid, json.loads(rec.read_text(encoding="utf-8")), shape, cfg))]
            for img in sorted(iteration.paths.iterations(sample, "experiments").glob(f"*/{name}/{short}{EXPERIMENT_IMAGE}")):
                sources.append((img, experiment_marks(img, shape, cfg)))
            m = labels.Marks.empty(shape)
            found, marked = [], []
            for img, (mi, per) in sources:
                got = [p for p in per if p["partial_px"] or p["letter_px"] or p["no_ink_px"] or p["likely_px"]]
                if got:
                    m = m | mi
                    marked.append(img)
                    found += [{**p, "image": str(img.relative_to(iteration.paths.iterations(sample)))} for p in got]
            if not found:
                log(f"{short} ({split}): no marks on the grid or the experiments' images")
                continue
            where = "; ".join(f"{p['image']} panel {p['panel']} ({p['title'].split(':')[0]}): {_counts(p)}"
                              for p in found)
            if split == "validation" or name == st["holdout"]:
                log(f"{short} is the held-out sheet: its marks are ignored ({where})")
                continue
            log(f"{short}: certain ink {m.partial.sum() * px_mm2:.2f} mm², very likely {m.likely.sum() * px_mm2:.2f} mm², "
                f"no ink {m.no_ink.sum() * px_mm2:.2f} mm², whole letters {m.letter.sum() * px_mm2:.2f} mm² on the sheet's "
                f"grid from {where}")
            out[name] = {"partial_px": int(m.partial.sum()), "letter_px": int(m.letter.sum()),
                         "no_ink_px": int(m.no_ink.sum()), "likely_px": int(m.likely.sum()), "panels": found}
            if dry_run:
                continue
            bk = iteration.paths.iterations(sample, "drawing_backups", name)      # the marked images, as drawn
            bk.mkdir(parents=True, exist_ok=True)
            for img in marked:
                shutil.copy2(img, bk / f"{img.parent.parent.name + '__' if img.name.endswith(EXPERIMENT_IMAGE) else ''}"
                                  f"{img.stem}_{time.strftime('%Y%m%d_%H%M%S')}{img.suffix}")
            dp = sd / f"{short}__draw.png"
            if dp.exists():                       # the drawing's gray image; its marks are painted again with the new
                m = m | labels.read_marks(dp, shape, cfg)
                gray = np.asarray(images._pil().open(dp).convert("RGB"))[..., 0]
            else:
                gray = images.load_gray(pred)
            images.save_rgb(dp, labels.paint(gray, m))
            log(f"  -> {dp}")
    return out
