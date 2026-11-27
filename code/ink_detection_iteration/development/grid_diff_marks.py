"""Marks drawn anywhere on an iteration grid -> the sheet's drawing, found as the difference from the grid as delivered.

`ink-iter grid-marks` reads marks by colour on the map panels only: on the rules panels and F the automatic labels are
themselves green, orange and red. Drawn over them (2026-10-13: "even over auto labels"), the marks are told
apart by comparing the drawn grid with the grid as delivered (history/iter_NN/<split>/<sheet>/<short>__compare.jpg):
only pixels whose colour changed by more than THRESHOLD in some channel, in a change of at least
MIN_CHANGE_PX pixels, are read, on every panel, with the drawing's
colours (labels.marks_in_rgb: green = certain ink, blue = a whole letter, red = no ink, orange = very likely). Each
panel shows the whole sheet at the grid's scale, so its marks map back to the sheet as gridmarks does. A mark drawn
over the same colour (green over an approach's green) leaves no difference; it is already that label.

Writes latest/training/<sheet>/<short>__draw.png (A's map in gray + the marks, the drawing every later step reads; any
marks already there are kept, combined by labels.Marks.__or__: ink wins over red, a stroke green before and blue now
is blue), <short>__draw_from_grid.json (per panel the pixels read, the areas), and copies the
drawn grid to drawing_backups/<sheet>/ (latest/ is replaced by the next iteration).

    PYTHONPATH=src python development/grid_diff_marks.py <sample> <sheet name> [--k 0] [--threshold 40]

An experiment's drawing (--drawn <grid file> --out <folder>): the marks of a grid drawn anywhere (e.g. a copy of the
held-out sheet's grid in an experiment folder, 2026-10-22: "validation sheet as training"), against the
delivered grid of its split (--split validation for the held-out sheet, which needs --experiment-holdout: the main
sample's held-out sheet stays unlabelled; only the experiment trains on it), written into --out (<short>__draw.png,
<short>__draw_from_grid.json); latest/ and drawing_backups/ untouched.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time

import numpy as np

from ink_iter import config, gridmarks, images, iteration, labels, paths

THRESHOLD = 40                                    # a changed pixel: more than this in some channel ...
MIN_CHANGE_PX = 30                                # ... in a connected change of more pixels: re-saving a JPEG
                                                  # leaves specks of <= 20 px (up to 64 off) at the rules'
                                                  # sharp colour edges; a brush stroke is hundreds of px


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("sample")
    a.add_argument("sheet")
    a.add_argument("--k", type=int, default=0, help="the iteration whose delivered grid the drawing was made on")
    a.add_argument("--threshold", type=int, default=THRESHOLD)
    a.add_argument("--drawn", default=None, help="the drawn grid (default latest/training/<sheet>/<short>__compare.jpg)")
    a.add_argument("--out", default=None, help="an experiment folder for the drawing (with --drawn)")
    a.add_argument("--split", default="training", choices=("training", "validation"))
    a.add_argument("--experiment-holdout", action="store_true",
                   help="read marks on the held-out sheet, for an experiment that trains on it (with --out)")
    o = a.parse_args()
    from PIL import Image
    from pathlib import Path

    Image.MAX_IMAGE_PIXELS = None
    st = iteration.load_state(o.sample)
    sheet = next(s for s in iteration.archive.load(o.sample).sheets if o.sheet in (s.name, s.short))
    if sheet.name == st["holdout"] and not (o.experiment_holdout and o.out):
        raise SystemExit(f"{sheet.short} is the held-out sheet: never labelled (an experiment: --experiment-holdout "
                         f"--out <its folder>)")
    if bool(o.drawn) != bool(o.out):
        raise SystemExit("--drawn and --out go together")
    short = sheet.short
    ld = Path(o.out) if o.out else iteration.latest_dir(o.sample, "training", sheet)
    hd = iteration.history_dir(o.sample, o.k, o.split, sheet)
    drawn_file = Path(o.drawn) if o.drawn else ld / f"{short}__compare.jpg"
    drawn = np.asarray(Image.open(drawn_file).convert("RGB"))
    orig = np.asarray(Image.open(hd / f"{short}__compare.jpg").convert("RGB"))
    if drawn.shape != orig.shape:
        raise SystemExit(f"the drawn grid {drawn.shape} is not the delivered grid's size {orig.shape}")
    changed = np.abs(drawn.astype(np.int16) - orig.astype(np.int16)).max(-1) > o.threshold
    from scipy import ndimage

    lab, _ = ndimage.label(changed, structure=np.ones((3, 3), bool))
    sizes = np.bincount(lab.ravel())
    changed &= (sizes >= MIN_CHANGE_PX)[lab] & (lab > 0)                     # JPEG specks out, strokes whole
    only = np.where(changed[..., None], drawn, 128).astype(np.uint8)          # unchanged pixels: neutral gray
    rec = json.loads((hd / f"{short}__approaches.json").read_text(encoding="utf-8"))
    pred = (hd if o.out else ld) / f"{short}__prediction.png"
    shape = images.load_gray(pred).shape
    g = gridmarks.layout_from_image(len(rec["panels"]), rec["image"]["grid"][1], shape,
                                    (drawn.shape[1], drawn.shape[0]), rec["image"]["scale"])
    cfg = config.section("labels")
    m, per = gridmarks.marks_in_panels(only, g, list(range(len(rec["panels"]))), shape, cfg)
    for p in per:
        p["title"] = rec["panels"][p["panel"] - 1][:60]
    dp = ld / f"{short}__draw.png"
    if dp.exists():
        m = m | labels.read_marks(dp, shape, cfg)
    if o.out:                                                     # an experiment's drawing: kept where it was drawn
        kept = drawn_file
    else:
        bk = paths.iterations(o.sample, "drawing_backups", sheet.name)
        bk.mkdir(parents=True, exist_ok=True)
        kept = bk / f"{short}__compare_drawn_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
        shutil.copy2(drawn_file, kept)
    images.save_rgb(dp, labels.paint(images.load_gray(pred), m))
    px = (st["pitch_um"] / 1000) ** 2
    out = {"drawn_grid": str(kept), "delivered_grid": str(hd / f"{short}__compare.jpg"),
           "threshold": o.threshold, "changed_px": int(changed.sum()),
           "panels": [p for p in per if p["partial_px"] or p["letter_px"] or p["no_ink_px"] or p["likely_px"]],
           "certain_ink_mm2": round(float(m.partial.sum()) * px, 3), "whole_letters_mm2": round(float(m.letter.sum()) * px, 3),
           "no_ink_mm2": round(float(m.no_ink.sum()) * px, 3), "very_likely_mm2": round(float(m.likely.sum()) * px, 3)}
    (ld / f"{short}__draw_from_grid.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
