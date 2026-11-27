"""Marks drawn on a sheet's second grid (`<short>__tta.jpg`, ink-iter tta) -> the sheet's drawing, as grid-marks does
for the main grid (2026-10-25, marks drawn on site1s2's iteration-1 TTA grid: "extract what I have drawn").

Only the map panels are read (AM, AU, BU, CU, DU: panels 1, 3, 5, 7, 9); the labels panels and "All" are themselves
green / red and never read. The grid's geometry comes from the grid's record (`__tta.json`, made by tta.grid) and the
image's size, as gridmarks.layout_from_image.

  --preview DIR  (default) write the new marks, the drawing they join and the labels they give into DIR, change nothing
  --apply        add the marks to latest/training/<sheet>/<short>__draw.png (the old drawing backed up first)

usage: python development/tta_grid_marks.py <sample> <sheet short> <marked __tta.jpg> --record <its __tta.json>
       [--preview DIR | --apply]
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from ink_iter import approaches, archive, config, gridmarks, images, iteration, labels, paths
from ink_iter.log import log

MAP_PANELS = [0, 2, 4, 6, 8]          # AM, AU, BU, CU, DU maps (0-based); 1, 3, 5, 7, 9 their labels, 10 "All"


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("sample"); a.add_argument("sheet"); a.add_argument("image")
    a.add_argument("--record", required=True)
    a.add_argument("--preview", default=None); a.add_argument("--apply", action="store_true")
    o = a.parse_args()
    config.use_sample(o.sample)
    st = iteration.load_state(o.sample)
    sc = archive.load(o.sample)
    s = sc.sheet(o.sheet)
    if s.name == st["holdout"]:
        raise SystemExit(f"{s.short} is the held-out sheet: never labelled")
    cl = config.section("labels")
    px_mm2 = (st["pitch_um"] / 1000) ** 2
    valid = iteration._valid(o.sample, s)
    blank = iteration._blank(o.sample, s)
    blank = blank if blank is not None else np.zeros_like(valid)
    rec = json.loads(Path(o.record).read_text(encoding="utf-8"))
    rgb = gridmarks._rgb(Path(o.image))
    names = [x for x in rec["panels"] if x != "All"]
    n = 2 * len(names) + ("All" in rec["panels"])                   # map + labels per panel, and "All"
    g = approaches.grid_layout([""] * n, *valid.shape, scale=rec["image"]["scale"], cols=rec["image"]["grid"][1],
                               band=rec["image"]["band"])          # the band as the grid recorded it
    if tuple(g["size"]) != (rgb.shape[1], rgb.shape[0]):
        raise SystemExit(f"image {rgb.shape[1]} x {rgb.shape[0]} px does not match the grid's geometry {g['size']}: "
                         "draw on the image as delivered, without resizing or cropping")
    new, per = gridmarks.marks_in_panels(rgb, g, MAP_PANELS, valid.shape, cl)
    for p in per:
        p["title"] = names[MAP_PANELS.index(p["panel"] - 1)]
    mm = lambda x: round(float(x.sum()) * px_mm2, 3)
    for p in per:
        if p["partial_px"] or p["letter_px"] or p["no_ink_px"] or p["likely_px"]:
            log(f"{s.short}: panel {p['title']}: {gridmarks._counts(p)} (image pixels)")
    dp = iteration.draw_path(o.sample, s)
    old = labels.read_marks(dp, valid.shape, cl) if dp.exists() else labels.Marks.empty(valid.shape)
    both = old | new
    out = {"new": {"green": mm(new.partial), "blue": mm(new.letter), "red": mm(new.no_ink), "orange": mm(new.likely)},
           "drawing_before": {"green": mm(old.partial), "blue": mm(old.letter), "red": mm(old.no_ink),
                              "orange": mm(old.likely)},
           "overlap_with_before": {"ink": mm(new.ink & old.ink), "red": mm(new.no_ink & old.no_ink),
                                   "new_ink_on_old_red": mm(new.ink & old.no_ink),
                                   "new_red_on_old_ink": mm(new.no_ink & old.ink)},
           "panels": [p for p in per if p["partial_px"] or p["letter_px"] or p["no_ink_px"] or p["likely_px"]]}
    for key, m in (("labels_new_only", new), ("labels_combined", both)):   # drawn labels alone, as training sees them
        lab, sup, stats = labels.compile_labels(m, valid, blank, st["pitch_um"], cl)
        out[key] = {k: stats[k] for k in ("ink_partial_mm2", "ink_letter_mm2", "no_ink_red_mm2", "no_ink_letter_box_mm2",
                                          "ignored_band_mm2", "ink_mm2", "no_ink_mm2", "supervised_mm2") if k in stats}
        if o.preview:
            d = Path(o.preview)
            d.mkdir(parents=True, exist_ok=True)
            view = labels.training_view(images.load_gray(paths.data("renders", o.sample, s.name, "ct_surface.png")),
                                        lab, sup)
            images.save_rgb(d / f"{s.short}__{key}.png", view)
    log(json.dumps(out, indent=1))
    if o.preview:
        d = Path(o.preview)
        gray = images.load_gray(paths.data("renders", o.sample, s.name, "ct_surface.png"))
        images.save_rgb(d / f"{s.short}__marks_new.png", labels.paint(gray, new))
        images.save_rgb(d / f"{s.short}__marks_combined.png", labels.paint(gray, both))
        (d / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    if o.apply:
        bk = paths.iterations(o.sample, "drawing_backups", s.name)
        bk.mkdir(parents=True, exist_ok=True)
        if dp.exists():
            shutil.copy2(dp, bk / f"{dp.stem}_{time.strftime('%Y%m%d_%H%M%S')}_before_tta_marks{dp.suffix}")
            gray = np.asarray(images._pil().open(dp).convert("RGB"))[..., 0]
        else:
            gray = images.load_gray(iteration.latest_dir(o.sample, "training", s) / f"{s.short}__prediction.png")
        images.save_rgb(dp, labels.paint(gray, both))
        log(f"  -> {dp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
