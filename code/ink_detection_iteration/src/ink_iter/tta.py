"""The optional second grid (`<short>__tta.jpg`, config `tta`; off by default, made by `ink-iter tta`): approaches read
through 20 test-time views (forward only) and combined (docs/METHOD.md §5.1; the measurements:
../ink_detection/ink9um_train/experiments/tta20/README.md).

    AM   A's 20 views averaged (their mean probability), green ≥ 0.715, red ≤ 0.28 (A's)
    AU   A's 20 views, the union of their rules: green where any view (at A's own green) marks green, red where any
         marks red and none marks green
    BU, CU, DU   the same union of B's, C's and D's 20 views, each at its approach's own thresholds

    All  (config tta.union_panel) one panel: every reading above's green and red together on the CT surface,
         magenta where one marks green and another red

Green and red are shaded by agreement (light = 1, darkest = SHADES or more): how many of the source's views mark the
pixel (AM: A's views); in All the panels' view counts summed and divided by the number of panels (at least 1).
Magenta where green and red votes meet on a pixel, its shade the weaker side's: min(green shade, red shade).

Each panel pair is the reading's map (AM: the mean; the unions: the per-pixel maximum of the 20 views; shown as every
grid map is, its within-sheet rank) and its green and red on the CT surface (no orange).

Maps: per source approach one inference of its 20 views (ink9um_infer.py, forward only) with the model iteration k
shows for it (as stored in iteration 0, its newest fine-tune later), reduced per sheet to what the panels read and
deleted: history/iter_k/_sheets/<sheet>/tta/<label>.npz holds `mean`, `max` (float16), `green_n`, `red_n` (uint8: how
many views mark each pixel green / red at the approach's own thresholds) and <label>.json the views, checkpoint and
thresholds. A change of views, model or thresholds needs `ink-iter tta` again.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ink_iter import approaches, archive, config, images, iteration, paths
from ink_iter.log import log


def _sources() -> list[str]:
    """The approaches whose 20-view reading the panels need (A for AM and AU, B, C, D for their unions)."""
    return list(dict.fromkeys(p["of"] for p in config.section("tta")["panels"]))


def tta_dir(sample: str, k: int, sheet: archive.Sheet) -> Path:
    return iteration.outputs_dir(sample, k, sheet) / "tta"


def _model(st: dict, k: int, ap: dict) -> tuple[Path | None, int]:
    """The weights iteration k shows for approach `ap`: its newest fine-tune up to k, else the approach as stored
    (None)."""
    for j in range(k, 0, -1):
        if ap["label"] in iteration.fine_tuned(st, j):
            return Path(iteration.fine_tune_record(st, j, ap["label"])["checkpoint"]), j
    return None, 0


def tiers(p: np.ndarray, own: np.ndarray, pitch_um: float, green: float, red: float) -> tuple[np.ndarray, np.ndarray]:
    """An approach's rules on a probability map (approaches.certain_tiers without orange): green = smoothed (its
    smooth_mm, over the sheet's own surface) at or above `green`; red = its maximum within ± no_ink_radius_mm at or
    below `red`, with config compare.rules_min_surface of that window on the surface."""
    from scipy import ndimage

    c = config.section("compare")
    cc = c["certain"]
    sig = float(cc["smooth_mm"]) * 1000 / pitch_um
    pv = np.where(own, p, 0).astype(np.float32)
    sm = ndimage.gaussian_filter(pv, sig) / np.maximum(ndimage.gaussian_filter(own.astype(np.float32), sig), 1e-6)
    size = 2 * int(round(float(cc["no_ink_radius_mm"]) * 1000 / pitch_um)) + 1
    mx = ndimage.maximum_filter(pv, size=size)
    on = ndimage.uniform_filter(own.astype(np.float32), size=size)
    g = (sm >= green) & own
    r = (mx <= red) & own & (on >= float(c.get("rules_min_surface", 0.5))) & ~g
    return g, r


def make_maps(sample: str, k: int, sheets: list[str] | None = None) -> None:
    """Every source approach's 20 views on every sheet (or the sheets named, short or full names), reduced to
    tta/<label>.npz (kept maps are not read again)."""
    st = iteration.load_state(sample)
    sc = archive.load(sample)
    views = list(config.section("tta")["views"])
    names = set(sheets or [])
    sheets = [e.sheet for e in iteration.entries(st, sc) if not (e.split == "training" and e.masked)
              and (not names or e.sheet.short in names or e.sheet.name in names)]
    if names and len(sheets) != len(names):
        raise SystemExit(f"--sheets: {sorted(names)}; found {[s.short for s in sheets]} in the split")
    for label in _sources():
        ap = approaches.approach(label)
        ck, j = _model(st, k, ap)
        ckpt = str(ck or approaches.stored_checkpoint(ap))
        todo = []
        for s in sheets:
            rec = tta_dir(sample, k, s) / f"{label}.json"
            if rec.exists() and json.loads(rec.read_text()).get("checkpoint") == ckpt \
                    and json.loads(rec.read_text()).get("views") == views:
                continue
            todo.append(s)
        if not todo:
            log(f"{label}: 20-view maps already made for iteration {k}")
            continue
        raw = paths.runs(sample, "tta_raw", f"iter_{k:02d}")
        renders = [{"id": s.short, "dir": str(paths.data("renders", sample, s.name)),
                    "surface_layer": int(json.loads(paths.data("renders", sample, s.name, "render.json")
                                                    .read_text())["surface_layer"]),
                    "out": str(raw / s.short)} for s in todo]
        spec = {**approaches.spec(ap, ck), "id": f"{ap['label']}_tta", "views": views, "directions": ["f"]}
        approaches.run_maps(renders, [spec], paths.runs(sample, "jobs", f"iter_{k:02d}_tta_{label}.json"), compress=1)
        c = ap["certain"]
        for s in todo:
            f = raw / s.short / f"{spec['id']}.npz"
            own = iteration._sheet(sample, s)
            with np.load(f) as z:
                ms = [z[v].astype(np.float32) for v in views]
            gn = np.zeros(own.shape, np.uint8)
            rn = np.zeros(own.shape, np.uint8)
            for m in ms:
                g, r = tiers(m, own, sc.pitch_um, float(c["almost_certain"]), float(c["no_ink"]))
                gn += g
                rn += r
            d = tta_dir(sample, k, s)
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / f"{label}.part.npz", mean=np.mean(ms, 0).astype(np.float16),
                                max=np.max(ms, 0).astype(np.float16), green_n=gn, red_n=rn)
            (d / f"{label}.part.npz").replace(d / f"{label}.npz")
            (d / f"{label}.json").write_text(json.dumps(
                {"approach": label, "iteration_of_weights": j, "checkpoint": ckpt, "views": views,
                 "green": float(c["almost_certain"]), "red": float(c["no_ink"]),
                 "maps": "mean, max (float16); green_n, red_n: views marking green / red at these thresholds"},
                indent=1), encoding="utf-8")
            del ms
            f.unlink()
        log(f"{label}: 20 views on {len(todo)} sheets reduced into iteration {k}'s tta/")


SHADES = 5                                                   # agreement shades: 1, 2, ..., SHADES or more
MAGENTA = ((255, 200, 255), (130, 0, 130))                   # disagreement: light (one side weak) ... dark (both strong)


def shaded(ct: np.ndarray, gcount: np.ndarray, rcount: np.ndarray) -> np.ndarray:
    """The CT surface with green / red in SHADES shades by count (light = 1, darkest = SHADES or more; F's colours,
    approaches.F_GREEN / F_RED); where both counts are positive, magenta in SHADES shades of the weaker side,
    min(green shade, red shade): dark only when both sides are strong."""
    rgb = np.repeat(ct[..., None], 3, axis=2).astype(np.uint8)
    g, r = np.minimum(gcount, SHADES), np.minimum(rcount, SHADES)
    both = (g > 0) & (r > 0)
    m = np.minimum(g, r)
    for col, c, where in ((approaches._ramp(approaches.F_RED, SHADES), r, ~both), (approaches._ramp(approaches.F_GREEN, SHADES), g, ~both),
                          (approaches._ramp(MAGENTA, SHADES), m, both)):
        for k in range(1, SHADES + 1):
            rgb[(c == k) & where] = col[k - 1]
    return rgb


def grid(sample: str, k: int, e: iteration.Entry, pitch_um: float, hd: Path) -> bool:
    """<short>__tta.jpg and __tta.json into history (refresh_latest copies them into latest/), from iteration k's
    tta/ maps; False when they are missing."""
    s = e.sheet
    d = tta_dir(sample, k, s)
    pan = config.section("tta")["panels"]
    if not all((d / f"{p['of']}.npz").exists() for p in pan):
        return False
    valid = iteration._valid(sample, s)
    own = iteration._sheet(sample, s)
    blank = iteration._blank(sample, s) if e.masked else None
    ct = iteration._view(e, images.load_gray(paths.data("renders", sample, s.name, "ct_surface.png")), blank)
    mm2 = (pitch_um / 1000) ** 2
    panels, nums, greens, reds, gvotes, rvotes = [], {}, [], [], [], []
    for p in pan:
        with np.load(d / f"{p['of']}.npz") as z:
            gn, rn = z["green_n"].astype(np.int32), z["red_n"].astype(np.int32)
            if p["kind"] == "mean":
                m = z["mean"].astype(np.float32)
                g, r = tiers(m, own, pitch_um, float(p["green"]), float(p["red"]))
            else:
                m = z["max"].astype(np.float32)
                g = (gn >= 1) & own
                r = (rn >= 1) & ~g & own
        greens.append(g)
        reds.append(r)
        # the views marking each labelled pixel green and red (both > 0: its views disagree, magenta)
        gvotes.append(np.where(g, np.maximum(gn, 1), np.where(r, gn, 0)))
        rvotes.append(np.where(r, np.maximum(rn, 1), np.where(g, rn, 0)))
        nums[p["id"]] = {"of": p["of"], "kind": p["kind"], "green_mm2": round(float(g.sum()) * mm2, 3),
                         "red_mm2": round(float(r.sum()) * mm2, 3),
                         "red_share": round(float(r.sum()) / max(int(own.sum()), 1), 4),
                         "magenta_mm2": round(float(((gvotes[-1] > 0) & (rvotes[-1] > 0)).sum()) * mm2, 3)}
        panels.append((p["title"], iteration._view(e, approaches.display(approaches.ranks(m, valid), valid), blank)))
        # shaded by agreement: how many of the source's views mark the pixel (light = 1 ... darkest = SHADES or more)
        panels.append((f"{p['id']}: green {nums[p['id']]['green_mm2']:g} mm², red {nums[p['id']]['red_share']:.0%} "
                       f"of the sheet, magenta (its views disagree) {nums[p['id']]['magenta_mm2']:g} mm²; shade = views agreeing "
                       f"(light 1 ... dark {SHADES}+)",
                       shaded(ct, iteration._view(e, gvotes[-1], blank), iteration._view(e, rvotes[-1], blank))))
    if config.section("tta").get("union_panel", True):      # every reading's green and red together, one panel
        n = len(pan)                       # shade: every panel's views marking the pixel, summed, / the panels (at least 1)
        GV, RV = np.sum(gvotes, 0), np.sum(rvotes, 0)
        gs = np.where(GV > 0, np.maximum(GV // n, 1), 0)
        rs = np.where(RV > 0, np.maximum(RV // n, 1), 0)
        G, R = gs > 0, rs > 0
        both = G & R
        rgb = shaded(ct, iteration._view(e, gs, blank), iteration._view(e, rs, blank))
        ids = ", ".join(p["id"] for p in pan)
        nums["All"] = {"green_mm2": round(float(((G > 0) & ~both).sum()) * mm2, 3),
                       "red_mm2": round(float(((R > 0) & ~both).sum()) * mm2, 3),
                       "magenta_mm2": round(float(both.sum()) * mm2, 3),
                       "magenta_by_shade_mm2": {str(c): round(float((both & (np.minimum(np.minimum(gs, rs), SHADES) == c)).sum()) * mm2, 3)
                                                for c in range(1, SHADES + 1)},
                       "green_by_shade_mm2": {str(c): round(float(((np.minimum(gs, SHADES) == c) & ~both).sum()) * mm2, 3)
                                              for c in range(1, SHADES + 1)}}
        panels.append((f"All: {ids}'s green and red together, shade = their views agreeing, summed / {len(pan)} (light 1 ... dark {SHADES}+): "
                       f"green {nums['All']['green_mm2']:g} mm², red {float(((R > 0) & ~both).sum()) / max(int(own.sum()), 1):.0%} "
                       f"of the sheet, magenta (green in one, red in another) {nums['All']['magenta_mm2']:g} mm²", rgb))
    img = approaches.compare_image(panels, pitch_um, hd / f"{s.short}__tta.jpg",
                                   cols=int(config.section("compare")["columns"]))
    (hd / f"{s.short}__tta.json").write_text(json.dumps({"iteration": k, "panels": nums, "image": img},
                                                       indent=1), encoding="utf-8")
    return True


def label_pools(sample: str, k: int, sheet: archive.Sheet, pitch_um: float, ink_views: int, red_panels: int):
    """The automatic labels' sources from iteration k's tta/ maps (`ink-iter labels/next --tta-labels`):
    ink = pixels at least `ink_views` of the source approaches' views mark green (each at its approach's own green; 1 =
    any view, the full union); the no-ink pool = pixels at least `red_panels` of the panels (AM, AU, BU, CU, DU) mark
    red; both on the sheet's own surface where the whole ± labels.auto_edge_margin_mm square is that surface, as every
    automatic label. Returns (ink, its votes as a certainty 0-1, the no-ink pool), or None without the maps."""
    from scipy import ndimage

    d = tta_dir(sample, k, sheet)
    pan = config.section("tta")["panels"]
    if not all((d / f"{p['of']}.npz").exists() for p in pan):
        return None
    own = iteration._sheet(sample, sheet)
    size = 2 * int(round(float(config.section("labels").get("auto_edge_margin_mm", 0.27)) * 1000 / pitch_um)) + 1
    core = own & (ndimage.uniform_filter(own.astype(np.float32), size=size, mode="constant") > 1 - 1e-4)
    z = {src: dict(np.load(d / f"{src}.npz")) for src in _sources()}
    votes = sum(z[src]["green_n"].astype(np.int32) for src in z)
    nviews = len(config.section("tta")["views"]) * len(z)
    reds = np.zeros(own.shape, np.int32)
    for p in pan:
        gn, rn = z[p["of"]]["green_n"], z[p["of"]]["red_n"]
        if p["kind"] == "mean":
            g, r = tiers(z[p["of"]]["mean"].astype(np.float32), own, pitch_um, float(p["green"]), float(p["red"]))
        else:
            g = (gn >= 1) & own
            r = (rn >= 1) & ~g & own
        reds += r
    ink = (votes >= int(ink_views)) & core
    return ink, np.clip(votes / nviews, 0, 1).astype(np.float32), (reds >= int(red_panels)) & core & ~ink


def run(sample: str, k: int | None = None, sheets: list[str] | None = None) -> None:
    """`ink-iter tta`: the 20-view maps of iteration k (default the current one) on every sheet or `sheets`, then its
    images (compose draws the second grid wherever the maps exist) and latest/."""
    st = iteration.load_state(sample)
    k = st["iteration"] if k is None else int(k)
    make_maps(sample, k, sheets)
    iteration.compose(sample, k)
    if k == st["iteration"]:
        iteration.refresh_latest(sample, k)
    log(f"{sample}: the second grid (<short>__tta.jpg) of iteration {k}")
