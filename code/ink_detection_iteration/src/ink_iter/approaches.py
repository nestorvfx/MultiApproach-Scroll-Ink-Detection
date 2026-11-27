"""The approaches read on every sheet, and the image that puts them side by side (docs/METHOD.md §5).

Iteration 0 of a scroll is five approaches, each beside its own rules, in `<short>__compare.jpg` (per approach: its
map | its rules on the CT surface; two approaches per row, config `compare.columns`):

- **A** (config `ink9um`): the 9 µm production pipeline, the 256-px all-data refit `ink9um_all1-w256`, checkpoint 35k,
  read plain + 180° turn, each forward and depth-reversed; the model the iterations fine-tune. Rules: its smoothed
  probability ≥ 0.75 green (almost certainly ink), ≥ 0.6 orange (very likely), its probability ≤ 0.28 within
  ± 0.27 mm red (almost certainly not ink) — config `compare.certain`, the automatic labels' source.
- **B** (config `references`): A's 128-px sibling `ink9um_all1-p128`, checkpoint 35k, plain + 180°, frozen. Its rules
  (green ≥ 0.743, orange ≥ 0.6, red ≤ 0.307): the loosest measured on the label study's items whose wrong share stays
  at A's production level.
- **C** (config `references`): the pretrained 256-px model `ink9um_all1-w256-pt1`, average of 20k-30k, read 180° turn +
  vertical flip, frozen. Its rules (green ≥ 0.765, orange ≥ 0.665, red ≤ 0.27) were set for it on the same items.
- **D** (config `references`, `arch: r3d50`): the PHerc. 1667 network (ResNet3D-50 + 2-D U-Net) trained like A,
  `ink9um_all1-r3d50`, greedy average 5k + 20k + 25k, read plain + depth ×1.25 with in-plane ×0.8 + 180° turn, frozen.
  Its rules (green ≥ 0.75, orange ≥ 0.615, red ≤ 0.26) by C's label study rule; ink9um_infer.py builds its network.
- **E** (config `references`, `combine`): no model of its own, the mean of A, B, C and D's probabilities (each the
  mean of its forward views; its decoy the same of the depth-reversed views), made at iteration 0 from their maps
  (`write_combined`: ink9um_views/E.npz, the one view `mean`). Its rules: A's structure at green ≥ 0.70, orange ≥ 0.60,
  red ≤ 0.30 (../ink_detection/ink9um_train/experiments/ensemble_labels). Never fine-tuned.

An approach's map in the grid is the mean over its views of each view's within-sheet rank (its quantile among the
sheet's pixels), ranked again: black up to the sheet's median, white in its top 0.5 % (config `compare.display_*`),
so the maps mark the same share of the sheet. Its rules use its probability: the mean of its forward views.

Each approach's label-free cut (config `compare.cut_fdr`): the depth-reversed reading is the decoy; the lowest score at
which (decoys + 1) / targets <= the nominal FDR is the cut, as in ink9um_train's selection (`decoy_cut`).

The maps come from ink9um_infer.py (official inference, in .venv-official), one float16 map per view and direction,
in history/iter_NN/_sheets/<sheet>/ink9um_views/<id>.npz (A: ink9um.npz; B, C, D: <id>.npz of iteration 0; E: made
from them, write_combined).
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from ink_iter import config, images, paths
from ink_iter.log import log

INK9UM = "ink9um"                    # the id of the configured 9 µm model (pipeline A, or its fine-tune) in the maps


# ------------------------------------------------------------------------------------------------- the models
def stored_checkpoint(ap: dict) -> Path:
    """An approach's stored model: $INK_MODELS/<model>/<checkpoint> (scripts/setup.sh step 5)."""
    return paths.models(ap["model"], ap["checkpoint"])


def ink9um_checkpoint() -> Path:
    """The main approach's stored model (A, or the first approach of the sample's pipeline.yaml)."""
    return stored_checkpoint(main())


def spec(ap: dict, checkpoint: Path | None = None) -> dict:
    """An approach as the 9 µm engine reads it: its stored model, or a fine-tune of it (`checkpoint`), with its views,
    in its directions (default forward and depth-reversed; A: config ink9um.directions, e.g. [f] for a quick read). `stored`: the model repo's own file, the same on every machine (ink9um_infer.py reuses
    its maps by name and size)."""
    if ap.get("combine"):
        raise SystemExit(f"{ap['label']} is the mean of {', '.join(ap['combine'])}: it has no model to read or "
                         "fine-tune")
    path = Path(checkpoint) if checkpoint else stored_checkpoint(ap)
    return {"id": ap["id"], "path": str(path), "views": list(ap["views"]), "directions": list(ap.get("directions") or ["f", "r"]),
            "stored": checkpoint is None, **({"arch": ap["arch"]} if ap.get("arch") else {})}


def ink9um_spec(checkpoint: Path | None = None) -> dict:
    """Pipeline A (or a fine-tune of it) as the engine reads it."""
    return spec(approach(INK9UM), checkpoint)


def references() -> list[dict]:
    """The frozen reference models of the configuration (config `references`)."""
    return list(config.section("references")["models"])


def reference_specs() -> list[dict]:
    """The reference models as the 9 µm engine reads them: each a checkpoint of the model repo, in the directions
    their config names (default forward only; forward + depth-reversed gives their label-free cut); `arch`: a network
    other than the official 9 µm one (r3d50: approach D, ink9um_infer.py)."""
    used = {ap["id"] for ap in approach_list()}                 # a sample's pipeline.yaml may narrow them
    return [{"id": r["id"], "path": str(paths.models(r["model"], r["checkpoint"])), "views": list(r["views"]),
             "directions": list(r.get("directions", ["f"])), "stored": True,
             **({"arch": r["arch"]} if r.get("arch") else {})} for r in references()
            if not r.get("combine") and r["id"] in used]


def titles() -> dict[str, str]:
    return {INK9UM: config.section("ink9um")["title"], **{r["id"]: r["title"] for r in references()}}


def approach_list() -> list[dict]:
    """The approaches of the grid, in order: A (config `ink9um`, its rules config `compare.certain`), then each
    reference (its views, its own rules `certain`, else A's): id (A: "ink9um", the id of its maps), label, title, model
    (its folder in $INK_MODELS), checkpoint, views, certain, own_rules. A sample's pipeline.yaml `approaches` keeps
    only those, in its order (config.approaches_only; PHerc0211_Custom: A, B and E). A combined approach (E) then is
    the mean of those of its members the sample uses (at least two), at its own thresholds. An approach marked
    `optional` in the configuration (D1) is left out unless the sample's pipeline.yaml names it."""
    out = _all_approaches()
    only = config.approaches_only()
    if not only:
        return [ap for ap in out if not ap.get("optional")]
    by = {ap["label"].upper(): ap for ap in out}
    missing = [x for x in only if x not in by]
    if missing:
        raise SystemExit(f"pipeline.yaml names {', '.join(missing)}: not an approach of the configuration "
                         f"({', '.join(by)})")
    keep = [by[x] for x in only]
    label = {a["id"]: a["label"] for a in keep} | {a["label"]: a["label"] for a in keep}
    for i, ap in enumerate(keep):
        if not ap.get("combine"):
            continue
        members = [m for m in ap["combine"] if m in label]
        if len(members) < 2:
            raise SystemExit(f"{ap['label']} is the mean of {', '.join(ap['combine'])}: pipeline.yaml must name at "
                             "least two of them")
        if members != ap["combine"]:
            keep[i] = {**ap, "combine": members,
                       "title": f"{ap['label']}: mean of {', '.join(label[m] for m in members)} (as stored)"}
    return keep


def main() -> dict:
    """The main approach: the iteration's model at iteration 0 and the default fine-tune (A, or the first approach of
    the sample's pipeline.yaml)."""
    return approach_list()[0]


def _all_approaches() -> list[dict]:
    c9, cc = config.section("ink9um"), config.section("compare")["certain"]
    out = [{"id": INK9UM, "label": c9.get("label", "A"), "title": c9["title"], "model": c9["model"],
            "checkpoint": c9["checkpoint"], "views": list(c9["views"]), "certain": dict(cc), "own_rules": True,
            "directions": list(c9.get("directions") or ["f", "r"])}]
    for r in references():
        own = dict(cc, **(r.get("certain") or {}))
        out.append({"id": r["id"], "label": r.get("label", r["id"]), "title": r["title"], "model": r.get("model"),
                    "checkpoint": r.get("checkpoint"), "views": list(r["views"]), "certain": own,
                    "own_rules": bool(r.get("certain")), **({"arch": r["arch"]} if r.get("arch") else {}),
                    **({"finetune": dict(r["finetune"])} if r.get("finetune") else {}),
                    **({"combine": list(r["combine"])} if r.get("combine") else {}),
                    **({"optional": True} if r.get("optional") else {})})
    return out


def combined() -> list[dict]:
    """The approaches with no model of their own (config `combine`: E, the mean of A, B, C and D)."""
    return [ap for ap in approach_list() if ap.get("combine")]


def write_combined(views_dir: Path, ap: dict, member_files: dict | None = None) -> Path | None:
    """A combined approach's maps into views_dir (ink9um_views/<id>.npz) from its members' maps there, or from
    `member_files` ({member id: its npz}: each member's newest maps, after an iteration fine-tuned some of them): its
    one view `mean` = the mean of the members' probabilities (each the mean of its forward views), and `mean|r` the
    same of their depth-reversed views (its decoy). None while a member's maps are missing."""
    members = [approach(m) for m in ap["combine"]]
    files = [Path((member_files or {}).get(m["id"]) or views_dir / f"{m['id']}.npz") for m in members]
    if not all(f.exists() for f in files):
        return None
    out = {}
    for suffix in ("", "|r"):
        acc = []
        for m, f in zip(members, files):
            with np.load(f) as z:
                if all(v + suffix in z.files for v in m["views"]):
                    acc.append(np.mean([z[v + suffix].astype(np.float32) for v in m["views"]], axis=0))
        if len(acc) == len(members):
            out["mean" + suffix] = np.mean(acc, axis=0).astype(np.float16)
    dst = views_dir / f"{ap['id']}.npz"
    tmp = dst.with_name(f"{ap['id']}.part.npz")
    np.savez(tmp, **out)
    tmp.replace(dst)
    (views_dir / f"{ap['id']}.json").write_text(json.dumps(
        {"model": ap["id"], "combine": [m["label"] for m in members], "member_maps": [f.name for f in files],
         "maps": sorted(out)}, indent=1), encoding="utf-8")
    return dst


def approach(key: str) -> dict:
    """One approach by its label (A, B, C, D) or id."""
    for ap in approach_list():
        if key in (ap["id"], ap["label"]) or key.upper() == ap["label"].upper():
            return ap
    raise SystemExit(f"no approach {key!r} (have {', '.join(a['label'] for a in approach_list())})")


def run_maps(renders: list[dict], specs: list[dict], job_path: Path, compress: int | None = None) -> None:
    """ink9um_infer.py on these renders ({"id", "dir", "surface_layer", "out"}) for these models; maps already there
    are kept. `compress`: the npz's deflate level (default the engine's, uncompressed)."""
    c = config.section("ink9um")
    job = {"models": specs, "renders": renders, "batch_size": int(c["batch_size"]),
           **({"compress": int(compress)} if compress else {})}
    if os.environ.get("INK_INFER_OVERLAP"):              # a denser tiling (overlap studies); default 0.5
        job["overlap"] = float(os.environ["INK_INFER_OVERLAP"])
    job_path.parent.mkdir(parents=True, exist_ok=True)
    job_path.write_text(json.dumps(job, indent=1), encoding="utf-8")
    t0 = time.time()
    r = subprocess.run([str(paths.official_python()), str(Path(__file__).with_name("ink9um_infer.py")), str(job_path)])
    if r.returncode != 0:
        raise RuntimeError(f"the 9 µm inference failed (exit {r.returncode}); job {job_path}")
    log(f"9 µm maps: {len(renders)} sheets x {len(specs)} models in {time.time() - t0:.0f} s")


def write_ink9um_pngs(npz: Path, out: Path, valid: np.ndarray, views: list[str] | None = None) -> dict:
    """A 9 µm model's reading as the iteration folders keep it: prediction_forward.png / prediction_reverse.png, the
    mean probability over its views (default A's) in each depth direction (0–255 = 0–1)."""
    views = list(views or config.section("ink9um")["views"])
    with np.load(npz) as z:
        for d, suffix in (("forward", ""), ("reverse", "|r")):
            if not all(v + suffix in z.files for v in views):    # read forward only: no reverse image
                (out / f"prediction_{d}.png").unlink(missing_ok=True)
                continue
            p = np.mean([z[v + suffix].astype(np.float32) for v in views], axis=0)
            images.save_gray(out / f"prediction_{d}.png", np.where(valid, p * 255, 0).astype(np.uint8))
    return {"views": views, "maps": str(npz)}


# ------------------------------------------------------------------------------------------------- ranks
def ranks(a: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Each valid pixel's mid-rank quantile among the valid pixels, in (0, 1); 0 elsewhere. `a`: uint8, float16 (its
    bit pattern orders like its non-negative value) or float in [0, 1] (quantised to 1/65535). O(n): a histogram."""
    if a.dtype == np.uint8:
        codes, n = a, 256
    elif a.dtype == np.float16:
        codes, n = np.abs(a).view(np.uint16), 65536
    else:
        codes, n = np.round(np.clip(a, 0, 1) * 65535).astype(np.uint16), 65536
    v = codes[valid]
    cnt = np.bincount(v, minlength=n).astype(np.float64)
    lut = ((np.cumsum(cnt) - 0.5 * cnt) / max(v.size, 1)).astype(np.float32)
    out = np.zeros(a.shape, np.float32)
    out[valid] = lut[v]
    return out


def pooled_ranks(t: np.ndarray, d: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Target and decoy maps ranked together (their pooled quantiles), as ink9um_train's selection ranks them."""
    def codes(a):
        return np.abs(a).view(np.uint16) if a.dtype == np.float16 else \
            np.round(np.clip(a, 0, 1) * 65535).astype(np.uint16)

    ct, cd = codes(t)[valid], codes(d)[valid]
    cnt = (np.bincount(ct, minlength=65536) + np.bincount(cd, minlength=65536)).astype(np.float64)
    lut = ((np.cumsum(cnt) - 0.5 * cnt) / max(ct.size + cd.size, 1)).astype(np.float32)
    ot, od = np.zeros(t.shape, np.float32), np.zeros(t.shape, np.float32)
    ot[valid], od[valid] = lut[ct], lut[cd]
    return ot, od


def reading(maps, views: list[str], valid: np.ndarray) -> np.ndarray:
    """An approach's map: the mean of its views' forward ranks, ranked again."""
    return ranks(np.mean([ranks(maps[v], valid) for v in views], axis=0), valid)


def decoy_cut(t: np.ndarray, d: np.ndarray, q: float) -> float:
    """The lowest target score at which (decoys + 1) / targets <= q with at least 50 targets (inf: none)."""
    st, sd = np.sort(t), np.sort(d)
    levels = st[(np.concatenate([np.linspace(0.5, 0.99, 400), np.linspace(0.99, 0.99999, 400)]) * (st.size - 1))
                .astype(int)]
    nt = st.size - np.searchsorted(st, levels, "left")
    nd = sd.size - np.searchsorted(sd, levels, "left")
    ok = ((nd + 1) / np.maximum(nt, 1) <= q) & (nt >= 50)
    return float(levels[np.argmax(ok)]) if ok.any() else float("inf")


def a_cut(maps, valid: np.ndarray, q: float, views: list[str] | None = None) -> tuple[np.ndarray, dict]:
    """An approach's label-free cut (default A's views): the mean of its views' pooled forward / reversed ranks, pooled
    again, cut at the nominal decoy FDR q. (mask of the pixels above the cut, its numbers)."""
    views = views or config.section("ink9um")["views"]
    pr = [pooled_ranks(maps[v], maps[v + "|r"], valid) for v in views]
    t, d = pooled_ranks(np.mean([a for a, _ in pr], 0).astype(np.float32),
                        np.mean([b for _, b in pr], 0).astype(np.float32), valid)
    c = decoy_cut(t[valid], d[valid], q)
    hit = (t >= c) & valid
    n = int(valid.sum())
    return hit, {"nominal_fdr": q, "cut": c if np.isfinite(c) else None,       # None: no score reaches the FDR
                 "share_of_sheet": round(float(hit.sum()) / max(n, 1), 5),
                 "decoy_share": round(float(((d >= c) & valid).sum()) / max(n, 1), 5)}


def a_forward(npz: Path, views: list[str] | None = None) -> np.ndarray:
    """An approach's probability (default A's): the mean of its forward views (float32)."""
    with np.load(npz) as z:
        return np.mean([z[v].astype(np.float32) for v in (views or config.section("ink9um")["views"])], axis=0)


def smoothed_a(npz: Path, valid: np.ndarray, pitch_um: float, views: list[str] | None = None,
               c: dict | None = None) -> np.ndarray:
    """The ink rule's map: the approach's probability (default A's) smoothed by a Gaussian at stroke scale (its rules'
    smooth_mm; A: config compare.certain) over the surface `valid` only — the mean of the surface pixels around, so
    off-surface pixels (holes, the edge) do not pull it down; 0 outside the surface."""
    from scipy import ndimage

    c = c or config.section("compare")["certain"]
    sig = float(c["smooth_mm"]) * 1000 / pitch_um
    num = ndimage.gaussian_filter(np.where(valid, a_forward(npz, views), 0).astype(np.float32), sig)
    den = ndimage.gaussian_filter(valid.astype(np.float32), sig)
    return np.where(valid, num / np.maximum(den, 1e-6), 0)


def certain_no_ink(npz: Path, valid: np.ndarray, pitch_um: float, views: list[str] | None = None,
                   c: dict | None = None) -> np.ndarray:
    """Where the approach (default A) is almost certainly not ink (its rules' no_ink / no_ink_radius_mm; A: config
    compare.certain; docs/METRICS.md §5): its probability at most `no_ink` everywhere on the surface within
    ± no_ink_radius_mm (a square), and at least config compare.rules_min_surface of that window on the surface — a
    window that is mostly hole or edge says nothing about the sheet."""
    from scipy import ndimage

    c = c or config.section("compare")["certain"]
    size = 2 * int(round(float(c["no_ink_radius_mm"]) * 1000 / pitch_um)) + 1
    p = np.where(valid, a_forward(npz, views), 0)
    mx = ndimage.maximum_filter(p, size=size)
    on = ndimage.uniform_filter(valid.astype(np.float32), size=size)
    return (mx <= float(c["no_ink"])) & valid & (on >= float(config.section("compare").get("rules_min_surface", 0.5)))


def certain_tiers(npz: Path, valid: np.ndarray, pitch_um: float, views: list[str] | None = None,
                  c: dict | None = None, label: str = "A") -> tuple[np.ndarray, dict]:
    """Where the approach (default A, config compare.certain; docs/METRICS.md §5) is almost certainly right:
    tier 2 = almost certainly ink (smoothed probability at or above `almost_certain`), 1 = very likely ink (at or above
    `likely`), 3 = almost certainly not ink (certain_no_ink). (tier map uint8 0-3, its numbers)."""
    c = c or config.section("compare")["certain"]
    p = smoothed_a(npz, valid, pitch_um, views, c)
    tiers = ((p >= float(c["likely"])).astype(np.uint8) + (p >= float(c["almost_certain"])).astype(np.uint8)) * valid
    tiers[(tiers == 0) & certain_no_ink(npz, valid, pitch_um, views, c)] = 3
    mm2 = (pitch_um / 1000) ** 2
    return tiers, {"rule": f"{label}'s probability smoothed {c['smooth_mm']} mm", "almost_certain": float(c["almost_certain"]),
                   "likely": float(c["likely"]), "almost_certain_mm2": round(float((tiers == 2).sum()) * mm2, 3),
                   "likely_mm2": round(float(((tiers == 1) | (tiers == 2)).sum()) * mm2, 3),
                   "no_ink_rule": f"{label}'s probability at most {c['no_ink']} within ± {c['no_ink_radius_mm']} mm",
                   "no_ink": float(c["no_ink"]), "no_ink_radius_mm": float(c["no_ink_radius_mm"]),
                   "no_ink_mm2": round(float((tiers == 3).sum()) * mm2, 3),
                   "no_ink_share": round(float((tiers == 3).sum()) / max(int(valid.sum()), 1), 4)}


def certain_title(cert: dict, label: str = "A") -> str:
    """The rule panel's title."""
    return (f"{label}'s rules: certain ink (green, >= {cert['almost_certain']:g}: {cert['almost_certain_mm2']:g} mm²), "
            f"very likely (orange, >= {cert['likely']:g}: {cert['likely_mm2']:g} mm²), no ink (red, <= "
            f"{cert['no_ink']:g} within ± {cert['no_ink_radius_mm']:g} mm: {cert['no_ink_share']:.0%})")


def certain_panel(ct: np.ndarray, tiers: np.ndarray) -> np.ndarray:
    """The rules' panel: the CT surface with the tiers on it in the label colours (images.py): green = almost certainly
    ink, orange = very likely ink, red = almost certainly not ink (RGB)."""
    rgb = np.repeat(ct[..., None], 3, axis=2).astype(np.uint8)
    rgb[tiers == 1] = images.ORANGE
    rgb[tiers == 2] = images.GREEN
    rgb[tiers == 3] = images.RED
    return rgb


# F: every approach's green and red added up. Light (one approach) to dark (all) green / red; magenta where some mark
# green and others red (they conflict)
F_GREEN = ((170, 235, 140), (0, 110, 0))
F_RED = ((255, 185, 185), (170, 0, 0))
F_CONFLICT = (255, 0, 255)


def _ramp(ends, n: int) -> np.ndarray:
    """n colours (uint8 RGB) from ends[0] (one approach) to ends[1] (all n)."""
    t = np.linspace(0, 1, n)[:, None] if n > 1 else np.ones((1, 1))
    lo, hi = np.array(ends[0], np.float32), np.array(ends[1], np.float32)
    return np.round(lo * (1 - t) + hi * t).astype(np.uint8)


def tier_counts(greens: list[np.ndarray], reds: list[np.ndarray], pitch_um: float,
                labels: list[str]) -> tuple[np.ndarray, np.ndarray, dict]:
    """Approach F: per pixel how many approaches mark it green (almost certainly ink) and how many red (almost
    certainly not ink), and their numbers: the area green (red) by exactly k approaches, by any, the sum of the n green
    areas, and the conflict (green by some and red by others)."""
    g = np.sum(greens, axis=0).astype(np.uint8)
    r = np.sum(reds, axis=0).astype(np.uint8)
    mm2 = (pitch_um / 1000) ** 2
    n = len(greens)

    def area(m) -> float:
        return round(float(m.sum()) * mm2, 3)

    return g, r, {"approaches": labels,
                  "green_by_count_mm2": {str(k): area(g == k) for k in range(1, n + 1)}, "green_any_mm2": area(g > 0),
                  "green_sum_mm2": round(float(sum(int(x.sum()) for x in greens)) * mm2, 3),
                  "red_by_count_mm2": {str(k): area(r == k) for k in range(1, n + 1)}, "red_any_mm2": area(r > 0),
                  "conflict_mm2": area((g > 0) & (r > 0))}


def tier_counts_title(st: dict) -> str:
    """F's panel title."""
    n = len(st["approaches"])
    gs = " / ".join(f"{st['green_by_count_mm2'][str(k)]:g}" for k in range(1, n + 1))
    rs = " / ".join(f"{st['red_by_count_mm2'][str(k)]:g}" for k in range(1, n + 1))
    return (f"F: {', '.join(st['approaches'])}'s green and red added up, light = 1 approach ... dark = all {n}: "
            f"green by 1 / ... / {n}: {gs} mm² (any {st['green_any_mm2']:g}, sum of the greens {st['green_sum_mm2']:g}); "
            f"red by 1 / ... / {n}: {rs} mm² (any {st['red_any_mm2']:g}); magenta = green by some, red by others: "
            f"{st['conflict_mm2']:g} mm²")


def tier_counts_panel(ct: np.ndarray, g: np.ndarray, r: np.ndarray, n: int) -> np.ndarray:
    """F's panel: the CT surface, each pixel coloured by how many approaches mark it red (light to dark red), green
    (light to dark green, over red), and magenta where both happen (RGB)."""
    rgb = np.repeat(ct[..., None], 3, axis=2).astype(np.uint8)
    for k, c in enumerate(_ramp(F_RED, n), 1):
        rgb[r == k] = c
    for k, c in enumerate(_ramp(F_GREEN, n), 1):
        rgb[g == k] = c
    rgb[(g > 0) & (r > 0)] = F_CONFLICT
    return rgb


def display(u: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """A rank map as 8-bit gray: black up to the low quantile, white from the high one, a power ramp between."""
    c = config.section("compare")
    lo, hi, g = float(c["display_low_quantile"]), float(c["display_high_quantile"]), float(c["display_gamma"])
    v = np.clip((u - lo) / (hi - lo), 0, 1) ** g * 255 + 0.5
    return np.where(valid, v, 0).astype(np.uint8)


def top_overlap(a: np.ndarray, b: np.ndarray, valid: np.ndarray, share: float = 0.01) -> float:
    """Of the top `share` of the sheet by a, the fraction also in b's top `share` (chance = share)."""
    ta, tb = (a >= 1 - share) & valid, (b >= 1 - share) & valid
    return round(float((ta & tb).sum()) / max(int(ta.sum()), 1), 4)


# ------------------------------------------------------------------------------------------------- one sheet
def sheet_maps(npzs: dict, valid: np.ndarray, main: str = INK9UM) -> tuple[dict, dict]:
    """{approach id: rank map} for the approaches of one sheet ({approach id: its maps' npz}), and its numbers: each
    approach's label-free cut where its reversed reading exists, the agreements, and the cut's mask of `main` (the
    approach the iteration's images show)."""
    views = {ap["id"]: ap["views"] for ap in approach_list()}
    out, cuts, hit = {}, {}, np.zeros(valid.shape, bool)
    q = float(config.section("compare")["cut_fdr"])
    for key, f in npzs.items():
        with np.load(f) as z:
            m = {k: z[k] for k in z.files}
        out[key] = reading(m, views[key], valid)
        if all(v + "|r" in m for v in views[key]):
            h, cuts[key] = a_cut(m, valid, q, list(views[key]))
            if key == main:
                hit = h
        del m
    keys = list(out)
    stats = {"a_cut": cuts.get(main), "cuts": cuts,
             "top1pct_overlap": {f"{a} | {b}": top_overlap(out[a], out[b], valid) for i, a in enumerate(keys)
                                 for b in keys[i + 1:]}}
    return out, {**stats, "a_cut_mask": hit}


GAP = 24                                   # px between the grid's panels


def grid_layout(titles: list[str], H: int, W: int, scale: float | None = None, max_width: int | None = None,
                cols: int | None = None, band: int | None = None) -> dict:
    """The grid's geometry for panels of H × W voxels: k (image pixels per voxel), the panel size, the title band,
    the canvas size and each panel's box (x, y, w, h) of image pixels. `band` overrides the title band's height
    (gridmarks.py derives it from a stored image, since the font decides it). A title too long for its panel at the
    smallest font (10 px) wraps onto more lines (`lines`), and the band grows to hold them."""
    from PIL import Image, ImageDraw

    c = config.section("compare")
    scale = float(scale or c["scale"])
    max_width = int(max_width or c["max_width_px"])
    cols = min(int(cols or c["columns"]), len(titles))
    rows = -(-len(titles) // cols)
    k = min(scale, (max_width - GAP * (cols - 1)) / (W * cols))
    w, h = max(1, int(round(W * k))), max(1, int(round(H * k)))
    fs = int(np.clip(w / 45, 18, 72))                    # the largest font (>= 10 px) at which every title fits its panel
    lines = [[t] for t in titles]
    if band is None:
        probe = ImageDraw.Draw(Image.new("L", (1, 1)))
        while fs > 10 and max(probe.textlength(t, font=images._font(fs)) for t in titles) > w - 16:
            fs = max(10, int(fs * 0.9))
        lines = [_wrap(t, images._font(fs), w - 16, probe) for t in titles]
        n = max(len(x) for x in lines)
        band = int(fs * 1.6) if n == 1 else int(fs * (1.25 * n + 0.35))
    boxes = [((i % cols) * (w + GAP), (i // cols) * (band + h + GAP) + band, w, h) for i in range(len(titles))]
    return {"k": k, "w": w, "h": h, "band": band, "font": fs, "cols": cols, "rows": rows, "lines": lines,
            "size": (cols * w + GAP * (cols - 1), rows * (band + h) + GAP * (rows - 1)), "boxes": boxes}


def _wrap(text: str, font, width: float, probe) -> list[str]:
    """The title in lines of at most `width` pixels, broken between words (a single longer word stays whole)."""
    out, cur = [], ""
    for word in text.split(" "):
        t = f"{cur} {word}" if cur else word
        if not cur or probe.textlength(t, font=font) <= width:
            cur = t
        else:
            out.append(cur)
            cur = word
    return out + [cur]


def compare_image(panels: list[tuple[str, np.ndarray]], pitch_um: float, path: Path, scale: float | None = None,
                  max_width: int | None = None, quality: int | None = None, cols: int | None = None) -> dict:
    """The panels in a grid of `cols` columns (config compare.columns), read left to right then down, at `scale`
    image pixels per voxel along each side (config compare.scale; smaller only to fit max_width), each titled, a 10 mm
    scale bar on the first; panels are 2-D gray or H × W × 3 RGB arrays; JPEG (grid_layout gives the geometry)."""
    from PIL import Image, ImageDraw

    Image.MAX_IMAGE_PIXELS = None
    quality = int(quality or config.section("compare")["jpeg_quality"])
    H, W = panels[0][1].shape[:2]
    g = grid_layout([t for t, _ in panels], H, W, scale, max_width, cols)
    k, w, h, fs, band = g["k"], g["w"], g["h"], g["font"], g["band"]
    font = images._font(fs)
    canvas = Image.new("RGB", g["size"], (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for (_, a), lines, (x, y, _, _) in zip(panels, g["lines"], g["boxes"]):
        im = Image.fromarray(a) if a.ndim == 2 else Image.fromarray(a, "RGB")
        if (w, h) != (W, H):
            im = im.resize((w, h), Image.BOX if k < 1 else Image.BILINEAR)   # BOX: each pixel the mean of its voxels
        canvas.paste(im, (x, y))
        for i, line in enumerate(lines):
            draw.text((x + 8, y - band + int(fs * 0.25) + int(i * fs * 1.25)), line, fill=(0, 0, 0), font=font)
    mm = 10.0 if 10_000 / pitch_um * k < 0.8 * w else 5.0
    length = int(mm * 1000 / pitch_um * k)
    bh = max(4, h // 150)
    x0, y0 = int(w * 0.02), band + h - int(h * 0.03) - bh
    draw.rectangle([x0 - bh, y0 - fs - 2 * bh, x0 + length + bh, y0 + bh * 2], fill=(0, 0, 0))
    draw.rectangle([x0, y0, x0 + length, y0 + bh], fill=(255, 255, 255))
    draw.text((x0, y0 - fs - bh), f"{mm:g} mm", fill=(255, 255, 255), font=font)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images._save(canvas, path, quality=quality, optimize=True)
    return {"scale": round(k, 4), "size": list(canvas.size), "grid": [g["rows"], g["cols"]], "band": band}
