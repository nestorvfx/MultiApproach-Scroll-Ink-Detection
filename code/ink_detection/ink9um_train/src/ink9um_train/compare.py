"""`ink9um prod compare`: chosen models of different runs (and reference models) on identical test pixels, with the
hallucination probes. Written for prod1 (128-px window) vs prod1-w256 (256-px window); see
experiments/prod1_w256/README.md for what each number means and how it is read.

Per model, on every test item of select_model.test_items() (Fragment 6, the official regions, the 0009B / 0841 blocks,
fine and coarse), each model with its run's chosen reading (references: the 4-pass):
1. Detection: ink found at FPR 0.5 % (block-bootstrap SE); the decoy cut at nominal FDR 1 % / 5 %: its TPR, true
   FDR and the false-positive rate on the scored no-ink pixels (what a reader sees as false ink at that cut).
2. Halo: at the item's FPR-0.5 % threshold, the false-positive rate on no-ink pixels 0.1-0.5 mm from labelled ink
   divided by the rate >= 1 mm away. Extending or completing strokes from context raises the first.
3. Erased strokes (a counterfactual input test): discs of radius 0.25 mm centred on labelled strokes (>= 30 % ink,
   >= 1.5 mm apart) get the CT of discs of blank papyrus (no ink within 1 mm) from the same item, all layers, with a
   3-px feathered edge. Plain forward inference on the original and the erased render. Scores become ranks among the
   item's far no-ink pixels (0.5 = blank level). Reported: the ranks inside the discs before and after, and the
   completion index (after - 0.5) / (before - 0.5): the share of the ink response that remains once the evidence is
   gone (0 = reads only the evidence; 1 = completes from context).
Output: runs/compare/<name>/ (compare.json, compare.md, the erased renders and maps).
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

from ink9um_train import paths
from ink9um_train import select_model as S

DISC_MM = 0.25
SPACING_MM = 1.5
FAR_MM = 1.0
NEAR_MM = (0.1, 0.5)
MAX_DISCS = 150
FEATHER = 3


def _mm_px(mm: float, pitch_um: float) -> float:
    return mm * 1000 / pitch_um


def halo(t: np.ndarray, scored: np.ndarray, ink: np.ndarray, dist_mm: np.ndarray) -> dict:
    """False-positive rate near labelled ink over the rate far from it, at the FPR-0.5 % threshold (flat arrays)."""
    neg = scored & ~ink
    thr = np.quantile(t[neg], 1 - S.FPR) if neg.any() else np.inf
    near = neg & (dist_mm >= NEAR_MM[0]) & (dist_mm < NEAR_MM[1])
    far = neg & (dist_mm >= FAR_MM)
    fn = float((t[near] > thr).mean()) if near.any() else float("nan")
    ff = float((t[far] > thr).mean()) if far.any() else float("nan")
    floor = 1.0 / max(1, int(far.sum()))                            # one far pixel: the ratio stays defined at 0
    return {"fpr_near": round(fn, 4), "fpr_far": round(ff, 4),
            "halo": round(fn / max(ff, floor), 2) if ff == ff and fn == fn else None,
            "near_px": int(near.sum()), "far_px": int(far.sum())}


def _discs(ink: np.ndarray, scored: np.ndarray, pitch_um: float, rng) -> tuple[list, list, int]:
    """Target discs on strokes and donor discs on blank papyrus: centres (y, x) and the radius in px."""
    from scipy import ndimage

    r = max(3, int(round(_mm_px(DISC_MM, pitch_um))))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disc = (yy ** 2 + xx ** 2) <= r * r
    inkf = ndimage.convolve(ink.astype(np.float32), disc.astype(np.float32) / disc.sum(), mode="constant")
    full = ndimage.convolve(scored.astype(np.float32), disc.astype(np.float32) / disc.sum(), mode="constant")
    d_ink = ndimage.distance_transform_edt(~ink)
    border = np.zeros_like(ink)
    border[r:-r, r:-r] = True
    cand_t = np.argwhere(ink & (inkf >= 0.3) & (full >= 0.999) & border)
    cand_d = np.argwhere(scored & (d_ink >= _mm_px(FAR_MM, pitch_um) + r) & (full >= 0.999) & border)
    if not len(cand_t) or not len(cand_d):
        return [], [], r
    rng.shuffle(cand_t)
    sp = _mm_px(SPACING_MM, pitch_um)
    targets = []
    for c in cand_t:
        if all((c[0] - t[0]) ** 2 + (c[1] - t[1]) ** 2 >= sp * sp for t in targets):
            targets.append((int(c[0]), int(c[1])))
            if len(targets) >= MAX_DISCS:
                break
    donors = [tuple(int(v) for v in cand_d[i]) for i in rng.integers(0, len(cand_d), len(targets))]
    return targets, donors, r


def _erase(vol: np.ndarray, targets, donors, r: int) -> np.ndarray:
    out = vol.copy()
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    rad = np.sqrt(yy ** 2 + xx ** 2)
    w = np.clip((r - rad) / FEATHER, 0, 1)                         # 1 inside, a raised-cosine rim FEATHER px wide
    w = (0.5 - 0.5 * np.cos(np.pi * w)).astype(np.float32)
    for (ty, tx), (dy, dx) in zip(targets, donors):
        sl_t = (slice(None), slice(ty - r, ty + r + 1), slice(tx - r, tx + r + 1))
        sl_d = (slice(None), slice(dy - r, dy + r + 1), slice(dx - r, dx + r + 1))
        a, b = out[sl_t].astype(np.float32), vol[sl_d].astype(np.float32)
        out[sl_t] = np.clip(np.rint(a * (1 - w) + b * w), 0, 255).astype(np.uint8)
    return out


def _erased_render(it: dict, rng) -> tuple[Path | None, dict]:
    """An erased copy of a test item's render (variants9 layout) and its disc geometry."""
    import zarr

    src = Path(it["dir"])
    targets, donors, r = _discs(it["ink"], it["scored"], it["pitch_um"], rng)
    if not targets:
        return None, {}
    dst = paths.runs("select_renders", it["id"] + "_erased")
    if not (dst / "render.json").exists():
        shutil.rmtree(dst, ignore_errors=True)
        dst.mkdir(parents=True)
        vol = np.asarray(zarr.open_array(str(src / "surface.zarr"), mode="r")[:])
        er = _erase(vol, targets, donors, r)
        z = zarr.open_array(str(dst / "surface.zarr"), mode="w", shape=er.shape, chunks=(er.shape[0], 256, 256),
                            dtype="uint8")
        z[:] = er
        shutil.copy(src / "valid.tif", dst / "valid.tif")
        rec = json.loads((src / "render.json").read_text())
        (dst / "render.json").write_text(json.dumps({**rec, "erased_from": str(src), "discs": len(targets)}))
    return dst, {"targets": targets, "donors": donors, "r": r}


def erased_stroke(maps_o: dict, maps_e: dict, it: dict, geo: dict) -> dict:
    """Disc ranks (among far no-ink pixels of the original map) before / after erasing; the completion index."""
    from scipy import ndimage

    p_o, p_e = maps_o["base"].astype(np.float32), maps_e["base"].astype(np.float32)
    d_ink = ndimage.distance_transform_edt(~it["ink"]) * it["pitch_um"] / 1000
    ref = np.sort(p_o[it["scored"] & ~it["ink"] & (d_ink >= FAR_MM)])
    if not len(ref):
        return {}
    rank = lambda v: float(np.searchsorted(ref, v).mean() / len(ref))            # noqa: E731
    r, core = geo["r"], max(1, geo["r"] - FEATHER)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    m = (yy ** 2 + xx ** 2) <= core * core
    before = [rank(p_o[ty - r:ty + r + 1, tx - r:tx + r + 1][m]) for ty, tx in geo["targets"]]
    after = [rank(p_e[ty - r:ty + r + 1, tx - r:tx + r + 1][m]) for ty, tx in geo["targets"]]
    b, a = float(np.mean(before)), float(np.mean(after))
    return {"discs": len(before), "rank_before": round(b, 4), "rank_after": round(a, 4),
            "completion_index": round((a - 0.5) / (b - 0.5), 3) if b > 0.5 else None}


def run(name: str, models: list[dict]) -> Path:
    """models: [{"id", "path" (or "paths" for a soup), "reading"}]."""
    from scipy import ndimage

    t0 = time.time()
    out = paths.runs("compare", name)
    maps_root = out / "maps"
    tests = S.test_items()
    rng = np.random.default_rng(0)
    erased, geos = [], {}
    for it in tests:
        dst, geo = _erased_render(it, rng)
        if dst is not None:
            rec = json.loads((dst / "render.json").read_text())
            erased.append({"id": it["id"] + "_erased", "dir": str(dst), "surface_layer": rec["surface_layer"],
                           "pitch_um": it["pitch_um"]})
            geos[it["id"]] = geo
    renders = [{k: it[k] for k in ("id", "dir", "surface_layer", "pitch_um")} for it in tests]
    groups: dict[int, list] = {}
    for m in models:
        groups.setdefault(S.patch_of(m.get("paths", [m.get("path")])[0]), []).append(m)
    for patch, members in sorted(groups.items()):
        S.run_variants(members, renders, S.POLICY, maps_root, f"compare_p{patch}")
        S.run_variants(members, erased, ["base"], maps_root, f"erased_p{patch}")
    res = {}
    for m in models:
        table = S._evaluate(maps_root, tests, m["id"])
        rd = m.get("reading", "4-pass")
        row = {}
        for it in tests:
            r = dict(table[rd][it["id"]])
            maps = S._maps(maps_root, it["id"], m["id"])
            idx = S._sample(it)
            t, _ = S.signal(maps, idx, rd)
            dist = ndimage.distance_transform_edt(~it["ink"]).ravel()[idx] * it["pitch_um"] / 1000
            r["halo"] = halo(t, it["scored"].ravel()[idx], it["ink"].ravel()[idx], dist)
            if it["id"] in geos:
                me = S._maps(maps_root, it["id"] + "_erased", m["id"])
                r["erased_stroke"] = erased_stroke(maps, me, it, geos[it["id"]])
            row[it["id"]] = r
        res[m["id"]] = {"reading": rd, "items": row}
    rec = {"name": name, "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models": models,
           "results": res, "discs": {k: {"n": len(v["targets"]), "radius_px": v["r"]} for k, v in geos.items()},
           "seconds": round(time.time() - t0)}
    (out / "compare.json").write_text(json.dumps(rec, indent=1, default=str))
    _report(out, rec)
    return out / "compare.md"


def _report(out: Path, rec: dict) -> None:
    models = list(rec["results"])
    items = list(next(iter(rec["results"].values()))["items"])
    L = [f"# Comparison {rec['name']}", "", "Models and readings: " + ", ".join(
        f"{m} ({rec['results'][m]['reading']})" for m in models) + ".", "",
         "## Ink found at FPR 0.5 % (block-bootstrap SE)", "", "| test | " + " | ".join(models) + " |",
         "|---|" + "---|" * len(models)]
    for it in items:
        L.append(f"| {it} | " + " | ".join(
            f"{rec['results'][m]['items'][it]['tpr@fpr0.5%']:.3f} ± {rec['results'][m]['items'][it]['se']:.3f}"
            for m in models) + " |")
    L += ["", "## Decoy cut at nominal FDR 1 %: ink found / true FDR", "", "| test | " + " | ".join(models) + " |",
          "|---|" + "---|" * len(models)]
    for it in items:
        cells = []
        for m in models:
            q = rec["results"][m]["items"][it].get("q0.01", {})
            cells.append(f"{q.get('tpr', 0):.3f} / {q.get('true_fdr') if q.get('true_fdr') is not None else '–'}")
        L.append(f"| {it} | " + " | ".join(cells) + " |")
    L += ["", "## Hallucination probes", "", "Halo: false-positive rate 0.1–0.5 mm from ink / rate ≥ 1 mm away, at "
          "the item's FPR-0.5 % threshold. Erased strokes: disc rank before → after erasing (0.5 = blank) and the "
          "completion index (share of the ink response left without evidence).", "",
          "| test | " + " | ".join(f"{m} halo | {m} erased" for m in models) + " |",
          "|---|" + "---|---|" * len(models)]
    for it in items:
        cells = []
        for m in models:
            r = rec["results"][m]["items"][it]
            h, e = r.get("halo", {}), r.get("erased_stroke", {})
            cells.append(str(h.get("halo")))
            cells.append(f"{e.get('rank_before', '–')} → {e.get('rank_after', '–')} "
                         f"(ci {e.get('completion_index', '–')})" if e else "–")
        L.append(f"| {it} | " + " | ".join(cells) + " |")
    (out / "compare.md").write_text("\n".join(L) + "\n", encoding="utf-8")
