"""d1_eval: approach D1 alone, on the eight held-out sentinel items, through every weight average and test-time view
its training makes plausible, with rules fixed before any score (README.md). No other approach is run: A-D appear
only through their recorded numbers (../tta20/results/<X>_scores.json, the same items, pixels and scorer).

    stage    what                                                                                 where
    models   the 5 checkpoints (5k-25k), 3 uniform weight averages, the greedy average            GPU, then CPU
             (Wortsman et al. 2022), each read with D's production views;
             the model = the best 8-item mean (rule 1)
    views    the chosen model through POOL: tta20's 20 views + D1_VIEWS (its training's scale,     GPU
             thickness, contrast, depth point spread, sharpening and tilt)
    search   every single view, the families, D's reading, the mean of the 20, all of POOL and a  CPU
             greedy forward selection; the reading = the cheapest within MARGIN_SE paired SE of
             the best (rule 2); the whole selection repeated leaving each scroll out (held-out
             estimate); then the automatic labels (rule 3) and the label-view search
    report   d1_eval.md from the stages' JSON                                                     CPU

    DS_ROOT=/workspace/de INK9UM_DATA=/workspace/de/data INK9UM_RUNS=/workspace/de/runs INK9UM_LAYOUT=all1 \\
    D1_CKPTS=/workspace/d1 python d1_eval.py <stage>

Readings are forward only and combine their views by the mean of their probabilities, as the delivery reads (tta20's
"production"). Detection: ink found at FPR 0.5 % per item (1 mm block bootstrap, draws fixed per item, so differences
are paired), its mean over the 8 items. Output: $DS_ROOT/d1_eval/ (maps/, soups/, jobs/, models.json, search.json,
d1_eval.md).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tta20"))

STEPS = (5000, 10000, 15000, 20000, 25000)
WINDOWS = {"avg_10k-25k": (10000, 25000), "avg_15k-25k": (15000, 25000), "avg_20k-25k": (20000, 25000)}
GREEDY_SOUP_MAX = 5                       # the greedy average considers the best 5 checkpoints (as the sentinel)
PROD = ["base", "rs1.25_0.8", "rot180"]   # D's production reading: the model is chosen with it
TTA20 = ["base", "rot90", "rot180", "rot270", "flipx", "flipy", "transpose", "transverse",
         "xy0.8", "xy0.9", "xy1.15", "xy1.3", "rs1.25_0.8", "rs0.85_1", "rs1.15_1",
         "dz-2", "dz-1", "dz1", "dz2", "blur0.8"]                              # tta20.VIEWS, A-D's recorded 20
D1_VIEWS = ["xy0.7",                                       # in-plane: the 4-pass's, D1's in-plane tail (0.7-1.42)
            "rs0.8_0.8", "rs0.9_0.9", "rs1.12_1.12", "rs1.25_1.25",   # the voxel size, D1's core 0.8-1.25
            "rs0.8_1", "rs1.25_1",                         # the sheet's thickness alone, D1's core 0.8-1.25
            "gamma0.8", "gamma1.25",                       # the intensity curve (curated gamma 0.7-1.5; ink contrast)
            "blur1.2", "zblur0.8",                         # in-plane low-pass; depth-only point spread (0.5-1.2)
            "sharp0.5",                                    # the opposite of the low-pass
            "shx-12", "shx12", "shy-12", "shy12"]          # oblique sampling (D1's tilt core 0-25 degrees)
POOL = TTA20 + D1_VIEWS
SYM = ["base", "rot90", "rot180", "rot270", "flipx", "flipy", "transpose", "transverse"]
FAMILIES = {"symmetries 8": SYM, "symmetries 4": ["base", "rot90", "rot180", "rot270"],
            "in-plane scales": ["base", "xy0.7", "xy0.8", "xy0.9", "xy1.15", "xy1.3"],
            "voxel sizes": ["base", "rs0.8_0.8", "rs0.9_0.9", "rs1.12_1.12", "rs1.25_1.25"],
            "thickness": ["base", "rs0.8_1", "rs0.85_1", "rs1.15_1", "rs1.25_1"],
            "depth window": ["base", "dz-2", "dz-1", "dz1", "dz2"],
            "intensity": ["base", "gamma0.8", "gamma1.25"],
            "point spread": ["base", "blur0.8", "blur1.2", "zblur0.8", "sharp0.5"],
            "tilt": ["base", "shx-12", "shx12", "shy-12", "shy12"],
            "4-pass views": ["base", "xy0.7", "rs1.25_0.8", "rot180"],
            "D's reading": PROD, "A's reading": ["base", "rot180"], "C's reading": ["rot180", "flipy"],
            "mean of tta20's 20": TTA20, f"all {len(POOL)}": POOL}
MARGIN_SE = 1.0           # rule 2: the cheapest reading within one paired SE of the best (D's rule)
GREEDY_MAX_VIEWS = 12     # the greedy forward selection stops earlier when no view raises the mean
SHORTLIST = 12
LABEL_GREEDY_STEPS = 10
GROUPS_REF = ("six ESRF items", "Paris 4 w02")
D_THR = {"green": 0.75, "orange": 0.615, "red": 0.26}       # D's (and D1's until now)
RECORDED = HERE.parent / "tta20" / "results"


def out_dir() -> Path:
    from ink9um_train import depth_search as DS

    return DS.ROOT / "d1_eval"


def log(m: str) -> None:
    print(f"[d1_eval {time.strftime('%H:%M:%S')}] {m}", flush=True)


# ------------------------------------------------------------------------------------------------- pure rules
def pick_reading(means: dict[str, float], paired: dict[str, tuple[float, float]], cost: dict[str, int],
                 margin: float = MARGIN_SE) -> tuple[str, list[str]]:
    """Rule 2: `means` per candidate; `paired[k]` = (best - k, its paired SE) against the best by mean. The pick is
    the cheapest candidate within margin x SE of the best (ties in cost: the higher mean). Returns (pick, tied)."""
    best = max(means, key=means.get)
    tied = [k for k in means if k == best or paired[k][0] <= margin * paired[k][1]]
    return min(tied, key=lambda k: (cost[k], -means[k])), tied


def greedy_views(score, pool: list[str], max_views: int = GREEDY_MAX_VIEWS) -> tuple[list[str], list[dict]]:
    """Forward selection (Caruana et al. 2004): start from the best single view, add the view that raises
    score(views) most, stop when none does or at max_views. score: views -> float."""
    kept, best, trace = [], -np.inf, []
    while len(kept) < max_views:
        trials = {v: score(kept + [v]) for v in pool if v not in kept}
        if not trials:
            break
        v = max(trials, key=trials.get)
        trace.append({"views": kept + [v], "score": round(float(trials[v]), 4), "kept": trials[v] > best})
        if trials[v] <= best:
            break
        kept, best = kept + [v], trials[v]
    return kept, trace


def group_share(sweep: dict, pitch: dict, ids: list[str], side: str, k: int) -> tuple[float | None, float | None]:
    """At threshold index k, over the items `ids` weighted by their pixel area (mm^2, as the recorded tables): ink:
    (wrong share of the marks, real-error share: wrong beyond the 0.1 mm fringe); noink: (wrong share, None)."""
    w = {i: (pitch[i] / 1000) ** 2 for i in ids}
    if side == "ink":
        right = sum(sweep[i]["ink"][k, 0] * w[i] for i in ids)
        wrong = sum(sweep[i]["ink"][k, 1] * w[i] for i in ids)
        far = sum(sweep[i]["ink"][k, 2] * w[i] for i in ids)
        m = right + wrong
        return (wrong / m, far / m) if m else (None, None)
    right = sum(sweep[i]["noink"][k, 0] * w[i] for i in ids)
    wrong = sum(sweep[i]["noink"][k, 1] * w[i] for i in ids)
    m = right + wrong
    return (wrong / m if m else None), None


def choose_thresholds(sweep: dict, pitch: dict, groups: dict[str, list[str]], ref: dict, grid: dict) -> dict:
    """Rule 3, C's label-study rule against A's RECORDED production purity (ref[group][tier]: green / orange real-error
    share, red wrong share; ../tta20/results/A_scores.json): green / orange the loosest threshold at which D1's real
    errors are no larger a share than A's in every group; red the loosest at which its wrong share is no larger than
    A's in every group (A's per-item red values are not recorded, so groups stand in for C's items)."""
    out = {}
    for tier in ("green", "orange"):
        ok = []
        for k, t in enumerate(grid["ink"]):
            vals = [group_share(sweep, pitch, ids, "ink", k)[1] for ids in groups.values()]
            if all(v is not None and v <= ref[g][tier] for v, g in zip(vals, groups)):
                ok.append(float(t))
        out[tier] = min(ok) if ok else None
    ok = []
    for k, t in enumerate(grid["noink"]):
        vals = [group_share(sweep, pitch, ids, "noink", k)[0] for ids in groups.values()]
        if all(v is not None and v <= ref[g]["red"] for v, g in zip(vals, groups)):
            ok.append(float(t))
    out["red"] = max(ok) if ok else None
    return out


def full_thresholds(own: dict) -> dict:
    """Rule 3's thresholds with D's standing in for a tier the rule could not set (None)."""
    return {k: (own.get(k) if own.get(k) is not None else D_THR[k]) for k in D_THR}


def recorded_reference(approach: str = "A") -> dict:
    """The recorded production purity per group (tta20, the same items, pixels and rules)."""
    lab = json.loads((RECORDED / f"{approach}_scores.json").read_text())["labels"]["production"]
    return {g: {"green": lab[g]["green"]["real_errors_share"], "orange": lab[g]["orange"]["real_errors_share"],
                "red": lab[g]["red"]["wrong_share"]} for g in GROUPS_REF}


def recorded_detection() -> dict:
    """A-D's recorded detection on the same items (tta20): the production reading, the mean of the 20, each view."""
    out = {}
    for a in "ABCD":
        f = RECORDED / f"{a}_scores.json"
        if f.exists():
            det = json.loads(f.read_text())["detection"]
            out[a] = {k: det[k]["ink_found_fpr0.5"] for k in det}
    return out


# ------------------------------------------------------------------------------------------------- data, inference
class Data:
    """The 8 items cut to their render boxes (depth_score.box_items), their sampled pixels (sentinel.Item), and the
    forward maps of a model's views as sampled vectors (float16)."""

    def __init__(self):
        from ink9um_train import depth_score as DSC
        from ink9um_train import depth_search as DS
        from ink9um_train import sentinel as SN

        self.its = DSC.box_items(DS.items())
        self.items = {it["id"]: SN.Item({"id": it["id"], "parts": it["parts"]}) for it in self.its}
        self.ids = [it["id"] for it in self.its]
        self.pitch = {it["id"]: it["pitch_um"] for it in self.its}
        self.vec: dict = {}

    def maps(self, mid: str, p: dict, views: list[str]) -> dict:
        y0, y1, x0, x1 = p["box"]
        with np.load(out_dir() / "maps" / p["id"] / f"{mid}.npz") as z:
            return {v: z[v][y0:y1, x0:x1].astype(np.float32) for v in views}

    def load(self, mid: str, views: list[str]) -> None:
        todo = [v for v in views if (mid, v) not in self.vec]
        if not todo:
            return
        for it in self.its:
            parts = [self.maps(mid, p, todo) for p in it["parts"]]
            for v in todo:
                self.vec.setdefault((mid, v), {})[it["id"]] = np.concatenate(
                    [m[v].reshape(-1)[ix] for m, ix in zip(parts, self.items[it["id"]].idx)]).astype(np.float16)

    def reading(self, models: list[str], views: list[str], iid: str) -> np.ndarray:
        """The mean over the models of the mean of their views' probabilities (float32)."""
        return np.mean([np.mean([self.vec[(m, v)][iid].astype(np.float32) for v in views], 0) for m in models], 0)

    def screen(self, models: list[str], views: list[str], ids: list[str]) -> float:
        from ink9um_train.readings import _tpr

        vals = []
        for i in ids:
            it, t = self.items[i], self.reading(models, views, i)
            vals.append(_tpr(t[it.scored], it.ink[it.scored]))
        return float(np.mean(vals))


def _renders() -> list[dict]:
    import tta20 as T

    out = []
    for p in T.parts():
        T._valid_png(Path(p["dir"]))
        out.append({"id": p["id"], "dir": str(p["dir"]), "out": str(out_dir() / "maps" / p["id"]),
                    "surface_layer": int(json.loads((Path(p["dir"]) / "render.json").read_text())["surface_layer"])})
    return out


def infer(models: list[dict], views: list[str], tag: str) -> None:
    """ink9um_infer (the delivery's engine) on every part: each model's views, forward; maps already there are kept and
    only missing views computed. A model with "paths" is their uniform weight average, written once to soups/."""
    from ink9um_train import depth_search as DS

    specs = []
    for m in models:
        src = ({"paths": m["paths"], "soup": str(out_dir() / "soups" / f"{m['id']}.pth")} if "paths" in m
               else {"path": m["path"]})
        specs.append({"id": m["id"], **src, "views": list(views), "directions": ["f"], "stored": True,
                      "arch": "r3d50"})
    jf = out_dir() / "jobs" / f"{tag}.json"
    jf.parent.mkdir(parents=True, exist_ok=True)
    jf.write_text(json.dumps({"models": specs, "renders": _renders(), "batch_size": 64, "compress": 1}, indent=1))
    t0 = time.time()
    subprocess.run([str(DS.INFER_PY), str(DS.INFER), str(jf)], check=True)
    log(f"infer {tag}: {len(specs)} models x {len(views)} views in {time.time() - t0:.0f} s")


def _evaluate(D: Data, tab, key: str, models: list[str], views: list[str]) -> None:
    from ink9um_train import sentinel as SN

    if key in tab.res and all(i in tab.res[key] for i in D.ids):
        return
    tab.res.setdefault(key, {})
    tab.boots.setdefault(key, {})
    for i in D.ids:
        t = D.reading(models, views, i)
        r, b = SN.evaluate(D.items[i], t, np.zeros_like(t))
        tab.res[key][i] = {k: r[k] for k in ("tpr@fpr0.5%", "auc", "ap")} | {"halo": r["halo"]["fpr_near"]}
        tab.boots[key][i] = b


def _row(tab, key: str, ids: list[str], ref: str | None = None) -> dict:
    m = tab.mean(key, ids)
    row = {"mean": round(m[0], 4), "se": round(float(np.std(m[1])), 4),
           "auc": round(float(np.mean([tab.res[key][i]["auc"] for i in ids])), 4),
           "ap": round(float(np.mean([tab.res[key][i]["ap"] for i in ids])), 4),
           "false_ink_by_strokes": round(float(np.mean([tab.res[key][i]["halo"] for i in ids])), 5),
           "per_item": {i: round(tab.res[key][i]["tpr@fpr0.5%"], 4) for i in ids}}
    if ref and ref != key:
        row["minus_ref"] = tab.diff(key, ref, ids)
    return row


# ------------------------------------------------------------------------------------------------- stage: models
def _mid(step: int) -> str:
    return f"d1_{step // 1000:02d}k"


def stage_models() -> Path:
    from ink9um_train import sentinel as SN

    ck = Path(os.environ.get("D1_CKPTS", "/workspace/d1"))
    singles = {_mid(k): ck / f"ckpt_{k:06d}.pth" for k in STEPS}
    missing = [str(p) for p in singles.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"D1 checkpoints missing: {missing}")
    cands = [{"id": i, "path": str(p), "kind": "checkpoint", "steps": [int(i[3:5]) * 1000]} for i, p in singles.items()]
    for name, (a, b) in WINDOWS.items():
        steps = list(range(a, b + 1, 5000))
        cands.append({"id": f"d1_{name}", "paths": [str(singles[_mid(k)]) for k in steps], "kind": "average",
                      "steps": steps})
    infer(cands, PROD, "models")
    D = Data()
    tab = SN.Table(list(D.items.values()))
    for c in cands:
        D.load(c["id"], PROD)
        _evaluate(D, tab, c["id"], [c["id"]], PROD)
    # the greedy average: members by their prediction average (cached maps), then their weight average inferred
    ranked = sorted((c["id"] for c in cands if c["kind"] == "checkpoint"), key=lambda k: -tab.mean(k, D.ids)[0])
    pool = ranked[:GREEDY_SOUP_MAX]
    kept, best, trace = [pool[0]], tab.mean(pool[0], D.ids)[0], []
    for c in pool[1:]:
        trial = kept + [c]
        s = D.screen(trial, PROD, D.ids)
        trace.append({"members": trial, "prediction_average": round(s, 4), "kept": s > best})
        if s > best:
            kept, best = trial, s
    steps = sorted(int(m[3:5]) * 1000 for m in kept)
    same_window = any(steps == list(range(a, b + 1, 5000)) for a, b in WINDOWS.values())
    if len(kept) > 1 and not same_window:
        g = {"id": "d1_greedy_" + "-".join(f"{s // 1000}k" for s in steps),
             "paths": [str(singles[_mid(s)]) for s in steps], "kind": "greedy average", "steps": steps}
        infer([g], PROD, "greedy")
        D.load(g["id"], PROD)
        _evaluate(D, tab, g["id"], [g["id"]], PROD)
        cands.append(g)
    # reported only: the prediction ensemble of the best two checkpoints (two models' cost)
    ens = {"id": f"ensemble {ranked[0]} + {ranked[1]}", "members": ranked[:2]}
    _evaluate(D, tab, ens["id"], ens["members"], PROD)
    pick = max((c["id"] for c in cands), key=lambda k: tab.mean(k, D.ids)[0])          # rule 1
    rows = {c["id"]: {"kind": c["kind"], "steps": c.get("steps"), **_row(tab, c["id"], D.ids, pick)}
            for c in cands}
    rows[ens["id"]] = {"kind": "prediction ensemble (reported only)", **_row(tab, ens["id"], D.ids, pick)}
    spec = next(c for c in cands if c["id"] == pick)
    rec = {"reading": PROD, "items": D.ids, "rows": rows, "greedy_trace": trace, "pick": pick,
           "pick_spec": {k: spec[k] for k in ("id", "path", "paths") if k in spec},
           "recorded": recorded_detection(), "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    f = out_dir() / "models.json"
    f.write_text(json.dumps(rec, indent=1, default=float))
    log(f"models: pick {pick} ({rows[pick]['mean']:.4f} +- {rows[pick]['se']:.4f})")
    return f


# ------------------------------------------------------------------------------------------------- stage: views
def stage_views() -> None:
    rec = json.loads((out_dir() / "models.json").read_text())
    infer([rec["pick_spec"]], POOL, "views")


# ------------------------------------------------------------------------------------------------- stage: search
def _select(D: Data, tab, mid: str, ids: list[str], cache: dict) -> dict:
    """The whole reading selection on the items `ids`: the candidates' screen, the greedy, the shortlist's paired
    scores (from the per-item results, computed once per view set) and rule 2."""
    def key(views):
        return " + ".join(views)

    cands = {f"single: {v}": [v] for v in POOL} | {f"family: {k}": v for k, v in FAMILIES.items()}
    greedy, trace = greedy_views(lambda vs: D.screen([mid], vs, ids), POOL)
    cands["greedy"] = greedy
    screen = {k: D.screen([mid], v, ids) for k, v in cands.items()}
    must = ["single: base", "family: D's reading", "family: mean of tta20's 20", "greedy"]
    short = list(dict.fromkeys(must + sorted(screen, key=screen.get, reverse=True)[:SHORTLIST]))
    for k in short:
        kk = key(cands[k])
        if kk not in cache:
            _evaluate(D, tab, kk, [mid], cands[k])
            cache[kk] = cands[k]
    means = {k: tab.mean(key(cands[k]), ids)[0] for k in short}
    best = max(means, key=means.get)
    paired = {}
    for k in short:
        d = tab.diff(key(cands[best]), key(cands[k]), ids)
        paired[k] = (d["diff"], d["se"])
    pick, tied = pick_reading(means, paired, {k: len(cands[k]) for k in short})
    return {"candidates": cands, "screen": screen, "greedy": greedy, "greedy_trace": trace, "shortlist": short,
            "means": means, "paired_vs_best": paired, "best": best, "tied": tied, "pick": pick,
            "pick_views": cands[pick]}


def _held_out(D: Data, tab, mid: str, cache: dict) -> tuple[dict, dict]:
    """The whole selection (greedy and rule 2) on the other scrolls, its pick scored on the held-out scroll; beside
    it the fixed readings. The item mean over the folds (each item held out once) is the selection's held-out score."""
    from ink9um_train import approach_d as AD

    fixed = (("D's reading", PROD), ("mean of the 20", TTA20), ("base", ["base"]))
    held = {}
    for scroll, hid in AD.SCROLLS.items():
        hid = [i for i in hid if i in D.ids]
        train = [i for i in D.ids if i not in hid]
        if not hid or not train:
            continue
        s = _select(D, tab, mid, train, cache)
        held[scroll] = {"pick": s["pick"], "views": s["pick_views"], "n": len(hid),
                        "held_out": {k: float(np.mean([tab.res[" + ".join(v)][i]["tpr@fpr0.5%"] for i in hid]))
                                     for k, v in (("selected", s["pick_views"]),) + fixed}}
    n = sum(h["n"] for h in held.values())
    by_item = {k: float(sum(h["held_out"][k] * h["n"] for h in held.values()) / n)
               for k in ("selected",) + tuple(k for k, _ in fixed)}
    return held, by_item


def _label_rows(D: Data, mid: str, views: list[str], thr: dict) -> dict:
    """tta20's label table (mm^2, by group) of the reading at the thresholds `thr`."""
    import tta20 as T
    from scipy import ndimage

    from ink9um_train import depth_score as DSC

    acc = {}
    for it in D.its:
        a = None
        for p in it["parts"]:
            M = D.maps(mid, p, views)
            m = np.mean([M[v] for v in views], 0)
            _, _, g, o, rd = T._tiers(m, p, thr)
            ink, sc = p["ink"], p["scored"]
            y = ink[sc]
            d_ink = (ndimage.distance_transform_edt(~ink) * p["pitch_um"] / 1000)[sc]
            d_no = (ndimage.distance_transform_edt(ink) * p["pitch_um"] / 1000)[sc]
            a = DSC._add(a, T._count(g[sc], o[sc], rd[sc], y, d_ink, d_no))
        acc[it["id"]] = a
    return T._label_table(acc, D.its)


def _sweep(D: Data, mid: str, views: list[str]) -> dict:
    from ink9um_train import depth_score as DSC

    out = {}
    for it in D.its:
        for p in it["parts"]:
            M = D.maps(mid, p, views)
            out[it["id"]] = DSC._add(out.get(it["id"]), DSC._label_counts(np.mean([M[v] for v in views], 0), p))
    return out


def _labels(D: Data, mid: str, readings: dict[str, list[str]], ref: dict) -> dict:
    """Rule 3 for each reading: D1's own thresholds against A's recorded purity (all items; leaving each scroll out),
    and the label tables at D's thresholds and at its own."""
    from ink9um_train import approach_d as AD

    out = {}
    for name, views in readings.items():
        sw = _sweep(D, mid, views)
        groups = {g: AD.GROUPS[g] for g in GROUPS_REF}
        own = choose_thresholds(sw, D.pitch, groups, ref, AD.GRID)
        loso = {}
        for held, held_ids in AD.SCROLLS.items():
            gs = {g: [i for i in ids if i not in held_ids] for g, ids in groups.items()}
            gs = {g: ids for g, ids in gs.items() if ids}
            thr = choose_thresholds(sw, D.pitch, gs, {g: ref[g] for g in gs}, AD.GRID)
            loso[held] = {"thresholds": thr,
                          "on_held_out": {t: AD._at(sw, "ink" if t != "red" else "noink", thr[t], held_ids)
                                          for t in thr if thr[t] is not None}}
        full = full_thresholds(own)
        out[name] = {"views": views, "own_thresholds": own, "leave_one_scroll_out": loso,
                     "at_D_thresholds": _label_rows(D, mid, views, D_THR),
                     "at_own_thresholds": _label_rows(D, mid, views, full)}
        log(f"labels {name}: own thresholds {own}")
    return out


def _agreement(D: Data, mid: str, views: list[str], thr: dict) -> dict:
    """F>=k of the reading's views (green where >= k views mark green, red where >= k mark red and none green)."""
    import tta20 as T
    from scipy import ndimage

    from ink9um_train import depth_score as DSC

    ks = [k for k in (1, 2, 3, 5, 10, 15, 20) if k <= len(views)]
    acc = {k: {} for k in ks}
    for it in D.its:
        a = {k: None for k in ks}
        for p in it["parts"]:
            M = D.maps(mid, p, views)
            gc = np.zeros(p["scored"].shape, np.uint8)
            rc = np.zeros(p["scored"].shape, np.uint8)
            for v in views:
                _, _, g, _, rd = T._tiers(M[v], p, thr)
                gc += g
                rc += rd
            ink, sc = p["ink"], p["scored"]
            y = ink[sc]
            d_ink = (ndimage.distance_transform_edt(~ink) * p["pitch_um"] / 1000)[sc]
            d_no = (ndimage.distance_transform_edt(ink) * p["pitch_um"] / 1000)[sc]
            for k in ks:
                g, rd = gc >= k, (rc >= k) & (gc == 0)
                a[k] = DSC._add(a[k], T._count(g[sc], np.zeros_like(g[sc]), rd[sc], y, d_ink, d_no))
        for k in ks:
            acc[k][it["id"]] = a[k]
    return {f"F>={k}": T._label_table(acc[k], D.its) for k in ks}


def _label_greedy(D: Data, mid: str, ref: dict, steps: int = LABEL_GREEDY_STEPS) -> list[dict]:
    """The view combination with the most green at A's recorded purity (rule 3's threshold for each combination):
    greedy forward selection over POOL, the green found pooled over the 8 items (mm^2)."""
    from concurrent.futures import ProcessPoolExecutor

    from ink9um_train import approach_d as AD
    from ink9um_train import paths

    groups = {g: AD.GROUPS[g] for g in GROUPS_REF}

    def found(sw, thr):
        if thr["green"] is None:
            return 0.0
        k = int(np.argmin(np.abs(AD.GRID["ink"] - thr["green"])))
        w = {i: (D.pitch[i] / 1000) ** 2 for i in D.ids}
        right = sum(sw[i]["ink"][k, 0] * w[i] for i in D.ids)
        cls = sum(sw[i]["ink_px"] * w[i] for i in D.ids)
        return right / cls if cls else 0.0

    import multiprocessing as mp

    chosen, path = [], []
    n = max(1, paths.cpu_budget() // 4)
    _SW_D["D"] = D                                       # inherited by the forked workers (no reload per worker)
    with ProcessPoolExecutor(n, mp_context=mp.get_context("fork")) as ex:
        for _ in range(steps):
            trials = [chosen + [v] for v in POOL if v not in chosen]
            sws = list(ex.map(_sweep_job, [(mid, t) for t in trials]))
            res = []
            for t, sw in zip(trials, sws):
                thr = choose_thresholds(sw, D.pitch, groups, ref, AD.GRID)
                res.append((found(sw, thr), t, thr))
            f, t, thr = max(res, key=lambda r: r[0])
            if path and f <= path[-1]["green_found"]:
                break
            chosen = t
            path.append({"views": t, "thresholds": thr, "green_found": round(float(f), 4)})
            log(f"label greedy step {len(t)}: {'+'.join(t)} green {f:.4f} at {thr['green']}")
    return path


_SW_D: dict = {}


def _sweep_job(args):
    mid, views = args
    return _sweep(_SW_D["D"], mid, views)


def stage_search(label_greedy: bool = True) -> Path:
    models = json.loads((out_dir() / "models.json").read_text())
    mid = models["pick"]
    D = Data()
    D.load(mid, POOL)
    rec = search_record(D, mid, label_greedy)
    f = out_dir() / "search.json"
    f.write_text(json.dumps(rec, indent=1, default=float))
    return f


def search_record(D: Data, mid: str, label_greedy: bool = True) -> dict:
    from ink9um_train import sentinel as SN

    tab = SN.Table(list(D.items.values()))
    cache: dict = {}
    sel = _select(D, tab, mid, D.ids, cache)                                     # rule 2 on all 8 items
    log(f"reading: pick {sel['pick']} = {sel['pick_views']} ({sel['means'][sel['pick']]:.4f}); best {sel['best']}")
    held, by_item = _held_out(D, tab, mid, cache)
    ref = recorded_reference("A")
    readings = {"picked": sel["pick_views"], "D's reading": PROD, "mean of tta20's 20": TTA20, "greedy": sel["greedy"]}
    labels = _labels(D, mid, readings, ref)
    agree = (_agreement(D, mid, sel["pick_views"], full_thresholds(labels["picked"]["own_thresholds"]))
             if len(sel["pick_views"]) >= 3 else None)
    agree20 = _agreement(D, mid, TTA20, full_thresholds(labels["mean of tta20's 20"]["own_thresholds"]))
    lg = _label_greedy(D, mid, ref) if label_greedy else None
    rows = {k: _row(tab, k, D.ids) for k in cache}
    rec = {"model": mid, "items": D.ids, "pool": POOL, "families": FAMILIES, "selection": {
        k: sel[k] for k in ("screen", "greedy", "greedy_trace", "shortlist", "means", "paired_vs_best", "best", "tied",
                            "pick", "pick_views")},
           "scored_readings": rows, "leave_one_scroll_out": held, "held_out_item_mean": by_item,
           "labels": labels, "agreement_picked": agree, "agreement_20": agree20, "label_greedy": lg,
           "reference_A_recorded": ref, "recorded_detection": recorded_detection(),
           "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    return json.loads(json.dumps(rec, default=float))


# ------------------------------------------------------------------------------------------------- report
def stage_report() -> Path:
    m = json.loads((out_dir() / "models.json").read_text())
    s = json.loads((out_dir() / "search.json").read_text()) if (out_dir() / "search.json").exists() else None
    rd = m["recorded"]
    L = [f"# D1 evaluation ({m['written']})", "",
         "Eight held-out sentinel items, forward reading, ink found at FPR 0.5 % (mean ± paired SE). Recorded A-D "
         "numbers on the same items and pixels (tta20): " + ", ".join(
             f"{a} production {v['production']:.3f} / mean of 20 {v['mean20']:.3f}" for a, v in rd.items()), "",
         "## Models (D's reading: plain, depth ×1.25 / in-plane ×0.8, 180°)", "",
         "| Model | Kind | Ink found | vs pick | AUC / AP | False ink by strokes |", "|---|---|---|---|---|---|"]
    for k, r in m["rows"].items():
        d = r.get("minus_ref")
        vs = "–" if not d else f"{d['diff']:+.3f} ± {d['se']:.3f}"
        name = f"**{k}**" if k == m["pick"] else k
        L.append(f"| {name} | {r['kind']} | {r['mean']:.3f} ± {r['se']:.3f} | {vs} | {r['auc']:.3f} / {r['ap']:.3f} | "
                 f"{100 * r['false_ink_by_strokes']:.2f} % |")
    if s:
        sel = s["selection"]
        L += ["", f"## Readings of {s['model']}", "",
              f"Pick (rule 2): **{sel['pick']}** = {' + '.join(sel['pick_views'])}; best by mean {sel['best']}; "
              f"tied within 1 SE: {', '.join(sel['tied'])}.", "",
              "| Reading | Views | Ink found | AUC / AP | False ink by strokes |", "|---|---|---|---|---|"]
        for k, r in sorted(s["scored_readings"].items(), key=lambda kv: -kv[1]["mean"]):
            L.append(f"| {k} | {len(k.split(' + '))} | {r['mean']:.3f} ± {r['se']:.3f} | {r['auc']:.3f} / {r['ap']:.3f} |"
                     f" {100 * r['false_ink_by_strokes']:.2f} % |")
        L += ["", "Screen, every single view (point estimate): " + ", ".join(
            f"{k.split(': ', 1)[1]} {v:.3f}" for k, v in sorted(sel["screen"].items(), key=lambda kv: -kv[1])
            if k.startswith("single: ")), "",
              "Leaving each scroll out (the whole selection on the other scrolls, scored on the held-out one), item "
              "mean: " + ", ".join(f"{k} {v:.3f}" for k, v in s["held_out_item_mean"].items()), ""]
        L += ["## Automatic labels", "", "D1's own thresholds by C's rule against A's recorded production purity:", ""]
        for name, lab in s["labels"].items():
            L.append(f"- {name}: {lab['own_thresholds']}")
        L += ["", "| Reading | Thresholds | Group | Green found / wrong (real) | Red found / wrong |",
              "|---|---|---|---|---|"]
        for name, lab in s["labels"].items():
            for which in ("at_D_thresholds", "at_own_thresholds"):
                for g, row in lab[which].items():
                    gr, rr = row["green"], row["red"]
                    L.append(f"| {name} | {which[3:].replace('_', ' ')} | {g} | {100 * (gr['found_share'] or 0):.1f} % / "
                             f"{100 * (gr['wrong_share'] or 0):.2f} % ({100 * (gr['real_errors_share'] or 0):.2f} %) | "
                             f"{100 * (rr['found_share'] or 0):.1f} % / {100 * (rr['wrong_share'] or 0):.2f} % |")
        if s.get("label_greedy"):
            L += ["", "Label-view search (most green at A's recorded purity): " + "; ".join(
                f"{'+'.join(p['views'])} {100 * p['green_found']:.1f} % at {p['thresholds']['green']}"
                for p in s["label_greedy"])]
    f = out_dir() / "d1_eval.md"
    f.write_text("\n".join(L) + "\n")
    return f


if __name__ == "__main__":
    stage = sys.argv[1]
    {"models": stage_models, "views": stage_views, "search": stage_search, "report": stage_report}[stage]()
