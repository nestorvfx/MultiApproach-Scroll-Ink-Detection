"""depth_search's scoring (experiments/depth_search/README.md, "The test", fixed before any score).

Every reading is an approach's probability, the mean of its views read forward, with the decoy the same of its
depth-reversed views, scored as the sentinel scores one view (sentinel.evaluate on the pooled ranks of the two: ink
found at FPR 0.5 % with the 1 mm block bootstrap, AUC / AP, the decoy cut, false ink next to strokes) and by the
automatic-label rules (approach_d: found, wrong, real errors beyond 0.1 mm, over a threshold sweep). The items are the
sentinel's eight, each part cut to its render box (the scored pixels + 256 px) where our renders exist; the bootstrap
blocks and draws are the same for every reading and approach, so every difference is paired.

Readings:
- depth s: the render moved s um along its normal (17: -118.4 ... +118.4, positive toward higher layers = the scroll
  axis), depth_search.make_depths;
- official: the sentinel's own render (the check of ours); `pipeline <reading>`: the production reading of it (the
  mean of the views' pooled ranks, re-ranked);
- rule t R: the push / pull viewer's auto depth per pixel over the depths within +-R steps (14.8 um): the probability
  smoothed at stroke scale (Gaussian 0.05 mm over the surface, the green rule's); where its highest reaches t, the
  probability at that depth, elsewhere at the depth of its lowest (ties: the depth nearest the surface);
- mean R / max R: the probability's mean / maximum over the depths within +-R;
- real raw / real smooth: the rule's depth at the approach's own very-likely threshold over the full range, made a
  surface (as chosen, and smoothed with a 0.1 mm Gaussian), the thick volume re-sampled along it and read again
  (forward on the forward rule's surface, reversed on the reversed rule's).
The rule's t and every R are also chosen leaving one scroll out (the best mean over the other scrolls' items).

    INK9UM_DATA=/workspace/de/data INK9UM_RUNS=/workspace/de/runs INK9UM_LAYOUT=all1 \\
        python -m ink9um_train.depth_search score          (realize: python -m ink9um_train.depth_search realize)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ink9um_train import approach_d as AD
from ink9um_train import depth_search as DS
from ink9um_train import paths
from ink9um_train import select_model as S
from ink9um_train import sentinel as SN

SMOOTH_MM = 0.05                                     # the viewer's and the green rule's stroke scale
REAL_SMOOTH_MM = 0.1                                 # the realized surface's smoothing
STEP_UM = 14.8
RANGES = (1, 2, 4, 6, 8)                             # +-R depth steps: +-14.8 ... +-118.4 um
T_GRID = [round(float(t), 3) for t in np.arange(0.30, 0.901, 0.05)]
FULL = RANGES[-1]
NAMES = [DS.depth_name(s) for s in DS.SHIFTS_UM]
ZERO = DS.depth_name(0.0)
KEY = "tpr@fpr0.5%"
SCROLLS = AD.SCROLLS
OUT = DS.ROOT / "results"


def log(msg: str) -> None:
    print(f"[depth_score {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------- the rule
def smooth(p: np.ndarray, valid: np.ndarray, pitch_um: float, mm: float) -> np.ndarray:
    """A map smoothed over the surface (Gaussian of mm, normalised by the surface's share; approaches.certain_tiers's
    ink score)."""
    from scipy import ndimage

    sig = mm * 1000 / pitch_um
    num = ndimage.gaussian_filter(np.where(valid, p, 0).astype(np.float32), sig)
    den = ndimage.gaussian_filter(valid.astype(np.float32), sig)
    return np.where(valid, num / np.maximum(den, 1e-6), 0).astype(np.float32)


def searched(R: int) -> list[int]:
    """The depths within +-R steps, the nearest to the surface first (equal distance: the deeper first, as the viewer's
    stable sort): argmax / argmin take the first of equals, as the viewer's strict comparisons."""
    return sorted((k for k, s in enumerate(DS.SHIFTS_UM) if abs(s) <= R * STEP_UM + 1e-6),
                  key=lambda k: abs(DS.SHIFTS_UM[k]))


def rule_depth(sm: np.ndarray, R: int, t: float) -> np.ndarray:
    """Per pixel the depth (index into SHIFTS_UM) the viewer's auto depth picks from the smoothed maps sm (17, h, w)."""
    ks = np.asarray(searched(R))
    sub = sm[ks]
    hi, lo = sub.argmax(0), sub.argmin(0)
    top = np.take_along_axis(sub, hi[None], 0)[0]
    return ks[np.where(top >= t, hi, lo)]


def at_depth(P: np.ndarray, k: np.ndarray) -> np.ndarray:
    return np.take_along_axis(P, k[None], 0)[0]


# ------------------------------------------------------------------------------------------------- items and maps
def box_items(raw: list[dict]) -> list[dict]:
    """The sentinel's items, each part cut to its render box, scored where our renders have papyrus."""
    out = []
    for it in raw:
        parts = []
        for p in it["parts"]:
            ry0, ry1, rx0, rx1 = DS.render_box(p)
            v = DS.read_valid(DS.depth_dir(p["id"], ZERO))
            sc = p["scored"][ry0:ry1, rx0:rx1] & v
            parts.append({"id": p["id"], "kind": it["kind"], "pitch_um": p["pitch_um"], "scored": sc,
                          "ink": p["ink"][ry0:ry1, rx0:rx1] & sc, "valid": v, "box": (ry0, ry1, rx0, rx1),
                          "dropped": int((p["scored"][ry0:ry1, rx0:rx1] & ~v).sum())})
        out.append({"id": it["id"], "pitch_um": it["pitch_um"], "parts": parts})
    return out


def view_maps(pid: str, name: str, a: str, rev: bool, box=None) -> list[np.ndarray]:
    views = DS.APPROACHES[a]["views"]
    with np.load(DS.maps_dir(pid, name) / f"{a}.npz") as z:
        ms = [z[v + ("|r" if rev else "")].astype(np.float32) for v in views]
    if box is not None:
        y0, y1, x0, x1 = box
        ms = [m[y0:y1, x0:x1] for m in ms]
    return ms


def prob(pid: str, name: str, a: str, rev: bool, box=None) -> np.ndarray:
    """The mean of the approach's views (forward, or depth-reversed), rounded to float16 as depth_search.compact
    stores it, so every depth's reading is computed alike."""
    mf = DS.maps_dir(pid, name) / f"{a}.mean.npz"
    if mf.exists():
        with np.load(mf) as z:
            m = z["r" if rev else "f"].astype(np.float32)
        if box is not None:
            y0, y1, x0, x1 = box
            m = m[y0:y1, x0:x1]
        return m
    return np.mean(view_maps(pid, name, a, rev, box), 0).astype(np.float16).astype(np.float32)


class PartMaps:
    """One approach on one part: the 17 depths' probabilities and their stroke-smoothed maps, forward and reversed."""

    def __init__(self, p: dict, a: str):
        self.p, self.a = p, a
        self.P = {r: np.stack([prob(p["id"], n, a, r) for n in NAMES]) for r in (False, True)}
        self.sm = {r: np.stack([smooth(m, p["valid"], p["pitch_um"], SMOOTH_MM) for m in self.P[r]])
                   for r in (False, True)}
        self._hl: dict = {}

    def highest_lowest(self, rev: bool, R: int):
        """rule_depth's pieces for every t at once: the depth of the highest and of the lowest smoothed value, and the
        highest value."""
        if (rev, R) not in self._hl:
            ks = np.asarray(searched(R))
            sub = self.sm[rev][ks]
            hi, lo = sub.argmax(0), sub.argmin(0)
            self._hl[(rev, R)] = (ks[hi].astype(np.int8), ks[lo].astype(np.int8),
                                  np.take_along_axis(sub, hi[None], 0)[0])
        return self._hl[(rev, R)]

    def readout(self, key: str, rev: bool) -> np.ndarray:
        P = self.P[rev]
        kind, *arg = key.split(" ")
        if kind == "depth":
            return P[NAMES.index(arg[0])]
        if kind == "official":
            return prob(self.p["id"], DS.OFFICIAL, self.a, rev, self.p["box"])
        if kind == "rule":
            t, R = float(arg[0][1:]), int(arg[1][1:])
            khi, klo, top = self.highest_lowest(rev, R)
            return at_depth(P, np.where(top >= t, khi, klo).astype(np.int64))
        if kind in ("mean", "max"):
            sub = P[searched(int(arg[0][1:]))]
            return sub.mean(0) if kind == "mean" else sub.max(0)
        if kind == "real":
            return prob(self.p["id"], f"real_{self.a}_{arg[0]}_{'r' if rev else 'f'}", self.a, rev)
        raise KeyError(key)


def keys_for(a: str) -> list[str]:
    thr = DS.APPROACHES[a]["thr"]
    ts = sorted(set(T_GRID) | {thr["green"], thr["orange"]})
    return ([f"depth {n}" for n in NAMES] + ["official"]
            + [f"rule t{t:.3f} R{R}" for R in RANGES for t in ts]
            + [f"{k} R{R}" for k in ("mean", "max") for R in RANGES])


def has_real(raw_items: list[dict], a: str) -> bool:
    return all(any((DS.maps_dir(p["id"], f"real_{a}_{x}_{d}") / f"{a}{e}.npz").exists() for e in ("", ".mean"))
               for it in raw_items for p in it["parts"] for x in ("raw", "smooth") for d in ("f", "r"))


# ------------------------------------------------------------------------------------------------- scoring workers
_G: dict = {}


def _task(key: str):
    it, v = _G["item"], _G["vec"][key]
    if isinstance(v, list):                              # the production reading: the views' pooled ranks, re-ranked
        rs = [S._pooled_rank(f, r) for f, r in v]
        t, d = S._pooled_rank(np.mean([x for x, _ in rs], 0), np.mean([y for _, y in rs], 0))
    else:
        t, d = S._pooled_rank(*v)
    r, b = SN.evaluate(it, t, d)
    return key, r, b.astype(np.float32)


def _evaluate(item: SN.Item, vecs: dict) -> dict:
    import multiprocessing as mp

    _G.update(item=item, vec=vecs)
    n = max(1, min(len(vecs), paths.cpu_budget() // 3))
    with mp.get_context("fork").Pool(n) as pool:
        return {k: (r, b) for k, r, b in pool.imap_unordered(_task, list(vecs))}


_FAR: dict = {}                                       # part id -> scored pixels farther than the fringe from ink


def _label_counts(m: np.ndarray, p: dict) -> dict:
    """approach_d._sweeps on one map: per threshold ink marks (right, wrong, wrong beyond the fringe) and no-ink marks
    (right, wrong) over the scored pixels."""
    from scipy import ndimage

    si, sn = AD._rule_scores(m, p["valid"], p["pitch_um"])
    ink, sc = p["ink"], p["scored"]
    if p["id"] not in _FAR:                               # the same for every reading of the part
        _FAR[p["id"]] = (ndimage.distance_transform_edt(~ink) * p["pitch_um"] / 1000 > AD.FRINGE_MM)[sc]
    far = _FAR[p["id"]]
    y, a, b = ink[sc], si[sc], sn[sc]

    def ge(v, ts):
        s = np.sort(v)
        return s.size - np.searchsorted(s, ts, "left")

    def le(v, ts):
        return np.searchsorted(np.sort(v), ts, "right")

    gi, gn = AD.GRID["ink"], AD.GRID["noink"]
    return {"ink": np.stack([ge(a[y], gi), ge(a[~y], gi), ge(a[~y & far], gi)], 1).astype(np.int64),
            "noink": np.stack([le(b[~y], gn), le(b[y], gn)], 1).astype(np.int64),
            "ink_px": int(y.sum()), "noink_px": int((~y).sum())}


def _add(acc: dict | None, c: dict) -> dict:
    if acc is None:
        return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in c.items()}
    return {k: acc[k] + c[k] for k in acc}


# ------------------------------------------------------------------------------------------------- the run
def score_approach(a: str, raw: list[dict], its: dict, label_keys_fn) -> dict:
    """Every reading of approach a on every item: the sentinel's metrics; then the automatic labels for the readings
    label_keys_fn(results) names."""
    real = has_real(raw, a)
    keys = keys_for(a) + (["real raw", "real smooth"] if real else [])
    res, boots, cache = {}, {}, {}
    for it in raw:
        t0 = time.time()
        item = its[it["id"]]
        vec: dict = {k: ([], []) for k in keys}
        pipes = {f"pipeline {n}": [] for n in (ZERO, DS.OFFICIAL)}
        for p, ix in zip(it["parts"], item.idx):
            pm = PartMaps(p, a)
            cache[p["id"]] = pm
            for k in keys:
                vec[k][0].append(pm.readout(k, False).reshape(-1)[ix])
                vec[k][1].append(pm.readout(k, True).reshape(-1)[ix])
            for n in (ZERO, DS.OFFICIAL):
                box = p["box"] if n == DS.OFFICIAL else None
                f, r = view_maps(p["id"], n, a, False, box), view_maps(p["id"], n, a, True, box)
                pipes[f"pipeline {n}"].append([(x.reshape(-1)[ix], y.reshape(-1)[ix]) for x, y in zip(f, r)])
        vecs = {k: (np.concatenate(f), np.concatenate(r)) for k, (f, r) in vec.items()}
        nv = len(DS.APPROACHES[a]["views"])
        for k, per_part in pipes.items():
            vecs[k] = [(np.concatenate([pp[v][0] for pp in per_part]), np.concatenate([pp[v][1] for pp in per_part]))
                       for v in range(nv)]
        for k, (r, b) in _evaluate(item, vecs).items():
            res.setdefault(k, {})[it["id"]] = r
            boots.setdefault(k, {})[it["id"]] = b
        del vecs, vec, pipes
        log(f"{a} {it['id']}: {len(keys) + 2} readings in {time.time() - t0:.0f} s")
    ids = [it["id"] for it in raw]
    loso = choose_loso(res, ids, a)
    for fam, by_scroll in loso.items():                   # the leave-one-scroll-out readings, item by item
        key = f"{fam} (LOSO)"
        res[key], boots[key] = {}, {}
        for scroll, ch in by_scroll.items():
            for i in (i for i in SCROLLS[scroll] if i in ids):
                res[key][i], boots[key][i] = {**res[ch["key"]][i], "chosen": ch["key"]}, boots[ch["key"]][i]
    labels = {}
    for k in label_keys_fn(a, loso, real):
        per_item = {}
        for it in raw:
            acc = None
            for p in it["parts"]:
                kk = k if not k.endswith("(LOSO)") else res[k][it["id"]]["chosen"]
                acc = _add(acc, _label_counts(cache[p["id"]].readout(kk, False), p))
            per_item[it["id"]] = acc
        labels[k] = per_item
    return {"res": res, "boots": boots, "loso": loso, "labels": labels, "real": real}


def choose_loso(res: dict, ids: list[str], a: str) -> dict:
    """Per family (rule: t and R; mean, max: R) and held-out scroll: the reading with the best mean ink found over the
    other scrolls' items."""
    fams = {"rule": [k for k in res if k.startswith("rule ")], "mean": [k for k in res if k.startswith("mean ")],
            "max": [k for k in res if k.startswith("max ")]}
    out = {}
    for fam, ks in fams.items():
        out[fam] = {}
        for scroll, held in SCROLLS.items():
            train = [i for i in ids if i not in held]
            if not train or not any(i in ids for i in held):
                continue
            best = max(ks, key=lambda k: np.mean([res[k][i][KEY] for i in train]))
            out[fam][scroll] = {"key": best, "train_mean": round(float(np.mean([res[best][i][KEY] for i in train])), 4)}
    return out


def label_keys(a: str, loso: dict, real: bool) -> list[str]:
    thr = DS.APPROACHES[a]["thr"]
    ks = [f"depth {ZERO}", "official", f"rule t{thr['orange']:.3f} R{FULL}", f"rule t{thr['green']:.3f} R{FULL}",
          f"mean R{FULL}", f"max R{FULL}", "rule (LOSO)", "mean (LOSO)", "max (LOSO)"]
    return ks + (["real raw", "real smooth"] if real else [])


def summary(res: dict, boots: dict, ids: list[str], base: str) -> dict:
    """Per reading: the mean over the items with its SE, the paired difference to `base`, AUC / AP / false ink next
    to strokes / the decoy cut's true FDR at 1 % (means over the items)."""
    out = {}
    bm = np.mean([boots[base][i] for i in ids], 0)
    for k in res:
        if not all(i in res[k] for i in ids):
            continue
        m = np.mean([boots[k][i] for i in ids], 0)
        f1 = [res[k][i]["q0.01"]["true_fdr"] for i in ids if res[k][i]["q0.01"]["true_fdr"] is not None]
        out[k] = {"mean": round(float(np.mean([res[k][i][KEY] for i in ids])), 4), "se": round(float(np.std(m)), 4),
                  "minus_" + base.replace(" ", "_"): round(float(np.mean([res[k][i][KEY] for i in ids])
                                                               - np.mean([res[base][i][KEY] for i in ids])), 4),
                  "paired_se": round(float(np.std(m - bm)), 4),
                  "auc": round(float(np.mean([res[k][i]["auc"] for i in ids])), 4),
                  "ap": round(float(np.mean([res[k][i]["ap"] for i in ids])), 4),
                  "false_ink_by_strokes": round(float(np.mean([res[k][i]["halo"]["fpr_near"] for i in ids])), 4),
                  "decoy_true_fdr_1pct": round(float(np.mean(f1)), 4) if f1 else None,
                  "decoy_items_detecting": len(f1),
                  "items": {i: res[k][i][KEY] for i in ids}}
    return out


def label_at(sw: dict, side: str, t: float, ids: list[str]) -> dict:
    """As docs/METRICS.md §2: found = the mean over the items of the share of the class marked; wrong = the share of
    all marks that are the other class, real errors = of all ink marks wrong farther than 0.1 mm from labelled ink
    (both pooled over the items; approach_d._at)."""
    r = AD._at(sw, side, t, ids)
    k = int(np.argmin(np.abs(AD.GRID[side] - t)))
    cls = "ink_px" if side == "ink" else "noink_px"
    shares = [sw[i][side][k][0] / sw[i][cls] for i in ids if sw[i][cls]]
    return {**r, "found": float(np.mean(shares)) if shares else None, "found_pooled": r["found"]}


def label_table(labels: dict, a: str, ids: list[str]) -> dict:
    """At the approach's own thresholds per group (six ESRF items, Paris 4 w02, all 8), and a threshold sweep over
    all 8 (every 0.02)."""
    thr = DS.APPROACHES[a]["thr"]
    groups = {g: [i for i in gi if i in ids] for g, gi in {**AD.GROUPS, "all 8 items": ids}.items()}
    groups = {g: gi for g, gi in groups.items() if gi}
    out = {}
    for k, sw in labels.items():
        own = {tier: {g: label_at(sw, "ink" if tier != "red" else "noink", t, gi) for g, gi in groups.items()}
               for tier, t in thr.items()}
        sweep = {"ink": {f"{t:.3f}": label_at(sw, "ink", t, ids) for t in AD.GRID["ink"][::4]},
                 "noink": {f"{t:.3f}": label_at(sw, "noink", t, ids) for t in AD.GRID["noink"][::4]}}
        out[k] = {"own_thresholds": own, "sweep_all8": sweep}
    return out


def official_reproduction(a: str, ids: list[str]) -> dict:
    """The production reading of the sentinel's own renders, scored on the sentinel's own items (whole renders, its
    samples): its numbers again (METRICS.md), the check that this engine and scoring are the sentinel's."""
    raw = [it for it in DS.sentinel_items() if it["id"] in ids]
    out = {}
    for it in raw:
        item = SN.Item(it)
        f = [[] for _ in DS.APPROACHES[a]["views"]]
        r = [[] for _ in DS.APPROACHES[a]["views"]]
        for mid, ix in zip(item.map_ids, item.idx):
            for v, (x, y) in enumerate(zip(view_maps(mid, DS.OFFICIAL, a, False), view_maps(mid, DS.OFFICIAL, a, True))):
                f[v].append(x.reshape(-1)[ix])
                r[v].append(y.reshape(-1)[ix])
        rs = [S._pooled_rank(np.concatenate(x), np.concatenate(y)) for x, y in zip(f, r)]
        t, d = S._pooled_rank(np.mean([x for x, _ in rs], 0), np.mean([y for _, y in rs], 0))
        res, _ = SN.evaluate(item, t, d)
        out[it["id"]] = {KEY: res[KEY], "se": res["se"], "auc": res["auc"], "ap": res["ap"]}
    out["mean"] = round(float(np.mean([v[KEY] for v in out.values()])), 4)
    return out


def run(approaches=tuple(DS.APPROACHES), item_ids: list[str] | None = None) -> Path:
    """item_ids: a subset (the pilot; results go to results/pilot/)."""
    global OUT
    t0 = time.time()
    if item_ids:
        OUT = DS.ROOT / "results" / "pilot"
    raw = box_items([it for it in DS.items() if not item_ids or it["id"] in item_ids])
    its = {it["id"]: SN.Item(it) for it in raw}
    ids = [it["id"] for it in raw]
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {"items": {it["id"]: {"parts": len(it["parts"]), "scored_px": int(sum(p["scored"].sum() for p in it["parts"])),
                                "scored_dropped_no_render": int(sum(p["dropped"] for p in it["parts"]))}
                     for it in raw},
           "shifts_um": [float(s) for s in DS.SHIFTS_UM], "ranges_steps": list(RANGES), "t_grid": T_GRID,
           "approaches": {}}
    allres, allboots = {}, {}
    for a in approaches:
        ta = time.time()
        r = score_approach(a, raw, its, label_keys)
        allres[a], allboots[a] = r["res"], r["boots"]
        rec["approaches"][a] = {
            "views": DS.APPROACHES[a]["views"], "thresholds": DS.APPROACHES[a]["thr"], "realized": r["real"],
            "summary": summary(r["res"], r["boots"], ids, f"depth {ZERO}"),
            "loso": r["loso"], "labels": label_table(r["labels"], a, ids),
            "results": r["res"], "official_reproduction": official_reproduction(a, ids),
            "seconds": round(time.time() - ta)}
        np.savez(OUT / f"boots_{a}.npz", **{f"{k}|{i}": b for k, bi in r["boots"].items() for i, b in bi.items()})
        (OUT / "depth_score.json").write_text(json.dumps(rec, indent=1, default=float))
        log(f"{a} done in {time.time() - ta:.0f} s")
    cross = {}                                            # every approach's readings against A's depth 0, paired
    base = np.mean([allboots["A"][f"depth {ZERO}"][i] for i in ids], 0) if "A" in allboots else None
    if base is not None:
        for a in approaches:
            for k in (f"depth {ZERO}", "rule (LOSO)", "mean (LOSO)", "max (LOSO)",
                      f"rule t{DS.APPROACHES[a]['thr']['orange']:.3f} R{FULL}", "real raw", "real smooth"):
                if k in allboots[a] and all(i in allboots[a][k] for i in ids):
                    m = np.mean([allboots[a][k][i] for i in ids], 0)
                    cross[f"{a} {k}"] = {"mean": round(float(np.mean([allres[a][k][i][KEY] for i in ids])), 4),
                                         "minus_A_depth0": round(float(np.mean([allres[a][k][i][KEY] for i in ids])
                                                                       - np.mean([allres["A"][f"depth {ZERO}"][i][KEY]
                                                                                  for i in ids])), 4),
                                         "paired_se": round(float(np.std(m - base)), 4)}
    rec["vs_A_depth0"] = cross
    rec["seconds"] = round(time.time() - t0)
    rec["written"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (OUT / "depth_score.json").write_text(json.dumps(rec, indent=1, default=float))
    report(rec, ids)
    return OUT / "depth_score.md"


# ------------------------------------------------------------------------------------------------- realized surfaces
def realize(ps: list[dict], approaches=tuple(DS.APPROACHES)) -> None:
    """Per part and approach: the rule's depth at the approach's very-likely threshold over the full range, forward
    and reversed, made a surface (as chosen; smoothed 0.1 mm), the thick volume re-sampled along it (renders
    real_<a>_<raw|smooth>_<f|r>), then read: forward on the forward rule's surfaces, reversed on the reversed's."""
    todo = {(a, d): [] for a in approaches for d in ("f", "r")}
    for p in ps:
        pid = p["id"]
        names = {(a, x, d): f"real_{a}_{x}_{d}" for a in approaches for x in ("raw", "smooth") for d in ("f", "r")}
        if not all((DS.depth_dir(pid, n) / "render.json").exists() for n in names.values()):
            t0 = time.time()
            thick, _ = DS.load_thick(pid)
            window = DS._frag_window() if p["kind"] == "frag" else None
            valid = DS.read_valid(DS.depth_dir(pid, ZERO))
            far = ~DS.context(valid)
            pp = {**p, "valid": valid}
            for a in approaches:
                pm = PartMaps(pp, a)
                rec = {}
                for d in ("f", "r"):
                    k = rule_depth(pm.sm[d == "r"], FULL, DS.APPROACHES[a]["thr"]["orange"])
                    s_raw = np.where(valid, DS.SHIFTS_UM[k], 0).astype(np.float32)
                    s_sm = smooth(s_raw, valid, p["pitch_um"], REAL_SMOOTH_MM)
                    rec[f"depth_index_{d}"], rec[f"shift_um_raw_{d}"], rec[f"shift_um_smooth_{d}"] = \
                        k.astype(np.int8), s_raw, s_sm
                    for x, s in (("raw", s_raw), ("smooth", s_sm)):
                        vol = DS.item_volume(p["kind"], thick, s, window)
                        vol[:, far] = 0
                        DS._write_render(DS.depth_dir(pid, names[(a, x, d)]), vol, valid, p["pitch_um"],
                                         {"approach": a, "direction": d, "surface": x,
                                          "rule": f"t {DS.APPROACHES[a]['thr']['orange']} R {FULL}"})
                (DS.ROOT / "realized").mkdir(parents=True, exist_ok=True)
                np.savez_compressed(DS.ROOT / "realized" / f"{pid}__{a}.npz", **rec)
            log(f"realize {pid}: {time.time() - t0:.0f} s")
        for a in approaches:
            for d in ("f", "r"):
                todo[(a, d)] += DS.render_list([pid], [names[(a, x, d)] for x in ("raw", "smooth")])
    for (a, d), rl in todo.items():
        DS.infer(f"real_{a}_{d}", rl, approaches=(a,), directions=(d,))
    for p in ps:
        DS.compact(p["id"], [f"real_{a}_{x}_{d}" for a in approaches for x in ("raw", "smooth") for d in ("f", "r")],
                   approaches)


# ------------------------------------------------------------------------------------------------- report
def _pm(x: float, se: float) -> str:
    return f"{x:.3f} ± {se:.3f}"


def report(rec: dict, ids: list[str]) -> None:
    short = {i: i.replace("test_region_", "").replace("test_block_", "").replace("test_", "").replace("sent_", "")
             for i in ids}
    L = ["# depth_search results", "",
         f"Written {rec['written']}. Ink found at FPR 0.5 % (mean over the items ± block-bootstrap SE), each reading "
         "against the same approach's depth 0 (paired SE). Readings and metrics: "
         "ink_detection/ink9um_train/experiments/depth_search/README.md.", ""]
    base = f"depth {ZERO}"
    dk = "minus_" + base.replace(" ", "_")
    for a, r in rec["approaches"].items():
        sm = r["summary"]
        thr = r["thresholds"]
        L += [f"## {a} (views {' + '.join(r['views'])}; thresholds {thr})", "",
              f"Official renders, production reading, sentinel items: mean {r['official_reproduction']['mean']:.4f}.",
              "", "### Depth profile", "", "| depth (µm) | mean ± SE | vs depth 0 | " + " | ".join(short[i] for i in ids)
              + " |", "|---|---|---|" + "---|" * len(ids)]
        for n in NAMES + [DS.OFFICIAL]:
            k = f"depth {n}" if n != DS.OFFICIAL else "official"
            if k in sm:
                s = sm[k]
                L.append(f"| {n} | {_pm(s['mean'], s['se'])} | {s[dk]:+.3f} ± {s['paired_se']:.3f} | "
                         + " | ".join(f"{s['items'][i]:.3f}" for i in ids) + " |")
        L += ["", "### Readouts", "", "| reading | mean ± SE | vs depth 0 | AUC | AP | false ink by strokes | "
              "decoy true FDR @1 % | " + " | ".join(short[i] for i in ids) + " |", "|---|---|---|---|---|---|---|"
              + "---|" * len(ids)]
        shown = [base, "official", f"pipeline {ZERO}", f"pipeline {DS.OFFICIAL}",
                 f"rule t{thr['orange']:.3f} R{FULL}", f"rule t{thr['green']:.3f} R{FULL}", "rule (LOSO)",
                 f"mean R{FULL}", "mean (LOSO)", f"max R{FULL}", "max (LOSO)", "real raw", "real smooth"]
        for k in shown:
            if k not in sm:
                continue
            s = sm[k]
            fdr = "–" if s["decoy_true_fdr_1pct"] is None else f"{s['decoy_true_fdr_1pct']:.3f}"
            L.append(f"| {k} | {_pm(s['mean'], s['se'])} | {s[dk]:+.3f} ± {s['paired_se']:.3f} | {s['auc']:.3f} | "
                     f"{s['ap']:.3f} | {s['false_ink_by_strokes']:.3f} | {fdr} | "
                     + " | ".join(f"{s['items'][i]:.3f}" for i in ids) + " |")
        L += ["", "LOSO choices (held-out scroll: reading chosen on the others): "
              + "; ".join(f"{fam}: " + ", ".join(f"{sc} → {c['key']}" for sc, c in by.items())
                          for fam, by in r["loso"].items()), ""]
        L += ["### Automatic labels at its own thresholds (all items; found = item mean, wrong / real errors pooled)", "",
              "| reading | green found / wrong / real errors | orange found / wrong / real errors | red found / wrong |",
              "|---|---|---|---|"]
        f3 = lambda v: "–" if v is None else f"{100 * v:.1f} %"  # noqa: E731
        for k, lt in r["labels"].items():
            o = lt["own_thresholds"]
            g, oo, rd = o["green"]["all 8 items"], o["orange"]["all 8 items"], o["red"]["all 8 items"]
            L.append(f"| {k} | {f3(g['found'])} / {f3(g['wrong'])} / {f3(g['real_errors'])} | {f3(oo['found'])} / "
                     f"{f3(oo['wrong'])} / {f3(oo['real_errors'])} | {f3(rd['found'])} / {f3(rd['wrong'])} |")
        L.append("")
    if rec.get("vs_A_depth0"):
        L += ["## Against A's depth 0 (paired)", "", "| approach reading | mean | minus A depth 0 |", "|---|---|---|"]
        for k, v in rec["vs_A_depth0"].items():
            L.append(f"| {k} | {v['mean']:.3f} | {v['minus_A_depth0']:+.3f} ± {v['paired_se']:.3f} |")
    (OUT / "depth_score.md").write_text("\n".join(L) + "\n", encoding="utf-8")
