"""combo_search: per approach, which combination of the 20 test-time views (tta20.py's maps) gives the most automatic
labels at the production reading's purity (2026-10-24; "which combinations of TTA ... show the highest amount
of high confidence ink in auto labels ... while still scoring the least amount of false positives").

  combination  the mean of the chosen views' forward probabilities, read with the approach's rule structure
               (approach_d._rule_scores: green / orange on the probability smoothed 0.05 mm, red on its maximum within
               +-0.27 mm)
  its score    green: the loosest threshold at which its real errors (wrong ink marks farther than 0.1 mm from labelled
               ink) are no larger a share of its marks than the production reading's at the approach's own green
               threshold, in each group (the six ESRF items, Paris 4 w02: C's label-study rule); the score is the share
               of the labelled ink it then finds (pixels pooled). red: the loosest threshold at which it is at least as
               pure as the production reading on every item; the score is the share of the no-ink it then finds
  search       greedy forward selection from the best single view, adding the view that raises the score most, up to
               all 20 (ties: the cheaper); separately for green and for red; each step also reported with ink found at
               FPR 0.5 %
  held out     the green search repeated leaving each scroll out (selection and thresholds on the other scrolls), scored
               on the held-out scroll: whether the chosen combination holds where it was not chosen
  output       $DS_ROOT/tta20/<approach>/combo.json
usage (box): DS_ROOT=... INK9UM_DATA=... INK9UM_LAYOUT=all1 python combo_search.py A   (CPU only; maps from tta20.py)
"""
import json
import sys
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ink9um_train import approach_d as AD
from ink9um_train import depth_score as DSC
from ink9um_train import depth_search as DS
from ink9um_train import sentinel as SN

import tta20

_P: dict = {}


def _load(a: str) -> None:
    its = DSC.box_items(DS.items())
    parts = [(it["id"], p) for it in its for p in it["parts"]]
    maps = {p["id"]: tta20._maps(a, p["id"], p["box"]) for _, p in parts}
    _P.update(a=a, its=its, parts=parts, maps=maps)


def _sweep(views: tuple) -> dict:
    """{item: {"ink": (T, 3), "noink": (T, 2), ...}} for the mean of `views` (depth_score._label_counts per part)."""
    out = {}
    for iid, p in _P["parts"]:
        m = np.mean([_P["maps"][p["id"]][v] for v in views], 0)
        out[iid] = DSC._add(out.get(iid), DSC._label_counts(m, p))
    return out


def _score(sw: dict, ref: dict, thr: dict, ids_by_group: dict, eval_ids: list) -> dict:
    t = tta20._choose(sw, ref, ids_by_group, thr)
    g = AD._at(sw, "ink", t["green"], eval_ids) if t["green"] is not None else None
    r = AD._at(sw, "noink", t["red"], eval_ids) if t["red"] is not None else None
    return {"thresholds": t, "green": g, "red": r,
            "green_found": (g or {}).get("found") or 0.0, "red_found": (r or {}).get("found") or 0.0}


def _greedy(target: str, ref: dict, thr: dict, groups: dict, eval_ids: list, pool) -> list:
    chosen, path, left = [], [], list(tta20.VIEWS)
    best_prev = -1.0
    while left:
        cands = [tuple(chosen + [v]) for v in left]
        sws = list(pool.map(_sweep, cands))
        scored = [(_score(sw, ref, thr, groups, eval_ids), c) for sw, c in zip(sws, cands)]
        s, c = max(scored, key=lambda x: x[0][f"{target}_found"])
        chosen = list(c)
        left = [v for v in left if v not in chosen]
        path.append({"views": chosen[:], **{k: s[k] for k in ("thresholds", "green", "red")}})
        log(f"{_P['a']} {target} step {len(chosen)}: {'+'.join(chosen)} green {s['green_found']:.4f} red {s['red_found']:.4f} "
            f"thr {s['thresholds']}")
        best_prev = max(best_prev, s[f"{target}_found"])
    return path


def run(a: str) -> None:
    t0 = time.time()
    _load(a)
    ap = DS.APPROACHES[a]
    thr = {k: ap["thr"][k] for k in ("green", "orange", "red")}
    with ProcessPoolExecutor(max_workers=int(__import__("os").environ.get("COMBO_WORKERS", "8")), mp_context=mp.get_context("fork")) as pool:   # children share the maps
        ref = _sweep(tuple(ap["views"]))
        allids = [i for ids in AD.GROUPS.values() for i in ids]
        res = {"approach": a, "production_views": ap["views"],
               "production": _score(ref, ref, thr, AD.GROUPS, allids)}
        for target in ("green", "red"):
            res[f"greedy_{target}"] = _greedy(target, ref, thr, AD.GROUPS, allids, pool)
            log(f"{a} greedy {target} done ({time.time() - t0:.0f} s)")
        loso = {}
        for held, held_ids in AD.SCROLLS.items():
            groups = {g: [i for i in ids if i not in held_ids] for g, ids in AD.GROUPS.items()}
            groups = {g: ids for g, ids in groups.items() if ids}
            path = _greedy("green", ref, thr, groups, [i for ids in groups.values() for i in ids], pool)
            best = max(path, key=lambda s: (s["green"] or {}).get("found") or 0)
            sw = _sweep(tuple(best["views"]))
            t = best["thresholds"]
            loso[held] = {"views": best["views"], "thresholds": t,
                          "held_out": AD._at(sw, "ink", t["green"], held_ids) if t["green"] is not None else None,
                          "production_held_out": AD._at(ref, "ink", thr["green"], held_ids)}
            log(f"{a} held out {held} ({time.time() - t0:.0f} s)")
        res["leave_one_scroll_out_green"] = loso
    # ink found at FPR 0.5 % for the best combinations
    best = {f"best_{tg}": max(res[f"greedy_{tg}"], key=lambda s: (s[tg] or {}).get("found") or 0)["views"]
            for tg in ("green", "red")}
    det = {}
    for name, views in best.items():
        per = []
        for it in _P["its"]:
            item = SN.Item({"id": it["id"], "parts": it["parts"]})
            t = np.concatenate([np.mean([_P["maps"][p["id"]][v] for v in views], 0).reshape(-1)[ix]
                                for p, ix in zip(it["parts"], item.idx)])
            per.append(SN.evaluate(item, t, np.zeros_like(t))[0]["tpr@fpr0.5%"])
        det[name] = {"views": views, "ink_found_fpr0.5": round(float(np.mean(per)), 4)}
    res["detection_of_best"] = det
    res["seconds"] = round(time.time() - t0)
    (tta20.OUT / a / "combo.json").write_text(json.dumps(res, indent=1, default=float))
    log(f"COMBO_DONE {a} in {time.time() - t0:.0f} s")


def log(m):
    print(f"[combo {time.strftime('%H:%M:%S')}] {m}", flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
