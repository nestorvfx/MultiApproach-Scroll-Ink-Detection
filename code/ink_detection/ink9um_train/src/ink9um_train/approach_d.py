"""`ink9um prod approach-d`: candidate approach D, the PHerc. 1667 network trained like A (run all1-r3d50,
experiments/all1_r3d50/README.md, "Evaluation after 40k", fixed before any score). After `ink9um prod sentinel --name
<name> --runs all1-r3d50` has scored its checkpoints, averages and greedy average with the 4-pass:

1. extra views (EXTRA: a 90-degree turn and a vertical flip) for D's best TOP_MODELS models by the 4-pass mean;
2. A and C as stored, on the same items, with their production views (REFS), so D's comparison is paired;
3. every D pipeline (one model x a set of up to MAX_VIEWS of its views) screened, the best PIPE_FULL and the best at
   each cost fully scored (sentinel.evaluate: ink found at FPR 0.5 % with the block bootstrap, AUC / AP, the decoy cut,
   false ink next to strokes); the pick is the cheapest pipeline within SE_RULE paired SE of the best (A's rule;
   cost = views, each one inference per depth direction); D alone, no ensembles;
4. D's automatic-label thresholds by C's label study rule (ink_detection_iteration/results/label_study/c_thresholds.py
   in the git mirror; its 0.1 mm fringe): the rules of approaches.certain_tiers on the pick's forward
   probability (smoothed 0.05 mm >= t: ink; maximum within +-0.27 mm <= t: no ink), swept per item;
   - green / orange: the loosest t at which D's real errors (wrong ink marks farther than FRINGE_MM from any labelled
     ink) are no larger a share of its marks than A's at 0.75 / 0.6, on the six ESRF items and on Paris 4 w02 (pooled
     per group);
   - red: the loosest t at which D is at least as pure (NPV) as A at 0.28 on every item;
   - chosen on all items and leaving one scroll out; D also scored at A's and C's thresholds.

Output: runs/approach_d/<name>/ (approach_d.json, approach_d.md, the extra and reference maps).

    INK9UM_ARCH=r3d50 ink9um prod approach-d --name r3d      (the r3d hook builds D; A and C run without it)
"""
from __future__ import annotations

import itertools
import json
import os
import time
from pathlib import Path

import numpy as np

from ink9um_train import paths
from ink9um_train import readings as RD
from ink9um_train import select_model as S
from ink9um_train import sentinel as SN

RUN = "all1-r3d50"
POLICY = list(S.POLICY)                                   # base, xy0.7, rs1.25_0.8, rot180 (the sentinel's maps)
EXTRA = ["rot90", "flipy"]                                # A's best 2-view reading used a 90-degree turn; C's flip
TOP_MODELS = 2
MAX_VIEWS = 4
PIPE_FULL = 40
SE_RULE = 1.0
REFS = {"A": {"id": "ref_A_ckpt35k", "file": "ink9um_all1-w256/A_ckpt_035000.pth", "views": ["base", "rot180"]},
        "C": {"id": "ref_C_pt1_avg", "file": "ink9um_all1-w256-pt1/C_pt1_avg_20k-30k.pth", "views": ["rot180", "flipy"]}}
# For a candidate other than D itself (approach D1, experiments/all1_r3d50_geom/README.md): B and D as stored too, each
# with its production reading (METRICS.md §2), so the comparison with all four is paired. D is the r3d50 network.
REFS_MORE = {"B": {"id": "ref_B_p128_ckpt35k", "file": "ink9um_all1-p128/ckpt_035000.pth", "views": ["base", "rot180"]},
             "D": {"id": "ref_D_greedy", "file": "ink9um_all1-r3d50/D_greedy_5k-20k-25k.pth",
                   "views": ["base", "rs1.25_0.8", "rot180"], "arch": "r3d50"}}
MODEL_REPO = os.environ.get("INK9UM_MODEL_REPO", "")   # where the stored references are fetched from when missing
# the label rules (approaches.certain_tiers) and C's label study
SMOOTH_MM, RADIUS_MM, FRINGE_MM = 0.05, 0.27, 0.1
GRID = {"ink": np.round(np.arange(0.50, 0.951, 0.005), 3), "noink": np.round(np.arange(0.05, 0.451, 0.005), 3)}
A_THR = {"green": 0.75, "orange": 0.6, "red": 0.28}
C_THR = {"green": 0.765, "orange": 0.665, "red": 0.27}
D_THR = {"green": 0.75, "orange": 0.615, "red": 0.26}           # D's own (experiments/all1_r3d50/README.md)
SCROLLS = {"Fragment 6": ["test_frag6"],
           "PHerc0139": ["test_block_pherc0139-w016-c936", "test_region_pherc0139-w016"],
           "PHerc0814": ["test_block_pherc0814-46527-c936", "test_region_pherc0814-46527"],
           "PHerc1667": ["test_region_pherc1667-w029"], "Paris 4 w02": ["sent_w02_fine", "sent_w02_dls"]}
GROUPS = {"six ESRF items": [i for s, ids in SCROLLS.items() if s != "Paris 4 w02" for i in ids],
          "Paris 4 w02": SCROLLS["Paris 4 w02"]}


def _ref_path(file: str) -> Path:
    p = paths.models(*file.split("/"))
    if not p.exists():
        from huggingface_hub import hf_hub_download

        hf_hub_download(MODEL_REPO, file, local_dir=str(paths.models()), token=os.environ.get("HF_TOKEN"))
    return p


def _infer_refs(raw: list[dict], out: Path, refs: dict) -> None:
    """The stored references, each with its own network: INK9UM_ARCH unset for the recipe's (A, B, C), r3d50 for D."""
    arch = os.environ.pop("INK9UM_ARCH", None)
    try:
        for r in refs.values():
            if r.get("arch"):
                os.environ["INK9UM_ARCH"] = r["arch"]
            else:
                os.environ.pop("INK9UM_ARCH", None)
            todo = [x for x in SN.renders(raw) if not (out / x["id"] / f"{r['id']}.npz").exists()]
            if todo:
                S.run_variants([{"id": r["id"], "path": str(_ref_path(r["file"]))}], todo, r["views"], out,
                               f"ref_{r['id']}")
    finally:
        os.environ.pop("INK9UM_ARCH", None)
        if arch is not None:
            os.environ["INK9UM_ARCH"] = arch


# ------------------------------------------------------------------------------------------------- automatic labels
def _part_arrays(raw: list[dict]) -> dict:
    """Per item, its parts: (map id, ink, scored, valid, pitch); valid = the render's own mask (variants9 reads it)."""
    import tifffile

    out = {}
    for it in raw:
        parts = []
        for p in it.get("parts") or [it]:
            vf = Path(p["dir"]) / "valid.tif"
            valid = tifffile.imread(vf) > 0 if vf.exists() else p["scored"]
            parts.append((p["id"], p["ink"] & p["scored"], p["scored"], valid, p["pitch_um"]))
        out[it["id"]] = parts
    return out


def _rule_scores(prob: np.ndarray, valid: np.ndarray, pitch: float) -> tuple[np.ndarray, np.ndarray]:
    """approaches.certain_tiers's two scores: the probability smoothed SMOOTH_MM over the surface; its maximum within
    +-RADIUS_MM (pixels whose window is less than half on the surface score 1: never no ink)."""
    from scipy import ndimage

    sig = SMOOTH_MM * 1000 / pitch
    pv = np.where(valid, prob, 0).astype(np.float32)
    num = ndimage.gaussian_filter(pv, sig)
    den = ndimage.gaussian_filter(valid.astype(np.float32), sig)
    ink = np.where(valid, num / np.maximum(den, 1e-6), 0)
    size = 2 * int(round(RADIUS_MM * 1000 / pitch)) + 1
    mx = ndimage.maximum_filter(pv, size=size)
    on = ndimage.uniform_filter(valid.astype(np.float32), size=size)
    return ink, np.where(on >= 0.5, mx, 1.0)


def _sweeps(roots: list[Path], model_id: str, views: list[str], arrays: dict) -> dict:
    """Per item and threshold: ink marks (right, wrong, wrong beyond the fringe) and no-ink marks (right, wrong)."""
    from scipy import ndimage

    out = {}
    for iid, parts in arrays.items():
        s = {"ink": np.zeros((len(GRID["ink"]), 3), np.int64), "noink": np.zeros((len(GRID["noink"]), 2), np.int64),
             "ink_px": 0, "noink_px": 0}
        for pid, ink, scored, valid, pitch in parts:
            m = RD._load(roots, pid, model_id, tuple(views))
            prob = np.mean([m[v].astype(np.float32) for v in views], 0)
            si, sn = _rule_scores(prob, valid, pitch)
            far = ndimage.distance_transform_edt(~ink) * pitch / 1000 > FRINGE_MM
            y, sc = ink[scored], scored
            a, b, fa = si[sc], sn[sc], far[sc]
            s["ink_px"] += int(y.sum())
            s["noink_px"] += int((~y).sum())
            for k, t in enumerate(GRID["ink"]):
                mk = a >= t
                s["ink"][k] += [int((mk & y).sum()), int((mk & ~y).sum()), int((mk & ~y & fa).sum())]
            for k, t in enumerate(GRID["noink"]):
                mk = b <= t
                s["noink"][k] += [int((mk & ~y).sum()), int((mk & y).sum())]
        out[iid] = s
    return out


def _at(sw: dict, side: str, t: float, ids: list[str]) -> dict:
    """Pooled over the items: found (share of the class marked), wrong (share of the marks that are the other class),
    real errors (ink: share of the marks wrong beyond the fringe)."""
    k = int(np.argmin(np.abs(GRID[side] - t)))
    rows = np.sum([sw[i][side][k] for i in ids], 0)
    cls = sum(sw[i]["ink_px" if side == "ink" else "noink_px"] for i in ids)
    marked = rows[0] + rows[1]
    r = {"found": rows[0] / cls if cls else None, "wrong": rows[1] / marked if marked else None,
         "marked_px": int(marked)}
    if side == "ink":
        r["real_errors"] = rows[2] / marked if marked else None
    return r


def _choose(swD: dict, swA: dict, ids_by_group: dict) -> dict:
    """C's rule against A's production thresholds."""
    out = {}
    for tier, side in (("green", "ink"), ("orange", "ink")):
        ok = []
        for t in GRID["ink"]:
            good = True
            for ids in ids_by_group.values():
                d, a = _at(swD, side, t, ids), _at(swA, side, A_THR[tier], ids)
                if d["real_errors"] is not None and a["real_errors"] is not None and d["real_errors"] > a["real_errors"]:
                    good = False
            if good:
                ok.append(float(t))
        out[tier] = min(ok) if ok else None
    ok = []
    items = [i for ids in ids_by_group.values() for i in ids]
    for t in GRID["noink"]:
        if all((_at(swD, "noink", t, [i])["wrong"] or 0) <= (_at(swA, "noink", A_THR["red"], [i])["wrong"] or 0)
               for i in items):
            ok.append(float(t))
    out["red"] = max(ok) if ok else None
    return out


def labels(roots: list[Path], pick: tuple[str, list[str]], raw: list[dict], refs: dict | None = None) -> dict:
    refs = refs or REFS
    arrays = _part_arrays(raw)
    swD = _sweeps(roots, pick[0], pick[1], arrays)
    swA = _sweeps(roots, REFS["A"]["id"], REFS["A"]["views"], arrays)
    swC = _sweeps(roots, REFS["C"]["id"], REFS["C"]["views"], arrays)
    swS = _sweeps(roots, refs["D"]["id"], refs["D"]["views"], arrays) if "D" in refs else None  # D as stored
    chosen = _choose(swD, swA, GROUPS)
    loso = {}
    for held, held_ids in SCROLLS.items():
        groups = {g: [i for i in ids if i not in held_ids] for g, ids in GROUPS.items()}
        groups = {g: ids for g, ids in groups.items() if ids}
        thr = _choose(swD, swA, groups)
        loso[held] = {"thresholds": thr,
                      "on_held_out": {tier: _at(swD, "ink" if tier != "red" else "noink", thr[tier], held_ids)
                                      for tier in thr if thr[tier] is not None},
                      "A_on_held_out": {tier: _at(swA, "ink" if tier != "red" else "noink", A_THR[tier], held_ids)
                                        for tier in A_THR}}
    allids = [i for ids in GROUPS.values() for i in ids]

    def table(sw, thr):
        return {tier: {g: _at(sw, "ink" if tier != "red" else "noink", t, ids) for g, ids in
                       {**GROUPS, "all 8 items": allids}.items()} for tier, t in thr.items() if t is not None}

    # Diagnostics only (the choice above is the rule): which items hold red down, and red under a pooled criterion.
    def loosest_red(ids):
        a = _at(swA, "noink", A_THR["red"], ids)["wrong"] or 0
        ok = [float(t) for t in GRID["noink"] if (_at(swD, "noink", t, ids)["wrong"] or 0) <= a]
        return max(ok) if ok else None

    red_items = {i: {"loosest_alone": loosest_red([i]),
                     "D_at_its": _at(swD, "noink", chosen["red"], [i]) if chosen["red"] is not None else None,
                     "D_at_A": _at(swD, "noink", A_THR["red"], [i]), "A_at_A": _at(swA, "noink", A_THR["red"], [i])}
                 for i in allids}
    red_pooled = loosest_red(allids)
    return {"rule": f"C's label study rule, fringe {FRINGE_MM} mm", "D_thresholds": chosen,
            "D_at_its_thresholds": table(swD, chosen), "D_at_A_thresholds": table(swD, A_THR),
            "D_at_C_thresholds": table(swD, C_THR), "A_at_A_thresholds": table(swA, A_THR),
            **({"D_at_storedD_thresholds": table(swD, D_THR), "storedD_at_D_thresholds": table(swS, D_THR)}
               if swS is not None else {}),
            "C_at_C_thresholds": table(swC, C_THR), "leave_one_scroll_out": loso,
            "red_per_item": red_items,
            "red_pooled": {"threshold": red_pooled,
                           "D": _at(swD, "noink", red_pooled, allids) if red_pooled is not None else None}}


# ------------------------------------------------------------------------------------------------- run
def run(name: str = "r3d", run_name: str = RUN) -> Path:
    """run_name: the candidate's run (all1-r3d50 for D; all1-r3d50-geom for D1, which adds B and D as references)."""
    t0 = time.time()
    refs = REFS if run_name == RUN else {**REFS, **REFS_MORE}
    out = paths.runs("approach_d", name)
    sen = json.loads(paths.runs("sentinel", name, "sentinel.json").read_text())
    sen_maps, extra_maps, ref_maps = paths.runs("sentinel", name, "maps"), out / "maps", out / "ref_maps"
    roots = [sen_maps, extra_maps, ref_maps]
    raw = SN.items()
    its = [SN.Item(it) for it in raw]
    ids = [it.id for it in its]
    SN._CTX.update(its={it.id: it for it in its}, maps_root=sen_maps)
    cand = [c for c in sen["results"] if c.startswith(f"{run_name}.")]
    by_mean = sorted(cand, key=lambda c: -sen["means"][c]["all"]["mean"])
    top = by_mean[:TOP_MODELS]
    paths_of = {}
    for c in cand:
        stem = c.split(".", 1)[1]
        p = paths.runs(run_name, f"{stem}.pth")
        paths_of[c] = p if p.exists() else paths.runs("sentinel", name, "soups", f"{run_name}_{stem}.pth")
        if not paths_of[c].exists():
            paths_of[c] = paths.runs("sentinel", name, "soups", f"{c}.pth")
    # 1. extra views of the top models (the r3d hook: INK9UM_ARCH=r3d50 in the environment)
    for c in top:
        todo = [x for x in SN.renders(raw) if not (extra_maps / x["id"] / f"{c}.npz").exists()]
        if todo:
            S.run_variants([{"id": c, "path": str(paths_of[c])}], todo, EXTRA, extra_maps, f"extra_{c}")
    t_extra = time.time()
    # 2. the references as stored
    _infer_refs(raw, ref_maps, refs)
    t_ref = time.time()
    # 3. ranks, the screen, the full scores, the pick
    views_of = {c: POLICY + (EXTRA if c in top else []) for c in cand}
    tasks = [(c, roots, v, iid) for c in cand for v in views_of[c] for iid in ids]
    tasks += [(r["id"], roots, v, iid) for r in refs.values() for v in r["views"] for iid in ids]
    n = max(1, paths.cpu_budget() // 2)
    for key, val in RD._pool(RD._rank_task, tasks, n, "ranks"):
        RD._RANKS[key] = val
    cands: dict[str, tuple[list[str], list[str]]] = {}
    for c in cand:
        for k in range(1, MAX_VIEWS + 1):
            for vs in itertools.combinations(views_of[c], k):
                cands[f"{c} | {'+'.join(vs)}"] = ([c], list(vs))
    refs_rows = {f"{k} as stored | {'+'.join(r['views'])}": ([r["id"]], r["views"]) for k, r in refs.items()}
    screen = dict(RD._pool(RD._fast_task, [(k, m, v, ids) for k, (m, v) in cands.items()], n, "screen"))
    cost = {k: len(v) for k, (_, v) in {**cands, **refs_rows}.items()}
    by_cost: dict[int, str] = {}
    for k in cands:
        if cost[k] not in by_cost or screen[k] > screen[by_cost[cost[k]]]:
            by_cost[cost[k]] = k
    must = [f"{c} | {'+'.join(POLICY)}" for c in by_mean[:3]]
    full = list(dict.fromkeys(sorted(screen, key=screen.get, reverse=True)[:PIPE_FULL] + list(by_cost.values()) + must))
    tab = SN.Table(its)
    for k in full + list(refs_rows):
        tab.res.setdefault(k, {})
        tab.boots.setdefault(k, {})
    allc = {**cands, **refs_rows}
    for key, iid, r, b in RD._pool(RD._full_task, [(k, allc[k][0], allc[k][1], iid) for k in full + list(refs_rows)
                                                   for iid in ids], n, "full scores"):
        tab.res[key][iid] = r
        tab.boots[key][iid] = b
    best = max(full, key=lambda k: tab.mean(k, ids)[0])
    vs_best = {k: tab.diff(best, k, ids) for k in full}
    within = [k for k in full if vs_best[k]["diff"] <= SE_RULE * vs_best[k]["se"]]
    pick = min(within, key=lambda k: (cost[k], -tab.mean(k, ids)[0]))
    vs_refs = {f"{pick} - {k}": tab.diff(pick, k, ids) for k in refs_rows}
    t_score = time.time()
    # 4. the automatic labels of the pick
    lab = labels(roots, (allc[pick][0][0], allc[pick][1]), raw, refs)
    rows = sorted(full + list(refs_rows), key=lambda k: -tab.mean(k, ids)[0])
    rec = {"name": name, "items": ids, "candidates": len(cand), "top_models": top, "extra_views": EXTRA,
           "best": best, "pick": pick, "se_rule": SE_RULE, "within_1se": within, "pick_vs_refs": vs_refs,
           "rows": {k: {"models": allc[k][0], "views": allc[k][1], "cost": cost[k], "mean": SN._m(tab, k, ids),
                        "best_minus_this": tab.diff(best, k, ids),
                        "decoy_true_fdr_1pct": RD._mean_fdr([tab.res[k][i] for i in ids], 0.01),
                        "auc": round(float(np.mean([tab.res[k][i]["auc"] for i in ids])), 4),
                        "ap": round(float(np.mean([tab.res[k][i]["ap"] for i in ids])), 4),
                        "false_ink_by_strokes": round(float(np.mean([tab.res[k][i]["halo"]["fpr_near"] for i in ids])), 4),
                        "items": {i: tab.res[k][i]["tpr@fpr0.5%"] for i in ids}} for k in rows},
           "labels": lab,
           "seconds": {"extra_views": round(t_extra - t0), "references": round(t_ref - t_extra),
                       "scoring": round(t_score - t_ref), "labels": round(time.time() - t_score),
                       "total": round(time.time() - t0)},
           "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out.mkdir(parents=True, exist_ok=True)
    (out / "approach_d.json").write_text(json.dumps(rec, indent=1, default=float))
    _report(out, rec)
    return out / "approach_d.md"


def _f(x, fmt=".3f"):
    return "–" if x is None else format(x, fmt)


def _report(out: Path, rec: dict) -> None:
    ids = rec["items"]
    short = {i: i.replace("test_region_", "").replace("test_block_", "").replace("test_", "").replace("sent_", "")
             for i in ids}
    L = [f"# Candidate approach D ({rec['name']})", "",
         "Ink found at FPR 0.5 % on the eight sentinel items (± paired block-bootstrap SE of the mean); cost = views "
         "(each one inference per depth direction); AUC / AP and false ink next to strokes as item means; the decoy "
         "cut's true FDR at nominal 1 %.", "",
         f"- **Best:** {rec['best']}.",
         f"- **Pick (the cheapest within {rec['se_rule']:g} paired SE of the best):** {rec['pick']}.",
         "- **Pick vs A and C as stored (paired):** "
         + "; ".join(f"{k}: {v['diff']:+.3f} ± {v['se']:.3f}" for k, v in rec["pick_vs_refs"].items()) + ".", "",
         "| # | pipeline | cost | ink found | best − this | AUC | AP | true FDR @1 % | false ink by strokes | "
         + " | ".join(short[i] for i in ids) + " |", "|---|---|---|---|---|---|---|---|---|" + "---|" * len(ids)]
    for n, (k, r) in enumerate(rec["rows"].items(), 1):
        mark = " **(pick)**" if k == rec["pick"] else (" *(within 1 SE)*" if k in rec["within_1se"] else "")
        L.append(f"| {n} | {k}{mark} | {r['cost']} | {r['mean']['mean']:.3f} ± {r['mean']['se']:.3f} | "
                 f"{r['best_minus_this']['diff']:+.3f} ± {r['best_minus_this']['se']:.3f} | {r['auc']:.3f} | "
                 f"{r['ap']:.3f} | {_f(r['decoy_true_fdr_1pct'])} | {r['false_ink_by_strokes']:.4f} | "
                 + " | ".join(f"{r['items'][i]:.3f}" for i in ids) + " |")
    lab = rec["labels"]
    L += ["", f"## Automatic labels ({lab['rule']})", "",
          f"D's thresholds: green ≥ {_f(lab['D_thresholds']['green'])}, orange ≥ {_f(lab['D_thresholds']['orange'])}, "
          f"red ≤ {_f(lab['D_thresholds']['red'])} (A: 0.75 / 0.6 / 0.28; C: 0.765 / 0.665 / 0.27).", "",
          "| model at thresholds | tier | group | found | wrong | real errors (beyond the fringe) |", "|---|---|---|---|---|---|"]
    for key in ("D_at_its_thresholds", "D_at_A_thresholds", "D_at_C_thresholds", "A_at_A_thresholds", "C_at_C_thresholds"):
        for tier, groups in lab[key].items():
            for g, r in groups.items():
                L.append(f"| {key.replace('_', ' ')} | {tier} | {g} | {_f(r['found'])} | {_f(r['wrong'], '.4f')} | "
                         f"{_f(r.get('real_errors'), '.4f')} |")
    L += ["", "Leave one scroll out (thresholds chosen on the others):", "", "| held out | green | orange | red |",
          "|---|---|---|---|"]
    for held, r in lab["leave_one_scroll_out"].items():
        t = r["thresholds"]
        L.append(f"| {held} | {_f(t['green'])} | {_f(t['orange'])} | {_f(t['red'])} |")
    if "red_per_item" in lab:
        L += ["", "Red per item (diagnostic; the rule needs every item): the loosest threshold for the item alone, and "
              "found / wrong at D's red, at A's 0.28, and A's.", "",
              "| item | loosest alone | D at its red | D at 0.28 | A at 0.28 |", "|---|---|---|---|---|"]
        for i, r in lab["red_per_item"].items():
            fw = lambda x: "–" if x is None else f"{_f(x['found'])} / {_f(x['wrong'], '.4f')}"
            L.append(f"| {short[i]} | {_f(r['loosest_alone'])} | {fw(r['D_at_its'])} | {fw(r['D_at_A'])} | "
                     f"{fw(r['A_at_A'])} |")
        rp = lab["red_pooled"]
        L += ["", f"Red pooled over the 8 items (no larger a share wrong than A's pooled; diagnostic): "
              f"{_f(rp['threshold'])}" + (f", found {_f(rp['D']['found'])}, wrong {_f(rp['D']['wrong'], '.4f')}."
                                          if rp["D"] else ".")]
    L += ["", f"Took {rec['seconds']['total'] / 60:.0f} min ({rec['seconds']})."]
    (out / "approach_d.md").write_text("\n".join(L) + "\n", encoding="utf-8")
