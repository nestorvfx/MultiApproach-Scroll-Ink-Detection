"""`ink9um prod readings`: how to read with the chosen refit models (experiments/all1_refit/README.md, "Readings").
After `ink9um prod sentinel` has chosen a model per window (runs/<run>/final/final.json), on the same sentinel items.

Views (test-time passes, ink_consensus/variants9.py), each forward and depth-reversed:
- the 4-pass's four, already in the sentinel's cached maps: base, xy0.7, rs1.25_0.8, rot180;
- EXTRA, inferred here once per model: in-plane x0.6 and x0.8 (with x0.7 the multi-scale set MS3 of the variant
  study), flipx and transpose (more symmetries), and tiles 1.5x the trained window (more context).
Readings: a set of views read by one model, or by both models (the same views; the mean of the two models' re-ranked
signals). A set of views is the mean of their pooled forward / reversed ranks, re-ranked: the 4-pass's combiner.

Search, from the cached maps only:
1. a fast screen, the point estimate of ink found at FPR 0.5 % averaged over the items: every structured reading
   (each single view, every subset of the 4-pass, MS3, MS3 + base, symmetry sets, the 4-pass with each extra view) and
   a greedy forward selection over all views (Caruana et al. 2004: add the view that raises the mean most, stop when
   none does), for each model and both;
2. the full score (select_model's protocol with AUC, AP, the decoy cut and false ink next to strokes) for the best
   SHORTLIST readings by the screen, plus plain and the 4-pass of each.
Rule, fixed before the results: the best reading by the mean over the items; every reading within MARGIN_SE paired SE
of it ties with it; the production reading is the cheapest tied one (cost = models x views, each view one inference
in each depth direction). The best is a clear winner only if no other reading ties with it.
Output: runs/readings/<name>/ (readings.json, readings.md, the extra maps).
"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np

from ink9um_train import paths
from ink9um_train import select_model as S
from ink9um_train import sentinel as SN

POLICY = list(S.POLICY)                                  # base, xy0.7, rs1.25_0.8, rot180
EXTRA = {256: ["xy0.6", "xy0.8", "flipx", "transpose", "base@t384"],
         128: ["xy0.6", "xy0.8", "flipx", "transpose", "base@t192"]}
SHORTLIST = 12
MARGIN_SE = 2.0


def _views(patch: int) -> list[str]:
    return POLICY + EXTRA[patch]


def structured(patch: int) -> dict[str, list[str]]:
    """Named view sets read by every model configuration (the variant study's families)."""
    out = {f"single:{v}": [v] for v in _views(patch)}
    for k in (2, 3):
        for sub in itertools.combinations(POLICY, k):
            out["4-pass subset:" + "+".join(sub)] = list(sub)
    out["4-pass"] = POLICY
    out["MS3"] = ["xy0.6", "xy0.7", "xy0.8"]
    out["MS3+base"] = ["base", "xy0.6", "xy0.7", "xy0.8"]
    out["symmetries4"] = ["base", "rot180", "flipx", "transpose"]
    for v in EXTRA[patch]:
        out[f"4-pass+{v}"] = POLICY + [v]
    out["all views"] = _views(patch)
    return out


# ------------------------------------------------------------------------------------------------- signals
_RANKS: dict = {}                    # (model id, view, item id) -> (t, d) pooled ranks, float32; inherited by workers


def _rank_task(args):
    """One (model, view, item): its pooled forward / reversed ranks on the item's sampled pixels."""
    mid, roots, view, iid = args
    it = SN._CTX["its"][iid]
    parts = [_load(roots, pid, mid, (view, view + "|r")) for pid in it.map_ids]
    pick = lambda key: np.concatenate([m[key].reshape(-1)[ix] for m, ix in zip(parts, it.idx)])  # noqa: E731
    t, d = S._pooled_rank(pick(view).astype(np.float32), pick(view + "|r").astype(np.float32))
    return (mid, view, iid), (t.astype(np.float32), d.astype(np.float32))


def _load(roots: list[Path], render_id: str, mid: str, keys: tuple[str, ...]) -> dict:
    """The requested maps of a model on a render, from the first maps folder that holds them (npz members are read
    one by one, so only these are decompressed)."""
    for root in roots:
        f = root / render_id / f"{mid}.npz"
        if f.exists():
            with np.load(f) as z:
                if all(k in z.files for k in keys):
                    return {k: z[k] for k in keys}
    raise FileNotFoundError(f"{mid} on {render_id}: no maps with {keys}")


def _reading(models: list[str], views: list[str], iid: str) -> tuple[np.ndarray, np.ndarray]:
    """One model: the mean of its views' ranks, re-ranked. Several: the mean of each model's reading, re-ranked."""
    sigs = []
    for m in models:
        t = np.mean([_RANKS[(m, v, iid)][0] for v in views], 0)
        d = np.mean([_RANKS[(m, v, iid)][1] for v in views], 0)
        sigs.append(S._pooled_rank(t, d))
    return sigs[0] if len(sigs) == 1 else SN._ensemble(sigs)


def _tpr(s: np.ndarray, y: np.ndarray, fpr: float = S.FPR) -> float:
    """select_model.tpr_at_fpr in O(n): the threshold is the k-th largest negative (np.partition, not a full sort)."""
    neg = s[~y]
    if neg.size == 0 or not y.any():
        return float("nan")
    k = max(1, int(np.floor(fpr * neg.size)))
    thr = np.partition(neg, neg.size - k)[neg.size - k]
    return float((s[y] > thr).mean())


def _fast_task(args):
    """The screen: the point estimate of ink found at FPR 0.5 %, averaged over the items. One model: the mean of its
    views' ranks, without the final re-ranking (a strictly increasing map: ink found at a fixed FPR is the same).
    Several models: each model's mean, then their mean, unre-ranked (an approximation; the full score is exact)."""
    key, models, views, ids = args
    vals = []
    for iid in ids:
        it = SN._CTX["its"][iid]
        t = np.mean([np.mean([_RANKS[(m, v, iid)][0] for v in views], 0) for m in models], 0)
        vals.append(_tpr(t[it.scored], it.ink[it.scored]))
    return key, float(np.mean(vals))


def _full_task(args):
    key, models, views, iid = args
    it = SN._CTX["its"][iid]
    t, d = _reading(models, views, iid)
    r, b = SN.evaluate(it, t, d)
    return key, iid, r, b


def _pool(fn, tasks, n=None, label: str | None = None):
    """fn over tasks in a forked worker pool (default a third of the CPU budget); with a label, a progress line
    about every 10 % (done, elapsed, ETA)."""
    import multiprocessing as mp

    n = n or max(1, min(len(tasks), paths.cpu_budget() // 3))
    t0, step = time.time(), max(1, len(tasks) // 10)
    with mp.get_context("fork").Pool(n) as pool:
        for i, res in enumerate(pool.imap_unordered(fn, tasks), 1):
            if label and (i % step == 0 or i == len(tasks)):
                el = time.time() - t0
                print(f"[{label}] {i}/{len(tasks)} in {el:.0f} s, ETA {el / i * (len(tasks) - i):.0f} s "
                      f"({n} workers) {time.strftime('%H:%M:%S')}", flush=True)
            yield res


# ------------------------------------------------------------------------------------------------- run
def run(name: str = "all1", runs: list[str] | None = None, infer_only: bool = False) -> Path:
    """runs: the refits to take part (default both); infer_only: only the extra views' inference (a box holding one
    refit infers its model's views; the box that scores both reuses them)."""
    t0 = time.time()
    out = paths.runs("readings", name)
    sen_maps = paths.runs("sentinel", name, "maps")
    extra_maps = out / "maps"
    chosen = {}
    for run_name, patch in SN.RUNS.items():
        if runs and run_name not in runs:
            continue
        f = paths.runs(run_name, "final", "final.json")
        if not f.exists():
            raise FileNotFoundError(f"{f}: run `ink9um prod sentinel` first")
        rec = json.loads(f.read_text())
        chosen[run_name] = {"id": rec["model"], "patch": patch, "path": str(paths.runs(run_name, "final", "chosen.pth"))}
    raw = SN.items()
    its = [SN.Item(it) for it in raw]
    ids = [it.id for it in its]
    SN._CTX.update(its={it.id: it for it in its}, maps_root=sen_maps)
    # 1. the extra views, once per model; one job at a time (a 256-px job alone peaks at ~18 GB of GPU memory)
    jobs = []
    for c in chosen.values():
        todo = [r for r in SN.renders(raw) if not (extra_maps / r["id"] / f"{c['id']}.npz").exists()]
        if todo:
            jobs.append(([{"id": c["id"], "path": c["path"]}], todo, EXTRA[c["patch"]], f"extra_p{c['patch']}"))
    for models, todo, views, tag in jobs:
        S.run_variants(models, todo, views, extra_maps, tag)
    t_inf = time.time()
    if infer_only:
        return extra_maps
    # 2. every (model, view, item) as pooled ranks, once
    tasks = [(c["id"], [sen_maps, extra_maps], v, iid) for c in chosen.values() for v in _views(c["patch"])
             for iid in ids]
    for key, val in _pool(_rank_task, tasks):
        _RANKS[key] = val
    # 3. the screen
    configs = {run_name: [c["id"]] for run_name, c in chosen.items()}
    configs["ensemble"] = [c["id"] for c in chosen.values()]
    common = [v for v in _views(256) if v in _views(128)]          # views both models have (the ensemble's)
    patch_of = {"all1-w256": 256, "all1-p128": 128, "ensemble": None}
    cands: dict[str, tuple[list[str], list[str]]] = {}
    for cfg, models in configs.items():
        named = structured(patch_of[cfg]) if patch_of[cfg] else {k: v for k, v in structured(128).items()
                                                                if all(x in common for x in v)}
        for label, views in named.items():
            cands[f"{cfg} | {label}"] = (models, views)
    screen = dict(_pool(_fast_task, [(k, m, v, ids) for k, (m, v) in cands.items()]))
    greedy = {}
    for cfg, models in configs.items():                                # greedy forward selection over the views
        pool_views = _views(patch_of[cfg]) if patch_of[cfg] else common
        kept, best, trace = [], -1.0, []
        while True:
            trials = {f"{cfg} | greedy:" + "+".join(kept + [v]): kept + [v] for v in pool_views if v not in kept}
            if not trials:
                break
            res = dict(_pool(_fast_task, [(k, models, v, ids) for k, v in trials.items()]))
            top = max(res, key=res.get)
            trace.append({"views": trials[top], "screen": round(res[top], 4), "kept": res[top] > best})
            if res[top] <= best:
                break
            best, kept = res[top], trials[top]
            cands[top] = (models, kept)
            screen[top] = best
        greedy[cfg] = {"views": kept, "screen": round(best, 4), "trace": trace}
    # 4. the full score of the shortlist
    must = [k for k in cands if k.endswith(("| single:base", "| 4-pass"))]
    short = list(dict.fromkeys(must + sorted(screen, key=screen.get, reverse=True)[:SHORTLIST]))
    tab = SN.Table(its)
    for k in short:
        tab.res.setdefault(k, {})
        tab.boots.setdefault(k, {})
    for key, iid, r, b in _pool(_full_task, [(k, cands[k][0], cands[k][1], iid) for k in short for iid in ids]):
        tab.res[key][iid] = r
        tab.boots[key][iid] = b
    cost = {k: len(cands[k][0]) * len(cands[k][1]) for k in short}
    best = max(short, key=lambda k: tab.mean(k, ids)[0])
    tied = []
    for k in short:
        d = tab.diff(best, k, ids)
        if d["diff"] <= MARGIN_SE * d["se"]:
            tied.append(k)
    pick = min(tied, key=lambda k: (cost[k], -tab.mean(k, ids)[0]))
    win = tab.diff(best, pick, ids)
    rec = {"name": name, "chosen_models": chosen, "extra_views": EXTRA, "items": ids,
           "screen": {k: round(v, 4) for k, v in sorted(screen.items(), key=lambda kv: -kv[1])}, "greedy": greedy,
           "shortlist": {k: {"models": cands[k][0], "views": cands[k][1], "cost": cost[k],
                             "mean": SN._m(tab, k, ids), "items": tab.res[k]} for k in short},
           "best": best, "tied_with_best": tied, "production": pick, "best_vs_production": win,
           "clear_winner": best if tied == [best] else None,
           "production_cut_nominal_fdr": SN._cut([tab.res[pick][i] for i in ids]),
           "seconds": {"inference": round(t_inf - t0), "total": round(time.time() - t0)},
           "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out.mkdir(parents=True, exist_ok=True)
    (out / "readings.json").write_text(json.dumps(rec, indent=1, default=str))
    _report(out, rec)
    return out / "readings.md"


PIPE_VIEWS = {"plain": ["base"], "plain + x0.7": ["base", "xy0.7"], "plain + 180": ["base", "rot180"],
              "plain + x0.7 + 180": ["base", "xy0.7", "rot180"], "4-pass": POLICY}
PIPE_TOP = 3          # ensembles: each run's best 3 models by the 4-pass
PIPE_FULL = 40        # full scores: the best 40 by the screen, and the best at each cost
SE_RULE = 1.0         # the one-standard-error rule (Hastie, Tibshirani & Friedman, Elements of Statistical Learning,
                      # 7.10): the quickest pipeline within one paired SE of the best


def pipelines(name: str = "all1") -> Path:
    """What to run on a sheet: every pipeline (model or models, views) ranked on the sentinel, from the cached maps.
    - every candidate model of both runs (sentinel.json), each with PIPE_VIEWS;
    - the ensembles of each run's best PIPE_TOP models, with PIPE_VIEWS;
    - the two chosen models with every structured reading of the extra views (readings.py: run first).
    A screen (the point estimate) ranks them all; the best PIPE_FULL and the best at each cost get the full score.
    Cost = models x views (inference passes per depth direction). The production pick: the quickest pipeline within
    SE_RULE paired SE of the best. Output: runs/readings/<name>/pipelines.{md,json}."""
    t0 = time.time()
    out = paths.runs("readings", name)
    sen_maps, extra_maps = paths.runs("sentinel", name, "maps"), out / "maps"
    sen = json.loads(paths.runs("sentinel", name, "sentinel.json").read_text())
    chosen = json.loads((out / "readings.json").read_text())["chosen_models"]
    raw = SN.items()
    its = [SN.Item(it) for it in raw]
    ids = [it.id for it in its]
    SN._CTX.update(its={it.id: it for it in its}, maps_root=sen_maps)
    models = [c for c in sen["results"] if c.startswith(tuple(f"{r}." for r in SN.RUNS))]
    print(f"[pipelines] items ready in {time.time() - t0:.0f} s; {len(models)} candidate models", flush=True)
    tasks = [(m, [sen_maps], v, iid) for m in models for v in POLICY for iid in ids]
    tasks += [(c["id"], [sen_maps, extra_maps], v, iid) for c in chosen.values() for v in EXTRA[c["patch"]]
              for iid in ids]
    n = max(1, paths.cpu_budget() - 2)               # memory is ample here: every worker reads one item at a time
    for key, val in _pool(_rank_task, tasks, n, "ranks"):
        _RANKS[key] = val
    cands: dict[str, list] = {}
    for m in models:
        for label, views in PIPE_VIEWS.items():
            cands[f"{m} | {label}"] = [[m], views]
    top = {r: sorted((m for m in models if m.startswith(f"{r}.")), key=lambda m: -sen["means"][m]["all"]["mean"])
           [:PIPE_TOP] for r in SN.RUNS}
    for a in top["all1-w256"]:
        for b in top["all1-p128"]:
            for label, views in PIPE_VIEWS.items():
                cands[f"{a} + {b} | {label}"] = [[a, b], views]
    for c in chosen.values():
        for label, views in structured(c["patch"]).items():
            cands.setdefault(f"{c['id']} | {label}", [[c["id"]], views])
    screen = dict(_pool(_fast_task, [(k, ms, vs, ids) for k, (ms, vs) in cands.items()], n, "screen"))
    cost = {k: len(ms) * len(vs) for k, (ms, vs) in cands.items()}
    by_cost: dict[int, str] = {}                     # the best pipeline at each cost, by the screen
    for k in cands:
        if cost[k] not in by_cost or screen[k] > screen[by_cost[cost[k]]]:
            by_cost[cost[k]] = k
    full = list(dict.fromkeys(sorted(screen, key=screen.get, reverse=True)[:PIPE_FULL] + list(by_cost.values())))
    tab = SN.Table(its)
    for k in full:
        tab.res.setdefault(k, {})
        tab.boots.setdefault(k, {})
    for key, iid, r, b in _pool(_full_task, [(k, cands[k][0], cands[k][1], iid) for k in full for iid in ids], n,
                                "full scores"):
        tab.res[key][iid] = r
        tab.boots[key][iid] = b
    best = max(full, key=lambda k: tab.mean(k, ids)[0])
    vs = {k: tab.diff(best, k, ids) for k in full}
    within = [k for k in full if vs[k]["diff"] <= SE_RULE * vs[k]["se"]]
    pick = min(within, key=lambda k: (cost[k], -tab.mean(k, ids)[0]))
    rows = sorted(full, key=lambda k: -tab.mean(k, ids)[0])
    rec = {"name": name, "items": ids, "best": best, "pick": pick, "se_rule": SE_RULE, "within_1se": within,
           "rows": {k: {"models": cands[k][0], "views": cands[k][1], "cost": cost[k], "mean": SN._m(tab, k, ids),
                        "best_minus_this": vs[k],
                        "decoy_true_fdr_1pct": _mean_fdr([tab.res[k][i] for i in ids], 0.01),
                        "items": {i: tab.res[k][i]["tpr@fpr0.5%"] for i in ids}} for k in rows},
           "screen": {k: round(v, 4) for k, v in sorted(screen.items(), key=lambda kv: -kv[1])},
           "seconds": round(time.time() - t0), "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / "pipelines.json").write_text(json.dumps(rec, indent=1, default=str))
    _pipelines_report(out, rec)
    return out / "pipelines.md"


FIG_PIPES = {"A: ckpt 35k, plain + 180°": ("all1-w256.ckpt_035000", ["base", "rot180"]),
             "B: greedy 20k+30k+35k, plain + x0.7 + 180°": ("all1-w256.greedy_20k-30k-35k", ["base", "xy0.7", "rot180"])}
FIG_ITEMS = {"test_frag6": None, "test_region_pherc0139-w016": None, "test_block_pherc0814-46527-c936": None,
             "sent_w02_dls": "sent_w02_dls_04"}
FIG_WIDTH = 1100                     # px of the whole figure (2 x 2 panels); JPEG quality 78


def figures(name: str = "all1") -> list[Path]:
    """Illustrations of the two production pipelines on a few held-out items: the CT surface layer, the labels, and
    each pipeline at the item's FPR-0.5 % threshold (green: ink found; red: false ink; blue: ink missed). Small JPEGs in
    runs/readings/<name>/figures/. Each item's threshold uses all its pixels, so the shares can differ slightly from
    the sampled scores."""
    import zarr
    from PIL import Image, ImageDraw

    out = paths.runs("readings", name, "figures")
    out.mkdir(parents=True, exist_ok=True)
    sen_maps = paths.runs("sentinel", name, "maps")
    raw = {it["id"]: it for it in SN.items()}
    written = []
    for iid, part in FIG_ITEMS.items():
        it = raw[iid]
        p = it if part is None else next(x for x in it["parts"] if x["id"] == part)
        v = zarr.open_array(str(Path(p["dir"]) / "surface.zarr"), mode="r")
        ct = np.asarray(v[v.shape[0] // 2]).astype(np.float32)
        valid = p.get("valid")
        if valid is None:
            valid = ct > 0
        ink, scored = p["ink"] & valid, p["scored"] & valid
        lo, hi = np.percentile(ct[valid], (1, 99)) if valid.any() else (0, 255)
        gray = np.clip((ct - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
        lab = np.zeros(ct.shape + (3,), np.uint8)
        lab[scored] = (70, 70, 70)
        lab[ink] = (255, 255, 255)
        panels = [("CT, surface layer", np.dstack([gray] * 3)), ("labels (white: ink; grey: scored)", lab)]
        for label, (mid, views) in FIG_PIPES.items():
            with np.load(sen_maps / p["id"] / f"{mid}.npz") as z:
                ranks = [S._pooled_rank(z[w][valid].astype(np.float32), z[w + "|r"][valid].astype(np.float32))[0]
                         for w in views]
            s = np.zeros(ct.shape, np.float32)
            s[valid] = np.mean(ranks, 0)
            neg = s[scored & ~ink]
            k = max(1, int(np.floor(S.FPR * neg.size)))
            thr = np.partition(neg, neg.size - k)[neg.size - k]
            hit = (s > thr) & valid
            img = (np.dstack([gray] * 3) * 0.45).astype(np.uint8)
            img[hit & ink] = (40, 220, 60)
            img[hit & scored & ~ink] = (235, 40, 40)
            img[ink & ~hit] = (40, 90, 235)
            tpr = float((hit & ink).sum() / max(ink.sum(), 1))
            panels.append((f"{label}: {tpr:.0%} of ink found", img))
        h, w = ct.shape
        scale = (FIG_WIDTH / 2) / w
        size = (int(w * scale), int(h * scale))
        tiles = []
        for title, arr in panels:
            im = Image.fromarray(arr).resize(size, Image.Resampling.LANCZOS if arr is panels[0][1] else
                                             Image.Resampling.BOX)
            ImageDraw.Draw(im).text((6, 4), title, fill=(255, 255, 0))
            tiles.append(im)
        fig = Image.new("RGB", (size[0] * 2, size[1] * 2))
        for n, im in enumerate(tiles):
            fig.paste(im, ((n % 2) * size[0], (n // 2) * size[1]))
        f = out / f"{iid}.jpg"
        fig.save(f, quality=78, optimize=True)
        written.append(f)
    return written


def _mean_fdr(rows: list[dict], q: float) -> float | None:
    f = [r[f"q{q:g}"]["true_fdr"] for r in rows if r[f"q{q:g}"]["true_fdr"] is not None]
    return round(float(np.mean(f)), 4) if f else None


def _pipelines_report(out: Path, rec: dict) -> None:
    ids = rec["items"]
    short = {i: i.replace("test_region_", "").replace("test_block_", "").replace("test_", "").replace("sent_", "")
             for i in ids}
    L = [f"# What to run on a sheet: pipelines ranked ({rec['name']})", "",
         "Ink found at FPR 0.5 %, mean over the sentinel items (± block-bootstrap SE); best − this with its paired SE; "
         "cost = models × views (inference passes per depth direction); the label-free cut's true FDR at nominal 1 %, "
         "averaged over the items with a detection.", "",
         f"- **Best:** {rec['best']}.",
         f"- **Pick (the quickest within {rec['se_rule']:g} paired SE of the best):** {rec['pick']}.", "",
         "| # | pipeline | cost | ink found | best − this | true FDR @1 % | " + " | ".join(short[i] for i in ids) + " |",
         "|---|---|---|---|---|---|" + "---|" * len(ids)]
    for n, (k, r) in enumerate(rec["rows"].items(), 1):
        mark = " **(pick)**" if k == rec["pick"] else (" *(within 1 SE)*" if k in rec["within_1se"] else "")
        fdr = f"{r['decoy_true_fdr_1pct']:.3f}" if r["decoy_true_fdr_1pct"] is not None else "–"
        L.append(f"| {n} | {k}{mark} | {r['cost']} | {r['mean']['mean']:.3f} ± {r['mean']['se']:.3f} | "
                 f"{r['best_minus_this']['diff']:+.3f} ± {r['best_minus_this']['se']:.3f} | {fdr} | "
                 + " | ".join(f"{r['items'][i]:.3f}" for i in ids) + " |")
    (out / "pipelines.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def _report(out: Path, rec: dict) -> None:
    ids = rec["items"]
    short = {i: i.replace("test_region_", "").replace("test_block_", "").replace("test_", "").replace("sent_", "")
             for i in ids}
    sl = rec["shortlist"]
    order = sorted(sl, key=lambda k: -sl[k]["mean"]["mean"])
    none_text = f"none ({len(rec['tied_with_best'])} readings within {MARGIN_SE:g} SE of the best)"
    L = [f"# Readings ({rec['name']})", "",
         f"Models: {', '.join(c['id'] for c in rec['chosen_models'].values())}. Ink found at FPR 0.5 % on the "
         "sentinel items (± block-bootstrap SE of the mean); cost = models × views (each view one inference per depth "
         "direction).", "",
         f"- **Best:** {rec['best']}.",
         f"- **Production (cheapest within {MARGIN_SE:g} SE of the best):** {rec['production']}; best − production "
         f"{rec['best_vs_production']['diff']:+.3f} ± {rec['best_vs_production']['se']:.3f}; production cut: nominal "
         f"decoy FDR {rec['production_cut_nominal_fdr']}.",
         f"- **Clear winner:** {rec['clear_winner'] or none_text}.", "",
         "| reading | cost | mean | " + " | ".join(short[i] for i in ids) + " | AUC (mean) | AP (mean) | false ink by "
         "strokes (mean) |", "|---|---|---|" + "---|" * len(ids) + "---|---|---|"]
    for k in order:
        r = sl[k]
        it = r["items"]
        L.append(f"| {k} | {r['cost']} | {r['mean']['mean']:.3f} ± {r['mean']['se']:.3f} | "
                 + " | ".join(f"{it[i]['tpr@fpr0.5%']:.3f}" for i in ids)
                 + f" | {np.mean([it[i]['auc'] for i in ids]):.3f} | {np.mean([it[i]['ap'] for i in ids]):.3f} | "
                 + f"{np.mean([it[i]['halo']['fpr_near'] for i in ids]):.4f} |")
    L += ["", "## Greedy view selection (screen)", ""]
    for cfg, g in rec["greedy"].items():
        L.append(f"- {cfg}: {' + '.join(g['views'])} ({g['screen']:.3f}); steps: "
                 + "; ".join(f"{'+'.join(s['views'])} {s['screen']:.3f}" for s in g["trace"]))
    L += ["", "## Screen (point estimates, every reading tried)", "", "| reading | mean |", "|---|---|"]
    L += [f"| {k} | {v:.3f} |" for k, v in rec["screen"].items()]
    (out / "readings.md").write_text("\n".join(L) + "\n", encoding="utf-8")
