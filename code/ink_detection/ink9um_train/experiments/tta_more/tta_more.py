"""tta_more: does reading D1 through more views keep improving it? (2026-11-13: "the more we give it
different views ... the error rate should drop and the quality should increase ... flattening augmentation, the
different warps ... 20 different augmentations that we haven't done yet ... averages, combinations, unions ... to
determine if that approach is actually viable"). README.md has the plan and the result.

D1 = the weight average of checkpoints 20k + 25k (../d1_eval's selection), on the eight sentinel items (../tta20's
parts and pixels; forward reading; the 1 mm block bootstrap, draws fixed per item, so every difference is paired).

    VIEWS  56: tta20's 20 (D1's production reading is their mean), d1_eval's 16 (D1's training's scale, contrast,
           blur, tilt) and 20 new ones from D1's training augmentations (NEW20; ink9um_infer.py documents each)
    infer  the views each part lacks, into ../d1_eval's maps (where approach_g.map_file looks), parts split over the
           GPUs: python tta_more.py infer <gpu> <n_gpus>
    check  registration of the new geometric views (the map's best shift against the plain view's) and how much each
           view differs from the plain one: python tta_more.py check
    score  every view alone; family means; random subsets of n views (is more better?); greedy forward selection and
           top-n by single score, each also chosen on four scrolls and scored on the fifth; per-pixel order statistics
           over the 56 (median, trimmed means, the k-th largest: the union at k = 1): python tta_more.py score
    labels C's purity bar (A's recorded production, per group) for the leading readings, with the thresholds also
           chosen leaving each scroll out: python tta_more.py labels
Output: $DS_ROOT/tta_more/ (check.json, score.json, labels.json).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "approach_g"))
sys.path.insert(0, str(HERE.parent / "d1_eval"))
sys.path.insert(0, str(HERE.parent / "tta20"))
import approach_g as AG  # noqa: E402
import union_veto as U  # noqa: E402

TTA20 = AG.TTA20
D1EVAL16 = ["xy0.7", "rs0.8_0.8", "rs0.9_0.9", "rs1.12_1.12", "rs1.25_1.25", "rs0.8_1", "rs1.25_1", "gamma0.8",
            "gamma1.25", "blur1.2", "zblur0.8", "sharp0.5", "shx-12", "shx12", "shy-12", "shy12"]
NEW20 = ["ra22.5", "ra45", "ra67.5",                  # free in-plane rotation (curated graph, p 0.5)
         "an1.2_0.85", "an0.85_1.2",                  # flatten: anisotropic scale 0.8-1.25
         "skx0.15", "sky0.15",                        # flatten: shear 0.15
         "el20_1", "el40_2", "el80_3",                # flatten: elastic, length 20-80 px
         "fw1", "fw2", "fw3",                         # flatten: rotation + scale + shear + elastic drawn together
         "sft64",                                     # the model's windows half a stride away (no resampling)
         "dw0.75_1", "rip0.75_32",                    # flatten: the depth offset field, the ripple
         "ob45_12",                                   # oblique: a 12 degree tilt along the diagonal
         "pg1.5",                                     # lowpass: an over-retrieved phase reconstruction, b 1.5
         "lr0.5",                                     # curated: low resolution 0.5
         "gi0.8"]                                     # curated: gamma from the bright end
ALL = TTA20 + D1EVAL16 + NEW20
SYM8 = ["base", "rot90", "rot180", "rot270", "flipx", "flipy", "transpose", "transverse"]
FAMILIES = {
    "tta20 (production)": TTA20,
    "d1_eval 36": TTA20 + D1EVAL16,
    "new 20": NEW20,
    "all 56": ALL,
    "symmetries 8": SYM8,
    "rotations 11 (8 + 22.5, 45, 67.5)": SYM8 + ["ra22.5", "ra45", "ra67.5"],
    "in-plane warps, new 14": NEW20[:14],
    "symmetries + new warps 22": SYM8 + NEW20[:14],
    "every in-plane geometry 35": SYM8 + ["xy0.8", "xy0.9", "xy1.15", "xy1.3", "xy0.7"] + NEW20[:14]
    + ["rs1.25_0.8", "rs0.85_1", "rs1.15_1", "rs0.8_0.8", "rs0.9_0.9", "rs1.12_1.12", "rs1.25_1.25", "rs0.8_1",
       "rs1.25_1"],
    "depth and tilt 12": ["dz-2", "dz-1", "dz1", "dz2", "dw0.75_1", "rip0.75_32", "shx-12", "shx12", "shy-12",
                          "shy12", "ob45_12", "zblur0.8"],
    "scan and intensity 8": ["blur0.8", "blur1.2", "sharp0.5", "gamma0.8", "gamma1.25", "gi0.8", "pg1.5", "lr0.5"],
}
ORDER = [{"name": "median 56", "views": ALL, "stat": "median"},
         {"name": "trimmed mean 56 (10 %)", "views": ALL, "stat": "trim0.1"},
         {"name": "trimmed mean 56 (25 %)", "views": ALL, "stat": "trim0.25"},
         {"name": "max 56 (the union)", "views": ALL, "stat": "k1"},
         {"name": "3rd largest of 56", "views": ALL, "stat": "k3"},
         {"name": "6th largest of 56", "views": ALL, "stat": "k6"},
         {"name": "14th largest of 56", "views": ALL, "stat": "k14"},
         {"name": "42nd largest of 56", "views": ALL, "stat": "k42"},
         {"name": "min 56 (the intersection)", "views": ALL, "stat": "k56"},
         {"name": "median of tta20", "views": TTA20, "stat": "median"},
         {"name": "median of new 20", "views": NEW20, "stat": "median"}]
SIZES = [1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 56]
N_SUBSETS = 60
GREEDY_MAX = 24
TOPN = [2, 4, 6, 8, 12, 16, 24, 32, 40, 48]


def log(m):
    print(f"[tta_more {time.strftime('%H:%M:%S')}] {m}", flush=True)


def out() -> Path:
    o = AG.root() / "tta_more"
    o.mkdir(parents=True, exist_ok=True)
    return o


# ------------------------------------------------------------------------------------------------- inference
def infer(gpu: int, n_gpus: int) -> None:
    """The views each part lacks (the engine keeps the maps it has), this GPU's share of the parts (largest first,
    alternating, so the shares weigh about the same)."""
    ws = Path(os.environ.get("WORKSPACE", "/workspace"))
    d1 = {"id": AG.D1_ID, "paths": [str(ws / "d1/ckpt_020000.pth"), str(ws / "d1/ckpt_025000.pth")],
          "soup": str(ws / "d1/soups" / f"{AG.D1_ID}.pth")}
    rs = [{**r, "out": str(AG.root() / "d1_eval" / "maps" / r["id"])} for r in AG._renders()]
    size = {r["id"]: np.prod(_shape(Path(r["dir"]))) for r in rs}
    rs.sort(key=lambda r: -size[r["id"]])
    mine = [r for j, r in enumerate(rs) if j % n_gpus == gpu]
    log(f"GPU {gpu}: {[r['id'] for r in mine]}")
    AG._engine([{**d1, "views": ALL, "directions": ["f"], "stored": True, "arch": "r3d50"}], mine, f"tta_more_{gpu}")


def _shape(rd: Path) -> tuple:
    z = json.loads((rd / "surface.zarr" / ".zarray").read_text()) if (rd / "surface.zarr" / ".zarray").exists() \
        else json.loads((rd / "surface.zarr" / "zarr.json").read_text())
    return tuple(z["shape"])


# ------------------------------------------------------------------------------------------------- check
def check() -> Path:
    """Per new in-plane warp: the shift (dy, dx in -3..3 px, on each part's central 768 px) at which its map best
    matches the plain view's (registration: 0, 0 if the inverse is right); for every view, the correlation of its map
    with the plain view's (how different a view is)."""
    from ink9um_train import depth_score as DSC
    from ink9um_train import depth_search as DS

    its = DSC.box_items(DS.items())
    rec: dict = {}
    for v in ALL:
        shifts, corr = [], []
        for it in its:
            for p in it["parts"]:
                y0, y1, x0, x1 = p["box"]
                with np.load(AG.map_file("D1", p["id"])) as z:
                    a = z["base"][y0:y1, x0:x1].astype(np.float32)
                    b = z[v][y0:y1, x0:x1].astype(np.float32)
                ok = p["valid"]
                c0 = float(np.corrcoef(a[ok], b[ok])[0, 1])
                corr.append((c0, int(ok.sum())))
                if v in NEW20[:14]:                           # the in-plane warps, on the part's central 768 px
                    best, bs = -2.0, (0, 0)
                    h, w = a.shape
                    cy, cx, r = h // 2, w // 2, min(384, h // 2 - 4, w // 2 - 4)
                    for dy in range(-3, 4):
                        for dx in range(-3, 4):
                            aa = a[cy - r + dy:cy + r + dy, cx - r + dx:cx + r + dx]
                            bb = b[cy - r:cy + r, cx - r:cx + r]
                            m = ok[cy - r:cy + r, cx - r:cx + r]
                            c = float(np.corrcoef(aa[m], bb[m])[0, 1])
                            if c > best:
                                best, bs = c, (dy, dx)
                    shifts.append({"part": p["id"], "best_shift": bs, "corr_at_best": round(best, 4)})
        w = np.array([n for _, n in corr], float)
        rec[v] = {"corr_with_plain": round(float(np.average([c for c, _ in corr], weights=w)), 4)}
        if shifts:
            rec[v]["registration"] = shifts
            rec[v]["all_parts_at_0_0"] = all(tuple(s["best_shift"]) == (0, 0) for s in shifts)
        log(f"{v}: corr {rec[v]['corr_with_plain']}" + (f", registered {rec[v]['all_parts_at_0_0']}" if shifts else ""))
    f = out() / "check.json"
    f.write_text(json.dumps(rec, indent=1))
    return f


# ------------------------------------------------------------------------------------------------- per part (GPU)
def _stat(blk, stat: str):
    """blk (n, h, w) on the device -> (h, w)."""
    n = blk.shape[0]
    if stat == "mean":
        return blk.mean(0)
    s = blk.sort(dim=0).values
    if stat == "median":
        return (s[(n - 1) // 2] + s[n // 2]) / 2
    if stat.startswith("trim"):
        c = int(np.floor(float(stat[4:]) * n))
        return s[c:n - c].mean(0)
    if stat.startswith("k"):                                   # the k-th largest
        return s[n - int(stat[1:])]
    raise ValueError(stat)


def _part_task(args):
    """One part: every view's sampled pixels (float16), each spec's map at the sampled pixels and, with labels, its
    green and red rule scores (union_veto.rule_scores_t) at the scored pixels with the label and the fringe flag."""
    import torch
    from scipy import ndimage

    p, idx, specs, labels, gpu = args
    dev = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    y0, y1, x0, x1 = p["box"]
    need = list(dict.fromkeys(ALL + [v for s in specs for v in s["views"]]))
    with np.load(AG.map_file("D1", p["id"])) as z:
        V = np.stack([z[v][y0:y1, x0:x1] for v in need])                 # float16
    vi = {v: j for j, v in enumerate(need)}
    _, H, W = V.shape
    res = {"vec": {v: V[vi[v]].reshape(-1)[idx] for v in ALL}, "lab": {}}
    it = torch.from_numpy(idx).to(dev)
    valid = torch.from_numpy(p["valid"]).to(dev)
    sc = torch.from_numpy(np.flatnonzero(p["scored"].ravel())).to(dev)
    for s in specs:
        ix = [vi[v] for v in s["views"]]
        m = torch.empty((H, W), device=dev)
        for r0 in range(0, H, 128):
            blk = torch.from_numpy(V[ix, r0:r0 + 128]).to(dev).float()
            m[r0:r0 + 128] = _stat(blk, s["stat"])
            del blk
        res["vec"][s["name"]] = m.reshape(-1)[it].half().cpu().numpy()
        if labels:
            gi, rn = U.rule_scores_t(m, valid, p["pitch_um"])
            res["lab"][s["name"]] = (gi.reshape(-1)[sc].half().cpu().numpy(), rn.reshape(-1)[sc].half().cpu().numpy())
        del m
    if labels:
        ink = p["ink"]
        s_ = np.flatnonzero(p["scored"].ravel())
        res["y"] = ink.ravel()[s_]
        res["far"] = (ndimage.distance_transform_edt(~ink) * p["pitch_um"] / 1000 > 0.1).ravel()[s_]
    return p["id"], res


def _collect(specs: list[dict], labels: bool):
    import multiprocessing as mp

    from ink9um_train import depth_score as DSC
    from ink9um_train import depth_search as DS
    from ink9um_train import sentinel as SN

    its = DSC.box_items(DS.items())
    items = {it["id"]: SN.Item({"id": it["id"], "parts": it["parts"]}) for it in its}
    tasks = [(p, ix) for it in its for p, ix in zip(it["parts"], items[it["id"]].idx)]
    tasks.sort(key=lambda t: -t[0]["scored"].size)
    ng = max(1, int(os.environ.get("NGPU", "2")))
    tasks = [(p, ix, specs, labels, j % ng) for j, (p, ix) in enumerate(tasks)]
    res = {}
    with mp.get_context("spawn").Pool(int(os.environ.get("WORKERS", "4"))) as pool:
        for pid, o in pool.imap_unordered(_part_task, tasks):
            res[pid] = o
            log(f"part {pid}")
    data = {}
    for it in its:
        ps = [res[p["id"]] for p in it["parts"]]
        d = {"vec": {k: np.concatenate([q["vec"][k] for q in ps]) for k in ps[0]["vec"]}, "pitch": it["pitch_um"]}
        if labels:
            d["lab"] = {k: tuple(np.concatenate([q["lab"][k][j] for q in ps]) for j in (0, 1)) for k in ps[0]["lab"]}
            d["y"] = np.concatenate([q["y"] for q in ps])
            d["far"] = np.concatenate([q["far"] for q in ps])
        data[it["id"]] = d
    return its, items, data


# ------------------------------------------------------------------------------------------------- score
_S: dict = {}                                           # the screen's arrays, shared with forked workers


def _screen(views: list[str], ids: list[str]) -> float:
    from ink9um_train.readings import _tpr

    vals = []
    for i in ids:
        S, y = _S[i]
        t = S[[_S["ix"][v] for v in views]].mean(0)
        vals.append(_tpr(t, y))
    return float(np.mean(vals))


def _subset_task(args):
    pool, n, seed, ids = args
    rng = np.random.default_rng(seed)
    v = list(rng.choice(pool, n, replace=False))
    return n, _screen(v, ids)


def _greedy(ids: list[str], pool: list[str], max_n: int = GREEDY_MAX) -> list[tuple[list[str], float]]:
    """Forward selection by the screen (mean over `ids`): each step adds the view (repeats allowed: a weight) that
    raises the mean most; the path of (views, screen)."""
    from ink9um_train.readings import _tpr

    sel: list[str] = []
    path = []
    sums = {i: np.zeros_like(_S[i][0][0]) for i in ids}
    for _ in range(max_n):
        best, bv = -1.0, None
        for v in pool:
            j = _S["ix"][v]
            sc = float(np.mean([_tpr((sums[i] + _S[i][0][j]) / (len(sel) + 1), _S[i][1]) for i in ids]))
            if sc > best:
                best, bv = sc, v
        sel.append(bv)
        for i in ids:
            sums[i] += _S[i][0][_S["ix"][bv]]
        path.append((list(sel), best))
    return path


def _fold_task(args):
    """One selection on `train` items: the greedy path's best set and the top-n set (n chosen on train)."""
    name, train = args
    path = _greedy(train, ALL)
    gsel = max(path, key=lambda q: q[1])[0]
    single = {v: _screen([v], train) for v in ALL}
    rank = sorted(ALL, key=lambda v: -single[v])
    tn = {n: _screen(rank[:n], train) for n in TOPN}
    nbest = max(tn, key=tn.get)
    return name, {"greedy": gsel, "greedy_path": [(len(s), round(sc, 4)) for s, sc in path], "top_n": nbest,
                  "top_n_views": rank[:nbest], "top_n_screen": {str(k): round(v, 4) for k, v in tn.items()}}


def score() -> Path:
    import multiprocessing as mp

    from ink9um_train import approach_d as AD
    from ink9um_train import sentinel as SN

    its, items, data = _collect(ORDER, labels=False)
    ids = [it["id"] for it in its]
    tab = SN.Table(list(items.values()))

    def ev(name: str, per_item: dict) -> None:
        tab.res[name], tab.boots[name] = {}, {}
        for i in ids:
            t = per_item[i].astype(np.float32)
            r, b = SN.evaluate(items[i], t, np.zeros_like(t))
            tab.res[name][i] = {"tpr@fpr0.5%": r["tpr@fpr0.5%"], "auc": r["auc"], "ap": r["ap"],
                                "halo": r["halo"]["fpr_near"]}
            tab.boots[name][i] = b

    def mean_of(views):
        return {i: np.mean([data[i]["vec"][v].astype(np.float32) for v in views], 0) for i in ids}

    for v in ALL:
        ev(v, {i: data[i]["vec"][v] for i in ids})
    log("singles scored")
    for k, vs in FAMILIES.items():
        ev(k, mean_of(vs))
    for s in ORDER:
        ev(s["name"], {i: data[i]["vec"][s["name"]] for i in ids})
    log("families and order statistics scored")
    # the screen's arrays (scored pixels, float32), shared with forked workers
    _S["ix"] = {v: j for j, v in enumerate(ALL)}
    for i in ids:
        sc = items[i].scored
        _S[i] = (np.stack([data[i]["vec"][v][sc].astype(np.float32) for v in ALL]), items[i].ink[sc])
    ctx = mp.get_context("fork")
    curves = {}
    with ctx.Pool(int(os.environ.get("CPU_WORKERS", "24"))) as pool:
        for pname, pool_views in (("all 56", ALL), ("new 20", NEW20), ("d1_eval 36", TTA20 + D1EVAL16)):
            jobs = [(pool_views, n, 1000 * n + s, ids) for n in SIZES if n <= len(pool_views)
                    for s in range(1 if n == len(pool_views) else N_SUBSETS)]
            got: dict = {}
            for n, sc in pool.imap_unordered(_subset_task, jobs, chunksize=4):
                got.setdefault(n, []).append(sc)
            curves[pname] = {str(n): {"mean": round(float(np.mean(v)), 4), "p10": round(float(np.percentile(v, 10)), 4),
                                      "p90": round(float(np.percentile(v, 90)), 4), "subsets": len(v)}
                             for n, v in sorted(got.items())}
            log(f"curve {pname}: " + ", ".join(f"{n}:{c['mean']}" for n, c in curves[pname].items()))
        folds = [("all items", ids)] + [(s, [i for i in ids if i not in hid]) for s, hid in AD.SCROLLS.items()]
        sel = dict(pool.map(_fold_task, folds))
    log("selections done")
    a = sel["all items"]
    ev("greedy (all items)", mean_of(a["greedy"]))
    ev(f"top {a['top_n']} by single score (all items)", mean_of(a["top_n_views"]))
    held = {}
    for scroll, hid in AD.SCROLLS.items():
        f = sel[scroll]
        g = mean_of(f["greedy"])
        tn = mean_of(f["top_n_views"])
        held[scroll] = {"n": len(hid), "greedy": f["greedy"], "top_n": f["top_n"]}
        for nm, m in (("greedy", g), ("top_n", tn)):
            vals = []
            for i in hid:
                t = m[i]
                r, _ = SN.evaluate(items[i], t, np.zeros_like(t))
                vals.append(r["tpr@fpr0.5%"])
            held[scroll][nm + "_held_out"] = float(np.mean(vals))
        for k in ("tta20 (production)", "all 56", "new 20", "d1_eval 36", "median 56", "trimmed mean 56 (10 %)"):
            held[scroll][k] = float(np.mean([tab.res[k][i]["tpr@fpr0.5%"] for i in hid]))
    nn = sum(h["n"] for h in held.values())
    held_mean = {k: sum(h[k] * h["n"] for h in held.values()) / nn
                 for k in ("greedy_held_out", "top_n_held_out", "tta20 (production)", "all 56", "new 20", "d1_eval 36",
                           "median 56", "trimmed mean 56 (10 %)")}
    ref = "tta20 (production)"
    rows = {}
    for k in tab.res:
        m = tab.mean(k, ids)
        rows[k] = {"views": len(FAMILIES[k]) if k in FAMILIES else 1 if k in ALL else None,
                   "mean": round(m[0], 4), "se": round(float(np.std(m[1])), 4), "vs_production": tab.diff(k, ref, ids),
                   "vs_plain": tab.diff(k, "base", ids),
                   "auc": round(float(np.mean([tab.res[k][i]["auc"] for i in ids])), 4),
                   "false_ink_by_strokes": round(float(np.mean([tab.res[k][i]["halo"] for i in ids])), 5),
                   "per_item": {i: round(tab.res[k][i]["tpr@fpr0.5%"], 4) for i in ids}}
    rec = {"items": ids, "views": {"tta20": TTA20, "d1_eval16": D1EVAL16, "new20": NEW20}, "rows": rows,
           "curves": curves, "selection": sel, "leave_one_scroll_out": held, "held_out_item_mean": held_mean,
           "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    f = out() / "score.json"
    f.write_text(json.dumps(rec, indent=1, default=float))
    log(f"wrote {f}")
    return f


# ------------------------------------------------------------------------------------------------- labels
def labels() -> Path:
    """Green and red at A's recorded production purity (per group, union_veto.choose), on all items and with the
    threshold chosen on the other scrolls (pooled over the folds), for the leading readings of score.json."""
    from d1_eval import recorded_reference

    from ink9um_train import approach_d as AD

    sj = json.loads((out() / "score.json").read_text())
    rows = sj["rows"]
    specs = [{"name": k, "views": v, "stat": "mean"} for k, v in FAMILIES.items()] + ORDER
    best_single = max(ALL, key=lambda v: rows[v]["mean"])
    specs += [{"name": "greedy (all items)", "views": sj["selection"]["all items"]["greedy"], "stat": "mean"},
              {"name": f"best single view ({best_single})", "views": [best_single], "stat": "mean"}]
    # consensus by pool size: green from the minimum (every view says ink), red from the maximum (no view does)
    for nm, vs in (("symmetries 8", SYM8), ("tta20", TTA20), ("new 20", NEW20), ("d1_eval 36", TTA20 + D1EVAL16)):
        specs += [{"name": f"min of {nm}", "views": vs, "stat": f"k{len(vs)}"},
                  {"name": f"max of {nm}", "views": vs, "stat": "k1"}]
    specs += [{"name": "2nd smallest of 56", "views": ALL, "stat": "k55"},
              {"name": "5th smallest of 56", "views": ALL, "stat": "k52"}]
    its, _, data = _collect(specs, labels=True)
    ids = [it["id"] for it in its]
    ref = recorded_reference("A")
    groups = {g: AD.GROUPS[g] for g in ("six ESRF items", "Paris 4 w02")}
    d2 = {i: {"y": data[i]["y"], "far": data[i]["far"], "pitch": data[i]["pitch"],
              **{s["name"]: data[i]["lab"][s["name"]][0] for s in specs},
              **{s["name"] + " red": data[i]["lab"][s["name"]][1] for s in specs}} for i in ids}
    rec = {"reference_A": ref}
    for s in specs:
        k = s["name"]
        r = {}
        for side, grid, cnt in (("green", U.T_GRID, {(k, None): {i: U.green_counts(d2[i], k, None) for i in ids}}),
                                ("red", U.R_GRID, {k + " red": {i: U.red_counts(d2[i], k + " red") for i in ids}})):
            key = next(iter(cnt))
            b = U.choose(cnt, d2, groups, ref, side)
            r[side] = None if not b else {"threshold": float(grid[b[1]]), **U.pooled(cnt, d2, ids, key, b[1], side)}
            tot = None
            for hid in AD.SCROLLS.values():
                gs = {g: [i for i in v if i not in hid] for g, v in groups.items()}
                gs = {g: v for g, v in gs.items() if v}
                bb = U.choose(cnt, d2, gs, {g: ref[g] for g in gs}, side)
                if not bb:
                    continue
                w = {i: (d2[i]["pitch"] / 1000) ** 2 for i in hid}
                c = sum(cnt[key][i][bb[1]] * w[i] for i in hid)
                cls = sum(int((d2[i]["y"] if side == "green" else ~d2[i]["y"]).sum()) * w[i] for i in hid)
                tot = (c, cls) if tot is None else (tot[0] + c, tot[1] + cls)
            if tot:
                c, cls = tot
                m = c[0] + c[1]
                r[side + "_held_out"] = {"found": c[0] / cls, "wrong": c[1] / m if m else None}
                if side == "green":
                    r[side + "_held_out"]["real_errors"] = c[2] / m if m else None
        rec[k] = r
        log(f"{k}: green {r['green']}; red {r['red']}")
    f = out() / "labels.json"
    f.write_text(json.dumps(rec, indent=1, default=float))
    log(f"wrote {f}")
    return f


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "infer":
        infer(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "check":
        check()
    elif cmd == "score":
        score()
    elif cmd == "labels":
        labels()
    else:
        raise SystemExit(cmd)
