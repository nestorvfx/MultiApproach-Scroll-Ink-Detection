"""union_veto: "as much ink as we can, then subtract the no ink" (2026-11-13), as a rule family for the
automatic labels, on the eight sentinel items and the maps approach_g.py reads (A-D's recorded 20 views, D1's 20).

    proposal   pixels where at least k of a pool's readings say ink: the k-th largest of the readings, smoothed as the
               labels' rule smooths (0.05 mm), >= t. Pools: P5 = the five approaches' 20-view means (A20, B20, C20, D20,
               D1; k = 1 is their union, 5 their intersection) and P100 = every one of their 100 views (k = 1, 3, 10,
               25, 50). Medians that need fewer passes: MEDP5 the median of the five production readings (A, B, C, D as
               they ship, D1's 20-view mean: 29 passes), MEDP4 of A-D's (the mean of the middle two: E's 9 passes),
               MED40 of A's and D's 40 views (the mean of the middle two).
    veto       the no ink subtracted: a proposed pixel is kept only where the five approaches' mean (smoothed) is
               >= s (s = none, 0.30 ... 0.60).
    no ink     red from the k-th SMALLEST reading: its window maximum (+-0.27 mm) <= r, i.e. at every pixel of the
               window at least k readings are <= r (k = 1: any one reading low; k = 5 of P5: all five low).
    choice     the loosest rule (most ink found) whose real errors (wrong beyond the 0.1 mm fringe) are no larger a
               share than A's recorded production green in each group (six ESRF items, Paris 4 w02); red: no larger a
               wrong share than A's red in each group (../d1_eval choose_thresholds' reference). On all items, and
               leaving each scroll out (chosen on the other scrolls, scored on it; counts pooled over the folds).

    python union_veto.py         (after approach_g.py infer d1; CPU)   -> $DS_ROOT/approach_g/union_veto.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "d1_eval"))
sys.path.insert(0, str(HERE.parent / "tta20"))
import approach_g as AG  # noqa: E402

MEMBERS = ["A", "B", "C", "D", "D1"]
K5 = [1, 2, 3, 4, 5]
K100 = [1, 3, 10, 25, 50]
MEDS = ("MEDP5", "MEDP4", "MED40")                 # the cheaper medians (docstring)
S_GRID = [None, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
T_GRID = np.round(np.arange(0.40, 0.951, 0.01), 3)
R_GRID = np.round(np.arange(0.05, 0.451, 0.01), 3)


def log(m):
    print(f"[union_veto {time.strftime('%H:%M:%S')}] {m}", flush=True)


def part_stats(p: dict) -> dict:
    """Per part, on the sheet: the smoothed proposal statistics and the window minima for red."""
    from ink9um_train import approach_d as AD

    y0, y1, x0, x1 = p["box"]
    views = []                                     # (100, h, w) float16: every view of every member
    means = []
    for m in MEMBERS:
        with np.load(AG.map_file(m, p["id"])) as z:
            vs = [z[v][y0:y1, x0:x1].astype(np.float16) for v in AG.TTA20]
        views += vs
        means.append(np.mean(np.stack(vs).astype(np.float32), 0))
    V = np.stack(views)
    M = np.stack(means)
    out = {}
    valid = p["valid"]
    pitch = p["pitch_um"]

    def both(a):
        si, sn = AD._rule_scores(a.astype(np.float32), valid, pitch)
        return si, sn

    for k in K5:                                   # the k-th largest / smallest of the five means
        hi = np.partition(M, len(MEMBERS) - k, axis=0)[len(MEMBERS) - k]
        lo = np.partition(M, k - 1, axis=0)[k - 1]
        out[f"P5 k>={k}"] = both(hi)[0]
        out[f"P5 low>={k}"] = both(lo)[1]
    n = V.shape[0]
    for k in K100:
        hi = np.empty(V.shape[1:], np.float32)
        lo = np.empty(V.shape[1:], np.float32)
        for r0 in range(0, V.shape[1], 256):       # row blocks: the partition is memory-hungry
            blk = V[:, r0:r0 + 256].astype(np.float32)
            hi[r0:r0 + 256] = np.partition(blk, n - k, axis=0)[n - k]
            lo[r0:r0 + 256] = np.partition(blk, k - 1, axis=0)[k - 1]
        out[f"P100 k>={k}"] = both(hi)[0]
        out[f"P100 low>={k}"] = both(lo)[1]
    out["mean5"] = both(M.mean(0))[0]
    out["mean5 red"] = both(M.mean(0))[1]
    return out


# ------------------------------------------------------------------------------------------------- fast (GPU)
def _pad_reflect(x, r: int, dim: int):
    """scipy's mode 'reflect' (d c b a | a b c d) along dim."""
    import torch

    if r == 0:
        return x
    n = x.shape[dim]
    assert r <= n, (r, n)
    lo = x.narrow(dim, 0, r).flip(dim)
    hi = x.narrow(dim, n - r, r).flip(dim)
    return torch.cat([lo, x, hi], dim)


def _sep(x, kern, op: str):
    """A separable 2-D filter of x (H, W) with scipy's reflect edges: op "conv" (kern = 1-D weights) or "max" /
    "mean" (kern = the window size)."""
    import torch.nn.functional as F

    if op == "conv":
        r = (kern.numel() - 1) // 2
        y = _pad_reflect(x, r, 1)[None, None]
        y = F.conv2d(y, kern.view(1, 1, 1, -1))
        y = _pad_reflect(y[0, 0], r, 0)[None, None]
        return F.conv2d(y, kern.view(1, 1, -1, 1))[0, 0]
    r = kern // 2
    y = _pad_reflect(x, r, 1)[None, None]
    pool = F.max_pool2d if op == "max" else F.avg_pool2d
    y = pool(y, (1, kern), stride=1)
    y = _pad_reflect(y[0, 0], r, 0)[None, None]
    return pool(y, (kern, 1), stride=1)[0, 0]


def rule_scores_t(prob, valid, pitch: float):
    """approach_d._rule_scores in torch (same kernel, the same reflect edges): (smoothed ink score, red window max)."""
    import torch

    from ink9um_train import approach_d as AD

    sig = AD.SMOOTH_MM * 1000 / pitch
    r = int(4.0 * sig + 0.5)
    xs = torch.arange(-r, r + 1, dtype=torch.float64, device=prob.device)
    k = torch.exp(-0.5 / sig ** 2 * xs ** 2)
    k = (k / k.sum()).float()
    v = valid.float()
    pv = torch.where(valid, prob, torch.zeros_like(prob))
    num, den = _sep(pv, k, "conv"), _sep(v, k, "conv")
    ink = torch.where(valid, num / den.clamp_min(1e-6), torch.zeros_like(num))
    size = 2 * int(round(AD.RADIUS_MM * 1000 / pitch)) + 1
    mx = _sep(pv, size, "max")
    on = _sep(v, size, "mean")
    return ink, torch.where(on >= 0.5, mx, torch.ones_like(mx))


def _part_task(args):
    """One part on one GPU: every statistic at the scored pixels (float16), with the label and the fringe flag."""
    import torch
    from scipy import ndimage

    p, gpu = args
    dev = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    y0, y1, x0, x1 = p["box"]
    views = []
    for m in MEMBERS:
        with np.load(AG.map_file(m, p["id"])) as z:
            views += [z[v][y0:y1, x0:x1].astype(np.float16) for v in AG.TTA20]
    V = torch.from_numpy(np.stack(views))                 # (100, h, w) float16, CPU
    del views
    n, H, W = V.shape
    hi = {k: torch.empty((H, W), device=dev) for k in K100}
    lo = {k: torch.empty((H, W), device=dev) for k in K100}
    M = torch.empty((len(MEMBERS), H, W), device=dev)
    X = {k: torch.empty((H, W), device=dev) for k in MEDS}
    vi = {m: j * len(AG.TTA20) for j, m in enumerate(MEMBERS)}
    prod = {m: [vi[m] + AG.TTA20.index(v) for v in AG.PROD_VIEWS[m]] for m in MEMBERS}
    ad = list(range(vi["A"], vi["A"] + 20)) + list(range(vi["D"], vi["D"] + 20))
    for r0 in range(0, H, 256):
        blk = V[:, r0:r0 + 256].to(dev).float()
        srt = blk.sort(dim=0).values
        for k in K100:
            hi[k][r0:r0 + 256] = srt[n - k]
            lo[k][r0:r0 + 256] = srt[k - 1]
        M[:, r0:r0 + 256] = blk.view(len(MEMBERS), len(AG.TTA20), *blk.shape[1:]).mean(1)
        P = torch.stack([blk[prod[m]].mean(0) for m in MEMBERS]).sort(dim=0).values
        X["MEDP5"][r0:r0 + 256] = P[2]
        P4 = torch.stack([blk[prod[m]].mean(0) for m in MEMBERS[:4]]).sort(dim=0).values
        X["MEDP4"][r0:r0 + 256] = (P4[1] + P4[2]) / 2
        s40 = blk[ad].sort(dim=0).values
        X["MED40"][r0:r0 + 256] = (s40[19] + s40[20]) / 2
        del blk, srt, P, P4, s40
    del V
    valid = torch.from_numpy(p["valid"]).to(dev)
    sc = np.flatnonzero(p["scored"].ravel())
    sct = torch.from_numpy(sc).to(dev)
    pitch = p["pitch_um"]
    out = {}

    def take(t):
        return t.reshape(-1)[sct].half().cpu().numpy()

    Ms = M.sort(dim=0).values
    for k in K5:
        out[f"P5 k>={k}"] = take(rule_scores_t(Ms[len(MEMBERS) - k], valid, pitch)[0])
        out[f"P5 low>={k}"] = take(rule_scores_t(Ms[k - 1], valid, pitch)[1])
    for k in K100:
        out[f"P100 k>={k}"] = take(rule_scores_t(hi[k], valid, pitch)[0])
        out[f"P100 low>={k}"] = take(rule_scores_t(lo[k], valid, pitch)[1])
    for k in MEDS:
        out[k], out[k + " red"] = (take(t) for t in rule_scores_t(X[k], valid, pitch))
    si, sn = rule_scores_t(M.mean(0), valid, pitch)
    out["mean5"], out["mean5 red"] = take(si), take(sn)
    ink = p["ink"]
    out["y"] = ink.ravel()[sc]
    out["far"] = (ndimage.distance_transform_edt(~ink) * pitch / 1000 > 0.1).ravel()[sc]
    return p["id"], out


def collect_fast(workers: int = 4) -> dict:
    """collect() with the parts in parallel (spawned workers, two GPUs alternating, the largest parts first)."""
    import multiprocessing as mp

    from ink9um_train import depth_score as DSC
    from ink9um_train import depth_search as DS

    its = DSC.box_items(DS.items())
    parts = [(p, it["id"]) for it in its for p in it["parts"]]
    parts.sort(key=lambda x: -x[0]["scored"].size)
    ngpu = max(1, int(os.environ.get("NGPU", "2")))
    tasks = [(p, j % ngpu) for j, (p, _) in enumerate(parts)]
    res = {}
    with mp.get_context("spawn").Pool(workers) as pool:
        for pid, o in pool.imap_unordered(_part_task, tasks):
            res[pid] = o
            log(f"part {pid} done")
    data = {}
    for it in its:
        acc: dict = {}
        for p in it["parts"]:
            for k, v in res[p["id"]].items():
                acc.setdefault(k, []).append(v)
        data[it["id"]] = {k: np.concatenate(v) for k, v in acc.items()} | {"pitch": it["pitch_um"]}
    return data


def collect() -> dict:
    """Per item: the scored pixels' label, fringe flag and every statistic (float16)."""
    from scipy import ndimage

    from ink9um_train import depth_score as DSC
    from ink9um_train import depth_search as DS

    its = DSC.box_items(DS.items())
    data = {}
    for it in its:
        acc: dict = {}
        for p in it["parts"]:
            st = part_stats(p)
            sc, ink = p["scored"], p["ink"]
            far = (ndimage.distance_transform_edt(~ink) * p["pitch_um"] / 1000 > 0.1)[sc]
            acc.setdefault("y", []).append(ink[sc])
            acc.setdefault("far", []).append(far)
            for k, v in st.items():
                acc.setdefault(k, []).append(v[sc].astype(np.float16))
        data[it["id"]] = {k: np.concatenate(v) for k, v in acc.items()} | {"pitch": it["pitch_um"]}
        log(f"collected {it['id']}")
    return data


def green_counts(d: dict, stat: str, s) -> np.ndarray:
    """(T, 4): right, wrong, wrong beyond the fringe, at each t; and the class size in [0, 3] of row 0's spare slot."""
    keep = np.ones(d["y"].shape, bool) if s is None else d["mean5"].astype(np.float32) >= s
    v = d[stat].astype(np.float32)
    y, far = d["y"], d["far"]

    def ge(a):
        a = np.sort(a)
        return a.size - np.searchsorted(a, T_GRID, "left")

    return np.stack([ge(v[keep & y]), ge(v[keep & ~y]), ge(v[keep & ~y & far])], 1)


def red_counts(d: dict, stat: str) -> np.ndarray:
    v = d[stat].astype(np.float32)
    y = d["y"]

    def le(a):
        return np.searchsorted(np.sort(a), R_GRID, "right")

    return np.stack([le(v[~y]), le(v[y])], 1)


def choose(counts: dict, data: dict, ids_by_group: dict, ref: dict, side: str) -> tuple | None:
    """The configuration (key, index) with the most found (mm^2-weighted, over the groups' items) whose error share
    stays at A's recorded level in every group."""
    best = None
    for key, per_item in counts.items():
        nT = next(iter(per_item.values())).shape[0]
        for j in range(nT):
            ok, found, cls = True, 0.0, 0.0
            for g, ids in ids_by_group.items():
                w = {i: (data[i]["pitch"] / 1000) ** 2 for i in ids}
                if side == "green":
                    right = sum(per_item[i][j, 0] * w[i] for i in ids)
                    wrong = sum(per_item[i][j, 1] * w[i] for i in ids)
                    far = sum(per_item[i][j, 2] * w[i] for i in ids)
                    m = right + wrong
                    if m == 0 or far / m > ref[g]["green"]:
                        ok = False
                        break
                    found += right
                    cls += sum(int(data[i]["y"].sum()) * w[i] for i in ids)
                else:
                    right = sum(per_item[i][j, 0] * w[i] for i in ids)
                    wrong = sum(per_item[i][j, 1] * w[i] for i in ids)
                    m = right + wrong
                    if m == 0 or wrong / m > ref[g]["red"]:
                        ok = False
                        break
                    found += right
                    cls += sum(int((~data[i]["y"]).sum()) * w[i] for i in ids)
            if ok and (best is None or found / cls > best[2]):
                best = (key, j, found / cls)
    return best


def pooled(counts: dict, data: dict, ids: list[str], key, j: int, side: str) -> dict:
    w = {i: (data[i]["pitch"] / 1000) ** 2 for i in ids}
    c = sum(counts[key][i][j] * w[i] for i in ids)
    if side == "green":
        cls = sum(int(data[i]["y"].sum()) * w[i] for i in ids)
        m = c[0] + c[1]
        return {"found": c[0] / cls, "wrong": c[1] / m if m else None, "real_errors": c[2] / m if m else None,
                "marked_mm2": float(m)}
    cls = sum(int((~data[i]["y"]).sum()) * w[i] for i in ids)
    m = c[0] + c[1]
    return {"found": c[0] / cls, "wrong": c[1] / m if m else None, "marked_mm2": float(m)}


def run() -> Path:
    from d1_eval import recorded_reference

    from ink9um_train import approach_d as AD

    data = collect_fast(int(os.environ.get("UV_WORKERS", "4"))) if os.environ.get("UV_FAST", "1") == "1" else collect()
    ids = list(data)
    stats_g = [f"P5 k>={k}" for k in K5] + [f"P100 k>={k}" for k in K100] + ["mean5"]
    stats_r = [f"P5 low>={k}" for k in K5] + [f"P100 low>={k}" for k in K100] + ["mean5 red"]
    if "MEDP5" in data[ids[0]]:                    # the fast path's cheaper medians
        stats_g += list(MEDS)
        stats_r += [k + " red" for k in MEDS]
    g_counts = {(st, s): {i: green_counts(data[i], st, s) for i in ids} for st in stats_g for s in S_GRID
                if not (st in ("mean5",) + MEDS and s is not None)}
    r_counts = {st: {i: red_counts(data[i], st) for i in ids} for st in stats_r}
    ref = recorded_reference("A")
    groups = {g: AD.GROUPS[g] for g in ("six ESRF items", "Paris 4 w02")}
    rec: dict = {"members": MEMBERS, "reference_A": ref}
    for side, counts, grid in (("green", g_counts, T_GRID), ("red", r_counts, R_GRID)):
        best = choose(counts, data, groups, ref, side)
        per_stat = {}
        for key in counts:                          # the best of each statistic (the frontier at A's purity)
            b = choose({key: counts[key]}, data, groups, ref, side)
            if b:
                per_stat[str(key)] = {"threshold": float(grid[b[1]]), **pooled(counts, data, ids, key, b[1], side)}
        held, tot = {}, None
        for scroll, hid in AD.SCROLLS.items():
            gs = {g: [i for i in v if i not in hid] for g, v in groups.items()}
            gs = {g: v for g, v in gs.items() if v}
            b = choose(counts, data, gs, {g: ref[g] for g in gs}, side)
            if not b:
                continue
            w = {i: (data[i]["pitch"] / 1000) ** 2 for i in hid}
            c = sum(counts[b[0]][i][b[1]] * w[i] for i in hid)
            cls = sum(int((data[i]["y"] if side == "green" else ~data[i]["y"]).sum()) * w[i] for i in hid)
            tot = (c, cls) if tot is None else (tot[0] + c, tot[1] + cls)
            held[scroll] = {"rule": str(b[0]), "threshold": float(grid[b[1]])}
        c, cls = tot
        m = c[0] + c[1]
        held_out = {"found": c[0] / cls, "wrong": c[1] / m if m else None}
        if side == "green":
            held_out["real_errors"] = c[2] / m if m else None
        rec[side] = {"best": {"rule": str(best[0]), "threshold": float(grid[best[1]]),
                              **pooled(counts, data, ids, best[0], best[1], side)} if best else None,
                     "per_rule": dict(sorted(per_stat.items(), key=lambda kv: -kv[1]["found"])),
                     "held_out_folds": held, "held_out": held_out}
        log(f"{side}: best {rec[side]['best']}; held out {held_out}")
    f = AG.out() / "union_veto.json"
    f.write_text(json.dumps(rec, indent=1, default=float))
    log(f"wrote {f}")
    return f


if __name__ == "__main__":
    run()
