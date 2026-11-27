"""med_detect: the detection score (ink found at FPR 0.5 %, the sentinel's 8 items, paired bootstrap) of the order-
statistic readings union_veto.py found best for the labels, beside the plain combinations on the same draws:

    MED100   the median of the 100 views (A, B, C, D, D1 x 20; the 50th largest, as union_veto's "P100 k>=50")
    P5k4     the 4th largest of the five approaches' 20-view means (at least 4 of 5 agree)
    mean5    the mean of the five 20-view means (A20 + B20 + C20 + D20 + D1)
    A20D20   the mean of A's and D's 20-view means;  D  D's production reading;  E  A + B + C + D production;
    ED1      E + D1
    MEDP5    the median of the five production readings (A-D as they ship, D1's 20-view mean; 29 passes)
    MEDP4    the median of A-D's production readings (the mean of the middle two; E's 9 passes)
    MED40    the median of A's and D's 40 views (the mean of the middle two)

    python med_detect.py      (GPU workers as union_veto's)  -> $DS_ROOT/approach_g/med_detect.json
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
import approach_g as AG  # noqa: E402
import union_veto as U  # noqa: E402

READINGS = ["MED100", "P5k4", "mean5", "A20D20", "D", "E", "ED1", "MEDP5", "MEDP4", "MED40"]


def log(m):
    print(f"[med_detect {time.strftime('%H:%M:%S')}] {m}", flush=True)


def _task(args):
    import torch

    p, idx, gpu = args
    dev = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    y0, y1, x0, x1 = p["box"]
    views = []
    for m in U.MEMBERS:
        with np.load(AG.map_file(m, p["id"])) as z:
            views += [z[v][y0:y1, x0:x1].astype(np.float16) for v in AG.TTA20]
    V = torch.from_numpy(np.stack(views))
    del views
    n, H, W = V.shape
    it = torch.from_numpy(idx).to(dev)
    out = {k: [] for k in READINGS}
    flat = {k: torch.empty(H * W, device=dev) for k in READINGS}
    vi = {m: j * 20 for j, m in enumerate(U.MEMBERS)}
    prod = {m: [vi[m] + AG.TTA20.index(v) for v in AG.PROD_VIEWS[m]] for m in ("A", "B", "C", "D")}
    for r0 in range(0, H, 256):
        blk = V[:, r0:r0 + 256].to(dev).float()
        h = blk.shape[1]
        sl = slice(r0 * W, (r0 + h) * W)
        srt = blk.sort(dim=0).values
        means = blk.view(5, 20, h, W).mean(1)
        msrt = means.sort(dim=0).values
        pr = {m: blk[prod[m]].mean(0) for m in prod}
        e = torch.stack([pr[m] for m in ("A", "B", "C", "D")]).mean(0)
        p4 = torch.stack([pr[m] for m in ("A", "B", "C", "D")]).sort(dim=0).values
        p5 = torch.cat([p4, means[4:5]]).sort(dim=0).values
        s40 = torch.cat([blk[0:20], blk[60:80]]).sort(dim=0).values
        vals = {"MED100": srt[n - 50], "P5k4": msrt[1], "mean5": means.mean(0), "A20D20": (means[0] + means[3]) / 2,
                "D": pr["D"], "E": e, "ED1": (e * 4 + means[4]) / 5, "MEDP5": p5[2], "MEDP4": (p4[1] + p4[2]) / 2,
                "MED40": (s40[19] + s40[20]) / 2}
        for k, v in vals.items():
            flat[k][sl] = v.reshape(-1)
        del blk, srt, means, msrt, p4, p5, s40
    return p["id"], {k: flat[k][it].cpu().numpy().astype(np.float32) for k in READINGS}


def run() -> Path:
    import multiprocessing as mp

    from ink9um_train import depth_score as DSC
    from ink9um_train import depth_search as DS
    from ink9um_train import sentinel as SN

    its = DSC.box_items(DS.items())
    items = {it["id"]: SN.Item({"id": it["id"], "parts": it["parts"]}) for it in its}
    tasks = []
    for it in its:
        for p, ix in zip(it["parts"], items[it["id"]].idx):
            tasks.append((p, ix, 0))
    tasks.sort(key=lambda t: -t[0]["scored"].size)
    tasks = [(p, ix, j % 2) for j, (p, ix, _) in enumerate(tasks)]
    res = {}
    with mp.get_context("spawn").Pool(int(os.environ.get("UV_WORKERS", "4"))) as pool:
        for pid, o in pool.imap_unordered(_task, tasks):
            res[pid] = o
            log(f"part {pid}")
    tab = SN.Table(list(items.values()))
    ids = [it["id"] for it in its]
    for k in READINGS:
        tab.res[k], tab.boots[k] = {}, {}
        for it in its:
            t = np.concatenate([res[p["id"]][k] for p in it["parts"]])
            r, b = SN.evaluate(items[it["id"]], t, np.zeros_like(t))
            tab.res[k][it["id"]] = {"tpr": r["tpr@fpr0.5%"], "auc": r["auc"], "ap": r["ap"], "halo": r["halo"]["fpr_near"]}
            tab.boots[k][it["id"]] = b
    for k in READINGS:                                  # Table.mean reads "tpr@fpr0.5%"
        for i in ids:
            tab.res[k][i]["tpr@fpr0.5%"] = tab.res[k][i]["tpr"]
    rec = {}
    for k in READINGS:
        m = tab.mean(k, ids)
        rec[k] = {"mean": round(m[0], 4), "se": round(float(np.std(m[1])), 4),
                  "vs_D": tab.diff(k, "D", ids), "vs_A20D20": tab.diff(k, "A20D20", ids), "vs_E": tab.diff(k, "E", ids),
                  "auc": round(float(np.mean([tab.res[k][i]["auc"] for i in ids])), 4),
                  "ap": round(float(np.mean([tab.res[k][i]["ap"] for i in ids])), 4),
                  "false_ink_by_strokes": round(float(np.mean([tab.res[k][i]["halo"] for i in ids])), 5),
                  "per_item": {i: round(tab.res[k][i]["tpr"], 4) for i in ids}}
        log(f"{k}: {rec[k]['mean']:.4f} +- {rec[k]['se']:.4f}; vs D {rec[k]['vs_D']}")
    f = AG.out() / "med_detect.json"
    f.write_text(json.dumps(rec, indent=1, default=float))
    log(f"wrote {f}")
    return f


if __name__ == "__main__":
    run()
