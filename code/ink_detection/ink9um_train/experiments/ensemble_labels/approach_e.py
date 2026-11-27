"""Approach E against A on the 8 sentinel items (depth 0), per scroll: E = the mean of A, B, C and D's probabilities
(each the mean of its forward views; its decoy the same of the depth-reversed views), read with A's rule structure at
fixed thresholds: green = the mean smoothed 0.05 mm >= 0.70, orange band >= 0.60, red = its maximum within +-0.27 mm
<= 0.30. A at its production thresholds (0.75 / 0.60 / 0.28).

Per item and scroll: each label's marked area, correct / wrong (the wrong ink marks split by distance to labelled ink:
<= 0.1 mm the stroke's fringe, > 0.1 mm beyond, > 0.5 mm far; red's wrong marks at a stroke's edge or inside), the share
of the labelled ink / no-ink it covers; detection (ink found at FPR 0.5 % against the decoy, AUC / AP, paired with A).

    (box) INK9UM_DATA=/workspace/de/data INK9UM_RUNS=/workspace/de/runs INK9UM_LAYOUT=all1 PYTHONPATH=src \\
        python experiments/ensemble_labels/approach_e.py /workspace/de/results/approach_e.json
"""
import json
import sys
import time

import numpy as np
from scipy import ndimage

from ink9um_train import approach_d as AD
from ink9um_train import depth_score as DSC
from ink9um_train import depth_search as DS
from ink9um_train import select_model as S
from ink9um_train import sentinel as SN

APPS = ("A", "B", "C", "D")
THR = {"A": DS.APPROACHES["A"]["thr"], "E": {"green": 0.70, "orange": 0.60, "red": 0.30}}
DIST_BINS = [0.0, 0.1, 0.5, np.inf]


def counts(si, sn, p, thr):
    """Over the scored pixels: [right, wrong, wrong <= 0.1 mm, wrong 0.1-0.5, wrong > 0.5] for green and the orange
    band; [right, wrong, wrong at a stroke's edge, wrong inside] for red (pixels)."""
    sc, y, valid = p["scored"], p["ink"][p["scored"]], p["valid"]
    d_ink = (ndimage.distance_transform_edt(~p["ink"]) * p["pitch_um"] / 1000)[sc]
    d_noink = (ndimage.distance_transform_edt(p["ink"]) * p["pitch_um"] / 1000)[sc]
    g = (si >= thr["green"]) & valid
    o = (si >= thr["orange"]) & ~g & valid
    r = (sn <= thr["red"]) & valid
    out = {"ink_px": int(y.sum()), "noink_px": int((~y).sum())}
    for name, mk in (("green", g[sc]), ("orange", o[sc])):
        out[name] = [int((mk & y).sum()), int((mk & ~y).sum()), *np.histogram(d_ink[mk & ~y], DIST_BINS)[0].tolist()]
    mk = r[sc]
    w = mk & y
    out["red"] = [int((mk & ~y).sum()), int(w.sum()), int((w & (d_noink <= 0.1)).sum()), int((w & (d_noink > 0.1)).sum())]
    return out


def main(out_path: str) -> None:
    t0 = time.time()
    scroll_of = {i: s for s, ids in AD.SCROLLS.items() for i in ids}
    raw = DSC.box_items(DS.items())
    rec = {"thresholds": THR, "items": {}}
    det = {"A": {}, "E": {}}
    for it in raw:
        item = SN.Item(it)
        px_mm2 = (it["pitch_um"] / 1000) ** 2
        acc = {"A": None, "E": None}
        dec = {"A": 0, "E": 0}
        vec = {k: ([], []) for k in acc}
        for p, ix in zip(it["parts"], item.idx):
            f = {a: DSC.prob(p["id"], DSC.ZERO, a, False) for a in APPS}
            r = {a: DSC.prob(p["id"], DSC.ZERO, a, True) for a in APPS}
            maps = {"A": (f["A"], r["A"]), "E": (np.mean([f[a] for a in APPS], 0), np.mean([r[a] for a in APPS], 0))}
            for k, (pf, pr) in maps.items():
                si, sn = AD._rule_scores(pf, p["valid"], p["pitch_um"])
                c = counts(si, sn, p, THR[k])
                acc[k] = c if acc[k] is None else {kk: ([a + b for a, b in zip(acc[k][kk], c[kk])]
                                                        if isinstance(c[kk], list) else acc[k][kk] + c[kk]) for kk in c}
                dec[k] += int(((AD._rule_scores(pr, p["valid"], p["pitch_um"])[0] >= THR[k]["green"]) & p["valid"]).sum())
                vec[k][0].append(pf.reshape(-1)[ix])
                vec[k][1].append(pr.reshape(-1)[ix])
        rec["items"][it["id"]] = {"scroll": scroll_of[it["id"]], "pitch_um": it["pitch_um"], "px_mm2": px_mm2}
        for k in acc:
            t, d = S._pooled_rank(np.concatenate(vec[k][0]), np.concatenate(vec[k][1]))
            r_, boots = SN.evaluate(item, t, d)
            det[k][it["id"]] = boots
            rec["items"][it["id"]][k] = {"counts": acc[k], "decoy_green_px": dec[k], "ink_found_fpr0.5": r_["tpr@fpr0.5%"],
                                         "auc": r_["auc"], "ap": r_["ap"], "decoy_cut_1pct_true_fdr": r_["q0.01"]["true_fdr"]}
        print(f"[approach_e {time.strftime('%H:%M:%S')}] {it['id']} ({time.time() - t0:.0f} s)", flush=True)
    ids = list(rec["items"])
    ma, me = np.mean([det["A"][i] for i in ids], 0), np.mean([det["E"][i] for i in ids], 0)
    rec["detection"] = {k: round(float(np.mean([rec["items"][i][k]["ink_found_fpr0.5"] for i in ids])), 4) for k in det}
    rec["detection"]["E_minus_A"] = round(rec["detection"]["E"] - rec["detection"]["A"], 4)
    rec["detection"]["paired_se"] = round(float(np.std(me - ma)), 4)
    rec["seconds"] = round(time.time() - t0)
    json.dump(rec, open(out_path, "w"), indent=1)
    print("wrote", out_path, rec["detection"])


if __name__ == "__main__":
    main(sys.argv[1])
