"""depth_search, one approach in detail, per item: depth 0 against the viewer's auto depth.

For each reading:
- detection, from results/depth_score.json: ink found at FPR 0.5 %, AUC / AP, the decoy cut's true FDR at nominal 1 %;
- the approach's automatic labels on the reading, counted over the scored pixels:
  - green (almost certain ink) and orange (very likely ink): how much of the labelled ink they find, and their wrong
    marks split by distance to the nearest labelled ink: <= 0.1 mm (the stroke's fringe, partly the hand-traced label's
    own edge), 0.1-0.25, 0.25-0.5 and > 0.5 mm (ink where no stroke is near);
  - red (almost certainly no ink): how much of the labelled no-ink papyrus it finds, and its wrong marks (labelled ink)
    split into a stroke's edge (<= 0.1 mm from no-ink) and a stroke's inside.

Readings: depth 0; auto depth (the viewer's rule) at the approach's orange threshold over +-2, 4, 8 and 16 presses
(R1, R2, R4, R8: +-14.8 ... +-118.4 um; +-16 presses is the viewer's default); auto depth chosen leaving one scroll out.

    (box) INK9UM_DATA=/workspace/de/data INK9UM_RUNS=/workspace/de/runs INK9UM_LAYOUT=all1 \\
        python label_detail.py A /workspace/de/results/label_detail_A.json
"""
import json
import sys
import time

import numpy as np
from scipy import ndimage

from ink9um_train import approach_d as AD
from ink9um_train import depth_score as DSC
from ink9um_train import depth_search as DS

BINS_MM = [0.0, 0.1, 0.25, 0.5, np.inf]
BIN_NAMES = ["<=0.1", "0.1-0.25", "0.25-0.5", ">0.5"]


def main(a: str, out: str) -> None:
    thr = DS.APPROACHES[a]["thr"]
    rec = json.loads((DS.ROOT / "results" / "depth_score.json").read_text())
    ra = rec["approaches"][a]
    scroll_of = {i: s for s, ids in AD.SCROLLS.items() for i in ids}
    o = f"{thr['orange']:.3f}"
    readings = {"depth 0": "depth s+000.0", "auto +-2 presses": f"rule t{o} R1", "auto +-4 presses": f"rule t{o} R2",
                "auto +-8 presses": f"rule t{o} R4", "auto +-16 presses (viewer default)": f"rule t{o} R8",
                "auto, chosen leaving one scroll out": None}
    res: dict = {}
    t0 = time.time()
    for it in DSC.box_items(DS.items()):
        iid = it["id"]
        keys = {n: (k or ra["loso"]["rule"][scroll_of[iid]]["key"]) for n, k in readings.items()}
        acc = {n: {"green": np.zeros(6), "orange": np.zeros(6), "red": np.zeros(4)} for n in readings}
        ink_px = noink_px = 0
        for p in it["parts"]:
            ink, sc, valid, pitch = p["ink"], p["scored"], p["valid"], p["pitch_um"]
            P = np.stack([DSC.prob(p["id"], n, a, False) for n in DSC.NAMES])
            sm = np.stack([DSC.smooth(m, valid, pitch, DSC.SMOOTH_MM) for m in P])
            d_ink = (ndimage.distance_transform_edt(~ink) * pitch / 1000)[sc]
            d_noink = (ndimage.distance_transform_edt(ink) * pitch / 1000)[sc]
            y = ink[sc]
            ink_px += int(y.sum())
            noink_px += int((~y).sum())
            for n, k in keys.items():
                if k.startswith("depth"):
                    m = P[DSC.NAMES.index(k.split(" ")[1])]
                else:
                    t, R = float(k.split(" ")[1][1:]), int(k.split(" ")[2][1:])
                    m = DSC.at_depth(P, DSC.rule_depth(sm, R, t))
                si, sn = AD._rule_scores(m, valid, pitch)
                a_, b_ = si[sc], sn[sc]
                for tier in ("green", "orange"):
                    mk = a_ >= thr[tier]
                    acc[n][tier] += [int((mk & y).sum()), int((mk & ~y).sum()),
                                     *np.histogram(d_ink[mk & ~y], BINS_MM)[0]]
                mk = b_ <= thr["red"]
                w = mk & y
                acc[n]["red"] += [int((mk & ~y).sum()), int(w.sum()), int((w & (d_noink <= 0.1)).sum()),
                                  int((w & (d_noink > 0.1)).sum())]
            del P, sm
        px_mm2 = (it["pitch_um"] / 1000) ** 2
        res[iid] = {"scroll": scroll_of[iid], "pitch_um": it["pitch_um"], "px_mm2": px_mm2,
                    "ink_mm2": ink_px * px_mm2, "noink_mm2": noink_px * px_mm2, "readings": {}}
        for n, k in keys.items():
            d = ra["results"][k][iid]
            g, og, r = acc[n]["green"], acc[n]["orange"], acc[n]["red"]
            lab = {}
            for tier, v in (("green", g), ("orange", og)):
                marked = v[0] + v[1]
                lab[tier] = {"found": v[0] / max(ink_px, 1), "found_mm2": v[0] * px_mm2, "wrong_mm2": v[1] * px_mm2,
                             "wrong_share": v[1] / marked if marked else None,
                             "wrong_mm2_by_distance": dict(zip(BIN_NAMES, (v[2:] * px_mm2).round(4).tolist()))}
            marked = r[0] + r[1]
            lab["red"] = {"found": r[0] / max(noink_px, 1), "found_mm2": r[0] * px_mm2, "wrong_mm2": r[1] * px_mm2,
                          "wrong_share": r[1] / marked if marked else None,
                          "wrong_mm2_stroke_edge": r[2] * px_mm2, "wrong_mm2_stroke_inside": r[3] * px_mm2}
            res[iid]["readings"][n] = {"key": k, "ink_found_fpr0.5": d["tpr@fpr0.5%"], "se": d["se"], "auc": d["auc"],
                                       "ap": d["ap"], "false_ink_by_strokes": d["halo"]["fpr_near"],
                                       "decoy_cut_1pct": d["q0.01"], "labels": lab}
        print(f"[label_detail {time.strftime('%H:%M:%S')}] {iid} ({time.time() - t0:.0f} s)", flush=True)
    json.dump({"approach": a, "thresholds": thr, "readings": readings, "items": res}, open(out, "w"), indent=1,
              default=float)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
