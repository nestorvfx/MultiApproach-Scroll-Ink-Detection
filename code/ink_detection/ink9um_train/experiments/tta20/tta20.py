"""tta20: the four approaches A-D read through the same 20 test-time views on the eight sentinel items, each view
alone, their mean and their F (agreement of the views' automatic labels), scored with A-D's own metrics (2026-10-24:
"for all approaches A, B, C, D ... the bunch of TTA averaging plus auto-labeling ... how well it performs, plus
the false positives ... within fringe ... same 20 TTAs ... on the test data"; forward reading only: "no need
to run 2 directions").

  data      depth_search's restored items (its stored data + meta): each part's own sentinel render
            (the "official" reading), scored on its render box as depth_score scores it
  views     VIEWS (ink_detection_iteration ink9um_infer.py), forward only
  readings  per approach: each view alone; the production reading (its own views, the mean of their probabilities);
            the mean of the 20; F of the 20 at k = 1 / 5 / 10 / 15 / 20 agreeing views (labels only)
  detection ink found at FPR 0.5 % per item with the 1 mm block bootstrap (sentinel.evaluate; the draws fixed per item,
            so differences are paired), AUC / AP, false ink next to strokes; the mean over the 8 items
  labels    the approach's rules (approaches.certain_tiers: smoothed 0.05 mm >= green / orange; maximum within
            +-0.27 mm <= red) at its own thresholds; green / orange wrong marks by distance to the nearest labelled ink
            (<= 0.1 mm fringe, 0.1-0.25, 0.25-0.5, > 0.5 mm), red wrong marks at a stroke's edge (<= 0.1 mm) or inside;
            for the mean of the 20 also its own thresholds at the production reading's purity (C's label-study rule:
            green / orange real errors per group no larger a share; red at least as pure on every item), on all items
            and leaving one scroll out
  output    $DS_ROOT/tta20/<approach>/: maps/, scores.json (copied locally per approach)
usage (box): DS_ROOT=/workspace/de INK9UM_DATA=/workspace/de/data INK9UM_RUNS=/workspace/de/runs INK9UM_LAYOUT=all1 \\
       python tta20.py infer A        python tta20.py score A
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

from ink9um_train import approach_d as AD
from ink9um_train import depth_score as DSC
from ink9um_train import depth_search as DS
from ink9um_train import sentinel as SN

VIEWS = ["base", "rot90", "rot180", "rot270", "flipx", "flipy", "transpose", "transverse",
         "xy0.8", "xy0.9", "xy1.15", "xy1.3", "rs1.25_0.8", "rs0.85_1", "rs1.15_1",
         "dz-2", "dz-1", "dz1", "dz2", "blur0.8"]
KS = (1, 5, 10, 15, 20)
BINS_MM = [0.0, 0.1, 0.25, 0.5, np.inf]
BIN_NAMES = ["<=0.1", "0.1-0.25", "0.25-0.5", ">0.5"]
OUT = DS.ROOT / "tta20"


def log(m):
    print(f"[tta20 {time.strftime('%H:%M:%S')}] {m}", flush=True)


def parts():
    return DS.parts_of(DS.items())


def _valid_png(rd: Path) -> None:
    """The engine reads valid.png; the sentinel's renders keep valid.tif: the same mask written as PNG beside it."""
    if not (rd / "valid.png").exists():
        import tifffile
        from PIL import Image
        Image.fromarray(((tifffile.imread(rd / "valid.tif") > 0) * 255).astype(np.uint8)).save(rd / "valid.png")


def infer(a: str) -> None:
    ap = DS.APPROACHES[a]
    for p in parts():
        _valid_png(Path(p["dir"]))
    renders = [{"id": p["id"], "dir": str(p["dir"]), "out": str(OUT / a / "maps" / p["id"]),
                "surface_layer": int(json.loads((Path(p["dir"]) / "render.json").read_text())["surface_layer"])}
               for p in parts()]
    model = {"id": a, "path": str(DS.MODELS / ap["file"]), "views": VIEWS, "directions": ["f"], "stored": True,
             **({"arch": ap["arch"]} if "arch" in ap else {})}
    jf = OUT / a / "job.json"
    jf.parent.mkdir(parents=True, exist_ok=True)
    jf.write_text(json.dumps({"models": [model], "renders": renders, "batch_size": 64, "compress": 1}, indent=1))
    t0 = time.time()
    subprocess.run([str(DS.INFER_PY), str(DS.INFER), str(jf)], check=True)
    log(f"{a}: 20 views on {len(renders)} parts in {time.time() - t0:.0f} s")


def _maps(a, pid, box):
    y0, y1, x0, x1 = box
    with np.load(OUT / a / "maps" / pid / f"{a}.npz") as z:
        return {v: z[v][y0:y1, x0:x1].astype(np.float32) for v in VIEWS}


def _tiers(m, p, thr):
    si, sn = AD._rule_scores(m, p["valid"], p["pitch_um"])
    return si, sn, si >= thr["green"], si >= thr["orange"], sn <= thr["red"]


def score(a: str) -> None:
    t0 = time.time()
    ap = DS.APPROACHES[a]
    thr = ap["thr"]
    its = DSC.box_items(DS.items())
    readings = VIEWS + ["production", "mean20"]
    det = {r: {} for r in readings}
    boots = {r: {} for r in readings}
    sweeps = {r: {} for r in ("production", "mean20")}
    lab = {r: {} for r in readings + [f"F{k}" for k in KS]}
    for it in its:
        item = SN.Item({"id": it["id"], "parts": it["parts"]})
        vec = {r: [] for r in readings}
        acc = {r: None for r in lab}
        sw = {r: None for r in sweeps}
        for p, ix in zip(it["parts"], item.idx):
            M = _maps(a, p["id"], p["box"])
            M["production"] = np.mean([M[v] for v in ap["views"]], 0)
            M["mean20"] = np.mean([M[v] for v in VIEWS], 0)
            for r in readings:
                vec[r].append(M[r].reshape(-1)[ix])
            ink, sc = p["ink"], p["scored"]
            y = ink[sc]
            d_ink = (ndimage.distance_transform_edt(~ink) * p["pitch_um"] / 1000)[sc]
            d_no = (ndimage.distance_transform_edt(ink) * p["pitch_um"] / 1000)[sc]
            gcount = np.zeros(sc.shape, np.uint8)
            rcount = np.zeros(sc.shape, np.uint8)
            for r in readings:
                _, _, g, o, rd = _tiers(M[r], p, thr)
                if r in VIEWS:
                    gcount += g
                    rcount += rd
                acc[r] = DSC._add(acc[r], _count(g[sc], o[sc], rd[sc], y, d_ink, d_no))
            for k in KS:
                g, rd = gcount >= k, (rcount >= k) & (gcount == 0)
                acc[f"F{k}"] = DSC._add(acc[f"F{k}"], _count(g[sc], np.zeros_like(g[sc]), rd[sc], y, d_ink, d_no))
            for r in sweeps:
                sw[r] = DSC._add(sw[r], DSC._label_counts(M[r], p))
        for r in readings:
            t = np.concatenate(vec[r])
            res, b = SN.evaluate(item, t, np.zeros_like(t))
            det[r][it["id"]] = {k: res[k] for k in ("tpr@fpr0.5%", "se", "auc", "ap")} | {"halo": res["halo"]["fpr_near"]}
            boots[r][it["id"]] = b
        for r in lab:
            lab[r][it["id"]] = acc[r]
        for r in sweeps:
            sweeps[r][it["id"]] = sw[r]
        log(f"{a} {it['id']} scored ({time.time() - t0:.0f} s)")
    ids = [it["id"] for it in its]
    summ = {}
    for r in readings:
        m = float(np.mean([det[r][i]["tpr@fpr0.5%"] for i in ids]))
        bm = np.mean([boots[r][i] for i in ids], 0)
        bp = np.mean([boots["production"][i] for i in ids], 0)
        summ[r] = {"ink_found_fpr0.5": round(m, 4), "se": round(float(np.std(bm)), 4),
                   "minus_production": round(m - float(np.mean([det["production"][i]["tpr@fpr0.5%"] for i in ids])), 4),
                   "minus_production_se": round(float(np.std(bm - bp)), 4),
                   "auc": round(float(np.mean([det[r][i]["auc"] for i in ids])), 4),
                   "ap": round(float(np.mean([det[r][i]["ap"] for i in ids])), 4),
                   "false_ink_by_strokes": round(float(np.mean([det[r][i]["halo"] for i in ids])), 5)}
    labels = {r: _label_table(lab[r], its) for r in lab}
    recal = _recalibrate(sweeps, thr)
    rec = {"approach": a, "views": VIEWS, "thresholds": thr, "production_views": ap["views"], "items": ids,
           "detection": summ, "detection_per_item": det, "labels": labels, "mean20_recalibrated": recal,
           "seconds": round(time.time() - t0)}
    (OUT / a / "scores.json").write_text(json.dumps(rec, indent=1, default=float))
    log(f"SCORED {a} in {time.time() - t0:.0f} s")


def _count(g, o, r, y, d_ink, d_no):
    out = {"ink_px": int(y.sum()), "noink_px": int((~y).sum())}
    for name, mk in (("green", g), ("orange", o)):
        w = mk & ~y
        out[name] = np.array([int((mk & y).sum()), int(w.sum()), *np.histogram(d_ink[w], BINS_MM)[0]], np.int64)
    w = r & y
    out["red"] = np.array([int((r & ~y).sum()), int(w.sum()), int((w & (d_no <= 0.1)).sum()),
                           int((w & (d_no > 0.1)).sum())], np.int64)
    return out


def _label_table(acc_by_item: dict, its) -> dict:
    groups = {**AD.GROUPS, "all 8 items": [i for ids in AD.GROUPS.values() for i in ids]}
    px = {it["id"]: (it["pitch_um"] / 1000) ** 2 for it in its}
    out = {}
    for g, ids in groups.items():
        row = {}
        for tier in ("green", "orange", "red"):
            v = sum(acc_by_item[i][tier] * px[i] for i in ids)
            cls = sum(acc_by_item[i]["ink_px" if tier != "red" else "noink_px"] * px[i] for i in ids)
            marked = v[0] + v[1]
            r = {"found_share": round(v[0] / cls, 4) if cls else None, "marked_mm2": round(marked, 3),
                 "wrong_mm2": round(v[1], 3), "wrong_share": round(v[1] / marked, 5) if marked else None}
            if tier != "red":
                r["wrong_mm2_by_distance"] = dict(zip(BIN_NAMES, [round(x, 4) for x in v[2:]]))
                r["real_errors_share"] = round(float(v[3:].sum()) / marked, 5) if marked else None
            else:
                r["wrong_mm2_stroke_edge"], r["wrong_mm2_stroke_inside"] = round(v[2], 4), round(v[3], 4)
            row[tier] = r
        out[g] = row
    return out


def _recalibrate(sweeps: dict, own: dict) -> dict:
    """The mean of the 20 at its own thresholds: C's rule against the production reading at the approach's own
    thresholds, on all items and leaving one scroll out."""
    swM, swP = sweeps["mean20"], sweeps["production"]
    a_thr = {k: own[k] for k in ("green", "orange", "red")}
    out = {}
    for held, held_ids in [("none", [])] + list(AD.SCROLLS.items()):
        groups = {g: [i for i in ids if i not in held_ids] for g, ids in AD.GROUPS.items()}
        groups = {g: ids for g, ids in groups.items() if ids}
        thr = _choose(swM, swP, groups, a_thr)
        ev = held_ids or [i for ids in AD.GROUPS.values() for i in ids]
        out[held] = {"thresholds": thr,
                     "mean20": {t: AD._at(swM, "ink" if t != "red" else "noink", thr[t], ev) for t in thr if thr[t] is not None},
                     "production": {t: AD._at(swP, "ink" if t != "red" else "noink", a_thr[t], ev) for t in a_thr}}
    return out


def _choose(swD, swRef, ids_by_group, ref_thr):
    out = {}
    for tier, side in (("green", "ink"), ("orange", "ink")):
        ok = [float(t) for t in AD.GRID["ink"]
              if all(((AD._at(swD, side, t, ids)["real_errors"] or 0) <= (AD._at(swRef, side, ref_thr[tier], ids)["real_errors"] or 0))
                     for ids in ids_by_group.values())]
        out[tier] = min(ok) if ok else None
    items = [i for ids in ids_by_group.values() for i in ids]
    ok = [float(t) for t in AD.GRID["noink"]
          if all((AD._at(swD, "noink", t, [i])["wrong"] or 0) <= (AD._at(swRef, "noink", ref_thr["red"], [i])["wrong"] or 0)
                 for i in items)]
    out["red"] = max(ok) if ok else None
    return out


if __name__ == "__main__":
    {"infer": infer, "score": score}[sys.argv[1]](sys.argv[2])
