"""`ink9um prod d1-lean`: approach D1's lean evaluation (2026-11-12: is D1 still improving, on the validation
data, the automatic labels and, optionally, TTA). Only D1 is run; A-E are read from their recorded numbers.

Before it: `INK9UM_ARCH=r3d50 INK9UM_SENTINEL_STEPS=25000,15000,... ink9um prod sentinel --name r3d-geom --runs
all1-r3d50-geom` has inferred D1's checkpoints on the sentinel's eight items and scored them with the 4-pass. Here,
from those cached maps only (no inference), per checkpoint:

1. the sentinel's scores: ink found at FPR 0.5 % (8-item mean, block-bootstrap SE), AUC / AP and false ink next to
   strokes, beside D's recorded score at the same step (experiments/all1_r3d50/README.md);
2. the automatic labels at fixed thresholds, approach_d's rules (green: the probability smoothed 0.05 mm >= t; red: the
   maximum within +-0.27 mm <= t). They are scored at A's thresholds (green 0.75, red 0.28) and D's (green 0.75, red
   0.26). For each: found (the share of the class marked) and wrong (the share of the marks that are the other class),
   pooled over the eight items and as the item mean. Real errors are ink marks farther than 0.1 mm from any labelled
   ink;
3. TTA from the same maps: each single view of the 4-pass (forward and depth-reversed) against the 4-pass, ink found at
   FPR 0.5 % (the readings screen's point estimate).

Output: runs/d1_lean/<name>/ (d1_lean.json, d1_lean.md).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ink9um_train import paths

RUN, NAME = "all1-r3d50-geom", "r3d-geom"
D_RECORDED = {5000: 0.311, 10000: 0.280, 15000: 0.271, 20000: 0.295, 25000: 0.302, 30000: 0.263, 35000: 0.284,
              40000: 0.297}                     # D's sentinel per checkpoint, 4-pass (experiments/all1_r3d50/README.md)
THRESHOLDS = {"A": {"green": 0.75, "red": 0.28}, "D": {"green": 0.75, "red": 0.26}}


def _step(cid: str) -> int:
    return int(cid.rsplit("ckpt_", 1)[1])


def _item_mean(rows: list[dict], key: str) -> float | None:
    v = [r[key] for r in rows if r.get(key) is not None]
    return round(float(np.mean(v)), 4) if v else None


def run(name: str = NAME, run_name: str = RUN) -> Path:
    from ink9um_train import approach_d as AD
    from ink9um_train import readings as RD
    from ink9um_train import sentinel as SN

    t0 = time.time()
    out = paths.runs("d1_lean", name)
    out.mkdir(parents=True, exist_ok=True)
    sen = json.loads(paths.runs("sentinel", name, "sentinel.json").read_text())
    maps = paths.runs("sentinel", name, "maps")
    roots = [maps]
    raw = SN.items()
    its = [SN.Item(it) for it in raw]
    ids = [it.id for it in its]
    SN._CTX.update(its={it.id: it for it in its}, maps_root=maps)
    cks = sorted((c for c in sen["results"] if c.startswith(f"{run_name}.ckpt_")), key=_step)
    rows: dict[str, dict] = {}
    for c in cks:                                                  # 1. the sentinel's own scores
        res = sen["results"][c]
        rows[c] = {"step": _step(c), "ink_found_fpr0.5": sen["means"][c]["all"],
                   "d_recorded": D_RECORDED.get(_step(c)),
                   "auc": round(float(np.mean([res[i]["auc"] for i in ids])), 4),
                   "ap": round(float(np.mean([res[i]["ap"] for i in ids])), 4),
                   "false_ink_by_strokes": round(float(np.mean([res[i]["halo"]["fpr_near"] for i in ids])), 5),
                   "per_item": {i: round(res[i]["tpr@fpr0.5%"], 4) for i in ids}}
    arrays = AD._part_arrays(raw)                                  # 2. the automatic labels
    for c in cks:
        sw = AD._sweeps(roots, c, AD.POLICY, arrays)
        lab = {}
        for who, thr in THRESHOLDS.items():
            for tier, side in (("green", "ink"), ("red", "noink")):
                per = [AD._at(sw, side, thr[tier], [i]) for i in ids]
                lab[f"{tier}@{who} {thr[tier]}"] = {"pooled": AD._at(sw, side, thr[tier], ids),
                                                    "item_mean_found": _item_mean(per, "found"),
                                                    "item_mean_wrong": _item_mean(per, "wrong")}
        rows[c]["labels"] = lab
    n = max(1, paths.cpu_budget() // 2)                            # 3. TTA: single views against the 4-pass
    tasks = [(c, roots, v, iid) for c in cks for v in AD.POLICY for iid in ids]
    for key, val in RD._pool(RD._rank_task, tasks, n, "ranks"):
        RD._RANKS[key] = val
    screen = dict(RD._pool(RD._fast_task, [((c, v), [c], [v], ids) for c in cks for v in AD.POLICY]
                           + [((c, "4-pass"), [c], AD.POLICY, ids) for c in cks], n, "tta"))
    for c in cks:
        rows[c]["tta_ink_found"] = {v: round(screen[(c, v)], 4) for v in AD.POLICY + ["4-pass"]}
    rec = {"name": name, "run": run_name, "items": ids, "checkpoints": cks, "rows": rows,
           "thresholds": THRESHOLDS, "seconds": round(time.time() - t0),
           "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / "d1_lean.json").write_text(json.dumps(rec, indent=1, default=float))
    _report(out, rec)
    return out / "d1_lean.md"


def _f(x, fmt=".3f"):
    return "–" if x is None else format(x, fmt)


def _report(out: Path, rec: dict) -> None:
    L = [f"# D1 lean evaluation ({rec['written']})", "",
         "Sentinel, 8 items, 4-pass; ink found at FPR 0.5 % (mean ± block-bootstrap SE) beside D's recorded score at "
         "the same step; automatic labels pooled over the items (found / wrong).", "",
         "| Checkpoint | Ink found | D, same step | AUC / AP | False ink by strokes | Green @0.75: found / wrong "
         "(real) | Red @0.28 (A): found / wrong | Red @0.26 (D): found / wrong |",
         "|---|---|---|---|---|---|---|---|"]
    for c, r in rec["rows"].items():
        m, lab = r["ink_found_fpr0.5"], r["labels"]
        g, ra, rd = lab["green@A 0.75"]["pooled"], lab["red@A 0.28"]["pooled"], lab["red@D 0.26"]["pooled"]
        L.append(f"| {r['step'] // 1000}k | {m['mean']:.3f} ± {m['se']:.3f} | {_f(r['d_recorded'])} | "
                 f"{r['auc']:.3f} / {r['ap']:.3f} | {100 * r['false_ink_by_strokes']:.2f} % | "
                 f"{100 * g['found']:.1f} % / {100 * g['wrong']:.2f} % ({100 * g['real_errors']:.2f} %) | "
                 f"{100 * ra['found']:.1f} % / {100 * ra['wrong']:.2f} % | {100 * rd['found']:.1f} % / "
                 f"{100 * rd['wrong']:.2f} % |")
    L += ["", "TTA (ink found at FPR 0.5 %, point estimate): each single view against the 4-pass.", "",
          "| Checkpoint | " + " | ".join(next(iter(rec["rows"].values()))["tta_ink_found"]) + " |",
          "|---|" + "---|" * len(next(iter(rec["rows"].values()))["tta_ink_found"])]
    for c, r in rec["rows"].items():
        L.append(f"| {r['step'] // 1000}k | " + " | ".join(f"{v:.3f}" for v in r["tta_ink_found"].values()) + " |")
    L += ["", "Per item, ink found at FPR 0.5 %:", "", "| Checkpoint | " + " | ".join(rec["items"]) + " |",
          "|---|" + "---|" * len(rec["items"])]
    for c, r in rec["rows"].items():
        L.append(f"| {r['step'] // 1000}k | " + " | ".join(f"{r['per_item'][i]:.3f}" for i in rec["items"]) + " |")
    (out / "d1_lean.md").write_text("\n".join(L) + "\n")
