"""Every training sheet's labels for an experiment, by the iteration's TTA rule (iteration._compile_tta: the drawings
+ the TTA automatic labels of iteration `--tta-from`, ink >= `--ink-views` of the 80 views, no ink from the >= `--red-panels`
pool up to `--ratio` x the ink per sheet, the shortfall borrowed across sheets), with some sheets' drawings replaced
(`--marks <sheet short>=<png>`, e.g. an experiment's <short>__marks.png), into <out>/<sheet>/ (labels.npz for
development/lr_experiment.py --labels dir; <short>__labels_used.png, __labels.json, __labels_drawn.png). Nothing in
latest/ or the iterations changes.

2026-10-26: "use exact labels that were used to train iteration one ... all ink that was used for iteration
one, plus its reversal as no ink, and then filling up the rest with no ink"; site1s2's drawing = the iteration-1
drawing + the marks drawn on the iteration-1 grid. With `lr_experiment.py --decoy-negatives` the reversal adds 1 x the
ink as no ink, so `--ratio 2` keeps the total at the usual 3 x.

usage: python development/tta_labels_set.py <sample> --out <dir> [--marks S=PNG ...] [--ratio 3] [--tta-from 0]
       [--ink-views 2] [--red-panels 4] [--auto-sheets S1,S2] [--no-auto-ink S1]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ink_iter import archive, config, iteration, labels
from ink_iter.ink9um_finetune import DRAWN
from ink_iter.log import log


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("sample"); a.add_argument("--out", required=True)
    a.add_argument("--marks", action="append", default=[], help="<sheet short>=<drawing png> instead of its drawing")
    a.add_argument("--ratio", type=float, default=None, help="no ink up to this x the ink (default config labels)")
    a.add_argument("--tta-from", type=int, default=0); a.add_argument("--ink-views", type=int, default=2)
    a.add_argument("--red-panels", type=int, default=4)
    a.add_argument("--auto-sheets", default=None, help="only these sheets (short names, comma list): the TTA labels "
                   "there; the others their drawings alone (none: left out)")
    a.add_argument("--no-auto-ink", default=None, help="on these sheets no TTA ink: the drawn ink, the drawn no ink "
                   "and the TTA no ink only")
    o = a.parse_args()
    config.use_sample(o.sample)
    st = iteration.load_state(o.sample)
    sc = archive.load(o.sample)
    cl = config.section("labels")
    marks = {}
    for x in o.marks:
        short, png = x.split("=", 1)
        s = sc.sheet(short)
        marks[s.name] = labels.read_marks(Path(png), iteration._valid(o.sample, s).shape, cl)
        log(f"{s.short}: its drawing replaced by {png}")
    tta = {"from": o.tta_from, "ink_views": o.ink_views, "red_panels": o.red_panels, "borrow": True,
           **({"ratio": o.ratio} if o.ratio else {})}
    out = Path(o.out)
    pri = {}
    names = lambda v: {sc.sheet(x.strip()).name for x in v.split(",") if x.strip()} if v else None
    comp = iteration._compile_tta(o.sample, st, sc, lambda sh: out / sh.name, True, pri, None, tta, marks=marks,
                                  only=names(o.auto_sheets), no_auto_ink=names(o.no_auto_ink))
    for n, (lab, sup, stats) in comp.items():
        np.savez_compressed(out / n / "labels.npz", ink=lab, supervision=sup,
                            priority=pri.get(n, np.zeros(lab.shape, np.float32)))
        log(f"{sc.sheet(n).short}: {iteration.describe(stats)}")
    made_by(Path(o.out))
    return 0


def made_by(out: Path) -> None:
    """<out>/made_by.json: this command line and the label rules in force (an experiment's README quotes it)."""
    import sys
    import time
    rec = {"command": "python " + " ".join(f'"{x}"' if " " in x else x for x in [Path(sys.argv[0]).as_posix()] + sys.argv[1:]),
           "when": time.strftime("%Y-%m-%d %H:%M"), "labels_priority": "drawn (the drawn marks win over automatic labels)",
           "no_ink_ratio": config.section("labels")["no_ink_ratio"], "tta": config.section("tta").get("labels")}
    out.mkdir(parents=True, exist_ok=True)
    (out / "made_by.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
