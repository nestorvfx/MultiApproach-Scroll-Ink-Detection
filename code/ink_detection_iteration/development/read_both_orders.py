"""Every fine-tune of iterations 1..k reads a sheet again in both depth orders (forward and depth-reversed), for
iterations that read it forward only (`next --forward-only`): the depth-reversed reading is the control of the delivery
figures (development/delivery_figures.py, the decoy images). Then E of each iteration, its images and latest/.

    python development/read_both_orders.py <sample> --sheet site3s1_QX58 [--upto 5]
    (on Windows: source scripts/env_windows.sh; "$INK_PY" development/read_both_orders.py ...)"""
from __future__ import annotations

import argparse
from pathlib import Path

from ink_iter import approaches, config, iteration
from ink_iter.log import log


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("sample")
    a.add_argument("--sheet", required=True, help="the sheet's short name")
    a.add_argument("--upto", type=int, default=None, help="the last iteration (default: the current one)")
    o = a.parse_args()
    config.use_sample(o.sample)
    st = iteration.load_state(o.sample)
    last = int(st["iteration"]) if o.upto is None else o.upto
    for k in range(1, last + 1):
        for lab in iteration.fine_tuned(st, k):
            rec = iteration.fine_tune_record(st, k, lab)
            iteration._ink9um_predict_all(o.sample, k, Path(rec["checkpoint"]), ap=approaches.approach(lab),
                                          sheets=[o.sheet])
            log(f"{o.sheet}: iteration {k} {lab} read in both depth orders")
        iteration._write_combined(o.sample, k)
        iteration.compose(o.sample, k)
        iteration.write_report(o.sample, k)
    if last == int(st["iteration"]):
        iteration.refresh_latest(o.sample, last)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
