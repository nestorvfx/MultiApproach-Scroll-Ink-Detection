"""Every fine-tune of a sample's iterations exported as weights only, for delivery: the run's checkpoint
(run/ckpt_<step>.pth: the weights, their weight average, the optimiser state) saved as {config, step, model = its
weight average}, the same layout as the stored models (data/models/), beside it as run/ckpt_<step>_weights.pth. The
official loader (and ink9um_infer.py) reads a checkpoint's "ema_model" when present, else "model", so both files give
the same model; checked tensor by tensor.

    python development/export_weights.py <sample>
    (on Windows: source scripts/env_windows.sh; "$INK_PY" development/export_weights.py ...)"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ink_iter import config, iteration
from ink_iter.log import log


def export(ck: Path) -> Path:
    c = torch.load(ck, map_location="cpu", weights_only=False)
    w = {"config": c["config"], "step": c["step"], "model": c.get("ema_model") or c["model"]}
    out = ck.with_name(ck.stem + "_weights.pth")
    torch.save(w, out)
    back = torch.load(out, map_location="cpu", weights_only=False)["model"]
    ref = c.get("ema_model") or c["model"]
    if back.keys() != ref.keys() or any(not torch.equal(back[k], ref[k]) for k in ref):
        raise SystemExit(f"{out}: the exported weights differ from {ck}'s weight average")
    return out


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("sample")
    o = a.parse_args()
    config.use_sample(o.sample)
    st = iteration.load_state(o.sample)
    for k in sorted(st["models"], key=int):
        for lab, r in (st["models"][k].get("fine_tunes") or {}).items():
            out = export(Path(r["checkpoint"]))
            log(f"iteration {k} {lab}: {out.name} ({out.stat().st_size / 1e6:.1f} MB), identical weights")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
