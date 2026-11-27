"""Stage `export`: a pretraining checkpoint -> an official ink checkpoint that fine-tuning starts from.

The official trainer loads model weights strictly (vesuvius.ink_detection.models.checkpoint.load_model_state), so the
export is a complete state of the official model built from A's training config: every pretrained weight of the
depth-fusion stem, the encoder and the decoder, and a FRESHLY INITIALISED ink head (`network.task_heads.ink`, 32 -> 1;
pretraining's 32 -> 17 reconstruction head is dropped). The payload also carries the official canonical config (the
inference path reads it) and step = -1: with `weights_only: true` the official trainer starts at step 0, and
ink9um_train's resume logic (which skips `step + 1` sampler batches) skips none.
"""
from __future__ import annotations

import json
from pathlib import Path

HEAD = "network.task_heads.ink."


def export(pretrain_ckpt, out_path, reference_config=None, seed: int = 0) -> dict:
    import torch

    from . import mae
    from .volumes import ROOT

    ref = reference_config or ROOT / "configs" / "reference" / "all1-w256_train_config.json"
    torch.manual_seed(seed)
    model, tc = mae.build_ink_model(ref)                       # the official model, its own initialisation
    sd = model.state_dict()
    ck = torch.load(pretrain_ckpt, map_location="cpu", weights_only=False)
    pre = ck["model"]
    copied, skipped = 0, []
    for k, t in pre.items():
        if k.startswith(HEAD):
            skipped.append(k)
            continue
        if k not in sd or sd[k].shape != t.shape:
            raise ValueError(f"pretrained weight {k} {tuple(t.shape)} does not fit the official model")
        sd[k] = t
        copied += 1
    missing = [k for k in sd if not k.startswith(HEAD) and k not in pre]
    if missing:
        raise ValueError(f"the pretrained state lacks {len(missing)} weights of the official model, e.g. {missing[:3]}")
    fresh = mae.build_ink_model(ref)[0]
    fresh.load_state_dict(sd)                                  # strict: the official trainer will accept it
    payload = {"model": sd, "config": tc.to_mapping() if hasattr(tc, "to_mapping") else None, "step": -1,
               "pretrain": {"source": str(pretrain_ckpt), "pretrain_step": int(ck.get("step", -1)) + 1,
                            "copied_tensors": copied, "fresh_head": [k for k in sd if k.startswith(HEAD)],
                            "dropped_head": skipped, "format": ck.get("format")}}
    torch.save(payload, out_path)
    return payload["pretrain"]


def main_info(path) -> str:
    import torch

    ck = torch.load(path, map_location="cpu", weights_only=False)
    return json.dumps(ck.get("pretrain", {}), indent=1)
