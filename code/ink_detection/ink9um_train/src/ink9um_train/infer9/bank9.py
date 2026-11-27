"""The prediction bank of the official 9 um architecture (the official ink_9um checkpoints and our r1), run in
.venv-official with the official inference code's own pieces (ScrollPrize/villa, vesuvius.ink_detection.inference):
the model and its preprocessing rebuilt from each checkpoint (`configure_model`), the layer selection
(`select_layer_indices` semantics), per-patch normalisation (`normalize_flat_patch`), the patch schedule (`iter_blocks`),
the floored Hann blend (`compute_importance_map_2d`), sigmoid + restore (`logits_to_probabilities`), mirror flips
(`flip_spatial` / `unflip_spatial_output_for_patch_axes`), the mask-weighted overlap-add and the truncation to uint8.

What differs from calling the official command once per variant: every checkpoint is loaded once, and each batch of
patches (one depth window, one reading direction) goes through all checkpoints while it is on the GPU. Each variant
is one pass without mirror flips (the official default); the full grid's forward pass at offset 0 also runs the four
mirror flips, each kept on its own. `ink-consensus verify9` checks the result against the official command.

    python bank9.py job.json

job.json: {"renders": [{"id", "dir", "surface_layer", "out"}], "models": [{"id", "path", "grid"}],
           "offsets": [...], "flips": [...], "overlap": 0.5, "batch_size": 32, "workers": 16}
Output per render and model: <out>/<model id>.npz, one uint8 array per variant (cfg.variant_names).
Standalone: imports nothing from ink_consensus (it runs in the official environment).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

FLIP_AXES = {"none": (), "y": (1,), "x": (2,), "yx": (1, 2)}      # ZYX axes, as the official mirror TTA


def variant_names(grid: str, offsets: list[int], flips: list[str]) -> list[str]:
    offs = offsets if grid == "full" else [0]
    names = [f"{d}{o:+d}" for d in ("f", "r") for o in offs]
    if grid == "full":
        names += [f"f+0_{fl}" for fl in flips]
    return names


def load_models(specs: list[dict], device):
    import torch

    from vesuvius.ink_detection.inference.infer import configure_model

    out = []
    for m in specs:
        cm = configure_model(argparse.Namespace(checkpoint=Path(m["path"]), amp_dtype="auto"))
        model = cm.model.to(device).eval()
        out.append({**m, "model": model, "patch": cm.patch_size, "depth": cm.input_depth, "pre": cm.preprocessing,
                    "amp": cm.amp_dtype})
    for k in ("patch", "depth", "pre"):
        if len({o[k] for o in out}) != 1:
            raise ValueError(f"checkpoints disagree on {k}: {[(o['id'], o[k]) for o in out]}")
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True        # fixed patch shapes: let cuDNN pick the fastest kernels
    return out


class Patches:
    """(normalised C,Z,Y,X patch, [y0, x0, valid_h, valid_w, nonempty]) of an in-memory render, as the official
    FlatBlockDataset makes them (zero padding at the edges, occupancy measured on the raw patch)."""

    def __init__(self, vol: np.ndarray, layers: np.ndarray, blocks, patch: int, pre: str):
        self.vol, self.layers, self.blocks, self.patch, self.pre = vol, layers, blocks, patch, pre

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, i):
        import torch

        from vesuvius.ink_detection.inference.infer import normalize_flat_patch

        b = self.blocks[i]
        p = self.patch
        raw = self.vol[self.layers, b.y0:b.y0 + b.valid_h, b.x0:b.x0 + b.valid_w]
        dtype = np.float32 if self.pre == "tifxyz_robust" else np.uint8
        zyx = np.zeros((len(self.layers), p, p), dtype=dtype)
        zyx[:, :b.valid_h, :b.valid_w] = raw
        nonempty = int(raw.any())
        zyx = normalize_flat_patch(zyx, self.pre)
        return torch.from_numpy(np.ascontiguousarray(zyx))[None], torch.tensor(
            [b.y0, b.x0, b.valid_h, b.valid_w, nonempty], dtype=torch.int64)


def run_render(r: dict, models: list[dict], offsets: list[int], flips: list[str], overlap: float, batch: int,
               workers: int, device) -> dict:
    import torch
    import zarr
    from PIL import Image
    from torch.utils.data import DataLoader

    from vesuvius.ink_detection.inference.infer import (compute_importance_map_2d, iter_blocks,
                                                        logits_to_probabilities, resolve_patch_stride,
                                                        unflip_spatial_output_for_patch_axes)
    from vesuvius.ink_detection.inference.inference_runtime import flip_spatial

    t0 = time.time()
    rd = Path(r["dir"])
    vol = np.asarray(zarr.open_array(str(rd / "surface.zarr"), mode="r")[:])
    L, H, W = vol.shape
    Image.MAX_IMAGE_PIXELS = None
    mask = np.asarray(Image.open(rd / "valid.tif")) > 0
    patch, depth, pre = models[0]["patch"], models[0]["depth"], models[0]["pre"]
    stride = resolve_patch_stride(patch_size=patch, overlap=overlap, explicit_stride=None)
    blocks = iter_blocks((H, W), patch, stride, mask, (1, 1))
    hann = compute_importance_map_2d(patch_size=(patch, patch), mode="hann").to(device)
    maskt = torch.from_numpy(mask.astype(np.float32)).to(device)
    K = int(r["surface_layer"])
    wanted = {m["id"]: set(variant_names(m["grid"], offsets, flips)) for m in models}
    maps = {m["id"]: {} for m in models}
    passes = [(d, o) for d in ("f", "r") for o in offsets]
    stats = {"blocks": len(blocks), "passes": 0, "patch_forwards": 0}
    for d, o in passes:
        users = [m for m in models if f"{d}{o:+d}" in wanted[m["id"]]]
        if not users:
            continue
        lo, hi = K - depth // 2 + o, K - depth // 2 + o + depth
        if lo < 0 or hi > L:
            raise ValueError(f"{r['id']}: window {lo}:{hi} outside the render's {L} layers (offset {o})")
        layers = np.arange(lo, hi)
        if d == "r":
            layers = layers[::-1].copy()
        loader = DataLoader(Patches(vol, layers, blocks, patch, pre), batch_size=batch, shuffle=False,
                            num_workers=workers, pin_memory=True, persistent_workers=False,
                            prefetch_factor=4 if workers else None, multiprocessing_context="fork" if workers else None)
        wsum = torch.zeros((H, W), device=device)
        # every variant is one pass without mirror flips (the official default); the full grid's forward pass at
        # offset 0 also keeps each flip on its own (f+0_<flip>; f+0 = the unflipped one)
        fls_of = {m["id"]: (list(flips) if d == "f" and o == 0 and f"f+0_{flips[0]}" in wanted[m["id"]] else ["none"])
                  for m in users}
        key_of = {m["id"]: ([f"f+0_{fl}" for fl in fls_of[m["id"]]] if len(fls_of[m["id"]]) > 1 else [f"{d}{o:+d}"])
                  for m in users}
        acc = {(m["id"], k): torch.zeros((H, W), device=device) for m in users for k in key_of[m["id"]]}
        with torch.inference_mode():
            for x, meta in loader:
                keep = meta[:, 4] > 0
                if not bool(keep.any()):
                    continue
                x = x[keep].to(device, non_blocking=True)
                meta = meta[keep].numpy()
                B = x.shape[0]
                wts = []
                for y0, x0, vh, vw, _ in meta:
                    wt = hann[:vh, :vw] * maskt[y0:y0 + vh, x0:x0 + vw]
                    wsum[y0:y0 + vh, x0:x0 + vw] += wt
                    wts.append(wt)
                for m in users:
                    for fl, k in zip(fls_of[m["id"]], key_of[m["id"]]):
                        with torch.autocast("cuda", dtype=m["amp"]):  # as the official loop (None = default dtype)
                            prob = logits_to_probabilities(m["model"](flip_spatial(x, FLIP_AXES[fl])),
                                                           image_hw=(patch, patch)).float()
                        t = unflip_spatial_output_for_patch_axes(prob, FLIP_AXES[fl])[:, 0]
                        a = acc[(m["id"], k)]
                        for j, (y0, x0, vh, vw, _) in enumerate(meta):
                            a[y0:y0 + vh, x0:x0 + vw] += t[j, :vh, :vw] * wts[j]
                    stats["patch_forwards"] += B * len(fls_of[m["id"]])
        stats["passes"] += 1

        def to_u8(a):
            p = torch.where(wsum > 1e-6, a / wsum.clamp_min(1e-6), torch.zeros_like(a)).clamp_(0, 1) * 255
            return p.to(torch.uint8).cpu().numpy()          # truncation, as the official TIFF writer

        for (mid, k), a in acc.items():
            maps[mid][k] = to_u8(a)
        for m in users:
            if "f+0_none" in maps[m["id"]] and "f+0" not in maps[m["id"]]:
                maps[m["id"]]["f+0"] = maps[m["id"]]["f+0_none"]
        del acc, wsum
        torch.cuda.empty_cache()
    out = Path(r["out"])
    out.mkdir(parents=True, exist_ok=True)
    for mid, mm in maps.items():
        missing = wanted[mid] - set(mm)
        if missing:
            raise RuntimeError(f"{r['id']} {mid}: variants not produced: {sorted(missing)}")
        np.savez_compressed(out / f"{mid}.npz", **{k: mm[k] for k in sorted(wanted[mid])})
    stats["seconds"] = round(time.time() - t0, 1)
    return stats


def main(argv=None) -> int:
    import torch

    job = json.loads(Path((argv or sys.argv[1:])[0]).read_text())
    device = torch.device("cuda")
    models = load_models(job["models"], device)
    print(f"[bank9] {len(models)} checkpoints loaded", flush=True)
    for r in job["renders"]:
        s = run_render(r, models, job["offsets"], job["flips"], job.get("overlap", 0.5), job.get("batch_size", 32),
                       job.get("workers", 16), device)
        print(f"[bank9] {r['id']}: {json.dumps(s)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
