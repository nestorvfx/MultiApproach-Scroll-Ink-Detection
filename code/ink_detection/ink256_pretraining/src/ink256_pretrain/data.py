"""The pretraining loader: random 17 x 256 x 256 crops of the extracted patches, as A's trainer sees them.

Sampling, per crop: a volume (configs/pretrain.json `volume_weights`: "area" = in proportion to its usable crops, so
the extraction budgets set the mix; "equal" = equal shares; or a dict), then a patch of it in proportion to its usable
crops, then one of the patch's crop origins (a 256 x 256 window with >= 85 % sheet (configs/extract.json), store.py) moved by
a random offset inside its 32-px stride cell, then the depth window: 17 of the 21 layers, centred, +-2 (the official
flat_z_window_jitter). The worker returns the crop as uint8 with the official robust-normalisation constants of its
sheet voxels (augment.normalization_constants, bit-identical to the official statistics) and the sheet mask; the GPU
normalises and augments the batch exactly as A's training does (train.py, augment.GpuAugment).
"""
from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .augment import normalization_constants
from .store import LocalArray, read_index


class PatchIndex:
    def __init__(self, roots, volume_weights: str | dict = "equal", min_origins: int = 1):
        self.patches = []                         # (abs path, volume, n_origins)
        for root in roots:
            root = Path(root)
            for vol_dir in sorted(p for p in root.iterdir() if p.is_dir()):
                for row in read_index(vol_dir):
                    if int(row.get("n_origins", 0)) >= min_origins and (vol_dir / row["path"]).exists():
                        self.patches.append((str(vol_dir / row["path"]), row["volume"], int(row["n_origins"])))
        if not self.patches:
            raise FileNotFoundError(f"no extracted patches under {list(map(str, roots))}")
        self.volumes = sorted({p[1] for p in self.patches})
        vw = {v: 1.0 for v in self.volumes}
        if isinstance(volume_weights, dict):
            vw.update({k: float(w) for k, w in volume_weights.items() if k in vw})
        elif volume_weights == "area":
            vw = {v: float(sum(p[2] for p in self.patches if p[1] == v)) for v in self.volumes}
        tot = sum(vw.values())
        self.volume_p = np.array([vw[v] / tot for v in self.volumes])
        self.by_volume = {v: [i for i, p in enumerate(self.patches) if p[1] == v] for v in self.volumes}
        self.patch_p = {v: np.array([self.patches[i][2] for i in ids], np.float64) / sum(self.patches[i][2]
                                                                                       for i in ids)
                        for v, ids in self.by_volume.items()}

    def summary(self) -> dict:
        return {"patches": len(self.patches), "volumes": len(self.volumes),
                "crop_origins": int(sum(p[2] for p in self.patches))}


class CropDataset:
    """Map-style dataset: item i is a deterministic random crop (seed, i)."""

    def __init__(self, index: PatchIndex, length: int, seed: int = 0, window: int = 256, depth: int = 17,
                 jitter: int = 2, stride: int = 32, cache_patches: int = 64):
        self.index = index
        self.length = int(length)
        self.seed = int(seed)
        self.window, self.depth, self.jitter, self.stride = window, depth, jitter, stride
        self.cache_patches = cache_patches
        self._open = OrderedDict()

    def __len__(self) -> int:
        return self.length

    def _patch(self, path: str):
        hit = self._open.get(path)
        if hit is not None:
            self._open.move_to_end(path)
            return hit
        p = Path(path)
        img = LocalArray(p / "image")
        val = LocalArray(p / "valid")
        orig = LocalArray(p / "origins").all().reshape(-1, 2)
        rec = (img, val, orig)
        self._open[path] = rec
        if len(self._open) > self.cache_patches:
            self._open.popitem(last=False)
        return rec

    def __getitem__(self, i: int) -> dict:
        import torch

        rng = np.random.default_rng([self.seed, int(i)])
        ix = self.index
        vol = ix.volumes[int(rng.choice(len(ix.volumes), p=ix.volume_p))]
        ids = ix.by_volume[vol]
        pi = ids[int(rng.choice(len(ids), p=ix.patch_p[vol]))]
        path = ix.patches[pi][0]
        img, val, orig = self._patch(path)
        L, H, W = img.shape
        oy, ox = orig[int(rng.integers(len(orig)))]
        y0 = int(min(max(0, oy + rng.integers(self.stride)), H - self.window))
        x0 = int(min(max(0, ox + rng.integers(self.stride)), W - self.window))
        d0 = (L - self.depth) // 2 + int(rng.integers(-self.jitter, self.jitter + 1))
        d0 = int(min(max(0, d0), L - self.depth))
        crop = img.read((d0, y0, x0), (d0 + self.depth, y0 + self.window, x0 + self.window))
        mask = val.read((y0, x0), (y0 + self.window, x0 + self.window))
        sheet = crop[:, mask > 0]
        const = normalization_constants(sheet if sheet.size else crop)
        return {"image_u8": torch.from_numpy(np.ascontiguousarray(crop))[None],
                "norm_const": torch.tensor(const, dtype=torch.float64),
                "valid": torch.from_numpy(np.ascontiguousarray(mask))}


def write_summary(index: PatchIndex, path: Path) -> None:
    per = {v: {"patches": len(ix), "crop_origins": int(sum(index.patches[i][2] for i in ix)),
               "share": round(float(index.volume_p[k]), 4)}
           for k, (v, ix) in enumerate(index.by_volume.items())}
    path.write_text(json.dumps({**index.summary(), "per_volume": per}, indent=1), encoding="utf-8")
