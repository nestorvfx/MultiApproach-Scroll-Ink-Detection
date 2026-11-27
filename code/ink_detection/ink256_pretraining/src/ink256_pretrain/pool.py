"""A GPU chunk pool: the chunks a set of sample points needs, decoded into one device tensor, sampled by gathers.

Sampling a curved sheet from a dense bounding box wastes memory (a 30-degree arc's box is mostly other windings and
air); the pool holds exactly the chunks the points touch, and trilinear interpolation reads the eight corner voxels of
every point straight from their chunks (a lookup table maps chunk coordinates to pool slots; slot 0 is a zero chunk
for unstored or unneeded chunks). Coordinates are voxel indices of the array (processed level), voxel centres at
integers, as grid_sample with align_corners=True.
"""
from __future__ import annotations

import numpy as np

from .remote import ZarrArray


def keys_for_points(pts, chunks, shape, pad: float = 1.0, stride: int = 1) -> list[tuple[int, int, int]]:
    """Chunk indices that trilinear samples at pts (N, 3) torch, +-pad voxels, can touch."""
    import torch

    p = pts[::stride] if stride > 1 else pts
    C = torch.as_tensor(chunks, device=p.device, dtype=torch.float32)
    S = torch.as_tensor(shape, device=p.device, dtype=torch.float32)
    keys = []
    for dz in (-pad, pad):
        for dy in (-pad, pad):
            for dx in (-pad, pad):
                q = p + torch.tensor([dz, dy, dx], device=p.device, dtype=p.dtype)
                q = torch.minimum(torch.clamp(q, min=0), S - 1)
                keys.append(torch.floor(q / C).long())
    k = torch.unique(torch.cat(keys), dim=0)
    return [tuple(int(v) for v in row) for row in k.cpu().numpy()]


class ChunkPool:
    def __init__(self, arr: ZarrArray, keys, device, fetched: dict | None = None):
        import torch

        self.arr = arr
        self.device = device
        keys = sorted(set(tuple(int(v) for v in k) for k in keys))
        chunks = fetched if fetched is not None else arr.fetch(keys)
        present = [k for k in keys if chunks.get(k) is not None]
        if arr.dtype != np.uint8:
            raise NotImplementedError(f"{arr.url}: the pool holds uint8 chunks, not {arr.dtype}")
        self.pool = torch.zeros((len(present) + 1, *arr.chunks), dtype=torch.uint8, device=device)
        pinned = torch.empty(arr.chunks, dtype=torch.uint8, pin_memory=(str(device).startswith("cuda")))
        import warnings
        for i, k in enumerate(present):
            with warnings.catch_warnings():                    # decoded chunks are read-only views; only read here
                warnings.simplefilter("ignore", UserWarning)
                src = torch.from_numpy(np.ascontiguousarray(chunks[k]))
            pinned.copy_(src)
            self.pool[i + 1].copy_(pinned, non_blocking=False)
        ks = np.array(keys if keys else [(0, 0, 0)], np.int64)
        self.kmin = ks.min(0)
        span = ks.max(0) - self.kmin + 1
        lut = np.zeros(span, np.int64)
        for i, k in enumerate(present):
            lut[tuple(np.array(k) - self.kmin)] = i + 1
        self.lut = torch.as_tensor(lut, device=device)
        self.span = torch.as_tensor(span, device=device)
        self.kmin_t = torch.as_tensor(self.kmin, device=device)
        self.C = torch.as_tensor(arr.chunks, device=device)
        self.shape = torch.as_tensor(arr.shape, device=device)
        self.n_present = len(present)
        self.n_keys = len(keys)

    @property
    def nbytes(self) -> int:
        return int(self.pool.numel())

    def _get(self, q):
        """Values at integer voxel coordinates q (N, 3) long; outside the array or the pool: 0."""
        import torch

        ck = torch.div(q, self.C, rounding_mode="floor")
        loc = q - ck * self.C
        rel = ck - self.kmin_t
        ok = ((rel >= 0) & (rel < self.span)).all(1) & ((q >= 0) & (q < self.shape)).all(1)
        rel = torch.where(ok[:, None], rel, torch.zeros_like(rel))
        slot = self.lut[rel[:, 0], rel[:, 1], rel[:, 2]] * ok
        loc = torch.where(ok[:, None], loc, torch.zeros_like(loc))
        return self.pool[slot, loc[:, 0], loc[:, 1], loc[:, 2]]

    def sample(self, pts, batch: int = 8_000_000):
        """Trilinear values (float32) at pts (N, 3) float voxel coordinates."""
        import torch

        out = torch.empty(pts.shape[0], dtype=torch.float32, device=pts.device)
        for s in range(0, pts.shape[0], batch):
            p = pts[s:s + batch].float()
            p0 = torch.floor(p)
            fr = p - p0
            p0 = p0.long()
            acc = torch.zeros(p.shape[0], dtype=torch.float32, device=p.device)
            for dz in (0, 1):
                wz = fr[:, 0] if dz else 1 - fr[:, 0]
                for dy in (0, 1):
                    wy = fr[:, 1] if dy else 1 - fr[:, 1]
                    for dx in (0, 1):
                        wx = fr[:, 2] if dx else 1 - fr[:, 2]
                        d = torch.tensor([dz, dy, dx], device=p.device)
                        acc += self._get(p0 + d).float() * (wz * wy * wx)
            out[s:s + batch] = acc
        return out
