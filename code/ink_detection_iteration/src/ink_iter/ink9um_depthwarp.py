"""A training augmentation for the depth at which a mesh meets its sheet's recto face: each window's layers are
re-sampled along depth by a smooth random offset field, up to ± `amplitude` layers and varying across the window, as a
mesh that drifts above or below the face shows the papyrus (a targeted augmentation: the shift between sheets it
imitates, Gao et al. 2023, arXiv 2302.11861). The depth order is kept, so the depth-reversed decoy stays a decoy.

Why: a mesh can lie off its sheet's face by several layers, and by different amounts across a sheet; the recipe's
depth jitter only shifts a whole window by a constant.

Used with augmentation `curated` (ink9um_job.install_augmentation): DepthWarpAugment runs before the curated graph on
the GPU, on the normalised window (B, 1, Z, Y, X); the 2-D labels stay. Layers beyond the window's ends repeat its
first / last layer."""
from __future__ import annotations

import numpy as np


def smooth_field(n: int, Y: int, X: int, amplitude: float, gen, device, cells: int = 4):
    """n smooth offset fields (n, Y, X) in layers: a cells × cells grid of U(-1, 1) values, bicubic up to the window,
    times a per-window amplitude U(0, amplitude)."""
    import torch
    import torch.nn.functional as F

    coarse = torch.rand(n, 1, cells, cells, generator=gen, device=device) * 2 - 1
    f = F.interpolate(coarse, size=(Y, X), mode="bicubic", align_corners=True).clamp(-1, 1)
    a = torch.rand(n, 1, 1, 1, generator=gen, device=device) * float(amplitude)
    return (f * a)[:, 0]


def warp_depth(x, field):
    """x (n, 1, Z, Y, X) re-sampled along depth: out[z, y, x] = x[z + field[y, x], y, x], linear, the ends repeated."""
    import torch

    n, _, Z, Y, X = x.shape
    z = torch.arange(Z, device=x.device, dtype=x.dtype).view(1, Z, 1, 1) + field[:, None].to(x.dtype)
    z = z.clamp(0, Z - 1)
    z0 = z.floor().long()
    z1 = (z0 + 1).clamp(max=Z - 1)
    w = z - z0.to(x.dtype)
    v = x[:, 0]
    return (torch.gather(v, 1, z0) * (1 - w) + torch.gather(v, 1, z1) * w)[:, None]


def depth_warp_class(base, amplitude: float, p: float = 0.5):
    """The curated graph's GpuAugment (ink9um_augment) with the depth warp first, on a share p of the windows."""

    class DepthWarpAugment(base):
        def run_graph(self, x, ink, sup):
            import torch

            idx = np.flatnonzero(self.rng.random(x.shape[0]) < p)
            if idx.size and amplitude > 0:
                ii = torch.as_tensor(idx, device=x.device)
                f = smooth_field(idx.size, x.shape[3], x.shape[4], amplitude, self.gen, x.device)
                x.index_copy_(0, ii, warp_depth(x.index_select(0, ii), f))
            return super().run_graph(x, ink, sup)

    return DepthWarpAugment
