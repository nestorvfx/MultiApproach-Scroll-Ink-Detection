"""`ink256pt selftest`: GPU checks that need no download.

1. pool: trilinear gathers from a chunk pool equal grid_sample on the dense array (random chunks, random points).
2. unwrap/render geometry: a synthetic cylinder sheet r = R0 + a sin(z) unwraps to rows one voxel apart and columns
   one voxel of arc apart, its normals point at the axis, and layer K samples the surface.
3. masked model: A's network (official builder, A's config) with the reconstruction head runs forward / backward on
   a (2, 1, 17, 256, 256) batch; hidden columns are zero after every hooked stage.
4. export: a pretraining state exports to a state the official model loads strictly, with the pretrained weights
   copied and a fresh ink head.
"""
from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np


class _FakeArr:
    def __init__(self, vol, chunks):
        self.vol, self.chunks, self.shape, self.dtype = vol, chunks, vol.shape, np.dtype(np.uint8)
        self.url = "memory"

    def fetch(self, keys):
        out = {}
        for k in keys:
            lo = [ki * c for ki, c in zip(k, self.chunks)]
            blk = np.zeros(self.chunks, np.uint8)
            sl = self.vol[tuple(slice(l, l + c) for l, c in zip(lo, self.chunks))]
            blk[tuple(slice(0, s) for s in sl.shape)] = sl
            out[tuple(k)] = blk
        return out


def check_pool(dev) -> str:
    import torch
    import torch.nn.functional as F

    from .pool import ChunkPool, keys_for_points

    rng = np.random.default_rng(0)
    vol = rng.integers(0, 256, (70, 90, 110), dtype=np.uint8)
    arr = _FakeArr(vol, (32, 32, 32))
    pts = torch.tensor(rng.uniform([0, 0, 0], [69, 89, 109], (20000, 3)), dtype=torch.float32, device=dev)
    keys = keys_for_points(pts, arr.chunks, arr.shape, pad=1.0)
    pool = ChunkPool(arr, keys, dev)
    got = pool.sample(pts)
    t = torch.as_tensor(vol, dtype=torch.float32, device=dev)[None, None]
    S = torch.tensor(vol.shape, dtype=torch.float32, device=dev)
    g = (pts / (S - 1) * 2 - 1).flip(-1)[None, None, None]           # (1,1,1,N,3) x,y,z in [-1,1]
    ref = F.grid_sample(t, g, mode="bilinear", align_corners=True)[0, 0, 0, 0]
    err = float((got - ref).abs().max())
    assert err < 1e-2, f"pool sampling differs from grid_sample by {err} (values 0-255)"
    return f"pool: max |pool - grid_sample| = {err:.2e} over 20000 points"


def check_geometry(dev) -> str:
    import torch

    from .render import unwrap
    from .sheetfit import Frame, Sheet

    amp = 6.0
    n0 = np.array([0.0, 0.0, -1.0])                      # toward the axis (the axis lies at smaller x)
    t1 = np.array([1.0, 0.0, 0.0])
    t2 = np.cross(n0, t1)
    step = 4.0
    a = (np.arange(80) - 39.5) * step
    fr = Frame(np.array([1000.0, 2000.0, 2500.0]), t1, t2, n0, a, a.copy(), np.arange(-50, 51.0), step, 1.0)
    r = (amp * np.sin(a / 50.0))[:, None] * np.ones((1, a.size))
    ov = {"z": np.array([0.0, 5000.0]), "cy": np.array([2000.0, 2000.0]), "cx": np.array([2100.0, 2100.0])}
    u = unwrap(Sheet(0, r.astype(np.float32), np.ones(r.shape, bool), 0.0), fr, ov, [], dev)
    P, n, v = u.P, u.n, u.valid
    pair_r = v[1:] & v[:-1]
    da = ((P[1:] - P[:-1]) @ torch.as_tensor(t1, dtype=torch.float32, device=P.device))[pair_r]
    assert float((da - 1).abs().max()) < 1e-3, "rows are not one voxel apart along t1"
    pair_c = v[:, 1:] & v[:, :-1]
    mid = (P[:, 1:] - P[:, :-1]).norm(dim=-1)[pair_c]
    assert abs(float(mid.mean()) - 1) < 0.02, f"columns are {float(mid.mean()):.3f} voxels apart, not 1"
    cosn = (n @ torch.as_tensor(n0, dtype=torch.float32, device=P.device))[v]
    assert float(cosn.min()) > 0.95, "normals do not follow the sheet toward the axis"
    rel = P - torch.as_tensor(fr.p0, dtype=torch.float32, device=P.device)
    depth = (rel @ torch.as_tensor(n0, dtype=torch.float32, device=P.device))[v]
    along = (rel @ torch.as_tensor(t1, dtype=torch.float32, device=P.device))[v]
    err = float((depth - amp * torch.sin(along / 50.0)).abs().max())
    assert err < 0.2, f"unwrapped points are {err:.2f} voxels off the surface"
    return (f"geometry: rows 1 voxel apart, columns {float(mid.mean()):.4f} voxels of arc, normals toward the axis "
            f"(min cos {float(cosn.min()):.3f}), surface error {err:.3f} voxels")


def check_model(dev) -> str:
    import torch

    from . import mae
    from .volumes import CONFIGS

    model, _ = mae.build_ink_model(CONFIGS / "reference" / "all1-w256_train_config.json")
    net = mae.MaskedReconstruction(model, out_layers=17).to(dev)
    x = torch.randn(2, 1, 17, 256, 256, device=dev)
    vis = mae.random_mask(2, 256, 16, 0.6, dev)
    seen = []
    hook = net.net.network.shared_encoder.stages[1].register_forward_hook(
        lambda m, i, o: seen.append((o.detach(), F_max(vis, o.shape[-2:]))))
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        y = net(x, vis)
    hook.remove()
    assert tuple(y.shape) == (2, 17, 256, 256), y.shape
    loss, _ = mae.reconstruction_loss(y, x[:, 0], vis, torch.ones(2, 256, 256, device=dev))
    loss.backward()
    out, m = seen[0]
    leak = float((out * (1 - m)).abs().max())
    n_par = sum(p.numel() for p in net.parameters())
    assert leak == 0.0, f"hidden cells leak {leak} after encoder stage 1"
    return f"model: forward/backward ok, output {tuple(y.shape)}, {n_par / 1e6:.2f} M parameters, no leak in stage 1"


def F_max(vis, size):
    import torch.nn.functional as F

    return F.adaptive_max_pool2d(vis, size)


def check_export(dev) -> str:
    import torch

    from . import export, mae
    from .volumes import CONFIGS

    ref = CONFIGS / "reference" / "all1-w256_train_config.json"
    model, _ = mae.build_ink_model(ref)
    net = mae.MaskedReconstruction(model, out_layers=17)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.123)                                        # mark the "pretrained" weights
    with tempfile.TemporaryDirectory() as td:
        src, dst = Path(td) / "pre.pth", Path(td) / "exp.pth"
        torch.save({"model": net.net.state_dict(), "step": 9, "format": "ink256-pretrain-v1"}, src)
        info = export.export(src, dst)
        ck = torch.load(dst, map_location="cpu", weights_only=False)
        fresh, _ = mae.build_ink_model(ref)
        fresh.load_state_dict(ck["model"])                       # strict
        from vesuvius.ink_detection.models.checkpoint import load_model_state
        load_model_state(fresh, ck["model"])                     # the official loader
        a = net.net.state_dict()["network.shared_encoder.stages.0.blocks.0.conv1.conv.weight"]
        b = ck["model"]["network.shared_encoder.stages.0.blocks.0.conv1.conv.weight"]
        assert torch.equal(a, b), "a pretrained weight was not copied"
        assert ck["model"]["network.task_heads.ink.weight"].shape[0] == 1 and ck["step"] == -1
    return f"export: {info['copied_tensors']} tensors copied, fresh head {info['fresh_head']}, strict load ok"


def run(device: str = "cuda") -> int:
    import torch

    dev = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    for f in (check_pool, check_geometry, check_model, check_export):
        print(f(dev), flush=True)
    print("selftest: all checks passed")
    return 0
