"""Inference variants of one 9 um model (official architecture), run in .venv-official with the official inference
pieces (as bank9.py). Each variant transforms the render, runs the model in one depth direction, and maps the result
back to the render grid. Variants (name -> transform):

    base                the render as is
    off<o>              the depth window centred o layers from the surface
    pitch               resampled in all three axes to the model's training pitch (9.6 um; the render's pitch from
                        render.json): the physical size the model learned
    zoom<f>             all three axes resampled by f (below 1: coarser, the papyrus looks smaller)
    depth<f>            the depth axis only (papyrus thickness, mesh tilt)
    xy<f>               the two in-plane axes only
    rs<fz>_<fy>         depth by fz and in-plane by fy together
    coarse<f>           a coarser scan simulated on the same grid: area-averaged down by f in all three axes, then
                        trilinear back (the training recipes' low-resolution simulation, at test time)
    gamma<g>            intensity curve (the recipes train gamma 0.7-1.5; linear window changes are not variants:
                        the official per-patch robust normalisation removes them)
    blur<s>             3-D Gaussian of that sigma in voxels (wider point-spread function / Paganin smoothing)
    sharp               unsharp mask, gain 1.5 at sigma 1.2 voxels (a stronger reconstruction edge filter)
    hist                histogram matched, in the model's depth window, to a reference survey render the model
                        trained on (PHerc0139 w035, 9.362 um)
    flat                the slow in-plane background removed per layer (Gaussian of 200 um, the Paganin phase-
                        retrieval scale at 8.64 um, normalised over the mask), the layer's mean added back
    flipx/flipy/rot90/rot180/rot270/transpose/antitranspose   the in-plane symmetries (inverted on the map)
    phase / shift<n>    the tiling grid moved by half a stride (64 px) / by n px
    tile<n>             tiles of n px instead of the trained 128 (more context per pass; the official winning
                        recipes ensemble patch sizes)
    xyb<f> / xya<f>     in-plane resampling by f in float32 with another kernel: bicubic with antialiasing / area
                        (xy<f> is trilinear, fp16, rounded to uint8)
    <variant>@t<n>      that variant with n-px tiles (in the transformed grid); @o<pct>: tile overlap pct % (default 50)
A model given as "paths" (several checkpoints of one run) is their uniform weight average (a model soup, Wortsman et
al. 2022), written once to <soup_dir>/<id>.pth.

    python variants9.py job.json
job: {"renders": [{"id","dir","surface_layer","pitch_um","out"}],
      "models": [{"id", "path" | "paths" + "soup_dir", "variants"?}], "variants": [...],
      "reference": {"dir","surface_layer"}, "train_pitch_um": 9.6, "batch_size": 64, "workers": 12, "suffix": "",
      "dtype": "uint8" | "float16"}
Output: <out>/<model><suffix>.npz, maps: <variant> (forward) and <variant>|r (reversed reading); uint8 = p x 255
truncated (the default), float16 = p.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import bank9  # noqa: E402

DEPTH_HALF = 8
GEOMETRY = {          # name: (on the volume's last two axes, its inverse on a 2-D map)
    "flipx": (lambda a: a[..., ::-1], lambda m: m[:, ::-1]),
    "flipy": (lambda a: a[..., ::-1, :], lambda m: m[::-1]),
    "rot90": (lambda a: np.rot90(a, 1, axes=(-2, -1)), lambda m: np.rot90(m, -1)),
    "rot180": (lambda a: a[..., ::-1, ::-1], lambda m: m[::-1, ::-1]),
    "rot270": (lambda a: np.rot90(a, -1, axes=(-2, -1)), lambda m: np.rot90(m, 1)),
    "transpose": (lambda a: np.swapaxes(a, -2, -1), lambda m: m.T),
    "antitranspose": (lambda a: np.swapaxes(a[..., ::-1, ::-1], -2, -1), lambda m: m.T[::-1, ::-1]),
}


def _zarr(path):
    import zarr

    return np.asarray(zarr.open_array(str(path), mode="r")[:])


def _mask(rd: Path):
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    return np.asarray(Image.open(rd / "valid.tif")) > 0


def _resize3(vol, shape, dev):
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(vol).to(dev).half()[None, None]          # half precision: the largest crops fit
    out = F.interpolate(t, size=shape, mode="trilinear", align_corners=False)[0, 0].float()
    return torch.round(out).clamp(0, 255).to(torch.uint8).cpu().numpy()


def _resize2(a, shape, mode="bilinear"):
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None, None]
    kw = {"align_corners": False} if mode == "bilinear" else {}
    return F.interpolate(t, size=shape, mode=mode, **kw)[0, 0].numpy()


def _gauss3(vol, sigma, dev):
    import torch
    import torch.nn.functional as F

    r = int(np.ceil(3 * sigma))
    x = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    k = k.half()
    t = torch.from_numpy(vol).to(dev).half()[None, None]
    for dim in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + dim] = k.numel()
        pad = [0, 0, 0, 0, 0, 0]
        pad[2 * (2 - dim)] = pad[2 * (2 - dim) + 1] = r
        t = F.conv3d(F.pad(t, pad, mode="replicate"), k.view(shape))
    return t[0, 0].float()


def _flat(vol, mask, sigma, dev):
    """Per layer: x - G(x m) / G(m) + the layer's mean over the mask (normalised convolution, separable Gaussian)."""
    import torch
    import torch.nn.functional as F

    r = int(np.ceil(3 * sigma))
    x = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2))
    k = k / k.sum()

    def g(t):
        return F.conv2d(F.conv2d(t, k.view(1, 1, -1, 1), padding=(r, 0)), k.view(1, 1, 1, -1), padding=(0, r))

    m = torch.from_numpy(mask.astype(np.float32)).to(dev)[None, None]
    gm = g(m).clamp_min(1e-3)
    n = m.sum().clamp_min(1)
    out = np.empty_like(vol)
    for i in range(vol.shape[0]):
        t = torch.from_numpy(np.ascontiguousarray(vol[i])).to(dev).float()[None, None]
        o = t - g(t * m) / gm + (t * m).sum() / n
        out[i] = torch.where(m > 0, o, t).round().clamp(0, 255).to(torch.uint8)[0, 0].cpu().numpy()
    return out


def _coarse(vol, f, dev):
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(vol).to(dev).half()[None, None]
    lo = F.interpolate(t, size=tuple(max(1, int(round(n / f))) for n in vol.shape), mode="area")
    hi = F.interpolate(lo, size=vol.shape, mode="trilinear", align_corners=False)[0, 0]
    return torch.round(hi.float()).clamp(0, 255).to(torch.uint8).cpu().numpy()


def transform(name: str, vol: np.ndarray, mask: np.ndarray, K: int, pitch: float, job: dict, ref_hist, dev):
    """(volume, mask, surface layer, depth offset, inverse(map) -> render grid, tile shift)."""
    import torch

    L, H, W = vol.shape
    ident = lambda m: m  # noqa: E731
    if name == "base":
        return vol, mask, K, 0, ident, 0
    if name.startswith("off"):
        return vol, mask, K, int(name[3:]), ident, 0
    if name.startswith(("xyb", "xya")):
        f = float(name[3:])
        h, w = int(round(H * f)), int(round(W * f))
        t = torch.from_numpy(vol).to(dev).float()[:, None]
        mode = {"xyb": dict(mode="bicubic", antialias=True, align_corners=False), "xya": dict(mode="area")}[name[:3]]
        v2 = torch.nn.functional.interpolate(t, size=(h, w), **mode)[:, 0].clamp(0, 255).cpu().numpy()
        del t
        m2 = _resize2(mask.astype(np.float32), (h, w), "nearest") > 0.5
        return v2, m2, K, 0, (lambda m: _resize2(m, (H, W))), 0
    if name == "pitch" or name.startswith(("zoom", "depth", "xy", "rs")):
        if name == "pitch":
            fz = fy = pitch / job["train_pitch_um"]
        elif name.startswith("zoom"):
            fz = fy = float(name[4:])
        elif name.startswith("depth"):
            fz, fy = float(name[5:]), 1.0
        elif name.startswith("xy"):
            fz, fy = 1.0, float(name[2:])
        else:
            fz, fy = (float(v) for v in name[2:].split("_"))
        shp = (max(2 * DEPTH_HALF + 1, int(round(L * fz))), int(round(H * fy)), int(round(W * fy)))
        v2 = _resize3(vol, shp, dev)
        m2 = _resize2(mask.astype(np.float32), shp[1:], "nearest") > 0.5
        K2 = int(round((K + 0.5) * shp[0] / L - 0.5))
        return v2, m2, K2, 0, (lambda m: _resize2(m, (H, W))), 0
    if name.startswith("gamma"):
        g = float(name[5:])
        lut = np.clip(np.round(255 * (np.arange(256) / 255) ** g), 0, 255).astype(np.uint8)
        return lut[vol], mask, K, 0, ident, 0
    if name.startswith("coarse"):
        return _coarse(vol, float(name[6:]), dev), mask, K, 0, ident, 0
    if name == "flat":
        return _flat(vol, mask, 200.0 / pitch, dev), mask, K, 0, ident, 0
    if name.startswith("blur"):
        s = float(name[4:])
        return torch.round(_gauss3(vol, s, dev)).clamp(0, 255).to(torch.uint8).cpu().numpy(), mask, K, 0, ident, 0
    if name == "sharp":
        t = torch.from_numpy(vol).to(dev).float()
        out = t + 1.5 * (t - _gauss3(vol, 1.2, dev))
        del t
        return torch.round(out).clamp(0, 255).to(torch.uint8).cpu().numpy(), mask, K, 0, ident, 0
    if name == "hist":
        w = vol[max(0, K - DEPTH_HALF):K + DEPTH_HALF + 1][:, mask]
        src = np.bincount(w.ravel(), minlength=256).astype(np.float64)
        cs, cr = np.cumsum(src) / src.sum(), np.cumsum(ref_hist) / ref_hist.sum()
        lut = np.clip(np.searchsorted(cr, cs, side="left"), 0, 255).astype(np.uint8)
        lut[0] = 0
        return lut[vol], mask, K, 0, ident, 0
    if name in GEOMETRY:
        f, inv = GEOMETRY[name]
        return (np.ascontiguousarray(f(vol)), np.ascontiguousarray(f(mask)), K, 0,
                (lambda m: np.ascontiguousarray(inv(m))), 0)
    if name == "phase":
        return vol, mask, K, 0, ident, 64
    if name.startswith("tile"):
        return vol, mask, K, 0, ident, 0
    if name.startswith("shift"):
        return vol, mask, K, 0, ident, int(name[5:])
    raise ValueError(name)


def infer(model: dict, vol, mask, K, offset, reverse, shift, batch, workers, dev, tile=None,
          overlap: float = 0.5) -> np.ndarray:
    """One pass of the official inference recipe (as bank9.run_render, one model): probability on the grid. `tile`:
    the tile size instead of the trained patch (more context per pass; a multiple of 32)."""
    import torch
    from torch.utils.data import DataLoader

    from vesuvius.ink_detection.inference.infer import (compute_importance_map_2d, iter_blocks,
                                                        logits_to_probabilities, resolve_patch_stride)

    if shift:
        vol = np.pad(vol, ((0, 0), (shift, 0), (shift, 0)))
        mask = np.pad(mask, ((shift, 0), (shift, 0)))
    L, H, W = vol.shape
    patch, depth, pre = tile or model["patch"], model["depth"], model["pre"]
    stride = resolve_patch_stride(patch_size=patch, overlap=overlap, explicit_stride=None)
    blocks = iter_blocks((H, W), patch, stride, mask, (1, 1))
    hann = compute_importance_map_2d(patch_size=(patch, patch), mode="hann").to(dev)
    maskt = torch.from_numpy(mask.astype(np.float32)).to(dev)
    lo = K - depth // 2 + offset
    if lo < 0 or lo + depth > L:
        raise ValueError(f"window {lo}:{lo + depth} outside {L} layers")
    layers = np.arange(lo, lo + depth)
    if reverse:
        layers = layers[::-1].copy()
    loader = DataLoader(bank9.Patches(vol, layers, blocks, patch, pre), batch_size=batch, shuffle=False,
                        num_workers=workers, pin_memory=True, prefetch_factor=4 if workers else None,
                        multiprocessing_context="fork" if workers else None)
    acc = torch.zeros((H, W), device=dev)
    wsum = torch.zeros((H, W), device=dev)
    with torch.inference_mode():
        for x, meta in loader:
            keep = meta[:, 4] > 0
            if not bool(keep.any()):
                continue
            x = x[keep].to(dev, non_blocking=True)
            meta = meta[keep].numpy()
            with torch.autocast("cuda", dtype=model["amp"]):
                p = logits_to_probabilities(model["model"](x), image_hw=(patch, patch)).float()[:, 0]
            for j, (y0, x0, vh, vw, _) in enumerate(meta):
                wt = hann[:vh, :vw] * maskt[y0:y0 + vh, x0:x0 + vw]
                acc[y0:y0 + vh, x0:x0 + vw] += p[j, :vh, :vw] * wt
                wsum[y0:y0 + vh, x0:x0 + vw] += wt
    out = torch.where(wsum > 1e-6, acc / wsum.clamp_min(1e-6), torch.zeros_like(acc)).clamp(0, 1).cpu().numpy()
    return out[shift:, shift:] if shift else out


def _soup(m: dict) -> str:
    """Uniform average of the checkpoints' float weights; the first checkpoint's other entries are kept."""
    import torch

    dst = Path(m["soup_dir"]) / f"{m['id']}.pth"
    if dst.exists():
        return str(dst)
    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in m["paths"]]
    sd = {}
    for k, v in cks[0]["model"].items():
        sd[k] = (sum(c["model"][k].double() for c in cks) / len(cks)).to(v.dtype) if v.is_floating_point() else v
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**cks[0], "model": sd}, dst)
    print(f"[variants9] soup {m['id']}: {len(cks)} checkpoints -> {dst}", flush=True)
    return str(dst)


def main(argv=None) -> int:
    import torch

    try:                                    # ink9um_train (VENDORED.md): INK9UM_ARCH=r3d50 rebuilds the 1667 network
        from ink9um_train import r3d

        r3d.install()
    except ImportError:
        pass
    job = json.loads(Path((argv or sys.argv[1:])[0]).read_text())
    dev = torch.device("cuda")
    for m in job["models"]:
        if "paths" in m:
            m["path"] = _soup(m)
    models = bank9.load_models([{**m, "grid": "base"} for m in job["models"]], dev)
    ref = job["reference"]
    rv = _zarr(Path(ref["dir"]) / "surface.zarr")
    rm = _mask(Path(ref["dir"]))
    Kr = int(ref["surface_layer"])
    ref_hist = np.bincount(rv[Kr - DEPTH_HALF:Kr + DEPTH_HALF + 1][:, rm].ravel(), minlength=256).astype(np.float64)
    for r in job["renders"]:
        rd = Path(r["dir"])
        vol, mask = _zarr(rd / "surface.zarr"), _mask(rd)
        K, pitch = int(r["surface_layer"]), float(r["pitch_um"])
        out = Path(r["out"])
        out.mkdir(parents=True, exist_ok=True)
        for m in models:
            f = out / f"{m['id']}{job.get('suffix', '')}.npz"
            if f.exists():
                continue
            t0 = time.time()
            maps = {}
            for name in m.get("variants", job["variants"]):
                vname, *mods = name.split("@")
                tile = int(vname[4:]) if vname.startswith("tile") else None
                overlap = 0.5
                for md in mods:
                    if md.startswith("t"):
                        tile = int(md[1:])
                    elif md.startswith("o"):
                        overlap = int(md[1:]) / 100
                v2, m2, K2, off, inv, shift = transform(vname, vol, mask, K, pitch, job, ref_hist, dev)
                bs = job.get("batch_size", 64)
                bs = max(1, int(bs * (m["patch"] / tile) ** 2)) if tile else bs          # same pixels per batch
                for rev in (False, True):
                    p = np.clip(inv(infer(m, v2, m2, K2, off, rev, shift, bs, job.get("workers", 12), dev, tile,
                                          overlap)), 0, 1)
                    key = name + ("|r" if rev else "")
                    if job.get("dtype") == "float16":
                        maps[key] = np.where(mask, p, 0).astype(np.float16)
                    else:
                        maps[key] = np.where(mask, p * 255, 0).astype(np.uint8)
            np.savez_compressed(f, **maps)
            print(f"[variants9] {r['id']} {m['id']}: {len(maps)} maps in {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
