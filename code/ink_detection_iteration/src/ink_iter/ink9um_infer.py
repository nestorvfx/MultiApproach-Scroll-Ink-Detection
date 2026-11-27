"""The 9 µm models (official ink_9um architecture) on rendered sheets, read through views: one inference engine for
pipeline A and the reference models (config `ink9um`, `references`; docs/METHOD.md §5).

Runs in .venv-official (the official code's environment), NOT in the pipeline's: it imports only the standard library,
numpy, pillow, zarr, torch and the official package (ScrollPrize/villa `vesuvius.ink_detection.inference.infer`, from
the repository's copy in villa/):

    .venv-official/bin/python ink9um_infer.py <job.json>

    job.json: {"models": [{"id", "path" | "paths" + "soup", "views": [...], "directions": ["f"] | ["f", "r"]}],
               "renders": [{"id", "dir", "surface_layer", "out", "scale"?}], "batch_size": 64,
               "overlap"?: 0.5, "compress"?: 0 (deflate level of the npz; 0 = uncompressed)}

Per render and model: <out>/<model id>.npz, one float16 map per view and direction (<view> = layers as rendered,
<view>|r = the depth order reversed), probability on the render's grid, 0 outside the surface. The maps of an existing
file are reused (a re-run resumes) when its record (<model id>.json) names the same checkpoint (path, size, time; a
model of the model repo: its file name and size): only the views and directions it lacks are computed, and the file
then holds all of them. Each map is one pass of the official inference recipe: the model and its preprocessing from
the checkpoint (`configure_model`), the 17 layers centred on the surface, the per-window preprocessing
(`normalize_flat_patch`: the robust normalisation, here computed exactly on the GPU, `normalize_robust`), windows at
50 % overlap (`iter_blocks`, zero-padded beyond the edge), blended with the floored Hann weight
(`compute_importance_map_2d`), sigmoid (`logits_to_probabilities`), windows without data skipped.

Views:
    base                the render as is
    rot90, rot180, rot270, flipx, flipy, transpose, transverse   the in-plane symmetry (the 8 of the square with
                        base; transverse = the anti-diagonal mirror), inverted on the map
    dz<k>               the model's window of layers moved by k layers along the render's depth (the training
                        jittered it by +-2), the map as is
    blur<s>             each layer smoothed in-plane by a Gaussian of s px (rounded to uint8), the map as is
    xy<f>               the two in-plane axes resampled by f (trilinear, fp16, rounded to uint8), the map resampled back
    rs<fz>_<fy>         depth by fz and in-plane by fy together
    gamma<g>            the intensity curve 255 (v / 255)^g (the curated graph trains gamma 0.7-1.5; a linear change is
                        no view: the per-window robust normalisation removes it), the map as is
    zblur<s>            each pixel's column smoothed along depth by a Gaussian of s layers (reflected ends; approach
                        D1 trained with a depth-only point spread of 0.5-1.2 layers), the map as is
    sharp<a>            each layer unsharp-masked in-plane, v + a (v - Gaussian 1.2 px), rounded to uint8, the map as is
    shx<d>, shy<d>      oblique sampling: layer k moved along x (or y) by (k - surface layer) tan(d degrees) px
                        (bilinear, edges held), so the surface layer stays and the deeper layers lean as a mesh
                        normal tilted by d degrees would read them (approach D1 trained tilts of 0-25 degrees; the
                        render's voxels taken as cubic), the map as is
  The distortions of a flattened render, from approach D1's training (geom_aug flatten / oblique / lowpass, the curated
  graph's free rotation, low resolution and gamma); the in-plane ones are inverted on the map (_warp_inplane: the
  canvas holds the whole warped image, the map is read back at each pixel's warped position):
    ra<deg>             in-plane rotation by any angle (bilinear)
    an<sy>_<sx>         the content scaled by sy along y and sx along x (anisotropic stretch)
    skx<c>, sky<c>      in-plane shear: x' = x + c y (or y' = y + c x)
    el<length>_<seed>   a smooth elastic displacement (correlation length / 2.5 px, 0.07 x length px per component;
                        the seed fixes the field on every machine)
    fw<seed>            flatten_draw(seed): rotation, per-axis scale, shear and elastic together, within D1's ranges
    sft<n>              the render moved by n px along y and x: the model's windows fall elsewhere (exact)
    dw<std>_<seed>      the depth read at k + d(y, x), d a smooth field (std layers, correlation 26 px): a mesh that
                        drifts off the face; the map as is
    rip<amp>_<lambda>   d a sine of amplitude amp layers and wavelength lambda px at 30 degrees: corrugation
    ob<dir>_<deg>       oblique sampling as shx / shy in any in-plane direction (degrees from +x toward +y)
    pg<b>               an over-retrieved phase reconstruction, H(k) = 1 / (1 + b k^2) in 3-D (tiled FFT)
    lr<s>               low resolution: nearest-exact down by s along every axis, trilinear back
    gi<g>               gamma from the bright end: 255 (1 - (1 - v / 255)^g)
  Further views (outside D1's training or at harsher settings), for wide test-time searches:
    a*b                 view a, then view b on its result (e.g. transpose*xy1.3); inverted in reverse order
    zs<f>               the depth read f layers deeper (fractional dz, linear)
    zr                  the depth order reversed (the surface layer mirrored)
    nz<std>_<seed>      Gaussian noise of std grey levels;  il<amp>_<seed>  a random gain per layer, exp(amp N(0, 1))
    gr<amp>_<seed>      a smooth in-plane gain, exp(amp x a field of correlation 150 px)
    inv                 the intensities inverted (256 - v);  eq  global histogram equalisation;  med3  3 x 3 median
    usm<a>_<s>          unsharp mask per layer: v + a (v - Gaussian s px)
    lcn<s>              local contrast normalisation per layer: 128 + 32 (v - m) / sd, m and sd over a Gaussian s px
    bp<a>_<s1>_<s2>     v + a (Gaussian s1 - Gaussian s2): a band-pass boost of structures between s1 and s2 px
A render with "scale" f is read at another voxel size: its layers resampled by f along every axis (trilinear; f =
the render's pitch / the pitch emulated, e.g. 9.362 / 7.91), every view made from that volume, each map taken back to
the render's grid (bilinear). Only the voxel size changes, not the scan's detail.

A model given as "paths" is the average of those checkpoints' weights (uniform, or "weights"; a model soup, Wortsman
et al. 2022), written once to "soup". A model with "arch": "r3d50" is the PHerc. 1667 network (candidate approach D,
ink9um_r3d.py, vendored from ink9um_train): configure_model rebuilds it through that module's hook.

What makes it fast (the maps equal the official command's up to float rounding, at most 1 grey level): every model is
loaded once; a render is read once and each view transformed once; the window's layers sit on the GPU, where windows
are cut (`gather`) and normalised (`normalize_robust`, from each window's histogram) instead of in CPU workers; the
models with the same window size see each batch while it is on the GPU; each batch is added to the map by one
scatter-add (`accumulate`) instead of one add per window.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

GEOMETRY = {          # name: (on the volume's last two axes, its inverse on a 2-D map)
    "flipx": (lambda a: a[..., ::-1], lambda m: m[:, ::-1]),
    "flipy": (lambda a: a[..., ::-1, :], lambda m: m[::-1]),
    "rot180": (lambda a: a[..., ::-1, ::-1], lambda m: m[::-1, ::-1]),
    "rot90": (lambda a: np.rot90(a, 1, axes=(-2, -1)), lambda m: np.rot90(m, -1)),      # as ink9um_train's variants9
    "rot270": (lambda a: np.rot90(a, -1, axes=(-2, -1)), lambda m: np.rot90(m, 1)),
    "transpose": (lambda a: np.swapaxes(a, -2, -1), lambda m: m.T),
    "transverse": (lambda a: np.swapaxes(a[..., ::-1, ::-1], -2, -1), lambda m: m[::-1, ::-1].T),
}
MIN_DEPTH = 17        # a resampled render keeps at least the model's window of layers
OVERLAP = 0.5         # windows overlap by this share of their side (the official 0.5: 2 x 2 windows per pixel;
                      # job "overlap" 0.75: 4 x 4), blended with the Hann weight


def log(msg: str) -> None:
    print(f"[ink9um_infer {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------- views
CUDA_MAX = 2 ** 31 - 1  # elements one interpolation kernel can index


def _resize3(vol: np.ndarray, shape, dev) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    if max(vol.size, int(np.prod(shape))) >= CUDA_MAX:
        return _resize3_chunked(vol, shape, dev)
    t = torch.from_numpy(vol).to(dev).half()[None, None]
    out = F.interpolate(t, size=shape, mode="trilinear", align_corners=False)[0, 0]
    del t
    # rounded in half precision, in place: the same values as rounding a float32 copy, at a third of the memory
    return out.round_().clamp_(0, 255).to(torch.uint8).cpu().numpy()


def _resize3_chunked(vol: np.ndarray, shape, dev, rows: int = 512) -> np.ndarray:
    """_resize3 for volumes past one kernel's index range (e.g. a large crop at voxel x1.25): trilinear interpolation
    is separable, so depth and x are resampled first in blocks of input rows (y unchanged: an exact identity), then y
    in blocks of columns (depth and x unchanged), in float32; rounded once at the end. Equal to the one-pass result up
    to its half-precision rounding (at most one grey level)."""
    import torch
    import torch.nn.functional as F

    L, H, W = vol.shape
    L2, H2, W2 = (int(x) for x in shape)
    mid = np.empty((L2, H, W2), np.float32)
    for y0 in range(0, H, rows):
        t = torch.from_numpy(np.ascontiguousarray(vol[:, y0:y0 + rows])).to(dev).float()[None, None]
        mid[:, y0:y0 + rows] = F.interpolate(t, size=(L2, t.shape[3], W2), mode="trilinear",
                                             align_corners=False)[0, 0].cpu().numpy()
        del t
    out = np.empty((L2, H2, W2), np.uint8)
    for x0 in range(0, W2, rows):
        t = torch.from_numpy(np.ascontiguousarray(mid[:, :, x0:x0 + rows])).to(dev)[None, None]
        o = F.interpolate(t, size=(L2, H2, t.shape[4]), mode="trilinear", align_corners=False)[0, 0]
        out[:, :, x0:x0 + rows] = o.round_().clamp_(0, 255).to(torch.uint8).cpu().numpy()
        del t, o
    return out


def _resize2(a: np.ndarray, shape, mode: str = "bilinear") -> np.ndarray:
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None, None]
    kw = {"align_corners": False} if mode == "bilinear" else {}
    return F.interpolate(t, size=shape, mode=mode, **kw)[0, 0].numpy()


def _blur(vol: np.ndarray, sigma: float, dev) -> np.ndarray:
    """Each layer smoothed in-plane by a Gaussian of `sigma` px (separable, reflected edges), rounded to uint8."""
    import torch
    import torch.nn.functional as F

    r = int(np.ceil(3 * sigma))
    g = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32) ** 2 / (2 * sigma ** 2))
    g = (g / g.sum()).to(dev)
    out = np.empty_like(vol)
    for i in range(vol.shape[0]):                       # one layer at a time: little GPU memory
        t = torch.from_numpy(np.ascontiguousarray(vol[i])).to(dev).float()[None, None]
        t = F.conv2d(F.pad(t, (r, r, 0, 0), mode="reflect"), g.view(1, 1, 1, -1))
        t = F.conv2d(F.pad(t, (0, 0, r, r), mode="reflect"), g.view(1, 1, -1, 1))
        out[i] = t[0, 0].round_().clamp_(0, 255).to(torch.uint8).cpu().numpy()
    return out


def _gamma(vol: np.ndarray, g: float) -> np.ndarray:
    lut = np.clip(np.round(255 * (np.arange(256) / 255) ** g), 0, 255).astype(np.uint8)
    return lut[vol]


def _zblur(vol: np.ndarray, sigma: float, dev, rows: int = 256) -> np.ndarray:
    """Each pixel's column smoothed along depth by a Gaussian of `sigma` layers (reflected ends), rounded to uint8;
    `rows` image rows at a time on the device."""
    import torch
    import torch.nn.functional as F

    L, H, W = vol.shape
    r = min(int(np.ceil(3 * sigma)), L - 1)
    g = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32) ** 2 / (2 * sigma ** 2))
    g = (g / g.sum()).to(dev).view(1, 1, -1)
    out = np.empty_like(vol)
    for y0 in range(0, H, rows):
        t = torch.from_numpy(np.ascontiguousarray(vol[:, y0:y0 + rows])).to(dev).float()       # (L, h, W)
        h = t.shape[1]
        c = t.permute(1, 2, 0).reshape(-1, 1, L)                                              # one row per column
        c = F.conv1d(F.pad(c, (r, r), mode="reflect"), g)
        out[:, y0:y0 + rows] = c.reshape(h, W, L).permute(2, 0, 1).round_().clamp_(0, 255).to(torch.uint8).cpu().numpy()
    return out


def _sharp(vol: np.ndarray, a: float, dev, sigma: float = 1.2) -> np.ndarray:
    soft = _blur(vol, sigma, dev).astype(np.float32)
    return np.clip(np.round(vol + a * (vol.astype(np.float32) - soft)), 0, 255).astype(np.uint8)


def _shear(vol: np.ndarray, K: int, deg: float, axis: str, dev) -> np.ndarray:
    """Layer k translated along x (axis "x") or y by (k - K) tan(deg) px, bilinear, the edge values held."""
    import torch
    import torch.nn.functional as F

    L, H, W = vol.shape
    tan = float(np.tan(np.radians(deg)))
    out = np.empty_like(vol)
    for k in range(L):
        s = (k - K) * tan
        if abs(s) < 1e-6:
            out[k] = vol[k]
            continue
        t = torch.from_numpy(np.ascontiguousarray(vol[k])).to(dev).float()[None, None]
        theta = torch.zeros(1, 2, 3, device=dev)
        theta[0, 0, 0] = theta[0, 1, 1] = 1.0
        if axis == "x":
            theta[0, 0, 2] = -2.0 * s / W           # sample x - s: the content moves by +s px
        else:
            theta[0, 1, 2] = -2.0 * s / H
        grid = F.affine_grid(theta, (1, 1, H, W), align_corners=False)
        o = F.grid_sample(t, grid, mode="bilinear", padding_mode="border", align_corners=False)
        out[k] = o[0, 0].round_().clamp_(0, 255).to(torch.uint8).cpu().numpy()
    return out


def _field(H: int, W: int, sigma: float, seed: int, channels: int = 1) -> np.ndarray:
    """(channels, H, W) float32 Gaussian random fields of unit standard deviation and correlation length `sigma` px,
    the same for the same seed on every machine (CPU generator; white noise on a grid of sigma / 4 px, smoothed there,
    bilinear up)."""
    import torch
    import torch.nn.functional as F

    ds = max(1, int(sigma // 4))
    s = sigma / ds
    r = int(np.ceil(3 * s))
    h, w = H // ds + 3, W // ds + 3
    g = torch.Generator().manual_seed(int(seed))
    n = torch.randn(channels, 1, h + 2 * r, w + 2 * r, generator=g)
    k = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32) ** 2 / (2 * s * s))
    k = (k / k.sum())
    n = F.conv2d(F.conv2d(n, k.view(1, 1, 1, -1)), k.view(1, 1, -1, 1))          # valid: (h, w)
    f = F.interpolate(n, size=(h * ds, w * ds), mode="bilinear", align_corners=False)[:, 0, :H, :W]
    f = f - f.mean(dim=(1, 2), keepdim=True)
    return (f / f.std(dim=(1, 2), keepdim=True).clamp(min=1e-6)).numpy()


def _norm_grid(py, px, H: int, W: int):
    """Pixel positions (y, x) on an H x W image as grid_sample's normalised (x, y) (align_corners False)."""
    import torch

    return torch.stack([(2 * px + 1) / W - 1, (2 * py + 1) / H - 1], -1)


def _warp_inplane(vol: np.ndarray, mask: np.ndarray, A: np.ndarray, u: np.ndarray | None, dev, iters: int = 20):
    """An in-plane warp of every layer and its inverse on the map. A (2 x 2, (y, x) order) takes a pixel's position on
    the output canvas (about its centre) to the input (about its centre); u (2, H', W') adds a smooth displacement in
    input pixels, given on the canvas: source(p) = A (p - c') + c + u(p). The canvas holds the whole transformed image
    (its bounding box; with u, u's own shape: _elastic adds 3 standard deviations of u). The view's map P' is taken back to the render's grid at the
    canvas position p(q) with source(p) = q, solved by fixed-point iteration (p <- A^-1 (q - c - u(p)) + c'; u smooth,
    so it contracts). Bilinear for the volume and the map, nearest for the mask; outside the input: no data."""
    import torch
    import torch.nn.functional as F

    L, H, W = vol.shape
    A = np.asarray(A, np.float64)
    Ai = np.linalg.inv(A)
    cy, cx = (H - 1) / 2, (W - 1) / 2
    H2, W2 = _canvas(H, W, A, 0) if u is None else u.shape[1:]       # u is drawn on its canvas (_elastic)
    cy2, cx2 = (H2 - 1) / 2, (W2 - 1) / 2
    At = torch.as_tensor(A, dtype=torch.float32, device=dev)
    yy, xx = torch.meshgrid(torch.arange(H2, device=dev, dtype=torch.float32) - cy2,
                            torch.arange(W2, device=dev, dtype=torch.float32) - cx2, indexing="ij")
    sy = At[0, 0] * yy + At[0, 1] * xx + cy
    sx = At[1, 0] * yy + At[1, 1] * xx + cx
    ut = None
    if u is not None:
        ut = torch.as_tensor(np.ascontiguousarray(u), dtype=torch.float32, device=dev)
        sy, sx = sy + ut[0], sx + ut[1]
    grid = _norm_grid(sy, sx, H, W)[None]
    del yy, xx, sy, sx
    out = np.empty((L, H2, W2), np.uint8)
    for k in range(L):
        t = torch.from_numpy(np.ascontiguousarray(vol[k])).to(dev).float()[None, None]
        o = F.grid_sample(t, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        out[k] = o[0, 0].round_().clamp_(0, 255).to(torch.uint8).cpu().numpy()
    mt = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32)).to(dev)[None, None]
    m2 = F.grid_sample(mt, grid, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0].cpu().numpy() > 0.5
    del grid
    # the inverse: for every render pixel q its canvas position p
    Ait = torch.as_tensor(Ai, dtype=torch.float32, device=dev)
    qy, qx = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32) - cy,
                            torch.arange(W, device=dev, dtype=torch.float32) - cx, indexing="ij")
    py = Ait[0, 0] * qy + Ait[0, 1] * qx + cy2
    px = Ait[1, 0] * qy + Ait[1, 1] * qx + cx2
    if ut is not None:
        for _ in range(iters):
            uu = F.grid_sample(ut[None], _norm_grid(py, px, H2, W2)[None], mode="bilinear", padding_mode="border",
                               align_corners=False)[0]
            ry, rx = qy - uu[0], qx - uu[1]
            py = Ait[0, 0] * ry + Ait[0, 1] * rx + cy2
            px = Ait[1, 0] * ry + Ait[1, 1] * rx + cx2
    back = _norm_grid(py, px, H2, W2)[None].cpu()
    del qy, qx, py, px, ut

    def inv(m):
        t = torch.from_numpy(np.ascontiguousarray(m, dtype=np.float32))[None, None]
        return F.grid_sample(t, back, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0].numpy()

    return out, m2, inv


def _canvas(H: int, W: int, A: np.ndarray, marg: int) -> tuple[int, int]:
    """The canvas _warp_inplane makes for A with a margin of `marg` px (to draw u on it)."""
    Ai = np.linalg.inv(np.asarray(A, np.float64))
    cy, cx = (H - 1) / 2, (W - 1) / 2
    c = np.array([[-cy, -cx], [-cy, cx], [cy, -cx], [cy, cx]]) @ Ai.T
    return (int(np.ceil(c[:, 0].max() - c[:, 0].min())) + 1 + 2 * marg,
            int(np.ceil(c[:, 1].max() - c[:, 1].min())) + 1 + 2 * marg)


def _rot(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def _elastic(H: int, W: int, A: np.ndarray, length: float, std: float, seed: int) -> np.ndarray:
    """A displacement field (2, H', W') on A's canvas: correlation length / 2.5 px (geom_aug's smooth_noise), standard
    deviation `std` px per component."""
    marg = int(np.ceil(3 * std)) + 2
    H2, W2 = _canvas(H, W, A, marg)
    return (std * _field(H2, W2, length / 2.5, seed, channels=2)).astype(np.float32)


def flatten_draw(seed: int) -> dict:
    """A flattened mesh render's distortion, drawn within approach D1's training ranges (geom_aug.inplane_grid and the
    curated graph's free rotation): rotation U(-180, 180) degrees, per-axis scale log-U(0.8, 1.25), shear U(-0.15,
    0.15), elastic correlation length U(20, 80) px with a displacement of U(0.3, 1) x 0.1 x length."""
    rng = np.random.default_rng(1000 + int(seed))
    return {"deg": float(rng.uniform(-180, 180)), "sy": float(np.exp(rng.uniform(np.log(0.8), np.log(1.25)))),
            "sx": float(np.exp(rng.uniform(np.log(0.8), np.log(1.25)))), "shear": float(rng.uniform(-0.15, 0.15)),
            "len": float(rng.uniform(20, 80)), "amp": float(rng.uniform(0.3, 1.0) * 0.1)}


def _depth_warp(vol: np.ndarray, d: np.ndarray, dev, rows: int = 256) -> np.ndarray:
    """Each pixel's column read at depth k + d(y, x) (linear, the ends held), rounded to uint8."""
    import torch

    L, H, W = vol.shape
    out = np.empty_like(vol)
    ks = torch.arange(L, device=dev, dtype=torch.float32).view(L, 1, 1)
    for y0 in range(0, H, rows):
        t = torch.from_numpy(np.ascontiguousarray(vol[:, y0:y0 + rows])).to(dev).float()
        dd = torch.from_numpy(np.ascontiguousarray(d[y0:y0 + rows], dtype=np.float32)).to(dev)[None]
        z = (ks + dd).clamp(0, L - 1)
        z0 = z.floor().long().clamp(max=L - 2) if L > 1 else z.floor().long()
        f = z - z0
        a = t.gather(0, z0)
        b = t.gather(0, (z0 + 1).clamp(max=L - 1))
        out[:, y0:y0 + rows] = (a + f * (b - a)).round_().clamp_(0, 255).to(torch.uint8).cpu().numpy()
    return out


def _oblique(vol: np.ndarray, K: int, deg: float, direction: float, dev) -> np.ndarray:
    """_shear in any in-plane direction (degrees from +x toward +y): layer k moved by (k - K) tan(deg) px."""
    import torch
    import torch.nn.functional as F

    L, H, W = vol.shape
    tan = float(np.tan(np.radians(deg)))
    cy, cx = np.sin(np.radians(direction)), np.cos(np.radians(direction))
    out = np.empty_like(vol)
    for k in range(L):
        s = (k - K) * tan
        if abs(s) < 1e-6:
            out[k] = vol[k]
            continue
        t = torch.from_numpy(np.ascontiguousarray(vol[k])).to(dev).float()[None, None]
        theta = torch.zeros(1, 2, 3, device=dev)
        theta[0, 0, 0] = theta[0, 1, 1] = 1.0
        theta[0, 0, 2] = -2.0 * s * cx / W
        theta[0, 1, 2] = -2.0 * s * cy / H
        grid = F.affine_grid(theta, (1, 1, H, W), align_corners=False)
        o = F.grid_sample(t, grid, mode="bilinear", padding_mode="border", align_corners=False)
        out[k] = o[0, 0].round_().clamp_(0, 255).to(torch.uint8).cpu().numpy()
    return out


def _phase_lowpass(vol: np.ndarray, b: float, dev, tile: int = 1024, pad: int = 32) -> np.ndarray:
    """An over-retrieved phase reconstruction (geom_aug.lowpass_3d): H(k) = 1 / (1 + b k^2) in 3-D, k in rad / voxel,
    in tiles of `tile` px with `pad` px of mirrored context (the kernel decays over sqrt(b) px), depth mirrored by up
    to 8 layers; voxels at 0 (no data) stay 0."""
    import torch
    import torch.nn.functional as F

    L, H, W = vol.shape
    pz = min(8, L - 1)
    out = np.empty_like(vol)
    for y0 in range(0, H, tile):
        for x0 in range(0, W, tile):
            ya, yb, xa, xb = max(0, y0 - pad), min(H, y0 + tile + pad), max(0, x0 - pad), min(W, x0 + tile + pad)
            t = torch.from_numpy(np.ascontiguousarray(vol[:, ya:yb, xa:xb])).to(dev).float()
            h, w = t.shape[1:]
            py0, py1, px0, px1 = (min(pad, h - 1), min(pad, h - 1), min(pad, w - 1), min(pad, w - 1))
            xp = F.pad(t[None, None], (px0, px1, py0, py1, pz, pz), mode="reflect")[0, 0]
            Zp, Yp, Xp = xp.shape
            Fq = torch.fft.rfftn(xp)
            fz = torch.fft.fftfreq(Zp, device=dev).view(-1, 1, 1)
            fy = torch.fft.fftfreq(Yp, device=dev).view(1, -1, 1)
            fx = torch.fft.rfftfreq(Xp, device=dev).view(1, 1, -1)
            o = torch.fft.irfftn(Fq / (1 + b * (2 * np.pi) ** 2 * (fz ** 2 + fy ** 2 + fx ** 2)), s=(Zp, Yp, Xp))
            o = o[pz:pz + L, py0:py0 + h, px0:px0 + w]
            o = torch.where(t > 0, o.clamp(1, 255), t)
            iy, ix = y0 - ya, x0 - xa
            out[:, y0:y0 + tile, x0:x0 + tile] = o[:, iy:iy + min(tile, H - y0), ix:ix + min(tile, W - x0)] \
                .round_().to(torch.uint8).cpu().numpy()
            del t, xp, Fq, o
    return out


def _low_resolution(vol: np.ndarray, s: float, dev) -> np.ndarray:
    """The curated graph's low-resolution simulation on the whole render: nearest-exact down to round(n s) along every
    axis (the depth kept at >= 2 layers), trilinear back (_resize3)."""
    L, H, W = vol.shape
    small = []
    for n in (L, H, W):
        m = max(2, int(round(n * s)))
        small.append(np.minimum(np.floor((np.arange(m) + 0.5) * n / m).astype(np.int64), n - 1))
    v = vol[small[0]][:, small[1]][:, :, small[2]]
    return _resize3(np.ascontiguousarray(v), (L, H, W), dev)


def _noise(vol: np.ndarray, std: float, seed: int) -> np.ndarray:
    """Gaussian noise of `std` grey levels (fixed seed), rounded; voxels without data (0) stay 0."""
    rng = np.random.default_rng(int(seed))
    out = vol.astype(np.float32)
    for k in range(vol.shape[0]):
        out[k] += rng.standard_normal(vol.shape[1:], dtype=np.float32) * std
    return np.where(vol > 0, np.clip(np.round(out), 1, 255), 0).astype(np.uint8)


def _equalise(vol: np.ndarray) -> np.ndarray:
    """Global histogram equalisation of the voxels with data (a strong monotone contrast change)."""
    h = np.bincount(vol[vol > 0].ravel(), minlength=256).astype(np.float64)
    c = np.cumsum(h)
    lut = np.clip(np.round(1 + 254 * c / max(c[-1], 1)), 1, 255).astype(np.uint8)
    lut[0] = 0
    return lut[vol]


def _gauss_t(t, sigma: float):
    """A (1, 1, H, W) float tensor smoothed by a Gaussian of `sigma` px (separable, reflected edges), float."""
    import torch
    import torch.nn.functional as F

    r = int(np.ceil(3 * sigma))
    r = min(r, t.shape[-1] - 1, t.shape[-2] - 1)
    g = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32, device=t.device) ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    t = F.conv2d(F.pad(t, (r, r, 0, 0), mode="reflect"), g.view(1, 1, 1, -1))
    return F.conv2d(F.pad(t, (0, 0, r, r), mode="reflect"), g.view(1, 1, -1, 1))


def _layerwise(vol: np.ndarray, fn, dev) -> np.ndarray:
    """fn(layer tensor (1, 1, H, W) float on dev) -> float tensor, every layer, rounded to uint8; no-data stays 0."""
    import torch

    out = np.empty_like(vol)
    for k in range(vol.shape[0]):
        t = torch.from_numpy(np.ascontiguousarray(vol[k])).to(dev).float()[None, None]
        o = fn(t)[0, 0].round_().clamp_(1, 255)
        out[k] = torch.where(t[0, 0] > 0, o, torch.zeros_like(o)).to(torch.uint8).cpu().numpy()
    return out


def _median3(vol: np.ndarray, dev) -> np.ndarray:
    """Each layer through a 3 x 3 median (reflected edges)."""
    import torch
    import torch.nn.functional as F

    out = np.empty_like(vol)
    for k in range(vol.shape[0]):
        t = torch.from_numpy(np.ascontiguousarray(vol[k])).to(dev).float()[None, None]
        u = F.unfold(F.pad(t, (1, 1, 1, 1), mode="reflect"), 3)
        out[k] = u.median(dim=1).values.view(vol.shape[1:]).to(torch.uint8).cpu().numpy()
    return out


def transform(name: str, vol: np.ndarray, mask: np.ndarray, K: int, dev):
    """(volume, mask, surface layer, inverse(map) -> the render's grid) of a view."""
    L, H, W = vol.shape
    if name == "base":
        return vol, mask, K, (lambda m: m)
    if "*" in name:                                                   # a*b: view a, then view b on its result
        a, b = name.split("*", 1)
        v1, m1, K1, inv1 = transform(a, vol, mask, K, dev)
        v2, m2, K2, inv2 = transform(b, v1, m1, K1, dev)
        return v2, m2, K2, (lambda m: inv1(inv2(m)))
    if name == "zr":                                                  # the depth order reversed
        return np.ascontiguousarray(vol[::-1]), mask, L - 1 - K, (lambda m: m)
    if name.startswith("zs"):                                         # zs<f>: the depth read f layers deeper
        return _depth_warp(vol, np.full((H, W), float(name[2:]), np.float32), dev), mask, K, (lambda m: m)
    if name.startswith("nz"):                                         # nz<std>_<seed>: noise
        std, seed = name[2:].split("_")
        return _noise(vol, float(std), int(seed)), mask, K, (lambda m: m)
    if name.startswith("il"):                                         # il<amp>_<seed>: a gain per layer
        amp, seed = name[2:].split("_")
        g = np.exp(float(amp) * np.random.default_rng(int(seed)).standard_normal(L)).astype(np.float32)
        v = np.clip(np.round(vol * g[:, None, None]), 1, 255)
        return np.where(vol > 0, v, 0).astype(np.uint8), mask, K, (lambda m: m)
    if name.startswith("gr"):                                         # gr<amp>_<seed>: a smooth in-plane gain
        amp, seed = name[2:].split("_")
        g = np.exp(float(amp) * _field(H, W, 150, int(seed))[0])
        v = np.clip(np.round(vol * g[None]), 1, 255)
        return np.where(vol > 0, v, 0).astype(np.uint8), mask, K, (lambda m: m)
    if name == "inv":                                                 # the intensities inverted
        return np.where(vol > 0, 256 - vol.astype(np.int16), 0).astype(np.uint8), mask, K, (lambda m: m)
    if name == "eq":
        return _equalise(vol), mask, K, (lambda m: m)
    if name == "med3":
        return _median3(vol, dev), mask, K, (lambda m: m)
    if name.startswith("usm"):                                        # usm<a>_<s>: unsharp mask, Gaussian s px
        a, s = (float(v) for v in name[3:].split("_"))
        return _layerwise(vol, lambda t: t + a * (t - _gauss_t(t, s)), dev), mask, K, (lambda m: m)
    if name.startswith("lcn"):                                        # lcn<s>: local contrast normalisation
        s = float(name[3:])

        def lcn(t):
            m = _gauss_t(t, s)
            sd = _gauss_t((t - m) ** 2, s).clamp(min=1.0).sqrt()
            return 128 + 32 * (t - m) / sd
        return _layerwise(vol, lcn, dev), mask, K, (lambda m: m)
    if name.startswith("bp"):                                         # bp<a>_<s1>_<s2>: + a x band-pass (s1..s2 px)
        a, s1, s2 = (float(v) for v in name[2:].split("_"))
        return (_layerwise(vol, lambda t: t + a * (_gauss_t(t, s1) - _gauss_t(t, s2)), dev), mask, K,
                (lambda m: m))
    if name in GEOMETRY:
        f, inv = GEOMETRY[name]
        return (np.ascontiguousarray(f(vol)), np.ascontiguousarray(f(mask)), K,
                (lambda m: np.ascontiguousarray(inv(m))))
    # the warps of a flattened render (approach D1's training: free rotation, flatten, oblique), inverted on the map
    if name.startswith(("ra", "an", "skx", "sky", "el", "fw")):
        u = None
        if name.startswith("ra"):                                     # ra<deg>: rotation by any angle
            A = _rot(float(name[2:]))
        elif name.startswith("an"):                                   # an<sy>_<sx>: content scaled per axis
            sy, sx = (float(v) for v in name[2:].split("_"))
            A = np.diag([1 / sy, 1 / sx])
        elif name.startswith("skx"):                                  # skx<c>: x' = x + c y
            A = np.array([[1.0, 0.0], [-float(name[3:]), 1.0]])
        elif name.startswith("sky"):                                  # sky<c>: y' = y + c x
            A = np.array([[1.0, -float(name[3:])], [0.0, 1.0]])
        elif name.startswith("el"):                                   # el<length>_<seed>: elastic, 0.07 x length
            length, seed = name[2:].split("_")
            A = np.eye(2)
            u = _elastic(H, W, A, float(length), 0.07 * float(length), int(seed))
        else:                                                         # fw<seed>: flatten_draw(seed), all at once
            p = flatten_draw(int(name[2:]))
            A = _rot(p["deg"]) @ np.array([[1 / p["sy"], 0.0], [p["shear"], 1 / p["sx"]]])
            u = _elastic(H, W, A, p["len"], p["amp"] * p["len"], int(name[2:]))
        v2, m2, inv = _warp_inplane(vol, mask, A, u, dev)
        return v2, m2, K, inv
    if name.startswith("sft"):                                        # sft<n>: the window grid moved by n px
        n = int(name[3:])
        return (np.pad(vol, ((0, 0), (n, 0), (n, 0))), np.pad(mask, ((n, 0), (n, 0))), K,
                (lambda m: np.ascontiguousarray(m[n:, n:])))
    if name.startswith("dw"):                                         # dw<std>_<seed>: the mesh drifts off the face
        std, seed = name[2:].split("_")
        d = float(std) * _field(H, W, 64 / 2.5, int(seed))[0]
        return _depth_warp(vol, d, dev), mask, K, (lambda m: m)
    if name.startswith("rip"):                                        # rip<amp>_<wavelength>: corrugation, at 30 deg
        amp, lam = (float(v) for v in name[3:].split("_"))
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = amp * np.sin(2 * np.pi * (yy * np.sin(np.pi / 6) + xx * np.cos(np.pi / 6)) / lam)
        return _depth_warp(vol, d, dev), mask, K, (lambda m: m)
    if name.startswith("ob"):                                         # ob<direction>_<deg>: tilt in any direction
        direction, deg = (float(v) for v in name[2:].split("_"))
        return _oblique(vol, K, deg, direction, dev), mask, K, (lambda m: m)
    if name.startswith("pg"):                                         # pg<b>: phase low-pass
        return _phase_lowpass(vol, float(name[2:]), dev), mask, K, (lambda m: m)
    if name.startswith("lr"):                                         # lr<s>: low resolution
        return _low_resolution(vol, float(name[2:]), dev), mask, K, (lambda m: m)
    if name.startswith("gi"):                                         # gi<g>: gamma from the bright end
        g = float(name[2:])
        lut = np.clip(np.round(255 * (1 - (1 - np.arange(256) / 255) ** g)), 0, 255).astype(np.uint8)
        return lut[vol], mask, K, (lambda m: m)
    if name.startswith("gamma"):
        return _gamma(vol, float(name[5:])), mask, K, (lambda m: m)
    if name.startswith("zblur"):
        return _zblur(vol, float(name[5:]), dev), mask, K, (lambda m: m)
    if name.startswith("sharp"):
        return _sharp(vol, float(name[5:]), dev), mask, K, (lambda m: m)
    if name.startswith(("shx", "shy")):
        return _shear(vol, K, float(name[3:]), name[2], dev), mask, K, (lambda m: m)
    if name.startswith("dz"):
        return vol, mask, K + int(name[2:]), (lambda m: m)
    if name.startswith("blur"):
        return _blur(vol, float(name[4:]), dev), mask, K, (lambda m: m)
    if name.startswith(("xy", "rs")):
        fz, fy = (1.0, float(name[2:])) if name.startswith("xy") else (float(v) for v in name[2:].split("_"))
        shp = (max(MIN_DEPTH, int(round(L * fz))), int(round(H * fy)), int(round(W * fy)))
        v2 = _resize3(vol, shp, dev)
        m2 = _resize2(mask.astype(np.float32), shp[1:], "nearest") > 0.5
        K2 = int(round((K + 0.5) * shp[0] / L - 0.5))
        return v2, m2, K2, (lambda m: _resize2(m, (H, W)))
    raise ValueError(f"unknown view {name!r}")


# ------------------------------------------------------------------------------------------------- models
def soup(paths: list[str], dst: Path, weights: list[float] | None = None) -> Path:
    """The average of the checkpoints' float weights (uniform, or `weights`), each checkpoint's weights being those
    the official loader reads (its weight average "ema_model" when present, else "model"); written as "model" with
    the first checkpoint's configuration and step."""
    import torch

    dst = Path(dst)
    if dst.exists():
        return dst
    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    states = [c.get("ema_model") or c["model"] for c in cks]
    w = [1.0 / len(cks)] * len(cks) if weights is None else [float(x) / sum(weights) for x in weights]
    sd = {}
    for k, v in states[0].items():
        sd[k] = sum(wi * st[k].double() for wi, st in zip(w, states)).to(v.dtype) if v.is_floating_point() else v
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    torch.save({k: cks[0][k] for k in ("config", "step") if k in cks[0]} | {"model": sd}, tmp)
    tmp.replace(dst)
    log(f"weight average of {len(paths)} checkpoints ({', '.join(f'{x:g}' for x in w)}) -> {dst}")
    return dst


def load_model(spec: dict, dev) -> dict:
    import torch

    from vesuvius.ink_detection.inference.infer import configure_model

    path = soup(spec["paths"], Path(spec["soup"]), spec.get("weights")) if spec.get("paths") else Path(spec["path"])
    arch = spec.get("arch")
    if arch:                                       # the 1667 network: make_model builds it while ENV names it
        import ink9um_r3d as r3d

        os.environ[r3d.ENV] = arch
        if not getattr(r3d, "_installed", False):
            r3d.install()
            r3d._installed = True
    try:
        cm = configure_model(argparse.Namespace(checkpoint=path, amp_dtype="auto"))
    finally:
        if arch:
            os.environ.pop(r3d.ENV, None)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True          # fixed window shapes: let cuDNN pick the fastest kernels
    return {**spec, "checkpoint": str(path), "model": cm.model.to(dev).eval(), "patch": int(cm.patch_size),
            "depth": int(cm.input_depth), "pre": cm.preprocessing, "amp": cm.amp_dtype}


# ------------------------------------------------------------------------------------------------- windows on the GPU
def gather(slab, yx, P: int):
    """The windows (B × Z × P × P, uint8) whose top-left corners are yx (B × 2) from slab (Z × (H + P) × (W + P), the
    render's layers zero-padded below and right, as the official reader pads windows beyond the edge)."""
    import torch

    r = torch.arange(P, device=slab.device)
    y = (yx[:, 0][:, None, None] + r[None, :, None]).expand(-1, P, P)
    x = (yx[:, 1][:, None, None] + r[None, None, :]).expand(-1, P, P)
    return slab[:, y, x].permute(1, 0, 2, 3).contiguous()


def _order(cum, k):
    """The k-th smallest value (0-based; k: B × 1) of each row's histogram, given its cumulative counts (B × 256)."""
    return __import__("torch").searchsorted(cum, k, right=True).squeeze(1)


def normalize_robust(win):
    """vesuvius.image_proc.intensity.normalization.normalize_robust (the official `tifxyz_robust` window
    preprocessing) for uint8 windows (B × ...), every window at once and exactly: its values are integers 0–255, so each
    percentile and median is an order statistic read from the window's 256-bin histogram (numpy's linear interpolation
    between neighbours). Clip to the 1st / 99th percentile, subtract the median, divide by 1.4826 × MAD (fallback: the
    standard deviation, then half the percentile span, then 1). Float32 out."""
    import torch

    B = win.shape[0]
    flat = win.reshape(B, -1)
    n = flat.shape[1]
    dev = win.device
    cnt = torch.zeros(B, 256, dtype=torch.long, device=dev)
    cnt.scatter_add_(1, flat.long(), torch.ones_like(flat, dtype=torch.long))
    cum = cnt.cumsum(1)
    v = torch.arange(256, device=dev, dtype=torch.float64)

    def kth(c, values, k: int):
        i = _order(c, torch.full((B, 1), k, dtype=torch.long, device=dev))
        return values.gather(1, i[:, None]).squeeze(1) if values.dim() == 2 else values[i]

    def pct(q: float):
        pos = q / 100 * (n - 1)
        lo = int(np.floor(pos))
        a, b = kth(cum, v, lo), kth(cum, v, min(lo + 1, n - 1))
        t = pos - lo
        return torch.where(torch.full_like(a, t) >= 0.5, b - (b - a) * (1 - t), a + (b - a) * t)

    lower, upper = pct(1.0), pct(99.0)
    m1, m2 = (n - 1) // 2, n // 2
    med = (kth(cum, v, m1).clamp(lower, upper) + kth(cum, v, m2).clamp(lower, upper)) / 2
    dev_v = (v[None].clamp(lower[:, None], upper[:, None]) - med[:, None]).abs()        # |clipped - median| per value
    d_sorted, perm = dev_v.sort(1)
    c_sorted = cnt.gather(1, perm).cumsum(1)
    mad = (kth(c_sorted, d_sorted, m1) + kth(c_sorted, d_sorted, m2)) / 2
    scaled = 1.4826 * mad
    mean = (cnt * v).sum(1) / n
    std = torch.sqrt((cnt * (v[None] - mean[:, None]) ** 2).sum(1) / n)
    half_span = (upper - lower).abs() / 2
    fallback = torch.where(std >= 1e-6, std, torch.where(half_span >= 1e-6, half_span, torch.ones_like(std)))
    scaled = torch.where(torch.isfinite(scaled) & (scaled >= 1e-6), scaled, fallback)
    shape = (B,) + (1,) * (win.dim() - 1)
    lo32, hi32 = lower.float().view(shape), upper.float().view(shape)
    out = (torch.minimum(torch.maximum(win.float(), lo32), hi32) - med.float().view(shape)) / scaled.float().view(shape)
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def preprocess(win, pre: str):
    """The official flat preprocessing of uint8 windows (`normalize_flat_patch`), on the GPU."""
    if pre == "tifxyz_robust":
        return normalize_robust(win)
    if pre == "divide_255":
        return win.float() * (1.0 / 255.0)
    raise ValueError(f"unsupported preprocessing {pre!r}")


# ------------------------------------------------------------------------------------------------- one pass
def accumulate(acc, yx, values, width: int) -> None:
    """acc (flat canvas of `width` columns) += each window's values (B × P × P) at its top-left corner yx (B × 2), as
    one scatter-add. The canvas is P rows and columns larger than the image, so the part of an edge window beyond the
    image (the official code drops it) lands outside the image and is cropped."""
    import torch

    B, P = values.shape[0], values.shape[-1]
    off = (torch.arange(P, device=values.device)[:, None] * width + torch.arange(P, device=values.device)[None, :])
    idx = (yx[:, 0] * width + yx[:, 1])[:, None, None] + off[None]
    acc.index_add_(0, idx.reshape(-1), values.reshape(B * P * P))


def one_pass(models: list[dict], vol: np.ndarray, mask: np.ndarray, K: int, reverse: bool, batch: int,
             dev) -> list[np.ndarray]:
    """Every model of `models` (one window size, depth and preprocessing) over the render in one depth direction, each
    batch through all of them: their probability maps (H × W float32, 0 outside the mask). The window's layers sit on
    the GPU; windows are cut, normalised and blended there."""
    import torch

    from vesuvius.ink_detection.inference.infer import (compute_importance_map_2d, iter_blocks,
                                                        logits_to_probabilities, resolve_patch_stride)

    m0 = models[0]
    patch, depth, pre = m0["patch"], m0["depth"], m0["pre"]
    L, H, W = vol.shape
    lo = K - depth // 2
    if lo < 0 or lo + depth > L:
        raise ValueError(f"window {lo}:{lo + depth} outside the render's {L} layers")
    layers = np.arange(lo, lo + depth)
    if reverse:
        layers = layers[::-1].copy()
    blocks = iter_blocks((H, W), patch, resolve_patch_stride(patch_size=patch, overlap=OVERLAP, explicit_stride=None),
                         mask, (1, 1))
    corners = torch.tensor([[b.y0, b.x0] for b in blocks], dtype=torch.long, device=dev).reshape(-1, 2)
    slab = torch.zeros((depth, H + patch, W + patch), dtype=torch.uint8, device=dev)
    slab[:, :H, :W] = torch.from_numpy(np.ascontiguousarray(vol[layers])).to(dev)
    hann = compute_importance_map_2d(patch_size=(patch, patch), mode="hann").to(dev).float()
    Wc = W + patch
    acc = [torch.zeros((H + patch) * Wc, device=dev) for _ in models]
    wsum = torch.zeros((H + patch) * Wc, device=dev)
    with torch.inference_mode():
        for i in range(0, len(corners), batch):
            yx = corners[i:i + batch]
            win = gather(slab, yx, patch)
            keep = win.flatten(1).amax(1) > 0                   # windows without data are skipped, as officially
            if not bool(keep.any()):
                continue
            win, yx = win[keep], yx[keep]
            x = preprocess(win, pre)[:, None]
            del win
            accumulate(wsum, yx, hann.expand(x.shape[0], patch, patch), Wc)
            for a, m in zip(acc, models):
                with torch.autocast("cuda", dtype=m["amp"]):
                    p = logits_to_probabilities(m["model"](x), image_hw=(patch, patch)).float()[:, 0]
                accumulate(a, yx, p * hann, Wc)
    maskt = torch.from_numpy(mask).to(dev)
    w = wsum.view(H + patch, Wc)[:H, :W]
    out = []
    for a in acc:
        p = torch.where((w > 1e-6) & maskt, a.view(H + patch, Wc)[:H, :W] / w.clamp_min(1e-6), torch.zeros_like(w))
        out.append(p.clamp_(0, 1).cpu().numpy())
    return out


# ------------------------------------------------------------------------------------------------- job
def _zarr(path: Path) -> np.ndarray:
    import zarr

    return np.asarray(zarr.open_array(str(path), mode="r")[:])


def _mask(rd: Path) -> np.ndarray:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    return np.asarray(Image.open(rd / "valid.png")) > 0


def _run_path(p) -> str:
    """A fine-tune checkpoint's place within its run, <run folder>/run/<file>: the same on every machine (a box's
    /workspace/... and a Windows copy of one run match)."""
    return "/".join(Path(str(p).replace("\\", "/")).parts[-3:])


def _identity(m: dict) -> dict:
    """What a model's maps were made from: a stored map is reused only when this matches. A fine-tune's checkpoint is
    its place within its run, size and time (a re-made iteration writes the same file again; a run fetched to another
    machine keeps all three, so the maps made with it there are reused). A model of the model repo ("stored": setup.sh
    checks its file against the repo's SHA256SUMS) is the same file on every machine, so its name and size identify it:
    its maps made on one machine are reused on another (e.g. a stored iteration 0)."""
    ck = Path(m["checkpoint"])
    if m.get("stored"):
        who = {"checkpoint_name": ck.name}
    else:
        who = {"checkpoint_run": _run_path(ck), "checkpoint_mtime": int(ck.stat().st_mtime)}
    rec = {**who, "checkpoint_bytes": ck.stat().st_size, "views": list(m["views"]), "directions": list(m["directions"])}
    if OVERLAP != 0.5:                                    # a denser tiling is another reading
        rec["overlap"] = OVERLAP
    return rec


def _keys(m: dict) -> set[str]:
    """The maps a model's reading needs: <view> (forward) and <view>|r (depth-reversed)."""
    return {v + ("|r" if d == "r" else "") for v in m["views"] for d in m["directions"]}


def _stored(out: Path, m: dict) -> set[str]:
    """The maps of this model already in <out>/<id>.npz that can be reused: those made from the same checkpoint
    (_identity, its views and directions aside), so a reading with more views or directions computes only the
    missing ones."""
    j = out / f"{m['id']}.json"
    if not (out / f"{m['id']}.npz").exists() or not j.exists():
        return set()
    rec = json.loads(j.read_text())
    rec["checkpoint_name"] = Path(rec.get("checkpoint", "")).name
    rec["checkpoint_run"] = _run_path(rec.get("checkpoint", ""))
    if not all(rec.get(k) == v for k, v in _identity(m).items() if k not in ("views", "directions")):
        return set()
    if "maps" not in rec:
        with np.load(out / f"{m['id']}.npz") as z:
            return set(z.files)
    return set(rec["maps"])


COMPRESS = 0          # job "compress": deflate level of the npz (0: uncompressed, the default: these stay on the
                      # machine and zlib took ~1 min a sheet; 1: fast, for renders that are mostly empty canvas)


def _savez(path: Path, maps: dict, level: int) -> None:
    """np.savez, or with `level` an npz deflated at that level (np.load reads both)."""
    if not level:
        np.savez(path, **maps)
        return
    import io
    import zipfile

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=level) as zf:
        for k, v in maps.items():
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.asanyarray(v), allow_pickle=False)
            zf.writestr(k + ".npy", buf.getvalue())


def run_render(r: dict, models: list[dict], batch: int, dev) -> None:
    import torch

    out = Path(r["out"])
    have = {m["id"]: _stored(out, m) & _keys(m) for m in models}
    todo = [m for m in models if not _keys(m) <= have[m["id"]]]
    if not todo:
        return
    if any(have[m["id"]] for m in todo):
        log(f"{r['id']}: reusing " + ", ".join(f"{m['id']} {sorted(have[m['id']])}" for m in todo if have[m["id"]]))
    t0 = time.time()
    sec = {"read": 0.0, "view": 0.0, "passes": 0.0, "back": 0.0, "save": 0.0}
    rd = Path(r["dir"])
    vol, mask = _zarr(rd / "surface.zarr"), _mask(rd)
    K = int(r["surface_layer"])
    native, back = mask, (lambda m: m)
    scale = float(r.get("scale", 1.0))
    if scale != 1.0:                                   # another voxel size: every axis resampled, the maps taken back
        vol, mask, K, back = transform(f"rs{scale}_{scale}", vol, mask, K, dev)
    sec["read"] = time.time() - t0
    maps: dict[str, dict] = {m["id"]: {} for m in todo}

    def need(m: dict, view: str, d: str) -> bool:
        return d in m["directions"] and view + ("|r" if d == "r" else "") not in have[m["id"]]

    views = list(dict.fromkeys(v for m in todo for v in m["views"] if need(m, v, "f") or need(m, v, "r")))
    windows = 0
    for view in views:
        t = time.time()
        v2, m2, K2, inv = transform(view, vol, mask, K, dev)
        sec["view"] += time.time() - t
        groups: dict[tuple, list] = {}
        for m in todo:
            if view in m["views"]:
                groups.setdefault((m["patch"], m["depth"], m["pre"]), []).append(m)
        for (patch, _, _), members in groups.items():
            bs = max(1, int(batch * (128 / patch) ** 2))                     # the same pixels per batch
            for d in ("f", "r"):
                users = [m for m in members if need(m, view, d)]
                if not users:
                    continue
                t = time.time()
                ps = one_pass(users, v2, m2, K2, d == "r", bs, dev)
                sec["passes"] += time.time() - t
                t = time.time()
                for m, p in zip(users, ps):
                    p = np.clip(back(inv(p)), 0, 1)
                    maps[m["id"]][view + ("|r" if d == "r" else "")] = np.where(native, p, 0).astype(np.float16)
                sec["back"] += time.time() - t
                windows += 1
        del v2, m2
        torch.cuda.empty_cache()
    t = time.time()
    out.mkdir(parents=True, exist_ok=True)
    for m in todo:
        if have[m["id"]]:                                # the reused maps join the new ones in one file
            with np.load(out / f"{m['id']}.npz") as z:
                maps[m["id"]] = {**{k: z[k] for k in have[m["id"]]}, **maps[m["id"]]}
        tmp = out / f"{m['id']}.part.npz"
        _savez(tmp, maps[m["id"]], COMPRESS)
        tmp.replace(out / f"{m['id']}.npz")
        (out / f"{m['id']}.json").write_text(json.dumps({
            "model": m["id"], "checkpoint": m["checkpoint"], **_identity(m), "soup_of": m.get("paths"),
            "window_px": m["patch"], "layers": m["depth"], "maps": sorted(maps[m["id"]]),
            **({"render_scale": scale} if scale != 1.0 else {}),
            "seconds_render_all_models": round(time.time() - t0, 1)}, indent=1))
    sec["save"] = time.time() - t
    log(f"{r['id']}: {vol.shape[1]} x {vol.shape[2]} px" + (f" (scale {scale:g})" if scale != 1.0 else "")
        + f", {len(todo)} models, {windows} tilings, "
        f"{time.time() - t0:.0f} s (" + ", ".join(f"{k} {v:.0f}" for k, v in sec.items()) + ")")


def main(job_path: str) -> int:
    import torch

    global OVERLAP, COMPRESS
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    OVERLAP = float(job.get("overlap", 0.5))
    COMPRESS = int(job.get("compress", 0))
    dev = torch.device("cuda")
    models = [load_model(m, dev) for m in job["models"]]
    log(f"{len(models)} models loaded: " + ", ".join(f"{m['id']} ({m['patch']} px)" for m in models))
    for i, r in enumerate(job["renders"], 1):
        run_render(r, models, int(job.get("batch_size", 64)), dev)
        log(f"{i}/{len(job['renders'])} renders done")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
