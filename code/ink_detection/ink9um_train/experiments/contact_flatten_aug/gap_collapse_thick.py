"""The reference for the online contact augmentation, and the mini set the verification scripts use: labelled items
with their REAL next winding moved in, from thick renders (the item's surface re-rendered with extra depth on both
sides, depth_search.py's format: /workspace/de/thick/<part>.zarr + .json).

The repository's synthetic-compaction method (surface_detection/synth/synth_merge.py `gap_collapse`: shrink the AIR
runs along the cross-sheet axis by a smooth field, per-column cumulative warp, the displacement smoothed in-plane; real
voxels are moved) adapted to ink items:
- the cross-sheet axis is the stack's depth, so no axis search and no instance mask;
- the warp is ANCHORED at the mesh plane: the written sheet stays; air in front of it (toward the scroll axis) is
  shrunk, so the real next winding (and the ones after it) slide toward the written face ("back": the same behind);
- the written sheet's own face is never touched: collapsing starts at the first true-air plane in front of it;
- it runs on the thick renders' fine planes (2.4 um for the fine scans, 9.362 / 4 um for the survey scans) and the
  result is then brought to the item's format (4-plane means / every 4th plane), so the partial volume of a narrow gap
  comes out of the pooling; the labels are 2-D on the written surface and do not move.

Why it is only the reference, not the training augmentation: it needs the training surfaces re-rendered from the CT
with ~100 um of extra depth (the corpus has +-100 um), and it moves only the windings that happen to be there. The
online augmentation (src/ink9um_train/geom_aug.py) needs no re-render; verify_items.py checks it against this.

    python gap_collapse_thick.py --de /workspace/de --out /workspace/geom/mini
writes <out>/<part>/{base, k050, k025, k000, k000s}/{surface.zarr, valid.png}, labels.npz, ink.png, supervision.png
(k = the share of each air run kept; k000s also strips the neighbour's dim skin).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import zarr
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ALIGNED_PAD, COARSE_PAD, PREP_START, PREP_PLANES = 41, 14, 13, 84
DOSE = (("k050", 0.5, False), ("k025", 0.25, False), ("k000", 0.0, False), ("k000s", 0.0, True))

def centre(path):
    a = zarr.open(str(path), mode="r")
    a = a["0"] if hasattr(a, "keys") and "0" in a else a
    return np.asarray(a[a.shape[0] // 2])


def otsu(sample: np.ndarray) -> float:
    h, e = np.histogram(sample, bins=256, range=(0, 255))
    p = h / max(h.sum(), 1)
    w = np.cumsum(p)
    mu = np.cumsum(p * (e[:-1] + 0.5))
    mt = mu[-1]
    s = (mt * w - mu) ** 2 / np.maximum(w * (1 - w), 1e-9)
    return float(e[int(np.argmax(s))] + 0.5)


def _gauss1(sigma):
    r = max(1, int(np.ceil(3 * sigma)))
    g = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32) ** 2 / (2 * sigma ** 2))
    return (g / g.sum()).to(DEV), r


def smooth_plane(t, sigma):
    """(n, h, w) smoothed in-plane (reflect)."""
    g, r = _gauss1(sigma)
    r2 = min(r, t.shape[1] - 1, t.shape[2] - 1)
    g = g[r - r2:r + r2 + 1]
    g = g / g.sum()
    x = t[:, None]
    x = F.conv2d(F.pad(x, (r2, r2, 0, 0), mode="reflect"), g.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r2, r2), mode="reflect"), g.view(1, 1, -1, 1))
    return x[:, 0]


def smooth_depth(t, sigma):
    g, r = _gauss1(sigma)
    x = t.permute(1, 2, 0).reshape(-1, 1, t.shape[0])
    x = F.conv1d(F.pad(x, (r, r), mode="replicate"), g.view(1, 1, -1))
    return x.reshape(t.shape[1], t.shape[2], t.shape[0]).permute(2, 0, 1)


def collapse(thick: np.ndarray, a0: int, out_planes: np.ndarray, keep, air_thr: float, *, back=None, skin_thr=None,
             guard_front: int = 4, guard_back: int = 12, sigma_plane: float = 8.0, band: int = 160) -> np.ndarray:
    """thick (n, h, w) uint8, the written sheet's mesh at plane a0. Returns float32 (len(out_planes), h, w): the planes
    `out_planes` of the collapsed stack. keep / back: scalar or (h, w) in [0, 1] (back None: nothing behind moves).
    guard_*: planes next to the mesh that never count as collapsible (the sheet itself). skin_thr: see the header."""
    n, H, W = thick.shape
    out = np.zeros((len(out_planes), H, W), np.float32)
    q = torch.as_tensor(np.asarray(out_planes, np.float32), device=DEV)
    ks = torch.arange(n, device=DEV).view(n, 1, 1)
    pad = int(np.ceil(3 * sigma_plane))
    cthr = air_thr if skin_thr is None else skin_thr
    for y0 in range(0, H, band):
        y1 = min(H, y0 + band)
        ya, yb = max(0, y0 - pad), min(H, y1 + pad)                # context rows for the in-plane smoothing
        v = torch.from_numpy(np.ascontiguousarray(thick[:, ya:yb])).to(DEV).float()
        vs = smooth_depth(smooth_plane(v, 1.0), 1.0)
        air = vs < air_thr
        low = vs < cthr
        del vs

        def fld(k):
            if np.ndim(k) == 0:
                return torch.full((1, yb - ya, W), float(k), device=DEV)
            return torch.from_numpy(np.ascontiguousarray(np.asarray(k, np.float32)[ya:yb])).to(DEV)[None]

        step = torch.ones_like(v)
        started = torch.cumsum((air & (ks >= a0 + guard_front)).to(torch.int16), 0) > 0   # from the first true air on
        step = torch.where(started & low, fld(keep).expand_as(v), step)
        if back is not None:
            sb = torch.flip(torch.cumsum(torch.flip(air & (ks <= a0 - guard_back), [0]).to(torch.int16), 0), [0]) > 0
            step = torch.where(sb & low, fld(back).expand_as(v), step)
            del sb
        del started, air, low
        d = step - 1.0                                              # <= 0 where the air shrinks
        del step
        # displacement from the anchor outward: u(k) = sum_{a0 < j <= k} d(j) in front (content moves toward the
        # anchor: negative), u(k) = -sum_{k <= j < a0} d(j) behind (positive)
        cf = torch.cumsum(d, 0)
        u = cf - cf[a0:a0 + 1]
        del cf
        cb = torch.flip(torch.cumsum(torch.flip(d, [0]), 0), [0])   # sum_{j >= k} d(j)
        u = torch.where(ks >= a0, u, -(cb - cb[a0:a0 + 1]))
        del cb, d
        u = smooth_plane(u, sigma_plane)                            # laminarity: no column-to-column sawtooth
        r0, hb = y0 - ya, y1 - y0
        op = (u[:, r0:r0 + hb] + ks.float()).permute(1, 2, 0).reshape(hb * W, n).contiguous()
        vv = v[:, r0:r0 + hb].permute(1, 2, 0).reshape(hb * W, n).contiguous()
        del u, v
        op, _ = torch.cummax(op, 1)                                 # monotone (numerical safety)
        qq = q.view(1, -1).expand(hb * W, -1).contiguous()
        idx = torch.searchsorted(op, qq).clamp(1, n - 1)
        o1 = torch.gather(op, 1, idx)
        o0 = torch.gather(op, 1, idx - 1)
        w = ((qq - o0) / (o1 - o0).clamp(min=1e-4)).clamp(0, 1)
        src = (idx - 1).float() + w                                 # the (fractional) source plane of each output plane
        s0 = src.floor().long().clamp(0, n - 1)
        s1 = (s0 + 1).clamp(max=n - 1)
        ws = src - s0.float()
        res = torch.gather(vv, 1, s0) * (1 - ws) + torch.gather(vv, 1, s1) * ws
        out[:, y0:y1] = res.reshape(hb, W, len(out_planes)).permute(2, 0, 1).cpu().numpy()
        del op, qq, idx, o0, o1, w, src, vv, s0, s1, ws, res
    torch.cuda.empty_cache()
    return out


def field(shape, rng, sigma=30.0, lo=0.0, hi=1.0, power=1.5):
    """A smooth random keep map in [lo, hi] (the repo's spatial field: Gaussian-filtered noise, min-max scaled);
    power > 1 gives more area to the collapsed end."""
    h, w = shape
    z = torch.from_numpy(rng.random((1, 1, h // 8 + 2, w // 8 + 2)).astype(np.float32)).to(DEV)
    g, r = _gauss1(max(sigma / 8, 0.8))
    z = F.conv2d(F.pad(z, (r, r, 0, 0), mode="reflect"), g.view(1, 1, 1, -1))
    z = F.conv2d(F.pad(z, (0, 0, r, r), mode="reflect"), g.view(1, 1, -1, 1))
    z = F.interpolate(z, size=(h, w), mode="bilinear", align_corners=False)[0, 0]
    z = (z - z.min()) / (z.max() - z.min() + 1e-6)
    return (lo + (hi - lo) * z ** power).cpu().numpy()


def item_format(kind: str, planes: np.ndarray) -> np.ndarray:
    if kind == "aligned":                                           # the official preparer: rounded 4-plane means
        return np.rint(planes.reshape(PREP_PLANES // 4, 4, *planes.shape[1:]).mean(1)).astype(np.uint8)
    return np.rint(planes).astype(np.uint8)                         # survey: the planes as they are


def geometry(kind: str):
    """(anchor plane, the thick planes the item's layers are made of, surface layer)."""
    if kind == "aligned":
        return ALIGNED_PAD + 54, ALIGNED_PAD + PREP_START + np.arange(PREP_PLANES), 10
    # survey: 4 thick planes per item plane; item plane i = thick 4 (i + PAD); the mesh at 13.5 of 28
    return 4 * COARSE_PAD + 54, 4 * (COARSE_PAD + np.arange(28)), 14


def labels_for(rec: dict, D: Path):
    """(ink, sup, scored) on the thick part's box: scored = the held-out pixels the sentinel scores; sup = every
    labelled pixel of the item there (for training in this diagnosis)."""
    by, _, bx, _ = rec["box_yx"]
    ry0, ry1, rx0, rx1 = rec["render_box_on_part"]
    sl = (slice(by + ry0, by + ry1), slice(bx + rx0, bx + rx1))
    src = rec["source"]
    if rec["kind"] == "coarse":
        obj = "PHerc0139" if "0139" in src else "PHerc0814"
        d = D / "coarse" / obj / src
        z = np.load(D / "test/blocks" / src / "labels.npz")
        sup = (centre(d / f"{src}_supervision_mask.zarr") > 0) | z["scored"]
        ink = ((centre(d / f"{src}_inklabels.zarr") > 0) | z["ink"]) & sup
        return ink[sl], sup[sl], z["scored"][sl]
    d = D / "labels/aligned-scrollprizeorg-21slices" / src
    sup = centre(d / f"{src}_supervision_mask.zarr") > 0
    ink = centre(d / f"{src}_inklabels.zarr") > 0
    if src == "phercparis4-w02":
        return (ink & sup)[sl], sup[sl], sup[sl]
    reg = centre(D / "official_validation" / src / f"{src}_validation_mask.zarr") > 0
    return (ink & (sup | reg))[sl], (sup | reg)[sl], reg[sl]


def write_render(rd: Path, v: np.ndarray, valid: np.ndarray):
    rd.mkdir(parents=True, exist_ok=True)
    z = zarr.open_array(str(rd / "surface.zarr"), mode="w", shape=v.shape, chunks=(v.shape[0], 256, 256), dtype="uint8")
    z[:] = v
    Image.fromarray(valid.astype(np.uint8) * 255).save(rd / "valid.png")


def build(de: Path, out: Path):
    from scipy import ndimage

    D = de / "data"
    for j in sorted((de / "thick").glob("*.json")):
        rec = json.loads(j.read_text())
        if rec["kind"] not in ("aligned", "coarse"):
            continue
        pid = rec["part"]
        thick = np.asarray(zarr.open_array(str(de / "thick" / f"{pid}.zarr"), mode="r")[:])
        a0, planes, K = geometry(rec["kind"])
        ink, sup, scored = labels_for(rec, D)
        if thick.shape[1] * thick.shape[2] > 3200 * 3200:           # the largest Paris 4 part: its densest window
            dens = ndimage.uniform_filter(sup[::8, ::8].astype(np.float32), size=3000 // 8, mode="constant")
            cy, cx = (int(c) * 8 for c in np.unravel_index(int(np.argmax(dens)), dens.shape))
            y0 = int(np.clip(cy - 1500, 0, max(0, thick.shape[1] - 3000)))
            x0 = int(np.clip(cx - 1500, 0, max(0, thick.shape[2] - 3000)))
            thick = np.ascontiguousarray(thick[:, y0:y0 + 3000, x0:x0 + 3000])
            ink, sup, scored = (a[y0:y0 + 3000, x0:x0 + 3000] for a in (ink, sup, scored))
        mz = (thick == 0).any(0)                                    # masked-scan zeros on some plane: not papyrus
        sm = thick[a0 - 40:a0 + 40:4, ::6, ::6]
        sm = sm[sm > 0]
        thr = otsu(sm)
        skin = thr + 0.5 * (float(np.median(sm[sm > thr])) - thr)
        base = item_format(rec["kind"], thick[planes].astype(np.float32))
        valid = (base[K] > 0) & ~mz
        sup, scored = sup & valid, scored & valid
        ink = ink & sup
        od = out / pid
        od.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(od / "labels.npz", ink=ink & scored, scored=scored, K=K)
        Image.fromarray(ink.astype(np.uint8) * 255).save(od / "ink.png")
        Image.fromarray(sup.astype(np.uint8) * 25).save(od / "supervision.png")
        write_render(od / "base", base, valid)
        for name, keep, strip in DOSE:
            v = item_format(rec["kind"], collapse(thick, a0, planes, keep, thr, skin_thr=skin if strip else None))
            write_render(od / name, v, valid)
        print(f"{pid:32s} {rec['kind']:7s} thick {thick.shape} air<{thr:.0f} skin<{skin:.0f} -> {base.shape} K {K}; "
              f"labelled {int(sup.sum())} px, ink {int(ink.sum())}, scored {int(scored.sum())}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--de", default="/workspace/de", help="the depth-search archive: data/ and thick/")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    build(Path(a.de), Path(a.out))
