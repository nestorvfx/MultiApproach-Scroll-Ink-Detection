"""The geometric, contact and ink augmentations approach D1 was trained with (ink9um_train's `INK9UM_GEOM_AUG=default`),
vendored from ../ink_detection/ink9um_train/src/ink9um_train/geom_aug.py (this project's own code), unchanged. The
fine-tune uses it with `finetune_geom_aug: default` (or `--geom-aug default`) on top of `--augmentation curated`:
ink9um_job.py installs it on the curated graph's GpuAugment (class-level, before the trainer runs). The description
below is the original's; experiments/contact_flatten_aug/README.md (in ink9um_train) holds its evidence and its mix.

Training augmentations for ink detection beyond the curated graph: the ink's contrast (sign and strength), contact
with the neighbouring windings, the scan's resolution (an over-retrieved phase reconstruction, a depth-only blur), the
scale (voxel size, the writing's size, the sheet's thickness), the distortions of a flattened mesh render, oblique
sampling, and (off by default) a local scan-quality field. Opt-in: INK9UM_GEOM_AUG=<spec> (train.py), where <spec> is "default", a JSON file or a JSON
string; without it nothing changes. Design, physics and verification: experiments/contact_flatten_aug/README.md.

Both run on the GPU on the raw uint8 batch, before the curated graph's normalisation (augment.GpuAugment.__call__,
patched at class level by `install`), and both keep the labels true.

CONTACT. In a scroll's interior the next winding lies against the written face; the training corpus almost never shows
it (gap openness 0.87-0.94, contact 2-6 % of the labelled area), and where it does the stored models lose a third to
two thirds of the ink they find (the same sheets with the real next winding moved in, synthetic). Here a real papyrus sheet from another window of the batch (the donor) is laid against
the written sheet, conformal to it, at a gap g(y, x) that varies smoothly across the window:
- in front (toward the scroll axis) the donor's back face (verso) meets the written face; behind, the donor's front
  face (recto, possibly inked) meets the written sheet's verso, as the outer winding does in a rolled scroll (the ink
  is on the inner side of every winding);
- g (between the two half-level surfaces) runs from -0.5 (fused: no dip between the sheets) to a few layers of air;
  outside a smooth coverage patch the donor stays where the window's own neighbour was, so it peels away continuously;
- the donor's intensities are mapped onto the window's air / papyrus levels; donors are paired by noise level; half
  of the donors are first packed the same way against a second donor, so several windings lie in contact;
- the written sheet is never touched: from its body to where it first falls below 30 % of the way from air to papyrus
  (per pixel, full resolution: the face with a faint ink layer on it) every voxel is the original, as the reference
  (real neighbours moved in by collapsing air only) keeps every non-air voxel; in the seam the two sheets' blurred edges add above air, as two adjacent objects do in CT
  (partial volume), capped at the papyrus level; beyond the seam the donor replaces the window's own farther neighbour
  (a first version that took the maximum of the two over the written face washed out the ink: the stored models fell
  to AUC 0.58 where the real neighbour moved in gives 0.78; experiments/contact_flatten_aug/README.md);
- optionally the seam gets a thin depth blur with its noise restored (two sheets fused within the point spread);
- the labels do not change, and contact is drawn independently of them.

FLATTEN. Scale, three decoupled axes resampled at once: the voxel size in all three dimensions (core content 0.8-1.25x:
a 9.6 um item read as a 7.7-12 um scan; tail 0.65-1.55x), the writing's and fibres' size in-plane only (core
0.87-1.15x, tail 0.7-1.42x) and the sheet's thickness in depth only (core 0.8-1.25x, tail 0.62-1.6x), their products kept
within 0.6-1.6x; past the window's edges (in-plane and in depth) a zoom-out shows mirrored papyrus, and the
mirrored ring of an in-plane zoom-out is not supervised. What a flattened mesh render does to the papyrus,
label-preserving: an anisotropic scale and shear, a
smooth elastic displacement (positive Jacobian), stretch / compression bands (a strained or folded strip of the mesh);
along depth a smooth offset field, a tilt and fibre-scale ripples (a mesh that drifts off the face or does not follow
the sheet's corrugation). The image and the labels move with the same in-plane map (labels nearest; past the window's
edge both are mirrored, so nothing is smeared and the supervision stays); depth changes leave the 2-D labels as they
are. Windows partly outside their volume are not warped.

INK. The ink's contrast at the face differs by scroll and scan (bright on Paris 4 / PHerc1667, dark on PHerc0139 and
on Diamond scans); the models tie its sign to the scan's look. On a share of the windows the
ink's excess depth profile (the window's ink minus the papyrus around it, at each depth from the written face) is
scaled by g (same sign fainter / stronger, about none, or reversed) under the ink's mask; inside the strokes every
fibre, gap and noise grain stays (ink_contrast). The labels are read, never changed. (Two earlier versions scaled a
local excess; where the sheet undulates that is the sheet's relief, and the edit cut label-shaped holes through it.
README, round 4.)

LOWPASS (the scan's resolution). An over-retrieved phase reconstruction: H(k) = 1 / (1 + b k^2) in 3-D, a heavy-tailed
low-pass that fills thin gaps (b core 0.5-3, tail 3-8); and a depth-only Gaussian blur with the noise put back (sigma
core 0.5-1.2, tail 1.2-2.2 layers): a depth resolution worse than the in-plane one.

OBLIQUE. The mesh normal is not the sheet normal: each layer is read along a direction tilted by 0-25 degrees (tail
25-38; plus a smooth wander, at most 40), pivoting on the written face's layer, so fibres slant through the layers and
the sheet looks thicker while the face stays registered to the labels.

STRONG DRAWS, CAPPED. Moderate nuisances compound: together, settings each worth a few percent take the stored models
to AUC 0.75, and the ranges' edges with contact to chance (README, round 5). So the tails above (and contact in front)
are strong draws, decided for every window at once (GeomAugment.make_plan) and capped at all.max_strong per window
(contact kept; the rest at random); the others draw from their cores.

QUALITY (off by default). A smooth local gain / offset field that scales signal and noise together; the stored models
already ignore it.

The physics' order: the object (ink, contact), the scan (quality, lowpass, depth blur), the render (oblique, flatten). A share of the windows
(all.clean_p) is left out of all of them. After any, the window's robust normalisation constants are recomputed from
the new voxels exactly as the data workers compute them (augment.normalization_constants, on the same histogram).

In-plane rotation is the curated graph's (augment.GRAPH: any angle, p 0.5; 90-degree turns, p 0.5; transposes, p 0.2).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

ENV = "INK9UM_GEOM_AUG"

DEFAULT = {
    "contact": {
        "p_front": 0.5,              # share of windows that get a donor in front of the written face
        "p_back": 0.2,               # ... behind the written sheet
        "gap": [-0.5, 3.0],          # layers from the written face to the donor's facing surface: lo + (hi - lo) * F**pow;
                                     # below 0 the two half-level surfaces overlap and the seam fuses fully (the
                                     # written sheet is protected regardless)
        "gap_power": [0.8, 3.0],     # per window; > 1 puts more of the window into contact
        "gap_hi": [1.0, 3.0],        # per window, the upper end of the gap (U), so some windows are packed throughout
        "field_sigma": [12, 48],     # px: smoothness of the gap and coverage fields
        "coverage": [0.35, 1.0],     # share of the window where the donor comes in
        "multi_p": 0.5,              # windows whose donor is itself first packed against a second donor (several
                                     # windings in contact, as in a compact scroll; one donor brings its own
                                     # front gap into the view)
        "multi_gap": [-0.5, 1.0],    # that inner gap (layers)
        "seam_p": 0.5,               # windows with the fused-seam blur
        "seam_blur": [0.2, 0.7],     # its strength at the seam
        "body_window": [-6, 4],      # layers around the window's centre where the written sheet's body is looked for
        "face_sigma": 10.0,          # px: in-plane smoothing of the placement (confidence-weighted): the donor follows
                                     # the written face at sheet scale, not at stroke scale, so the ink's relief
                                     # on the face is not mirrored by the donor (3 px did: README)
        "chunk": 16,                 # windows per GPU pass (memory)
    },
    "flatten": {
        "p": 0.35,                   # share of windows with an in-plane warp (shear, elastic, bands: no gap found even
                                     # past the training range, round 5, so a lower share than round 1's 0.5)
        "aniso": [0.8, 1.25],        # per-axis scale (log-uniform), p 0.5
        "shear": 0.15,               # p 0.5
        "elastic_p": 0.7,
        "elastic_len": [20, 80],     # px: correlation length
        "elastic_amp": 0.10,         # displacement std as a share of the correlation length (about the folding limit)
        "band_p": 0.25,              # a stretch / compression band
        "band_width": [6, 24],       # px
        "band_strength": 0.6,        # |c|: local scale 1 + c along the band's normal at its centre
        "depth_p": 0.35,             # share of windows with a depth warp (offset field, tilt, ripple: a mesh off the face)
        "depth_amp": 1.5,            # layers: smooth offset field amplitude
        "depth_len": [32, 128],      # px
        "depth_tilt": 1.5,           # layers across the window
        "depth_scale": [1.0, 1.0],   # the sheet's thickness is the `thickness` axis below (decoupled, wider)
        "ripple_p": 0.3,             # of the depth-warped windows: fibre-scale corrugation of the sheet against the mesh
        "ripple_len": [16, 64],      # px: wavelength
        "ripple_amp": 0.75,          # layers
        "pad": "reflection",         # in-plane warps read mirrored papyrus (and mirrored labels) past the window's edge,
                                     # so nothing is smeared and the supervision stays
        # Scale, three decoupled axes (content scale; < 1 smaller, > 1 larger), one resample per window. Each draws
        # from its core (log-uniform) or, on a share of the applied windows, from its tail (log-uniform on either side
        # of the core, by width): a tail draw is a strong draw, capped per window with the others (all.max_strong).
        # The stored models fall off a cliff just outside the old ranges (round 5: voxel 0.7x -19 %, 0.6x -35 %,
        # 1.5x -21 %; thickness 0.6x -15 %; in-plane 0.7x -14 % of the AUC above chance).
        "voxel_p": 0.4,              # the scan's voxel size: all three axes together
        "voxel": [0.8, 1.25],        # core: a 9.6 um item read as a 7.7-12 um scan (the target band, 8-12 um)
        "voxel_tail": [0.65, 1.55],  # tail: 6.2-14.8 um
        "voxel_tail_p": 0.3,
        "inplane_p": 0.25,           # the writing's and fibres' size alone (scribe, pen, papyrus): in-plane only
        "inplane": [0.87, 1.15],
        "inplane_tail": [0.7, 1.42],
        "inplane_tail_p": 0.4,
        "thickness_p": 0.3,          # the sheet's thickness alone (papyrus quality, layers, compression): depth only
        "thickness": [0.8, 1.25],
        "thickness_tail": [0.62, 1.6],
        "thickness_tail_p": 0.35,
        "scale_total": [0.6, 1.6],   # the product (voxel x in-plane, voxel x thickness) is kept within this
    },
    "oblique": {
        "p": 0.3,                    # share of windows sampled along a tilted direction (the mesh normal is not the
                                     # sheet normal): layer k is read (k - face) sin(theta) to the side and the layers
                                     # come cos(theta) apart, so fibres slant through the layers and the sheet looks
                                     # thicker; the face layer stays in place, so the labels stay registered
        "tilt_deg": [0.0, 25.0],     # core, uniform, per window, in a random direction
        "tilt_tail": [25.0, 38.0],   # tail (a strong draw): 40 deg cost the stored models 8 % (round 5)
        "tilt_tail_p": 0.3,
        "wander_deg": 10.0,          # plus a smooth field across the window (a mesh whose normals wander)
        "wander_len": [48, 160],     # px
    },
    "quality": {
        "p": 0.0,                    # OFF by default: the stored models already ignore it (AUC 0.903-0.905 vs 0.904-0.908
                                     # as is, README), so it teaches nothing new. A smooth local gain / offset field (haze, cupping, beam
                                     # hardening): x -> m + c (x - m) + o around the local mean m; c and o vary
                                     # smoothly across the window, so signal and noise scale together (no SNR lost)
        "contrast": 0.45,            # |ln c| up to this (c in 0.64 .. 1.57)
        "offset": 0.12,              # |o| up to this share of the air-to-papyrus span
        "field_len": [32, 160],      # px
        "local_sigma": 12.0,         # px: the local mean
        "depth_ramp": 0.15,          # c changes by up to this much across the window's depth
    },
    "ink": {
        "p": 0.3,                    # share of windows whose ink contrast is re-scaled. Insurance, not a measured gap:
                                     # the ink's contrast at the face is bright on Paris 4 / 1667, dark on PHerc0139
                                     # and the Diamond scans, yet with the papyrus structure
                                     # kept the stored models read the ink as well reversed or removed (README, round
                                     # 4). Contact and the low-pass degrade the texture they read, so a model trained
                                     # with them could lean on the sign; this keeps the sign uninformative
        "mix": [[0.3, 0.25, 1.5],    # (weight, lo, hi) of the factor g on the ink's excess profile: same sign,
                [0.3, -0.25, 0.25],  # faint to strong; about none (ink seen by its texture only);
                [0.4, -1.2, -0.3]],  # reversed. Reversed weighs most because the corpus's own ink is mostly
                                     # bright: over the edited and unedited windows together the sign carries little
        "field": 0.3,                # g varies by up to this share across the window (the pen's load along the strokes)
        "field_len": [24, 96],       # px
        "band": [-3, 3],             # offsets from the written face (per pixel, face_map) that are edited; tapers to 0
                                     # one layer further
        "exclude_px": 3,             # the no-ink ring starts this far from the ink ...
        "ring_px": 24,               # ... and ends this far (the papyrus the ink is compared with)
        "min_px": 200,               # windows with fewer supervised ink or ring pixels are left as they are
        "mask_sigma": 1.0,           # px: the soft edge of the ink mask
        "face_sigma": 10.0,          # px: the face map's smoothing (its local misplacement averages out in the profile)
        "body_window": [-6, 4],      # layers around the window's centre where the sheet's body is looked for
    },
    "lowpass": {
        "p": 0.3,                    # share of windows filtered as an over-retrieved phase reconstruction (Paganin 2002):
                                     # H(k) = 1 / (1 + b k^2) in 3-D, k in rad / voxel, a heavy-tailed low-pass that
                                     # fills thin gaps (the Diamond scan's openness 0.57 vs 0.95 on the same papyrus).
                                     # Measured gap: b 4 costs the stored models 0.05-0.07 AUC, the curated graph's
                                     # Gaussian blur notwithstanding
        "b": [0.5, 3.0],             # voxel^2, core, log-uniform
        "b_tail": [3.0, 8.0],        # tail (a strong draw; b 8 costs the stored models ~0.1 AUC)
        "b_tail_p": 0.35,            # = the old log-uniform 0.5-8's share above 3
        "pad_xy": 32,                # px, mirrored
        "pad_z": 8,                  # layers, mirrored
        # the scan's depth resolution worse than its in-plane one (a depth-only Gaussian, the noise put back): mesh
        # normals that wobble, layer interpolation, anisotropic reconstructions. The curated graph's blur draws
        # sigma 0.3-1.5 per axis; depth alone at 2 layers cost the stored models 20 % (round 5), the steepest
        # resolution cliff found
        "psf_p": 0.2,
        "psf_sigma": [0.5, 1.2],     # layers, core, log-uniform
        "psf_sigma_tail": [1.2, 2.2],
        "psf_tail_p": 0.35,
    },
    "all": {
        "clean_p": 0.2,              # share of windows left out of every augmentation here (as the corpus is); with the
                                     # windows no section draws, ~21 % are natural (README: how much). The batch-norm
                                     # statistics of D's encoder are kept near the natural data's
        "max_strong": 2,             # strong draws per window at most (contact in front counts as one; tails of
                                     # voxel / in-plane / thickness / low-pass / depth blur / oblique): mild nuisances
                                     # compound, and the ranges' edges together with contact leave the stored models
                                     # at chance (round 5), where the evidence may be gone; null: no cap
        "log_every": 2000,           # batches between the augmentation counts in the log (0: never)
    },
}


def load_spec(spec=None) -> dict:
    """The parameters: DEFAULT updated by the spec (None / "default" / "1": DEFAULT; a JSON file or string; a dict).
    A section set to null (or "off") is disabled."""
    import copy

    cfg = copy.deepcopy(DEFAULT)
    if spec in (None, "", "default", "1", "on"):
        return cfg
    if isinstance(spec, dict):
        user = spec
    elif str(spec).lstrip().startswith("{"):
        user = json.loads(spec)
    else:
        user = json.loads(Path(spec).read_text(encoding="utf-8"))
    for k, v in user.items():
        if k not in cfg:
            raise ValueError(f"geom_aug: unknown section {k!r}")
        if v in (None, "off", False):
            cfg[k] = None
        else:
            unknown = set(v) - set(cfg[k])
            if unknown:
                raise ValueError(f"geom_aug: unknown {k} keys {sorted(unknown)}")
            cfg[k].update(v)
    return cfg


# ------------------------------------------------------------------------------------------------ small tools
def _gauss(sigma: float, device):
    import torch

    r = max(1, int(math.ceil(3 * sigma)))
    t = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    g = torch.exp(-0.5 * (t / max(sigma, 1e-3)) ** 2)
    return g / g.sum(), r


def blur_yx(t, sigma: float):
    """t (n, C, Y, X) float, Gaussian in-plane (reflect)."""
    import torch.nn.functional as F

    if sigma <= 0:
        return t
    n, C, Y, X = t.shape
    g, r = _gauss(sigma, t.device)
    x = t.reshape(n * C, 1, Y, X)
    for axis, size in ((3, X), (2, Y)):
        rr = min(r, size - 1)
        k = g[r - rr:r + rr + 1]
        k = k / k.sum()
        if axis == 3:
            x = F.conv2d(F.pad(x, (rr, rr, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
        else:
            x = F.conv2d(F.pad(x, (0, 0, rr, rr), mode="reflect"), k.view(1, 1, -1, 1))
    return x.reshape(n, C, Y, X)


def blur_z(t, sigma: float):
    """t (n, Z, Y, X) float, Gaussian along Z (replicate), as a sum of shifted copies."""
    g, r = _gauss(sigma, t.device)
    Z = t.shape[1]
    out = None
    for j in range(-r, r + 1):
        idx = [min(max(k + j, 0), Z - 1) for k in range(Z)]
        term = g[j + r] * t[:, idx]
        out = term if out is None else out + term
    return out


def blur_yx_each(t, sigmas):
    """t (n, C, Y, X), each sample blurred by its own Gaussian sigma (px), one grouped convolution per axis (reflect)."""
    import torch
    import torch.nn.functional as F

    n, C, Y, X = t.shape
    sig = torch.as_tensor(np.asarray(sigmas, np.float32), device=t.device).clamp(min=0.3)
    r = int(math.ceil(3 * float(sig.max())))
    r = max(1, min(r, Y - 1, X - 1))
    k = torch.arange(-r, r + 1, device=t.device, dtype=torch.float32)
    g = torch.exp(-0.5 * (k[None] / sig[:, None]) ** 2)
    g = (g / g.sum(1, keepdim=True)).repeat_interleave(C, 0)          # (n * C, 2r + 1)
    x = t.reshape(1, n * C, Y, X)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), g.view(n * C, 1, 1, -1), groups=n * C)
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), g.view(n * C, 1, -1, 1), groups=n * C)
    return x.reshape(n, C, Y, X)


def smooth_noise(n: int, Y: int, X: int, sigmas, gen, device, channels: int = 1, unit: bool = False):
    """n smooth random fields (n, channels, Y, X): white noise on a 4x coarser grid, each blurred by its own sigma
    (px), bilinear to the window. unit=False: min-max scaled to [0, 1] per field; unit=True: zero mean, unit std."""
    import torch
    import torch.nn.functional as F

    ds = 4
    h, w = Y // ds + 2, X // ds + 2
    z = torch.randn(n, channels, h, w, generator=gen, device=device)
    z = blur_yx_each(z, np.asarray(sigmas, np.float32) / ds)
    z = F.interpolate(z, size=(Y, X), mode="bilinear", align_corners=False)
    flat = z.reshape(n, channels, -1)
    if unit:
        return (z - flat.mean(2)[..., None, None]) / flat.std(2).clamp(min=1e-6)[..., None, None]
    lo, hi = flat.amin(2)[..., None, None], flat.amax(2)[..., None, None]
    return (z - lo) / (hi - lo).clamp(min=1e-6)


def u8_hist(v, mask):
    """(n, 256) counts of the integer values 0-255 of v (n, ...) where mask."""
    import torch

    n = v.shape[0]
    idx = v.reshape(n, -1).round().clamp(0, 255).long()
    cnt = torch.zeros(n, 256, dtype=torch.long, device=v.device)
    cnt.scatter_add_(1, idx, mask.reshape(n, -1).long())
    return cnt


def hist_quantile(cnt, q: float):
    """Nearest-rank quantile (n,) float of each row's histogram."""
    import torch

    cum = cnt.cumsum(1)
    k = (q * (cum[:, -1:] - 1).clamp(min=0).double()).long()
    return torch.searchsorted(cum, k, right=True).clamp(max=255).squeeze(1).float()


def constants_from_counts(counts: np.ndarray, percentile_lower: float = 1.0, percentile_upper: float = 99.0,
                          std: float | None = None):
    """augment.normalization_constants computed from a 256-bin histogram: the same order statistics, so the same
    (lower, upper, median, scaled_mad). std: the crop's standard deviation for the degenerate-MAD fallback (else it is
    taken from the histogram)."""
    counts = np.asarray(counts, dtype=np.int64)
    vals = np.flatnonzero(counts).astype(np.float64)
    cnt = counts[counts > 0]
    cum = np.cumsum(cnt)
    n = int(cum[-1])

    def order(k: int) -> float:
        return float(vals[np.searchsorted(cum, k, side="right")])

    def pct(q: float) -> float:
        h = (n - 1) * q / 100.0
        k = int(np.floor(h))
        a, b = order(k), order(min(k + 1, n - 1))
        return a + (h - k) * (b - a)

    lower, upper = pct(percentile_lower), pct(percentile_upper)
    clip = lambda v: min(max(v, lower), upper)                    # noqa: E731
    mid = (n - 1) / 2
    median = 0.5 * (clip(order(int(np.floor(mid)))) + clip(order(int(np.ceil(mid)))))
    dev = np.abs(np.clip(vals, lower, upper) - median)
    o = np.argsort(dev, kind="stable")
    dcum, dsort = np.cumsum(cnt[o]), dev[o]
    d_at = lambda k: float(dsort[np.searchsorted(dcum, k, side="right")])   # noqa: E731
    scaled_mad = 1.4826 * (0.5 * (d_at(int(np.floor(mid))) + d_at(int(np.ceil(mid)))))
    if not np.isfinite(scaled_mad) or scaled_mad < 1e-6:          # the official fallback
        if std is None:
            mean = float((vals * cnt).sum() / n)
            std = float(np.sqrt((((vals - mean) ** 2) * cnt).sum() / n))
        fallback = [abs(c) for c in (std, (upper - lower) / 2.0) if np.isfinite(c)]
        scaled_mad = next((c for c in fallback if c >= 1e-6), 1.0)
    return lower, upper, median, scaled_mad


def box_mask(box, shape, device):
    """(n, Z, Y, X) bool: inside each window's box of real voxels (z0, z1, y0, y1, x0, x1)."""
    import torch

    n, Z, Y, X = shape
    b = box.to(device)
    z = torch.arange(Z, device=device)
    y = torch.arange(Y, device=device)
    x = torch.arange(X, device=device)
    return (((z[None] >= b[:, 0:1]) & (z[None] < b[:, 1:2]))[:, :, None, None]
            & ((y[None] >= b[:, 2:3]) & (y[None] < b[:, 3:4]))[:, None, :, None]
            & ((x[None] >= b[:, 4:5]) & (x[None] < b[:, 5:6]))[:, None, None, :])


# ------------------------------------------------------------------------------------------------ contact
def sample_depth(v, pos):
    """v (n, Z, Y, X) at fractional depth positions pos (n, Z', Y, X): linear, clamped to the ends."""
    Z = v.shape[1]
    p = pos.clamp(0, Z - 1)
    p0 = p.floor().long()
    p1 = (p0 + 1).clamp(max=Z - 1)
    w = p - p0.float()
    return v.gather(1, p0) * (1 - w) + v.gather(1, p1) * w


def front_geometry(s, zc: int, window, air):
    """The written sheet's front side in a smoothed stack s (n, Z, Y, X), index growing toward the scroll axis.
    Per column (n, Y, X): the body (brightest layer within zc + window), the face (fractional half-fall from the body to
    the darkest layer in front of it), the gap openness ((body - front minimum) / (body - air)), the window's own front
    neighbour (fractional first re-rise above the half level after the face; Z + 6 if none), and has (a face found)."""
    import torch

    n, Z, Y, X = s.shape
    ks = torch.arange(Z, device=s.device).view(1, Z, 1, 1)
    a, b = max(0, zc + window[0]), min(Z, zc + window[1] + 1)
    kb = s[:, a:b].argmax(1) + a
    bval = s.gather(1, kb[:, None]).squeeze(1)
    big = torch.tensor(1e9, device=s.device)
    after = ks > kb[:, None]
    m = torch.where(after, s, big).amin(1)
    half = (bval + m) / 2
    cond = after & (s <= half[:, None])
    has = cond.any(1)
    i = cond.float().argmax(1).clamp(1, Z - 1)
    s1 = s.gather(1, i[:, None]).squeeze(1)
    s0 = s.gather(1, (i - 1)[:, None]).squeeze(1)
    face = (i - 1).float() + ((s0 - half) / (s0 - s1).clamp(min=1e-3)).clamp(0, 1)
    openness = ((bval - m) / (bval - air.view(-1, 1, 1)).clamp(min=1e-3)).clamp(-1, 2)
    cond2 = (ks > i[:, None]) & (s >= half[:, None])
    has2 = cond2.any(1)
    j = cond2.float().argmax(1).clamp(1, Z - 1)
    r1 = s.gather(1, j[:, None]).squeeze(1)
    r0 = s.gather(1, (j - 1)[:, None]).squeeze(1)
    nbr = (j - 1).float() + ((half - r0) / (r1 - r0).clamp(min=1e-3)).clamp(0, 1)
    nbr = torch.where(has2, nbr, torch.full_like(nbr, Z + 6.0))
    ok = has & (bval > air.view(-1, 1, 1))
    return {"body": kb, "face": face, "open": openness, "nbr": nbr, "has": ok}


def flipz(t):
    return t.flip(1)


def conf_smooth(v, w, sigma: float):
    """Confidence-weighted Gaussian smoothing of (n, Y, X) values v with weights w."""
    num = blur_yx((v * w)[:, None], sigma)[:, 0]
    den = blur_yx(w[:, None], sigma)[:, 0]
    fill = (v * w).flatten(1).sum(1) / w.flatten(1).sum(1).clamp(min=1e-6)
    return torch_where(den > 1e-3, num / den.clamp(min=1e-6), fill.view(-1, 1, 1).expand_as(v))


def torch_where(c, a, b):
    import torch

    return torch.where(c, a, b)


def min_filter(v, r: int):
    import torch.nn.functional as F

    return -F.max_pool2d(-v[:, None], 2 * r + 1, stride=1, padding=r)[:, 0]


def contact_front(x, d, zc: int, *, gap, cover, levels_x, levels_d, cfg: dict, seam=None, noise_sd=None, gen=None):
    """One side of the contact composite (the front; the back is this on depth-flipped stacks).

    x, d (n, Z, Y, X) float, the windows and their donors (raw values, same depth convention); gap, cover (n, Y, X):
    the target gap (layers) and the coverage weight in [0, 1]; levels_x, levels_d (n, 2): air and papyrus levels;
    seam (n,) blur strength or None; noise_sd (n,) the windows' noise for the seam's noise restoration.
    Returns (out, info) with out (n, Z, Y, X) float."""
    import torch
    import torch.nn.functional as F

    n, Z, Y, X = x.shape
    ax, px = levels_x[:, 0], levels_x[:, 1]
    ad, pd = levels_d[:, 0], levels_d[:, 1]
    dm = ax.view(-1, 1, 1, 1) + (d - ad.view(-1, 1, 1, 1)) * ((px - ax) / (pd - ad).clamp(min=1.0)).view(-1, 1, 1, 1)
    dm = dm.clamp(0, 255)
    # the geometry at half resolution (2 x 2 means, then 3-layer means): the faces are smooth at this scale
    def half(v):
        h = F.avg_pool2d(v, 2, ceil_mode=True)
        return (h + torch.cat([h[:, :1], h[:, :-1]], 1) + torch.cat([h[:, 1:], h[:, -1:]], 1)) / 3

    def full(v, mode="bilinear"):
        return F.interpolate(v[:, None], size=(Y, X), mode=mode, **({"align_corners": False} if mode == "bilinear" else {}))[:, 0]

    sx, sd = half(x), half(dm)
    gx = front_geometry(sx, zc, cfg["body_window"], ax)
    # the donor's BACK face: its front geometry in the depth-flipped donor
    w = cfg["body_window"]
    gd = front_geometry(flipz(sd), Z - 1 - zc, (-w[1], -w[0]), ax)
    bd_raw = (Z - 1) - gd["face"]
    sig = float(cfg["face_sigma"]) / 2
    cx = (gx["open"].clamp(0, 1) * gx["has"].float()) + 1e-4
    face_s = full(conf_smooth(gx["face"], cx, sig))
    cd = (gd["open"].clamp(0, 1) * gd["has"].float()) + 1e-4
    bd = full(conf_smooth(bd_raw, cd, sig))
    nbr = full(blur_yx(min_filter(gx["nbr"].clamp(max=Z + 6.0), 2)[:, None], 1.5)[:, 0])
    # the written face per pixel for the protection, conservatively (the farthest face of the 3 x 3 half-res neighbours)
    face_raw = full(F.max_pool2d(gx["face"][:, None], 3, stride=1, padding=1)[:, 0], mode="nearest")
    has_x, has_d = full(gx["has"].float(), "nearest") > 0.5, full(gd["has"].float(), "nearest") > 0.5
    p_on = face_s + gap
    p_off = torch.maximum(nbr, p_on)
    P = cover * p_on + (1 - cover) * p_off
    P = torch.minimum(P, torch.maximum(nbr, face_s + gap.clamp(max=0)))  # never behind the window's own neighbour
    ks = torch.arange(Z, device=x.device, dtype=torch.float32).view(1, Z, 1, 1)
    dv = sample_depth(dm, ks - P[:, None] + bd[:, None])
    # the composite, as CT shows two sheets side by side: the written sheet up to its face exactly as it was; in the
    # seam the two sheets' blurred edges add above air (partial volume: gap 0 fuses them, a gap of 1-2 layers leaves a
    # partly filled dip), capped at the papyrus level; beyond the seam the donor
    # the written sheet's own extent per pixel, at full resolution: from its body to where it first falls below 30 % of
    # the way from air to papyrus (the face, a faint ink layer on it included), as the reference collapse keeps every
    # non-air voxel of the written sheet; where it never falls that low (already packed) the column is kept whole
    xs = (x + torch.cat([x[:, :1], x[:, :-1]], 1) + torch.cat([x[:, 1:], x[:, -1:]], 1)) / 3
    xs = F.avg_pool2d(xs, 3, stride=1, padding=1, count_include_pad=False)
    kb_full = full(gx["body"].float(), "nearest").round()
    fall = (ks > kb_full[:, None]) & (xs < (ax + 0.3 * (px - ax)).view(-1, 1, 1, 1))
    last = torch.where(fall.any(1), fall.float().argmax(1).float() - 1, torch.full_like(kb_full, Z - 1.0))
    protect = ks <= torch.maximum(last, face_raw.floor())[:, None]
    cap = px.view(-1, 1, 1, 1)
    edge = (dv - ax.view(-1, 1, 1, 1)).clamp(min=0) * (ks >= (P - 2.0)[:, None])   # the donor's rising edge only
    add = torch.maximum(x, torch.minimum(x + edge, cap))
    comp = torch.where(protect, x, torch.where(ks > (P + 1.5)[:, None], dv, add))
    if seam is not None:
        a = seam.view(-1, 1, 1, 1)
        wz = a * torch.exp(-0.5 * ((ks - P[:, None]) / 1.0) ** 2)
        g, r = _gauss(1.0, x.device)
        g0, g2 = float(g[r]), float((g ** 2).sum())
        blended = (1 - wz) * comp + wz * blur_z(comp, 1.0)
        keep = (1 - wz) ** 2 + 2 * wz * (1 - wz) * g0 + wz ** 2 * g2
        extra = (1 - keep).clamp(min=0).sqrt() * noise_sd.view(-1, 1, 1, 1)
        comp = blended + extra * torch.randn(comp.shape, generator=gen, device=comp.device)
        comp = torch.where(protect, x, comp)                        # the written sheet stays exactly
    # where the written column or the donor column is not real (zeros: outside the volume), or no face: the original
    real = (x > 0).all(1) & (d > 0).all(1) & has_x & has_d
    wgt = blur_yx(real.float()[:, None], 2.0)[:, 0].clamp(0, 1)
    wgt = torch.where(real, wgt, torch.zeros_like(wgt))
    out = x + wgt[:, None] * (comp - x)
    info = {"P": P, "face": face_s, "face_raw": torch.maximum(last, face_raw.floor()), "bd": bd, "open": full(gx["open"]), "nbr": nbr, "weight": wgt}
    return out, info


# ------------------------------------------------------------------------------------------------ flatten
def inplane_grid(n: int, Y: int, X: int, cfg: dict, rng, gen, device):
    """Per window the source position of every output pixel (n, Y, X, 2) as grid_sample's normalised (x, y), and
    whether it lies inside the window (n, Y, X). Affine (anisotropic scale, shear) + elastic + one band, the Jacobian
    kept above 0.3 (the elastic and band parts halved, per window, until it is)."""
    import torch

    def T(a):
        return torch.as_tensor(np.asarray(a, np.float32), device=device).view(-1, 1, 1)

    yy, xx = torch.meshgrid(torch.arange(Y, device=device, dtype=torch.float32) - (Y - 1) / 2,
                            torch.arange(X, device=device, dtype=torch.float32) - (X - 1) / 2, indexing="ij")
    yy, xx = yy[None], xx[None]
    an = rng.random(n) < 0.5
    sc = np.exp(rng.uniform(np.log(cfg["aniso"][0]), np.log(cfg["aniso"][1]), (n, 2)))
    sc[~an] = 1.0
    sh = np.where(rng.random(n) < 0.5, rng.uniform(-cfg["shear"], cfg["shear"], n), 0.0)
    ay = yy / T(sc[:, 0])
    ax = xx / T(sc[:, 1]) + T(sh) * yy
    L = rng.uniform(*cfg["elastic_len"], n)
    el = (rng.random(n) < cfg["elastic_p"]) * rng.uniform(0.3, 1.0, n) * cfg["elastic_amp"] * L
    f = smooth_noise(n, Y, X, L / 2.5, gen, device, channels=2, unit=True)
    ey, ex = T(el) * f[:, 0], T(el) * f[:, 1]
    th = rng.uniform(0, np.pi, n)
    ny_, nx_ = T(np.sin(th)), T(np.cos(th))
    off = T(rng.uniform(-0.35, 0.35, n) * min(Y, X))
    wdt = T(rng.uniform(*cfg["band_width"], n))
    c = T((rng.random(n) < cfg["band_p"]) * rng.uniform(-cfg["band_strength"], cfg["band_strength"], n))
    dd = c * wdt * torch.tanh((yy * ny_ + xx * nx_ - off) / wdt)
    ey, ex = ey + dd * ny_, ex + dd * nx_

    def detmin(k):
        py, px = ay + k * ey, ax + k * ex
        j = (py[:, 1:, :-1] - py[:, :-1, :-1]) * (px[:, :-1, 1:] - px[:, :-1, :-1]) \
            - (py[:, :-1, 1:] - py[:, :-1, :-1]) * (px[:, 1:, :-1] - px[:, :-1, :-1])
        return j.flatten(1).amin(1)

    ok = torch.stack([detmin(k) > 0.3 for k in (1.0, 0.5, 0.25, 0.125)], 1).cpu().numpy()
    k = np.array([[1.0, 0.5, 0.25, 0.125][int(np.argmax(r))] if r.any() else 0.0 for r in ok], np.float32)
    py = ay + T(k) * ey + (Y - 1) / 2
    px = ax + T(k) * ex + (X - 1) / 2
    inside = (py >= -0.5) & (py <= Y - 0.5) & (px >= -0.5) & (px <= X - 0.5)
    return torch.stack([(2 * px + 1) / X - 1, (2 * py + 1) / Y - 1], -1), inside


def depth_positions(n: int, Z: int, Y: int, X: int, cfg: dict, rng, gen, device, zc: float | None = None):
    """Per window the source depth of every output voxel (n, Z, Y, X): about the centre, scaled by 1 / s, plus a smooth
    offset field and a tilt (zc: the centre, default the window's)."""
    import torch

    zc = (Z - 1) / 2 if zc is None else float(zc)
    ks = torch.arange(Z, device=device, dtype=torch.float32).view(1, Z, 1, 1)
    yy = (torch.arange(Y, device=device, dtype=torch.float32) / max(Y - 1, 1) - 0.5).view(1, 1, Y, 1)
    xx = (torch.arange(X, device=device, dtype=torch.float32) / max(X - 1, 1) - 0.5).view(1, 1, 1, X)
    s = torch.as_tensor(rng.uniform(*cfg["depth_scale"], n), device=device, dtype=torch.float32).view(-1, 1, 1, 1)
    L = rng.uniform(*cfg["depth_len"], n)
    f = smooth_noise(n, Y, X, L / 2.5, gen, device, unit=False)[:, 0] * 2 - 1
    amp = torch.as_tensor(rng.uniform(0, cfg["depth_amp"], n), device=device, dtype=torch.float32).view(-1, 1, 1)
    th = rng.uniform(0, 2 * np.pi, n)
    tilt = rng.uniform(0, cfg["depth_tilt"], n)
    ty = torch.as_tensor(tilt * np.sin(th), device=device, dtype=torch.float32).view(-1, 1, 1, 1)
    tx = torch.as_tensor(tilt * np.cos(th), device=device, dtype=torch.float32).view(-1, 1, 1, 1)
    out = zc + (ks - zc) / s + (f * amp)[:, None] + ty * yy + tx * xx
    if cfg.get("ripple_p"):
        out = out + ripple(n, Y, X, cfg, rng, device)[:, None]
    return out


def ripple(n: int, Y: int, X: int, cfg: dict, rng, device):
    """(n, Y, X) fibre-scale corrugation in layers: a sine across the window, random wavelength / direction / phase,
    amplitude U(0, ripple_amp), on a share ripple_p of the windows (0 elsewhere)."""
    import torch

    yy = torch.arange(Y, device=device, dtype=torch.float32).view(1, Y, 1)
    xx = torch.arange(X, device=device, dtype=torch.float32).view(1, 1, X)
    lam = rng.uniform(*cfg["ripple_len"], n)
    th = rng.uniform(0, np.pi, n)
    ph = rng.uniform(0, 2 * np.pi, n)
    amp = (rng.random(n) < cfg["ripple_p"]) * rng.uniform(0, cfg["ripple_amp"], n)

    def T(a):
        return torch.as_tensor(np.asarray(a, np.float32), device=device).view(-1, 1, 1)

    return T(amp) * torch.sin(2 * np.pi * (yy * T(np.sin(th)) + xx * T(np.cos(th))) / T(lam) + T(ph))


def scale3d_grid(s, Z: int, Y: int, X: int, device, zc: float, s_z=None):
    """A content-scale change: in-plane factor s (n,) about the window's centre and depth factor s_z (n,; default s:
    a voxel-size change in all three dimensions) about layer zc. Returns the 3-D grid (n, Z, Y, X, 3) and the 2-D grid
    for the labels (n, Y, X, 2)."""
    import torch

    s_xy = torch.as_tensor(np.asarray(s, np.float32), device=device).view(-1, 1, 1, 1)
    s_d = s_xy if s_z is None else torch.as_tensor(np.asarray(s_z, np.float32), device=device).view(-1, 1, 1, 1)
    ks = torch.arange(Z, device=device, dtype=torch.float32).view(1, Z, 1, 1)
    yy = torch.arange(Y, device=device, dtype=torch.float32).view(1, 1, Y, 1)
    xx = torch.arange(X, device=device, dtype=torch.float32).view(1, 1, 1, X)
    sz = zc + (ks - zc) / s_d
    sy = (Y - 1) / 2 + (yy - (Y - 1) / 2) / s_xy
    sx = (X - 1) / 2 + (xx - (X - 1) / 2) / s_xy
    n = max(s_xy.shape[0], s_d.shape[0])
    g3 = torch.stack([((2 * sx + 1) / X - 1).expand(n, Z, Y, X), ((2 * sy + 1) / Y - 1).expand(n, Z, Y, X),
                      ((2 * sz + 1) / Z - 1).expand(n, Z, Y, X)], -1)
    return g3, g3[:, 0, :, :, :2]


def oblique_grid(n: int, Z: int, Y: int, X: int, cfg: dict, rng, gen, device, pivot, tilt=None):
    """The sampling direction tilted against the sheet normal: per window (n, Z, Y, X, 3) grid_sample positions
    (x, y, z normalised). A unit vector u (its in-plane part) per pixel: a tilt U(tilt_deg) in a random direction plus
    a smooth wander field; layer k is read at in-plane offset (k - pivot) u and depth pivot + (k - pivot) sqrt(1 - |u|^2).
    pivot (n,): the written face's layer, which therefore stays in place (labels registered)."""
    import torch

    def T(a, shape=(-1, 1, 1)):
        return torch.as_tensor(np.asarray(a, np.float32), device=device).view(*shape)

    th = np.deg2rad(rng.uniform(*cfg["tilt_deg"], n) if tilt is None else np.asarray(tilt, np.float64))
    ph = rng.uniform(0, 2 * np.pi, n)
    L = rng.uniform(*cfg["wander_len"], n)
    w = smooth_noise(n, Y, X, L / 2.5, gen, device, channels=2, unit=True)
    wa = T(np.sin(np.deg2rad(cfg["wander_deg"])) * rng.uniform(0, 1, n) / 2)   # the field's std, half the bound
    uy = T(np.sin(th) * np.sin(ph)) + wa * w[:, 0]
    ux = T(np.sin(th) * np.cos(ph)) + wa * w[:, 1]
    r = torch.sqrt(uy ** 2 + ux ** 2)
    lim = float(np.sin(np.deg2rad(40.0)))
    scale = torch.where(r > lim, lim / r.clamp(min=1e-6), torch.ones_like(r))
    uy, ux = uy * scale, ux * scale
    cz = torch.sqrt((1 - uy ** 2 - ux ** 2).clamp(min=0.1))
    d = torch.arange(Z, device=device, dtype=torch.float32).view(1, Z, 1, 1) - T(pivot, (-1, 1, 1, 1))
    yy = torch.arange(Y, device=device, dtype=torch.float32).view(1, 1, Y, 1)
    xx = torch.arange(X, device=device, dtype=torch.float32).view(1, 1, 1, X)
    sz = T(pivot, (-1, 1, 1, 1)) + d * cz[:, None]
    sy = yy + d * uy[:, None]
    sx = xx + d * ux[:, None]
    return torch.stack([(2 * sx + 1) / X - 1, (2 * sy + 1) / Y - 1, (2 * sz + 1) / Z - 1], -1)


def quality_field(x, cfg: dict, rng, gen, levels):
    """x (n, Z, Y, X) raw values -> m + c (x - m) + o around the per-layer local mean m (Gaussian local_sigma px): c, o
    smooth fields across the window, c also ramping slightly with depth. Signal and noise scale together (no SNR lost,
    invertible); voxels outside the volume (0) stay 0."""
    import torch

    n, Z, Y, X = x.shape

    def T(a):
        return torch.as_tensor(np.asarray(a, np.float32), device=x.device).view(-1, 1, 1, 1)

    L = rng.uniform(*cfg["field_len"], n)
    f = smooth_noise(n, Y, X, L / 2.5, gen, x.device, channels=2) * 2 - 1           # (n, 2, Y, X) in [-1, 1]
    lc = f[:, :1] * T(rng.uniform(0, cfg["contrast"], n))
    ramp = T(rng.uniform(-cfg["depth_ramp"], cfg["depth_ramp"], n)) * \
        (torch.arange(Z, device=x.device, dtype=torch.float32).view(1, Z, 1, 1) / max(Z - 1, 1) - 0.5)
    c = torch.exp(lc) * (1 + ramp)
    span = (levels[:, 1] - levels[:, 0]).view(-1, 1, 1, 1)
    o = f[:, 1:] * T(rng.uniform(0, cfg["offset"], n)) * span
    m = blur_yx(x, float(cfg["local_sigma"]))
    out = m + c * (x - m) + o
    return torch.where(x > 0, out.clamp(1, 255), x)


def face_map(x, levels, zc: int, body_window=(-6, 4), sigma: float = 10.0):
    """(n, Y, X) the written face's depth per pixel (fractional layer), as contact_front finds it: the half-fall from the
    sheet's body to the darkest layer in front, at half resolution, confidence-smoothed at `sigma` px (sheet scale, not
    stroke scale). Windows where under 10 % of the columns show a face get a flat face at zc + 1.5."""
    import torch
    import torch.nn.functional as F

    n, Z, Y, X = x.shape
    h = F.avg_pool2d(x, 2, ceil_mode=True)
    h = (h + torch.cat([h[:, :1], h[:, :-1]], 1) + torch.cat([h[:, 1:], h[:, -1:]], 1)) / 3
    g = front_geometry(h, zc, body_window, levels[:, 0])
    conf = g["open"].clamp(0, 1) * g["has"].float() + 1e-4
    fs = conf_smooth(g["face"], conf, sigma / 2)
    fs = F.interpolate(fs[:, None], size=(Y, X), mode="bilinear", align_corners=False)[:, 0]
    ok = (g["has"].float().flatten(1).mean(1) >= 0.1).view(-1, 1, 1)
    return torch.where(ok, fs, torch.full_like(fs, zc + 1.5))


def ink_profile(x, ink, sup, cfg: dict, face):
    """The ink's excess depth profile per window: (n, nD) at the face offsets cfg band, the mean over the supervised ink
    minus the mean over the supervised no-ink ring around it (beyond exclude_px, within ring_px), both read at the same
    depth relative to the written face (face (n, Y, X)); and (n,) whether both had at least min_px pixels. Averaged over
    the window, the face map's local misplacement cancels and the ink's systematic signal stays (a thin dense layer, its
    relief): the quantity cross_scan/inksign.py measured per scroll."""
    import torch
    import torch.nn.functional as F

    n, Z, Y, X = x.shape
    b0, b1 = int(cfg["band"][0]), int(cfg["band"][1])
    offs = torch.arange(b0, b1 + 1, device=x.device, dtype=torch.float32).view(1, -1, 1, 1)
    pos = face[:, None] + offs
    xa = sample_depth(x, pos)
    real = ((pos >= 0) & (pos <= Z - 1) & (sample_depth((x > 0).float(), pos) > 0.999)).float()
    ex, rp = int(cfg["exclude_px"]), int(cfg["ring_px"])
    near = F.max_pool2d(ink.float()[:, None], 2 * ex + 1, stride=1, padding=ex)[:, 0] > 0
    reach = F.max_pool2d(ink.float()[:, None], 2 * rp + 1, stride=1, padding=rp)[:, 0] > 0
    wi = (ink & sup).float()[:, None] * real
    wr = (reach & ~near & sup).float()[:, None] * real
    ni, nr = wi.sum((2, 3)), wr.sum((2, 3))
    E = (xa * wi).sum((2, 3)) / ni.clamp(min=1) - (xa * wr).sum((2, 3)) / nr.clamp(min=1)
    mp = float(cfg.get("min_px", 200))
    ok = (ni.amin(1) >= mp) & (nr.amin(1) >= mp)
    return torch.where(ok[:, None], E, torch.zeros_like(E)), ok


def ink_contrast(x, ink, sup, g, levels, cfg: dict, face=None):
    """The ink's contrast re-scaled, everything else kept. x (n, Z, Y, X) raw values; ink, sup (n, Y, X) bool; g (n, Y, X)
    the factor (smooth across the window); levels (n, 2) air / papyrus; face: (n, Y, X) the written face per pixel, (n,)
    a flat face, or None (face_map).

    E(d) = ink_profile: the window's ink-minus-papyrus excess at each offset d from the written face. Under the ink's soft
    mask M, (g - 1) M E(d) is added at offset d from each pixel's face (linear in the offset, tapering to 0 one layer
    past the band): the ink's mean contrast and relief are scaled by g (g 0: none, the ink seen by its texture only;
    g < 0: reversed, as the same papyrus reads in the Diamond scan), while inside the strokes every fibre, gap and noise
    grain stays, since the change is the same everywhere along a stroke at a given depth from the face. The local mean is
    not pushed below the air level (the noise stays on top); empty voxels (0) stay 0; g = 1 is the identity.

    (Two earlier versions scaled a LOCAL ink excess, per layer and then per face offset: the local estimate is dominated
    by the sheet's own relief and the face map's misplacement where the sheet undulates, and the edit cut label-shaped
    holes through the sheet; README, round 4.)"""
    import torch

    n, Z, Y, X = x.shape
    dev = x.device
    if face is None:
        face = face_map(x, levels, Z // 2, tuple(cfg.get("body_window", (-6, 4))), float(cfg.get("face_sigma", 10.0)))
    face = torch.as_tensor(face, dtype=torch.float32, device=dev)
    if face.dim() == 1:
        face = face.view(-1, 1, 1).expand(n, Y, X)
    E, ok = ink_profile(x, ink, sup, cfg, face)
    if not bool(ok.any()) or not bool((g != 1).any()):
        return x
    b0, b1 = int(cfg["band"][0]), int(cfg["band"][1])
    nD = b1 - b0 + 1
    M = blur_yx((ink & sup).float()[:, None], float(cfg["mask_sigma"]))[:, 0]
    da = ((g - 1) * M)[:, None] * E[:, :, None, None]                   # (n, nD, Y, X), at the face offsets
    # back to the layer grid: layer k lies at offset k - face; one zero layer padded at either end of the band
    ks = torch.arange(Z, device=dev, dtype=torch.float32).view(1, Z, 1, 1)
    u = ks - face[:, None] - b0 + 1
    dp = torch.cat([torch.zeros_like(da[:, :1]), da, torch.zeros_like(da[:, :1])], 1)
    inside = ((u >= 0) & (u <= nD + 1)).float()
    delta = sample_depth(dp, u.clamp(0, nD + 1)) * inside
    # the air floor on the smoothed level, not on the voxel: the local mean may fall to the air level, not below it
    # (ink in front of the face over air cannot read darker than air), and the voxel's noise rides on top unchanged
    air = levels[:, 0].to(dev).view(-1, 1, 1, 1)
    lo = torch.clamp(air - blur_yx(x, 1.5), max=0.0)
    out = x + torch.maximum(delta, lo)
    return torch.where(x > 0, out.clamp(1, 255), x)


def lowpass_3d(x, b, pad_xy: int, pad_z: int):
    """x (n, Z, Y, X) through H(k) = 1 / (1 + b k^2) (k in rad / voxel, 3-D), b (n,), mirrored padding."""
    import torch
    import torch.nn.functional as F

    n, Z, Y, X = x.shape
    pz = min(pad_z, Z - 1)
    xp = F.pad(x[:, None], (pad_xy, pad_xy, pad_xy, pad_xy, pz, pz), mode="reflect")[:, 0]
    Zp, Yp, Xp = xp.shape[1:]
    Fq = torch.fft.rfftn(xp, dim=(1, 2, 3))
    fz = torch.fft.fftfreq(Zp, device=x.device).view(1, -1, 1, 1)
    fy = torch.fft.fftfreq(Yp, device=x.device).view(1, 1, -1, 1)
    fx = torch.fft.rfftfreq(Xp, device=x.device).view(1, 1, 1, -1)
    k2 = (2 * np.pi) ** 2 * (fz ** 2 + fy ** 2 + fx ** 2)
    bb = torch.as_tensor(np.asarray(b, np.float32), device=x.device).view(-1, 1, 1, 1)
    out = torch.fft.irfftn(Fq / (1 + bb * k2), s=(Zp, Yp, Xp), dim=(1, 2, 3))
    out = out[:, pz:pz + Z, pad_xy:pad_xy + Y, pad_xy:pad_xy + X]
    return torch.where(x > 0, out.clamp(1, 255), x)


def draw_tiered(rng, strong, core, tail, log: bool = True):
    """Per window a value from its core range, or where strong, from the tail beyond it (either side, chosen by the
    sides' widths); log-uniform (log=True) or uniform."""
    strong = np.asarray(strong, bool)
    n = strong.size
    f, inv = (np.log, np.exp) if log else ((lambda v: np.asarray(v, np.float64)), (lambda v: v))
    lo, hi = float(f(core[0])), float(f(core[1]))
    tlo, thi = float(f(min(tail[0], core[0]))), float(f(max(tail[1], core[1])))
    out = rng.uniform(lo, hi, n)
    wl, wh = lo - tlo, thi - hi
    if wl + wh > 0:
        low = rng.random(n) * (wl + wh) < wl
        t = np.where(low, rng.uniform(tlo, lo, n), rng.uniform(hi, thi, n))
        out = np.where(strong, t, out)
    return inv(out)


def reflect_depth(pos, Z: int):
    """Depth positions mirrored into [0, Z - 1] (period 2 (Z - 1))."""
    import torch

    per = 2.0 * (Z - 1)
    m = torch.remainder(pos, per)
    return torch.where(m > Z - 1, per - m, m)


def depth_psf(x, sigma: float, noise_sd: float, gen, sd_after=None):
    """x (n, Z, Y, X) blurred along depth only (Gaussian sigma layers, replicated ends), with white noise added back so
    the noise level stays at noise_sd. With sd_after (the blurred window's noise, measured the same way as noise_sd)
    the added sd is sqrt(noise_sd^2 - sd_after^2): the scans' noise is correlated, so the white-noise rule
    (the blur keeps sum(g^2) of the variance) would over-restore it."""
    import torch

    g, r = _gauss(float(sigma), x.device)
    keep = float((g ** 2).sum())
    out = blur_z(x, float(sigma))
    if noise_sd > 0:
        add = (np.sqrt(max(0.0, float(noise_sd) ** 2 - float(sd_after) ** 2)) if sd_after is not None
               else float(noise_sd) * np.sqrt(max(0.0, 1.0 - keep)))
        out = out + add * torch.randn(x.shape, generator=gen, device=x.device)
    return torch.where(x > 0, out.clamp(1, 255), x)


def draw_g(rng, n: int, mix):
    """n factors from the mixture of uniforms [(weight, lo, hi), ...]."""
    w = np.array([m[0] for m in mix], np.float64)
    c = rng.choice(len(mix), size=n, p=w / w.sum())
    return np.array([rng.uniform(mix[i][1], mix[i][2]) for i in c], np.float32)


# ------------------------------------------------------------------------------------------------ the batch step
class GeomAugment:
    """The contact and flattening augmentations on a raw batch (the curated graph's fields), in place:
    image_u8 (B, 1, Z, Y, X) uint8, norm_const (B, 4), valid_box (B, 6), ink_slabs / sup_slabs (B, S, Y, X)."""

    def __init__(self, cfg: dict, seed: int, device="cuda"):
        import torch

        self.cfg = cfg
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed) + 7)
        self.allowed = None
        self.stats = {"windows": 0, "clean": 0, "ink": 0, "ink_reversed": 0, "front": 0, "back": 0,
                      "quality": 0, "lowpass": 0, "psf": 0, "oblique": 0, "voxel": 0, "inplane_scale": 0,
                      "thickness": 0, "inplane": 0, "depth": 0, "strong": 0, "capped": 0}
        self.strong_hist = np.zeros(8, np.int64)          # windows by their number of strong draws
        self.plan = None
        self.batches = 0

    def __call__(self, batch: dict) -> dict:
        import torch

        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            u8 = batch["image_u8"]
            dev0 = u8.device
            x = u8.to(self.device)[:, 0].float()                    # (B, Z, Y, X)
            box = batch["valid_box"]
            ink, sup = batch["ink_slabs"].to(self.device), batch["sup_slabs"].to(self.device)
            B = x.shape[0]
            changed = np.zeros(B, bool)
            # the order of the physics: the object (the ink's contrast, contact), the scan (quality, phase retrieval),
            # the render (oblique sampling, flattening)
            self.allowed = self.rng.random(B) >= (self.cfg.get("all") or {}).get("clean_p", 0.0)
            self.stats["clean"] += int((~self.allowed).sum())
            self.plan = self.make_plan(B, x.shape, box)
            if self.cfg.get("ink"):
                x, ch = self.ink(x, ink, sup)
                changed |= ch
            if self.cfg.get("contact"):
                x, ch = self.contact(x, box, u8.to(self.device)[:, 0])
                changed |= ch
            if self.cfg.get("quality"):
                x, ch = self.quality(x)
                changed |= ch
            if self.cfg.get("lowpass"):
                x, ch = self.lowpass(x, box)
                changed |= ch
                x, ch = self.psf(x)
                changed |= ch
            if self.cfg.get("oblique"):
                x, ch = self.oblique(x, box)
                changed |= ch
            if self.cfg.get("flatten"):
                x, ink, sup, ch = self.flatten(x, ink, sup, box)
                changed |= ch
            self.stats["windows"] += B
            self.batches += 1
            le = int((self.cfg.get("all") or {}).get("log_every", 0) or 0)
            if le and self.batches % le == 0:
                print(f"geom_aug after {self.batches} batches: {self.stats}; windows by strong draws "
                      f"{self.strong_hist[:4].tolist()}", flush=True)
            if changed.any():
                idx = np.flatnonzero(changed)
                ii = torch.as_tensor(idx, device=self.device)
                new = x.index_select(0, ii).round().clamp(0, 255)
                inside = box_mask(box.index_select(0, ii.to(box.device)), new.shape, self.device)
                cnt = u8_hist(new, inside).cpu().numpy()
                const = batch["norm_const"].clone()
                for j, i in enumerate(idx):
                    const[i] = torch.tensor(constants_from_counts(cnt[j]), dtype=const.dtype)
                batch["norm_const"] = const
                full = u8.to(self.device).clone()
                full.index_copy_(0, ii, new.to(torch.uint8)[:, None])
                batch["image_u8"] = full.to(dev0)
            batch["ink_slabs"] = ink.to(batch["ink_slabs"].device)
            batch["sup_slabs"] = sup.to(batch["sup_slabs"].device)
        return batch

    # -------------------------------------------------------------------------------------------- the plan
    STRONG_AXES = ("contact", "voxel", "inplane", "thickness", "lowpass", "psf", "oblique")

    def make_plan(self, B: int, shape, box) -> dict:
        """Per window, which of the capped axes apply and which draw from their tails (strong), decided for all
        sections at once so the cap favours none: contact in front (always strong when applied), voxel size, in-plane
        and thickness scale, the low-pass, the depth blur, oblique sampling. Where more than all.max_strong are
        strong, contact stays and the rest are kept at random up to the cap; the others draw from their cores."""
        Z, Y, X = shape[1:]
        bx = box.cpu().numpy()
        full = (bx[:, 0] == 0) & (bx[:, 1] == Z) & (bx[:, 2] == 0) & (bx[:, 3] == Y) & (bx[:, 4] == 0) & (bx[:, 5] == X)
        c, f, lp, o = (self.cfg.get(k) or {} for k in ("contact", "flatten", "lowpass", "oblique"))
        spec = {"contact": (c.get("p_front", 0.0), 1.0, False),
                "voxel": (f.get("voxel_p", 0.0), f.get("voxel_tail_p", 0.0), True),
                "inplane": (f.get("inplane_p", 0.0), f.get("inplane_tail_p", 0.0), True),
                "thickness": (f.get("thickness_p", 0.0), f.get("thickness_tail_p", 0.0), True),
                "lowpass": (lp.get("p", 0.0), lp.get("b_tail_p", 0.0), True),
                "psf": (lp.get("psf_p", 0.0), lp.get("psf_tail_p", 0.0), True),
                "oblique": (o.get("p", 0.0), o.get("tilt_tail_p", 0.0), True)}
        apply, req = {}, {}
        for k in self.STRONG_AXES:
            pa, pt, need_full = spec[k]
            apply[k] = (self.rng.random(B) < pa) & self.allowed & (full if need_full else True)
            req[k] = apply[k] & (self.rng.random(B) < pt)
        cap = (self.cfg.get("all") or {}).get("max_strong", None)
        strong = {k: np.zeros(B, bool) for k in self.STRONG_AXES}
        for i in range(B):
            ks = [k for k in self.STRONG_AXES if req[k][i]]
            if cap is not None and len(ks) > int(cap):
                rest = [k for k in ks if k != "contact"]
                self.rng.shuffle(rest)
                ks = (["contact"] if "contact" in ks else []) + rest
                ks = ks[:int(cap)]
                self.stats["capped"] += 1
            for k in ks:
                strong[k][i] = True
            self.strong_hist[min(len(ks), 7)] += 1
            self.stats["strong"] += len(ks)
        return {"apply": apply, "strong": strong}

    # -------------------------------------------------------------------------------------------- contact
    def levels(self, x):
        """(n, 2) air and papyrus levels (2nd / 98th percentile of the real voxels) and (n,) noise sd."""
        import torch

        sub = x[:, :, ::2, ::2]
        cnt = u8_hist(sub, sub > 0)
        a, p = hist_quantile(cnt, 0.02), hist_quantile(cnt, 0.98)
        c = x[:, :, 1:-1:2, 1:-1:2]
        hp = (c - x[:, :, 2::2, 1:-1:2]).abs()                     # neighbour differences in air
        airmask = (c < ((a + p) / 2).view(-1, 1, 1, 1)) & (c > 0)
        med = hist_quantile(u8_hist(hp, airmask), 0.5)
        sd = (1.4826 * med / math.sqrt(2)).clamp(min=0.5)
        sd = torch.where(airmask.flatten(1).sum(1) > 100, sd, torch.full_like(sd, 2.0))
        return torch.stack([a, p], 1), sd

    def donors(self, noise: np.ndarray, B: int):
        """Each window's donor: one of its two neighbours in the noise order (never itself)."""
        order = np.argsort(noise, kind="stable")
        pos = np.empty(B, int)
        pos[order] = np.arange(B)
        out = np.empty(B, int)
        for i in range(B):
            cand = [order[k] for k in (pos[i] - 1, pos[i] + 1) if 0 <= k < B]
            out[i] = cand[self.rng.integers(len(cand))]
        return out

    def contact(self, x, box, src):
        """src: the batch as it came (uint8), where donors are read, so no donor carries another window's donor."""
        import torch

        c = self.cfg["contact"]
        B, Z, Y, X = x.shape
        changed = np.zeros(B, bool)
        if B < 2:
            return x, changed
        lv, sd = self.levels(x)
        donor = self.donors(sd.cpu().numpy(), B)
        for side in ("front", "back"):
            if side == "front":                               # decided in the plan (it counts against the cap)
                sel = np.flatnonzero(self.plan["apply"]["contact"])
            else:
                sel = np.flatnonzero((self.rng.random(B) < c[f"p_{side}"]) & self.allowed)
            for k0 in range(0, sel.size, int(c["chunk"])):
                idx = sel[k0:k0 + int(c["chunk"])]
                n = idx.size
                ii = torch.as_tensor(idx, device=x.device)
                jj = torch.as_tensor(donor[idx], device=x.device)
                xs, ds = x.index_select(0, ii), src.index_select(0, jj).float()
                turn = self.rng.integers(4, size=n) if Y == X else 2 * self.rng.integers(2, size=n)
                flip = self.rng.random(n) < 0.5
                for k in range(4):                                   # the donor turned / flipped in-plane
                    for fl in (False, True):
                        g = np.flatnonzero((turn == k) & (flip == fl))
                        if g.size:
                            gi = torch.as_tensor(g, device=x.device)
                            t = torch.rot90(ds.index_select(0, gi), k, dims=(2, 3))
                            ds.index_copy_(0, gi, t.flip(3) if fl else t)
                sig = self.rng.uniform(*c["field_sigma"], n)
                F1 = smooth_noise(n, Y, X, sig, self.gen, x.device)[:, 0]
                F2 = smooth_noise(n, Y, X, sig, self.gen, x.device)[:, 0]
                lo = c["gap"][0]
                hi = torch.as_tensor(self.rng.uniform(*c["gap_hi"], n), device=x.device, dtype=torch.float32)
                pw = torch.as_tensor(self.rng.uniform(*c["gap_power"], n), device=x.device, dtype=torch.float32)
                gap = lo + (hi.view(-1, 1, 1) - lo) * F1 ** pw.view(-1, 1, 1)
                cov = self.rng.uniform(*c["coverage"], n)
                thr = torch.as_tensor(1 - cov, device=x.device, dtype=torch.float32).view(-1, 1, 1)
                cover = ((F2 - thr) / 0.15 + 0.5).clamp(0, 1)
                seam = None
                if self.rng.random() < c["seam_p"]:
                    seam = torch.as_tensor(self.rng.uniform(*c["seam_blur"], n), device=x.device, dtype=torch.float32)
                zc = Z // 2
                if side == "back":
                    xs, ds, zc = flipz(xs), flipz(ds), Z - 1 - zc
                cf = dict(c)
                if side == "back":
                    cf["body_window"] = (-c["body_window"][1], -c["body_window"][0])
                multi = self.rng.random(n) < c["multi_p"]
                if multi.any():                                      # several windings packed: the donor is first packed
                    kk = torch.as_tensor(donor[donor[idx]], device=x.device)   # against a second donor beyond it
                    d2 = src.index_select(0, kk).float().flip(2)
                    if side == "back":
                        d2 = flipz(d2)
                    g2 = c["multi_gap"][0] + (c["multi_gap"][1] - c["multi_gap"][0]) * \
                        smooth_noise(n, Y, X, sig, self.gen, x.device)[:, 0]
                    packed, _ = contact_front(ds, d2, zc, gap=g2, cover=torch.ones_like(g2),
                                              levels_x=lv.index_select(0, jj), levels_d=lv.index_select(0, kk), cfg=cf)
                    m = torch.as_tensor(multi, device=x.device).view(-1, 1, 1, 1)
                    ds = torch.where(m, packed, ds)
                out, _ = contact_front(xs, ds, zc, gap=gap, cover=cover, levels_x=lv.index_select(0, ii),
                                       levels_d=lv.index_select(0, jj), cfg=cf, seam=seam,
                                       noise_sd=sd.index_select(0, ii), gen=self.gen)
                if side == "back":
                    out = flipz(out)
                x.index_copy_(0, ii, out)
                changed[idx] = True
                self.stats[side] += n
        return x, changed

    # -------------------------------------------------------------------------------------------- ink / lowpass
    def ink(self, x, ink, sup):
        """The ink's contrast re-scaled on a share of the windows (ink_contrast). The labels are read, never changed."""
        import torch

        c = self.cfg["ink"]
        B, Z, Y, X = x.shape
        changed = np.zeros(B, bool)
        sel = np.flatnonzero((self.rng.random(B) < c["p"]) & self.allowed)
        if sel.size == 0:
            return x, changed
        lab = ink[:, 0] > 0
        sv = sup[:, 0] > 0
        for k0 in range(0, sel.size, 16):
            idx = sel[k0:k0 + 16]
            n = idx.size
            ii = torch.as_tensor(idx, device=x.device)
            xs, li, ls = x.index_select(0, ii), lab.index_select(0, ii), sv.index_select(0, ii)
            g = draw_g(self.rng, n, c["mix"])
            fl = smooth_noise(n, Y, X, self.rng.uniform(*c["field_len"], n) / 2.5, self.gen, x.device)[:, 0] * 2 - 1
            T = lambda a: torch.as_tensor(a, device=x.device, dtype=torch.float32).view(-1, 1, 1)   # noqa: E731
            gf = T(g) + c["field"] * T(np.abs(g)) * fl
            lv, _ = self.levels(xs)
            face = face_map(xs, lv, Z // 2, tuple(c["body_window"]), float(c["face_sigma"]))
            _, ok = ink_profile(xs, li, ls, c, face)
            x.index_copy_(0, ii, ink_contrast(xs, li, ls, gf, lv, c, face))
            ok = ok.cpu().numpy()
            changed[idx[ok]] = True
            self.stats["ink"] += int(ok.sum())
            self.stats["ink_reversed"] += int(((g < -0.25) & ok).sum())
        return x, changed

    def lowpass(self, x, box):
        import torch

        c = self.cfg["lowpass"]
        B = x.shape[0]
        changed = np.zeros(B, bool)
        sel = np.flatnonzero(self.plan["apply"]["lowpass"])
        for k0 in range(0, sel.size, 16):
            idx = sel[k0:k0 + 16]
            ii = torch.as_tensor(idx, device=x.device)
            bb = draw_tiered(self.rng, self.plan["strong"]["lowpass"][idx], c["b"], c.get("b_tail", c["b"]))
            x.index_copy_(0, ii, lowpass_3d(x.index_select(0, ii), bb, int(c["pad_xy"]), int(c["pad_z"])))
            changed[idx] = True
            self.stats["lowpass"] += idx.size
        return x, changed

    def psf(self, x):
        """The depth-only blur (lowpass.psf_*), the noise put back; per window."""
        import torch

        c = self.cfg["lowpass"]
        B = x.shape[0]
        changed = np.zeros(B, bool)
        sel = np.flatnonzero(self.plan["apply"]["psf"])
        if sel.size == 0:
            return x, changed
        sig = draw_tiered(self.rng, self.plan["strong"]["psf"][sel], c["psf_sigma"], c.get("psf_sigma_tail", c["psf_sigma"]))
        ii = torch.as_tensor(sel, device=x.device)
        _, sd = self.levels(x.index_select(0, ii))
        sd = sd.cpu().numpy()
        for j, i in enumerate(sel):
            xb = torch.where(x[i:i + 1] > 0, blur_z(x[i:i + 1], float(sig[j])), x[i:i + 1])
            _, sdb = self.levels(xb)                             # the noise the blur left, on the same estimator
            x[i:i + 1] = depth_psf(x[i:i + 1], float(sig[j]), float(sd[j]), self.gen, sd_after=float(sdb[0]))
        changed[sel] = True
        self.stats["psf"] += sel.size
        return x, changed

    # -------------------------------------------------------------------------------------------- quality / oblique
    def quality(self, x):
        import torch

        q = self.cfg["quality"]
        B = x.shape[0]
        changed = np.zeros(B, bool)
        sel = np.flatnonzero((self.rng.random(B) < q["p"]) & self.allowed)
        if sel.size:
            ii = torch.as_tensor(sel, device=x.device)
            xs = x.index_select(0, ii)
            lv, _ = self.levels(xs)
            x.index_copy_(0, ii, quality_field(xs, q, self.rng, self.gen, lv))
            changed[sel] = True
            self.stats["quality"] += sel.size
        return x, changed

    def face_layer(self, xs):
        """Per window the written face's layer (median over the window of the half-resolution face), for the pivot."""
        import torch
        import torch.nn.functional as F

        lv, _ = self.levels(xs)
        h = F.avg_pool2d(xs, 2, ceil_mode=True)
        h = (h + torch.cat([h[:, :1], h[:, :-1]], 1) + torch.cat([h[:, 1:], h[:, -1:]], 1)) / 3
        g = front_geometry(h, xs.shape[1] // 2, (-6, 4), lv[:, 0])
        face = torch.where(g["has"], g["face"], torch.full_like(g["face"], float("nan")))
        med = torch.nanmedian(face.flatten(1), 1).values
        return torch.where(torch.isfinite(med), med, torch.full_like(med, xs.shape[1] // 2 + 1.5)).cpu().numpy()

    def oblique(self, x, box):
        import torch
        import torch.nn.functional as F

        o = self.cfg["oblique"]
        B, Z, Y, X = x.shape
        changed = np.zeros(B, bool)
        sel = np.flatnonzero(self.plan["apply"]["oblique"])
        for k0 in range(0, sel.size, 16):
            idx = sel[k0:k0 + 16]
            ii = torch.as_tensor(idx, device=x.device)
            xs = x.index_select(0, ii)
            tilt = draw_tiered(self.rng, self.plan["strong"]["oblique"][idx], o["tilt_deg"],
                               o.get("tilt_tail", o["tilt_deg"]), log=False)
            grid = oblique_grid(idx.size, Z, Y, X, o, self.rng, self.gen, x.device, self.face_layer(xs), tilt=tilt)
            out = F.grid_sample(xs[:, None], grid, mode="bilinear", padding_mode="reflection", align_corners=False)
            x.index_copy_(0, ii, out[:, 0])
            changed[idx] = True
            self.stats["oblique"] += idx.size
        return x, changed

    # -------------------------------------------------------------------------------------------- flatten
    def flatten(self, x, ink, sup, box):
        import torch
        import torch.nn.functional as F

        f = self.cfg["flatten"]
        B, Z, Y, X = x.shape
        changed = np.zeros(B, bool)
        b = box.cpu().numpy()
        full = (b[:, 0] == 0) & (b[:, 1] == Z) & (b[:, 2] == 0) & (b[:, 3] == Y) & (b[:, 4] == 0) & (b[:, 5] == X)
        # the content scale: voxel size (3-D), the writing's size (in-plane), the sheet's thickness (depth), from the
        # plan (core or tail draws), combined into one in-plane and one depth factor and resampled once
        pa, ps = self.plan["apply"], self.plan["strong"]
        fac = {}
        for k in ("voxel", "inplane", "thickness"):
            v = np.ones(B)
            m = pa[k]
            if m.any():
                v[m] = draw_tiered(self.rng, ps[k][m], f[k], f.get(k + "_tail", f[k]))
                self.stats[{"voxel": "voxel", "inplane": "inplane_scale", "thickness": "thickness"}[k]] += int(m.sum())
            fac[k] = v
        lo, hi = f.get("scale_total", [0.0, 1e9])
        s_xy = np.clip(fac["voxel"] * fac["inplane"], lo, hi)
        s_z = np.clip(fac["voxel"] * fac["thickness"], lo, hi)
        sel = np.flatnonzero((pa["voxel"] | pa["inplane"] | pa["thickness"]) & full)
        for k0 in range(0, sel.size, 16):
            idx = sel[k0:k0 + 16]
            ii = torch.as_tensor(idx, device=x.device)
            g3, g2 = scale3d_grid(s_xy[idx], Z, Y, X, x.device, (Z - 1) / 2, s_z=s_z[idx])
            zpos = ((g3[..., 2] + 1) * Z - 1) / 2
            del g3
            # mirrored past the edges, in-plane (labels with it) and in depth: a depth zoom-out (s_z < 1) needs layers
            # the 17-layer window lacks (5 per side at 0.62x); repeating the end layer there drew streaks constant in
            # depth across a third of the window, while the mirror keeps texture and noise (the price: the outer
            # neighbouring winding, ~5 layers from the written face, mirrored in ~8 % of windows)
            xr = sample_depth(F.grid_sample(x.index_select(0, ii), g2, mode="bilinear", padding_mode="reflection",
                                            align_corners=False), reflect_depth(zpos, Z))
            x.index_copy_(0, ii, xr)
            # an in-plane zoom-out (s_xy < 1) shows mirrored papyrus past the window's edge (58 % of the window at
            # 0.65x): kept as context, not supervised, so the loss only ever comes from real papyrus
            gx = ((g2[..., 0] + 1) * X - 1) / 2
            gy = ((g2[..., 1] + 1) * Y - 1) / 2
            real = ((gx >= -0.5) & (gx <= X - 0.5) & (gy >= -0.5) & (gy <= Y - 0.5))[:, None]
            for t in (ink, sup):
                w = F.grid_sample(t.index_select(0, ii).float(), g2, mode="nearest", padding_mode="reflection",
                                  align_corners=False)
                if t is sup:
                    w = w * real.float()
                t.index_copy_(0, ii, w.to(t.dtype))
            changed[idx] = True
        sel = np.flatnonzero((self.rng.random(B) < f["p"]) & full & self.allowed)
        if sel.size:
            ii = torch.as_tensor(sel, device=x.device)
            grid, inside = inplane_grid(sel.size, Y, X, f, self.rng, self.gen, x.device)
            pm = f.get("pad", "border")                      # reflection: mirrored papyrus with mirrored labels
            xs = F.grid_sample(x.index_select(0, ii), grid, mode="bilinear", padding_mode=pm, align_corners=False)
            ks = F.grid_sample(ink.index_select(0, ii).float(), grid, mode="nearest", padding_mode=pm,
                               align_corners=False)
            ss = F.grid_sample(sup.index_select(0, ii).float(), grid, mode="nearest", padding_mode=pm,
                               align_corners=False)
            if pm != "reflection":                           # smeared border: no supervision there
                ss = ss * inside[:, None].float()
            x.index_copy_(0, ii, xs)
            ink.index_copy_(0, ii, ks.to(ink.dtype))
            sup.index_copy_(0, ii, ss.to(sup.dtype))
            changed[sel] = True
            self.stats["inplane"] += sel.size
        sel = np.flatnonzero((self.rng.random(B) < f["depth_p"]) & full & self.allowed)
        if sel.size:
            ii = torch.as_tensor(sel, device=x.device)
            pos = depth_positions(sel.size, Z, Y, X, f, self.rng, self.gen, x.device)
            x.index_copy_(0, ii, sample_depth(x.index_select(0, ii), pos))
            changed[sel] = True
            self.stats["depth"] += sel.size
        return x, ink, sup, changed


# ------------------------------------------------------------------------------------------------ install
def install(gpu_augment_cls, spec=None, seed: int = 0) -> dict:
    """Patch the curated graph's GpuAugment class (augment.GpuAugment, or the iteration pipeline's copy) so every
    batch passes through GeomAugment first. Class-level, so an instance made earlier gets it too. Returns the
    parameters used."""
    cfg = load_spec(spec)
    original = gpu_augment_cls.__call__
    if getattr(original, "_geom_aug", False):
        return cfg

    def __call__(self, batch):
        geo = getattr(self, "_geom", None)
        if geo is None:
            geo = self._geom = GeomAugment(cfg, seed=int(self.rng.integers(1 << 31)) + int(seed), device=self.device)
        geo(batch)
        return original(self, batch)

    __call__._geom_aug = True
    gpu_augment_cls.__call__ = __call__
    def active(k):
        c = cfg.get(k)
        if not c:
            return False
        if k == "contact":
            return c["p_front"] > 0 or c["p_back"] > 0
        if k == "flatten":
            return any(c.get(q, 0) > 0 for q in ("p", "depth_p", "voxel_p", "inplane_p", "thickness_p"))
        if k == "lowpass":
            return c["p"] > 0 or c.get("psf_p", 0) > 0
        return c["p"] > 0

    on = [k for k in ("ink", "contact", "quality", "lowpass", "oblique", "flatten") if active(k)]
    print(f"geom_aug: {', '.join(on) or 'nothing'} on ({ENV})", flush=True)
    return cfg


def install_from_env(gpu_augment_cls) -> dict | None:
    spec = os.environ.get(ENV)
    if not spec or spec in ("0", "off"):
        return None
    return install(gpu_augment_cls, spec)
