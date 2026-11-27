"""The training augmentation, on the GPU.

The graph is the official `default` ink graph (villa `ink_detection/data/augmentations.py`) with three changes from our
augmentation research (ink_detection/research/DATA_AND_AUGMENTATION.md):
- added: a free in-plane rotation, U(-180, 180) degrees about the depth axis (p 0.5), with an isotropic scale
  U(0.85, 1.0) (p 0.6 of those). The official graph turns only by 90 degrees; the flattened prize sheets come at any
  in-plane angle. A scale below 1 shows the papyrus up to 1.18x larger (the 8.64 um scans show it 1.11x larger than
  the 9.6 um grid) and never samples past the patch;
- removed: the image inversion, a non-monotone intensity map that shows ink with the opposite polarity under an
  unchanged label (research Tier D). The official gamma "from the bright end" is monotone and stays;
- removed: the blank-rectangle cutout, which keeps the erased pixels in the loss with their label (research Tier D).
Everything else is the official graph at its official settings (GRAPH): 90-degree turns and in-plane transposes,
smear, slice-illumination defects, the brightness gradient, blur, noise, sharpening, contrast / brightness, the
low-resolution simulation and both gammas. The +-2-slice depth jitter (17-of-21 window) stays in the dataset.

Where it runs:
- The data workers read the crops and nothing else (`raw_sample`, installed through `RawForGpu`):
  - the image as uint8, with the four constants of the official robust median / MAD normalisation computed from the
    crop's histogram (`normalization_constants`, bit-identical to the official statistics);
  - the box of real voxels (a crop partly outside its volume keeps 0 in the padding, as the official dataset does);
  - the label and supervision crops as their maxima over the depth ranges [k, Z-1-k], k < SLABS. The trainer uses
    only their depth maximum (flat mode). The official spatial transform rotates about depth and samples depth
    nearest-neighbour at a contiguous symmetric range of slices, so the depth maximum after the transform is the
    in-plane transform of one of these slab maxima.
- The trainer's prepare_model_input (install() patches it) runs `GpuAugment` on the batch before the forward pass:
  normalisation, then the graph, on whole batches with per-sample parameters, in float32 with autocast and TF32 off.
  The trainer then receives the image (B, 1, Z, Y, X) float32 and the depth maxima of the labels and supervision
  (B, 1, 1, Y, X), the only part of them it reads in flat mode.

Fidelity:
- Each transform reproduces the official one at the same parameters (tests/test_augment.py compares them on the GPU).
  The spatial transform does the official trilinear resample (rotation about depth, isotropic scale) as a bilinear
  resample of every slice on a shared grid plus a linear step along depth. That is the same interpolation, equal up to
  float rounding.
- Parameters are drawn per sample from the official distributions, by numpy (gates, scalars) and a CUDA generator
  (noise), both seeded from the run's seed. The random streams differ from the CPU workers', so outputs match in
  distribution, not bit for bit.
"""
from __future__ import annotations

import math

import numpy as np

NAME = "curated_v2_gpu"
SLABS = 3                    # slab ranges [k, Z-1-k] for k < SLABS: depth scales down to ~0.7 select among them

# The graph, in the official order: (apply probability, per-channel probability, settings). One channel here.
GRAPH = {
    "spatial": dict(p=0.5, p_scale=0.6, rotation=(-math.pi, math.pi), scale=(0.85, 1.0)),
    "rot90": dict(p=0.5, k=(1, 2, 3)),
    "transpose": dict(p=0.2),
    "smear": dict(p=0.3, shift=5, alpha=0.2, prev=3),          # along x, each slice rolled 5 along depth
    "illumination": dict(p=0.4, p_channel=0.5, num_defects=(2, 5), defect_width=(25, 50), mult=(0.3, 1.5),
                         base_p=(0.2, 0.4), base_red=(0.5, 0.9)),
    "gradient": dict(p=0.2, p_channel=0.5, loc=(-0.5, 1.5), strength=0.5),   # scale (min(patch)/6, min(patch)/2)
    "blur": dict(p=0.3, p_channel=0.5, sigma=(0.3, 1.5)),       # per axis
    "noise": dict(p=0.3, p_channel=0.5, std=(0.0, 0.2)),
    "sharpen": dict(p=0.2, p_channel=0.5, strength=(0.1, 1.5), p_clamp=0.5),
    "contrast_or_brightness": dict(p=0.3, p_channel=0.5, range=(0.75, 1.25)),   # one of the two, each p 0.3
    "additive": dict(p=0.1, p_channel=0.5, sigma=0.5),
    "low_resolution": dict(p=0.4, p_channel=0.5, scale=(0.25, 1.0)),
    "gamma_inverted": dict(p=0.2, gamma=(0.7, 1.5)),
    "gamma": dict(p=0.4, gamma=(0.7, 1.5)),
}


# ------------------------------------------------------------------------------------------------ data workers
def normalization_constants(crop: np.ndarray, percentile_lower: float = 1.0, percentile_upper: float = 99.0):
    """(lower, upper, median, scaled_mad) of the official normalize_robust on a uint8 crop, from its histogram. The
    official result is nan_to_num((clip(v, lower, upper) - median) / scaled_mad) in float32 with these constants as
    float32. Percentiles and medians are order statistics (numpy's linear interpolation); the MAD is the median of
    |clip(v) - median|; a degenerate MAD takes the official fallback (the crop's std, else half the percentile span,
    else 1)."""
    import torch

    counts = torch.bincount(torch.from_numpy(np.ascontiguousarray(crop).ravel()), minlength=256).numpy()
    vals = np.flatnonzero(counts).astype(np.float64)
    cnt = counts[counts > 0]
    cum = np.cumsum(cnt)
    n = int(cum[-1])

    def order(k: int) -> float:                                   # the k-th smallest value (0-based)
        return float(vals[np.searchsorted(cum, k, side="right")])

    def pct(q: float) -> float:                                   # numpy's 'linear' percentile
        h = (n - 1) * q / 100.0
        k = int(np.floor(h))
        a, b = order(k), order(min(k + 1, n - 1))
        return a + (h - k) * (b - a)

    lower, upper = pct(percentile_lower), pct(percentile_upper)
    clip = lambda v: min(max(v, lower), upper)                    # noqa: E731
    mid = (n - 1) / 2
    median = 0.5 * (clip(order(int(np.floor(mid)))) + clip(order(int(np.ceil(mid)))))
    dev = np.abs(np.clip(vals, lower, upper) - median)            # |clip(v) - median| per distinct value
    o = np.argsort(dev, kind="stable")
    dcum, dsort = np.cumsum(cnt[o]), dev[o]
    d_at = lambda k: float(dsort[np.searchsorted(dcum, k, side="right")])   # noqa: E731
    scaled_mad = 1.4826 * (0.5 * (d_at(int(np.floor(mid))) + d_at(int(np.ceil(mid)))))
    if not np.isfinite(scaled_mad) or scaled_mad < 1e-6:          # the official fallback
        fallback = []
        std = float(np.std(np.asarray(crop, dtype=np.float32).reshape(-1)))
        if np.isfinite(std):
            fallback.append(abs(std))
        span = upper - lower
        if np.isfinite(span):
            fallback.append(abs(span) / 2.0)
        scaled_mad = next((c for c in fallback if c >= 1e-6), None)
        if scaled_mad is None or not np.isfinite(scaled_mad):
            scaled_mad = 1.0
    return lower, upper, median, scaled_mad


class RawForGpu:
    """The training dataset's augmentation slot when the graph runs on the GPU: it marks the dataset whose samples
    leave the workers raw (`raw_sample`). Pickled with the dataset, so a spawned worker imports this module, which
    installs the raw sample path there."""

    def __init__(self, patch_size):
        self.patch_size = tuple(int(s) for s in patch_size)

    def __call__(self, **data):
        raise RuntimeError("the GPU augmentation's raw sample path is not installed in this process")


def raw_sample(self, patch, image, image_valid_slices, labels, supervision, surface_mask):
    """InkDataset._tensor_sample for a training dataset marked RawForGpu (other datasets: the official method)."""
    import torch

    if not isinstance(self.augmentations, RawForGpu):
        return _OFFICIAL_TENSOR_SAMPLE(self, patch, image, image_valid_slices, labels, supervision, surface_mask)
    if surface_mask is not None or self.emit_image_for_label or self.mode != "flat":
        raise ValueError("the GPU augmentation handles flat-mode samples without surface masks or dynamic labels")
    norm = self.config.normalization
    if norm.mode != "robust_mad":
        raise ValueError(f"the GPU augmentation normalises robust_mad only, not {norm.mode!r}")
    image = np.asarray(image)
    if image.dtype != np.uint8 or tuple(image.shape) != tuple(self.patch_size):
        raise ValueError(f"expected a uint8 crop of {tuple(self.patch_size)}, got {image.dtype} {image.shape}")
    if image_valid_slices is None:                                # entirely outside its volume: zeros, as official
        box, const = (0, 0, 0, 0, 0, 0), (0.0, 0.0, 0.0, 1.0)
    else:
        box = tuple(int(v) for s in image_valid_slices for v in (s.start, s.stop))
        const = normalization_constants(image[image_valid_slices], norm.percentile_lower, norm.percentile_upper)
    z = image.shape[0]

    def slabs(v):
        v = np.asarray(v)
        if v.dtype == np.bool_:
            v = v.astype(np.uint8)
        if v.dtype != np.uint8 or tuple(v.shape) != tuple(self.patch_size):
            raise ValueError(f"expected uint8 labels of {tuple(self.patch_size)}, got {v.dtype} {v.shape}")
        return torch.from_numpy(np.stack([v[k:z - k].max(0) for k in range(SLABS)]))

    return {"image_u8": torch.from_numpy(image)[None], "norm_const": torch.tensor(const, dtype=torch.float64),
            "valid_box": torch.tensor(box, dtype=torch.int64), "ink_slabs": slabs(labels),
            "sup_slabs": slabs(supervision), "is_unlabeled": torch.tensor(patch.is_unlabeled, dtype=torch.bool)}


def _raw_graph(patch_size):
    return RawForGpu(patch_size)


# ------------------------------------------------------------------------------------------------ GPU
def _fp32_convolutions():
    """cuDNN convolutions in full float32 (TF32 off), as the official transforms compute on the CPU."""
    import torch

    cudnn = torch.backends.cudnn
    return cudnn.flags(enabled=cudnn.enabled, benchmark=cudnn.benchmark, deterministic=cudnn.deterministic,
                       allow_tf32=False)


def _bg_contrast(rng, n: int, lo: float, hi: float) -> np.ndarray:
    """The official BGContrast: with p 0.5 (when lo < 1) U(lo, 1), else U(max(lo, 1), hi)."""
    low = (rng.random(n) < 0.5) & (lo < 1)
    return np.where(low, rng.uniform(lo, 1.0, n), rng.uniform(max(lo, 1.0), hi, n))


def _round_to_nearest_odd(v: float) -> int:
    r = round(v)
    if r % 2 == 1:
        return r
    return r + 1 if v - r >= 0 else r - 1


class GpuAugment:
    """The curated graph on a batch: `__call__(batch)` turns the workers' raw fields into the trainer's image,
    inklabels and supervision_mask, in place. Each transform is a method taking explicit per-sample parameters (the
    tests call them with the official transform's parameters)."""

    def __init__(self, patch_size, seed: int, device="cuda"):
        import torch

        self.Z, self.Y, self.X = (int(s) for s in patch_size)
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed) + 1)
        self.gradient_scale = (min(patch_size) / 6, min(patch_size) / 2)
        lap = torch.zeros(3, 3, 3)
        lap[1, 1, 1] = 6
        for i in ((0, 1, 1), (2, 1, 1), (1, 0, 1), (1, 2, 1), (1, 1, 0), (1, 1, 2)):
            lap[i] = -1
        self.laplacian = lap.view(1, 1, 3, 3, 3).to(self.device)

    # ------------------------------------------------------------------------------------------- batch
    def __call__(self, batch: dict) -> dict:
        import torch

        with torch.no_grad(), torch.autocast("cuda", enabled=False), _fp32_convolutions():
            u8 = batch.pop("image_u8")
            const, box = batch.pop("norm_const"), batch.pop("valid_box")
            ink, sup = batch.pop("ink_slabs").float(), batch.pop("sup_slabs").float()
            x = self.normalize(u8, const, box)
            x, ink, sup = self.run_graph(x, ink, sup)
            batch["image"] = x
            batch["inklabels"] = ink[:, None, None]
            batch["supervision_mask"] = sup[:, None, None]
        return batch

    def normalize(self, u8, const, box):
        """The official normalisation: (clip(v, lower, upper) - median) / scaled_mad in float32 inside the box of
        real voxels, 0 in the padding."""
        import torch

        c = const.to(self.device, torch.float64).float()         # float64 -> float32: numpy's scalar casting
        v = u8.float()
        x = (torch.clamp(v, c[:, 0, None, None, None, None], c[:, 1, None, None, None, None])
             - c[:, 2, None, None, None, None]) / c[:, 3, None, None, None, None]
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        b = box.to(self.device)
        z = torch.arange(self.Z, device=self.device)
        y = torch.arange(self.Y, device=self.device)
        xx = torch.arange(self.X, device=self.device)
        inside = ((z[None, :] >= b[:, 0:1]) & (z[None, :] < b[:, 1:2]))[:, :, None, None] \
            & ((y[None, :] >= b[:, 2:3]) & (y[None, :] < b[:, 3:4]))[:, None, :, None] \
            & ((xx[None, :] >= b[:, 4:5]) & (xx[None, :] < b[:, 5:6]))[:, None, None, :]
        return torch.where(inside[:, None], x, torch.zeros((), device=self.device))

    def run_graph(self, x, ink, sup):
        """The graph in the official order, every gate and parameter drawn per sample."""
        rng, B = self.rng, x.shape[0]
        g = GRAPH

        def gate(p, p_channel=1.0):
            return np.flatnonzero((rng.random(B) < p) & (rng.random(B) < p_channel))

        s = g["spatial"]
        idx = gate(s["p"])
        theta = rng.uniform(*s["rotation"], idx.size)
        scale = np.where(rng.random(idx.size) < s["p_scale"], rng.uniform(*s["scale"], idx.size), 1.0)
        x, ink, sup = self.spatial(x, ink, sup, idx, theta, scale)
        idx = gate(g["rot90"]["p"])
        x, ink, sup = self.rot90(x, ink, sup, idx, rng.choice(g["rot90"]["k"], idx.size))
        idx = gate(g["transpose"]["p"])
        x, ink, sup = self.transpose(x, ink, sup, idx[rng.random(idx.size) < 0.5])
        x = self.smear(x, gate(g["smear"]["p"]))
        il = g["illumination"]
        idx = gate(il["p"], il["p_channel"])
        x = self.multiply_slices(x, idx, np.stack([self.illumination_factors() for _ in idx]) if idx.size else None)
        gr = g["gradient"]
        idx = gate(gr["p"], gr["p_channel"])
        x = self.gradient(x, idx, rng.uniform(*gr["loc"], (idx.size, 3)),
                          rng.uniform(*self.gradient_scale, (idx.size, 3)), gr["strength"])
        bl = g["blur"]
        idx = gate(bl["p"], bl["p_channel"])
        x = self.blur(x, idx, rng.uniform(*bl["sigma"], (idx.size, 3)))
        no = g["noise"]
        idx = gate(no["p"], no["p_channel"])
        x = self.noise(x, idx, rng.uniform(*no["std"], idx.size))
        sh = g["sharpen"]
        idx = gate(sh["p"], sh["p_channel"])
        x = self.sharpen(x, idx, rng.uniform(*sh["strength"], idx.size), rng.random(idx.size) < sh["p_clamp"])
        cb = g["contrast_or_brightness"]
        which = rng.integers(0, 2, B)                              # OneOf: contrast or multiplicative brightness
        on = (rng.random(B) < cb["p"]) & (rng.random(B) < cb["p_channel"])
        idx = np.flatnonzero(on & (which == 0))
        x = self.contrast(x, idx, _bg_contrast(rng, idx.size, *cb["range"]))
        idx = np.flatnonzero(on & (which == 1))
        x = self.multiply(x, idx, _bg_contrast(rng, idx.size, *cb["range"]))
        ad = g["additive"]
        idx = gate(ad["p"], ad["p_channel"])
        x = self.add(x, idx, rng.normal(0.0, ad["sigma"], idx.size))
        lr = g["low_resolution"]
        idx = gate(lr["p"], lr["p_channel"])
        x = self.low_resolution(x, idx, rng.uniform(*lr["scale"], idx.size))
        gi = g["gamma_inverted"]
        idx = gate(gi["p"])
        x = self.gamma(x, idx, _bg_contrast(rng, idx.size, *gi["gamma"]), invert=True)
        ga = g["gamma"]
        idx = gate(ga["p"])
        x = self.gamma(x, idx, _bg_contrast(rng, idx.size, *ga["gamma"]), invert=False)
        return x, ink, sup

    # ------------------------------------------------------------------------------------------- helpers
    def _ix(self, idx):
        import torch

        return torch.as_tensor(np.asarray(idx, dtype=np.int64), device=self.device)

    def _vec(self, values, dtype=None):
        import torch

        return torch.as_tensor(np.asarray(values), dtype=dtype or torch.float32, device=self.device)

    @staticmethod
    def _stat(t, fn):
        """A per-sample reduction over channel and space: (n, 1, 1, 1, 1)."""
        return fn(t.reshape(t.shape[0], -1), dim=1).reshape(-1, 1, 1, 1, 1)

    # ------------------------------------------------------------------------------------------- spatial
    def affine(self, theta: float, scale: float) -> np.ndarray:
        """The official create_affine_matrix_3d([theta, 0, 0], [scale] * 3) (z, y, x order)."""
        c, s = np.cos(theta), np.sin(theta)
        rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        rs_xyz = rz @ np.eye(3) @ np.eye(3) @ np.diag([scale] * 3)
        p = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]])
        return p @ rs_xyz @ p

    def spatial(self, x, ink, sup, idx, theta, scale):
        """The official SpatialTransform (rotation about depth, isotropic scale, trilinear image, nearest labels, zero
        padding, align_corners=False), as a bilinear in-plane resample on a shared grid plus a linear step along depth.
        The label slab k whose range [k, Z-1-k] the nearest depth sampling covers is kept, else slab 0."""
        import torch
        import torch.nn.functional as F

        B = x.shape[0]
        keep = torch.zeros(B, dtype=torch.long, device=self.device)
        if len(idx) == 0:
            return x, self._pick(ink, keep), self._pick(sup, keep)
        n, Z, Y, X = len(idx), self.Z, self.Y, self.X
        A = torch.as_tensor(np.stack([self.affine(t, s) for t, s in zip(theta, scale)]), dtype=torch.float32,
                            device=self.device)
        yc = torch.linspace((1 - Y) / 2, (Y - 1) / 2, Y, device=self.device)
        xc = torch.linspace((1 - X) / 2, (X - 1) / 2, X, device=self.device)
        gy, gx = torch.meshgrid(yc, xc, indexing="ij")
        ny = gy[None] * A[:, 1, 1, None, None] + gx[None] * A[:, 2, 1, None, None]
        nx = gy[None] * A[:, 1, 2, None, None] + gx[None] * A[:, 2, 2, None, None]
        grid = torch.stack([nx / (X / 2), ny / (Y / 2)], dim=-1)            # (n, Y, X, 2): x, y
        ii = self._ix(idx)
        planes = F.grid_sample(x.index_select(0, ii)[:, 0], grid, mode="bilinear", padding_mode="zeros",
                               align_corners=False)                        # (n, Z, Y, X)
        zc = torch.linspace((1 - Z) / 2, (Z - 1) / 2, Z, device=self.device)
        zi = ((zc[None] * A[:, 0, 0, None] / (Z / 2) + 1) * Z - 1) / 2       # grid_sample's source index along z
        z0 = torch.floor(zi)
        w = (zi - z0)[:, :, None, None]
        z0 = z0.long()
        out = torch.zeros_like(planes)
        rows = torch.arange(n, device=self.device)
        for k in range(Z):
            a, b = z0[:, k], z0[:, k] + 1
            va = ((a >= 0) & (a < Z)).float()[:, None, None]
            vb = ((b >= 0) & (b < Z)).float()[:, None, None]
            out[:, k] = planes[rows, a.clamp(0, Z - 1)] * (1 - w[:, k]) * va + planes[rows, b.clamp(0, Z - 1)] \
                * w[:, k] * vb
        x.index_copy_(0, ii, out[:, None])
        zn = torch.round(zi)                                                # nearest: round half to even
        inside = (zn >= 0) & (zn <= Z - 1)
        lo = torch.where(inside, zn, torch.full_like(zn, Z)).amin(1)
        hi = torch.where(inside, zn, torch.full_like(zn, -1)).amax(1)
        k_sel = lo.long()
        if bool(((Z - 1 - hi) != lo).any() | (k_sel >= SLABS).any()):
            raise RuntimeError("a depth scale selected slices outside the label slab ranges")
        keep.index_copy_(0, ii, k_sel)
        moved = [F.grid_sample(t.index_select(0, ii), grid, mode="nearest", padding_mode="zeros",
                               align_corners=False) for t in (ink, sup)]
        ink.index_copy_(0, ii, moved[0])
        sup.index_copy_(0, ii, moved[1])
        return x, self._pick(ink, keep), self._pick(sup, keep)

    @staticmethod
    def _pick(slabs, k):
        import torch

        return slabs[torch.arange(slabs.shape[0], device=slabs.device), k]  # (B, Y, X)

    def rot90(self, x, ink, sup, idx, ks):
        for k in (1, 2, 3):
            sel = np.asarray(idx)[np.asarray(ks) == k]
            if sel.size:
                ii = self._ix(sel)
                x.index_copy_(0, ii, x.index_select(0, ii).rot90(k, dims=(3, 4)))
                ink.index_copy_(0, ii, ink.index_select(0, ii).rot90(k, dims=(1, 2)))
                sup.index_copy_(0, ii, sup.index_select(0, ii).rot90(k, dims=(1, 2)))
        return x, ink, sup

    def transpose(self, x, ink, sup, idx):
        if len(idx) == 0:
            return x, ink, sup
        ii = self._ix(idx)
        x.index_copy_(0, ii, x.index_select(0, ii).transpose(3, 4).contiguous())
        ink.index_copy_(0, ii, ink.index_select(0, ii).transpose(1, 2).contiguous())
        sup.index_copy_(0, ii, sup.index_select(0, ii).transpose(1, 2).contiguous())
        return x, ink, sup

    # ------------------------------------------------------------------------------------------- intensity
    def smear(self, x, idx):
        """The official SmearTransform(shift=(5, 0), alpha=0.2, num_prev_slices=3, smear_axis=3): along x, slice i
        becomes (1 - alpha) * slice_i + alpha * mean of the three previous (already smeared) slices, each rolled 5
        along depth."""
        import torch

        if len(idx) == 0:
            return x
        sm = GRAPH["smear"]
        ii = self._ix(idx)
        m = x.index_select(0, ii)[:, 0].permute(3, 0, 1, 2).contiguous()     # (X, n, Z, Y)
        prev, alpha = sm["prev"], sm["alpha"]
        rolled = [torch.roll(m[j], shifts=sm["shift"], dims=1) for j in range(prev)]
        for i in range(prev, m.shape[0]):
            agg = torch.zeros_like(m[i])
            for r in rolled[-prev:]:
                agg = agg + r
            agg = agg / float(prev)
            m[i] = (1 - alpha) * m[i] + alpha * agg
            rolled.append(torch.roll(m[i], shifts=sm["shift"], dims=1))
            rolled.pop(0)
        return x.index_copy_(0, ii, m.permute(1, 2, 3, 0)[:, None])

    def illumination_factors(self) -> np.ndarray:
        """The official InhomogeneousSliceIlluminationTransform defects along depth (float32 per slice)."""
        il, rng, Z = GRAPH["illumination"], self.rng, self.Z
        f = np.ones(Z, np.float32)
        z = np.arange(Z, dtype=np.float32)
        for _ in range(int(np.round(rng.uniform(*il["num_defects"])))):
            sigma = rng.uniform(*il["defect_width"])
            pos = int(rng.integers(0, Z))
            t = np.exp(-0.5 * ((z - pos) / max(sigma, 1e-6)) ** 2).astype(np.float32)
            t = t / max(t.max(), 1e-6)
            f = f * (1 - t * (1 - float(rng.uniform(*il["mult"]))))
        f = np.clip(f, 0.1, 1.0)
        ps = np.ones(Z, np.float32) / Z + (1 - f) / Z
        ps = ps / max(ps.sum(), 1e-6)
        k = int(np.round(rng.uniform(*il["base_p"]) * Z))
        if k > 0:                                                  # weighted draw without replacement
            pf = ps.astype(np.float64)
            sel = rng.choice(Z, size=k, replace=False, p=pf / pf.sum())
            f[sel] = f[sel] * rng.uniform(*il["base_red"], k).astype(np.float32)
        return np.clip(f, 0.1, 2.0).astype(np.float32)

    def multiply_slices(self, x, idx, factors):
        if len(idx) == 0:
            return x
        ii = self._ix(idx)
        return x.index_copy_(0, ii, x.index_select(0, ii) * self._vec(factors)[:, None, :, None, None])

    def gradient_kernels(self, locs, scales):
        """The official LocalTransform._generate_kernel per sample (Gaussian CDF differences per axis, outer product,
        rescaled to [0, 1]), then mean-centred and divided by the largest magnitude (n, 1, Z, Y, X)."""
        import torch
        from scipy.stats import norm

        shape = (self.Z, self.Y, self.X)
        prof = [[np.diff(norm.cdf(np.arange(-0.5, s + 0.5, dtype=np.float32), loc=l[d] * s, scale=sc[d]))
                 .astype(np.float32) for d, s in enumerate(shape)] for l, sc in zip(locs, scales)]
        kz, ky, kx = (self._vec(np.stack([p[d] for p in prof])) for d in range(3))
        k = (kz[:, :, None, None] * ky[:, None, :, None]) * kx[:, None, None, :]
        k = k - k.reshape(k.shape[0], -1).amin(1).reshape(-1, 1, 1, 1)
        mx = k.reshape(k.shape[0], -1).amax(1).reshape(-1, 1, 1, 1)
        k = torch.where(mx > 0, k / torch.where(mx > 0, mx, torch.ones_like(mx)), k)
        k = k - k.reshape(k.shape[0], -1).mean(1).reshape(-1, 1, 1, 1)
        ma = k.abs().reshape(k.shape[0], -1).amax(1).reshape(-1, 1, 1, 1)
        k = torch.where(ma > 1e-8, k / torch.where(ma > 1e-8, ma, torch.ones_like(ma)), k)
        return k[:, None]

    def gradient(self, x, idx, locs, scales, strength):
        if len(idx) == 0:
            return x
        ii = self._ix(idx)
        return x.index_copy_(0, ii, x.index_select(0, ii) + self.gradient_kernels(locs, scales) * strength)

    @staticmethod
    def blur_kernel(sigma: float):
        """The official _build_kernel(sigma, truncate=6) (blur_dimension's default)."""
        import torch

        size = _round_to_nearest_odd(sigma * 6 + 0.5)
        half = (size - 1) * 0.5
        t = torch.linspace(-half, half, steps=size, dtype=torch.float32)
        pdf = torch.exp(-0.5 * (t / torch.tensor(sigma, dtype=torch.float32)).pow(2))
        return pdf / pdf.sum()

    def blur(self, x, idx, sigmas):
        """The official GaussianBlurTransform (per-axis sigma; separable, reflect padding, depth then y then x): one
        grouped convolution per axis, each sample's kernel zero-padded to the largest."""
        import torch
        import torch.nn.functional as F

        if len(idx) == 0:
            return x
        ii = self._ix(idx)
        t = x.index_select(0, ii)[:, 0][None]                               # (1, n, Z, Y, X)
        n = t.shape[1]
        for d in range(3):
            ks = [self.blur_kernel(float(s)) for s in sigmas[:, d]]
            size = max(k.numel() for k in ks)
            w = torch.zeros(n, size)
            for i, k in enumerate(ks):
                off = (size - k.numel()) // 2
                w[i, off:off + k.numel()] = k
            shape = [n, 1, 1, 1, 1]
            shape[2 + d] = size
            r = size // 2
            pad = [0] * 6
            pad[2 * (2 - d)] = pad[2 * (2 - d) + 1] = r
            with _fp32_convolutions():
                t = F.conv3d(F.pad(t, pad, mode="reflect"), w.view(shape).to(self.device), groups=n)
        return x.index_copy_(0, ii, t[0][:, None])

    def noise(self, x, idx, stds):
        import torch

        if len(idx) == 0:
            return x
        ii = self._ix(idx)
        t = x.index_select(0, ii)
        z = torch.randn(t.shape, generator=self.gen, device=self.device, dtype=t.dtype)
        return x.index_copy_(0, ii, t + z * self._vec(stds)[:, None, None, None, None])

    def sharpen(self, x, idx, strengths, clamp):
        """The official SharpeningTransform: x + strength * 6-neighbour Laplacian (replicate padding), optionally
        clamped to the sample's range."""
        import torch
        import torch.nn.functional as F

        if len(idx) == 0:
            return x
        ii = self._ix(idx)
        t = x.index_select(0, ii)
        with _fp32_convolutions():
            lap = F.conv3d(F.pad(t, (1, 1, 1, 1, 1, 1), mode="replicate"), self.laplacian)
        out = t + self._vec(strengths)[:, None, None, None, None] * lap
        c = self._vec(clamp, torch.bool)[:, None, None, None, None]
        lo, hi = self._stat(t, torch.amin), self._stat(t, torch.amax)
        return x.index_copy_(0, ii, torch.where(c, torch.minimum(torch.maximum(out, lo), hi), out))

    def contrast(self, x, idx, factors):
        """The official ContrastTransform(preserve_range=True): (x - mean) * factor + mean, clamped to the range."""
        import torch

        if len(idx) == 0:
            return x
        ii = self._ix(idx)
        t = x.index_select(0, ii)
        mean, lo, hi = self._stat(t, torch.mean), self._stat(t, torch.amin), self._stat(t, torch.amax)
        out = (t - mean) * self._vec(factors)[:, None, None, None, None] + mean
        return x.index_copy_(0, ii, torch.minimum(torch.maximum(out, lo), hi))

    def multiply(self, x, idx, factors):
        if len(idx) == 0:
            return x
        ii = self._ix(idx)
        return x.index_copy_(0, ii, x.index_select(0, ii) * self._vec(factors)[:, None, None, None, None])

    def add(self, x, idx, shifts):
        if len(idx) == 0:
            return x
        ii = self._ix(idx)
        return x.index_copy_(0, ii, x.index_select(0, ii) + self._vec(shifts)[:, None, None, None, None])

    def low_resolution(self, x, idx, scales):
        """The official SimulateLowResolutionTransform: nearest-exact down to round(size * scale) per axis, trilinear
        back (each sample its own shape)."""
        import torch.nn.functional as F

        if len(idx) == 0:
            return x
        shape = (self.Z, self.Y, self.X)
        for i, s in zip(idx, scales):
            s32 = float(np.float32(s))
            small = F.interpolate(x[i:i + 1], [round(d * s32) for d in shape], mode="nearest-exact")
            x[i:i + 1] = F.interpolate(small, shape, mode="trilinear")
        return x

    def gamma(self, x, idx, gammas, invert: bool):
        """The official GammaTransform with retain_stats (p 1): optionally inverted, min-range power curve, then the
        mean and std restored."""
        import torch

        if len(idx) == 0:
            return x
        ii = self._ix(idx)
        t = x.index_select(0, ii)
        if invert:
            t = -t
        mean, std = self._stat(t, torch.mean), self._stat(t, torch.std)
        lo = self._stat(t, torch.amin)
        rng = self._stat(t, torch.amax) - lo
        t = torch.pow((t - lo) / torch.clamp(rng, min=1e-7), self._vec(gammas)[:, None, None, None, None]) * rng + lo
        t = (t - self._stat(t, torch.mean)) * (std / torch.clamp(self._stat(t, torch.std), min=1e-7)) + mean
        if invert:
            t = -t
        return x.index_copy_(0, ii, t)


# ------------------------------------------------------------------------------------------------ install
_OFFICIAL_TENSOR_SAMPLE = None
_OFFICIAL_PREPARE = None
INSTANCE = None                                                   # the run's GpuAugment (overlap.py runs it ahead)


def install_worker_side() -> None:
    """The training dataset's raw sample path and the direct crop reads (fast_io.py). Runs at import of this module, so
    spawned data workers, which import it to unpickle RawForGpu, get it too."""
    global _OFFICIAL_TENSOR_SAMPLE
    try:
        from vesuvius.ink_detection.data.dataset import InkDataset
    except Exception:                                             # noqa: BLE001 - vesuvius not installed (tests)
        return
    if InkDataset._tensor_sample is not raw_sample:
        _OFFICIAL_TENSOR_SAMPLE = InkDataset._tensor_sample
        InkDataset._tensor_sample = raw_sample
    from ink9um_train import fast_io

    fast_io.install()


def install(patch_size=None, seed: int = 0) -> None:
    """Make the official `default` preset mark training datasets RawForGpu, and the trainer's prepare_model_input run
    the graph on raw batches (patch_size and seed: the run's)."""
    global _OFFICIAL_PREPARE, INSTANCE
    import vesuvius.ink_detection.data.augmentations as A

    install_worker_side()
    A.create_default_training_transforms = _raw_graph
    if patch_size is None:
        return
    from vesuvius.ink_detection.training import train as T

    if _OFFICIAL_PREPARE is None:
        _OFFICIAL_PREPARE = T.prepare_model_input
    import os
    import time

    import torch

    aug = INSTANCE = GpuAugment(patch_size, seed=seed)
    timing = int(os.environ.get("INK9UM_AUG_TIMING", "0") or 0)   # N: the augmentation's GPU time, every N batches
    spent = {"n": 0, "s": 0.0}

    def prepare_model_input(batch, config):
        if "image_u8" in batch:
            if timing:                                   # synchronised: the trainer's per-step .item() drains anyway
                torch.cuda.synchronize()
                t = time.perf_counter()
                aug(batch)
                torch.cuda.synchronize()
                spent["s"] += time.perf_counter() - t
                spent["n"] += 1
                if spent["n"] % timing == 0:
                    print(f"augment timing: {1000 * spent['s'] / spent['n']:.1f} ms per batch over {spent['n']} "
                          f"batches", flush=True)
            else:
                aug(batch)
        return _OFFICIAL_PREPARE(batch, config)

    T.prepare_model_input = prepare_model_input


install_worker_side()
