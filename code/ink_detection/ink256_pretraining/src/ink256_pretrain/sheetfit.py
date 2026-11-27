"""Stage `fit` (per site): the sheets crossing a small oriented box, as smooth height fields fitted to the official m7.

No voxel-level separation and no global unwrapping. Herculaneum scrolls are crushed: their windings are not circles
about the scroll axis but bend, fold and run in every direction, so each site gets its own frame.

1. Frame: at the site's centre, the m7 in a ~1.6 mm cube (gathered from a GPU chunk pool, pool.py) gives the local
   sheet normal n0 as the dominant eigenvector of the structure tensor of its smoothed gradient; the coherence
   (lambda1 - lambda2) / (lambda1 + lambda2) measures how cleanly the sheets there are parallel (a site below
   MIN_COHERENCE is skipped). t1 = the scroll axis (z) projected onto the tangent plane, t2 = n0 x t1.
2. Sample: the m7 on the box grid p0 + a t1 + b t2 + d n0 - rows a and columns b every STEP voxels over BOX_MM,
   depth d one voxel apart over +-HALF_DEPTH_MM - by trilinear gathers from a GPU pool of exactly the m7 chunks the
   box touches. A value >= 128 (of 255) is surface.
3. Crossings: along every depth column, each run of surface voxels is one crossing at its centre; runs cut by the
   box's depth ends are dropped, runs thicker than FUSED x the layer spacing (two pressed layers in one band) too.
   The layer spacing is the median gap between consecutive crossings in the box.
4. Seeds: in each of nine blocks (3 x 3 over the box), the crossings' depths histogrammed; one sheet per peak, peaks
   at least half a spacing apart. The block with the most seeds grows first; a seed of another block that no grown
   sheet explains (none within half a spacing there) becomes a new sheet.
5. Growth, every sheet at once, each in rings of cells outward from its own block: a sheet's predicted depth
   (Gaussian normalised convolution of the crossings it accepted so far; a wider kernel where it has none nearby)
   takes the nearest crossing within TOL x spacing (binary search in the column's sorted crossings); a crossing two
   sheets claim goes to the nearer. REFINE passes then re-match every cell against predictions from all of them.
6. Sheets: the accepted crossings smoothed (SIGMA_FINAL); a cell is kept where the sheet has support nearby, its slope
   against the frame is moderate (MAX_SLOPE), no other sheet comes within AMBIG x spacing (two sheets on one layer:
   a jump), and no step to a neighbouring cell exceeds JUMP x spacing. The largest connected piece is the sheet if it
   is large enough (MIN_AREA_MM2, MIN_SIDE_MM).
A jump onto a neighbouring winding that slips through costs a little noise, which pretraining tolerates (no labels).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .pool import ChunkPool, keys_for_points
from .remote import ZarrArray


@dataclass
class FitConfig:
    box_mm: float = 6.0            # the box's side in the sheet's plane
    half_depth_mm: float = 2.0     # the box's half depth along the normal
    step_vox: float = 4.0          # fit grid: rows / columns every STEP voxels
    frame_cube_mm: float = 1.6     # the cube the normal is measured in
    frame_stride: int = 3          # its sample spacing, voxels
    min_coherence: float = 0.35
    k_max: int = 96                # crossings kept per column
    fused: float = 0.8             # runs thicker than this x spacing are pressed layers: dropped
    tol: float = 0.35              # a crossing is accepted within this x spacing of the prediction
    ratio: float = 0.0             # ... and below ratio x the second-nearest crossing's distance (0: off)
    raw_jumps: bool = False        # also cut where the accepted crossings themselves hop between neighbouring cells
    ambig: float = 0.30            # two sheets closer than this x spacing: both cut there
    jump: float = 0.35             # a step between neighbouring cells above this x spacing cuts the cell
    sigma_pred: float = 6.0        # cells, the prediction kernel
    sigma_far: float = 24.0        # cells, the fallback where a sheet has no crossing within sigma_pred
    sigma_final: float = 2.0       # cells, the sheet's smoothing
    ring: float = 4.0              # cells per growth ring
    block: int = 6                 # half size of the seed block, cells
    seed_frac: float = 0.3         # a seed peak holds crossings in at least this share of the block's cells
    refine: int = 2
    min_support: float = 0.3       # share of accepted cells within ~sigma_pred
    max_slope: float = 1.0         # |grad depth| against the frame (1 = 45 degrees)
    min_area_mm2: float = 12.0
    min_side_mm: float = 3.0
    batch_rows: int = 16           # grid rows sampled per pool pass


@dataclass
class Frame:
    p0: np.ndarray                 # (3,) z, y, x (processed voxels)
    t1: np.ndarray                 # (3,) row direction (the axis projected onto the plane)
    t2: np.ndarray                 # (3,) column direction
    n0: np.ndarray                 # (3,) depth direction (the sheets' normal)
    a: np.ndarray                  # (Nz,) row coordinates, voxels
    b: np.ndarray                  # (Nt,) column coordinates, voxels
    d: np.ndarray                  # (Nd,) depth coordinates, voxels
    step: float
    coherence: float

    def points(self, rows: slice, dev):
        import torch

        a = torch.as_tensor(self.a[rows], dtype=torch.float32, device=dev)
        b = torch.as_tensor(self.b, dtype=torch.float32, device=dev)
        d = torch.as_tensor(self.d, dtype=torch.float32, device=dev)
        p0, t1, t2, n0 = (torch.as_tensor(v, dtype=torch.float32, device=dev) for v in (self.p0, self.t1, self.t2,
                                                                                         self.n0))
        P = (p0 + a[:, None, None, None] * t1 + b[None, :, None, None] * t2 + d[None, None, :, None] * n0)
        return P.reshape(-1, 3)

    def to_xyz(self, a, b, depth):
        """Torch: points for row coords a, column coords b, depths (broadcast)."""
        import torch

        dev = depth.device
        p0, t1, t2, n0 = (torch.as_tensor(v, dtype=torch.float32, device=dev) for v in (self.p0, self.t1, self.t2,
                                                                                         self.n0))
        return p0 + a[..., None] * t1 + b[..., None] * t2 + depth[..., None] * n0


@dataclass
class Sheet:
    index: int                     # sheet index in the box (along n0)
    r: np.ndarray                  # (Nz, Nt) float32 depth along n0, voxels (NaN outside)
    mask: np.ndarray               # (Nz, Nt) bool
    area_mm2: float
    stats: dict = field(default_factory=dict)


def _gauss3(x, sigma: float):
    import torch
    import torch.nn.functional as F

    rad = max(1, int(math.ceil(3 * sigma)))
    t = torch.arange(-rad, rad + 1, device=x.device, dtype=torch.float32)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    y = x[None, None]
    y = F.conv3d(y, k.view(1, 1, -1, 1, 1), padding=(rad, 0, 0))
    y = F.conv3d(y, k.view(1, 1, 1, -1, 1), padding=(0, rad, 0))
    y = F.conv3d(y, k.view(1, 1, 1, 1, -1), padding=(0, 0, rad))
    return y[0, 0]


def local_frame(m7: ZarrArray, centre, pitch_um: float, cfg: FitConfig, dev):
    """(n0, t1, t2, coherence) of the sheets around centre, from the m7's structure tensor."""
    import torch

    half = cfg.frame_cube_mm * 1000.0 / pitch_um / 2
    s = cfg.frame_stride
    ax = torch.arange(-half, half + 1e-6, s, device=dev, dtype=torch.float32)
    Z, Y, X = torch.meshgrid(ax, ax, ax, indexing="ij")
    c = torch.as_tensor(np.asarray(centre, np.float32), device=dev)
    pts = torch.stack([Z, Y, X], -1).reshape(-1, 3) + c
    keys = keys_for_points(pts, m7.chunks, m7.shape, pad=1.5, stride=7)
    pool = ChunkPool(m7, keys, dev)
    f = (pool.sample(pts) / 255.0).view(Z.shape)
    del pool
    if float(f.mean()) < 0.01:
        return None
    f = _gauss3(f, 1.0)
    gz = torch.zeros_like(f)
    gy = torch.zeros_like(f)
    gx = torch.zeros_like(f)
    gz[1:-1] = (f[2:] - f[:-2]) / 2
    gy[:, 1:-1] = (f[:, 2:] - f[:, :-2]) / 2
    gx[:, :, 1:-1] = (f[:, :, 2:] - f[:, :, :-2]) / 2
    G = torch.stack([gz, gy, gx], -1).reshape(-1, 3).double()
    J = G.t() @ G
    w, V = torch.linalg.eigh(J)                          # ascending eigenvalues
    l1, l2 = float(w[2]), float(w[1])
    coh = (l1 - l2) / max(l1 + l2, 1e-12)
    n0 = V[:, 2].float().cpu().numpy()
    n0 /= np.linalg.norm(n0)
    ez = np.array([1.0, 0.0, 0.0])
    t1 = ez - ez.dot(n0) * n0
    if np.linalg.norm(t1) < 0.3:                          # sheet near-horizontal: rows along y instead
        ey = np.array([0.0, 1.0, 0.0])
        t1 = ey - ey.dot(n0) * n0
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(n0, t1)
    t2 /= np.linalg.norm(t2)
    return n0, t1, t2, coh


def make_frame(centre, n0, t1, t2, coh, pitch_um: float, cfg: FitConfig) -> Frame:
    L = cfg.box_mm * 1000.0 / pitch_um
    D = cfg.half_depth_mm * 1000.0 / pitch_um
    n = max(2, int(round(L / cfg.step_vox)))
    a = (np.arange(n) - (n - 1) / 2) * cfg.step_vox
    d = np.arange(-math.ceil(D), math.ceil(D) + 1, 1.0)
    return Frame(np.asarray(centre, np.float64), t1, t2, n0, a, a.copy(), d, cfg.step_vox, coh)


def sample_m7(m7: ZarrArray, fr: Frame, cfg: FitConfig, dev):
    """(Nz, Nt, Nd) bool surface map on the box grid, and download / pool statistics."""
    import torch

    t0 = time.time()
    keys = set()
    for s in range(0, len(fr.a), cfg.batch_rows):
        keys.update(keys_for_points(fr.points(slice(s, s + cfg.batch_rows), dev), m7.chunks, m7.shape, pad=1.5,
                                    stride=3))
    fetched = m7.fetch(sorted(keys))
    t1 = time.time()
    pool = ChunkPool(m7, keys, dev, fetched)
    del fetched
    out = torch.zeros((len(fr.a), len(fr.b), len(fr.d)), dtype=torch.bool, device=dev)
    for s in range(0, len(fr.a), cfg.batch_rows):
        rows = slice(s, s + cfg.batch_rows)
        n = len(fr.a[rows])
        out[rows] = (pool.sample(fr.points(rows, dev)) >= 128).view(n, len(fr.b), len(fr.d))
    st = {"m7_chunks": pool.n_keys, "m7_present": pool.n_present, "m7_fetch_s": round(t1 - t0, 1),
          "m7_sample_s": round(time.time() - t1, 1)}
    del pool
    return out, st


def crossings(M, d0: float, cfg: FitConfig):
    """Run centres along depth per column: C (Ncol, K) sorted, +inf padded; thickness T (Ncol, K); spacing."""
    import torch

    nz, nt, nd = M.shape
    dev = M.device
    pad = torch.zeros((nz, nt, 1), dtype=torch.int8, device=dev)
    Mp = torch.cat([pad, M.to(torch.int8), pad], -1)
    dd = Mp[..., 1:] - Mp[..., :-1]                      # +1 at a run's first voxel, -1 one past its last
    st = torch.nonzero(dd == 1)
    en = torch.nonzero(dd == -1)
    a, b = st[:, 2], en[:, 2]
    col = st[:, 0] * nt + st[:, 1]
    centre = d0 + (a + b - 1).float() / 2
    thick = (b - a).float()
    keep = (a > 0) & (b < nd)                            # runs cut by the box's depth ends are dropped
    ncol = nz * nt
    counts = torch.bincount(col, minlength=ncol)
    first = torch.cumsum(counts, 0) - counts
    rank = torch.arange(col.numel(), device=dev) - first[col]
    K = cfg.k_max
    ok = keep & (rank < K)
    C = torch.full((ncol, K), float("inf"), device=dev)
    T = torch.zeros((ncol, K), device=dev)
    C[col[ok], rank[ok]] = centre[ok]
    T[col[ok], rank[ok]] = thick[ok]
    C, o = torch.sort(C, dim=1)                          # dropped runs leave gaps: re-sort
    T = torch.gather(T, 1, o)
    gaps = (C[:, 1:] - C[:, :-1])
    gaps = gaps[torch.isfinite(gaps)]
    gaps = gaps[(gaps >= 3) & (gaps <= 80)]
    spacing = float(gaps.median()) if gaps.numel() > 100 else float("nan")
    if math.isfinite(spacing):                           # pressed layers in one band: dropped
        C = torch.where(T > cfg.fused * spacing, torch.full_like(C, float("inf")), C)
        C, o = torch.sort(C, dim=1)
        T = torch.gather(T, 1, o)
    return C, T, spacing


def _gauss_blur(x, sigma: float):
    """Separable Gaussian blur of (B, H, W) with zero padding."""
    import torch
    import torch.nn.functional as F

    rad = max(1, int(math.ceil(3 * sigma)))
    t = torch.arange(-rad, rad + 1, device=x.device, dtype=torch.float32)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    y = x[:, None].float()
    y = F.conv2d(y, k.view(1, 1, -1, 1), padding=(rad, 0))
    y = F.conv2d(y, k.view(1, 1, 1, -1), padding=(0, rad))
    return y[:, 0]


def _nconv(acc, w, sigma):
    import torch

    num = _gauss_blur(torch.nan_to_num(acc) * w, sigma)
    den = _gauss_blur(w, sigma)
    return num / den.clamp_min(1e-12), den


def _block_seeds(C, nz, nt, spacing, cfg: FitConfig, kc: int, jc: int) -> list[float]:
    """Seed depths in the block around (kc, jc): peaks of the crossings' depth histogram, >= half a spacing apart."""
    import torch

    b = cfg.block
    k0, k1 = max(0, kc - b), min(nz, kc + b + 1)
    j0, j1 = max(0, jc - b), min(nt, jc + b + 1)
    cols = (torch.arange(k0, k1, device=C.device)[:, None] * nt + torch.arange(j0, j1, device=C.device)[None])
    vals = C[cols.reshape(-1)]
    ncell = vals.shape[0]
    v = vals[torch.isfinite(vals)]
    if v.numel() < ncell:
        return []
    lo, hi = float(v.min()), float(v.max())
    nb = int(hi - lo) + 3
    hist = torch.zeros(nb, device=C.device)
    hist.scatter_add_(0, (v - lo + 1).round().long().clamp(0, nb - 1), torch.ones_like(v))
    tk = torch.arange(-3, 4, device=C.device, dtype=torch.float32)
    kern = torch.exp(-0.5 * tk ** 2)
    kern = kern / kern.sum()
    hs = torch.nn.functional.conv1d(hist[None, None], kern[None, None], padding=3).reshape(-1)
    # a layer whose crossings all fall within +-1 bin peaks at ~0.4 of their count after the sigma-1 smoothing
    peak = (hs >= torch.roll(hs, 1)) & (hs >= torch.roll(hs, -1)) & (hs >= cfg.seed_frac * ncell * 0.4)
    idx = torch.nonzero(peak).reshape(-1)
    order = torch.argsort(hs[idx], descending=True)
    chosen = []
    for i in idx[order].tolist():
        r = lo - 1 + i
        if all(abs(r - c) >= 0.5 * spacing for c in chosen):
            chosen.append(r)
    return sorted(chosen)


def _blocks(nz, nt):
    """The 3 x 3 candidate seed blocks."""
    return [(int(nz * fz), int(nt * ft)) for fz in (1 / 6, 1 / 2, 5 / 6) for ft in (1 / 6, 1 / 2, 5 / 6)]


def _match(C, cells, pred_cells, tol, ratio: float = 0.0):
    """Nearest crossing to each prediction: C (Ncol, K) sorted; cells (n,) column ids; pred_cells (M, n).
    A crossing is accepted within tol and, with ratio > 0, only when it is unambiguous: its distance below ratio x the
    second-nearest crossing's (where windings press together, the nearest one is as likely the neighbour).
    Returns (depth (M, n) with NaN where none is accepted, run index (M, n))."""
    import torch

    Cr = C[cells]                                         # (n, K)
    p = pred_cells.t().contiguous()                       # (n, M)
    K = Cr.shape[1]
    idx = torch.searchsorted(Cr, p)                       # (n, M)
    cand = torch.stack([(idx + o).clamp(0, K - 1) for o in (-2, -1, 0, 1)], -1)        # (n, M, 4)
    vals = torch.gather(Cr[:, None, :].expand(-1, p.shape[1], -1), 2, cand)            # (n, M, 4)
    dist = (vals - p[..., None]).abs()
    dist = torch.where(torch.isfinite(dist), dist, torch.full_like(dist, float("inf")))
    # duplicates from the clamping are the same crossing: count each index once
    dup = torch.zeros_like(dist, dtype=torch.bool)
    for q in range(1, 4):
        dup[..., q] = (cand[..., q:q + 1] == cand[..., :q]).any(-1)
    dist = torch.where(dup, torch.full_like(dist, float("inf")), dist)
    d_sorted, order = torch.sort(dist, -1)
    d1, d2 = d_sorted[..., 0], d_sorted[..., 1]
    ri = torch.gather(cand, 2, order[..., :1])[..., 0]
    val = torch.gather(vals, 2, order[..., :1])[..., 0]
    ok = torch.isfinite(d1) & (d1 <= tol)
    if ratio > 0:
        ok &= d1 < ratio * d2
    M = p.shape[1]
    key = (torch.arange(p.shape[0], device=C.device)[:, None] * K + ri)
    score = torch.where(ok, d1 + torch.arange(M, device=C.device)[None] * 1e-4, torch.full_like(d1, float("inf")))
    best = torch.full((p.shape[0] * K,), float("inf"), device=C.device)
    best.scatter_reduce_(0, key.reshape(-1), score.reshape(-1), reduce="amin")
    ok = ok & (score <= best[key] + 1e-7)
    rad = torch.where(ok, val, torch.full_like(val, float("nan")))
    return rad.t(), ri.t()


def fit(m7: ZarrArray, v, site, cfg: FitConfig, device) -> tuple[list[Sheet], Frame | None, dict]:
    import torch
    from scipy import ndimage

    t0 = time.time()
    dev = torch.device(device)
    centre = (site.zc, site.yc, site.xc)
    lf = local_frame(m7, centre, v.pitch_um, cfg, dev)
    if lf is None:
        return [], None, {"reason": "no m7 surface at the site"}
    n0, t1, t2, coh = lf
    st = {"coherence": round(coh, 3), "normal": [round(float(x), 3) for x in n0]}
    if coh < cfg.min_coherence:
        st["reason"] = f"coherence {coh:.2f} < {cfg.min_coherence}"
        return [], None, st
    fr = make_frame(centre, n0, t1, t2, coh, v.pitch_um, cfg)
    M, st2 = sample_m7(m7, fr, cfg, dev)
    st.update(st2)
    C, T, spacing = crossings(M, float(fr.d[0]), cfg)
    del M
    nz, nt = len(fr.a), len(fr.b)
    st.update({"grid": [nz, nt, len(fr.d)], "spacing_vox": round(spacing, 2) if math.isfinite(spacing) else None})
    if not math.isfinite(spacing):
        st["reason"] = "too few crossings"
        return [], fr, st
    blocks = [(blk, _block_seeds(C, nz, nt, spacing, cfg, *blk)) for blk in _blocks(nz, nt)]
    blocks = sorted([bs for bs in blocks if bs[1]], key=lambda bs: -len(bs[1]))
    if not blocks:
        st["reason"] = "no seed block"
        return [], fr, st
    kk, jj = torch.meshgrid(torch.arange(nz, device=dev), torch.arange(nt, device=dev), indexing="ij")
    allc = (kk * nt + jj).reshape(-1)
    tol = cfg.tol * spacing

    def grow(seeds):
        """Grow every seed (depth, kc, jc) at once, each in rings from its own block; then REFINE passes."""
        Mw = len(seeds)
        sd = torch.tensor([s_[0] for s_ in seeds], device=dev, dtype=torch.float32)
        kc_ = torch.tensor([s_[1] for s_ in seeds], device=dev, dtype=torch.float32)
        jc_ = torch.tensor([s_[2] for s_ in seeds], device=dev, dtype=torch.float32)
        dist = torch.sqrt((kk[None] - kc_[:, None, None]) ** 2 + (jj[None] - jc_[:, None, None]) ** 2)
        acc = torch.full((Mw, nz, nt), float("nan"), device=dev)
        wt = torch.zeros((Mw, nz, nt), device=dev)
        seed_map = sd[:, None, None].expand(Mw, nz, nt)

        def predict():
            p1, d1 = _nconv(acc, wt, cfg.sigma_pred)
            p2, d2 = _nconv(acc, wt, cfg.sigma_far)
            return torch.where(d1 > 0.02, p1, torch.where(d2 > 1e-4, p2, seed_map))

        rho_prev, rho = -1.0, float(cfg.block)
        dmax = float(dist.max())
        while rho_prev < dmax:
            ring = (dist > rho_prev) & (dist <= rho)                    # (Mw, nz, nt), each sheet its own ring
            if bool(ring.any()):
                pred = predict()
                rad, _ = _match(C, allc, pred.reshape(Mw, -1), tol, cfg.ratio)
                rad = rad.view(Mw, nz, nt)
                acc = torch.where(ring, rad, acc)
                wt = torch.where(ring, torch.isfinite(rad).float(), wt)
            rho_prev, rho = rho, rho + cfg.ring
        for _ in range(cfg.refine):
            pred = predict()
            rad, _ = _match(C, allc, pred.reshape(Mw, -1), tol, cfg.ratio)
            acc = rad.view(Mw, nz, nt)
            wt = torch.isfinite(acc).float()
        return acc, wt

    # pass 1: the block with the most seeds; pass 2: every other block's seeds that no grown sheet explains
    seeds = [(d_, *blocks[0][0]) for d_ in blocks[0][1]]
    acc, wt = grow(seeds)
    S1, _ = _nconv(acc, wt, cfg.sigma_pred)
    for (kc, jc), ds in blocks[1:]:
        have = S1[:, kc, jc]
        for d_ in ds:
            if bool(((have - d_).abs() >= 0.5 * spacing).all()):
                seeds.append((d_, kc, jc))
    if len(seeds) > acc.shape[0]:
        order = sorted(range(len(seeds)), key=lambda i: seeds[i][0])
        seeds = [seeds[i] for i in order]
        acc, wt = grow(seeds)
    else:
        order = sorted(range(len(seeds)), key=lambda i: seeds[i][0])
        acc, wt = acc[order], wt[order]
    Mw = acc.shape[0]
    S, den = _nconv(acc, wt, cfg.sigma_final)
    Sp, denp = _nconv(acc, wt, cfg.sigma_pred)
    S = torch.where(den > 0.05, S, Sp)
    ones = torch.ones((1, nz, nt), device=dev)
    support = denp / _gauss_blur(ones, cfg.sigma_pred).clamp_min(1e-9)
    valid = (support >= cfg.min_support) & (denp > 1e-4)
    ga = torch.zeros_like(S)
    gb = torch.zeros_like(S)
    ga[:, 1:-1] = (S[:, 2:] - S[:, :-2]) / (2 * cfg.step_vox)
    gb[:, :, 1:-1] = (S[:, :, 2:] - S[:, :, :-2]) / (2 * cfg.step_vox)
    valid &= torch.sqrt(ga ** 2 + gb ** 2) <= cfg.max_slope
    if Mw > 1:                                            # two sheets on one layer
        close = (S[1:] - S[:-1]).abs() < cfg.ambig * spacing
        both = close & valid[1:] & valid[:-1]
        valid[1:] &= ~both
        valid[:-1] &= ~both
    ja = (S[:, 1:] - S[:, :-1]).abs() > cfg.jump * spacing
    jb = (S[:, :, 1:] - S[:, :, :-1]).abs() > cfg.jump * spacing
    if cfg.raw_jumps:                                     # hops between the accepted crossings themselves (the
        ra = (acc[:, 1:] - acc[:, :-1]).abs() > cfg.jump * spacing       # smoothing spreads a hop over cells)
        rb = (acc[:, :, 1:] - acc[:, :, :-1]).abs() > cfg.jump * spacing
        ja |= ra.nan_to_num(False) if ra.dtype != torch.bool else ra
        jb |= rb
        valid &= ~(((S - acc).abs() > cfg.jump * spacing) & torch.isfinite(acc))
    bad = torch.zeros_like(valid)
    bad[:, 1:] |= ja
    bad[:, :-1] |= ja
    bad[:, :, 1:] |= jb
    bad[:, :, :-1] |= jb
    valid &= ~bad
    S_np = S.cpu().numpy().astype(np.float32)
    valid_np = valid.cpu().numpy()
    acc_np = torch.isfinite(acc).cpu().numpy()
    cell_mm = cfg.step_vox * v.pitch_um / 1000.0
    sheets = []
    for m in range(Mw):
        lab, n = ndimage.label(valid_np[m])
        if n == 0:
            continue
        sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
        keep = lab == (int(np.argmax(sizes)) + 1)
        area = float(keep.sum()) * cell_mm ** 2
        ks, js = np.nonzero(keep)
        side_a = (ks.max() - ks.min() + 1) * cell_mm
        side_b = (js.max() - js.min() + 1) * cell_mm
        if area < cfg.min_area_mm2 or min(side_a, side_b) < cfg.min_side_mm:
            continue
        r = np.where(keep, S_np[m], np.nan).astype(np.float32)
        sheets.append(Sheet(m, r, keep, round(area, 2), {
            "coverage": round(float(acc_np[m][keep].mean()), 3),
            "depth_vox": round(float(np.nanmedian(r)), 1), "side_a_mm": round(float(side_a), 2),
            "side_b_mm": round(float(side_b), 2)}))
    st.update({"sheets_seeded": int(Mw), "sheets": len(sheets), "fit_s": round(time.time() - t0, 1),
               "area_mm2": round(sum(s.area_mm2 for s in sheets), 1)})
    return sheets, fr, st
