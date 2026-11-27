"""Depth-structure covariates per pixel, as functions: the same measures on a scroll's sheets, on training items and on
augmented items.

Measured within +-10 layers of the mesh layer K, on the volume smoothed in-plane (Gaussian 1.5 px) and over 3 layers,
at half resolution. Layer index grows toward the scroll axis (the recto faces +).
    body      b: the brightest layer within K-6 .. K+3 (the sheet's own papyrus), position kb
    face      where the brightness falls half-way from b to the minimum m in front of it (kb .. K+10): face_off = face - K
    gap       openness g = (b - m) / (b - air): 1 = the dip in front reaches the item's air level, 0 = no dip (contact)
              width = layers between the face and the half-rise to the next papyrus; 'open' when nothing rises again
    front / back fill: mean relative brightness of layers K+1..K+8 / K-8..K-1, (v - air) / (papyrus - air)
air / papyrus = the 1st / 99th percentile of the smoothed item.
"""
import numpy as np
import torch
import torch.nn.functional as F

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
H10 = 10
ST = 2

def smooth_half(v, sigma=1.5):
    """(L, H, W) uint8 array-like -> float32 tensor (L, H/ST, W/ST) on the GPU: Gaussian in-plane, 3-layer mean."""
    r = int(np.ceil(3 * sigma))
    g = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32) ** 2 / (2 * sigma ** 2))
    g = (g / g.sum()).to(DEV)
    out = []
    L = v.shape[0]
    for k in range(L):
        t = torch.from_numpy(np.ascontiguousarray(v[k])).to(DEV).float()[None, None]
        t = F.conv2d(F.pad(t, (r, r, 0, 0), mode="reflect"), g.view(1, 1, 1, -1))
        t = F.conv2d(F.pad(t, (0, 0, r, r), mode="reflect"), g.view(1, 1, -1, 1))
        out.append(t[0, 0, ::ST, ::ST].clone())
    P = torch.stack(out)
    Pp = torch.cat([P[:1], P, P[-1:]])
    return (Pp[:-2] + Pp[1:-1] + Pp[2:]) / 3


def first_cross(P, cond, ks):
    """Index of the first layer where cond holds (L, h, w) -> (idx, any)."""
    anyc = cond.any(0)
    idx = torch.argmax(cond.to(torch.uint8), 0)
    return idx, anyc


def covariates(v, K, valid_full):
    P = smooth_half(v)
    L = P.shape[0]
    valid = torch.from_numpy(np.ascontiguousarray(valid_full[::ST, ::ST])).to(DEV)
    lo, hi = max(0, K - H10), min(L - 1, K + H10)
    sample = P[lo:hi + 1][:, valid]
    sample = sample[:, :: max(1, sample.shape[1] // 400000)].flatten()
    air = float(torch.quantile(sample, 0.01))
    pap = float(torch.quantile(sample, 0.99))
    ks = torch.arange(L, device=DEV).view(L, 1, 1)
    big = torch.tensor(1e9, device=DEV)
    # body
    mb = (ks >= K - 6) & (ks <= K + 3)
    b, kb = torch.where(mb, P, -big).max(0)
    # minimum in front of the body, within the horizon
    mf = (ks >= kb) & (ks <= hi)
    m, km = torch.where(mf, P, big).min(0)
    thr = (b + m) / 2
    fi, _ = first_cross(P, mf & (P <= thr), ks)
    fi = fi.clamp(min=1)
    p1 = torch.gather(P, 0, fi[None])[0]
    p0 = torch.gather(P, 0, (fi - 1)[None])[0]
    face = (fi - 1).float() + ((p0 - thr) / (p0 - p1).clamp(min=1e-3)).clamp(0, 1)
    # the next papyrus in front
    mn = (ks >= km) & (ks <= hi)
    n, kn = torch.where(mn, P, -big).max(0)
    thr2 = (m + n) / 2
    ri, has = first_cross(P, mn & (ks > km) & (P >= thr2), ks)
    ri = ri.clamp(min=1)
    q1 = torch.gather(P, 0, ri[None])[0]
    q0 = torch.gather(P, 0, (ri - 1)[None])[0]
    rise = (ri - 1).float() + ((thr2 - q0) / (q1 - q0).clamp(min=1e-3)).clamp(0, 1)
    span = max(pap - air, 1e-3)
    openness = ((b - m) / (b - air).clamp(min=1e-3)).clamp(0, 1.5)
    rebound = ((n - m) / (b - air).clamp(min=1e-3)).clamp(0, 1.5)       # how much papyrus comes back in front
    is_open = (~has) | (rebound < 0.15)                                  # nothing rises again within the horizon
    gap_w = torch.where(is_open, torch.full_like(rise, float(H10)), (rise - face).clamp(0, H10))
    f0, f1 = K + 1, min(L - 1, K + 8)
    b0, b1 = max(0, K - 8), K - 1
    front = ((P[f0:f1 + 1].mean(0) - air) / span)
    back = ((P[b0:b1 + 1].mean(0) - air) / span)
    # the verso side: half-fall behind the body
    mbk = (ks <= kb) & (ks >= lo)
    m2, _ = torch.where(mbk, P, big).min(0)
    thr3 = (b + m2) / 2
    cond = mbk & (P <= thr3)
    li = (L - 1) - torch.argmax(torch.flip(cond, [0]).to(torch.uint8), 0)       # last layer behind where it holds
    has_b = cond.any(0)
    back_open = ((b - m2) / (b - air).clamp(min=1e-3)).clamp(0, 1.5)
    thick = torch.where(has_b, face - li.float(), torch.full_like(face, float("nan")))
    out = {"face_off": face - K, "body_off": (kb - K).float(), "openness": openness, "rebound": rebound,
           "gap_w": gap_w, "is_open": is_open.float(), "front": front, "back": back, "back_open": back_open,
           "thick": thick, "body_rel": (b - air) / span}
    out = {k: v.float().cpu().numpy().astype(np.float32) for k, v in out.items()}
    out["valid"] = valid.cpu().numpy()
    out["levels"] = np.array([air, pap], np.float32)
    del P
    torch.cuda.empty_cache()
    return out


def half(a):
    return np.ascontiguousarray(a[::ST, ::ST])


def summary(c, mask):
    """Quartiles of openness and front fill and the contact share (openness < 0.25) on mask (half resolution)."""
    m = mask & c["valid"]
    op, fr = c["openness"][m], c["front"][m]
    return {"n": int(m.sum()), "openness_p25_50_75": [float(np.percentile(op, q)) for q in (25, 50, 75)],
            "front_fill_p25_50_75": [float(np.percentile(fr, q)) for q in (25, 50, 75)],
            "contact": float((op < 0.25).mean()), "back_fill_p50": float(np.median(c["back"][m]))}
