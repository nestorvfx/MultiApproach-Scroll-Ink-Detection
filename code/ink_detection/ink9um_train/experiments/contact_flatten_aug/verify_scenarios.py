"""Which realistic difference between scans, scrolls and pipelines costs the stored models the most? Inference-only
perturbations of the labelled held-out parts (labels unchanged; every variant keeps the ink physically present), read
by the stored models and scored like verify_items.py.

Scan / conversion
    clip95     8-bit window whose top is the 95th percentile (the brightest 5 % saturate: dense ink, bright fibres)
    clip85     ... the 85th percentile
    floor30    window whose bottom is the 30th percentile (air and the dimmest papyrus clip to 0)
    quant16    16 grey levels between the 1st and 99th percentile (a narrow window stored in 8 bits)
    psf2       a broader point spread: Gaussian sigma 2 px in-plane, 1.5 layers in depth
    noise3     Gaussian noise of 3x the item's own noise added
    fringe     propagation-like edge enhancement: x + 2 (x - G_1(x)) in 3-D (bright/dark halos at every edge)
Sheet
    delam      the sheet split into its two fibre layers: 2 layers of air inserted just in front of the body, the
               front half (with the written face) moved out by 2
Phase-contrast transfer (the residual of single-distance phase retrieval, Paganin 2002: H(k) = (1 + a k^2) / (1 + b k^2),
k in rad / voxel, 3-D, gain capped at 4; a > 0 under-retrieved: halos; b > 0 over-retrieved: a heavy-tailed low-pass)
    pag_a2, pag_a4, pag_b2, pag_b4, pag_b8, pag_a4b2
Depth
    depth4     the sheet at a varying depth: a smooth offset field up to +-4 layers (correlation 32-96 px)
Ink amplitude (label-dependent diagnostics, each with a sham: the same edit on the labels shifted 64 px)
    inklf05    the ink's low-frequency contrast (Gaussian 2 px of ink - local no-ink background) halved, layers K-5..K+6;
               the fine texture and noise kept
    inklf0     ... removed
Diagnostic (not a scenario, label-dependent)
    inkflip    the ink's contrast sign reversed in the face band: at labelled ink pixels, layers face-1 .. face+2 are
               mirrored about the local no-ink background (what a scan where ink reads darker would look like)

    python verify_scenarios.py build --mini /workspace/an/gc --out /workspace/geom/scen [--only a,b]
    python verify_scenarios.py job   --mini ... --out ... --model A=<pth> ...
    python verify_scenarios.py score --mini ... --out ...
"""
import argparse
import json
from pathlib import Path

import numpy as np

import common
from verify_items import auc, write_render

SCEN = ("clip95", "clip85", "floor30", "quant16", "psf2", "noise3", "fringe", "delam", "inkflip",
        "pag_a2", "pag_a4", "pag_b2", "pag_b4", "pag_b8", "pag_a4b2", "depth4", "inklf05", "inklf05sham", "inklf0", "inklf0sham")


def window(v, valid, lo_q, hi_q):
    s = v[:, ::4, ::4][:, valid[::4, ::4]]
    lo, hi = np.percentile(s, [lo_q, hi_q])
    return float(lo), float(hi)


def rewindow(v, valid, lo_q, hi_q, base=(1, 99)):
    """Re-convert to 8 bits with the window [lo_q, hi_q] percentiles, as another team's conversion would."""
    lo, hi = window(v, valid, lo_q, hi_q)
    out = np.clip((v.astype(np.float32) - lo) / max(hi - lo, 1) * 254 + 1, 1, 255)
    return np.where(v > 0, out, 0)


def build(a):
    import torch

    from ink9um_train import geom_aug as G

    dev = "cuda"
    only = set(a.only.split(",")) if a.only else set(SCEN)
    rng = np.random.default_rng(3)
    for part in common.parts(a.mini):
        v, valid, ink, sup, K = common.load_item(part)
        L, H, W = v.shape
        x = torch.from_numpy(v).to(dev).float()[None]
        geo = G.GeomAugment(G.load_spec(None), seed=1, device=dev)
        lv, sd = geo.levels(x)
        made = {}
        if "clip95" in only:
            made["clip95"] = rewindow(v, valid, 1, 95)
        if "clip85" in only:
            made["clip85"] = rewindow(v, valid, 1, 85)
        if "floor30" in only:
            made["floor30"] = rewindow(v, valid, 30, 99.5)
        if "quant16" in only:
            lo, hi = window(v, valid, 1, 99)
            q = np.round((np.clip(v.astype(np.float32), lo, hi) - lo) / max(hi - lo, 1) * 15)
            made["quant16"] = np.where(v > 0, lo + q * (hi - lo) / 15, 0)
        if "psf2" in only:
            t = G.blur_z(G.blur_yx(x, 2.0), 1.5)
            made["psf2"] = t[0].cpu().numpy()
        if "noise3" in only:
            n = torch.randn(x.shape, device=dev, generator=torch.Generator(device=dev).manual_seed(4)) * 3 * sd.view(-1, 1, 1, 1)
            made["noise3"] = torch.where(x > 0, (x + n).clamp(1, 255), x)[0].cpu().numpy()
        if "fringe" in only:
            t = x + 2.0 * (x - G.blur_z(G.blur_yx(x, 1.0), 1.0))
            made["fringe"] = torch.where(x > 0, t.clamp(1, 255), x)[0].cpu().numpy()
        if only & {"delam", "inkflip"}:
            import torch.nn.functional as F

            h = F.avg_pool2d(x, 2, ceil_mode=True)
            h = (h + torch.cat([h[:, :1], h[:, :-1]], 1) + torch.cat([h[:, 1:], h[:, -1:]], 1)) / 3
            g = G.front_geometry(h, K, (-6, 4), lv[:, 0])
            up = lambda t: F.interpolate(t[:, None].float(), size=(H, W), mode="nearest")[:, 0]  # noqa: E731
            kb = up(g["body"])[0].long()
            face = up(g["face"])[0]
        if "delam" in only:
            ks = torch.arange(L, device=dev).view(L, 1, 1)
            src = torch.where(ks <= kb[None], ks, torch.where(ks <= kb[None] + 2, torch.full_like(ks, -1), ks - 2))
            air = lv[0, 0] + sd[0] * torch.randn((L, H, W), device=dev, generator=torch.Generator(device=dev).manual_seed(5))
            vv = torch.gather(x[0], 0, src.clamp(min=0))
            made["delam"] = torch.where(src < 0, air.clamp(1, 255), vv)[0:L].cpu().numpy()
        if "inkflip" in only:
            ik = torch.from_numpy(ink).to(dev)
            noink = (~ik).float()[None]
            out = x[0].clone()
            ks = torch.arange(L, device=dev).view(L, 1, 1).float()
            band = (ks >= face[None].round() - 1) & (ks <= face[None].round() + 2) & ik[None]
            for k in range(max(0, K - 4), min(L, K + 8)):
                lay = x[0, k][None, None]
                bg = G.blur_yx(lay * noink[None], 8.0) / G.blur_yx(noink[None], 8.0).clamp(min=1e-3)
                flip = (2 * bg - lay)[0, 0].clamp(1, 255)
                out[k] = torch.where(band[k], flip, out[k])
            made["inkflip"] = out.cpu().numpy()
        for name, a_, b_ in (("pag_a2", 2, 0), ("pag_a4", 4, 0), ("pag_b2", 0, 2), ("pag_b4", 0, 4), ("pag_b8", 0, 8),
                             ("pag_a4b2", 4, 2)):
            if name not in only:
                continue
            pad = 16
            xp = torch.cat([x[0, :pad].flip(0), x[0], x[0, -pad:].flip(0)], 0)
            Fq = torch.fft.rfftn(xp)
            fz = torch.fft.fftfreq(xp.shape[0], device=dev).view(-1, 1, 1)
            fy = torch.fft.fftfreq(xp.shape[1], device=dev).view(1, -1, 1)
            fx = torch.fft.rfftfreq(xp.shape[2], device=dev).view(1, 1, -1)
            k2 = (2 * np.pi) ** 2 * (fz ** 2 + fy ** 2 + fx ** 2)
            Hk = ((1 + a_ * k2) / (1 + b_ * k2)).clamp(max=4.0)
            t = torch.fft.irfftn(Fq * Hk, s=xp.shape)[pad:pad + L]
            made[name] = torch.where(x[0] > 0, t.clamp(1, 255), x[0]).cpu().numpy()
            del Fq, Hk, t, xp, k2
            torch.cuda.empty_cache()
        if "depth4" in only:
            f = dict(G.DEFAULT["flatten"], depth_amp=4.0, depth_len=[32, 96], depth_tilt=0.0, depth_scale=[1.0, 1.0],
                     ripple_p=0.0)
            pos = G.depth_positions(1, L, H, W, f, rng, torch.Generator(device=dev).manual_seed(6), dev, zc=K)
            made["depth4"] = G.sample_depth(x, pos)[0].cpu().numpy()
        if only & {"inklf05", "inklf05sham", "inklf0", "inklf0sham"}:
            for name, g, sh in (("inklf05", 0.5, 0), ("inklf05sham", 0.5, 64), ("inklf0", 0.0, 0), ("inklf0sham", 0.0, 64)):
                if name not in only:
                    continue
                lab = np.roll(ink, sh, axis=(0, 1)) if sh else ink
                ik = torch.from_numpy(lab).to(dev).float()[None, None]
                noink = (1 - torch.from_numpy(np.asarray(__import__("scipy").ndimage.binary_dilation(lab, iterations=3))).to(dev).float())[None, None]
                M = G.blur_yx(ik, 1.0)[0, 0]
                out = x[0].clone()
                for k in range(max(0, K - 5), min(L, K + 7)):
                    lay = x[0, k][None, None]
                    bgk = G.blur_yx(lay * noink, 10.0) / G.blur_yx(noink, 10.0).clamp(min=1e-3)
                    R = lay - bgk
                    Rl = G.blur_yx(R, 2.0)
                    out[k] = (bgk + (R - Rl) + (1 + (g - 1) * M) * Rl)[0, 0].clamp(1, 255)
                made[name] = torch.where(x[0] > 0, out, x[0]).cpu().numpy()
        for name, t in made.items():
            write_render(Path(a.out) / part.name / name, np.rint(t).clip(0, 255).astype(np.uint8), valid)
        print(part.name, sorted(made), flush=True)
        del x
        torch.cuda.empty_cache()


def job(a):
    models = []
    for m in a.model:
        mid, rest = m.split("=", 1)
        path, _, arch = rest.partition(":")
        models.append({"id": mid, "path": path, **({"arch": arch} if arch else {}), "views": ["base"], "directions": ["f"]})
    renders = []
    for part in common.parts(a.mini):
        K = int(np.load(part / "labels.npz")["K"])
        for vn in (a.only.split(",") if a.only else SCEN):
            rd = Path(a.out) / part.name / vn
            if rd.exists():
                renders.append({"id": f"{part.name}/{vn}", "dir": str(rd), "surface_layer": K, "out": str(rd / "maps")})
    p = Path(a.out) / "job.json"
    p.write_text(json.dumps({"models": models, "renders": renders, "batch_size": 64}, indent=1))
    print(p, len(renders), "renders")


def score(a):
    res = {}
    for part in common.parts(a.mini):
        z = np.load(part / "labels.npz")
        ink, scored = z["ink"], z["scored"]
        for vn in ("base",) + SCEN:
            rd = (part / "base") if vn == "base" else Path(a.out) / part.name / vn
            for m in a.models:
                f = rd / "maps" / f"{m}.npz"
                if not f.exists():
                    continue
                with np.load(f) as mz:
                    p = mz["base"].astype(np.float32)[:ink.shape[0], :ink.shape[1]]
                pos, neg = p[ink & scored], p[scored & ~ink]
                thr = float(np.quantile(neg, 0.995))
                res[f"{part.name}/{vn}/{m}"] = {"auc": auc(pos, neg), "found": float((pos > thr).mean())}
    (Path(a.out) / "scores.json").write_text(json.dumps(res, indent=1))
    print("mean over items: AUC | ink found at FPR 0.5 %   (and the worst item's AUC)")
    for vn in ("base",) + SCEN:
        line = f"  {vn:8s}"
        for m in a.models:
            r = [v for k, v in res.items() if k.endswith(f"/{vn}/{m}")]
            if r:
                line += f" | {m} {np.nanmean([x['auc'] for x in r]):.3f} / {np.mean([x['found'] for x in r]):.3f} (min {np.nanmin([x['auc'] for x in r]):.2f})"
        print(line)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "job", "score"])
    ap.add_argument("--mini", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", action="append", default=[])
    ap.add_argument("--models", nargs="*", default=["A", "C", "D"])
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    {"build": build, "job": job, "score": score}[a.cmd](a)
