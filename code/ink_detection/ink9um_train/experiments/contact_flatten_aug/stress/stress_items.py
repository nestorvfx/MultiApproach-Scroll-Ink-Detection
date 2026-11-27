"""Round 5 stress battery, inference only: nothing here goes into training. On the seven held-out parts, every nuisance
axis of the augmentation pushed past its training range, the intensity transfer made non-linear or removed (structure
only), the point spread made anisotropic, and combinations at the training draw's median and edge strengths; the
stored models read each. Where does an axis fall off a cliff, and do mild nuisances compound?

    python stress/stress_items.py build --mini /workspace/an/gc --out /workspace/geom/stress [--only a,b]
    python stress/stress_items.py job   --mini ... --out ... --model A=<pth> --model C=<pth> --model D=<pth>:r3d50
    <iteration>/.venv-official/bin/python <iteration>/src/ink_iter/ink9um_infer.py /workspace/geom/stress/job.json
    python stress/stress_items.py score --mini ... --out ... --models A C D
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402
from verify_items import auc, side, write_render  # noqa: E402

MIRROR_DEPTH = False         # round 5 measured with the end layers repeated (as geom_aug then did); round 6 mirrors

VARIANTS = {
    # geometry: the labels move with every in-plane map
    "vox060": "voxel size, content 0.6x in 3-D (training 0.75-1.33x)",
    "vox070": "voxel size, content 0.7x in 3-D",
    "vox150": "voxel size, content 1.5x in 3-D",
    "depth060": "sheet thickness: depth-only content 0.6x about the mesh layer (training 0.8-1.25x)",
    "depth160": "sheet thickness: depth-only content 1.6x",
    "plane070": "in-plane only, content 0.7x (thicker sheet relative to the strokes)",
    "plane140": "in-plane only, content 1.4x",
    "aniso060": "content 0.6x along x only (training 0.8-1.25x per axis)",
    "shear040": "shear 0.4 (training 0.15)",
    "elastic3x": "elastic displacement 3x the training maximum (std 0.3 of a 40-px correlation length; Jacobian > 0.2)",
    "oblique40": "sampling tilted 40 degrees about the written face (training up to 25 + wander)",
    "zoff_m3": "content moved 3 layers toward the body side (the mesh 3 layers in front of where it was)",
    "zoff_p3": "content moved 3 layers toward the front",
    # intensity transfer (the robust normalisation removes any linear gain / offset; these are not linear)
    "gamma040": "gamma 0.4 on the raw values (curated graph 0.7-1.5)",
    "gamma250": "gamma 2.5",
    "equalize": "global histogram equalisation",
    "randcurve": "a random monotone transfer curve, 8 segments, slopes 0.15-6x",
    "lcn2d": "structure only: local contrast normalisation per layer (mean and std over 16 px)",
    "lcn3d": "structure only, 3-D: the same over 16 px and 3 layers",
    # resolution and noise
    "psfxy15": "in-plane blur only, sigma 1.5 px",
    "psfz2": "depth blur only, sigma 2 layers",
    "noise5": "white noise, 5x the item's noise sd added",
    "cnoise3": "correlated noise (sigma 1.5 px), sd 3x the item's noise",
    "boost16": "edge enhancement H = 1 + 16 k^2 (capped 4x): an under-retrieved phase reconstruction",
    # combinations
    "mild": "voxel 0.87x, depth 0.9x, oblique 12 deg, low-pass b 1.5, blur 0.7 px, gamma 1.25, noise 1.5x",
    "mild_contact": "contact (the training draw) then mild",
    "edge": "voxel 0.75x, depth 0.8x, oblique 25 deg, low-pass b 8, blur 1.0 px, gamma 1.5 (the training ranges' edges)",
    "edge_contact": "contact (the training draw) then edge",
    # batch 6: a noisy mesh, and the two largest single gaps together
    "zjit15_8": "a noisy mesh: smooth depth offset field, correlation 8 px, sd 1.5 layers (training ripple <= 0.75)",
    "zjit3_32": "a wandering mesh: correlation 32 px, sd 3 layers",
    "vox080_contact": "contact (the training draw) then voxel size 0.8x",
}


# ---------------------------------------------------------------------------------------------------------- operators
def grid2(sx, sy, H, W):
    import torch

    return torch.stack([(2 * sx + 1) / W - 1, (2 * sy + 1) / H - 1], -1)


def warp2(x, lab, sx, sy):
    """In-plane map: output pixel (y, x) reads (sy, sx); mirrored past the edge; labels nearest."""
    import torch.nn.functional as F

    H, W = x.shape[2:]
    g = grid2(sx, sy, H, W)[None]
    return (F.grid_sample(x, g, mode="bilinear", padding_mode="reflection", align_corners=False),
            F.grid_sample(lab, g, mode="nearest", padding_mode="reflection", align_corners=False))


def mesh(H, W, dev):
    import torch

    yy, xx = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32),
                            torch.arange(W, device=dev, dtype=torch.float32), indexing="ij")
    return yy, xx


def op_vox(x, lab, s, K):
    import torch.nn.functional as F

    from ink9um_train import geom_aug as G

    L, H, W = x.shape[1:]
    g3, g2 = G.scale3d_grid([s], L, H, W, x.device, K)
    zpos = ((g3[..., 2] + 1) * L - 1) / 2
    del g3
    out = G.sample_depth(F.grid_sample(x, g2, mode="bilinear", padding_mode="reflection", align_corners=False),
                         G.reflect_depth(zpos, L) if MIRROR_DEPTH else zpos)
    lab = F.grid_sample(lab, g2, mode="nearest", padding_mode="reflection", align_corners=False)
    return out, lab


def op_depth(x, s, K):
    import torch

    from ink9um_train import geom_aug as G

    L = x.shape[1]
    ks = torch.arange(L, device=x.device, dtype=torch.float32).view(1, L, 1, 1)
    return G.sample_depth(x, (K + (ks - K) / s).expand_as(x).contiguous())


def op_zoff(x, d):
    import torch

    from ink9um_train import geom_aug as G

    L = x.shape[1]
    ks = torch.arange(L, device=x.device, dtype=torch.float32).view(1, L, 1, 1)
    return G.sample_depth(x, (ks - d).expand_as(x).contiguous())


def op_plane(x, lab, sx_scale, sy_scale=None, shear=0.0):
    H, W = x.shape[2:]
    yy, xx = mesh(H, W, x.device)
    cy, cx = (H - 1) / 2, (W - 1) / 2
    sy_scale = sx_scale if sy_scale is None else sy_scale
    sy = cy + (yy - cy) / sy_scale
    sx = cx + (xx - cx) / sx_scale + shear * (yy - cy)
    return warp2(x, lab, sx, sy)


def op_elastic(x, lab, gen, corr=40.0, amp_rel=0.3, jmin=0.2):
    from ink9um_train import geom_aug as G

    H, W = x.shape[2:]
    yy, xx = mesh(H, W, x.device)
    f = G.smooth_noise(1, H, W, [corr / 2.5], gen, x.device, channels=2, unit=True)[0]
    amp = amp_rel * corr
    while True:
        py, px = yy + amp * f[0], xx + amp * f[1]
        j = (py[1:, :-1] - py[:-1, :-1]) * (px[:-1, 1:] - px[:-1, :-1]) - (py[:-1, 1:] - py[:-1, :-1]) * (px[1:, :-1] - px[:-1, :-1])
        if float(j.min()) > jmin or amp < 1:
            break
        amp *= 0.85
    out = warp2(x, lab, px, py)
    return out, {"elastic_std_px": round(float(amp), 2), "jacobian_min": round(float(j.min()), 3)}


def op_oblique(x, deg, rng, gen):
    import torch.nn.functional as F

    from ink9um_train import geom_aug as G

    L, H, W = x.shape[1:]
    geo = G.GeomAugment(G.load_spec(None), seed=1, device=x.device)
    piv = geo.face_layer(x)
    g3 = G.oblique_grid(1, L, H, W, {"tilt_deg": [deg, deg], "wander_deg": 0.0, "wander_len": [48, 160]}, rng, gen,
                        x.device, piv)
    return F.grid_sample(x[:, None], g3, mode="bilinear", padding_mode="reflection", align_corners=False)[:, 0]


def op_gamma(x, g):
    import torch

    return torch.where(x > 0, (255 * (x.clamp(1, 255) / 255) ** g).clamp(1, 255), x)


def op_curve(x, knots_x, knots_y):
    import torch

    kx = torch.as_tensor(knots_x, device=x.device, dtype=torch.float32)
    ky = torch.as_tensor(knots_y, device=x.device, dtype=torch.float32)
    i = torch.bucketize(x.clamp(1, 255), kx[1:-1])
    x0, x1, y0, y1 = kx[i], kx[i + 1], ky[i], ky[i + 1]
    y = y0 + (x.clamp(1, 255) - x0) / (x1 - x0).clamp(min=1e-3) * (y1 - y0)
    return torch.where(x > 0, y.clamp(1, 255), x)


def op_equalize(x):
    import torch

    v = x[x > 0]
    hist = torch.bincount(v.round().long().clamp(0, 255), minlength=256).float()
    cdf = hist.cumsum(0) / hist.sum()
    lut = (1 + 254 * cdf).clamp(1, 255)
    return torch.where(x > 0, lut[x.round().long().clamp(0, 255)], x)


def op_lcn(x, three_d: bool, sigma=16.0):
    import torch

    from ink9um_train import geom_aug as G

    m = G.blur_yx(x, sigma)
    if three_d:
        m = G.blur_z(m, 1.5)
    v = G.blur_yx((x - m) ** 2, sigma)
    if three_d:
        v = G.blur_z(v, 1.5)
    y = (x - m) / (v.sqrt() + 1.0)
    return torch.where(x > 0, (128 + 40 * y).clamp(1, 255), x)


def op_fft(x, a, b, cap=4.0, pad=16):
    import torch

    L = x.shape[1]
    xp = torch.cat([x[0, :pad].flip(0), x[0], x[0, -pad:].flip(0)], 0)
    Fq = torch.fft.rfftn(xp)
    fz = torch.fft.fftfreq(xp.shape[0], device=x.device).view(-1, 1, 1)
    fy = torch.fft.fftfreq(xp.shape[1], device=x.device).view(1, -1, 1)
    fx = torch.fft.rfftfreq(xp.shape[2], device=x.device).view(1, 1, -1)
    k2 = (2 * np.pi) ** 2 * (fz ** 2 + fy ** 2 + fx ** 2)
    t = torch.fft.irfftn(Fq * ((1 + a * k2) / (1 + b * k2)).clamp(max=cap), s=xp.shape)[pad:pad + L][None]
    return torch.where(x > 0, t.clamp(1, 255), x)


def op_noise(x, sd, gen, corr=0.0):
    import torch

    from ink9um_train import geom_aug as G

    n = torch.randn(x.shape, device=x.device, generator=gen)
    if corr > 0:
        n = G.blur_yx(n, corr)
        n = n / n.std()
    return torch.where(x > 0, (x + sd * n).clamp(1, 255), x)


def combo(x, lab, K, strength: str, rng, gen, sd):
    from ink9um_train import geom_aug as G

    p = {"mild": dict(vox=0.87, depth=0.9, obl=12.0, b=1.5, blur=0.7, gamma=1.25, noise=1.5),
         "edge": dict(vox=0.75, depth=0.8, obl=25.0, b=8.0, blur=1.0, gamma=1.5, noise=1.0)}[strength]
    x, lab = op_vox(x, lab, p["vox"], K)
    x = op_depth(x, p["depth"], K)
    x = op_oblique(x, p["obl"], rng, gen)
    x = G.lowpass_3d(x, np.array([p["b"]]), 32, 8)
    x = G.blur_yx(x, p["blur"])
    x = op_gamma(x, p["gamma"])
    if p["noise"] > 1:
        x = op_noise(x, float(sd) * np.sqrt(p["noise"] ** 2 - 1), gen)
    return x, lab


# ---------------------------------------------------------------------------------------------------------- commands
def build(a):
    import torch

    from ink9um_train import geom_aug as G

    dev = "cuda"
    only = list(a.only.split(",")) if a.only else list(VARIANTS)
    out = Path(a.out)
    info = {}
    for part in common.parts(a.mini):
        v, valid, ink, sup, K = common.load_item(part)
        z = np.load(part / "labels.npz")
        L, H, W = v.shape
        x0 = torch.from_numpy(v).to(dev).float()[None]
        lab0 = torch.from_numpy(np.stack([z["ink"], z["scored"], valid]).astype(np.float32)).to(dev)[None]
        geo = G.GeomAugment(G.load_spec(None), seed=1, device=dev)
        lv, sd = geo.levels(x0)
        spec = G.load_spec(None)
        c = spec["contact"]
        for name in only:
            rng = np.random.default_rng(zlib.crc32(f"{part.name}/{name}".encode()))
            gen = torch.Generator(device=dev).manual_seed(int(rng.integers(1 << 31)))
            x, lab, meta = x0, lab0, {}
            if name.startswith("vox") and name[3:].isdigit():
                x, lab = op_vox(x, lab, int(name[3:]) / 100, K)
            elif name.startswith("depth"):
                x = op_depth(x, int(name[5:]) / 100, K)
            elif name.startswith("plane"):
                x, lab = op_plane(x, lab, int(name[5:]) / 100)
            elif name == "aniso060":
                x, lab = op_plane(x, lab, 0.6, 1.0)
            elif name == "shear040":
                x, lab = op_plane(x, lab, 1.0, 1.0, shear=0.4)
            elif name == "elastic3x":
                (x, lab), meta = op_elastic(x, lab, gen)
            elif name == "oblique40":
                x = op_oblique(x, 40.0, rng, gen)
            elif name in ("zoff_m3", "zoff_p3"):
                x = op_zoff(x, 3.0 if name == "zoff_m3" else -3.0)
            elif name.startswith("gamma"):
                x = op_gamma(x, int(name[5:]) / 100)
            elif name == "equalize":
                x = op_equalize(x)
            elif name == "randcurve":
                slopes = np.exp(rng.uniform(np.log(0.15), np.log(6.0), 8))
                ky = np.concatenate([[0.0], np.cumsum(slopes)])
                ky = 1 + 254 * ky / ky[-1]
                kx = np.linspace(1, 255, 9)
                x = op_curve(x, kx, ky)
                meta = {"slopes": [round(float(s_), 2) for s_ in slopes]}
            elif name in ("lcn2d", "lcn3d"):
                x = op_lcn(x, name == "lcn3d")
            elif name == "psfxy15":
                x = G.blur_yx(x, 1.5)
            elif name == "psfz2":
                x = G.blur_z(x, 2.0)
            elif name == "noise5":
                x = op_noise(x, 5 * float(sd[0]), gen)
            elif name == "cnoise3":
                x = op_noise(x, 3 * float(sd[0]), gen, corr=1.5)
            elif name == "boost16":
                x = op_fft(x, 16.0, 0.0)
            elif name.startswith("zjit"):
                amp, corr = (1.5, 8.0) if name == "zjit15_8" else (3.0, 32.0)
                f = G.smooth_noise(1, H, W, [corr], gen, dev, unit=True)[:, 0]
                f = f / f.std()
                ks = torch.arange(L, device=dev, dtype=torch.float32).view(1, L, 1, 1)
                x = G.sample_depth(x0, (ks + amp * f[:, None]).contiguous())
            elif name in ("mild", "edge", "mild_contact", "edge_contact", "vox080_contact"):
                if name.endswith("_contact"):
                    d = torch.rot90(x0, 2, dims=(2, 3)).contiguous()
                    sig = rng.uniform(*c["field_sigma"])
                    hi = rng.uniform(*c["gap_hi"])
                    f = G.smooth_noise(1, H, W, [sig], gen, dev)[:, 0]
                    gap = c["gap"][0] + (hi - c["gap"][0]) * f ** rng.uniform(*c["gap_power"])
                    thr = 1 - rng.uniform(*c["coverage"])
                    cover = ((G.smooth_noise(1, H, W, [sig], gen, dev)[:, 0] - thr) / 0.15 + 0.5).clamp(0, 1)
                    seam = rng.uniform(*c["seam_blur"]) if rng.random() < c["seam_p"] else None
                    x = side(x0, d, K, gap, cover, lv, sd, gen, seam, back=False, d2=torch.flip(x0, dims=(2,)).contiguous())
                    del d
                if name == "vox080_contact":
                    x, lab = op_vox(x, lab, 0.8, K)
                else:
                    x, lab = combo(x, lab, K, name.split("_")[0], rng, gen, sd[0])
            else:
                raise SystemExit(f"unknown variant {name}")
            lb = lab[0] > 0.5
            keep = lb[2] & (x[0] > 0).all(0)
            rd = out / part.name / name
            write_render(rd, x[0].round().clamp(0, 255).byte().cpu().numpy(), keep.cpu().numpy())
            np.savez_compressed(rd / "labels.npz", ink=(lb[0] & lb[1] & keep).cpu().numpy(),
                                scored=(lb[1] & keep).cpu().numpy(), K=K)
            if meta:
                info[f"{part.name}/{name}"] = meta
            del x, lab, lb, keep
            torch.cuda.empty_cache()
        print(part.name, v.shape, "K", K, flush=True)
        del x0, lab0
        torch.cuda.empty_cache()
    (out / "build_info.json").write_text(json.dumps(info, indent=1))


def job(a):
    models = []
    for m in a.model:
        mid, rest = m.split("=", 1)
        path, _, arch = rest.partition(":")
        models.append({"id": mid, "path": path, **({"arch": arch} if arch else {}), "views": ["base"], "directions": ["f"]})
    renders = []
    for part in common.parts(a.mini):
        K = int(np.load(part / "labels.npz")["K"])
        for vn in (a.only.split(",") if a.only else VARIANTS):
            rd = Path(a.out) / part.name / vn
            if (rd / "surface.zarr").exists():
                renders.append({"id": f"{part.name}/{vn}", "dir": str(rd), "surface_layer": K, "out": str(rd / "maps")})
    p = Path(a.out) / "job.json"
    p.write_text(json.dumps({"models": models, "renders": renders, "batch_size": 64}, indent=1))
    print(p, len(renders), "renders")


def score(a):
    res = {}
    names = ["base"] + list(VARIANTS)
    for part in common.parts(a.mini):
        z0 = np.load(part / "labels.npz")
        for vn in names:
            rd = (part / "base") if vn == "base" else Path(a.out) / part.name / vn
            z = np.load(rd / "labels.npz") if (rd / "labels.npz").exists() else z0
            ink, scored = z["ink"].astype(bool), z["scored"].astype(bool)
            for m in a.models:
                f = rd / "maps" / f"{m}.npz"
                if not f.exists():
                    continue
                with np.load(f) as mz:
                    p = mz["base"].astype(np.float32)
                h, w = min(p.shape[0], ink.shape[0]), min(p.shape[1], ink.shape[1])
                p, i_, s_ = p[:h, :w], ink[:h, :w], scored[:h, :w]
                pos, neg = p[i_ & s_], p[s_ & ~i_]
                if pos.size < 200 or neg.size < 200:
                    continue
                thr = float(np.quantile(neg, 0.995))
                res[f"{part.name}/{vn}/{m}"] = {"auc": auc(pos, neg), "found": float((pos > thr).mean())}
    rows = {}
    for vn in names:
        r = {}
        for m in a.models:
            v = [x for k, x in res.items() if k.endswith(f"/{vn}/{m}")]
            if v:
                r[m] = {"auc": float(np.mean([x["auc"] for x in v])), "worst": float(np.min([x["auc"] for x in v])),
                        "found": float(np.mean([x["found"] for x in v])), "n": len(v)}
        if r:
            rows[vn] = r
    base = rows["base"]
    print("mean over the parts: AUC (worst part) | ink found at FPR 0.5 % | share of the AUC above chance lost, mean of the models")
    for vn, r in rows.items():
        lost = np.mean([(base[m]["auc"] - r[m]["auc"]) / (base[m]["auc"] - 0.5) for m in r if m in base])
        line = " | ".join(f"{m} {r[m]['auc']:.3f} ({r[m]['worst']:.2f}) {r[m]['found']:.2f}" for m in a.models if m in r)
        n = min(r[m]["n"] for m in r)
        flag = "" if n == base[a.models[0]]["n"] else f"  [only {n} parts: incomplete]"
        print(f"  {vn:14s} {line} | lost {lost * 100:5.1f} %  {VARIANTS.get(vn, '')}{flag}")
    (Path(a.out) / "scores.json").write_text(json.dumps(res, indent=1))
    (Path(a.out) / "scores_mean.json").write_text(json.dumps(rows, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "job", "score"])
    ap.add_argument("--mini", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None)
    ap.add_argument("--model", action="append", default=[])
    ap.add_argument("--models", nargs="*", default=["A", "C", "D"])
    a = ap.parse_args()
    {"build": build, "job": job, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
