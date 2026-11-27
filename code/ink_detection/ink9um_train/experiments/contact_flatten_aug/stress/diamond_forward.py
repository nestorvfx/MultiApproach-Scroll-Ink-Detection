"""Round 5, part A, inference only: can the Diamond scan of Paris 4 w02 be built from its ESRF fine scan, step by
step, and which step costs the stored models what? The same papyrus and registered labels read at 0.980 / 0.982 /
0.986 (A / C / D) on the fine scan and 0.805 / 0.776 / 0.878 on the Diamond scan; no single perturbation tested so far
reproduces that.

Measured on both renders (`measure`): the noise, the air / papyrus levels, where the written face lies relative to
the mesh layer (geom_aug.face_map), the face's edge width in depth (20-80 % of the fall from the body to the front
minimum, face-aligned mean profile, in um), the in-plane radial power spectrum at the face (face-aligned layers -2..3,
Hann-windowed 256-px tiles) and the intensity histogram of the 17 layers the models read.

Every render is scored as the sentinel scores: wherever its centre layer has data. (The round-3 cross-scan job required
every layer > 0; the Diamond render stores its air as 0, so that kept only the 11 % of its supervision with no air
within +-15 layers, the most packed papyrus, and its 0.805 / 0.776 / 0.878 measured that subset.) ref_fine and ref_dls
are the two scans as they are under this rule.

The fine scan made Diamond-like (`build`), each with its labels carried along:
    f_scale        resampled to the Diamond's 7.91 um voxels (content 1.213x in 3-D about the mesh layer)
    f_place        + the content shifted in depth so the face lies where the Diamond's does relative to the mesh
    f_spec         f_scale + the measured in-plane transfer sqrt(P_dls / P_fine) (shape only, unit gain at low
                   frequency) and a depth blur matching the Diamond's face-edge width
    f_hist         f_scale + the Diamond's intensity histogram (quantile mapping)
    f_all          scale, place, spec, hist
    f_all_ink      f_all + the ink's contrast at the Diamond's sign (geom_aug.ink_contrast, g -0.5)
    f_all_air0     f_all + the Diamond's masked air: the same share of the darkest voxels set to 0
    f_scale_air0   f_scale + the masked air alone
    *_noise        (`build2`) the Diamond's high-frequency power at the face added as white noise
and the reverse, the Diamond scan made fine-like:
    d_to96         resampled to 9.6 um (content 0.824x)
    d_to96_place   + the face placed where the fine scan's lies relative to the mesh

    python stress/diamond_forward.py measure
    python stress/diamond_forward.py build
    python stress/diamond_forward.py build2
    python stress/diamond_forward.py job --model A=<pth> --model C=<pth> --model D=<pth>:r3d50
    <iteration>/.venv-official/bin/python <iteration>/src/ink_iter/ink9um_infer.py /workspace/geom/dlsfwd/job.json
    python stress/diamond_forward.py score
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402,F401  (the package path)
from stress_items import op_vox, op_zoff  # noqa: E402
from verify_items import auc, ink_tiles, write_render  # noqa: E402

DATA = Path("/workspace/an/ft/data")
OUT = Path("/workspace/geom/dlsfwd")
SRC = {"fine": ("w02fine", 10, 9.596), "dls": ("w02dls", 15, 7.91)}
RATIO = 9.596 / 7.91
BINS = np.linspace(0, 0.5, 51)


def load(key):
    import zarr
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    name, K, um = SRC[key]
    v = np.asarray(zarr.open_array(str(DATA / name / "base.zarr"), mode="r")[:])
    ink = np.asarray(Image.open(DATA / name / "ink.png")) > 0
    sup = np.asarray(Image.open(DATA / name / "supervision.png")) > 0
    valid = v[K] > 0                                                    # the sentinel's rule: the centre layer has data
    return v, ink, sup & valid, valid, K, um


def face_and_levels(x, K):
    from ink9um_train import geom_aug as G

    geo = G.GeomAugment(G.load_spec(None), seed=1, device=x.device)
    sub = x[:, :, ::4, ::4].contiguous()
    lv, sd = geo.levels(sub)
    fm = G.face_map(x, lv, K, (-6, 4), 10.0)
    return fm, lv, sd


def spectrum(x, fm, valid, offs=(-3, -2, -1, 0), win=256, min_valid=0.95):
    """Mean radial power spectrum (cycles / px) of the face-aligned layers, over tiles at least min_valid inside valid
    (the rest filled with the tile's mean). Refuses to return an empty estimate."""
    import torch

    from ink9um_train import geom_aug as G

    o = torch.as_tensor(offs, device=x.device, dtype=torch.float32).view(1, -1, 1, 1)
    xa = G.sample_depth(x, fm[:, None] + o)[0].cpu().numpy()
    valid = valid & (xa > 0).all(0)                                     # no masked-air voxel at these offsets
    H, W = xa.shape[1:]
    yy, xx = np.meshgrid(np.fft.fftfreq(win), np.fft.fftfreq(win), indexing="ij")
    idx = np.digitize(np.hypot(yy, xx), BINS) - 1
    hann = np.outer(np.hanning(win), np.hanning(win))
    acc, n = np.zeros(len(BINS) - 1), 0
    for y in range(0, H - win + 1, win):
        for x0 in range(0, W - win + 1, win):
            m = valid[y:y + win, x0:x0 + win]
            if m.mean() < min_valid:
                continue
            for k in range(xa.shape[0]):
                w = xa[k, y:y + win, x0:x0 + win].astype(np.float64)
                w = np.where(m, w, w[m].mean())
                p = np.abs(np.fft.fft2((w - w.mean()) * hann)) ** 2
                acc += np.bincount(idx.ravel(), p.ravel(), minlength=len(BINS))[:len(BINS) - 1] / np.maximum(
                    np.bincount(idx.ravel(), minlength=len(BINS))[:len(BINS) - 1], 1)
                n += 1
    if n == 0:
        raise SystemExit("spectrum: no tile inside the valid area")
    return acc / n


def edge_width(x, fm, lv, valid, step=0.25):
    """Face-aligned mean depth profile and its 20-80 % fall width (layers) from the body to the front minimum."""
    import torch

    from ink9um_train import geom_aug as G

    offs = np.arange(-6, 6 + 1e-6, step)
    o = torch.as_tensor(offs, device=x.device, dtype=torch.float32).view(1, -1, 1, 1)
    xa = G.sample_depth(x, fm[:, None] + o)[0]
    m = torch.as_tensor(valid, device=x.device)
    prof = np.array([float(xa[k][m].mean()) for k in range(xa.shape[0])])
    body, front = prof[: len(offs) // 2].max(), prof[len(offs) // 2:].min()
    ib = int(np.argmax(prof[: len(offs) // 2]))
    seg = prof[ib:]
    lev = lambda f: body - f * (body - front)                            # noqa: E731
    i20 = np.argmax(seg <= lev(0.2))
    i80 = np.argmax(seg <= lev(0.8))
    return float((i80 - i20) * step), [round(float(p), 1) for p in prof[::4]]


def measure(a=None):
    import torch

    out = {}
    for key in ("fine", "dls"):
        v, ink, sup, valid, K, um = load(key)
        x = torch.from_numpy(v).cuda().float()[None]
        fm, lv, sd = face_and_levels(x, K)
        fo = (fm[0] - K).cpu().numpy()[valid]
        ew, prof = edge_width(x, fm, lv, valid)
        sp = spectrum(x, fm, valid)
        band = v[K - 8:K + 9][:, valid]
        zero = [round(float((v[K + d][valid & sup] == 0).mean()), 3) for d in range(-8, 9)]
        out[key] = {"zero_share_by_layer_K-8..K+8_on_supervision": zero, "zero_share_band": float((band == 0).mean()),"um": um, "K": K, "noise_sd": float(sd[0]), "air_papyrus": [float(t) for t in lv[0]],
                    "face_offset_layers_p25_50_75": [round(float(t), 2) for t in np.percentile(fo, [25, 50, 75])],
                    "face_offset_um_p50": round(float(np.median(fo)) * um, 1),
                    "edge_width_layers": ew, "edge_width_um": round(ew * um, 1), "profile_every_layer": prof,
                    "spectrum": sp.tolist(),
                    "quantiles": [float(t) for t in np.percentile(band[:, ::7][band[:, ::7] > 0], np.linspace(0, 100, 257))]}
        print(key, {k: v_ for k, v_ in out[key].items() if k not in ("spectrum", "quantiles")}, flush=True)
        del x
        torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "measure.json").write_text(json.dumps(out, indent=1))
    return out


def transfer(meas_dls, sp_src):
    """In-plane radial transfer (cycles / px on the 7.91 um grid), shape only: unit gain at the lowest bins."""
    sd = np.asarray(meas_dls["spectrum"])
    h = np.sqrt(np.maximum(sd, 1e-12) / np.maximum(sp_src, 1e-12))
    h = h / np.mean(h[1:4])
    return np.clip(h, 0.05, 4.0)


def apply_radial(x, h):
    import torch

    L, H, W = x.shape[1:]
    fy = torch.fft.fftfreq(H, device=x.device).view(-1, 1)
    fx = torch.fft.rfftfreq(W, device=x.device).view(1, -1)
    r = torch.sqrt(fy ** 2 + fx ** 2).clamp(max=0.4999)
    centres = torch.as_tensor((BINS[:-1] + BINS[1:]) / 2, device=x.device, dtype=torch.float32)
    hv = torch.as_tensor(h, device=x.device, dtype=torch.float32)
    i = torch.bucketize(r, centres).clamp(1, len(centres) - 1)
    t = (r - centres[i - 1]) / (centres[i] - centres[i - 1])
    Hk = hv[i - 1] * (1 - t) + hv[i] * t
    out = torch.fft.irfft2(torch.fft.rfft2(x[0]) * Hk, s=(H, W))[None]
    return torch.where(x > 0, out.clamp(1, 255), x)


def hist_match(x, src_q, dst_q):
    import torch

    sq = torch.as_tensor(np.maximum.accumulate(np.asarray(src_q) + np.arange(len(src_q)) * 1e-6), device=x.device,
                         dtype=torch.float32)
    dq = torch.as_tensor(dst_q, device=x.device, dtype=torch.float32)
    i = torch.bucketize(x.clamp(float(sq[0]), float(sq[-1])), sq).clamp(1, len(sq) - 1)
    t = (x - sq[i - 1]) / (sq[i] - sq[i - 1]).clamp(min=1e-6)
    y = dq[i - 1] + t.clamp(0, 1) * (dq[i] - dq[i - 1])
    return torch.where(x > 0, y.clamp(1, 255), x)


def write(name, x, lab, K, src):
    lb = lab[0] > 0.5
    keep = lb[2] & (x[0, K] > 0)
    rd = OUT / name
    write_render(rd, x[0].round().clamp(0, 255).byte().cpu().numpy(), keep.cpu().numpy())
    np.savez_compressed(rd / "labels.npz", ink=(lb[0] & lb[1] & keep).cpu().numpy(), scored=(lb[1] & keep).cpu().numpy(),
                        K=K, src=src)
    print(name, "written", flush=True)


def build(a):
    import torch

    from ink9um_train import geom_aug as G

    meas = json.loads((OUT / "measure.json").read_text()) if (OUT / "measure.json").exists() else measure()
    md, mf = meas["dls"], meas["fine"]
    log = {}
    # ---- the two scans as they are, under the sentinel's validity (the old cross-scan job required every layer > 0,
    #      which on the Diamond render kept only the 11 % of its supervision with no masked air within +-15 layers)
    for key in ("fine", "dls"):
        v, ink, sup, valid, K, um = load(key)
        x0 = torch.from_numpy(v).cuda().float()[None]
        lab0 = torch.from_numpy(np.stack([ink, sup, valid]).astype(np.float32)).cuda()[None]
        write("ref_" + key, x0, lab0, K, key)
        del x0
    # ---- the fine scan made Diamond-like
    v, ink, sup, valid, K, um = load("fine")
    x0 = torch.from_numpy(v).cuda().float()[None]
    lab0 = torch.from_numpy(np.stack([ink, sup, valid]).astype(np.float32)).cuda()[None]
    xs, ls = op_vox(x0, lab0, RATIO, K)
    del x0
    write("f_scale", xs, ls, K, "fine")
    fm, lv, sd = face_and_levels(xs, K)
    vs = (ls[0, 2] > 0.5).cpu().numpy() & (xs[0] > 0).all(0).cpu().numpy()
    fo_s = float(np.median((fm[0] - K).cpu().numpy()[vs]))
    shift = float(np.median(md["face_offset_layers_p25_50_75"][1])) - fo_s
    log["face_offset_scaled_fine_layers"] = fo_s
    log["depth_shift_to_dls_layers"] = shift
    xp = op_zoff(xs, shift)
    write("f_place", xp, ls, K, "fine")
    sp = spectrum(xs, fm, vs)
    h = transfer(md, sp)
    log["transfer_cycles_per_px_every_5th_bin"] = {f"{c:.3f}": round(float(t), 3)
                                                   for c, t in zip(((BINS[:-1] + BINS[1:]) / 2)[::5], h[::5])}
    ew_s, _ = edge_width(xs, fm, lv, vs)
    sig_z = float(np.sqrt(max(0.0, (md["edge_width_layers"] / 1.683) ** 2 - (ew_s / 1.683) ** 2)))
    log["edge_width_scaled_fine_layers"] = ew_s
    log["depth_blur_sigma_layers"] = sig_z

    def spec(t):
        t = apply_radial(t, h)
        return G.blur_z(t, sig_z) if sig_z > 0.05 else t

    write("f_spec", spec(xs), ls, K, "fine")
    band = xs[0, K - 8:K + 9].cpu().numpy()[:, vs]
    src_q = np.percentile(band[:, ::7].ravel(), np.linspace(0, 100, 257))
    write("f_hist", hist_match(xs, src_q, md["quantiles"]), ls, K, "fine")
    xa = spec(xp)
    band = xa[0, K - 8:K + 9].cpu().numpy()[:, vs]
    xa = hist_match(xa, np.percentile(band[:, ::7].ravel(), np.linspace(0, 100, 257)), md["quantiles"])
    write("f_all", xa, ls, K, "fine")
    # the Diamond's masked air: its darkest voxels are 0 in the standardised volume; zero the same share of f_all's
    zs = float(md["zero_share_band"])
    thr = float(np.quantile(xa[0, K - 8:K + 9].cpu().numpy()[:, vs][:, ::7], zs))
    log["air0_threshold"] = thr
    write("f_all_air0", torch.where(xa <= thr, torch.zeros_like(xa), xa), ls, K, "fine")
    write("f_scale_air0", torch.where(xs <= float(np.quantile(xs[0, K - 8:K + 9].cpu().numpy()[:, vs][:, ::7], zs)),
                                      torch.zeros_like(xs), xs), ls, K, "fine")
    lvx, _ = face_and_levels(xa, K)[1:]
    xi = ink_tiles(xa, (ls[0, 0] > 0.5).cpu().numpy(), ((ls[0, 1] > 0.5) & (ls[0, 2] > 0.5)).cpu().numpy(), -0.5, lvx,
                   G.load_spec(None)["ink"])
    write("f_all_ink", xi, ls, K, "fine")
    del xs, xp, xa, xi
    torch.cuda.empty_cache()
    # ---- the Diamond scan made fine-like
    v, ink, sup, valid, K, um = load("dls")
    x0 = torch.from_numpy(v).cuda().float()[None]
    lab0 = torch.from_numpy(np.stack([ink, sup, valid]).astype(np.float32)).cuda()[None]
    xd, ld = op_vox(x0, lab0, 1 / RATIO, K)
    write("d_to96", xd, ld, K, "dls")
    fm, lv, sd = face_and_levels(xd, K)
    vd = (ld[0, 2] > 0.5).cpu().numpy() & (xd[0] > 0).all(0).cpu().numpy()
    fo_d = float(np.median((fm[0] - K).cpu().numpy()[vd]))
    shift_d = float(mf["face_offset_layers_p25_50_75"][1]) - fo_d
    log["face_offset_resampled_dls_layers"] = fo_d
    log["depth_shift_to_fine_layers"] = shift_d
    write("d_to96_place", op_zoff(xd, shift_d), ld, K, "dls")
    (OUT / "build_log.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(log, indent=1))


def build2(a):
    """The Diamond's high-frequency power added as white noise: on f_scale, f_hist (scale + histogram) and f_all. The
    noise sd is set so the face's power at 0.35-0.5 cycles / px matches the Diamond's (spectrum(), relative to the
    air-to-papyrus span for f_scale, which keeps the fine scan's intensities): is the rest of the gap the scan's
    signal-to-noise ratio? (The air-based noise estimate is unreliable on the Diamond render, which has little clean
    air; it is logged too.)"""
    import torch
    import zarr
    from PIL import Image

    meas = json.loads((OUT / "measure.json").read_text())
    pd = np.asarray(meas["dls"]["spectrum"])
    span_d = meas["dls"]["air_papyrus"][1] - meas["dls"]["air_papyrus"][0]
    hi = ((BINS[:-1] + BINS[1:]) / 2) >= 0.35
    log = {"dls_noise_sd_air_estimate": float(meas["dls"]["noise_sd"])}
    for src in ("f_scale", "f_hist", "f_all"):
        v = np.asarray(zarr.open_array(str(OUT / src / "surface.zarr"), mode="r")[:])
        valid = (np.asarray(Image.open(OUT / src / "valid.png")) > 0)[:v.shape[1], :v.shape[2]]
        x = torch.from_numpy(v).cuda().float()[None]
        z = np.load(OUT / src / "labels.npz")
        K = int(z["K"])
        fm, lv, sd = face_and_levels(x, K)
        ps = spectrum(x, fm, valid)
        gen = torch.Generator(device="cuda").manual_seed(7)
        unit = torch.randn(x.shape, device="cuda", generator=gen)
        pu = spectrum(unit + 128.0, fm, valid)
        rel = (float(lv[0, 1] - lv[0, 0]) / span_d) ** 2 if src == "f_scale" else 1.0
        var = float(np.mean((pd[hi] * rel - ps[hi]) / np.maximum(pu[hi], 1e-12)))
        add = float(np.sqrt(max(var, 0.0)))
        y = torch.where(x > 0, (x + add * unit).clamp(1, 255), x)
        _, _, sd2 = face_and_levels(y, K)
        name = src + "_noise"
        rd = OUT / name
        write_render(rd, y[0].round().clamp(0, 255).byte().cpu().numpy(), valid)
        np.savez_compressed(rd / "labels.npz", ink=z["ink"], scored=z["scored"], K=K, src=str(z["src"]))
        log[name] = {"air_noise_sd_before": float(sd[0]), "added_white_sd": add, "air_noise_sd_after": float(sd2[0]),
                     "hf_power_ratio_dls_over_src": float(np.mean(pd[hi] * rel / np.maximum(ps[hi], 1e-12)))}
        print(name, log[name], flush=True)
        del x, y, unit
        torch.cuda.empty_cache()
    (OUT / "build2_log.json").write_text(json.dumps(log, indent=1))


def job(a):
    models = []
    for m in a.model:
        mid, rest = m.split("=", 1)
        path, _, arch = rest.partition(":")
        models.append({"id": mid, "path": path, **({"arch": arch} if arch else {}), "views": ["base"], "directions": ["f"]})
    renders = []
    for rd in sorted(p for p in OUT.iterdir() if (p / "surface.zarr").exists()):
        K = int(np.load(rd / "labels.npz")["K"])
        renders.append({"id": f"dlsfwd/{rd.name}", "dir": str(rd), "surface_layer": K, "out": str(rd / "maps")})
    (OUT / "job.json").write_text(json.dumps({"models": models, "renders": renders, "batch_size": 64}, indent=1))
    print(OUT / "job.json", len(renders), "renders")


def score(a):
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    rows = []
    for rd in sorted(p for p in OUT.iterdir() if (p / "labels.npz").exists()):
        z = np.load(rd / "labels.npz")
        rows.append((rd.name, rd, z["ink"].astype(bool), z["scored"].astype(bool)))
    res = {}
    for label, rd, ink, scored in rows:
        line, r = f"{label:22s}", {}
        for m in ("A", "C", "D"):
            f = rd / "maps" / f"{m}.npz"
            if not f.exists():
                continue
            with np.load(f) as mz:
                p = mz["base"].astype(np.float32)
            h, w = min(p.shape[0], ink.shape[0]), min(p.shape[1], ink.shape[1])
            pos, neg = p[:h, :w][ink[:h, :w]], p[:h, :w][scored[:h, :w] & ~ink[:h, :w]]
            thr = float(np.quantile(neg, 0.995))
            r[m] = {"auc": auc(pos, neg), "found": float((pos > thr).mean())}
            line += f" | {m} AUC {r[m]['auc']:.3f} found {r[m]['found']:.3f}"
        res[label] = r
        print(line)
    (OUT / "scores.json").write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["measure", "build", "build2", "job", "score"])
    ap.add_argument("--model", action="append", default=[])
    a = ap.parse_args()
    {"measure": measure, "build": build, "build2": build2, "job": job, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
