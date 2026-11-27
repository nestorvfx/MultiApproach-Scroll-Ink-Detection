"""Whole labelled items augmented the way training will augment windows, then (1) measured with the covariates of
covariates.py and (2) read by the stored models, beside the same items with their REAL next winding moved in
(gap_collapse_thick.py: k025 = a quarter of the air left, k000 = none) as the reference.

Variants (the donor: the same item turned 180 degrees in-plane, so a different place of the same scan):
    contact    in front, the whole item, gap 0 .. 0.8 layers (a smooth field), fused seam 0.4
    packed     in front, the whole item, gap -0.5 .. 0.8, the donor itself packed against a second donor (the item
               flipped top to bottom): several windings in contact
    near       in front, the whole item, gap 0.8 .. 2.5 layers
    default    in front, the training distribution (gap_hi, gap_power, coverage, seam as in geom_aug.DEFAULT)
    back       behind, the whole item, gap 0 .. 0.8 (the outer winding's recto against the verso)
    both       default in front and default behind
    flatten    the in-plane warp and the depth warp (ripple included) at the training distribution, labels warped
               with the image, mirrored past the edge
    oblique15  sampled along a direction tilted 15 degrees from the normal, about the written face's layer
    oblique25w 25 degrees, plus a smooth +-10 degree wander across the item
    quality    the smooth local gain / offset field at the training distribution
    scale080 / scale125   another voxel size in 3-D: content 0.8x / 1.25x about the mesh layer, labels with it

    python verify_items.py build  --mini /workspace/an/gc --out /workspace/geom/items
    python verify_items.py job    --mini ... --out ... --model A=<pth> --model C=<pth> --model D=<pth>:r3d50
    (run the iteration pipeline's ink9um_infer.py on <out>/job.json)
    python verify_items.py score  --mini ... --out ... [--models A C D]
    python verify_items.py calib  --mini ... --out ... [--ref-renders <a scroll's renders>] [--horizon 7]
    python verify_items.py donor  --mini ... --out ...   (do the models read the donor's ink?)
"""
import argparse
import json
from pathlib import Path

import numpy as np

import common

VARIANTS = ("contact", "packed", "near", "default", "back", "both", "flatten", "oblique15", "oblique25w", "quality",
            "scale080", "scale125", "ink_rev", "ink_none", "ink_half", "lowpass4", "stack")
REFS = ("base", "k050", "k025", "k000")


def write_render(rd: Path, v: np.ndarray, valid: np.ndarray):
    import zarr
    from PIL import Image

    rd.mkdir(parents=True, exist_ok=True)
    z = zarr.open_array(str(rd / "surface.zarr"), mode="w", shape=v.shape, chunks=(v.shape[0], 256, 256), dtype="uint8")
    z[:] = v
    Image.fromarray(valid.astype(np.uint8) * 255).save(rd / "valid.png")


def ink_tiles(x, ink, sup, g: float, lv, cfg, tile: int = 256):
    """geom_aug.ink_contrast on a whole item (1, L, H, W) in tile x tile pieces, each with its own ink profile and the
    item's face map, as the training windows are edited one by one."""
    import torch

    from ink9um_train import geom_aug as G

    L, H, W = x.shape[1:]
    face = G.face_map(x, lv, L // 2, tuple(cfg["body_window"]), float(cfg["face_sigma"]))
    ik = torch.from_numpy(ink).to(x.device)[None]
    sp = torch.from_numpy(sup).to(x.device)[None]
    out = x.clone()
    for y0 in range(0, H, tile):
        for x0 in range(0, W, tile):
            sl = (slice(None), slice(y0, y0 + tile), slice(x0, x0 + tile))
            gt = torch.full_like(face[sl], float(g))
            out[(slice(None), slice(None)) + sl[1:]] = G.ink_contrast(
                x[(slice(None), slice(None)) + sl[1:]], ik[sl], sp[sl], gt, lv, cfg, face[sl])
    return out


def side(x, d, K, gap, cover, lv, sd, gen, seam, back: bool, d2=None, band: int = 1024, pad: int = 64):
    """One side of the contact composite on a whole item (1, L, H, W), in bands of rows; d2: a second donor the donor
    is first packed against (several windings in contact)."""
    import torch

    from ink9um_train import geom_aug as G

    cfg = G.load_spec(None)["contact"]
    L, H = x.shape[1], x.shape[2]
    zc = K
    if back:
        x, d, zc = G.flipz(x), G.flipz(d), L - 1 - K
        d2 = None if d2 is None else G.flipz(d2)
        cfg["body_window"] = (-cfg["body_window"][1], -cfg["body_window"][0])
    out = torch.empty_like(x)
    for y0 in range(0, H, band):
        ya, yb = max(0, y0 - pad), min(H, y0 + band + pad)
        db = d[:, :, ya:yb]
        if d2 is not None:
            g2 = -0.5 + 1.5 * G.smooth_noise(1, yb - ya, d.shape[3], [24.0], gen, x.device)[:, 0]
            db, _ = G.contact_front(db, d2[:, :, ya:yb], zc, gap=g2, cover=torch.ones_like(g2), levels_x=lv,
                                    levels_d=lv, cfg=cfg)
        o, _ = G.contact_front(x[:, :, ya:yb], db, zc, gap=gap[:, ya:yb], cover=cover[:, ya:yb],
                               levels_x=lv, levels_d=lv, cfg=cfg,
                               seam=None if seam is None else torch.tensor([seam], device=x.device),
                               noise_sd=sd, gen=gen)
        y1 = min(H, y0 + band)
        out[:, :, y0:y1] = o[:, :, y0 - ya:y1 - ya]
    return G.flipz(out) if back else out


def self_flatten(x, lab, valid, K, spec, rng, gen, dev, rd):
    """The in-plane warp and the depth warp (ripple included) on a whole item, labels with the image, mirrored past the
    edge; writes the render and its labels."""
    import torch
    import torch.nn.functional as F

    from ink9um_train import geom_aug as G

    L, H, W = x.shape[1:]
    f = dict(spec["flatten"])
    grid, inside = G.inplane_grid(1, H, W, f, rng, gen, dev)
    pm = f.get("pad", "border")
    xw = F.grid_sample(x, grid, mode="bilinear", padding_mode=pm, align_corners=False)
    lw = F.grid_sample(lab, grid, mode="nearest", padding_mode=pm, align_corners=False)[0] > 0.5
    keep = lw[2] & (inside[0] if pm != "reflection" else torch.ones_like(lw[2]))
    pos = G.depth_positions(1, L, H, W, f, rng, gen, dev, zc=K)        # about the mesh layer
    xw = G.sample_depth(xw, pos)
    write_render(rd, xw[0].round().clamp(0, 255).byte().cpu().numpy(), keep.cpu().numpy())
    np.savez_compressed(rd / "labels.npz", ink=(lw[0] & lw[1] & keep).cpu().numpy(), scored=(lw[1] & keep).cpu().numpy(),
                        K=K)


def build(a):
    import torch

    from ink9um_train import geom_aug as G

    only = set(a.only.split(",")) if a.only else set(VARIANTS)

    dev = "cuda"
    out = Path(a.out)
    rng = np.random.default_rng(11)
    gen = torch.Generator(device=dev).manual_seed(11)
    spec = G.load_spec(None)
    c = spec["contact"]
    for part in common.parts(a.mini):
        v, valid, ink, sup, K = common.load_item(part)
        L, H, W = v.shape
        x = torch.from_numpy(v).to(dev).float()[None]
        d = torch.rot90(x, 2, dims=(2, 3)).contiguous()
        geo = G.GeomAugment(spec, seed=1, device=dev)
        lv, sd = geo.levels(x)

        def field(lo, hi, power=1.0, sigma=24.0):
            f = G.smooth_noise(1, H, W, [sigma], gen, dev)[:, 0]
            return lo + (hi - lo) * f ** power

        def default_fields():
            sig = rng.uniform(*c["field_sigma"])
            hi = rng.uniform(*c["gap_hi"])
            gap = field(c["gap"][0], hi, rng.uniform(*c["gap_power"]), sig)
            thr = 1 - rng.uniform(*c["coverage"])
            cover = ((field(0, 1, 1.0, sig) - thr) / 0.15 + 0.5).clamp(0, 1)
            seam = rng.uniform(*c["seam_blur"]) if rng.random() < c["seam_p"] else None
            return gap, cover, seam

        one = torch.ones(1, H, W, device=dev)
        made = {}
        import torch.nn.functional as F

        z = np.load(part / "labels.npz")
        lab = torch.from_numpy(np.stack([z["ink"], z["scored"], valid]).astype(np.float32)).to(dev)[None]
        if {"contact", "packed", "near", "default", "back", "both"} & only:
            d2 = torch.flip(x, dims=(2,)).contiguous()              # a second donor: the item flipped top to bottom
            made["contact"] = side(x, d, K, field(0.0, 0.8), one, lv, sd, gen, 0.4, back=False)
            made["packed"] = side(x, d, K, field(-0.5, 0.8), one, lv, sd, gen, 0.4, back=False, d2=d2)
            made["near"] = side(x, d, K, field(0.8, 2.5), one, lv, sd, gen, None, back=False)
            g, cv, sm = default_fields()
            made["default"] = side(x, d, K, g, cv, lv, sd, gen, sm, back=False,
                                   d2=d2 if rng.random() < c["multi_p"] else None)
            made["back"] = side(x, d, K, field(0.0, 0.8), one, lv, sd, gen, 0.4, back=True)
            g2, cv2, sm2 = default_fields()
            made["both"] = side(made["default"], d, K, g2, cv2, lv, sd, gen, sm2, back=True)
            for name, t in made.items():
                write_render(out / part.name / name, t[0].round().clamp(0, 255).byte().cpu().numpy(), valid)
        if "flatten" in only:
            self_flatten(x, lab, valid, K, spec, rng, gen, dev, out / part.name / "flatten")
        # oblique sampling about the written face's layer (labels registered there): 15 degrees; 25 with a wander
        piv = geo.face_layer(x)
        for name, tilt, wander in (("oblique15", 15.0, 0.0), ("oblique25w", 25.0, 10.0)):
            if name not in only:
                continue
            oc = {"tilt_deg": [tilt, tilt], "wander_deg": wander, "wander_len": [48, 160]}
            g3 = G.oblique_grid(1, L, H, W, oc, rng, gen, dev, piv)
            xo = F.grid_sample(x[:, None], g3, mode="bilinear", padding_mode="reflection", align_corners=False)[:, 0]
            del g3
            write_render(out / part.name / name, xo[0].round().clamp(0, 255).byte().cpu().numpy(), valid)
            del xo
            torch.cuda.empty_cache()
        # another voxel size in 3-D, about the mesh layer: content 0.8x and 1.25x, labels with it, mirrored past the edge
        for name, scv in (("scale080", 0.8), ("scale125", 1.25)):
            if name not in only:
                continue
            g3, g2 = G.scale3d_grid([scv], L, H, W, dev, K)
            zpos = ((g3[..., 2] + 1) * L - 1) / 2
            del g3
            xs3 = G.sample_depth(F.grid_sample(x, g2, mode="bilinear", padding_mode="reflection", align_corners=False), zpos)
            ls = F.grid_sample(lab, g2, mode="nearest", padding_mode="reflection", align_corners=False)[0] > 0.5
            write_render(out / part.name / name, xs3[0].round().clamp(0, 255).byte().cpu().numpy(), ls[2].cpu().numpy())
            np.savez_compressed(out / part.name / name / "labels.npz", ink=(ls[0] & ls[1] & ls[2]).cpu().numpy(),
                                scored=(ls[1] & ls[2]).cpu().numpy(), K=K)
            del xs3, zpos
            torch.cuda.empty_cache()
        # the ink's contrast as the training edits it (geom_aug.ink_contrast): reversed, removed, halved; per 256-px tile
        # with the tile's own ink profile, as each training window gets its own
        if {"ink_rev", "ink_none", "ink_half"} & set(only):
            for name, g in (("ink_rev", -1.0), ("ink_none", 0.0), ("ink_half", 0.5)):
                if name not in only:
                    continue
                xi = ink_tiles(x, ink, sup & valid, g, lv, spec["ink"])
                write_render(out / part.name / name, xi[0].round().clamp(0, 255).byte().cpu().numpy(), valid)
                del xi
                torch.cuda.empty_cache()
        if "lowpass4" in only:
            xl = G.lowpass_3d(x, np.array([4.0]), 32, 8)
            write_render(out / part.name / "lowpass4", xl[0].round().clamp(0, 255).byte().cpu().numpy(), valid)
            del xl
        # the strong sections stacked in the physics' order, as they coincide in a few % of the training windows: the
        # ink's contrast removed, the next winding at the default draw, an over-retrieval of b 2
        # (the median of the drawn b). Does the evidence survive?
        if "stack" in only:
            xs_ = ink_tiles(x, ink, sup & valid, 0.0, lv, spec["ink"])
            g, cv, sm = default_fields()
            xs_ = side(xs_, d, K, g, cv, lv, sd, gen, sm, back=False, d2=torch.flip(x, dims=(2,)).contiguous())
            xs_ = G.lowpass_3d(xs_, np.array([2.0]), 32, 8)
            write_render(out / part.name / "stack", xs_[0].round().clamp(0, 255).byte().cpu().numpy(), valid)
            del xs_
            torch.cuda.empty_cache()
        # the quality field at the training distribution
        if "quality" in only:
            q = dict(spec["quality"])
            xq = G.quality_field(x, q, rng, gen, lv)
            write_render(out / part.name / "quality", xq[0].round().clamp(0, 255).byte().cpu().numpy(), valid)
            del xq
        print(part.name, v.shape, "K", K, "levels", [round(float(t), 1) for t in lv[0]], "noise", round(float(sd[0]), 2),
              flush=True)
        del x, d, made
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
        for vn in (a.only.split(",") if a.only else VARIANTS):
            rd = Path(a.out) / part.name / vn
            renders.append({"id": f"{part.name}/{vn}", "dir": str(rd), "surface_layer": K, "out": str(rd / "maps")})
    p = Path(a.out) / "job.json"
    p.write_text(json.dumps({"models": models, "renders": renders, "batch_size": 64}, indent=1))
    print(p, len(renders), "renders")


def auc(pos, neg, rng=np.random.default_rng(0)):
    if pos.size < 200 or neg.size < 200:
        return float("nan")
    pos = rng.choice(pos, min(pos.size, 300000), replace=False)
    neg = rng.choice(neg, min(neg.size, 600000), replace=False)
    s = np.concatenate([pos, neg])
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return float((r[:pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def score(a):
    res = {}
    for part in common.parts(a.mini):
        z0 = np.load(part / "labels.npz")
        for vn in REFS + VARIANTS:
            rd = (part / vn) if vn in REFS else Path(a.out) / part.name / vn
            z = np.load(rd / "labels.npz") if (rd / "labels.npz").exists() else z0
            ink, scored = z["ink"], z["scored"]
            for m in a.models:
                f = rd / "maps" / f"{m}.npz"
                if not f.exists():
                    continue
                with np.load(f) as mz:
                    p = mz["base"].astype(np.float32)
                h, w = min(p.shape[0], ink.shape[0]), min(p.shape[1], ink.shape[1])
                p, i_, s_ = p[:h, :w], ink[:h, :w], scored[:h, :w]
                pos, neg = p[i_ & s_], p[s_ & ~i_]
                thr = float(np.quantile(neg, 0.995))
                res[f"{part.name}/{vn}/{m}"] = {"auc": auc(pos, neg), "found": float((pos > thr).mean()),
                                                "ink06": float((pos >= 0.6).mean()), "no06": float((neg >= 0.6).mean())}
    out = Path(a.out) / "scores.json"
    out.write_text(json.dumps(res, indent=1))
    rows = {}
    print("mean over items: AUC | ink found at FPR 0.5 % | labelled ink >= 0.6 | labelled no-ink >= 0.6")
    for m in a.models:
        for vn in REFS + VARIANTS:
            r = [v for k, v in res.items() if k.endswith(f"/{vn}/{m}")]
            if not r:
                continue
            mean = {k: float(np.nanmean([x[k] for x in r])) for k in ("auc", "found", "ink06", "no06")}
            rows[f"{vn}/{m}"] = {**mean, "n": len(r)}
            tag = "reference (real neighbour moved in)" if vn in ("k050", "k025", "k000") else ("" if vn == "base" else "augmented")
            print(f"  {m:3s} {vn:8s} AUC {mean['auc']:.3f} | found {mean['found']:.3f} | ink>=0.6 {mean['ink06']:.2f} | "
                  f"no-ink>=0.6 {mean['no06']:.3f}  (n {len(r)}) {tag}")
    (Path(a.out) / "scores_mean.json").write_text(json.dumps(rows, indent=1))


def calib(a):
    import covariates as C

    C.H10 = int(a.horizon)                                          # the front horizon: 7 = the model's view
    out = {}
    names = []
    for part in common.parts(a.mini):
        z = np.load(part / "labels.npz")
        K = int(z["K"])
        for vn in ("base", "k000") + ("contact", "packed", "near", "default", "back", "both"):
            rd = (part / vn) if vn in REFS else Path(a.out) / part.name / vn
            if not (rd / "surface.zarr").exists():
                continue
            v, valid, _, _, _ = common.load_item(part, vn) if vn in REFS else (None, None, None, None, None)
            if vn not in REFS:
                import zarr
                from PIL import Image

                v = np.asarray(zarr.open_array(str(rd / "surface.zarr"), mode="r")[:])
                valid = np.asarray(Image.open(rd / "valid.png")) > 0
            c = C.covariates(v, K, valid)
            out[f"{part.name}/{vn}"] = C.summary(c, C.half(z["scored"]))
        names.append(part.name)
    ref = {}
    if a.ref_renders:                                                # a scroll's renders: <sheet>/surface.zarr, K 32
        import zarr
        from PIL import Image

        for rd in sorted(p for p in Path(a.ref_renders).iterdir() if (p / "surface.zarr").exists()):
            v = zarr.open_array(str(rd / "surface.zarr"), mode="r")
            valid = (np.asarray(Image.open(rd / "valid.png")) > 0)[:v.shape[1], :v.shape[2]]
            c = C.covariates(v, int(a.ref_k), valid)
            ref[rd.name] = C.summary(c, c["valid"])
    print("median over items: openness p25/p50/p75 | front fill p25/p50/p75 | contact share")
    for vn in ("base", "k000", "contact", "packed", "near", "default", "back", "both"):
        r = [v for k, v in out.items() if k.endswith(f"/{vn}")]
        if r:
            op = np.median([x["openness_p25_50_75"] for x in r], 0)
            fr = np.median([x["front_fill_p25_50_75"] for x in r], 0)
            print(f"  {vn:8s} {op[0]:.2f} {op[1]:.2f} {op[2]:.2f} | {fr[0]:.2f} {fr[1]:.2f} {fr[2]:.2f} | "
                  f"{np.median([x['contact'] for x in r]):.2f}  (n {len(r)})")
    for k, x in ref.items():
        op, fr = x["openness_p25_50_75"], x["front_fill_p25_50_75"]
        print(f"  {k:22s} {op[0]:.2f} {op[1]:.2f} {op[2]:.2f} | {fr[0]:.2f} {fr[1]:.2f} {fr[2]:.2f} | {x['contact']:.2f}")
    (Path(a.out) / f"calibration_h{a.horizon}.json").write_text(json.dumps({"horizon": a.horizon, "items": out, "reference": ref}, indent=1))


def donor(a):
    """Do the models read the DONOR's ink? The donor is the item turned 180 degrees, so its ink map is the item's labels
    turned 180 degrees: AUC of each model against the item's labels and against the donor's, on pixels scored in both."""
    res = {}
    for part in common.parts(a.mini):
        z = np.load(part / "labels.npz")
        ink, sc = z["ink"], z["scored"]
        dink, both = ink[::-1, ::-1], sc & sc[::-1, ::-1]
        for vn in ("base", "contact", "near", "default", "back"):
            rd = (part / vn) if vn == "base" else Path(a.out) / part.name / vn
            for m in a.models:
                f = rd / "maps" / f"{m}.npz"
                if not f.exists():
                    continue
                with np.load(f) as mz:
                    p = mz["base"].astype(np.float32)[:ink.shape[0], :ink.shape[1]]
                res[f"{part.name}/{vn}/{m}"] = {"own": auc(p[both & ink], p[both & ~ink]),
                                                "donor": auc(p[both & dink], p[both & ~dink])}
    print("mean over items: AUC against the item's own labels / against the donor's (its turned labels)")
    for m in a.models:
        print(f"  {m}: " + " | ".join(
            f"{vn} {np.nanmean([v['own'] for k, v in res.items() if k.endswith(f'/{vn}/{m}')]):.2f} / "
            f"{np.nanmean([v['donor'] for k, v in res.items() if k.endswith(f'/{vn}/{m}')]):.2f}"
            for vn in ("base", "contact", "near", "default", "back")))
    (Path(a.out) / "donor_ink.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "job", "score", "calib", "donor"])
    ap.add_argument("--mini", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", action="append", default=[])
    ap.add_argument("--models", nargs="*", default=["A", "C", "D"])
    ap.add_argument("--ref-renders", default=None, help="a scroll's renders: <sheet>/surface.zarr + valid.png")
    ap.add_argument("--ref-k", type=int, default=32)
    ap.add_argument("--horizon", type=int, default=7)
    ap.add_argument("--only", default=None, help="job: only these variants (comma list)")
    a = ap.parse_args()
    {"build": build, "job": job, "score": score, "calib": calib, "donor": donor}[a.cmd](a)
