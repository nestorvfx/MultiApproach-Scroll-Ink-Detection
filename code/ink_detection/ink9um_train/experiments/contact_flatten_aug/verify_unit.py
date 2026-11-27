"""Invariants of geom_aug on real training-like windows (and a synthetic one), on the GPU when present:

T1  the recomputed normalisation constants equal the data workers' (augment.normalization_constants), exactly, on the
    original windows and on the augmented ones;
T2  contact leaves the written sheet exactly as it was up to its own face (per pixel), and never darkens anything
    before the donor's surface (the seam only adds);
T3  with the donor placed far, nothing changes in front of the window's own neighbour (it replaces that neighbour
    at the same place), and nothing at all in columns with no neighbour in the window;
T4  contact leaves the labels and supervision bit for bit;
T5  the in-plane warp at identity parameters is the identity (image and labels);
T6  a warped window stays registered to its warped labels: a window whose voxels encode its own ink label is warped
    and its label read back from the image; agreement with the warped ink label on the supervised pixels;
T7  the depth warp leaves the labels and keeps the voxels within the window's range;
T8  the whole batch step: GeomAugment then the curated graph (augment.GpuAugment) on a batch of 64 windows of
    17 x 256 x 256: finite output, label values {0, 1}, and the added time per batch.

    python verify_unit.py --mini /workspace/geom/mini [--out results/unit.json]
"""
import argparse
import json
import time

import numpy as np

import common  # noqa: F401  (the package path)


def main():
    import torch

    from ink9um_train import augment, geom_aug as G

    ap = argparse.ArgumentParser()
    ap.add_argument("--mini", required=True)
    ap.add_argument("--out", default=str(common.RESULTS / "unit.json"))
    ap.add_argument("--n", type=int, default=64)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    imgs, inks, sups, info = common.windows(a.mini, a.n, seed=1)
    B, Z, Y, X = imgs.shape
    res = {"windows": B, "parts": sorted({i["part"] for i in info}), "device": dev}

    # T1 on the originals
    cnt = G.u8_hist(torch.from_numpy(imgs).to(dev).float(), torch.ones(imgs.shape, dtype=torch.bool, device=dev))
    ok = [G.constants_from_counts(c) == augment.normalization_constants(w) for c, w in zip(cnt.cpu().numpy(), imgs)]
    res["T1_constants_equal_original"] = f"{sum(ok)}/{len(ok)}"

    # T2 / T3 / T4: the contact composite directly, every window with a donor, full coverage
    x = torch.from_numpy(imgs).to(dev).float()
    geo = G.GeomAugment(G.load_spec({"flatten": None, "ink": None, "lowpass": None, "all": {"clean_p": 0.0}}), seed=3, device=dev)
    lv, sd = geo.levels(x)
    donor = np.roll(np.arange(B), 1)
    d = x[torch.as_tensor(donor, device=dev)]
    gen = torch.Generator(device=dev).manual_seed(5)
    gap = 0.8 * G.smooth_noise(B, Y, X, [24] * B, gen, dev)[:, 0]
    cover = torch.ones_like(gap)
    cfg = G.load_spec(None)["contact"]
    out, inf = G.contact_front(x, d, Z // 2, gap=gap, cover=cover, levels_x=lv, levels_d=lv[torch.as_tensor(donor, device=dev)],
                               cfg=cfg, seam=torch.full((B,), 0.5, device=dev), noise_sd=sd, gen=gen)
    ks = torch.arange(Z, device=dev).view(1, Z, 1, 1).float()
    upto_face = ks <= inf["face_raw"][:, None].floor()
    before_band = ks < (inf["P"] - 2.0)[:, None]
    res["T2_written_sheet_exact_up_to_face_max_abs"] = float((out - x)[upto_face].abs().max())
    res["T2_never_darker_anywhere_before_donor_min_diff"] = float((out - x)[ks <= (inf["P"] + 1.5)[:, None]].min())
    w = inf["weight"]
    res["T2_columns_composited_share"] = float((w > 0.5).float().mean())
    res["T2_face_band_mean_change"] = float((out - x)[upto_face & (ks >= inf["face_raw"][:, None] - 2)].mean())
    beyond = (ks > inf["face_raw"][:, None] + 1) & (ks <= inf["face_raw"][:, None] + 4)
    res["T2_mean_rise_1_to_4_layers_beyond_face"] = float((out - x)[beyond].mean())
    out3, inf3 = G.contact_front(x, d, Z // 2, gap=torch.full_like(gap, Z + 20.0), cover=cover, levels_x=lv,
                                 levels_d=lv[torch.as_tensor(donor, device=dev)], cfg=cfg)
    res["T3_far_donor_change_before_own_neighbour_band"] = float((out3 - x)[ks < (inf3["P"] - 2.0)[:, None]].abs().max())
    none = (inf3["nbr"] >= Z + 3)[:, None].expand_as(x)
    res["T3_far_donor_change_where_no_neighbour_in_window"] = float((out3 - x)[none].abs().max()) if none.any() else None
    res["T3_columns_without_neighbour_in_window"] = float((inf3["nbr"] >= Z + 3).float().mean())
    batch = common.raw_batch(imgs, inks, sups, dev)
    ink0, sup0 = batch["ink_slabs"].clone(), batch["sup_slabs"].clone()
    geo2 = G.GeomAugment(G.load_spec({"flatten": None, "oblique": None, "quality": None, "ink": None, "lowpass": None, "all": {"clean_p": 0.0},
                                      "contact": {"p_front": 1.0, "p_back": 1.0}}), seed=4, device=dev)
    geo2(batch)
    res["T4_labels_unchanged"] = bool(torch.equal(ink0, batch["ink_slabs"]) and torch.equal(sup0, batch["sup_slabs"]))
    res["T4_image_changed_share"] = float((batch["image_u8"].float() != torch.from_numpy(imgs)[:, None].to(dev).float()).float().mean())
    new = batch["image_u8"][:, 0].cpu().numpy()
    ok = [tuple(float(v) for v in batch["norm_const"][i].cpu()) == augment.normalization_constants(new[i]) for i in range(B)]
    res["T1_constants_equal_augmented"] = f"{sum(ok)}/{len(ok)}"

    # T5: identity warp
    ident = G.load_spec({"contact": None, "oblique": None, "quality": None, "ink": None, "lowpass": None, "all": {"clean_p": 0.0},
                         "flatten": {"p": 1.0, "aniso": [1.0, 1.0], "shear": 0.0, "elastic_p": 0.0, "band_p": 0.0, "voxel_p": 0.0,
                                     "inplane_p": 0.0, "thickness_p": 0.0,
                                     "depth_p": 0.0}})
    batch = common.raw_batch(imgs, inks, sups, dev)
    G.GeomAugment(ident, seed=5, device=dev)(batch)
    res["T5_identity_image_equal"] = bool(torch.equal(batch["image_u8"][:, 0].cpu(), torch.from_numpy(imgs)))
    res["T5_identity_labels_equal"] = bool(torch.equal(batch["ink_slabs"].cpu()[:, 0], torch.from_numpy(inks.astype(np.uint8))))

    # T6: registration: voxels encode the label (ink 200, else 40), warped together with the labels
    enc = np.where(inks[:, None], 200, 40).astype(np.uint8).repeat(Z, 1)
    strong = G.load_spec({"contact": None, "oblique": None, "quality": None, "ink": None, "lowpass": None, "all": {"clean_p": 0.0},
                          "flatten": {"p": 1.0, "elastic_p": 1.0, "band_p": 1.0, "depth_p": 0.0, "voxel_p": 0.0,
                                      "inplane_p": 0.0, "thickness_p": 0.0}})
    batch = common.raw_batch(enc, inks, sups, dev)
    G.GeomAugment(strong, seed=6, device=dev)(batch)
    read = batch["image_u8"][:, 0, Z // 2].float() > 120
    wink = batch["ink_slabs"][:, 0] > 0
    wsup = batch["sup_slabs"][:, 0] > 0
    res["T6_registration_agreement_on_supervised"] = float((read == wink)[wsup].float().mean())
    res["T6_warped_ink_share_vs_original"] = [float(wink.float().mean()), float(inks.mean())]
    res["T6_supervision_kept_share"] = float(wsup.float().mean() / max(sups.mean(), 1e-6))

    # T7: depth warp
    dep = G.load_spec({"contact": None, "oblique": None, "quality": None, "ink": None, "lowpass": None, "all": {"clean_p": 0.0},
                       "flatten": {"p": 0.0, "depth_p": 1.0, "voxel_p": 0.0, "inplane_p": 0.0,
                                   "thickness_p": 0.0}})
    batch = common.raw_batch(imgs, inks, sups, dev)
    G.GeomAugment(dep, seed=7, device=dev)(batch)
    after = batch["image_u8"][:, 0].float()
    before = torch.from_numpy(imgs).to(dev).float()
    res["T7_labels_unchanged"] = bool(torch.equal(batch["ink_slabs"][:, 0].cpu(), torch.from_numpy(inks.astype(np.uint8))))
    res["T7_within_range"] = bool(((after >= before.amin((1, 2, 3), keepdim=True) - 0.5)
                                   & (after <= before.amax((1, 2, 3), keepdim=True) + 0.5)).all())
    res["T7_mean_abs_change"] = float((after - before).abs().mean())

    # T9: oblique sampling: the written face's layer stays registered to the labels; the deeper layers slant
    ob = G.load_spec({"contact": None, "quality": None, "flatten": None, "ink": None, "lowpass": None, "all": {"clean_p": 0.0},
                      "oblique": {"p": 1.0, "tilt_deg": [25.0, 25.0], "wander_deg": 10.0}})
    enc = np.where(inks[:, None], 200, 40).astype(np.uint8).repeat(Z, 1)
    batch = common.raw_batch(enc, inks, sups, dev)
    g9 = G.GeomAugment(ob, seed=8, device=dev)
    piv = g9.face_layer(torch.from_numpy(imgs).to(dev).float())
    res["T9_face_layer_of_the_windows_median"] = float(np.median(piv))
    xo = torch.from_numpy(imgs).to(dev).float()
    grid = G.oblique_grid(B, Z, Y, X, ob["oblique"], np.random.default_rng(1), torch.Generator(device=dev).manual_seed(1),
                          dev, np.round(piv))
    import torch.nn.functional as F
    e = F.grid_sample(torch.from_numpy(enc).to(dev).float()[:, None], grid, mode="bilinear", padding_mode="reflection",
                      align_corners=False)[:, 0]
    lay = torch.as_tensor(np.round(piv), device=dev).long()
    face_read = e[torch.arange(B, device=dev), lay] > 120
    res["T9_registration_at_the_face_layer"] = float((face_read == torch.from_numpy(inks).to(dev)).float().mean())
    deep = (e[torch.arange(B, device=dev), (lay + 6).clamp(max=Z - 1)] > 120)
    res["T9_agreement_6_layers_out_(lower = slanted)"] = float((deep == torch.from_numpy(inks).to(dev)).float().mean())
    # T10: the quality field: labels unchanged, empty voxels empty, signal and noise scaled together
    qs = G.load_spec({"contact": None, "oblique": None, "flatten": None, "ink": None, "lowpass": None, "all": {"clean_p": 0.0}, "quality": {"p": 1.0}})
    batch = common.raw_batch(imgs, inks, sups, dev)
    G.GeomAugment(qs, seed=9, device=dev)(batch)
    res["T10_labels_unchanged"] = bool(torch.equal(batch["ink_slabs"][:, 0].cpu(), torch.from_numpy(inks.astype(np.uint8))))
    a0 = torch.from_numpy(imgs).to(dev).float()
    a1 = batch["image_u8"][:, 0].float()
    hp = lambda v: v - G.blur_yx(v, 1.5)                                   # noqa: E731  fine texture (noise + fibres)
    lp = lambda v: G.blur_yx(v, 1.5) - G.blur_yx(v, 6.0)                   # noqa: E731  stroke scale
    r = [(float(lp(a1)[i].std() / hp(a1)[i].std()) / float(lp(a0)[i].std() / hp(a0)[i].std())) for i in range(B)]
    res["T10_stroke_to_fine_texture_ratio_after_over_before_p5_p50_p95"] = [round(float(v), 3) for v in np.percentile(r, [5, 50, 95])]

    # T11: the scale axes at their extremes (voxel size in 3-D, the writing in-plane, the sheet's thickness) keep the
    # labels registered and supervised; the thickness alone leaves the labels exactly as they were
    def scale_spec(**kw):
        f = {"p": 0.0, "depth_p": 0.0, "voxel_p": 0.0, "inplane_p": 0.0, "thickness_p": 0.0}
        f.update(kw)
        return G.load_spec({"contact": None, "oblique": None, "quality": None, "ink": None, "lowpass": None,
                            "all": {"clean_p": 0.0}, "flatten": f})
    for axis, v in (("voxel", 0.65), ("voxel", 1.55), ("inplane", 0.7), ("inplane", 1.42), ("thickness", 0.62),
                    ("thickness", 1.6)):
        sc = scale_spec(**{f"{axis}_p": 1.0, axis: [v, v], f"{axis}_tail": [v, v]})
        batch = common.raw_batch(enc, inks, sups, dev)
        G.GeomAugment(sc, seed=10, device=dev)(batch)
        read = batch["image_u8"][:, 0, Z // 2] > 120
        res[f"T11_{axis}{v}_registration"] = float((read == (batch["ink_slabs"][:, 0] > 0))[batch["sup_slabs"][:, 0] > 0].float().mean())
        res[f"T11_{axis}{v}_supervision_kept"] = float((batch["sup_slabs"][:, 0] > 0).float().mean() / max(sups.mean(), 1e-6))
        if axis == "thickness":
            res[f"T11_{axis}{v}_labels_unchanged"] = bool(torch.equal(batch["ink_slabs"][:, 0].cpu(), torch.from_numpy(inks.astype(np.uint8))))
    # the sheet's thickness on real windows: layers above the air-papyrus midpoint per column, before / after
    xr0 = torch.from_numpy(imgs).to(dev).float()
    lv0, _ = G.GeomAugment(G.load_spec(None), seed=1, device=dev).levels(xr0)
    mid = ((lv0[:, 0] + lv0[:, 1]) / 2).view(-1, 1, 1, 1)
    def zgrad(t):                                                           # the structure's depth steps, central layers
        sm = G.blur_yx(t, 2.0)[:, Z // 2 - 4:Z // 2 + 5]
        return float((sm[:, 1:] - sm[:, :-1]).abs().mean())
    for v in (0.62, 1.6):
        batch = common.raw_batch(imgs, inks, sups, dev)
        G.GeomAugment(scale_spec(thickness_p=1.0, thickness=[v, v], thickness_tail=[v, v]), seed=10, device=dev)(batch)
        res[f"T11_thickness{v}_depth_gradient_after_over_before_(expect ~{1 / v:.2f})"] = round(
            zgrad(batch["image_u8"][:, 0].float()) / zgrad(xr0), 3)

    # T15: the depth-only blur keeps the noise and blurs only along depth
    psf_out = torch.stack([G.depth_psf(xr0[i:i + 1], 2.0, 0.0, torch.Generator(device=dev).manual_seed(1))[0] for i in range(B)])
    gi15 = G.GeomAugment(G.load_spec(None), seed=1, device=dev)
    _, sd_before = gi15.levels(xr0)
    _, sd_blur = gi15.levels(psf_out)
    psf_kept = torch.stack([G.depth_psf(xr0[i:i + 1], 2.0, float(sd_before[i]), torch.Generator(device=dev).manual_seed(1),
                                        sd_after=float(sd_blur[i]))[0] for i in range(B)])
    _, sd_kept = gi15.levels(psf_kept)
    res["T15_noise_sd_before_blurred_restored_median"] = [round(float(sd_before.median()), 2), round(float(sd_blur.median()), 2),
                                                          round(float(sd_kept.median()), 2)]
    def fall(t):                                                            # the depth steps of the structure
        sm = G.blur_yx(t, 2.0)                                              # (in-plane smoothing takes the noise out)
        return float((sm[:, 1:] - sm[:, :-1]).abs().mean())
    res["T15_depth_step_after_over_before"] = round(fall(psf_kept) / fall(xr0), 3)
    res["T15_inplane_mean_change"] = round(float((psf_kept.mean(1) - xr0.mean(1)).abs().mean()), 3)

    # T12: the ink's contrast: identity at g 1; reversed at g -1; untouched outside the masks and the band; labels kept
    xr = torch.from_numpy(imgs).to(dev).float()
    ik = torch.from_numpy(inks).to(dev)
    sp = torch.from_numpy(sups).to(dev)
    icfg = G.load_spec(None)["ink"]
    gi = G.GeomAugment(G.load_spec(None), seed=11, device=dev)
    lvi, sdi = gi.levels(xr)
    fm = G.face_map(xr, lvi, Z // 2, tuple(icfg["body_window"]), icfg["face_sigma"])
    one = torch.ones(B, Y, X, device=dev)
    res["T12_ink_identity_at_g1_max_abs"] = float((G.ink_contrast(xr, ik, sp, one, lvi, icfg, fm) - xr).abs().max())
    rev = G.ink_contrast(xr, ik, sp, -one, lvi, icfg, fm)
    from scipy import ndimage as ndi
    # in face-aligned coordinates (the frame the edit works in): per offset, the ink interior's mean minus the no-ink
    # papyrus's mean around it (the quantity scaled), before and after g = -1; and what must NOT change: the texture
    # inside the strokes (high-pass at the ink's scale), and how far the change exceeds the ink's own contrast
    b0, b1 = icfg["band"]
    offs = torch.arange(b0, b1 + 1, device=dev, dtype=torch.float32).view(1, -1, 1, 1)
    xa0, xa1 = G.sample_depth(xr, fm[:, None] + offs), G.sample_depth(rev, fm[:, None] + offs)
    ex = int(icfg["exclude_px"])
    dil = torch.nn.functional.max_pool2d(ik.float()[:, None], 2 * ex + 1, stride=1, padding=ex)
    rp = int(icfg["ring_px"])                                             # the ring the edit compares with
    ring = (torch.nn.functional.max_pool2d(ik.float()[:, None], 2 * rp + 1, stride=1, padding=rp) > 0) & (dil == 0) & sp[:, None]
    inner = torch.from_numpy(ndi.binary_erosion(inks & sups, iterations=1, structure=np.ones((1, 5, 5)))).to(dev)
    hp = lambda v: v - G.blur_yx(v, 4.0)                                    # noqa: E731
    # the reversal where the ink is over papyrus (offsets -3..0: inside the sheet, at the face) and where it is over air
    # (+1..+3: in front of the face, where the air floor limits how dark it may read)
    grp = {"in_sheet_and_face": list(range(0, 1 - b0)), "in_front": list(range(1 - b0, b1 - b0 + 1))}
    ba = {k: ([], []) for k in grp}
    tex = []
    for i in range(B):
        if inner[i].sum() > 200 and ring[i, 0].sum() > 200:
            c0 = torch.stack([xa0[i, k][inner[i]].mean() - xa0[i, k][ring[i, 0]].mean() for k in range(xa0.shape[1])])
            c1 = torch.stack([xa1[i, k][inner[i]].mean() - xa1[i, k][ring[i, 0]].mean() for k in range(xa1.shape[1])])
            for name, ks_ in grp.items():
                k = ks_[int(c0[ks_].abs().argmax())]
                ba[name][0].append(float(c0[k] / sdi[i]))
                ba[name][1].append(float(c1[k] / sdi[i]))
            h0, h1 = hp(xa0[i:i + 1])[0, :, inner[i]], hp(xa1[i:i + 1])[0, :, inner[i]]
            tex.append(float(h1.std() / h0.std().clamp(min=1e-3)))
    for name, (bf, af) in ba.items():
        bf, af = np.array(bf), np.array(af)
        res[f"T12_{name}_ink_excess_noise_units_before_after_median_n"] = [round(float(np.median(bf)), 2), round(float(np.median(af)), 2), len(bf)]
        res[f"T12_{name}_after_over_before_median"] = round(float(np.median(af / np.where(bf == 0, 1e-6, bf))), 3)
        res[f"T12_{name}_sign_reversed_share"] = float(np.mean(np.sign(bf) != np.sign(af)))
    res["T12_texture_in_strokes_kept_after_over_before_p5_p50_p95"] = [round(float(v), 3) for v in np.percentile(tex, [5, 50, 95])]
    res["T12_mean_abs_change_in_noise_units_p50_p95"] = [round(float(v), 2) for v in np.percentile(
        [float((rev[i] - xr[i]).abs()[:, inner[i]].mean() / sdi[i]) for i in range(B) if inner[i].sum() > 200], [50, 95])]
    nofloor = G.ink_contrast(xr, ik, sp, -one, torch.stack([torch.full_like(lvi[:, 0], -1e4), lvi[:, 1]], 1), icfg, fm)
    res["T12_share_of_the_change_withheld_by_the_air_floor"] = round(float((nofloor - rev).abs().sum() / (nofloor - xr).abs().sum().clamp(min=1e-6)), 4)
    touched = ((rev - xr).abs().amax(1) > 0)
    reach = torch.from_numpy(ndi.binary_dilation(inks & sups, iterations=1, structure=np.ones((1, 9, 9)))).to(dev)
    res["T12_changes_outside_the_ink_reach"] = int((touched & ~reach).sum())
    ks = torch.arange(Z, device=dev).view(1, Z, 1, 1).float()
    outside = (ks < fm[:, None] + b0 - 1) | (ks > fm[:, None] + b1 + 1)
    res["T12_changes_outside_the_band"] = float((rev - xr)[outside].abs().max())
    spec = G.load_spec({"contact": None, "quality": None, "oblique": None, "flatten": None, "lowpass": None,
                        "all": {"clean_p": 0.0}, "ink": {"p": 1.0}})
    batch = common.raw_batch(imgs, inks, sups, dev)
    gk = G.GeomAugment(spec, seed=12, device=dev)
    gk(batch)
    res["T12_labels_unchanged"] = bool(torch.equal(batch["ink_slabs"][:, 0].cpu(), torch.from_numpy(inks.astype(np.uint8))))
    res["T12_stats"] = {k: v for k, v in gk.stats.items() if k.startswith("ink")}
    new = batch["image_u8"][:, 0].cpu().numpy()
    ok = [tuple(float(v) for v in batch["norm_const"][i].cpu()) == augment.normalization_constants(new[i]) for i in range(B)]
    res["T12_constants_equal"] = f"{sum(ok)}/{len(ok)}"
    # T13: the over-retrieval low-pass: identity as b -> 0; gaps fill as b grows; labels kept
    lp0 = G.lowpass_3d(xr, np.full(B, 1e-6), 32, 8)
    res["T13_lowpass_identity_max_abs"] = float((lp0 - xr).abs().max())
    for bv in (2.0, 8.0):
        lp = G.lowpass_3d(xr, np.full(B, bv), 32, 8)
        res[f"T13_lowpass_b{bv}_fine_detail_kept"] = round(float((lp[:, :, :, 1:] - lp[:, :, :, :-1]).abs().mean() / (xr[:, :, :, 1:] - xr[:, :, :, :-1]).abs().mean()), 3)

    # T8: the whole step with the curated graph
    if dev == "cuda":
        aug = augment.GpuAugment((Z, Y, X), seed=0, device=dev)
        def run(n=10):
            torch.cuda.synchronize()
            t = time.time()
            for _ in range(n):
                bt = common.raw_batch(imgs, inks, sups, dev)
                aug(bt)
            torch.cuda.synchronize()
            return (time.time() - t) / n, bt
        base_t, _ = run()
        G.install(augment.GpuAugment, "default")
        geom_t, bt = run()
        im = bt["image"]
        res["T8_finite"] = bool(torch.isfinite(im).all())
        res["T8_label_values"] = sorted({float(v) for v in torch.unique(bt["inklabels"]).cpu()})
        res["T8_seconds_per_batch_graph_only"] = round(base_t, 4)
        res["T8_seconds_per_batch_with_geom"] = round(geom_t, 4)
        res["T8_geom_stats"] = aug._geom.stats
        res["T14_windows_by_strong_draws_0_1_2_3plus"] = aug._geom.strong_hist[:3].tolist() + [int(aug._geom.strong_hist[3:].sum())]
        res["T14_capped_windows_share"] = round(aug._geom.stats["capped"] / max(aug._geom.stats["windows"], 1), 4)
        res["T8_peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        off = {"contact": None, "quality": None, "oblique": None, "flatten": None, "ink": None, "lowpass": None,
               "all": {"clean_p": 0.0}}
        for name, on in (("ink_only", "ink"), ("contact_only", "contact"), ("lowpass_only", "lowpass"),
                         ("oblique_only", "oblique"), ("flatten_only", "flatten")):
            spec = {k: v for k, v in off.items() if k != on}
            g = G.GeomAugment(G.load_spec(spec), seed=9, device=dev)
            bt = common.raw_batch(imgs, inks, sups, dev)
            g(bt)
            torch.cuda.synchronize()
            t = time.time()
            for _ in range(10):
                bt = common.raw_batch(imgs, inks, sups, dev)
                g(bt)
            torch.cuda.synchronize()
            res[f"T8_seconds_per_batch_{name}"] = round((time.time() - t) / 10, 4)
        bt = common.raw_batch(imgs, inks, sups, dev)
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(10):
            bt = common.raw_batch(imgs, inks, sups, dev)
        torch.cuda.synchronize()
        res["T8_seconds_per_batch_making_the_test_batch"] = round((time.time() - t) / 10, 4)
    print(json.dumps(res, indent=1))
    common.RESULTS.mkdir(exist_ok=True)
    open(a.out, "w").write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
