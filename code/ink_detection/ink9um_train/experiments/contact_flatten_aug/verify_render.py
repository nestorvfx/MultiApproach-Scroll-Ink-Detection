"""Figures to check the augmentations by eye, on real training-like windows (17 x 256 x 256, as the trainer sees them):

results/contact_xsec.png   per window, depth cross-sections (toward the scroll axis up, 6x in depth) through its middle
                           row: the original; contact in front (gap ~0, fused seam); a draw of the training distribution;
                           contact behind; and the REFERENCE: the same place with its real next winding moved in
                           (gap_collapse_thick.py k000). The bar on top is the row's ink label; the tick at the left the
                           window's mesh layer.
results/oblique_quality_xsec.png, oblique_quality_faces.png   per window: cross-sections of the original, oblique
                           sampling (25 degrees + wander), the depth warp with ripple, the quality field; and the layer in
                           front of the mesh (original | quality field | oblique at that layer | oblique 5 layers out),
                           the ink outline unmoved (oblique keeps the face layer registered)
results/flatten_views.png  per window, the layer just in front of the mesh with the ink label's outline (red): the
                           original; the in-plane warp with the warped outline (alignment); the same warp on a grid
                           (what the warp does); and a depth-warp cross-section beside the original's.
results/scale_xsec.png, scale_faces.png   round 6's axes at their tail ends: voxel size, thickness, depth blur,
                           oblique 38 degrees; in-plane scale with the warped ink outlines
results/ink_faces.png, ink_xsec.png   per window, the written face (face_map): as is, the ink's contrast x1.5 / x0.5 /
                           x0 / x-1, the over-retrieval b 4; and depth cross-sections of the original, the ink reversed
                           and their difference (inside the band around the face only).

    python verify_render.py --mini /workspace/an/gc [--only contact,flatten,new,ink]
"""
import argparse

import numpy as np

import common


def outline(mask):
    from scipy import ndimage

    return mask & ~ndimage.binary_erosion(mask, iterations=1)


def rgb(gray, red=None):
    g = np.clip(gray, 0, 255).astype(np.uint8)
    im = np.stack([g, g, g], -1)
    if red is not None:
        im[red] = [255, 40, 40]
    return im


def pick(mini, want=("sent_w02_fine_01", "test_block_pherc0139-w016-c936", "test_region_pherc0814-46527"), seed=3):
    imgs, inks, sups, info = common.windows(mini, 240, seed=seed)
    out = []
    for name in want:
        for i, r in enumerate(info):
            if r["part"] == name and inks[i].mean() > 0.08:
                out.append(i)
                break
    return imgs, inks, sups, info, out


def contact_fig(a, imgs, inks, info, sel):
    import torch
    import zarr

    from ink9um_train import geom_aug as G

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.from_numpy(imgs).to(dev).float()
    B, Z, Y, X = x.shape
    geo = G.GeomAugment(G.load_spec({"flatten": None}), seed=2, device=dev)
    lv, sd = geo.levels(x)
    gen = torch.Generator(device=dev).manual_seed(3)
    cfg = G.load_spec(None)["contact"]
    rows, titles = [], []
    donor_pool = [i for i in range(B) if i not in sel]
    for n, i in enumerate(sel):
        j = donor_pool[n * 7 % len(donor_pool)]
        ii, jj = torch.tensor([i], device=dev), torch.tensor([j], device=dev)
        xi, dj = x[ii], x[jj]
        gap = 0.8 * G.smooth_noise(1, Y, X, [24], gen, dev)[:, 0]
        one = torch.ones(1, Y, X, device=dev)
        front, inf = G.contact_front(xi, dj, Z // 2, gap=gap, cover=one, levels_x=lv[ii], levels_d=lv[jj], cfg=cfg,
                                     seam=torch.tensor([0.5], device=dev), noise_sd=sd[ii], gen=gen)
        cfb = dict(cfg)
        cfb["body_window"] = (-cfg["body_window"][1], -cfg["body_window"][0])
        back, _ = G.contact_front(G.flipz(xi), G.flipz(dj), Z - 1 - Z // 2, gap=gap, cover=one, levels_x=lv[ii],
                                  levels_d=lv[jj], cfg=cfb)
        back = G.flipz(back)
        spec = G.load_spec({"flatten": None, "contact": {"p_front": 1.0, "p_back": 0.0}})
        batch = common.raw_batch(imgs, inks, inks, dev)
        G.GeomAugment(spec, seed=10 + n, device=dev)(batch)
        draw = batch["image_u8"][i, 0].float()
        r = info[i]
        part = a.mini.rstrip("/") + "/" + r["part"]
        ref = np.asarray(zarr.open_array(part + "/k000/surface.zarr", mode="r")[r["z0"]:r["z0"] + Z, r["y"]:r["y"] + Y,
                                                                                   r["x"]:r["x"] + X])
        row = Y // 2
        mk = r["mesh_in_window"]
        inkrow = inks[i][row]
        for vol, t in ((imgs[i], "original"), (front[0].cpu().numpy(), "contact in front (gap 0-0.8, fused seam)"),
                       (draw.cpu().numpy(), "a training draw (front)"),
                       (back[0].cpu().numpy(), "contact behind (outer winding's recto)"),
                       (ref, "REFERENCE: real next winding moved in")):
            rows.append(common.xsec(vol, row, 6, mk, inkrow))
            titles.append(f"{r['part'][:22]}: {t}")
        print(r["part"], "window", r, "P median", float(inf["P"].median()), "face median", float(inf["face"].median()))
    img = common.stack_rows(rows, titles, font_size=11)
    from PIL import Image

    Image.fromarray(img).resize((img.shape[1] * 2, img.shape[0] * 2), Image.NEAREST).save(common.RESULTS / "contact_xsec.png")


def flatten_fig(a, imgs, inks, info, sel):
    import torch
    import torch.nn.functional as F
    from PIL import Image

    from ink9um_train import geom_aug as G

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(5)
    gen = torch.Generator(device=dev).manual_seed(5)
    B, Z, Y, X = imgs.shape
    f = G.load_spec({"flatten": {"elastic_p": 1.0, "band_p": 1.0, "elastic_amp": 0.12}})["flatten"]
    tiles = []
    for i in sel:
        r = info[i]
        lay = min(Z - 1, r["mesh_in_window"] + 1)
        grid, inside = G.inplane_grid(1, Y, X, f, rng, gen, dev)
        x = torch.from_numpy(imgs[i]).to(dev).float()[None]
        xw = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)[0]
        k = torch.from_numpy(inks[i].astype(np.float32)).to(dev)[None, None]
        kw = F.grid_sample(k, grid, mode="nearest", padding_mode="border", align_corners=False)[0, 0] > 0.5
        yy, xx = np.mgrid[:Y, :X]
        chk = (((yy // 16) + (xx // 16)) % 2 * 140 + 60).astype(np.float32)
        cw = F.grid_sample(torch.from_numpy(chk).to(dev)[None, None], grid, mode="bilinear", padding_mode="border",
                           align_corners=False)[0, 0].cpu().numpy()
        pos = G.depth_positions(1, Z, Y, X, f, rng, gen, dev, zc=r["mesh_in_window"])
        xd = G.sample_depth(x, pos)[0].cpu().numpy()
        face0 = rgb(imgs[i][lay], outline(inks[i]))
        face1 = rgb(xw[lay].cpu().numpy(), outline(kw.cpu().numpy()) & inside[0].cpu().numpy())
        gridv = rgb(cw)
        xs0 = common.xsec(imgs[i], Y // 2, 4, r["mesh_in_window"])
        xs1 = common.xsec(xd, Y // 2, 4, r["mesh_in_window"])
        xs = np.concatenate([xs0, np.full((4, X), 255, np.uint8), xs1])
        xs = np.pad(xs, ((0, max(0, Y - xs.shape[0])), (0, 0)), constant_values=255)[:Y]
        sep = np.full((Y, 6, 3), 255, np.uint8)
        tiles.append(np.concatenate([face0, sep, face1, sep, gridv, sep, rgb(xs)], 1))
        tiles.append(np.full((8, tiles[-1].shape[1], 3), 255, np.uint8))
    img = np.concatenate(tiles, 0)
    Image.fromarray(img).resize((img.shape[1] * 2, img.shape[0] * 2), Image.NEAREST).save(common.RESULTS / "flatten_views.png")


def new_aug_fig(a, imgs, inks, info, sel):
    """results/oblique_quality.png: per window, depth cross-sections of the original, oblique sampling (25 degrees),
    the depth warp with ripple, and the quality field; and the face layer of the original vs the quality field."""
    import torch
    from PIL import Image

    from ink9um_train import geom_aug as G

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(9)
    gen = torch.Generator(device=dev).manual_seed(9)
    B, Z, Y, X = imgs.shape
    rows, titles, faces = [], [], []
    geo = G.GeomAugment(G.load_spec(None), seed=1, device=dev)
    import torch.nn.functional as F

    for i in sel:
        r = info[i]
        x = torch.from_numpy(imgs[i]).to(dev).float()[None]
        piv = geo.face_layer(x)
        g3 = G.oblique_grid(1, Z, Y, X, {"tilt_deg": [25.0, 25.0], "wander_deg": 10.0, "wander_len": [48, 160]}, rng,
                            gen, dev, piv)
        xo = F.grid_sample(x[:, None], g3, mode="bilinear", padding_mode="reflection", align_corners=False)[0, 0]
        f = dict(G.DEFAULT["flatten"], ripple_p=1.0, depth_amp=1.5)
        xd = G.sample_depth(x, G.depth_positions(1, Z, Y, X, f, rng, gen, dev, zc=r["mesh_in_window"]))[0]
        lv, _ = geo.levels(x)
        q = dict(G.DEFAULT["quality"], contrast=0.45, offset=0.12)
        xq = G.quality_field(x, q, rng, gen, lv)[0]
        row = Y // 2
        mk = r["mesh_in_window"]
        for vol, t in ((imgs[i], "original"), (xo.cpu().numpy(), "oblique sampling, 25 deg + wander"),
                       (xd.cpu().numpy(), "depth warp with ripple"), (xq.cpu().numpy(), "quality field")):
            rows.append(common.xsec(vol, row, 6, mk, inks[i][row]))
            titles.append(f"{r['part'][:22]}: {t}")
        lay = min(Z - 1, mk + 1)
        faces.append(np.concatenate([rgb(imgs[i][lay], outline(inks[i])), np.full((Y, 6, 3), 255, np.uint8),
                                     rgb(xq[lay].cpu().numpy(), outline(inks[i])), np.full((Y, 6, 3), 255, np.uint8),
                                     rgb(xo[lay].cpu().numpy(), outline(inks[i])), np.full((Y, 6, 3), 255, np.uint8),
                                     rgb(xo[min(Z - 1, lay + 5)].cpu().numpy(), outline(inks[i]))], 1))
        faces.append(np.full((8, faces[-1].shape[1], 3), 255, np.uint8))
    img = common.stack_rows(rows, titles, font_size=11)
    Image.fromarray(img).resize((img.shape[1] * 2, img.shape[0] * 2), Image.NEAREST).save(common.RESULTS / "oblique_quality_xsec.png")
    fimg = np.concatenate(faces, 0)
    Image.fromarray(fimg).resize((fimg.shape[1] * 2, fimg.shape[0] * 2), Image.NEAREST).save(common.RESULTS / "oblique_quality_faces.png")


def ink_fig(a, imgs, inks, sups, info, sel):
    """results/ink_faces.png: per window (Paris 4 bright ink, PHerc0139 dark, PHerc0814 mixed), the written face itself
    (each pixel read at its own face depth, geom_aug.face_map; one grey stretch per window, from the original) as is and
    with the ink's contrast x1.5, x0.5, x0 and x-1 (ink outline red), and the over-retrieval b 4.
    results/ink_xsec.png: depth cross-sections through the row with the most ink: the original, the ink reversed, and
    their difference x4 (mid grey = 0), which must stay inside the band around the face and look like a thin layer.
    Printed per window: the ink's excess profile (noise units, offsets -3..3 from the face) and the change's size."""
    import torch
    from PIL import Image

    from ink9um_train import geom_aug as G

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    B, Z, Y, X = imgs.shape
    cfg = G.load_spec(None)["ink"]
    geo = G.GeomAugment(G.load_spec(None), seed=1, device=dev)
    tiles, rows, titles = [], [], []
    sep = np.full((Y, 6, 3), 255, np.uint8)
    sel = []
    for name in ("sent_w02_fine_01", "test_region_pherc0139-w016", "test_region_pherc0814-46527"):
        cand = [k for k, r in enumerate(info) if r["part"] == name]
        if cand:
            sel.append(max(cand, key=lambda k: inks[k].mean()))
    for i in sel:
        r = info[i]
        x = torch.from_numpy(imgs[i]).to(dev).float()[None]
        ink = torch.from_numpy(inks[i] > 0).to(dev)[None]
        sup = torch.from_numpy(sups[i] > 0).to(dev)[None]
        lv, sd = geo.levels(x)
        fm = G.face_map(x, lv, Z // 2, tuple(cfg["body_window"]), cfg["face_sigma"])
        E, ok = G.ink_profile(x, ink, sup, cfg, fm)
        one = torch.ones(1, Y, X, device=dev)
        views = [x] + [G.ink_contrast(x, ink, sup, g * one, lv, cfg, fm) for g in (1.5, 0.5, 0.0, -1.0)]
        lp = G.lowpass_3d(x, np.array([4.0]), 32, 8)
        at_face = lambda v: G.sample_depth(v, fm[:, None])[0, 0].cpu().numpy()   # noqa: E731
        f0 = at_face(x)
        lo, hi = np.percentile(f0, [1, 99])
        st = lambda a_: (a_ - lo) / max(hi - lo, 1) * 255          # noqa: E731
        ol = outline(inks[i] > 0)
        row_tiles = [rgb(st(at_face(v)), ol) for v in views + [lp]]
        out = row_tiles[0]
        for t in row_tiles[1:]:
            out = np.concatenate([out, sep, t], 1)
        tiles += [out, np.full((8, out.shape[1], 3), 255, np.uint8)]
        rv = views[4][0].cpu().numpy()
        row = int(np.argmax(inks[i].sum(1)))
        lay = int(round(float(fm[0, row].median())))
        diff = 128 + 4 * (rv - imgs[i])
        for vol, t in ((imgs[i], "original"), (rv, "ink reversed (x-1)"), (diff, "difference x4 (grey = 0)")):
            rows.append(common.xsec(vol, row, 6, lay, inks[i][row]))
            titles.append(f"{r['part'][:22]}: {t}  (row {row}, face ~{lay})")
        d = np.abs(rv - imgs[i])
        inner = inks[i] & sups[i]
        ks = np.arange(Z).reshape(-1, 1, 1)
        fmn = fm[0].cpu().numpy()
        out_band = (ks < fmn + cfg["band"][0] - 1) | (ks > fmn + cfg["band"][1] + 1)
        print(r["part"], "face median", round(float(np.median(fmn)), 2), "profile ok", bool(ok[0]),
              "| ink excess by face offset (noise units)", [round(float(e) / float(sd[0]), 2) for e in E[0]],
              "| g -1: mean |change| on the ink (noise units)", round(float(d[:, inner].mean() / float(sd[0])), 2),
              "max", round(float(d[:, inner].max() / float(sd[0])), 2), "| max change beyond the band",
              round(float(d[out_band].max()), 3), flush=True)
    img = np.concatenate(tiles, 0)
    Image.fromarray(img).resize((img.shape[1] * 2, img.shape[0] * 2), Image.NEAREST).save(common.RESULTS / "ink_faces.png")
    img = common.stack_rows(rows, titles, font_size=11)
    Image.fromarray(img).resize((img.shape[1] * 2, img.shape[0] * 2), Image.NEAREST).save(common.RESULTS / "ink_xsec.png")


def scale_fig(a, imgs, inks, info, sel):
    """results/scale_xsec.png: per window, depth cross-sections (through the row with the most ink) of the original and
    of the round-6 axes at their tail ends: voxel size 0.65x / 1.55x (3-D), the sheet's thickness 0.62x / 1.6x (depth
    only), the depth-only blur sigma 2.2 (noise put back), oblique 38 degrees. results/scale_faces.png: the layer in
    front of the mesh as is, at voxel 0.65x, in-plane 0.7x and 1.42x, each with its own (warped) ink outline."""
    import torch
    import torch.nn.functional as F
    from PIL import Image

    from ink9um_train import geom_aug as G

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    B, Z, Y, X = imgs.shape
    geo = G.GeomAugment(G.load_spec(None), seed=1, device=dev)
    rows, titles, faces = [], [], []
    sep = np.full((Y, 6, 3), 255, np.uint8)

    def scaled(x, k, s_xy, s_z):
        g3, g2 = G.scale3d_grid([s_xy], Z, Y, X, dev, (Z - 1) / 2, s_z=[s_z])
        zpos = ((g3[..., 2] + 1) * Z - 1) / 2
        out = G.sample_depth(F.grid_sample(x, g2, mode="bilinear", padding_mode="reflection", align_corners=False),
                             G.reflect_depth(zpos, Z))                  # as GeomAugment.flatten: mirrored past the ends
        kw = F.grid_sample(k, g2, mode="nearest", padding_mode="reflection", align_corners=False)[0, 0] > 0.5
        return out, kw

    for i in sel:
        r = info[i]
        x = torch.from_numpy(imgs[i]).to(dev).float()[None]
        k = torch.from_numpy(inks[i].astype(np.float32)).to(dev)[None, None]
        _, sd = geo.levels(x)
        row = int(np.argmax(inks[i].sum(1)))
        mk = r["mesh_in_window"]
        views = [("original", x[0].cpu().numpy(), inks[i])]
        for name, sxy, sz in (("voxel 0.65x", 0.65, 0.65), ("voxel 1.55x", 1.55, 1.55), ("thickness 0.62x", 1.0, 0.62),
                              ("thickness 1.6x", 1.0, 1.6)):
            o, kw = scaled(x, k, sxy, sz)
            views.append((name, o[0].cpu().numpy(), kw.cpu().numpy()))
        views.append(("depth blur sigma 2.2, noise kept", G.depth_psf(x, 2.2, float(sd[0]), geo.gen)[0].cpu().numpy(), inks[i]))
        g3 = G.oblique_grid(1, Z, Y, X, G.DEFAULT["oblique"], np.random.default_rng(3), geo.gen, dev, geo.face_layer(x),
                            tilt=np.array([38.0]))
        views.append(("oblique 38 deg", F.grid_sample(x[:, None], g3, mode="bilinear", padding_mode="reflection",
                                                      align_corners=False)[0, 0].cpu().numpy(), inks[i]))
        for name, vol, kk in views:
            rows.append(common.xsec(vol, row, 6, mk, kk[row]))
            titles.append(f"{r['part'][:22]}: {name}")
        lay = min(Z - 1, mk + 1)
        tiles = [rgb(imgs[i][lay], outline(inks[i]))]
        for sxy, sz in ((0.65, 0.65), (0.7, 1.0), (1.42, 1.0)):
            o, kw = scaled(x, k, sxy, sz)
            tiles.append(rgb(o[0, lay].cpu().numpy(), outline(kw.cpu().numpy())))
        out = tiles[0]
        for t in tiles[1:]:
            out = np.concatenate([out, sep, t], 1)
        faces += [out, np.full((8, out.shape[1], 3), 255, np.uint8)]
    img = common.stack_rows(rows, titles, font_size=11)
    Image.fromarray(img).resize((img.shape[1] * 2, img.shape[0] * 2), Image.NEAREST).save(common.RESULTS / "scale_xsec.png")
    fimg = np.concatenate(faces, 0)
    Image.fromarray(fimg).resize((fimg.shape[1] * 2, fimg.shape[0] * 2), Image.NEAREST).save(common.RESULTS / "scale_faces.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mini", required=True)
    ap.add_argument("--only", default=None, help="comma list of figures: contact, flatten, new, ink, scale")
    a = ap.parse_args()
    common.RESULTS.mkdir(exist_ok=True)
    imgs, inks, sups, info, sel = pick(a.mini)
    only = set(a.only.split(",")) if a.only else {"contact", "flatten", "new", "ink", "scale"}
    if "contact" in only:
        contact_fig(a, imgs, inks, info, sel)
    if "flatten" in only:
        flatten_fig(a, imgs, inks, info, sel)
    if "new" in only:
        new_aug_fig(a, imgs, inks, info, sel)
    if "ink" in only:
        ink_fig(a, imgs, inks, sups, info, sel)
    if "scale" in only:
        scale_fig(a, imgs, inks, info, sel)
    print("figures in", common.RESULTS)


if __name__ == "__main__":
    main()
