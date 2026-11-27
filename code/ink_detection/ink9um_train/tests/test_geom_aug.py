"""geom_aug on synthetic windows (CPU; the real-data checks are experiments/contact_flatten_aug/verify_*.py): the
normalisation constants from a histogram equal the workers' exactly, the contact composite leaves the written sheet
exactly as it was and changes nothing when the donor is placed beyond the window, the batch step leaves the labels,
the identity warp is the identity, warped windows stay registered to their warped labels, and specs are checked."""
import numpy as np
import pytest
import torch

from ink9um_train import augment, geom_aug as G

Z, Y, X = 17, 48, 48


def sheet_stack(rng, n, body=(4, 8), ink_rows=None, air=30.0, pap=150.0, noise=3.0):
    """n windows (n, Z, Y, X): air with noise, a sheet over layers body[0]..body[1] (the face falls after body[1]),
    optional ink (+25 on the face layer) on the rows ink_rows."""
    v = air + noise * rng.standard_normal((n, Z, Y, X))
    v[:, body[0]:body[1] + 1] += pap - air
    v[:, body[1] + 1] += 0.5 * (pap - air)                      # the half-level face layer
    if ink_rows is not None:
        v[:, body[1] + 1, ink_rows] += 25
    return np.clip(np.rint(v), 1, 255).astype(np.uint8)


def test_constants_from_counts_match_the_workers():
    rng = np.random.default_rng(0)
    for _ in range(20):
        w = sheet_stack(rng, 1)[0]
        cnt = np.bincount(w.ravel(), minlength=256)
        assert G.constants_from_counts(cnt) == augment.normalization_constants(w)
    flat = np.full((Z, 8, 8), 77, np.uint8)                     # the degenerate-MAD fallback
    assert G.constants_from_counts(np.bincount(flat.ravel(), minlength=256)) == augment.normalization_constants(flat)


def test_contact_keeps_the_written_sheet_and_far_donor_is_a_no_op():
    rng = np.random.default_rng(1)
    x = torch.from_numpy(sheet_stack(rng, 2, ink_rows=slice(10, 20))).float()
    d = torch.from_numpy(sheet_stack(rng, 2, body=(5, 9))).float()
    geo = G.GeomAugment(G.load_spec(None), seed=0, device="cpu")
    lv, sd = geo.levels(x)
    cfg = G.load_spec(None)["contact"]
    gen = torch.Generator().manual_seed(0)
    gap = torch.full((2, Y, X), 0.3)
    out, inf = G.contact_front(x, d, Z // 2, gap=gap, cover=torch.ones(2, Y, X), levels_x=lv, levels_d=lv, cfg=cfg,
                               seam=torch.full((2,), 0.5), noise_sd=sd, gen=gen)
    ks = torch.arange(Z).view(1, Z, 1, 1).float()
    protect = ks <= inf["face_raw"][:, None].floor()
    assert torch.equal(out[protect], x[protect])                # the written sheet, ink included, exactly
    assert (inf["face_raw"] >= 8.5).all() and (inf["face_raw"] <= 10.5).all()
    assert float((out - x)[:, 11:14].mean()) > 40               # the donor's papyrus right in front of the face
    far, _ = G.contact_front(x, d, Z // 2, gap=torch.full((2, Y, X), Z + 20.0), cover=torch.ones(2, Y, X),
                             levels_x=lv, levels_d=lv, cfg=cfg)
    assert torch.equal(far, x)                                   # no neighbour in the window: nothing changes


def batch(rng, n=4, ink=None):
    imgs = sheet_stack(rng, n, ink_rows=slice(10, 20))
    inks = np.zeros((n, Y, X), bool) if ink is None else ink
    if ink is None:
        inks[:, 10:20] = True
    const = torch.tensor([augment.normalization_constants(w) for w in imgs], dtype=torch.float64)
    return {"image_u8": torch.from_numpy(imgs)[:, None], "norm_const": const,
            "valid_box": torch.tensor([[0, Z, 0, Y, 0, X]] * n),
            "ink_slabs": torch.from_numpy(np.repeat(inks[:, None].astype(np.uint8), 3, 1)),
            "sup_slabs": torch.ones(n, 3, Y, X, dtype=torch.uint8)}, imgs, inks


def test_batch_step_keeps_labels_and_recomputes_constants():
    rng = np.random.default_rng(2)
    b, imgs, inks = batch(rng)
    ink0, sup0 = b["ink_slabs"].clone(), b["sup_slabs"].clone()
    G.GeomAugment(G.load_spec({"flatten": None, "oblique": None, "quality": None, "ink": None, "lowpass": None, "all": {"clean_p": 0.0},
                               "contact": {"p_front": 1.0, "p_back": 1.0}}), seed=1, device="cpu")(b)
    assert torch.equal(b["ink_slabs"], ink0) and torch.equal(b["sup_slabs"], sup0)
    new = b["image_u8"][:, 0].numpy()
    assert not np.array_equal(new, imgs)
    for i in range(len(new)):
        assert tuple(float(v) for v in b["norm_const"][i]) == augment.normalization_constants(new[i])


def test_identity_warp_and_registration():
    rng = np.random.default_rng(3)
    b, imgs, inks = batch(rng)
    ident = G.load_spec({"contact": None, "oblique": None, "quality": None, "ink": None, "lowpass": None, "all": {"clean_p": 0.0},
                         "flatten": {"p": 1.0, "aniso": [1.0, 1.0], "shear": 0.0, "elastic_p": 0.0, "band_p": 0.0, "voxel_p": 0.0,
                                     "inplane_p": 0.0, "thickness_p": 0.0,
                                     "depth_p": 0.0}})
    G.GeomAugment(ident, seed=2, device="cpu")(b)
    assert torch.equal(b["image_u8"][:, 0], torch.from_numpy(imgs))
    ink = np.zeros((4, Y, X), bool)
    ink[:, 12:30, 8:20] = True
    enc = np.where(ink[:, None], 200, 40).astype(np.uint8).repeat(Z, 1)
    b2 = {"image_u8": torch.from_numpy(enc)[:, None], "norm_const": torch.zeros(4, 4, dtype=torch.float64),
          "valid_box": torch.tensor([[0, Z, 0, Y, 0, X]] * 4),
          "ink_slabs": torch.from_numpy(np.repeat(ink[:, None].astype(np.uint8), 3, 1)),
          "sup_slabs": torch.ones(4, 3, Y, X, dtype=torch.uint8)}
    G.GeomAugment(G.load_spec({"contact": None, "oblique": None, "quality": None, "ink": None, "lowpass": None, "all": {"clean_p": 0.0},
                               "flatten": {"p": 1.0, "elastic_p": 1.0, "band_p": 1.0, "depth_p": 0.0, "voxel_p": 0.0,
                                           "inplane_p": 0.0, "thickness_p": 0.0}}),
                  seed=3, device="cpu")(b2)
    read = b2["image_u8"][:, 0, Z // 2] > 120
    sup = b2["sup_slabs"][:, 0] > 0
    assert float((read == (b2["ink_slabs"][:, 0] > 0))[sup].float().mean()) > 0.98
    assert bool(sup.all())                                       # reflection padding: the supervision stays everywhere


def test_spec_checks():
    assert set(G.load_spec(None)) >= {"ink", "contact", "lowpass", "oblique", "flatten", "quality", "all"}
    assert G.load_spec('{"flatten": null}')["flatten"] is None
    with pytest.raises(ValueError):
        G.load_spec({"contact": {"p_side": 1}})
    with pytest.raises(ValueError):
        G.load_spec({"warp": {}})


def test_oblique_keeps_the_face_layer_and_slants_the_rest():
    gen = torch.Generator().manual_seed(4)
    rng = np.random.default_rng(4)
    xx = np.arange(X, dtype=np.float32)
    v = np.broadcast_to((100 + 60 * np.sin(2 * np.pi * xx / 16))[None, None, None], (1, Z, Y, X)).copy()
    v += np.arange(Z, dtype=np.float32)[None, :, None, None]     # depth tells layers apart
    x = torch.from_numpy(v)
    cfg = {"tilt_deg": [20.0, 20.0], "wander_deg": 0.0, "wander_len": [48, 48]}
    grid = G.oblique_grid(1, Z, Y, X, cfg, rng, gen, "cpu", np.array([9.0]))
    out = torch.nn.functional.grid_sample(x[:, None], grid, mode="bilinear", padding_mode="reflection",
                                          align_corners=False)[:, 0]
    assert torch.allclose(out[0, 9], x[0, 9], atol=1e-3)          # the face layer: exactly where it was
    u = grid[0, 13, Y // 2, X // 2] - grid[0, 9, Y // 2, X // 2]  # 4 layers further: displaced by 4 sin(20 deg)
    shift = torch.hypot(u[0] * X / 2, u[1] * Y / 2)
    assert abs(float(shift) - 4 * np.sin(np.deg2rad(20))) < 1e-3
    assert abs(float(u[2] * Z / 2) - 4 * np.cos(np.deg2rad(20))) < 1e-3


def test_quality_keeps_labels_and_empty_voxels():
    rng = np.random.default_rng(5)
    b, imgs, inks = batch(rng)
    b["image_u8"][0, 0, :, :4] = 0                               # outside the volume
    b["valid_box"][0] = torch.tensor([0, Z, 0, Y, 4, X])
    ink0 = b["ink_slabs"].clone()
    G.GeomAugment(G.load_spec({"contact": None, "oblique": None, "flatten": None, "ink": None, "lowpass": None, "all": {"clean_p": 0.0},
                               "quality": {"p": 1.0}}), seed=5, device="cpu")(b)
    assert torch.equal(b["ink_slabs"], ink0)
    assert int(b["image_u8"][0, 0, :, :4].max()) == 0
    new = b["image_u8"][:, 0].float().numpy()
    corr = np.corrcoef(new.ravel(), imgs.astype(np.float32).ravel())[0, 1]
    assert 0.9 < corr < 1.0                                      # changed, and still the same window


def scale_only(**kw):
    f = {"p": 0.0, "depth_p": 0.0, "voxel_p": 0.0, "inplane_p": 0.0, "thickness_p": 0.0}
    f.update(kw)
    return G.load_spec({"contact": None, "oblique": None, "quality": None, "ink": None, "lowpass": None,
                        "all": {"clean_p": 0.0}, "flatten": f})


def encoded(ink):
    enc = np.where(ink[:, None], 200, 40).astype(np.uint8).repeat(Z, 1)
    n = len(ink)
    return {"image_u8": torch.from_numpy(enc)[:, None], "norm_const": torch.zeros(n, 4, dtype=torch.float64),
            "valid_box": torch.tensor([[0, Z, 0, Y, 0, X]] * n),
            "ink_slabs": torch.from_numpy(np.repeat(ink[:, None].astype(np.uint8), 3, 1)),
            "sup_slabs": torch.ones(n, 3, Y, X, dtype=torch.uint8)}


def test_voxel_scale_keeps_labels_registered_and_supervised():
    ink = np.zeros((4, Y, X), bool)
    ink[:, 12:30, 8:20] = True
    for s_ in (0.65, 1.55):
        b = encoded(ink)
        G.GeomAugment(scale_only(voxel_p=1.0, voxel=[s_, s_], voxel_tail=[s_, s_]), seed=6, device="cpu")(b)
        read = b["image_u8"][:, 0, Z // 2] > 120
        lab = b["ink_slabs"][:, 0] > 0
        assert float((read == lab).float().mean()) > 0.98
        sup = b["sup_slabs"][:, 0] > 0
        if s_ > 1:
            assert bool(sup.all())                                       # zoomed in: every pixel is real papyrus
        else:                                                            # zoomed out: the mirrored ring unsupervised
            assert abs(float(sup.float().mean()) - s_ ** 2) < 0.08
            assert bool(sup[:, Y // 2, X // 2].all()) and not bool(sup[:, 0, 0].any())
        assert abs(float(lab.float().mean()) - float(ink.mean()) * (s_ ** 2 if s_ > 1 else 1)) < 0.2  # resized, not lost


def test_thickness_and_inplane_scales_are_decoupled():
    rng = np.random.default_rng(12)
    imgs = sheet_stack(rng, 4)                                          # the sheet on layers 4-8, face at 9
    thick = lambda v: ((v.astype(np.float32) > 90).sum(1)).mean()        # noqa: E731  layers of papyrus per column
    ink = np.zeros((4, Y, X), bool)
    ink[:, 12:30, 8:20] = True
    b = encoded(ink)
    b["image_u8"] = torch.from_numpy(imgs)[:, None]
    G.GeomAugment(scale_only(thickness_p=1.0, thickness=[1.6, 1.6], thickness_tail=[1.6, 1.6]), seed=7, device="cpu")(b)
    assert thick(b["image_u8"][:, 0].numpy()) > thick(imgs) + 1.5          # a thicker sheet (5.5 -> ~7.5 layers)
    assert torch.equal(b["ink_slabs"][:, 0] > 0, torch.from_numpy(ink))   # in-plane: untouched
    b = encoded(ink)
    b["image_u8"] = torch.from_numpy(imgs)[:, None]
    G.GeomAugment(scale_only(inplane_p=1.0, inplane=[1.4, 1.4], inplane_tail=[1.4, 1.4]), seed=8, device="cpu")(b)
    assert abs(thick(b["image_u8"][:, 0].numpy()) - thick(imgs)) < 0.3   # depth: the same sheet
    assert float((b["ink_slabs"][:, 0] > 0).float().mean()) > 1.5 * float(ink.mean())   # the writing larger


def test_depth_zoom_out_mirrors_past_the_window_ends():
    pos = torch.tensor([-2.0, 0.0, 7.5, 16.0, 18.0, 33.0])
    assert torch.allclose(G.reflect_depth(pos, 17), torch.tensor([2.0, 0.0, 7.5, 16.0, 14.0, 1.0]))
    rng = np.random.default_rng(15)
    b = encoded(np.zeros((2, Y, X), bool))
    b["image_u8"] = torch.from_numpy(sheet_stack(rng, 2))[:, None]
    G.GeomAugment(scale_only(thickness_p=1.0, thickness=[0.62, 0.62], thickness_tail=[0.62, 0.62]), seed=11, device="cpu")(b)
    v = b["image_u8"][:, 0].float()
    assert float((v[:, 0] - v[:, 1]).abs().mean()) > 1.0                  # the end layers are not one layer repeated


def test_tiered_draws_stay_in_their_ranges():
    rng = np.random.default_rng(13)
    core = G.draw_tiered(rng, np.zeros(2000, bool), [0.8, 1.25], [0.65, 1.55])
    tail = G.draw_tiered(rng, np.ones(2000, bool), [0.8, 1.25], [0.65, 1.55])
    assert core.min() >= 0.8 and core.max() <= 1.25
    assert tail.min() >= 0.65 and tail.max() <= 1.55 and not ((tail > 0.8) & (tail < 1.25)).any()
    assert 0.3 < (tail < 1).mean() < 0.7                                   # both sides, by their log widths
    tilt = G.draw_tiered(rng, np.ones(500, bool), [0.0, 25.0], [25.0, 38.0], log=False)
    assert tilt.min() >= 25.0 and tilt.max() <= 38.0


def test_plan_caps_the_strong_draws():
    B = 64
    allp = {"contact": {"p_front": 1.0}, "lowpass": {"p": 1.0, "b_tail_p": 1.0, "psf_p": 1.0, "psf_tail_p": 1.0},
            "oblique": {"p": 1.0, "tilt_tail_p": 1.0},
            "flatten": {"voxel_p": 1.0, "voxel_tail_p": 1.0, "inplane_p": 1.0, "inplane_tail_p": 1.0,
                        "thickness_p": 1.0, "thickness_tail_p": 1.0}}
    box = torch.tensor([[0, Z, 0, Y, 0, X]] * B)
    for cap in (2, None):
        geo = G.GeomAugment(G.load_spec({**allp, "all": {"clean_p": 0.0, "max_strong": cap}}), seed=9, device="cpu")
        geo.allowed = np.ones(B, bool)
        plan = geo.make_plan(B, (B, Z, Y, X), box)
        n = sum(plan["strong"][k].astype(int) for k in geo.STRONG_AXES)
        if cap is None:
            assert (n == len(geo.STRONG_AXES)).all()
        else:
            assert (n == 2).all() and plan["strong"]["contact"].all()     # contact kept, one other
            assert all(plan["apply"][k].all() for k in geo.STRONG_AXES)   # the rest still apply, from their cores


def test_depth_psf_blurs_depth_and_keeps_the_noise():
    rng = np.random.default_rng(14)
    x = torch.from_numpy(sheet_stack(rng, 2, noise=3.0)).float()
    out = G.depth_psf(x, 2.0, 3.0, torch.Generator().manual_seed(1))
    air = (slice(None), slice(13, 17))                                    # air in front: only noise there
    assert abs(float(out[air].std()) / float(x[air].std()) - 1) < 0.2     # the noise level stays
    edge = lambda v: float((v[:, 9] - v[:, 10]).abs().mean())             # noqa: E731  the face's step
    assert edge(out) < 0.7 * edge(x)                                      # the face is blurred in depth
    assert torch.allclose(out.mean((1,)), x.mean((1,)), atol=8)           # nothing moves in-plane


def test_ink_contrast_identity_reversal_and_locality():
    rng = np.random.default_rng(7)
    imgs = sheet_stack(rng, 2, ink_rows=slice(18, 30))              # ink: +25 on the face layer (9), rows 18-29
    x = torch.from_numpy(imgs).float()
    ink = torch.zeros(2, Y, X, dtype=torch.bool)
    ink[:, 18:30] = True
    sup = torch.ones(2, Y, X, dtype=torch.bool)
    cfg = G.load_spec(None)["ink"]
    lv, sd = G.GeomAugment(G.load_spec(None), seed=0, device="cpu").levels(x)
    one = torch.ones(2, Y, X)
    same = G.ink_contrast(x, ink, sup, one, lv, cfg, np.array([9.0, 9.0]))
    assert torch.equal(same, x)                                          # g = 1: identity
    rev = G.ink_contrast(x, ink, sup, -one, lv, cfg, np.array([9.0, 9.0]))
    c0 = float(x[:, 9, 21:27].mean() - x[:, 9, 38:44].mean())
    c1 = float(rev[:, 9, 21:27].mean() - rev[:, 9, 38:44].mean())
    assert c0 > 15 and c1 < -0.5 * c0                                    # the ink's contrast reversed
    assert torch.equal(rev[:, :5], x[:, :5]) and torch.equal(rev[:, 13:], x[:, 13:])   # outside the band: untouched
    assert torch.equal(rev[:, :, 40:], x[:, :, 40:])                     # far from the ink: untouched
    # the texture inside the stroke stays: the change is smooth (only the ink's mean excess moves)
    d = (rev - x)[:, 9, 21:27, 10:38]
    assert float(d.std()) < 0.2 * float(d.abs().mean())
    hpx = lambda v: v - G.blur_yx(v[:, None], 2.0)[:, 0]                # noqa: E731
    assert abs(float(hpx(rev[:, 9])[:, 22:26].std()) / float(hpx(x[:, 9])[:, 22:26].std()) - 1) < 0.1


def test_ink_contrast_follows_the_face_not_the_layer():
    """A sheet whose face steps by 3 layers between the ink rows and the rest: the per-layer comparison would read the
    step as ink contrast; aligned to the face, ink-free papyrus gives no excess, so g = -1 changes almost nothing."""
    rng = np.random.default_rng(11)
    v = sheet_stack(rng, 1).astype(np.float32)                          # face at 9 everywhere
    w = sheet_stack(rng, 1, body=(7, 11)).astype(np.float32)            # face at 12
    v[:, :, 16:32] = w[:, :, 16:32]                                     # rows 16-31: the sheet 3 layers higher
    x = torch.from_numpy(v)
    ink = torch.zeros(1, Y, X, dtype=torch.bool)
    ink[:, 18:30] = True                                                # labelled, but no ink in the image
    sup = torch.ones(1, Y, X, dtype=torch.bool)
    cfg = G.load_spec(None)["ink"]
    lv, sd = G.GeomAugment(G.load_spec(None), seed=0, device="cpu").levels(x)
    face = torch.full((1, Y, X), 9.0)
    face[:, 16:32] = 12.0
    out = G.ink_contrast(x, ink, sup, -torch.ones(1, Y, X), lv, cfg, face)
    assert float((out - x).abs()[:, :, 20:28].mean()) < 1.5 * float(sd[0])  # noise-level, not the 120-level step


def test_ink_contrast_only_on_supervised_ink_and_only_with_enough_of_it():
    rng = np.random.default_rng(8)
    x = torch.from_numpy(sheet_stack(rng, 1, ink_rows=slice(18, 30))).float()
    ink = torch.zeros(1, Y, X, dtype=torch.bool)
    ink[:, 18:30] = True
    sup = torch.ones(1, Y, X, dtype=torch.bool)
    sup[:, :, :10] = False                                              # an unsupervised strip across the ink
    cfg = G.load_spec(None)["ink"]
    lv, _ = G.GeomAugment(G.load_spec(None), seed=0, device="cpu").levels(x)
    out = G.ink_contrast(x, ink, sup, -torch.ones(1, Y, X), lv, cfg, np.array([9.0]))
    d = (out - x).abs().amax(1)[0]
    assert float(d[18:30, :6].max()) == 0.0                             # unsupervised ink: not edited
    assert float(d[21:27, 14:].min()) > 20                              # supervised ink: reversed (+25 -> about -25)
    few = torch.zeros_like(ink)
    few[:, 20:26, 20:26] = True                                         # 36 px: below min_px
    assert torch.equal(G.ink_contrast(x, few, sup, -torch.ones(1, Y, X), lv, cfg, np.array([9.0])), x)


def test_lowpass_identity_and_smoothing():
    rng = np.random.default_rng(9)
    x = torch.from_numpy(sheet_stack(rng, 2)).float()
    same = G.lowpass_3d(x, np.array([1e-6, 1e-6]), 8, 4)
    assert float((same - x).abs().max()) < 1e-2
    lp = G.lowpass_3d(x, np.array([8.0, 8.0]), 8, 4)
    hp = lambda v: (v[:, :, 1:] - v[:, :, :-1]).abs().mean()            # noqa: E731
    assert float(hp(lp)) < 0.5 * float(hp(x))
