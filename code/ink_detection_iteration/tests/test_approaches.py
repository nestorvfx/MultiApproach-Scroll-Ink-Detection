"""The approaches' arithmetic (no GPU): the 9 µm engine's scatter-add equals the official per-window loop, the views
invert exactly, ranks and A's decoy cut."""
import numpy as np
import pytest
import torch

from ink_iter import approaches, ink9um_infer


def test_scatter_add_equals_the_per_window_loop():
    rng = np.random.default_rng(0)
    H, W, P, stride = 50, 70, 16, 8
    corners = [(y, x) for y in range(0, H, stride) for x in range(0, W, stride)]
    vals = torch.from_numpy(rng.random((len(corners), P, P)).astype(np.float32))
    ref = torch.zeros((H, W))
    for (y, x), v in zip(corners, vals):                     # the official loop: only the window's part in the image
        vh, vw = min(P, H - y), min(P, W - x)
        ref[y:y + vh, x:x + vw] += v[:vh, :vw]
    acc = torch.zeros((H + P) * (W + P))
    ink9um_infer.accumulate(acc, torch.tensor(corners), vals, W + P)
    assert torch.allclose(acc.view(H + P, W + P)[:H, :W], ref, atol=1e-5)


def _official_normalize_robust(image):
    """vesuvius.image_proc.intensity.normalization.normalize_robust (villa 542c6dea), no mask, as numpy runs it."""
    arr = np.asarray(image).astype(np.float32, copy=True)
    valid = arr.reshape(-1)
    std_pre = float(np.std(valid))
    lo, hi = float(np.percentile(valid, 1.0)), float(np.percentile(valid, 99.0))
    np.clip(arr, lo, hi, out=arr)
    valid = arr.reshape(-1)
    med = float(np.median(valid))
    scaled = 1.4826 * float(np.median(np.abs(valid - med)))
    if not np.isfinite(scaled) or scaled < 1e-6:
        scaled = next((c for c in (abs(std_pre), abs(hi - lo) / 2.0) if c >= 1e-6), 1.0)
    arr -= med
    arr /= scaled
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def test_gpu_normalisation_is_the_official_one():
    rng = np.random.default_rng(3)
    w = rng.integers(0, 256, (6, 5, 16, 16), dtype=np.uint8)
    w[1] = (rng.random((5, 16, 16)) * 40 + 100).astype(np.uint8)        # a narrow band of values
    w[2, :, :, 8:] = 0                                                  # half zero padding (an edge window)
    w[3] = 0                                                            # empty: MAD 0, std 0 -> scale 1
    w[4] = 7                                                            # constant
    w[5, :, :12] = 0                                                    # mostly padding: the MAD falls back
    got = ink9um_infer.normalize_robust(torch.from_numpy(w)).numpy()
    for i in range(len(w)):
        assert np.allclose(got[i], _official_normalize_robust(w[i]), atol=1e-4, rtol=1e-4), i


def test_windows_are_cut_as_the_official_reader_pads_them():
    rng = np.random.default_rng(4)
    vol = rng.integers(1, 256, (3, 20, 30), dtype=np.uint8)
    P = 8
    slab = torch.zeros((3, 20 + P, 30 + P), dtype=torch.uint8)
    slab[:, :20, :30] = torch.from_numpy(vol)
    yx = torch.tensor([[0, 0], [16, 26], [5, 3]])
    win = ink9um_infer.gather(slab, yx, P).numpy()
    for (y, x), w in zip(yx.tolist(), win):
        ref = np.zeros((3, P, P), np.uint8)
        part = vol[:, y:y + P, x:x + P]
        ref[:, :part.shape[1], :part.shape[2]] = part
        assert np.array_equal(w, ref)


@pytest.mark.parametrize("view", ["base", "rot180", "flipx", "transpose"])
def test_symmetry_views_invert_exactly(view):
    vol = np.random.default_rng(1).integers(0, 255, (5, 12, 9), dtype=np.uint8)
    v2, m2, K2, inv = ink9um_infer.transform(view, vol, np.ones((12, 9), bool), 2, "cpu")
    assert K2 == 2 and np.array_equal(inv(v2[2].astype(np.float32)), vol[2].astype(np.float32))


def test_resampling_views_keep_the_surface_layer_and_grid():
    if not torch.cuda.is_available():                        # half-precision trilinear runs on the GPU
        pytest.skip("no GPU")
    vol = np.zeros((33, 40, 50), np.uint8)
    for view, K2 in (("xy0.7", 16), ("rs1.25_0.8", 20)):
        v2, m2, k, inv = ink9um_infer.transform(view, vol, np.ones((40, 50), bool), 16, "cuda")
        assert k == K2 and inv(np.zeros(m2.shape, np.float32)).shape == (40, 50)


def test_d1_views_gamma_zblur_sharp_shear():
    """The views added for approach D1's evaluation (its training's contrast, depth point spread and tilt)."""
    rng = np.random.default_rng(2)
    vol = rng.integers(0, 256, (9, 16, 20), dtype=np.uint8)
    vol[0, 0, 0] = 255
    mask = np.ones((16, 20), bool)
    for view in ("gamma1", "zblur0.01", "sharp0", "shx0", "shy0"):              # the identity settings
        v2, m2, K2, inv = ink9um_infer.transform(view, vol, mask, 4, "cpu")
        assert K2 == 4 and np.array_equal(v2, vol), view
    g = ink9um_infer.transform("gamma2", vol, mask, 4, "cpu")[0]
    assert g[vol == 255].min() == 255 and (g <= vol).all()                       # darker below white
    flat = np.full((9, 16, 20), 7, np.uint8)
    flat[4] = 200
    z = ink9um_infer.transform("zblur1", flat, mask, 4, "cpu")[0]
    assert z[4, 0, 0] < 200 and z[3, 0, 0] > 7 and z[3, 0, 0] == z[5, 0, 0]       # spread to both neighbours
    assert int(z.astype(int).sum()) == pytest.approx(int(flat.astype(int).sum()), rel=0.01)
    sh = ink9um_infer.transform("sharp1", vol, mask, 4, "cpu")[0]
    assert sh.std() >= vol.std()                                                 # edges strengthened
    ramp = np.tile(np.arange(20, dtype=np.uint8) * 10, (9, 16, 1))
    s45 = ink9um_infer.transform("shx45", ramp, mask, 4, "cpu")[0]
    assert np.array_equal(s45[4], ramp[4])                                       # the surface layer stays
    assert s45[5, 0, 10] == ramp[5, 0, 9] and s45[3, 0, 10] == ramp[3, 0, 11]    # deeper layers lean by 1 px
    sy = ink9um_infer.transform("shy45", ramp.transpose(0, 2, 1).copy(), np.ones((20, 16), bool), 4, "cpu")[0]
    assert sy[6, 10, 0] == ramp[6, 0, 8]


def test_flatten_warp_views_are_inverted_on_the_map():
    """The in-plane warps (rotation, stretch, shear, elastic, a flatten draw, the moved grid): a layer of the warped
    volume, taken back by the view's inverse, is the original layer (bilinear twice on a smooth pattern); the mask
    comes back too. The depth and intensity views at their identity settings change nothing."""
    L, H, W, K = 7, 90, 110, 3
    yy, xx = np.mgrid[0:H, 0:W]
    layer = (128 + 90 * np.sin(xx / 9.0) * np.cos(yy / 11.0)).astype(np.float32)
    vol = np.repeat(np.round(layer)[None], L, 0).astype(np.uint8)
    mask = np.ones((H, W), bool)
    inner = (slice(12, H - 12), slice(12, W - 12))
    for view in ("ra22.5", "ra45", "ra67.5", "an1.2_0.85", "an0.85_1.2", "skx0.15", "sky0.15", "el20_1", "el40_2",
                 "fw1", "fw2", "sft16"):
        v2, m2, K2, inv = ink9um_infer.transform(view, vol, mask, K, "cpu")
        assert K2 == K and v2.shape[1:] == m2.shape, view
        back = inv(v2[K].astype(np.float32))
        assert back.shape == (H, W), view
        err = np.abs(back[inner] - vol[K][inner].astype(np.float32))
        assert err.mean() < 1.5 and err.max() < 12, (view, err.mean(), err.max())
        assert inv(m2.astype(np.float32))[inner].min() > 0.99, view
    f1, f2 = ink9um_infer._field(50, 60, 8, 7), ink9um_infer._field(50, 60, 8, 7)
    assert np.array_equal(f1, f2) and abs(float(f1.std()) - 1) < 1e-3                      # fixed by the seed
    rng = np.random.default_rng(4)
    noisy = rng.integers(1, 256, (L, 40, 50), dtype=np.uint8)
    m = np.ones((40, 50), bool)
    for view in ("dw0_1", "rip0_32", "ob30_0", "lr1", "gi1"):
        assert np.array_equal(ink9um_infer.transform(view, noisy, m, K, "cpu")[0], noisy), view
    pg = ink9um_infer.transform("pg0.000001", noisy, m, K, "cpu")[0]
    assert int(np.abs(pg.astype(int) - noisy.astype(int)).max()) <= 1
    smooth = ink9um_infer.transform("pg3", noisy, m, K, "cpu")[0]
    assert smooth.std() < noisy.std()                                                     # a low-pass
    ramp = np.repeat(np.arange(L, dtype=np.uint8)[:, None, None] * 30, 40, 1).repeat(50, 2)
    dw = ink9um_infer._depth_warp(ramp, np.full((40, 50), 1.0, np.float32), "cpu")
    assert np.array_equal(dw[2], ramp[3]) and np.array_equal(dw[L - 1], ramp[L - 1])        # read one layer deeper
    ob = ink9um_infer.transform("ob90_45", vol, mask, K, "cpu")[0]                           # 90 deg: along +y
    assert np.array_equal(ob[K], vol[K]) and ob[K + 1, 40, 30] == vol[K + 1, 39, 30]


def test_wide_search_views():
    """Composition inverts in reverse order; the depth, noise, gain and contrast views keep the no-data voxels."""
    L, H, W, K = 7, 60, 80, 3
    yy, xx = np.mgrid[0:H, 0:W]
    layer = np.round(128 + 90 * np.sin(xx / 9.0) * np.cos(yy / 11.0)).astype(np.uint8)
    vol = np.repeat(layer[None], L, 0)
    mask = np.ones((H, W), bool)
    for view in ("transpose*xy1.3", "rot90*el20_1", "flipy*ra30"):
        v2, m2, K2, inv = ink9um_infer.transform(view, vol, mask, K, "cpu")
        back = inv(v2[K2].astype(np.float32))
        assert back.shape == (H, W)
        err = np.abs(back[10:-10, 10:-10] - layer[10:-10, 10:-10].astype(np.float32))
        assert err.mean() < 2.0, (view, err.mean())
    ramp = np.repeat(np.arange(L, dtype=np.uint8)[:, None, None] * 30 + 5, H, 1).repeat(W, 2)
    zs = ink9um_infer.transform("zs0.5", ramp, mask, K, "cpu")[0]
    assert zs[2, 0, 0] == 80                                                              # between layers 2 and 3
    zr, _, Kr, _ = ink9um_infer.transform("zr", ramp, mask, K, "cpu")
    assert Kr == L - 1 - K and np.array_equal(zr[0], ramp[L - 1])
    holes = ramp.copy()
    holes[:, :5] = 0
    for view in ("nz4_1", "il0.2_1", "gr0.2_1", "inv", "eq", "med3"):
        v = ink9um_infer.transform(view, holes, mask, K, "cpu")[0]
        assert v.shape == holes.shape, view
        if view != "med3":                                     # the median mixes values across the hole's edge
            assert (v[:, :5] == 0).all(), view
    assert np.array_equal(ink9um_infer.transform("nz4_1", holes, mask, K, "cpu")[0],
                          ink9um_infer.transform("nz4_1", holes, mask, K, "cpu")[0])           # fixed by the seed
    inv = ink9um_infer.transform("inv", ramp, mask, K, "cpu")[0]
    assert int(inv[0, 0, 0]) == 256 - 5


def test_resize3_chunked_matches_one_pass():
    """Past the kernel's index range the resize runs in two separable passes; it equals one trilinear pass."""
    import torch.nn.functional as F

    vol = np.random.default_rng(3).integers(0, 256, (9, 37, 29), dtype=np.uint8)
    for shape in ((11, 46, 36), (17, 30, 23)):
        ref = F.interpolate(torch.from_numpy(vol).float()[None, None], size=shape, mode="trilinear",
                            align_corners=False)[0, 0].round().clamp(0, 255).numpy().astype(np.uint8)
        got = ink9um_infer._resize3_chunked(vol, shape, "cpu", rows=7)
        assert got.shape == shape and int(np.abs(got.astype(int) - ref.astype(int)).max()) <= 1


def test_ranks_are_mid_ranks_over_the_valid_pixels():
    a = np.array([[0, 10, 10], [20, 255, 3]], np.uint8)
    valid = np.array([[True, True, True], [True, True, False]])
    u = approaches.ranks(a, valid)
    assert u[0, 0] == pytest.approx(0.1) and u[0, 1] == pytest.approx(0.4) and u[1, 1] == pytest.approx(0.9)
    assert u[1, 2] == 0
    f = approaches.ranks(a.astype(np.float16) / 255, valid)          # float16 bit patterns order like the values
    assert np.allclose(f, u)


def test_decoy_cut_keeps_the_estimated_fdr():
    rng = np.random.default_rng(2)
    d = rng.random(200_000)
    t = np.concatenate([rng.random(190_000), 1 + rng.random(10_000)])    # 10,000 targets above every decoy
    c = approaches.decoy_cut(t, d, 0.01)
    assert (d >= c).sum() + 1 <= 0.01 * (t >= c).sum() and (t >= c).sum() >= 9_500    # levels: a quantile grid
    assert approaches.decoy_cut(rng.random(1000), rng.random(1000), 0.01) == float("inf")


def test_stored_models_maps_are_reused_across_machines(tmp_path):
    """A model of the model repo is the same file everywhere: its maps made elsewhere (another path, another file
    time) are kept. A fine-tune's checkpoint is not: a new file at the same path means new maps."""
    import json
    import os

    ck = tmp_path / "A_ckpt.pth"
    ck.write_bytes(b"x" * 100)
    out = tmp_path / "maps"
    out.mkdir()
    np.savez(out / "ink9um.npz", base=np.zeros((2, 2), np.float16))
    rec = {"checkpoint": "/other/machine/models/A_ckpt.pth", "checkpoint_bytes": 100, "checkpoint_mtime": 1,
           "views": ["base"], "directions": ["f"]}
    (out / "ink9um.json").write_text(json.dumps(rec))
    m = {"id": "ink9um", "checkpoint": str(ck), "views": ["base"], "directions": ["f"]}
    assert ink9um_infer._stored(out, {**m, "stored": True}) == {"base"}
    assert not ink9um_infer._stored(out, m)                               # a fine-tune: path and time must match
    (out / "ink9um.json").write_text(json.dumps({**rec, "checkpoint": str(ck), "checkpoint_mtime": int(os.stat(ck).st_mtime)}))
    assert ink9um_infer._stored(out, m) == {"base"}
    more = {**m, "stored": True, "views": ["base", "rot180"], "directions": ["f", "r"]}   # a wider reading: only the
    assert ink9um_infer._keys(more) - ink9um_infer._stored(out, more) == {"base|r", "rot180", "rot180|r"}   # rest is new


def _maps_npz(tmp_path, p):
    np.savez_compressed(tmp_path / "m.npz", **{v + d: p.astype(np.float16) for v in ("base", "rot180") for d in ("", "|r")})
    return tmp_path / "m.npz"


def test_the_rules_read_the_sheet_not_its_holes(tmp_path):
    """No ink only where most of its window is the sheet (beside a hole is fine, a thin strip between holes is not);
    the ink rule's smoothing averages the sheet only."""
    pitch = 9.362                                              # the no-ink window: +- 0.27 mm = +- 29 px
    valid = np.ones((200, 260), bool)
    valid[40:160, 60:127] = False                              # two holes ...
    valid[40:160, 133:200] = False                             # ... with a 6 px strip of sheet between them
    npz = _maps_npz(tmp_path, np.full(valid.shape, 0.1, np.float32))
    c = {"smooth_mm": 0.05, "almost_certain": 0.75, "likely": 0.6, "no_ink": 0.28, "no_ink_radius_mm": 0.27}
    red = approaches.certain_no_ink(npz, valid, pitch, ["base", "rot180"], c)
    assert red[10, 10] and red[100, 30]                        # the sheet away from the holes, and beside one
    assert not red[100, 127:133].any()                         # the strip: its windows are mostly hole
    assert not red[~valid].any()                               # never in a hole
    npz = _maps_npz(tmp_path, np.where(valid, 0.9, 0.0).astype(np.float32))
    sm = approaches.smoothed_a(npz, valid, pitch, ["base", "rot180"], c)
    assert np.allclose(sm[valid], 0.9, atol=1e-3)              # the holes do not pull the sheet's edge down


def test_e_is_the_mean_of_the_four_approaches(tmp_path):
    """E's maps: its view `mean` = the mean of A, B, C and D's probabilities (each the mean of its forward views), its
    decoy `mean|r` the same of their reversed views; none while a member is missing; no model to read or fine-tune."""
    rng = np.random.default_rng(5)
    e = approaches.approach("E")
    members = [approaches.approach(m) for m in e["combine"]]
    fw, rv = [], []
    for m in members:
        maps = {}
        for v in m["views"]:
            maps[v] = rng.random((20, 30)).astype(np.float16)
            maps[v + "|r"] = rng.random((20, 30)).astype(np.float16)
        np.savez(tmp_path / f"{m['id']}.npz", **maps)
        fw.append(np.mean([maps[v].astype(np.float32) for v in m["views"]], axis=0))
        rv.append(np.mean([maps[v + "|r"].astype(np.float32) for v in m["views"]], axis=0))
    out = approaches.write_combined(tmp_path, e)
    with np.load(out) as z:
        assert np.allclose(z["mean"].astype(np.float32), np.mean(fw, axis=0), atol=1e-3)
        assert np.allclose(z["mean|r"].astype(np.float32), np.mean(rv, axis=0), atol=1e-3)
    assert np.allclose(approaches.a_forward(out, e["views"]), np.mean(fw, axis=0), atol=1e-3)
    (tmp_path / f"{members[-1]['id']}.npz").unlink()
    assert approaches.write_combined(tmp_path, e) is None
    assert e["id"] not in [s["id"] for s in approaches.reference_specs()]
    with pytest.raises(SystemExit):
        approaches.spec(e)


def test_f_adds_up_green_and_red():
    """F: per pixel how many approaches mark green and red; the conflict is where some say green and others red."""
    z = np.zeros((4, 4), bool)
    g1, g2, r1, r2 = z.copy(), z.copy(), z.copy(), z.copy()
    g1[0, :2] = True                     # A green at (0,0), (0,1)
    g2[0, 0] = True                      # B green at (0,0)
    r1[1, :] = True                      # A red on row 1
    r2[0, 1] = True                      # B red at (0,1): conflicts with A's green there
    g, r, st = approaches.tier_counts([g1, g2], [r1, r2], 1000.0, ["A", "B"])        # 1 px = 1 mm²
    assert g[0, 0] == 2 and g[0, 1] == 1 and r[0, 1] == 1 and r[1, 0] == 1
    assert st["green_by_count_mm2"] == {"1": 1.0, "2": 1.0} and st["green_any_mm2"] == 2.0 and st["green_sum_mm2"] == 3.0
    assert st["red_by_count_mm2"] == {"1": 5.0, "2": 0.0} and st["red_any_mm2"] == 5.0 and st["conflict_mm2"] == 1.0
    rgb = approaches.tier_counts_panel(np.full((4, 4), 100, np.uint8), g, r, 2)
    assert tuple(rgb[0, 1]) == approaches.F_CONFLICT and tuple(rgb[0, 0]) == approaches.F_GREEN[1]
    assert tuple(rgb[1, 0]) == approaches.F_RED[0] and tuple(rgb[2, 2]) == (100, 100, 100)


def test_d_fine_tunes_with_its_own_optimiser(tmp_path):
    """D (r3d50) fine-tunes with its config `finetune` (AdamW at 1/100 of its peak); A keeps the recipe's SGD."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(approaches.__file__).parent))
    import ink9um_job

    d = approaches.approach("D")
    assert d["arch"] == "r3d50" and d["finetune"] == {"optimizer": "adamw", "learning_rate": 6.0e-5, "weight_decay": 0.01}
    assert "finetune" not in approaches.approach("A")
    job = {"recipe": str(Path(approaches.__file__).parents[2] / "villa/vesuvius/src/vesuvius/ink_detection/configs/"
                                                                "aligned21_hybrid_3d2d.json"),
           "init_checkpoint": str(tmp_path / "none.pth"), "steps": 400, "learning_rate": 3e-6, "warmup_steps": 30,
           "batch_size": 16, "ema_decay": 0.99, "augmentation": "spatial_only", "workers": 2, "sample": "S",
           "optimizer": "adamw", "weight_decay": 0.01, "arch": "r3d50",
           "surfaces": [{"name": "s", "render": "r", "surface_layer": 16, "ink_png": "i", "supervision_png": "p"}]}
    cfg = ink9um_job.config(job, tmp_path / "seg", tmp_path / "run")
    assert cfg["optimizer"] == "adamw" and cfg["weight_decay"] == 0.01 and cfg["learning_rate"] == 3e-6
    del job["optimizer"], job["weight_decay"]
    cfg = ink9um_job.config(job, tmp_path / "seg", tmp_path / "run")
    assert cfg["optimizer"] == "sgd"                     # A: the recipe's own


def test_e_is_made_again_from_the_newest_maps(tmp_path):
    """After an iteration fine-tunes A and D, E is the mean of the fine-tuned A, D and the stored B, C."""
    e = approaches.approach("E")
    members = [approaches.approach(m) for m in e["combine"]]
    files = {}
    for i, m in enumerate(members):
        f = tmp_path / f"{m['id']}.npz"
        np.savez(f, **{v + s: np.full((2, 2), 0.1 * (i + 1) + (0.5 if s else 0), np.float16)
                       for v in m["views"] for s in ("", "|r")})
        files[m["id"]] = f
    out = tmp_path / "it1"
    out.mkdir()
    approaches.write_combined(out, e, files)
    with np.load(out / "E.npz") as z:
        assert np.allclose(z["mean"].astype(np.float32), 0.25, atol=2e-3)       # mean of 0.1, 0.2, 0.3, 0.4
        assert np.allclose(z["mean|r"].astype(np.float32), 0.75, atol=2e-3)
