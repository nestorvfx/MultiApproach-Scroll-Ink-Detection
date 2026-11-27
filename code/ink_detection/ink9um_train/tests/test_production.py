"""The production layout's pieces on synthetic data: registration recovers a known shift, shifting fills with zeros,
held-out blocks cover the right rows / columns, resampling at scale 1 is the identity, the selection scores behave,
and the production config's quotas cover exactly the training groups."""
from __future__ import annotations

import numpy as np
import pytest

from ink9um_train import production as P
from ink9um_train import select_model as S


def test_shift_between_recovers_shift():
    rng = np.random.default_rng(0)
    a = rng.random((256, 300)).astype(np.float32)
    b = P.shift(a, 7, -5)
    dy, dx, peak = P.shift_between(a, b)
    assert (dy, dx) == (7, -5) and peak > 0.5


def test_shift_fills_zero():
    a = np.ones((5, 5), np.float32)
    s = P.shift(a, 2, -1)
    assert s[:2].sum() == 0 and s[:, -1].sum() == 0 and s[2:, :-1].all()


def test_range_mask_rows_and_cols():
    m = P._range_mask((10, 8), 0, 2.4, 5.1)              # rounded outward: rows 2..5
    assert m[2:6].all() and not m[:2].any() and not m[6:].any()
    m = P._range_mask((10, 8), 1, 6, 20)                  # clipped to the width
    assert m[:, 6:].all() and not m[:, :6].any()


def test_sample_onto_identity():
    pytest.importorskip("torch")
    rng = np.random.default_rng(1)
    a = rng.random((40, 50)).astype(np.float32)
    assert np.allclose(P.sample_onto(a, 1.0, a.shape), a, atol=1e-5)


def test_tpr_at_fpr_and_decoy_cut():
    rng = np.random.default_rng(2)
    y = rng.random(50_000) < 0.3
    t = y * 0.4 + rng.random(50_000)
    assert S.tpr_at_fpr(t, y, 0.005) > 0.05
    assert S.tpr_at_fpr(rng.random(50_000), y, 0.005) < 0.02
    noise_t, noise_d = S._pooled_rank(rng.random(20_000), rng.random(20_000))
    assert S.decoy_cut(noise_t, noise_d, 0.05) == float("inf")


def test_test_blocks_lie_inside_their_canvases():
    canvases = {"pherc0841-w00": (16460, 18560), "pherc0841-ag0144552896": (18080, 18400),
                "pherc0841-ag0174252405": (14660, 19100), "pherc0009b-ag0055754487": (25360, 20520)}
    for name, b in P.TEST_BLOCKS.items():
        size = canvases[name][b["axis"]]
        assert 0 < b["gap"][0] < b["gap"][1] == b["block"][0] < b["block"][1] <= size
        assert (b["gap"][1] - b["gap"][0]) * 2.401 >= P.GAP_MM * 1000 * 0.99      # the gap is 2 mm


def test_production_quotas_cover_batch():
    from ink9um_train import config

    assert sum(config.PROD_QUOTAS.values()) == 64
    assert config.PROD_STOP_AT % config.PROD_SAVE_EVERY == 0


def test_tpr_hist_matches_exact():
    rng = np.random.default_rng(3)
    y = rng.random(200_000) < 0.2
    s = np.clip(y * 0.3 + rng.random(200_000) * 0.7, 0, 0.9999)
    q = np.minimum((s * S.BINS).astype(np.int64), S.BINS - 1)
    pos = np.bincount(q[y], minlength=S.BINS).astype(float)
    neg = np.bincount(q[~y], minlength=S.BINS).astype(float)
    assert abs(float(S._tpr_hist(pos, neg)) - S.tpr_at_fpr(s, y)) < 0.01


def test_score_bootstrap_is_paired():
    rng = np.random.default_rng(4)
    shape = (300, 300)
    y = rng.random(shape) < 0.2
    t1 = (y * 0.3 + rng.random(shape)).ravel() / 1.3
    t2 = (y * 0.25 + rng.random(shape)).ravel() / 1.25
    d = rng.random(t1.size)
    blocks = S._blocks(shape, 9.6).ravel()
    scored = np.ones(t1.size, bool)
    r1, b1 = S.score(t1, d, scored, y.ravel(), blocks, "item")
    r2, b2 = S.score(t2, d, scored, y.ravel(), blocks, "item")
    assert b1.shape == (S.BOOT,) and r1["se"] > 0
    assert np.std(b1 - b2) < np.std(b1) + np.std(b2)       # the same draws: the difference varies less


def test_expected_shares_split_mass():
    from ink9um_train import config

    cfg = {"fixed_scroll_prior": {"target_batch_counts": {"A": 8, "B": 4}}, "datasets": [
        {"sampling_scroll": "A", "segments": ["a1", "a2"], "sampling_physical_segment_keys": {"a1": "A:1", "a2": "A:2"},
         "sampling_representation_keys": {"a1": "public:a1", "a2": "public:a2"}},
        {"sampling_scroll": "A", "segments": ["a1c"], "sampling_physical_segment_keys": {"a1c": "A:1"},
         "sampling_representation_keys": {"a1c": "coarse:a1c"}},
        {"sampling_scroll": "B", "segments": ["b"], "sampling_physical_segment_keys": {"b": "B:1"},
         "sampling_representation_keys": {"b": "dls_7p91_level0:b"}},
        {"sampling_scroll": "V", "segments": ["v"], "sampling_physical_segment_keys": {"v": "V:1"},
         "sampling_representation_keys": {"v": "public:v"}}]}
    assert config.expected_shares(cfg) == {"coarse": 2.0, "dls_7p91_level0": 4.0, "public": 6.0}


def test_mesh_points_map_label_pixels():
    # a flat mesh: node (i, j) at z=5, y=i/scale, x=j/scale voxels; a level-2 label pixel (r, c) is canvas 4r+1.5
    scale = 0.05
    gi, gj = np.mgrid[0:40, 0:50].astype(np.float32)
    mesh = (gj / scale, gi / scale, np.full_like(gi, 5.0), np.ones(gi.shape, bool), (scale, scale))
    mask = np.zeros((100, 120), bool)
    mask[10, 20] = True
    pts, idx = P._mesh_points(mesh, mask, 4, (0, 0), 2.0)
    assert idx.tolist() == [10 * 120 + 20]
    assert np.allclose(pts[0], np.array([5.0, 41.5, 81.5]) * 2.0, atol=1e-3)


def test_coarse_test_regions_and_names():
    names = [c.name for c in P.COARSE]
    assert len(names) == len(set(names))
    assert all(r in P.OFFICIAL_REGIONS for c in P.COARSE for r in c.regions)
    assert sum(c.role == "validation" for c in P.COARSE) == 1


def test_register_recovers_affine():
    pytest.importorskip("torch")
    from scipy import ndimage

    rng = np.random.default_rng(5)
    fine = ndimage.gaussian_filter(rng.random((1300, 1700)).astype(np.float32), 2.0)
    k = 0.98
    A_true = np.diag([k * 1.01, k * 0.992])                  # the canvases differ from the pitch ratio by ~1 %
    b_true = np.array([6.3, -4.2])
    render = P.sample_affine(fine, A_true, b_true, (1150, 1500), (40, 60))
    reg = P.register(fine, render, render != 0, (k, k), (40, 60))
    assert reg["affine"] and reg["residual_px_p90"] <= 1.5
    A, b = np.array(reg["A"]), np.array(reg["b"])
    corners = np.array([[40, 60], [40, 1560], [1190, 60], [1190, 1560]], float)
    err = np.abs(corners @ A.T + b - (corners @ A_true.T + b_true)).max()
    assert err < 1.5, err


def test_sample_onto_matches_affine():
    pytest.importorskip("torch")
    rng = np.random.default_rng(6)
    a = rng.random((60, 80)).astype(np.float32)
    A, b = P.scale_map((0.5, 0.25))
    assert np.allclose(P.sample_onto(a, (0.5, 0.25), (100, 200), out_origin=(3, 4)),
                       P.sample_affine(a, A, b, (100, 200), (3, 4)), atol=1e-6)


def test_dls_block_matches_dense():
    from ink9um_train import production_dls as D

    rng = np.random.default_rng(7)
    meta = {"chunks": [4, 5, 6], "dtype": "<u2"}
    dense = rng.integers(0, 60000, (12, 15, 18)).astype(np.uint16)
    chunks = {(z, y, x): dense[z * 4:(z + 1) * 4, y * 5:(y + 1) * 5, x * 6:(x + 1) * 6]
              for z in range(3) for y in range(3) for x in range(3) if (z, y, x) != (1, 1, 1)}
    expect = dense.copy()
    expect[4:8, 5:10, 6:12] = 0                                  # the absent chunk reads 0
    lo, hi = (1, 2, 3), (11, 14, 17)
    assert np.array_equal(D.block(chunks, lo, hi, meta), expect[1:11, 2:14, 3:17])


def test_shifts_batch_matches_single():
    pytest.importorskip("torch")
    from scipy import ndimage

    rng = np.random.default_rng(8)
    a = ndimage.gaussian_filter(rng.random((3, 128, 128)), (0, 2, 2)).astype(np.float32)
    b = np.stack([P.shift(a[0], 3, -2), P.shift(a[1], -5, 4), a[2]])
    got = P.shifts_batch(a, b)
    for i in range(3):
        assert tuple(got[i, :2]) == P.shift_between(a[i], b[i], window=True)[:2]


def test_direct_zarr_io_roundtrip(tmp_path):
    pytest.importorskip("vesuvius")
    import zarr

    from ink9um_train import labels

    rng = np.random.default_rng(9)
    data = rng.integers(0, 255, (5, 300, 270)).astype(np.uint8)
    data[:, :128, :128] = 0                                       # an all-fill chunk stays absent
    group, arr = labels.create_full_depth(tmp_path / "v.zarr", data.shape)
    labels.write_direct(tmp_path / "v.zarr" / "0", data)
    back = np.asarray(zarr.open_group(str(tmp_path / "v.zarr"), mode="r")["0"][:])
    assert np.array_equal(back, data)
    box = ((1, 4), (100, 290), (5, 260))
    assert np.array_equal(labels.read_box(tmp_path / "v.zarr" / "0", box), data[1:4, 100:290, 5:260])


def test_check_tiles_cover_the_share():
    sup = np.zeros((9000, 12000), bool)
    sup[1000:8000, 500:11000] = True
    tiles = P._check_tiles(sup)
    covered = sum((sup[y:y + h, x:x + w]).sum() for y, x, h, w in tiles)
    assert len(tiles) >= P.CHECK_MIN_TILES and covered >= 0.08 * sup.sum()
    assert all(h == P.CHECK_TILE and w == P.CHECK_TILE for _, _, h, w in tiles)
    assert P._check_tiles(np.ones((800, 900), bool)) == [(0, 0, 800, 900)]      # a small item: one tile


def test_halo_and_erase():
    from ink9um_train import compare as K

    rng = np.random.default_rng(10)
    n = 20000
    ink = rng.random(n) < 0.2
    dist = np.where(ink, 0.0, rng.random(n) * 3)
    t = rng.random(n) + 0.5 * ink + np.where((dist > 0.1) & (dist < 0.5), 0.6, 0)   # a halo next to ink
    h = K.halo(t, np.ones(n, bool), ink, dist)
    assert h["halo"] is not None and h["halo"] > 3
    vol = np.zeros((5, 80, 80), np.uint8)
    vol[:, 10:30, 10:30] = 200                                      # "ink" region
    out = K._erase(vol, [(20, 20)], [(60, 60)], 6)
    assert out[:, 20, 20].max() == 0 and out[:, 10, 10].min() == 200   # disc centre replaced, outside untouched


def test_compiled_factory_keeps_the_checkpoint_format():
    torch = pytest.importorskip("torch")
    from ink9um_train import train

    def make(width):
        return torch.nn.Sequential(torch.nn.Conv2d(1, width, 3), torch.nn.InstanceNorm2d(width), torch.nn.LeakyReLU())

    eager, comp = make(4), train.compiled(make)(4)
    assert type(comp) is type(eager)                       # in place: no wrapper module
    assert list(comp.state_dict()) == list(eager.state_dict())
    assert getattr(comp, "_compiled_call_impl", None) is not None


def test_resume_sampler_continues_the_sequence():
    import random

    from ink9um_train import train

    class Toy:                                             # a stateful sampler like the official one
        def __init__(self):
            self.rng = random.Random(7)

        def __len__(self):
            return 7

        def __iter__(self):
            for _ in range(len(self)):
                yield [self.rng.randrange(1000) for _ in range(3)]

    def draw(sampler, n):
        out = []
        while len(out) < n:
            out += list(iter(sampler))                     # a loader re-iterates at every epoch end
        return out[:n]

    full = draw(Toy(), 40)
    train.resume_sampler(17, cls=Toy)
    assert draw(Toy(), 23) == full[17:]


def test_fast_read_matches_the_official_reader(tmp_path):
    pytest.importorskip("vesuvius")
    import zarr
    from numcodecs import Blosc
    from vesuvius.ink_detection import volume_io

    from ink9um_train import fast_io

    rng = np.random.default_rng(2)
    data = rng.integers(0, 256, (9, 70, 90)).astype(np.uint8)
    data[:, 40:, 50:] = 0                                       # whole chunks of fill: not written
    arr = zarr.create_array(store=str(tmp_path / "v.zarr"), shape=data.shape, chunks=(9, 32, 32), dtype="uint8",
                            zarr_format=2, compressors=Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE),
                            fill_value=0)
    arr[:] = data
    v = zarr.open_array(str(tmp_path / "v.zarr"), mode="r")
    assert fast_io._layout(v) is not None
    fast_io._OFFICIAL_READ = volume_io.read_bbox_with_padding
    for box in [(0, 0, 0, 9, 70, 90), (-2, -5, -7, 7, 30, 40), (3, 60, 80, 12, 100, 120), (0, 80, 0, 9, 90, 10),
                (1, 10, 33, 8, 64, 64)]:
        ra, da = volume_io.read_bbox_with_padding(v, box, fill_value=0)
        rb, db = fast_io.fast_read_bbox_with_padding(v, box, fill_value=0)
        assert ra.dtype == rb.dtype and np.array_equal(ra, rb) and da == db


def test_all1_quotas_cover_the_batch():
    from ink9um_train import config
    from ink9um_train import production_all as PA

    assert sum(PA.QUOTAS.values()) == 64 and sum(PA.QUOTAS_32.values()) == 32
    assert set(PA.QUOTAS) == set(PA.QUOTAS_32) == set(config.PROD_QUOTAS) | {PA.GROUP_0500P2}
    official = ("0139", "1667", "Paris4", "0814", "fragments")
    assert all(PA.QUOTAS[g] == config.PROD_QUOTAS[g] for g in official)      # prod1's official groups unchanged


def test_all1_recorded_recheck_is_read_from_a_run_record(tmp_path):
    """all1-data --recorded-checks: the Diamond re-check is taken from a run record's splits (the referee is gone)."""
    import json

    from ink9um_train import production_all as PA

    chk = {"checkpoint": "prod1-w256/selection/chosen.pth", "auc_stored": 0.8147, "best_shift": [-1, 0],
           "auc_best": 0.8148, "auc_reversed_at_best": 0.5177, "trains": True}
    rec = {"splits": {"items": [{"name": "phercparis4-w07-dls791", "all1_check": chk},
                                {"name": "phercparis4-w00-dls791", "all1_check": None}]}}
    f = tmp_path / "ink9um_run.json"
    f.write_text(json.dumps(rec))
    got = PA.recorded_checks(f)
    assert got == {"phercparis4-w07-dls791": chk}
    assert set(PA.DLS_RECHECK) <= set(got)
