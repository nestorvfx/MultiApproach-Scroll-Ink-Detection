"""The label transfer onto the 9.6 um grid (the official policy)."""
import numpy as np
import pytest

from ink9um_train import labels


def test_pool_integer_ceils_like_the_render_pyramid_and_averages():
    a = np.full((9, 10), 255, np.float32)
    p = labels.pool_integer(a, 4)
    assert p.shape == (3, 3) == labels.pooled_shape(a.shape, 4)
    assert p[0, 0] == 255 and p[2, 2] == 255 * 2 / 16       # the last block holds 1 x 2 real pixels


def test_pool_area_matches_block_means_for_an_integer_factor():
    rng = np.random.default_rng(0)
    a = rng.random((64, 48)).astype(np.float32)
    assert np.allclose(labels.pool_area(a, (16, 12)), labels.pool_integer(a, 4), atol=1e-6)


def test_policy_gates_relaxed_supervision_and_thresholds_ink():
    pytest.importorskip("vesuvius.ink_detection.preprocessing.clean_labels")   # the official package (its env)
    sup = np.zeros((1000, 1000), np.float32)
    sup[100:500, 100:500] = 255                              # strict block
    sup[100:500, 500:540] = 160                              # relaxed (>= 128) next to it: kept
    sup[800:900, 800:900] = 200                              # relaxed, far (> 128 px) from any strict pixel: dropped
    ink = np.zeros_like(sup)
    ink[200:300, 200:300] = 255
    ink[350:360, 350:360] = 100                              # below the relaxed threshold: not ink
    i, s, st = labels.official_policy(ink, sup)
    assert s[300, 520] and not s[850, 850]
    assert i[250, 250] and not i[355, 355]
    assert not (i & ~s).any()


def test_policy_cleaning_removes_small_ink_blobs_and_mask_islands():
    pytest.importorskip("vesuvius.ink_detection.preprocessing.clean_labels")
    sup = np.zeros((600, 600), np.float32)
    sup[50:550, 50:550] = 255
    sup[570:590, 570:590] = 255                              # an island of 400 px < 1024: removed
    ink = np.zeros_like(sup)
    ink[100:103, 100:103] = 255                              # 9 px blob < 16: removed
    ink[200:260, 200:260] = 255
    ink[230, 230] = 0                                        # a 1 px hole in ink: filled
    i, s, _ = labels.official_policy(ink, sup)
    assert not s[580, 580] and s[300, 300]
    assert not i[101, 101] and i[230, 230]
