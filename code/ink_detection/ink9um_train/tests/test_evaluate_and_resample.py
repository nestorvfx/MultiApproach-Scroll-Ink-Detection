"""The validation scores and the fragment resampling."""
import numpy as np

from ink9um_train.data import resample_fragment
from ink9um_train.evaluate import metrics


def test_metrics_perfect_random_and_inverted():
    rng = np.random.default_rng(0)
    ink = rng.random((200, 200)) < 0.2
    sup = np.ones_like(ink)
    assert metrics(ink.astype(np.float32), ink, sup)["auc"] > 0.999
    assert abs(metrics(rng.random(ink.shape).astype(np.float32), ink, sup)["auc"] - 0.5) < 0.03
    assert metrics((~ink).astype(np.float32), ink, sup)["auc"] < 0.01


def test_fragment_resampling_takes_the_centred_depth_and_the_9p6_grid():
    layers = [np.full((300, 240), 1000 + 10 * z, np.uint16) for z in range(65)]
    mask = np.ones((300, 240), bool)
    vol, hw, info = resample_fragment(lambda i: layers[i], len(layers), mask, 3.24, workers=4)
    assert vol.shape == (21, *hw) and hw == (101, 81)
    assert info["source_layers"] == [2, 64]                  # 62 centred layers of 65
    assert vol.dtype == np.uint8 and vol[0].mean() < vol[-1].mean()   # depth order kept


def test_fragment_resampling_refuses_a_shallow_stack():
    import pytest

    layers = [np.zeros((50, 50), np.uint16)] * 40
    with pytest.raises(ValueError, match="shallower"):
        resample_fragment(lambda i: layers[i], len(layers), np.ones((50, 50), bool), 3.24)


def test_regions_split_the_mask_into_two_halves():
    from ink9um_train.evaluate import regions

    sup = np.zeros((10, 20), bool)
    sup[:, 4:16] = True
    r = regions(sup)
    assert r["half_a"].sum() + r["half_b"].sum() == sup.sum() and r["half_a"].sum() == r["half_b"].sum()
