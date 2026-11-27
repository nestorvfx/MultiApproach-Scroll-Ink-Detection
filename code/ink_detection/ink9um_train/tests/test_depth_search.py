"""depth_search / depth_score on synthetic data: the auto-depth rule equals the push / pull viewer's loop, per-pixel
shifts equal scalar shifts for every item kind, the label counts equal approach_d's loop."""
import numpy as np
import pytest
from scipy import ndimage

from ink9um_train import approach_d as AD
from ink9um_train import depth_score as DSC
from ink9um_train import depth_search as DS


def _viewer_rule(sm, R, t):
    """The viewer's autoDepthAt (pushpull_viewer.html): depths by distance to the surface, strict > / <."""
    ks = sorted([k for k in range(17) if abs(DS.SHIFTS_UM[k]) <= R * 14.8 + 1e-6], key=lambda k: abs(DS.SHIFTS_UM[k]))
    out = np.zeros(sm.shape[1:], int)
    for y in range(sm.shape[1]):
        for x in range(sm.shape[2]):
            hi, hk, lo, lk = -1, ks[0], 2, ks[0]
            for k in ks:
                v = sm[k, y, x]
                if v > hi:
                    hi, hk = v, k
                if v < lo:
                    lo, lk = v, k
            out[y, x] = hk if hi >= t else lk
    return out


@pytest.mark.parametrize("R", DSC.RANGES)
def test_rule_is_the_viewers(R):
    rng = np.random.default_rng(R)
    sm = rng.random((17, 12, 15)).astype(np.float32)
    sm[:, 0, 0] = 0.5                                 # all equal: the depth nearest the surface
    sm[3, 1, 1] = sm[13, 1, 1] = 0.99                 # equal at the same distance: the deeper one, as the viewer
    for t in (0.3, 0.6, 0.9):
        assert (DSC.rule_depth(sm, R, t) == _viewer_rule(sm, R, t)).all()


def test_cached_rule_readout():
    rng = np.random.default_rng(1)
    P, sm = rng.random((2, 17, 10, 11)).astype(np.float32)

    class PM(DSC.PartMaps):
        def __init__(self):
            self.P, self.sm, self._hl = {False: P}, {False: sm}, {}

    pm = PM()
    for R in DSC.RANGES:
        for t in (0.3, 0.6, 0.9):
            assert np.array_equal(pm.readout(f"rule t{t:.3f} R{R}", False), DSC.at_depth(P, DSC.rule_depth(sm, R, t)))


@pytest.mark.parametrize("kind", ["aligned", "coarse", "dls", "frag"])
def test_per_pixel_shift_equals_scalar(kind):
    rng = np.random.default_rng(2)
    L = {"aligned": 109 + 2 * DS.ALIGNED_PAD, "coarse": DS.SUB["coarse"] * (27 + 2 * DS.COARSE_PAD) + 1,
         "dls": DS.SUB["dls"] * (30 + 2 * DS.DLS_PAD) + 1, "frag": 65 + 2 * DS.FRAG_PAD}[kind]
    dt = np.uint16 if kind == "frag" else np.uint8
    th = rng.integers(0, 60000 if kind == "frag" else 255, (L, 9, 7)).astype(dt)
    win = [11620.0, 55656.5]
    for s in (-118.4, -14.8, 0.0, 29.6, 118.4):
        a = DS.item_volume(kind, th, s, win, band=4)
        assert np.array_equal(a, DS.item_volume(kind, th, np.full((9, 7), s), win, band=4))
    m = np.where(np.arange(7)[None, :] < 3, -59.2, 44.4) * np.ones((9, 1))
    c = DS.item_volume(kind, th, m, win, band=4)
    assert np.array_equal(c[..., :3], DS.item_volume(kind, th, -59.2, win)[..., :3])
    assert np.array_equal(c[..., 3:], DS.item_volume(kind, th, 44.4, win)[..., 3:])


def test_label_counts_equal_approach_d():
    rng = np.random.default_rng(3)
    H, W = 60, 70
    valid = rng.random((H, W)) > 0.05
    ink = np.zeros((H, W), bool)
    ink[20:30, 15:55] = True
    scored = valid & (rng.random((H, W)) > 0.2)
    p = {"id": "synthetic", "valid": valid, "pitch_um": 9.6, "scored": scored, "ink": ink & scored}
    m = np.clip(rng.random((H, W)) * 0.5 + ink * 0.4, 0, 1).astype(np.float32)
    c = DSC._label_counts(m, p)
    si, sn = AD._rule_scores(m, valid, 9.6)
    far = (ndimage.distance_transform_edt(~p["ink"]) * 9.6 / 1000 > AD.FRINGE_MM)[scored]
    y, a, b = p["ink"][scored], si[scored], sn[scored]
    for k, t in enumerate(AD.GRID["ink"]):
        mk = a >= t
        assert list(c["ink"][k]) == [int((mk & y).sum()), int((mk & ~y).sum()), int((mk & ~y & far).sum())]
    for k, t in enumerate(AD.GRID["noink"]):
        mk = b <= t
        assert list(c["noink"][k]) == [int((mk & ~y).sum()), int((mk & y).sum())]
