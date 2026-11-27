"""Unit tests that need no download: chunk-pool sampling, unwrap geometry, patch storage, masking."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def _dev():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_pool_matches_grid_sample():
    from ink256_pretrain import selftest
    selftest.check_pool(_dev())


def test_unwrap_geometry():
    from ink256_pretrain import selftest
    selftest.check_geometry(_dev())


def test_patch_roundtrip(tmp_path):
    from ink256_pretrain import store
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (21, 300, 517), dtype=np.uint8)
    valid = (rng.random((300, 517)) > 0.1).astype(np.uint8)
    origins = np.array([[0, 0], [32, 64]], np.int32)
    p = tmp_path / "x.zarr"
    store.write_patch(p, img, valid, origins, {"a": 1})
    a = store.LocalArray(p / "image")
    assert a.shape == img.shape
    assert np.array_equal(a.read((3, 17, 250), (20, 290, 517)), img[3:20, 17:290, 250:517])
    assert np.array_equal(store.LocalArray(p / "valid").all(), valid)
    assert np.array_equal(store.LocalArray(p / "origins").all(), origins)


def test_mask_ratio():
    from ink256_pretrain import mae
    v = mae.random_mask(3, 256, 16, 0.6, "cpu")
    assert v.shape == (3, 1, 256, 256)
    hidden = 1 - v[:, 0, ::16, ::16].mean().item()
    assert abs(hidden - round(0.6 * 256) / 256) < 1e-6


def test_window_origins():
    from ink256_pretrain.render import window_origins
    valid = torch.zeros(600, 700, dtype=torch.bool)
    valid[100:400, 50:600] = True
    o = window_origins(valid, 256, 32, 0.98)
    assert len(o) > 0
    for y, x in o:
        assert valid[y:y + 256, x:x + 256].float().mean() >= 0.98


def test_sphere_hits_and_inside():
    from ink256_pretrain import exclusions
    zones = [(np.array([100.0, 100, 100]), np.array([200.0, 200, 200]), "z")]
    assert exclusions.sphere_hits((150, 150, 150), 1.0, zones)
    assert exclusions.sphere_hits((250, 150, 150), 50.0, zones)
    assert not exclusions.sphere_hits((250, 150, 150), 49.0, zones)
    pts = np.array([[150.0, 150, 150], [99.0, 150, 150]])
    assert exclusions.inside(pts, zones).tolist() == [True, False]


def test_fingerprint_changes(tmp_path):
    from ink256_pretrain import exclusions
    p = tmp_path / "e.json"
    assert exclusions.fingerprint(p) is None
    p.write_text('{"zones": []}')
    a = exclusions.fingerprint(p)
    p.write_text('{"zones": [1]}')
    assert exclusions.fingerprint(p) != a


def test_compare_splits_against_reference():
    import copy
    import json
    from ink256_pretrain import finetune
    ref = json.loads(finetune.REFERENCE_RUN.read_text(encoding="utf-8"))["splits"]
    assert finetune.compare_splits(ref, ref) == []
    w07 = ref["build"]["steps"]["recheck_dls"]["info"]["phercparis4-w07-dls791"]
    assert w07["trains"] is True and w07["best_shift"] == [-1, 0]
    other = copy.deepcopy(ref)
    other["items"] = [dict(it, role="excluded") if it["name"] == "phercparis4-w07-dls791" else it
                      for it in other["items"]]
    diff = finetune.compare_splits(other, ref)
    assert len(diff) == 1 and diff[0].startswith("phercparis4-w07-dls791")
