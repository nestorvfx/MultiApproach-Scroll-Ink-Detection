"""The run's training JSON: the official recipe with our datasets, quotas and paths."""
import json

import pytest

from ink9um_train import config, paths
from ink9um_train.sources import EXTRA, FRAGMENTS, VALIDATION_SCROLL


@pytest.fixture()
def tmp_roots(tmp_path, monkeypatch):
    monkeypatch.setenv("INK9UM_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("INK9UM_RUNS", str(tmp_path / "runs"))
    return tmp_path


def test_config_is_the_official_recipe_with_our_datasets(tmp_roots):
    if not paths.official_recipe().exists():
        pytest.skip("villa checkout not present")
    off = config.official()
    cfg = json.loads(config.build("t", iterations=123, require_data=False).read_text())
    for k in ("model_type", "model_config", "patch_size", "loss", "optimizer", "learning_rate", "flat_z_window_jitter",
              "image_normalization", "batch_size", "sampling_strategy"):
        assert cfg[k] == off[k], k
    assert cfg["num_iterations"] == 123 and cfg["out_dir"] == str(paths.runs("t"))
    assert 123 in cfg["save_iterations"]                                  # the last step is saved too
    quotas = cfg["fixed_scroll_prior"]["target_batch_counts"]
    assert sum(quotas.values()) == cfg["batch_size"] and VALIDATION_SCROLL not in quotas
    segs = {s for d in cfg["datasets"] for s in d["segments"]}
    assert {e.name for e in EXTRA} <= segs and {f.key for f in FRAGMENTS} <= segs
    n_official = sum(len(d["segments"]) for d in off["datasets"])
    assert n_official == 29
    for d in cfg["datasets"]:
        assert d["segments_path"].startswith(str(paths.data()))
        assert set(d["surface_volume_paths"]) == set(d["segments"])
        assert set(d["sampling_physical_segment_keys"]) == set(d["segments"])
    assert "curated_v2" in cfg["description"]


def test_config_is_refused_without_ready_data(tmp_roots):
    if not paths.official_recipe().exists():
        pytest.skip("villa checkout not present")
    with pytest.raises(RuntimeError, match="manifest|not ready"):
        config.build("t2")
