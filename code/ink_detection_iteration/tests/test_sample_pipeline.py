"""A sample's pipeline.yaml narrows the approaches (no GPU): with `approaches: [B]` only B is read, shown and
fine-tuned, B is the iteration's model and the automatic labels' default source; without it every approach stays."""
import shutil

import pytest

from ink_iter import approaches, config, iteration, paths

SAMPLE = "PHercONLYB"


@pytest.fixture()
def project(tmp_path, monkeypatch):
    (tmp_path / "config").mkdir()
    shutil.copy2(paths.config_file(), tmp_path / "config" / "iteration.yaml")
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    config.load.cache_clear()
    yield tmp_path
    config.use_sample(None)


def test_defaults_without_pipeline_yaml(project):
    config.use_sample(SAMPLE)
    labs = [ap["label"] for ap in approaches.approach_list()]
    assert labs[:4] == ["A", "B", "C", "D"] and "E" in labs
    assert approaches.main()["label"] == "A"
    assert iteration.auto_models() == ["A"]
    assert iteration.folder_name(1, 0, 0) == "iter_01"


def test_approach_b_only(project):
    d = project / "iterations" / "Custom" / SAMPLE
    d.mkdir(parents=True)
    (d / "pipeline.yaml").write_text("approaches: [B]\nlabels:\n  auto_models: [B]\n", encoding="utf-8")
    config.use_sample(SAMPLE)
    assert [ap["label"] for ap in approaches.approach_list()] == ["B"]
    assert approaches.main()["label"] == "B"
    assert approaches.combined() == []                       # no E: its members are not used
    assert [s["id"] for s in approaches.reference_specs()] == ["B"]     # C and D are not run
    assert iteration.auto_models() == ["B"]
    assert iteration.model_approach({"models": {"0": {}}}, 0)["label"] == "B"
    assert iteration.folder_name(1, 0, 0) == "iter_01"       # B continuing on B's labels: no suffix
    with pytest.raises(SystemExit):
        approaches.approach("A")                             # A is not used on this sample
    config.use_sample("PHercOTHER")                          # another sample: the defaults again
    assert approaches.main()["label"] == "A"


def test_approaches_a_and_b_with_their_mean(project):
    """PHerc0211_Custom since 2026-10-19: A and B, E their mean, A the main approach, B fine-tuned (`_B`), the
    automatic labels from B's rules as configured (no `_autoB`)."""
    d = project / "iterations" / "Custom" / SAMPLE
    d.mkdir(parents=True)
    (d / "pipeline.yaml").write_text("approaches: [A, B, E]\nlabels:\n  auto_models: [B]\n", encoding="utf-8")
    config.use_sample(SAMPLE)
    assert [ap["label"] for ap in approaches.approach_list()] == ["A", "B", "E"]
    assert approaches.main()["label"] == "A"
    (e,) = approaches.combined()
    assert e["combine"] == ["ink9um", "B"] and e["title"] == "E: mean of A, B (as stored)"
    assert e["certain"]["almost_certain"] == 0.70                        # E's own thresholds, reused
    assert [s["id"] for s in approaches.reference_specs()] == ["B"]      # read beside A at iteration 0; C, D not
    assert iteration.auto_models() == ["B"]
    assert iteration.folder_name(1, 0, 0, 4.0, "you", "B", ["B"], ink_level=0.69) == "iter_01_B_ink0.69_w4"
    assert (iteration.folder_name(2, 0, 0, 4.0, "you", "B", ["B"], ink_level=0.69)
            == "iter_02_from_00_labels_00_B_ink0.69_w4")
    assert iteration.folder_name(1, 0, 0, None, "you", "B", ["A", "B"]) == "iter_01_B_autoAB"
    st = {"iteration": 2, "models": {"0": {}, "1": {"approaches": ["B"]}, "2": {"approaches": ["B"]}}}
    assert iteration.other_fine_tunes(st, ["A"]) and not iteration.other_fine_tunes(st, ["B"])
    assert (iteration.folder_name(3, 0, 0, 4.0, "you", "A", ["A", "B"], ink_level=0.69, name_model=True)
            == "iter_03_from_00_labels_00_A_autoAB_ink0.69_w4")              # A, after B was fine-tuned: named
    assert (iteration.folder_name(3, 0, 2, 4.0, "you", "A", ["A"], ink_level=0.69, name_model=True, newest=0, base=2)
            == "iter_03_A_base02_autoA_ink0.69_w4")     # A from its newest (as stored), on iteration 2's labels + A's


def test_a_mean_needs_two_members(project):
    d = project / "iterations" / "Custom" / SAMPLE
    d.mkdir(parents=True)
    (d / "pipeline.yaml").write_text("approaches: [B, E]\n", encoding="utf-8")
    config.use_sample(SAMPLE)
    with pytest.raises(SystemExit):
        approaches.approach_list()


def test_folder_name_tokens(project):
    config.use_sample(SAMPLE)
    assert iteration.folder_name(1, 0, 0, 4.0) == "iter_01_w4"
    assert iteration.folder_name(1, 0, 0, 4.0, ink_level=0.67) == "iter_01_ink0.67_w4"
    assert iteration.folder_name(1, 0, None, 4.0, ink_level=0.67) == "iter_01_noauto_w4"


def test_experiment_sample_folder(tmp_path, monkeypatch):
    """A sample made as another sample's experiment lives in that sample's experiments/ folder (its own sheets.json)."""
    from ink_iter import paths

    monkeypatch.setattr(paths, "ROOT", tmp_path)
    (tmp_path / "iterations" / "Custom" / "S" / "experiments" / "S_swap").mkdir(parents=True)
    (tmp_path / "iterations" / "Custom" / "S" / "experiments" / "plain_experiment").mkdir()
    (tmp_path / "iterations" / "Custom" / "S" / "experiments" / "S_swap" / "sheets.json").write_text("{}")
    assert paths.iterations("S") == tmp_path / "iterations" / "Custom" / "S"
    assert paths.iterations("S_swap", "history") == tmp_path / "iterations" / "Custom" / "S" / "experiments" / "S_swap" / "history"
    assert paths.iterations("plain_experiment") == tmp_path / "iterations" / "plain_experiment"   # no sheets.json: not a sample


def test_optional_d1(project):
    """D1 is in the configuration but optional: the default grid is A-E (and F); a sample naming D1 reads it too."""
    config.use_sample(SAMPLE)
    assert "D1" not in [ap["label"] for ap in approaches.approach_list()]
    assert "D1" not in [s["id"] for s in approaches.reference_specs()]
    d = project / "iterations" / "Custom" / SAMPLE
    d.mkdir(parents=True)
    (d / "pipeline.yaml").write_text("approaches: [A, B, C, D, E, D1]\n", encoding="utf-8")
    config.use_sample(SAMPLE)
    assert [ap["label"] for ap in approaches.approach_list()] == ["A", "B", "C", "D", "E", "D1"]
    assert approaches.approach("D1")["arch"] == "r3d50"
    assert "D1" in [s["id"] for s in approaches.reference_specs()]
    (e,) = approaches.combined()
    assert e["combine"] == ["ink9um", "B", "C", "D"]                      # E stays the mean of A-D
