"""experiments/d1_eval/d1_eval.py on synthetic items (the real ones exist only on the evaluation box): the rules, the
greedy view selection, the reading selection with its leave-one-scroll-out, and the automatic-label rule against a
recorded reference."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

HERE = Path(__file__).resolve().parents[1] / "experiments" / "d1_eval" / "d1_eval.py"
spec = importlib.util.spec_from_file_location("d1_eval", HERE)
d1 = importlib.util.module_from_spec(spec)
sys.modules["d1_eval"] = d1
spec.loader.exec_module(d1)


def test_pick_reading_takes_the_cheapest_tied():
    means = {"a": 0.40, "b": 0.39, "c": 0.30}
    paired = {"a": (0.0, 0.0), "b": (0.01, 0.02), "c": (0.10, 0.02)}
    pick, tied = d1.pick_reading(means, paired, {"a": 5, "b": 2, "c": 1})
    assert pick == "b" and set(tied) == {"a", "b"}


def test_greedy_views_adds_while_the_score_rises():
    gain = {"x": 0.3, "y": 0.2, "z": -0.1}
    kept, trace = d1.greedy_views(lambda vs: sum(gain[v] for v in vs), ["x", "y", "z"])
    assert kept == ["x", "y"] and trace[-1]["kept"] is False


def test_choose_thresholds_against_a_recorded_reference():
    grid = {"ink": np.array([0.5, 0.6, 0.7]), "noink": np.array([0.2, 0.3])}
    # one item per group; ink rows: (right, wrong, wrong beyond the fringe) per threshold
    sw = {"i1": {"ink": np.array([[80, 20, 10], [60, 6, 3], [40, 1, 0]]), "noink": np.array([[50, 0], [80, 4]]),
                 "ink_px": 100, "noink_px": 200},
          "i2": {"ink": np.array([[90, 10, 5], [70, 3, 1], [50, 0, 0]]), "noink": np.array([[60, 0], [90, 1]]),
                 "ink_px": 100, "noink_px": 200}}
    pitch = {"i1": 10.0, "i2": 10.0}
    groups = {"g1": ["i1"], "g2": ["i2"]}
    ref = {"g1": {"green": 0.05, "orange": 0.2, "red": 0.01}, "g2": {"green": 0.05, "orange": 0.2, "red": 0.02}}
    thr = d1.choose_thresholds(sw, pitch, groups, ref, grid)
    assert thr["green"] == 0.6           # 0.5 has 10 % real errors in g1; 0.6 has 4.5 % / 1.4 %
    assert thr["orange"] == 0.5
    assert thr["red"] == 0.2             # at 0.3 g1's no-ink marks are 4.8 % wrong
    assert d1.full_thresholds({"green": None, "orange": 0.5, "red": 0.2})["green"] == d1.D_THR["green"]


def test_recorded_reference_reads_a():
    ref = d1.recorded_reference("A")
    assert set(ref) == set(d1.GROUPS_REF) and all(0 <= ref[g]["green"] < 0.05 for g in ref)


class _Fake(d1.Data):
    """Eight items with the real ids (one 96 x 96 part each, two strokes in one corner), five views of one model: the
    truth plus independent noise per view, so averaging views helps."""

    def __init__(self, views, sd):
        from ink9um_train import approach_d as AD
        from ink9um_train import sentinel as SN

        rng = np.random.default_rng(0)
        self.its, self._m = [], {}
        for iid in [i for ids in AD.SCROLLS.values() for i in ids]:
            ink = np.zeros((96, 96), bool)
            ink[6:30, 4:50] = True                                 # one broad stroke (the rules smooth 0.05 mm)
            p = {"id": iid, "pitch_um": 9.6, "scored": np.ones((96, 96), bool), "ink": ink,
                 "valid": np.ones((96, 96), bool), "box": (0, 96, 0, 96)}
            self.its.append({"id": iid, "pitch_um": 9.6, "parts": [p]})
            self._m[iid] = {v: np.clip(0.05 + 0.9 * ink + rng.normal(0, sd[v], ink.shape), 0, 1).astype(np.float32)
                            for v in views}
        self.items = {it["id"]: SN.Item({"id": it["id"], "parts": it["parts"]}) for it in self.its}
        self.ids = [it["id"] for it in self.its]
        self.pitch = {i: 9.6 for i in self.ids}
        self.vec = {}

    def maps(self, mid, p, views):
        return {v: self._m[p["id"]][v] for v in views}


def test_selection_labels_and_held_out(monkeypatch):
    from ink9um_train import sentinel as SN

    views = ["base", "rot180", "v1", "v2", "v3"]
    sd = {"base": 0.25, "rot180": 0.25, "v1": 0.3, "v2": 0.3, "v3": 0.9}
    monkeypatch.setattr(d1, "POOL", views)
    monkeypatch.setattr(d1, "PROD", ["base", "rot180"])
    monkeypatch.setattr(d1, "TTA20", ["base", "rot180", "v1", "v2"])
    monkeypatch.setattr(d1, "FAMILIES", {"D's reading": ["base", "rot180"], "mean of tta20's 20": ["base", "rot180", "v1", "v2"],
                                         "all": views})
    D = _Fake(views, sd)
    D.load("m", views)
    tab = SN.Table(list(D.items.values()))
    cache = {}
    sel = d1._select(D, tab, "m", D.ids, cache)
    assert "v3" not in sel["greedy"] and len(sel["greedy"]) >= 2          # the noisy view never helps
    assert sel["pick"] in sel["tied"] and sel["means"][sel["best"]] >= sel["means"]["single: base"]
    held, by_item = d1._held_out(D, tab, "m", cache)
    assert len(held) == 5 and set(by_item) == {"selected", "D's reading", "mean of the 20", "base"}
    ref = {"six ESRF items": {"green": 0.05, "orange": 0.2, "red": 0.01},
           "Paris 4 w02": {"green": 0.05, "orange": 0.2, "red": 0.01}}
    lab = d1._labels(D, "m", {"picked": sel["pick_views"]}, ref)["picked"]
    assert set(lab["own_thresholds"]) == {"green", "orange", "red"} and len(lab["leave_one_scroll_out"]) == 5
    assert lab["at_D_thresholds"]["all 8 items"]["green"]["found_share"] > 0
    agree = d1._agreement(D, "m", ["base", "rot180", "v1"], d1.D_THR)
    assert set(agree) == {"F>=1", "F>=2", "F>=3"}
    assert (agree["F>=1"]["all 8 items"]["green"]["found_share"]
            >= agree["F>=3"]["all 8 items"]["green"]["found_share"])
    path = d1._label_greedy(D, "m", ref, steps=2)
    assert path and path[0]["views"][0] in views


def test_search_record_and_report(monkeypatch, tmp_path):
    import json

    views = ["base", "rot180", "v1", "v2", "v3"]
    sd = {"base": 0.25, "rot180": 0.25, "v1": 0.3, "v2": 0.3, "v3": 0.9}
    monkeypatch.setattr(d1, "POOL", views)
    monkeypatch.setattr(d1, "PROD", ["base", "rot180"])
    monkeypatch.setattr(d1, "TTA20", ["base", "rot180", "v1", "v2"])
    monkeypatch.setattr(d1, "FAMILIES", {"D's reading": ["base", "rot180"], "mean of tta20's 20": ["base", "rot180", "v1", "v2"],
                                         "all": views})
    D = _Fake(views, sd)
    D.load("m", views)
    rec = d1.search_record(D, "m", label_greedy=True)
    assert rec["selection"]["pick_views"] and set(rec["labels"]) >= {"picked", "D's reading"}
    assert rec["agreement_20"] is not None and set(rec["reference_A_recorded"]) == set(d1.GROUPS_REF)
    monkeypatch.setattr(d1, "out_dir", lambda: tmp_path)
    row = {"kind": "checkpoint", "mean": 0.3, "se": 0.02, "auc": 0.9, "ap": 0.8, "false_ink_by_strokes": 0.001}
    models = {"written": "now", "recorded": d1.recorded_detection(), "pick": "d1_25k",
              "rows": {"d1_25k": row, "d1_15k": {**row, "mean": 0.28, "minus_ref": {"diff": -0.02, "se": 0.01}}}}
    (tmp_path / "models.json").write_text(json.dumps(models))
    (tmp_path / "search.json").write_text(json.dumps(rec))
    md = d1.stage_report().read_text()
    assert "**d1_25k**" in md and "Pick (rule 2)" in md and "own thresholds" in md.lower()
