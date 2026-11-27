"""The sentinel evaluation's pieces: crops of a large item, the pooled sample, the production cut."""
import numpy as np
from scipy.ndimage import label, maximum_filter

from ink9um_train import sentinel


def test_crops_are_disjoint_and_hold_every_label_with_context():
    rng = np.random.default_rng(0)
    scored = np.zeros((3000, 4000), bool)
    for _ in range(12):
        y, x = rng.integers(0, 2900), rng.integers(0, 3900)
        scored[y:y + rng.integers(5, 100), x:x + rng.integers(5, 400)] = True
    margin = 200
    boxes = sentinel._crops(scored, margin)
    owner = np.zeros(scored.shape, np.int32)
    for y0, y1, x0, x1 in boxes:
        owner[y0:y1, x0:x1] += 1
    assert owner.max() == 1                                   # disjoint
    near = maximum_filter(scored, size=2 * margin + 1)        # every pixel within `margin` of a label: its context
    assert (owner[near] == 1).all()
    for y0, y1, x0, x1 in boxes:                              # one crop holds a label's whole context
        lab, _ = label(scored[y0:y1, x0:x1])
        assert lab.max() >= 1


def test_thin_keeps_the_requested_count_across_parts():
    rng = np.random.default_rng(1)
    groups = [np.arange(1000), np.arange(10), np.arange(5000)]
    out = sentinel.Item._thin(groups, 600, rng)
    assert sum(len(g) for g in out) == 600
    assert all(np.isin(o, g).all() and (np.diff(o) > 0).all() for o, g in zip(out, groups))
    assert sentinel.Item._thin(groups, 10_000, rng) is groups


def test_cut_is_the_largest_level_within_the_target():
    def row(fdrs):
        return {f"q{q:g}": {"true_fdr": f} for q, f in zip((0.01, 0.02, 0.05, 0.10), fdrs)}

    rows = [row((0.01, 0.03, 0.06, 0.12)), row((0.0, 0.02, 0.05, 0.09)), row((None, 0.04, 0.03, 0.11))]
    assert sentinel._cut(rows) == 0.05                      # 0.05: mean 0.0467 <= 0.05; 0.10: 0.107
    assert sentinel._cut([row((None, None, None, None))]) is None


def test_reading_families_cover_the_views_and_the_4pass():
    from ink9um_train import readings as R

    for patch in (256, 128):
        fam = R.structured(patch)
        assert fam["4-pass"] == R.POLICY
        assert all(f"single:{v}" in fam for v in R.POLICY + R.EXTRA[patch])
        assert sum(k.startswith("4-pass subset:") for k in fam) == 10          # the 6 pairs and 4 triples
        assert all(set(v) <= set(R.POLICY + R.EXTRA[patch]) for v in fam.values())


def test_fast_threshold_matches_the_sorted_one():
    from ink9um_train import readings as R
    from ink9um_train import select_model as S

    rng = np.random.default_rng(2)
    for n in (1000, 20_000):
        s = rng.random(n).astype(np.float32)
        y = rng.random(n) < 0.3
        s[y] += 0.2
        assert R._tpr(s, y) == S.tpr_at_fpr(s, y)


def test_every_run_has_windows_a_default_and_d1_its_planned_ones():
    for run in sentinel.RUNS:
        assert sentinel.DEFAULT[run] in sentinel.WINDOWS[run]
        assert all(a % 5000 == 0 and b % 5000 == 0 and a < b for a, b in sentinel.WINDOWS[run].values())
    assert sentinel.WINDOWS["all1-r3d50-geom"] == {"avg_30k-60k": (30000, 60000), "avg_40k-60k": (40000, 60000),
                                                    "avg_50k-60k": (50000, 60000)}
    assert sentinel.DEFAULT["all1-r3d50-geom"] == "avg_30k-60k" and sentinel.FINAL_STOP["all1-r3d50-geom"] == 60000


def test_d1_references_are_b_and_d_with_their_production_readings():
    from ink9um_train import approach_d as AD
    from ink9um_train import select_model as S

    assert set(AD.REFS) == {"A", "C"} and set(AD.REFS_MORE) == {"B", "D"}
    assert AD.REFS_MORE["D"]["arch"] == "r3d50" and "arch" not in AD.REFS_MORE["B"]
    assert AD.REFS_MORE["D"]["views"] == ["base", "rs1.25_0.8", "rot180"]
    assert all(set(r["views"]) <= set(S.POLICY) | set(AD.EXTRA) for r in {**AD.REFS, **AD.REFS_MORE}.values())
