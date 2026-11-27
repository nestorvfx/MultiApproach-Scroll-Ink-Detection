"""The archive's checkpoint choice, root README index and token guard."""
from ink9um_train.archive import has_token, pick, root_index


def _rows():
    rows = []
    for step, ap_a in ((5000, 0.30), (10000, 0.42), (15000, 0.42), (20000, 0.40)):
        for region, ap in (("all", 0.5), ("half_a", ap_a), ("half_b", 0.5)):
            for direction in ("forward", "reverse"):
                rows.append({"checkpoint": f"/r/ckpt_{step:06d}.pth", "direction": direction, "region": region,
                             "ap": ap if direction == "forward" else 0.9})
    rows.append({"checkpoint": "/r/best_val_balanced_accuracy.pth", "direction": "forward", "region": "half_a",
                 "ap": 0.99})
    return rows


def test_pick_latest_and_best_on_half_a_forward_only():
    latest, best = pick(_rows())
    assert latest == "ckpt_020000.pth"
    assert best == "ckpt_015000.pth"          # tie with 10000 on half A: the later step; best_* and reverse ignored


def test_root_index_is_added_once_and_replaced():
    text = "---\nlicense: other\n---\n\n# Card\n\nintro\n\n## Files\n\n| a | b |\n"
    once = root_index(text, "ink9um_r1", "first")
    twice = root_index(once, "ink9um_r1", "second")
    assert once.index("## Other models") < once.index("## Files")
    assert twice.count("`ink9um_r1/`") == 1 and "second" in twice and "first" not in twice
    both = root_index(twice, "ink9um_r2", "other")
    assert "`ink9um_r1/`" in both and "`ink9um_r2/`" in both and both.count("## Other models") == 1
    assert both.endswith("| a | b |\n")


def test_token_guard(tmp_path):
    clean, leak = tmp_path / "a.json", tmp_path / "b.bin"
    clean.write_text('{"repo": "owner/model-repo", "hf_home": "/workspace/.hf_home"}')
    leak.write_bytes(b"\x00" * 100 + b"hf_" + b"A1b2C3d4" * 5 + b"\x00")
    assert not has_token(clean) and has_token(leak)
