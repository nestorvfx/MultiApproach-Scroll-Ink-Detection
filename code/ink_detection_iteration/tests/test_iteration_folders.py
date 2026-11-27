"""latest/ and history/ (no GPU): folders composed from whole-sheet outputs, marks survive a new iteration, stale
files go, validation gets its progress image; a held-out region is cropped in validation/ and blacked out in the
training drawing."""
import json

import numpy as np
import pytest
from PIL import Image

from ink_iter import images, iteration, labels, paths

H, W = 60, 80
SAMPLE = "PHercTEST"
SHEETS = [("PHercTEST_1_site1_sheet1", "site1_sheet1", 500.0), ("PHercTEST_1_site1_sheet2", "site1_sheet2", 300.0)]
CFG = {"ink_hue_deg": [85, 160], "likely_hue_deg": [20, 50], "letter_hue_deg": [200, 270], "no_ink_hue_deg": [345, 15], "min_saturation": 0.35,
       "min_value": 0.25, "min_component_px": 4}


@pytest.fixture()
def project(tmp_path, monkeypatch):
    import shutil

    from ink_iter import config

    (tmp_path / "config").mkdir()
    shutil.copy2(paths.config_file(), tmp_path / "config" / "iteration.yaml")
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    config.load.cache_clear()
    root = tmp_path / "data" / "scrolls" / SAMPLE
    surfaces = []
    for name, short, area in SHEETS:
        site = root / "site_1"
        for d in (f"{name}.tifxyz", f"{name}_flat.tifxyz"):
            (site / d).mkdir(parents=True)
        (site / f"{name}_sheet.json").write_text(json.dumps({"pixels": [H, W], "grid": "flat"}))
        Image.fromarray(np.ones((H, W), np.uint8)).save(site / f"{name}_sheet_mask.tif")
        surfaces.append({"name": name, "site": "1", "sheet": int(short[-1]), "tifxyz": f"site_1/{name}.tifxyz",
                         "tifxyz_flat": f"site_1/{name}_flat.tifxyz", "clean_sheet": f"site_1/{name}_sheet.tif",
                         "clean_sheet_mask": f"site_1/{name}_sheet_mask.tif", "area_mm2_true": area})
        rd = tmp_path / "data" / "renders" / SAMPLE / name
        rd.mkdir(parents=True)
        images.save_gray(rd / "valid.png", np.full((H, W), 255, np.uint8))
        for v in ("ct_surface", "ct_max"):
            images.save_gray(rd / f"{v}.png", np.full((H, W), 90, np.uint8))
        (rd / "render.json").write_text(json.dumps({"shape": [33, H, W], "surface_layer": 16}))
    (root / "manifest.json").write_text(json.dumps({"sample": SAMPLE, "volume_id": "1", "level0_um": 8.64,
                                                    "volume_url": "https://x/y.zarr", "vol_shape_zyx": [1, 1, 1],
                                                    "surfaces": surfaces}))
    return tmp_path


def _state(rows=None):
    st = {"sample": SAMPLE, "pitch_um": 8.64, "holdout": SHEETS[0][0], "holdout_short": SHEETS[0][1],
          "holdout_rows": list(rows) if rows else None, "holdout_mm2": 500.0,
          "training": [SHEETS[1][0]] + ([SHEETS[0][0]] if rows else []), "guard_radius_mm": 0.4,
          "guard": {SHEETS[1][0]: {"blank_mm2": 1.0}}, "iteration": 0, "predicted": 0,
          "models": {"0": {"labels": None}}}
    iteration.save_state(SAMPLE, st)
    return st


def _guard_png(name, blank):
    images.save_gray(paths.data("guard", SAMPLE, f"{name}.png"), blank.astype(np.uint8) * 255)


def _compare_config(**values):
    """Change config `compare` in the test project's copy of the configuration."""
    import yaml

    from ink_iter import config

    c = yaml.safe_load(paths.config_file().read_text(encoding="utf-8"))
    c["compare"].update(values)
    paths.config_file().write_text(yaml.safe_dump(c, allow_unicode=True), encoding="utf-8")
    config.load.cache_clear()


def test_whole_sheet_split_and_marks(project):
    _state()
    g = np.zeros((H, W), bool)
    g[:, 70:] = True
    _guard_png(SHEETS[1][0], g)
    name, short = SHEETS[1][0], SHEETS[1][1]
    _ink9um_outputs(0)
    iteration.compose(SAMPLE, 0)
    iteration.refresh_latest(SAMPLE, 0)
    draw = paths.iterations(SAMPLE, "latest", "training", name, f"{short}__draw.png")
    assert not draw.exists()                                              # by default no drawing image (grid-marks
    assert not (draw.parent / f"{short}__progress.jpg").exists()          # writes it); progress: held-out sheet only
    _compare_config(draw_image=True)
    iteration.refresh_latest(SAMPLE, 0)
    assert draw.exists()
    assert not paths.iterations(SAMPLE, "latest", "validation", SHEETS[0][0], f"{SHEETS[0][1]}__draw.png").exists()
    rgb = np.asarray(Image.open(draw).convert("RGB")).copy()
    a0 = iteration.a_display(images.load_gray(paths.iterations(SAMPLE, "history", "iter_00", "_sheets", name,
                                                              "ink9um_all1-w256", "prediction_forward.png")),
                             np.ones((H, W), bool))
    assert (rgb[10, 75] == 0).all()                                       # the guard zone is black in the drawing,
    assert (rgb[:, :70, 0] == a0[:, :70]).all()                           # elsewhere A's map: the drawing shows A
    assert not labels.read_marks(draw, (H, W), CFG).any()

    rgb[20:30, 10:50] = images.GREEN                                     # a person paints a partial stroke,
    rgb[40:50, 55:65] = images.RED                                        # no ink,
    rgb[5:15, 20:24] = images.BLUE                                        # and a whole letter
    Image.fromarray(rgb).save(draw)

    _ink9um_outputs(1, references=False)                                  # iteration 1 arrives
    st = iteration.load_state(SAMPLE)
    st.update(iteration=1, predicted=1)
    st["models"]["1"] = {"steps": 300, "ink9um": {"checkpoint": "x.pth"}}
    iteration.save_state(SAMPLE, st)
    iteration.compose(SAMPLE, 1)
    iteration.refresh_latest(SAMPLE, 1)

    m1 = labels.read_marks(draw, (H, W), CFG)                             # every mark survives the new iteration
    assert m1.partial[20:30, 10:50].all() and m1.partial.sum() == 400
    assert m1.no_ink[40:50, 55:65].all() and m1.no_ink.sum() == 100
    assert m1.letter[5:15, 20:24].all() and m1.letter.sum() == 40
    ld = paths.iterations(SAMPLE, "latest", "training", name)
    assert (ld / f"{short}__prediction.png").exists() and (ld / f"{short}__ct_surface.jpg").exists()
    assert (ld / f"{short}__overlay.jpg").exists() and (ld / f"{short}__preview.jpg").exists()
    a1 = images.load_gray(paths.iterations(SAMPLE, "history", "iter_01", "_sheets", name, "ink9um_all1-w256",
                                           "prediction_forward.png"))
    shown = images.load_gray(ld / f"{short}__prediction.png")          # A of iteration 1, on A's fixed scale
    assert (shown == iteration.a_display(a1, np.ones(a1.shape, bool))).all()
    pj = json.loads((ld / f"{short}__prediction.json").read_text())
    assert pj["iteration"] == 1 and pj["model"].startswith("A") and "0.25" in pj["display"]
    hd = paths.iterations(SAMPLE, "history", "iter_01", "training", name)
    assert sorted(p.name for p in hd.iterdir()) == [f"{short}__approaches.json", f"{short}__compare.jpg",
                                                    f"{short}__prediction.json", f"{short}__prediction.png",
                                                    f"{short}__preview.jpg"]
    assert list(paths.iterations(SAMPLE, "drawing_backups", name).glob("*.png"))
    prog = paths.iterations(SAMPLE, "latest", "validation", SHEETS[0][0], f"{SHEETS[0][1]}__progress.jpg")
    assert prog.exists()
    assert paths.iterations(SAMPLE, "history", "iter_00", "training", name, f"{short}__preview.jpg").exists()
    assert (paths.iterations(SAMPLE, "latest") / "SUMMARY.md").exists()


def _ink9um_outputs(k=0, references=True):
    """What iteration k's 9 µm stage leaves per sheet: the maps of every view (ink9um_views/), A's reading as PNGs."""
    from ink_iter import approaches, config

    rng = np.random.default_rng(k)
    for name, _, _ in SHEETS:
        od = paths.iterations(SAMPLE, "history", f"iter_{k:02d}", "_sheets", name)
        specs = [approaches.ink9um_spec()] + (approaches.reference_specs() if references else [])
        for m in specs:
            maps = {v + ("|r" if d == "r" else ""): rng.random((H, W)).astype(np.float16)
                    for v in m["views"] for d in m["directions"]}
            (od / "ink9um_views").mkdir(parents=True, exist_ok=True)
            np.savez_compressed(od / "ink9um_views" / f"{m['id']}.npz", **maps)
        if references:                                                 # E: made from the others' maps, as in production
            for cap in approaches.combined():
                approaches.write_combined(od / "ink9um_views", cap)
        d = od / config.section("ink9um")["model"]
        approaches.write_ink9um_pngs(od / "ink9um_views" / "ink9um.npz", d, np.ones((H, W), bool))
        (d / "ink9um.json").write_text("{}")


def test_iteration0_compares_the_approaches(project):
    from ink_iter import approaches

    _state()
    _ink9um_outputs(0)
    iteration.compose(SAMPLE, 0)
    iteration.refresh_latest(SAMPLE, 0)
    iteration.write_report(SAMPLE, 0)
    for split, (name, short, _) in (("validation", SHEETS[0]), ("training", SHEETS[1])):
        hd = paths.iterations(SAMPLE, "history", "iter_00", split, name)
        ld = paths.iterations(SAMPLE, "latest", split, name)
        a = json.loads((hd / f"{short}__approaches.json").read_text())
        assert len(a["panels"]) == 11 and a["drawable_panels"] == [0, 2, 4, 6, 8]   # per row: the map | its rules
        assert a["panels"][10].startswith("F: A, B, C, D, E's green and red added up")  # F: one panel, never drawn on
        f = a["tier_sums"]
        assert f["approaches"] == list("ABCDE") and set(f["green_by_count_mm2"]) == {"1", "2", "3", "4", "5"}
        assert f["green_any_mm2"] <= f["green_sum_mm2"] and 0 <= f["conflict_mm2"] <= f["green_any_mm2"]
        for i, label in enumerate("ABCDE"):
            assert a["panels"][2 * i].startswith(f"{label}:") and a["panels"][2 * i + 1].startswith(f"{label}'s rules")
            assert "no ink (red" in a["panels"][2 * i + 1]
        ids = ["ink9um", "B", "C", "D", "E"]
        assert set(a["top1pct_overlap"]) == {f"{x} | {y}" for i, x in enumerate(ids) for y in ids[i + 1:]}
        assert 0 <= a["a_cut"]["share_of_sheet"] <= 1
        img = Image.open(ld / f"{short}__compare.jpg")              # 1/4 per side, 3 rows x 4 panels (2 approaches per
        assert img.mode == "RGB" and img.width == 4 * (W // 4) + 3 * 24 and img.height > 3 * (H // 4)   # row), in
        assert a["image"]["grid"] == [3, 4] and (hd / f"{short}__compare.jpg").exists()                   # both places
        assert a["certain"]["almost_certain"] == 0.75 and a["certain"]["likely_mm2"] >= a["certain"]["almost_certain_mm2"]
        assert 0 <= a["certain"]["no_ink_share"] <= 1 and a["certain"]["no_ink"] == 0.28
        b, c = a["approaches"]["B"], a["approaches"]["C"]                      # B and C: each its own rules
        assert b["rules_own"] and b["certain"]["almost_certain"] == 0.743 and b["certain"]["no_ink"] == 0.307
        assert b["certain"]["likely"] == 0.6 and b["certain"]["rule"].startswith("B's")
        assert c["rules_own"] and c["certain"]["almost_certain"] == 0.765 and c["certain"]["likely"] == 0.665
        assert c["certain"]["no_ink"] == 0.27 and c["views"] == ["rot180", "flipy"] and c["certain"]["rule"].startswith("C's")
        assert b["cut"] is not None and c["cut"] is not None and b["iteration"] == c["iteration"] == 0
        assert (paths.iterations(SAMPLE, "history", "iter_00", "_sheets", name, "ink9um_all1-w256") / "a_cut.png").exists()
    rep = paths.iterations(SAMPLE, "history", "iter_00", "report.md").read_text(encoding="utf-8")
    assert approaches.titles()["B"] in rep and approaches.titles()["C"] in rep and "2 per row, 3 rows" in rep
    assert approaches.titles()["E"] in rep and "the mean of A, B, C, D" in rep
    assert "red (almost certainly not ink) of A, B, C, D, E added up" in rep
    assert "A ∩ B" in rep and "B ∩ C" in rep and "none measured for it" not in rep and "at or above 0.743" in rep


def _iteration1():
    _state()
    _ink9um_outputs(0)
    iteration.compose(SAMPLE, 0)
    iteration.refresh_latest(SAMPLE, 0)
    _ink9um_outputs(1, references=False)                                  # the references stay those of iteration 0
    st = iteration.load_state(SAMPLE)
    st.update(iteration=1, predicted=1)
    a = {"checkpoint": "x.pth", "init": "A.pth", "steps": 300, "supervised_mm2": 2.0, "ink_mm2": 0.5,
         "learning_rate": 1e-4, "augmentation": "spatial_only", "loss_first": 0.6, "loss_last": 0.5}
    st["models"]["1"] = {"steps": 300, "ink9um": a, "labels": {}, "labels_from_iteration": 0,
                         }
    iteration.save_state(SAMPLE, st)
    iteration.compose(SAMPLE, 1)
    iteration.refresh_latest(SAMPLE, 1)
    iteration.write_report(SAMPLE, 1)
    ho, short = SHEETS[0][0], SHEETS[0][1]
    rec = json.loads(paths.iterations(SAMPLE, "history", "iter_01", "validation", ho, f"{short}__approaches.json")
                     .read_text())
    ld = paths.iterations(SAMPLE, "latest", "validation", ho)
    prog = Image.open(ld / f"{short}__progress.jpg")
    assert prog.width > 2 * 850 and prog.height < 2 * 850 * H / W        # A in 2 iterations, one row
    assert (ld / f"{short}__compare.jpg").exists() and rec["ink9um_iteration"] == 1 and len(rec["panels"]) == 11
    assert "iteration 1" in rec["panels"][0] and 0 <= rec["a"]["share_above_0.5"] <= 1
    return rec


def test_a_only_iteration_keeps_b_and_c_of_iteration_0(project):
    rec = _iteration1()
    assert rec["approaches"]["A"]["iteration"] == 1
    assert rec["approaches"]["B"]["iteration"] == rec["approaches"]["C"]["iteration"] == 0
    assert "iteration 0" in rec["panels"][2] and "iteration 0" in rec["panels"][4]
    ho, short = SHEETS[0][0], SHEETS[0][1]
    pj = json.loads(paths.iterations(SAMPLE, "history", "iter_01", "validation", ho, f"{short}__prediction.json")
                    .read_text())
    assert pj["iteration"] == 1 and pj["model"].startswith("A")         # the images show A of iteration 1
    assert "the other approaches as last made" in (paths.iterations(SAMPLE, "latest") / "SUMMARY.md").read_text(encoding="utf-8")
    rep = paths.iterations(SAMPLE, "history", "iter_01", "report.md").read_text(encoding="utf-8")
    assert "A: `x.pth`" in rep and "DinoVol" not in rep and "A: share > 0.5" in rep


def test_promote_makes_an_experiment_the_next_iteration_with_its_record(project):
    from ink_iter import approaches, config

    _state()
    _ink9um_outputs(0)
    iteration.compose(SAMPLE, 0)
    iteration.refresh_latest(SAMPLE, 0)
    root = paths.iterations(SAMPLE, "experiments", "auto")
    rng = np.random.default_rng(1)
    for name, short, _ in SHEETS:                              # what an experiment leaves on the machine
        md = root / name / "_maps" / "ink9um"
        md.mkdir(parents=True)
        np.savez_compressed(md / "ink9um.npz", **{v + d: rng.random((H, W)).astype(np.float16)
                                                  for v in config.section("ink9um")["views"] for d in ("", "|r")})
        approaches.write_ink9um_pngs(md / "ink9um.npz", md, np.ones((H, W), bool))
    tr, short = SHEETS[1][0], SHEETS[1][1]
    images.save_gray(root / tr / f"{short}__labels_used.png", np.zeros((H, W), np.uint8))
    (root / tr / f"{short}__labels.json").write_text("{}")
    f = {"checkpoint": "run/ckpt_000300.pth", "init": "A.pth", "steps": 300, "supervised_mm2": 2.0, "ink_mm2": 0.5,
         "learning_rate": 1e-4, "augmentation": "spatial_only", "ema_start": "checkpoint"}
    (root / "experiment.json").write_text(json.dumps({
        "name": "auto", "base_iteration": 0, "from_iteration": 0, "auto_from_iteration": 0, "drawings": False,
        "auto": "all", "auto_ink_level": 0.75, "blend": 0.0, "predicted_with": "run/ckpt_000300.pth",
        "per_sheet": {short: {"strokes": 1, "marks_in_guard_mm2": 0}}, "finetune": f}))
    iteration.promote(SAMPLE, "auto")
    st = iteration.load_state(SAMPLE)
    m = st["models"]["1"]
    assert st["iteration"] == 1 and st["predicted"] == 1 and m["experiment"] == "auto" and m["from_iteration"] == 0
    assert m["ink9um"]["checkpoint"] == "run/ckpt_000300.pth" and m["auto"] == "all" and not m["drawings"]
    assert m["folder"] == "iter_01_ink0.75" and m["fine_tunes"]["A"]["checkpoint"] == "run/ckpt_000300.pth"
    assert iteration.fine_tuned(st, 1) == ["A"] and m["auto_ink_tier"] == "green"   # named and recorded as `next` does
    h1 = paths.iterations(SAMPLE, "history", "iter_01_ink0.75")
    assert not paths.iterations(SAMPLE, "history", "iter_01").exists()
    assert (h1 / "labels" / tr / f"{short}__labels_used.png").exists()            # the labels live with iteration 1
    assert not (h1 / "labels" / SHEETS[0][0]).exists()                           # never the held-out sheet
    assert (h1 / "_sheets" / tr / "ink9um_views" / "ink9um.npz").exists()
    rep = (h1 / "report.md").read_text(encoding="utf-8")
    assert "How this iteration was made" in rep and "Made as experiment** `auto`" in rep
    lin = paths.iterations(SAMPLE, "history", "LINEAGE.md").read_text(encoding="utf-8")
    assert "| [0](iter_00/report.md)" in lin and "| [1](iter_01_ink0.75/report.md)" in lin and "from the maps of A as stored" in lin
    assert iteration.iteration_arg(st, None, "--from") == 1 and iteration.iteration_arg(st, 0, "--from") == 0
    with pytest.raises(SystemExit):
        iteration.iteration_arg(st, 2, "--from")


def test_a_read_only_experiment_reads_given_weights_and_is_not_promotable(project, monkeypatch):
    from pathlib import Path

    from ink_iter import approaches, experiment

    _state()
    _ink9um_outputs(0)
    iteration.compose(SAMPLE, 0)
    iteration.refresh_latest(SAMPLE, 0)
    ck = project / "old" / "ckpt_000500.pth"
    ck.parent.mkdir()
    ck.write_bytes(b"x")
    seen = []

    def fake_run_maps(renders, specs, job_path):                    # what ink9um_infer.py leaves per render
        rng = np.random.default_rng(3)
        for r in renders:
            for s in specs:
                seen.append(s["path"])
                out = Path(r["out"])
                out.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out / f"{s['id']}.npz", **{v + ("|r" if d == "r" else ""):
                                                               rng.random((H, W)).astype(np.float16)
                                                               for v in s["views"] for d in s["directions"]})

    monkeypatch.setattr(approaches, "run_maps", fake_run_maps)
    root = experiment.run(SAMPLE, "old_it6", model="A", checkpoint=str(ck), title="A, old iteration 6")
    assert seen == [str(ck)] * len(SHEETS)                          # the given weights, every sheet, no training
    doc = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
    assert doc["read_only"] and doc["finetune"] is None and doc["per_sheet"] == {} and len(doc["sheets"]) == 2
    assert "Read only" in (root / "report.md").read_text(encoding="utf-8") and (root / "all_sheets.jpg").exists()
    assert not (root / SHEETS[1][0] / f"{SHEETS[1][1]}__labels_used.png").exists()
    experiment.redraw(SAMPLE, "old_it6")
    with pytest.raises(SystemExit):
        iteration.promote(SAMPLE, "old_it6")
    assert iteration.load_state(SAMPLE)["iteration"] == 0
    with pytest.raises(SystemExit):
        experiment.run(SAMPLE, "missing", model="A", checkpoint=str(project / "nope.pth"))

    import shutil                                                   # --on: another scroll's sheets (renders here)

    for d in ("scrolls", "renders"):
        shutil.copytree(project / "data" / d / SAMPLE, project / "data" / d / "PHercOLD")
    seen.clear()
    root = experiment.run(SAMPLE, "old_sheets", model="A", checkpoint=str(ck), sheets_of="PHercOLD")
    doc = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
    assert doc["sheets_of"] == "PHercOLD" and [t["split"] for t in doc["sheets"]] == ["other", "other"]
    assert len(seen) == len(SHEETS) and "of PHercOLD" in (root / "report.md").read_text(encoding="utf-8")
    experiment.redraw(SAMPLE, "old_sheets")


def test_ink9um_job_config_is_the_recipe_fine_tuned(tmp_path):
    from ink_iter import ink9um_job

    recipe = {"batch_size": 64, "learning_rate": 0.01, "warmup_steps": 1000, "num_iterations": 78125,
              "augmentation_preset": "default", "fixed_scroll_prior": {"target_batch_counts": {"0139": 64}},
              "datasets": [{"segments": ["x"]}], "loss": {"bce_label_smoothing": 0.5}}
    (tmp_path / "recipe.json").write_text(json.dumps(recipe))
    job = {"recipe": str(tmp_path / "recipe.json"), "init_checkpoint": "/m/ckpt_095000.pth", "steps": 300,
           "learning_rate": 1e-4, "warmup_steps": 30, "batch_size": 16, "ema_decay": 0.99,
           "augmentation": "spatial_only", "workers": 16, "sample": "PHerc0800",
           "surfaces": [{"name": "s1"}, {"name": "s2"}]}
    cfg = ink9um_job.config(job, tmp_path / "segments", tmp_path / "run")
    assert cfg["checkpoint"] == "/m/ckpt_095000.pth" and cfg["weights_only"] is True
    assert cfg["num_iterations"] == 300 and cfg["save_iterations"] == [300] and cfg["learning_rate"] == 1e-4
    assert cfg["augmentation_preset"] == "spatial_only" and cfg["loss"] == recipe["loss"]      # the recipe's loss kept
    assert cfg["batch_size"] == 16 and cfg["fixed_scroll_prior"]["target_batch_counts"] == {"PHerc0800": 16}
    assert cfg["ema"]["enabled"] and cfg["ema"]["decay"] == 0.99 and cfg["ema"]["save_in_checkpoint"]
    (d,) = cfg["datasets"]
    assert d["segments"] == ["s1", "s2"] and d["sampling_scroll"] == "PHerc0800"
    assert set(d["surface_volume_paths"]) == {"s1", "s2"}


def test_fine_tune_and_its_weight_average_start_from_the_checkpoint():
    from ink_iter import ink9um_job

    class Net:
        def __init__(self, w):
            self.w = dict(w)

        def state_dict(self):
            return dict(self.w)

        def load_state_dict(self, w):
            self.w = dict(w)

    def official(model, optimizer, lr_scheduler, checkpoint, path, *, load_weights_only=False, ema_model=None):
        model.load_state_dict(checkpoint["model"])               # the official restore: the model only
        return 0, 0

    train = type("T", (), {"restore_training_state": staticmethod(official)})
    ink9um_job.start_from_checkpoint(train)
    model, ema = Net({"a": 0.0}), Net({"a": 0.0})                 # both still at the random initialisation
    train.restore_training_state(model, None, None, {"model": {"a": 1.0}}, "A.pth", load_weights_only=True,
                                 ema_model=ema)
    assert model.w == ema.w == {"a": 1.0}                         # pipeline A's model: its weights, in both
    train.restore_training_state(model, None, None, {"model": {"a": 2.0}, "ema_model": {"a": 3.0}}, "it1.pth",
                                 load_weights_only=True, ema_model=ema)
    assert model.w == ema.w == {"a": 3.0}                         # an iteration's fine-tune: its weight average


def test_ink_share_cap_leaves_only_ink_out_of_the_loss():
    from ink_iter.ink9um_finetune import cap_ink_share

    lab = np.zeros((100, 100), np.uint8)
    lab[:, :52] = 255                                                  # 52 % ink, like one mark with its thin ring
    sup = np.ones((100, 100), bool)
    out, removed = cap_ink_share(lab, sup, 0.25)
    ink = (lab > 0) & out
    assert ink.sum() / out.sum() == pytest.approx(0.25, abs=1e-3)
    assert out[:, 52:].all() and removed == 5200 - ink.sum()            # every no-ink pixel stays supervised
    assert cap_ink_share(lab, sup, 0.6)[1] == 0 and cap_ink_share(lab, sup, 0)[1] == 0


def test_ink_share_cap_leaves_the_least_certain_automatic_ink_first():
    from ink_iter.ink9um_finetune import cap_ink_share

    lab = np.zeros((100, 100), np.uint8)
    lab[:, :50] = 255                                                  # half ink: 25 % must stay
    sup = np.ones((100, 100), bool)
    pr = np.zeros((100, 100), np.float32)
    pr[:, :10] = 2.0                                                   # your drawn ink
    pr[:, 10:50] = np.linspace(0.75, 0.99, 40)[None, :]                # automatic ink, more certain to the right
    out, removed = cap_ink_share(lab, sup, 0.25, priority=pr)
    kept = (lab > 0) & out
    assert kept[:, :10].all() and removed == 5000 - kept.sum()         # the drawn ink stays
    assert not out[:, 10:43].any() and out[:, 44:50].all()             # 1666 kept: 1000 drawn + the 666 most certain


def test_ink_share_cap_never_leaves_drawn_ink_out():
    from ink_iter.ink9um_finetune import DRAWN, cap_ink_share

    lab = np.zeros((100, 100), np.uint8)
    lab[:, :50] = 255                                                  # half ink: 25 % would keep 1666 ink pixels
    sup = np.ones((100, 100), bool)
    pr = np.zeros((100, 100), np.float32)
    pr[:, :40] = DRAWN                                                 # 4000 px of your drawn ink: above the share
    pr[:, 40:50] = 0.9                                                 # automatic ink
    out, removed = cap_ink_share(lab, sup, 0.25, priority=pr)
    assert out[:, :40].all() and not out[:, 40:50].any() and removed == 1000   # all drawn stays, the automatic leaves
    assert out[:, 50:].all()                                           # no ink never leaves


def test_an_iteration_named_by_where_it_started(project):
    _state()
    assert iteration.folder_name(4, 3, 3) == "iter_04"
    assert iteration.folder_name(4, 0, 3) == "iter_04_from_00_labels_03"
    assert iteration.folder_name(5, 4, 3) == "iter_05_labels_03"            # continued, but on earlier labels
    assert iteration.folder_name(3, 2, 2, 4.0) == "iter_03_w4"              # your marks, weighing 4 in the loss
    assert iteration.folder_name(4, 0, 3, 2.5) == "iter_04_from_00_labels_03_w2.5"
    assert iteration.folder_name(4, 0, None, 4.0) == "iter_04_from_00_noauto_w4"      # your marks alone
    assert iteration.folder_name(6, 0, None, 4.0, "llm") == "iter_06_from_00_noauto_w4_llm"   # drawn by the AI agent
    st = iteration.load_state(SAMPLE)
    st["models"]["4"] = {"folder": "iter_04_from_00_labels_03"}
    iteration.save_state(SAMPLE, st)
    assert iteration.history_dir(SAMPLE, 4).name == "iter_04_from_00_labels_03"
    assert iteration.history_dir(SAMPLE, 0).name == "iter_00"


def test_resplit_without_whole_sheet_outputs_asks_for_predict(project, monkeypatch):
    _state()
    _ink9um_outputs(0)
    iteration.compose(SAMPLE, 0)
    iteration.refresh_latest(SAMPLE, 0)
    import shutil

    for name, _, _ in SHEETS:                          # a new machine: iteration 0's whole-sheet outputs are not there
        shutil.rmtree(paths.iterations(SAMPLE, "history", "iter_00", "_sheets", name))
    monkeypatch.setattr(iteration.guard, "compute", lambda sc, ho, training, radius, held_rows=None, write=True: {
        s.name: {"area_mm2": 1.0, "blank_mm2": 0.0, "labelable_mm2": 1.0} for s in training})
    st = iteration.init(SAMPLE, force=True)
    assert st["predicted"] is None and iteration.load_state(SAMPLE)["predicted"] is None
    name, short = SHEETS[1][0], SHEETS[1][1]                   # history is kept, not recomposed from nothing
    assert paths.iterations(SAMPLE, "history", "iter_00", "training", name, f"{short}__prediction.png").exists()


def test_missing_guard_masks_are_restored_from_the_recorded_split(project, monkeypatch):
    from ink_iter import guard

    _state()
    calls = []

    def fake_compute(sc, ho, training, radius, held_rows=None, write=True):
        calls.append((ho.name, [s.name for s in training], radius))
        for s in training:
            images.save_gray(paths.data("guard", SAMPLE, f"{s.name}.png"), np.zeros((H, W), np.uint8))
        return {}

    monkeypatch.setattr(guard, "compute", fake_compute)
    sc = iteration.archive.load(SAMPLE)
    blank = guard.blank_mask(SAMPLE, sc.sheet(SHEETS[1][0]))
    assert blank.shape == (H, W) and not blank.any()
    assert calls == [(SHEETS[0][0], [SHEETS[1][0]], 0.4)]


def test_a_sheet_outside_the_recorded_split_stays_out(project):
    st = _state()
    st["training"] = []                                  # e.g. its CT appeared in the scan only after `init`
    iteration.save_state(SAMPLE, st)
    e = iteration.entries(iteration.load_state(SAMPLE), iteration.archive.load(SAMPLE))
    assert [(x.split, x.sheet.short) for x in e] == [("validation", SHEETS[0][1])]


def test_a_sheet_outside_the_split_joins_training_without_touching_the_held_out(project, monkeypatch):
    from ink_iter import guard

    st = _state()
    st["training"], st["guard"], st["trainable_mm2"] = [], {}, 0.0
    iteration.save_state(SAMPLE, st)
    monkeypatch.setattr(guard, "compute", lambda sc, ho, new, r, held_rows=None: {
        s.name: {"area_mm2": 300.0, "blank_mm2": 0.0, "labelable_mm2": 300.0} for s in new})
    with pytest.raises(SystemExit):
        iteration.add_training(SAMPLE, ["site9_sheet9"])
    iteration.add_training(SAMPLE, [SHEETS[1][1]])
    st2 = iteration.load_state(SAMPLE)
    assert st2["holdout"] == SHEETS[0][0] and st2["training"] == [SHEETS[1][0]] and st2["trainable_mm2"] == 300.0
    assert st2["split_changes"][0]["added_training"] == [SHEETS[1][0]]
    e = iteration.entries(st2, iteration.archive.load(SAMPLE))
    assert [(x.split, x.sheet.short) for x in e] == [("validation", SHEETS[0][1]), ("training", SHEETS[1][1])]
    iteration.add_training(SAMPLE)                                         # nothing left outside: no change
    assert iteration.load_state(SAMPLE)["training"] == [SHEETS[1][0]]


def test_region_split_crops_validation_and_blacks_out_training(project):
    _compare_config(draw_image=True)                                      # the drawing image, blacked out there too
    _state(rows=(0, 20))
    g = np.zeros((H, W), bool)
    g[:26] = True                                                         # held-out rows 0–19 + a 6-row guard strip
    _guard_png(SHEETS[0][0], g)
    _guard_png(SHEETS[1][0], np.zeros((H, W), bool))
    _ink9um_outputs(0)
    iteration.compose(SAMPLE, 0)
    iteration.refresh_latest(SAMPLE, 0)
    ho, short = SHEETS[0][0], SHEETS[0][1]
    v = images.load_gray(paths.iterations(SAMPLE, "latest", "validation", ho, f"{short}__prediction.png"))
    assert v.shape == (20, W)                                             # cropped to the held-out rows
    t = images.load_gray(paths.iterations(SAMPLE, "latest", "training", ho, f"{short}__prediction.png"))
    a0 = iteration.a_display(images.load_gray(paths.iterations(SAMPLE, "history", "iter_00", "_sheets", ho,
                                                              "ink9um_all1-w256", "prediction_forward.png")),
                             np.ones((H, W), bool))
    assert t.shape == (H, W) and (t[:26] == 0).all() and (t[26:] == a0[26:]).all()
    draw = np.asarray(Image.open(paths.iterations(SAMPLE, "latest", "training", ho, f"{short}__draw.png")).convert("RGB"))
    assert (draw[:26] == 0).all()
    e = iteration.entries(iteration.load_state(SAMPLE), iteration.archive.load(SAMPLE))
    assert [(x.split, x.sheet.short) for x in e][0] == ("validation", short)
    assert ("training", short) in [(x.split, x.sheet.short) for x in e]


def test_automatic_labels_from_iteration_0(project):
    from ink_iter import config

    cf = project / "config" / "iteration.yaml"                # the test sheet is 0.5 mm high: a narrower no-ink window
    cf.write_text(cf.read_text(encoding="utf-8").replace("no_ink_radius_mm: 0.27", "no_ink_radius_mm: 0.05")
                  .replace("auto_edge_margin_mm: 0.27", "auto_edge_margin_mm: 0.02")
                  .replace("no_ink_block_mm: 1.0", "no_ink_block_mm: 0.2"),
                  encoding="utf-8")
    config.load.cache_clear()
    _state()
    name, short = SHEETS[1][0], SHEETS[1][1]
    for n, _, _ in SHEETS:
        _guard_png(n, np.zeros((H, W), bool))
    for n, _, _ in SHEETS:                                   # A: confident in one block of the training sheet only
        od = paths.iterations(SAMPLE, "history", "iter_00", "_sheets", n)
        (od / "ink9um_views").mkdir(parents=True, exist_ok=True)
        p = np.full((H, W), 0.26, np.float16)                # at A's floor: the no-ink rule's papyrus ...
        if n == name:
            p[20:40, 30:60] = 0.95                           # ... but for one block of ink
        np.savez_compressed(od / "ink9um_views" / "ink9um.npz", **{v + s: p for v in config.section("ink9um")["views"]
                                                                   for s in ("", "|r")})
    iteration.compose(SAMPLE, 0)
    iteration.refresh_latest(SAMPLE, 0)
    st = iteration.load_state(SAMPLE)
    sc = iteration.archive.load(SAMPLE)
    root = paths.iterations(SAMPLE, "experiments", "t")
    out = iteration.compile_all(SAMPLE, st, sc, write=lambda sh: root / sh.name, auto="all")
    assert list(out) == [name]                                # only the training sheet; the held-out one never
    lab, sup, stats = out[name]
    assert (lab[28:32, 40:50] > 0).all() and not (lab[:15] > 0).any() and sup.sum() > (lab > 0).sum()
    assert stats["ink_auto_mm2"] > 0 and stats["no_ink_auto_mm2"] > 0 and stats["auto"] == "all"
    assert (root / name / f"{short}__labels_used.png").exists() and (root / name / f"{short}__labels.json").exists()
    assert iteration.compile_all(SAMPLE, st, sc) == {}       # default (no-ink) without drawing marks: nothing to learn
    assert iteration.compile_all(SAMPLE, st, sc, auto="none") == {}
    assert list(iteration.compile_all(SAMPLE, st, sc, auto="ink", drawings=False)) == [name]


def test_redraw_rebuilds_every_iteration_from_its_maps(project):
    _iteration1()
    name, short = SHEETS[1][0], SHEETS[1][1]
    for k in (0, 1):
        (paths.iterations(SAMPLE, "history", f"iter_{k:02d}", "training", name) / f"{short}__prediction.png").unlink()
    iteration.redraw(SAMPLE)
    for k in (0, 1):
        pj = json.loads((paths.iterations(SAMPLE, "history", f"iter_{k:02d}", "training", name)
                         / f"{short}__prediction.json").read_text())
        assert pj["iteration"] == k and pj["model"].startswith("A")
    ld = paths.iterations(SAMPLE, "latest", "training", name)
    assert (ld / f"{short}__compare.jpg").exists() and not (ld / f"{short}__draw.png").exists()


def test_rollback_removes_later_iterations_and_restores_the_drawing(project):
    _compare_config(draw_image=True)
    _iteration1()
    name, short = SHEETS[1][0], SHEETS[1][1]
    first = np.zeros((H, W, 3), np.uint8)
    first[40:50, 55:65] = images.RED                                      # the drawing iteration 1 was made from
    inp = paths.iterations(SAMPLE, "history", "iter_01", "labels", name)
    inp.mkdir(parents=True)
    Image.fromarray(first).save(inp / f"{short}__labels_drawn.png")
    draw = paths.iterations(SAMPLE, "latest", "training", name, f"{short}__draw.png")
    rgb = np.asarray(Image.open(draw).convert("RGB")).copy()
    rgb[40:50, 55:65] = images.RED
    rgb[20:30, 10:50] = images.GREEN                                      # marked later, on iteration 1
    Image.fromarray(rgb).save(draw)
    iteration.rollback(SAMPLE, 0)
    st = iteration.load_state(SAMPLE)
    assert st["iteration"] == 0 and st["predicted"] == 0 and list(st["models"]) == ["0"]
    assert not paths.iterations(SAMPLE, "history", "iter_01").exists()
    m = labels.read_marks(draw, (H, W), CFG)
    assert m.no_ink[40:50, 55:65].all() and m.no_ink.sum() == 100 and not m.partial.any()
    bk = list(paths.iterations(SAMPLE, "drawing_backups", name).glob("*_before_rollback_to_iter00.png"))
    assert len(bk) == 1 and labels.read_marks(bk[0], (H, W), CFG).partial.sum() == 400   # the later marks kept
    pj = json.loads((paths.iterations(SAMPLE, "latest", "training", name) / f"{short}__prediction.json").read_text())
    assert pj["iteration"] == 0


def test_your_marks_carry_the_drawn_weight_in_the_supervision():
    from ink_iter.ink9um_finetune import SUPERVISION_UNIT, supervision_values

    sup = np.zeros((10, 10), bool)
    sup[:, :6] = True
    drawn = np.zeros((10, 10), bool)
    drawn[:, 4:8] = True                                               # partly outside the supervision: ignored there
    v = supervision_values(sup, drawn, 4.0)
    assert (v[:, :4] == SUPERVISION_UNIT).all() and (v[:, 4:6] == 4 * SUPERVISION_UNIT).all() and (v[:, 6:] == 0).all()
    assert (supervision_values(sup, drawn, 1.0)[sup] == SUPERVISION_UNIT).all()
    with pytest.raises(ValueError):
        supervision_values(sup, drawn, 11.0)


def _c_outputs(k):
    """What a fine-tune of C in iteration k leaves per sheet: C's maps (ink9um_views/C.npz), its reading as PNGs."""
    from ink_iter import approaches

    rng = np.random.default_rng(10 + k)
    ap = approaches.approach("C")
    for name, _, _ in SHEETS:
        od = paths.iterations(SAMPLE, "history", f"iter_{k:02d}", "_sheets", name)
        (od / "ink9um_views").mkdir(parents=True, exist_ok=True)
        maps = {v + d: rng.random((H, W)).astype(np.float16) for v in ap["views"] for d in ("", "|r")}
        np.savez_compressed(od / "ink9um_views" / "C.npz", **maps)
        approaches.write_ink9um_pngs(od / "ink9um_views" / "C.npz", od / ap["model"], np.ones((H, W), bool), ap["views"])
        (od / ap["model"] / "ink9um.json").write_text(json.dumps({"approach": "C"}))


def test_an_iteration_that_fine_tunes_c(project):
    from ink_iter import approaches

    _state()
    _ink9um_outputs(0)
    iteration.compose(SAMPLE, 0)
    iteration.refresh_latest(SAMPLE, 0)
    _c_outputs(1)
    st = iteration.load_state(SAMPLE)
    st.update(iteration=1, predicted=1)
    st["models"]["1"] = {"steps": 400, "approach": "C", "from_iteration": 0, "auto": "all", "auto_models": ["A", "C"],
                         "auto_from_iteration": 0, "labels": {}, "labels_from_iteration": 0,
                         "ink9um": {"checkpoint": "c.pth", "init": "C.pth", "steps": 400, "supervised_mm2": 2.0,
                                    "ink_mm2": 0.5, "learning_rate": 1e-4, "augmentation": "spatial_only"}}
    iteration.save_state(SAMPLE, st)
    iteration.compose(SAMPLE, 1)
    iteration.refresh_latest(SAMPLE, 1)
    iteration.write_report(SAMPLE, 1)
    ho, short = SHEETS[0][0], SHEETS[0][1]
    hd = paths.iterations(SAMPLE, "history", "iter_01", "validation", ho)
    rec = json.loads((hd / f"{short}__approaches.json").read_text())
    assert rec["model"] == "C" and rec["approaches"]["C"]["iteration"] == 1 and rec["approaches"]["A"]["iteration"] == 0
    assert "(fine-tuned)" in rec["panels"][4] and "(fine-tuned)" not in rec["panels"][0]
    assert rec["certain"]["almost_certain"] == 0.765                     # the shown model's rules: C's
    pj = json.loads((hd / f"{short}__prediction.json").read_text())
    assert pj["iteration"] == 1 and pj["model"].startswith("C")         # every image outside the grid shows C now
    assert (paths.iterations(SAMPLE, "latest", "validation", ho) / f"{short}__progress.jpg").exists()
    lin = paths.iterations(SAMPLE, "history", "LINEAGE.md").read_text(encoding="utf-8")
    assert "C: C as stored" in lin and "green of A, C" in lin
    assert iteration.model_approach(st, 1)["label"] == "C"
    assert iteration.start_iteration(st, approaches.approach("C")) == 1   # C continues from its newest fine-tune
    assert iteration.start_iteration(st, approaches.approach("A")) == 0   # A from its stored model
    with pytest.raises(SystemExit):
        iteration.model_checkpoint(st, 1, approaches.approach("A"))     # iteration 1's model is not a fine-tune of A


def test_an_iteration_that_fine_tunes_a_and_c_on_the_same_labels(project, monkeypatch):
    from pathlib import Path

    from ink_iter import approaches, archive, ink9um_finetune

    _state()
    _ink9um_outputs(0)
    iteration.compose(SAMPLE, 0)
    iteration.refresh_latest(SAMPLE, 0)
    tr = SHEETS[1][0]
    ink = np.zeros((H, W), bool)
    ink[10:20, 10:20] = True
    sup = ink | np.pad(np.ones((5, 5), bool), ((40, H - 45), (60, W - 65)))
    stats = {"ink_mm2": 0.1, "no_ink_mm2": 0.3, "ink_auto_mm2": 0.1, "no_ink_auto_mm2": 0.3, "strokes": 0,
             "marks_in_guard_mm2": 0}
    seen = {"labels": [], "runs": [], "reads": []}

    def fake_compile(sample, st, sc, write=None, priority=None, models=None, **kw):
        seen["labels"].append(list(models))
        return {tr: (ink, sup, stats)}

    def fake_run(sc, st, lab, k, n, init=None, tag=None, keep=None, drawn_weight=None, ap=None, max_ink_share=None,
                 options=None, save_steps=None):
        seen["runs"].append((tag, str(init), sorted(lab), n))
        return {"checkpoint": f"/r/{tag}/ckpt.pth", "init": str(init), "steps": n, "supervised_mm2": 0.4,
                "ink_mm2": 0.1, "learning_rate": 1e-4, "augmentation": "spatial_only", "run": f"/r/{tag}"}

    def fake_predict(sample, k, checkpoint=None, references=False, ap=None, sheets=None, forward_only=False):
        seen["reads"].append((ap["label"], str(checkpoint)))
        rng = np.random.default_rng(20 + k)
        for name, _, _ in SHEETS:
            s = archive.load(sample).sheet(name)
            vd = iteration._views_dir(sample, k, s)
            vd.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(vd / f"{ap['id']}.npz", **{v + d: rng.random((H, W)).astype(np.float16)
                                                           for v in ap["views"] for d in ("", "|r")})
            od = iteration._ink9um_dir(sample, k, s, ap)
            approaches.write_ink9um_pngs(vd / f"{ap['id']}.npz", od, np.ones((H, W), bool), ap["views"])
            (od / "ink9um.json").write_text(json.dumps({"approach": ap["label"], "checkpoint": str(checkpoint)}))

    monkeypatch.setattr(iteration, "compile_all", fake_compile)
    monkeypatch.setattr(ink9um_finetune, "run", fake_run)
    monkeypatch.setattr(iteration, "_ink9um_predict_all", fake_predict)
    iteration.next_iteration(SAMPLE, steps=500, auto="all", models=["A", "C"], model="A,C", drawings=False)
    st = iteration.load_state(SAMPLE)
    m = st["models"]["1"]
    a, c = (approaches.approach(x) for x in "AC")
    assert m["folder"] == "iter_01_AC_autoAC" and m["approaches"] == ["A", "C"] and m["approach"] == "A"
    assert [r[0] for r in seen["runs"]] == ["iter_01_AC_autoAC_A_ink9um", "iter_01_AC_autoAC_C_ink9um"]
    assert seen["runs"][0][1] == str(approaches.stored_checkpoint(a))          # each from its stored model
    assert seen["runs"][1][1] == str(approaches.stored_checkpoint(c))
    assert seen["runs"][0][2] == seen["runs"][1][2] == [tr]                    # one set of labels for both
    assert seen["reads"] == [(x, str(Path(m["fine_tunes"][x]["checkpoint"]))) for x in "AC"]
    assert iteration.fine_tuned(st, 1) == ["A", "C"]
    assert iteration.start_iteration(st, c) == 1 and iteration.start_iteration(st, a) == 1
    assert str(iteration.model_checkpoint(st, 1, c)) == str(Path(m["fine_tunes"]["C"]["checkpoint"]))
    with pytest.raises(SystemExit):
        iteration.model_checkpoint(st, 1, approaches.approach("B"))           # B was not fine-tuned
    ho, short = SHEETS[0][0], SHEETS[0][1]
    rec = json.loads((paths.iterations(SAMPLE, "history", "iter_01_AC_autoAC", "validation", ho)
                      / f"{short}__approaches.json").read_text())
    assert rec["approaches"]["A"]["iteration"] == rec["approaches"]["C"]["iteration"] == 1
    assert rec["approaches"]["B"]["iteration"] == 0
    assert (paths.iterations(SAMPLE, "latest", "validation", ho) / f"{short}__progress.jpg").exists()
    rep = paths.iterations(SAMPLE, "history", "iter_01_AC_autoAC", "report.md").read_text(encoding="utf-8")
    assert "The fine-tunes" in rep and "A from A as stored" in rep and "C from C as stored" in rep
    assert "| A, C: A from A as stored" in paths.iterations(SAMPLE, "history", "LINEAGE.md").read_text(encoding="utf-8")
    seen["runs"].clear()
    iteration.next_iteration(SAMPLE, steps="A=300,C=200", auto="all", models=["A", "C"], drawings=False)  # both again
    m2 = iteration.load_state(SAMPLE)["models"]["2"]
    assert m2["approaches"] == ["A", "C"] and m2["folder"] == "iter_02_AC_autoAC"
    assert [r[3] for r in seen["runs"]] == [300, 200] and m2["steps"] == {"A": 300, "C": 200}
    assert iteration.made(iteration.load_state(SAMPLE), 2)["steps"] == "A 300, C 200"
    assert [r[1] for r in seen["runs"]] == [str(Path(m["fine_tunes"][x]["checkpoint"])) for x in "AC"]


def test_automatic_labels_from_two_approaches(project):
    """Ink where either approach's green is, no ink where either's red is, neither where they disagree."""
    from ink_iter import config

    cf = project / "config" / "iteration.yaml"                # the test sheet is 0.5 mm high: a narrower no-ink window
    cf.write_text(cf.read_text(encoding="utf-8").replace("no_ink_radius_mm: 0.27", "no_ink_radius_mm: 0.05")
                  .replace("auto_edge_margin_mm: 0.27", "auto_edge_margin_mm: 0.02")
                  .replace("no_ink_block_mm: 1.0", "no_ink_block_mm: 0.2"),
                  encoding="utf-8")
    config.load.cache_clear()
    _state()
    name = SHEETS[1][0]
    a, c = np.full((H, W), 0.26, np.float16), np.full((H, W), 0.26, np.float16)
    a[8:32, 4:26], c[8:32, 4:26] = 0.95, 0.5                  # A's stroke, C neutral there: ink
    a[8:32, 29:51], c[8:32, 29:51] = 0.5, 0.95                # C's stroke, A neutral: ink
    a[8:32, 54:76] = 0.95                                     # A's stroke where C is sure there is none: neither
    od = paths.iterations(SAMPLE, "history", "iter_00", "_sheets", name, "ink9um_views")
    od.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(od / "ink9um.npz", **{v + d: a for v in ("base", "rot180") for d in ("", "|r")})
    np.savez_compressed(od / "C.npz", **{v + d: c for v in ("rot180", "flipy") for d in ("", "|r")})
    sheet = iteration.archive.load(SAMPLE).sheet(name)
    ink, cert, red = iteration.auto_maps(SAMPLE, sheet, 8.64, 0, ["A", "C"])
    assert ink[20, 15] and ink[20, 40] and not ink[20, 65] and not red[20, 65]
    assert red[50, 40] and not (ink & red).any() and cert[20, 15] > 0
    ink_a, _, _ = iteration.auto_maps(SAMPLE, sheet, 8.64, 0)    # default (config labels.auto_models): A alone
    assert ink_a[20, 15] and ink_a[20, 65] and not ink_a[20, 40]


def test_folder_names_say_what_differs():
    assert iteration.folder_name(1, 0, 0) == "iter_01"
    assert iteration.folder_name(1, 0, 0, None, "you", "C", ["A", "C"]) == "iter_01_C_autoAC"
    assert iteration.folder_name(2, 0, 1, 4.0, "you", "C", ["A"]) == "iter_02_from_00_labels_01_C_w4"
    assert (iteration.folder_name(2, 1, 1, 4.0, "you", "ABC", ["A", "C"], "orange", 1.0)
            == "iter_02_ABC_autoAC_orange_band1_w4")


def test_steps_per_approach():
    assert iteration.steps_per(None, ["A", "C"], 300) == {"A": 300, "C": 300}
    assert iteration.steps_per("400", ["A", "C"], 300) == {"A": 400, "C": 400}
    assert iteration.steps_per("A=300,C=300,B=500", ["A", "B", "C"], 1) == {"A": 300, "B": 500, "C": 300}
    assert iteration.steps_per({"A": 100}, ["A", "C"], 300) == {"A": 100, "C": 300}
    with pytest.raises(SystemExit):
        iteration.steps_per("B=500", ["A", "C"], 300)                    # B is not fine-tuned here


def test_cells_filled_over_holes_are_not_the_sheet(project):
    """The first extraction's clean-sheet mask 2 (voxels filled into a hole) is not the sheet's own surface."""
    from PIL import Image

    from ink_iter import archive

    _state()
    sc = archive.load(SAMPLE)
    s = sc.sheet(SHEETS[1][0])
    m = np.ones((H, W), np.uint8)
    m[10:20, 10:30] = 2
    Image.fromarray(m).save(s.grid_mask)
    own = iteration._sheet(SAMPLE, s)
    assert not own[10:20, 10:30].any() and own[30:40, 40:60].all()
