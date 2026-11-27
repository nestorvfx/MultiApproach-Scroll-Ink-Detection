"""Marks drawn on the iteration grid map back to the sheet (no GPU): the panel's box, the 1/4 scale, the rule's panel
and the title bands ignored."""
import numpy as np
from PIL import Image

from ink_iter import approaches, gridmarks, images

CFG = {"ink_hue_deg": [85, 160], "likely_hue_deg": [20, 50], "letter_hue_deg": [200, 270], "no_ink_hue_deg": [345, 15], "min_saturation": 0.35,
       "min_value": 0.25, "min_component_px": 4}


def test_grid_marks_map_back_to_the_sheet(tmp_path, monkeypatch):
    from ink_iter import config

    monkeypatch.setattr(config, "load", lambda: {"compare": {"scale": 0.25, "max_width_px": 65000, "columns": 2,
                                                             "jpeg_quality": 95}})
    H, W = 400, 300
    titles = [f"panel {i}" for i in range(1, 4)] + ["rule: almost certain"]      # a 2 x 2 grid, as iteration 0's
    gray = np.full((H, W), 60, np.uint8)
    rule = np.repeat(gray[..., None], 3, 2)
    rule[50:90, 20:60] = (0, 230, 0)                                   # the rule's own colours
    rule[200:240, 100:140] = (235, 200, 0)
    panels = [(t, gray) for t in titles[:3]] + [(titles[3], rule)]
    rec = approaches.compare_image(panels, 8.64, tmp_path / "grid.jpg")
    im = Image.open(tmp_path / "grid.jpg").convert("RGB")
    g = approaches.grid_layout(titles, H, W, band=rec["band"])
    x, y, w, h = g["boxes"][1]                                         # draw on panel 2 (A)
    a = np.asarray(im).copy()
    a[y + 10:y + 20, x + 5:x + 25] = images.GREEN                     # panel rows 10-19, cols 5-24
    a[y + 40:y + 45, x + 30:x + 40] = images.RED
    a[y - 5:y - 1, x + 2:x + 30] = images.GREEN                       # in the title band: ignored
    Image.fromarray(a).save(tmp_path / "grid.png")                    # lossless: exact pixel counts below
    m, per = gridmarks.panel_marks(tmp_path / "grid.png", {"image": rec, "panels": titles}, (H, W), CFG)
    assert per[1]["partial_px"] == 200 and per[1]["no_ink_px"] == 50 and per[1]["letter_px"] == 0
    assert all(p["partial_px"] == 0 for p in per if p["panel"] != 2)
    ink = m.partial
    assert ink[40:80, 20:100].all() and not ink[:40].any() and not ink[80:].any() and not ink[:, 100:].any()
    assert m.no_ink[160:180, 120:160].all() and not (ink & m.no_ink).any() and not m.letter.any()
    assert len(per) == 3 and rec["grid"] == [2, 2]                     # the rules' panel, the last, is never read


def test_three_approach_grid_reads_the_map_panels_only(tmp_path, monkeypatch):
    from ink_iter import config

    monkeypatch.setattr(config, "load", lambda: {"compare": {"scale": 0.25, "max_width_px": 65000, "columns": 2,
                                                             "jpeg_quality": 95}})
    H, W = 200, 160
    gray = np.full((H, W), 60, np.uint8)
    rule = np.repeat(gray[..., None], 3, 2)
    titles = [t for x in "ABC" for t in (f"{x}: map", f"{x}'s rules")]          # per row: the map | its rules
    rec = approaches.compare_image([(t, gray if i % 2 == 0 else rule) for i, t in enumerate(titles)], 8.64,
                                   tmp_path / "grid.jpg", cols=2)
    im = np.asarray(Image.open(tmp_path / "grid.jpg").convert("RGB")).copy()
    g = approaches.grid_layout(titles, H, W, cols=2, band=rec["band"])
    for i in range(6):                                                 # the same green stroke on every panel
        x, y, w, h = g["boxes"][i]
        im[y + 10:y + 15, x + 10:x + 20] = images.GREEN
    Image.fromarray(im).save(tmp_path / "grid.png")
    m, per = gridmarks.panel_marks(tmp_path / "grid.png", {"image": rec, "panels": titles,
                                                           "drawable_panels": [0, 2, 4]}, (H, W), CFG)
    assert rec["grid"] == [3, 2] and [p["panel"] for p in per] == [1, 3, 5]    # the rules' panels are never read
    assert all(p["partial_px"] == 50 for p in per) and m.partial.sum() == 50 * 16


def test_experiment_image_marks_read_the_first_panel_only(tmp_path, monkeypatch):
    from ink_iter import config

    monkeypatch.setattr(config, "load", lambda: {"compare": {"scale": 0.25, "max_width_px": 65000, "columns": 2,
                                                             "jpeg_quality": 95}})
    H, W = 200, 160
    gray = np.full((H, W), 60, np.uint8)
    rule = np.repeat(gray[..., None], 3, 2)
    rule[10:30, 10:30] = (235, 200, 0)
    rec = approaches.compare_image([("A fine-tuned 300 steps", gray), ("rule: almost certain", rule)], 8.64,
                                   tmp_path / "exp.jpg", cols=2)
    im = np.asarray(Image.open(tmp_path / "exp.jpg").convert("RGB")).copy()
    g = approaches.grid_layout(["", ""], H, W, cols=2, band=rec["band"])
    x, y, w, h = g["boxes"][0]
    im[y + 5:y + 10, x + 10:x + 20] = images.BLUE                      # a whole letter
    Image.fromarray(im).save(tmp_path / "exp.png")
    m, per = gridmarks.experiment_marks(tmp_path / "exp.png", (H, W), CFG)
    assert per == [{"panel": 1, "partial_px": 0, "letter_px": 50, "no_ink_px": 0, "likely_px": 0,
                    "title": "A fine-tuned"}]
    assert m.letter[20:40, 40:80].all() and m.letter.sum() == 50 * 16 and not m.no_ink.any() and not m.partial.any()


def test_short_names_of_both_extractions():
    """grid-marks finds a sheet's images by its short name: p<rank> (main extraction) or site<i>_sheet<j>."""
    from ink_iter.archive import short_name

    assert short_name("PHerc0211_20250821151803_v2_p001") == "p001"
    assert short_name("PHerc1218_20250521120456_site1_sheet2") == "site1_sheet2"
