"""Drawings -> ink / supervision (labels.py), on synthetic drawings: the three kinds of mark and what each teaches."""
import numpy as np
import pytest
from PIL import Image

from ink_iter import images, labels

CFG = {"ink_hue_deg": [85, 160], "likely_hue_deg": [20, 50], "letter_hue_deg": [200, 270], "no_ink_hue_deg": [345, 15], "min_saturation": 0.35,
       "min_value": 0.25, "min_component_px": 4, "edge_ignore_px": 2, "letter_gap_mm": 0.5, "partial_band_mm": 1.0,
       "no_ink_ratio": 3.0, "no_ink_block_mm": 0.2}
PITCH = 8.64                    # 1 mm = 115.7 px


def _gray(h=300, w=400, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(20, 235, (h, w)).astype(np.uint8)


def _save(tmp_path, rgb, name="d.png"):
    p = tmp_path / name
    Image.fromarray(rgb, "RGB").save(p)
    return p


def _z(shape):
    return np.zeros(shape, bool)


def test_three_colours_roundtrip_exact(tmp_path):
    g = _gray()
    m = labels.Marks(_z(g.shape), _z(g.shape), _z(g.shape))
    m.partial[100:140, 50:200] = True
    m.letter[20:60, 250:300] = True
    m.no_ink[200:260, 250:380] = True
    r = labels.read_marks(_save(tmp_path, labels.paint(g, m)), g.shape, CFG)
    assert (r.partial == m.partial).all() and (r.letter == m.letter).all() and (r.no_ink == m.no_ink).all()


def test_orange_is_protected_from_automatic_no_ink(tmp_path):
    g = _gray()
    m = labels.Marks(_z(g.shape), _z(g.shape), _z(g.shape), _z(g.shape))
    m.likely[50:250, 300:390] = True                                 # very likely ink, painted orange
    r = labels.read_marks(_save(tmp_path, labels.paint(g, m)), g.shape, CFG)
    assert (r.likely == m.likely).all() and not r.ink.any() and not r.no_ink.any()
    m.partial[20:30, 20:60] = True
    lab, sup, st = labels.compile_labels(m, np.ones(g.shape, bool), _z(g.shape), PITCH, CFG,
                                         no_ink_pool=np.ones(g.shape, bool), auto_ink=m.likely.copy())
    assert not sup[m.likely].any() and st["likely_mm2"] > 0          # neither ink nor no ink where it is orange


def test_combined_marks_a_stroke_marked_again_as_a_whole_letter_is_blue(tmp_path):
    """New marks on top of an earlier drawing (grid_diff_marks, grid-marks): strokes first marked green and later
    painted blue as a whole letter stay blue after painting and reading back, so the letter's box covers it all."""
    H, W = 300, 300
    old = labels.Marks(_z((H, W)), _z((H, W)), _z((H, W)))
    old.partial[100:200, 100:110] = True                             # the letter's stem, first marked green
    old.no_ink[100:200, 112:120] = True                              # red beside it
    new = labels.Marks(_z((H, W)), _z((H, W)), _z((H, W)))
    new.letter[100:200, 100:110] = True                              # the stem again, now blue ...
    new.letter[190:200, 100:180] = True                              # ... with its foot: the whole letter
    new.no_ink[100:200, 108:115] = True                              # red brushed over the stroke's edge
    g = _gray(H, W)
    for c in (old | new, new | old):
        r = labels.read_marks(_save(tmp_path, labels.paint(g, c)), (H, W), CFG)
        assert r.letter[150, 105] and not r.partial.any() and (r.letter == new.letter).all()
        assert not r.no_ink[150, 108] and r.no_ink[150, 116]          # ink wins over red
        box = labels.letter_boxes(r.letter, CFG["letter_gap_mm"] * 1000 / PITCH)
        assert box[150, 150] and box[105, 175]                       # the whole letter's box


def test_grayscale_background_is_never_a_mark(tmp_path):
    g = _gray()
    assert not labels.read_marks(_save(tmp_path, np.repeat(g[..., None], 3, 2)), g.shape, CFG).any()


def test_antialiased_edges_and_specks(tmp_path):
    g = np.full((200, 200), 128, np.uint8)
    rgb = np.repeat(g[..., None], 3, 2).astype(np.float32)
    ink = _z(g.shape)
    ink[80:120, 40:160] = True
    rgb[ink] = images.GREEN
    edge = _z(g.shape)
    edge[78:80, 40:160] = True                                       # 50 % yellow over gray: saturation 0.5
    rgb[edge] = 0.5 * rgb[edge] + 0.5 * np.array(images.GREEN)
    rgb[10:11, 10:12] = images.GREEN                                 # a 2-px speck: dropped
    r = labels.read_marks(_save(tmp_path, (rgb + 0.5).astype(np.uint8)), g.shape, CFG)
    assert r.partial[ink].all() and r.partial[edge].all() and not r.partial[10, 10]


def test_other_colours_are_ignored_and_reported(tmp_path):
    g = np.full((100, 100), 128, np.uint8)
    rgb = np.repeat(g[..., None], 3, 2)
    rgb[10:30, 10:30] = (255, 255, 0)                                # yellow (the old partial colour)
    rgb[40:60, 40:60] = (255, 0, 255)                                # magenta
    rgb[70:90, 70:90] = (0, 255, 255)                                # cyan
    p = _save(tmp_path, rgb)
    assert not labels.read_marks(p, g.shape, CFG).any()
    assert labels.unrecognised_px(p, g.shape, CFG) == 3 * 400


def test_size_mismatch_is_refused(tmp_path):
    g = _gray(100, 120)
    with pytest.raises(ValueError, match="without resizing"):
        labels.read_marks(_save(tmp_path, np.repeat(g[..., None], 3, 2)), (101, 120), CFG)


def test_transparent_pixels_are_not_marks(tmp_path):
    rgba = np.zeros((50, 50, 4), np.uint8)
    rgba[..., :3] = images.GREEN
    rgba[:, :25, 3] = 255
    p = tmp_path / "a.png"
    Image.fromarray(rgba, "RGBA").save(p)
    r = labels.read_marks(p, (50, 50), CFG)
    assert r.partial[:, :25].all() and not r.partial[:, 25:].any()


def test_whole_letter_teaches_its_box_and_nothing_beyond():
    H, W = 300, 300
    m = labels.Marks(_z((H, W)), _z((H, W)), _z((H, W)))
    m.letter[100:200, 100:110] = True                                # an L: a stem ...
    m.letter[190:200, 100:180] = True                                # ... and a foot
    m.letter[178:184, 185:190] = True                                # a separate stroke ~8 px away: the same letter
    m.letter[20:30, 250:260] = True                                  # a stroke 0.6 mm away: another letter
    lab, sup, st = labels.compile_labels(m, np.ones((H, W), bool), _z((H, W)), PITCH, CFG)
    assert lab[150, 105] and lab[195, 150] and lab[180, 187]
    assert sup[150, 150] and not lab[150, 150]                       # inside the box: no ink
    assert not sup[50, 150] and not sup[150, 250]                    # outside the box: ignored
    assert not sup[150, 111]                                         # the rim just outside the stroke
    assert st["letters"] == 2 and st["no_ink_letter_box_mm2"] > 0 and st["no_ink_auto_mm2"] == 0


def test_partial_stroke_band_is_ignored_and_automatic_no_ink_comes_from_the_rule():
    H, W = 600, 900
    m = labels.Marks(_z((H, W)), _z((H, W)), _z((H, W)))
    m.partial[280:300, 400:500] = True                               # a partial stroke
    pool = np.ones((H, W), bool)
    pool[:, 700:] = False                                            # the no-ink rule says nothing on the right
    lab, sup, st = labels.compile_labels(m, np.ones((H, W), bool), _z((H, W)), PITCH, CFG, no_ink_pool=pool)
    band = CFG["partial_band_mm"] * 1000 / PITCH
    neg = (sup > 0) & (lab == 0)
    yy, xx = np.nonzero(neg)
    d = np.hypot(np.clip(yy, 280, 299) - yy, np.clip(xx, 400, 499) - xx)
    assert d.min() > band                                            # nothing within the band is taught as no ink
    assert not neg[:, 700:].any()                                    # only the rule's pixels
    assert st["no_ink_auto_mm2"] == pytest.approx(3 * st["ink_partial_mm2"], rel=0.15)
    assert st["ignored_band_mm2"] > 0 and lab[290, 450]
    _, sup0, st0 = labels.compile_labels(m, np.ones((H, W), bool), _z((H, W)), PITCH, CFG)
    assert st0["no_ink_mm2"] == 0 and (sup0 > 0).sum() == (lab > 0).sum()   # --auto none / ink: the marks alone


def test_small_pool_is_taken_whole():
    """When the rule's eligible pixels total less than the target (3 x the ink), every one of them is taken, small
    patches between the disc grid's centres too."""
    H, W = 600, 900
    m = labels.Marks(_z((H, W)), _z((H, W)), _z((H, W)))
    m.partial[100:200, 100:400] = True                               # much ink: a large target
    pool = np.zeros((H, W), bool)
    pool[450:455, 600:606] = True                                    # tiny patches off every grid centre
    pool[503:507, 751:755] = True
    neg = labels.auto_no_ink(pool, m.partial, m.partial, np.ones((H, W), bool), PITCH, CFG)
    assert (neg == pool).all()


def test_red_wins_inside_the_partial_band():
    H, W = 400, 600
    m = labels.Marks(_z((H, W)), _z((H, W)), _z((H, W)))
    m.partial[190:210, 250:350] = True
    m.no_ink[230:240, 250:350] = True                                # red right next to the stroke: certain no ink
    lab, sup, st = labels.compile_labels(m, np.ones((H, W), bool), _z((H, W)), PITCH, CFG,
                                         no_ink_pool=np.ones((H, W), bool))
    assert sup[235, 300] and not lab[235, 300] and not sup[220, 300]  # red taught; the unpainted band still ignored
    assert st["no_ink_red_mm2"] > 0


def test_red_touching_ink_is_never_dropped():
    H, W = 300, 400
    m = labels.Marks(_z((H, W)), _z((H, W)), _z((H, W)))
    m.partial[100:120, 100:300] = True
    m.no_ink[120:140, 100:300] = True                                # red painted up to the stroke's edge
    auto = _z((H, W))
    auto[160:180, 100:300] = True                                    # automatic ink, with red up to it too
    m.no_ink[140:160, 100:300] = True
    lab, sup, st = labels.compile_labels(m, np.ones((H, W), bool), _z((H, W)), PITCH, CFG, auto_ink=auto)
    assert lab[110, 200] and lab[170, 200]
    assert sup[120:160, 100:300].all() and not lab[120:160, 100:300].any()   # every red pixel taught, edges too
    assert not sup[99, 200] and not sup[181, 200]                    # unpainted: the rim stays ignored


def test_drawn_red_wins_over_automatic_ink_and_automatic_ink_gets_automatic_no_ink():
    H, W = 300, 300
    auto = _z((H, W))
    auto[100:140, 100:200] = True                                    # the almost-certain rule's area
    m = labels.Marks(_z((H, W)), _z((H, W)), _z((H, W)))
    m.no_ink[100:140, 180:200] = True                                # red over part of it: red wins (2026-10-26)
    m.partial[50:60, 20:40] = True
    m.no_ink[50:60, 30:40] = True                                    # your red over your green: ink wins (2026-10-15)
    pool = np.ones((H, W), bool)
    pool[90:150, 90:210] = False                                     # the no-ink rule never touches the ink
    lab, sup, st = labels.compile_labels(m, np.ones((H, W), bool), _z((H, W)), PITCH, CFG, auto_ink=auto,
                                         no_ink_pool=pool)
    assert lab[120, 150] and not lab[120, 190] and sup[120, 190]     # automatic ink, but your red under it is no ink
    assert lab[55, 35]                                               # among your marks ink wins
    assert st["ink_auto_mm2"] > 0 and st["no_ink_auto_mm2"] == pytest.approx(3 * st["ink_auto_mm2"], rel=0.2)
    assert not ((sup > 0) & (lab == 0))[90:150, 90:175].any()        # no automatic no ink next to it, off the pool


def test_guard_and_surface():
    H, W = 200, 200
    m = labels.Marks(_z((H, W)), _z((H, W)), _z((H, W)))
    m.letter[50:100, 50:60] = True
    valid = np.ones((H, W), bool)
    valid[:, 150:] = False
    blank = _z((H, W))
    blank[:, 55:] = True
    lab, sup, st = labels.compile_labels(m, valid, blank, PITCH, CFG, no_ink_pool=np.ones((H, W), bool))
    assert lab[70, 52] and not sup[70, 57] and st["marks_in_guard_mm2"] > 0
    assert not sup[:, 55:].any()                                     # nothing in the guard zone or off the surface


def test_an_earlier_iterations_labels_stay_underneath():
    """--base-labels: the labels an earlier iteration trained on, read back from its __labels_used.png exactly, stay
    under the new ones; ink always wins either way."""
    H, W = 100, 100
    lab, sup = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
    lab[10:20, 10:20] = sup[10:20, 10:20] = 1                         # new ink
    sup[30:40, 10:20] = 1                                            # new no ink
    old_lab, old_sup = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
    old_lab[50:60, 50:60] = old_sup[50:60, 50:60] = 1                # earlier ink, unlabelled now
    old_lab[30:35, 10:20] = old_sup[30:35, 10:20] = 1                # earlier ink, now under new no ink
    old_sup[70:80, 70:80] = old_sup[10:12, 10:20] = 1                # earlier no ink; part of it is ink now
    view = labels.training_view(_gray(H, W), old_lab, old_sup)       # as the history keeps them
    ink, no_ink = (view == images.GREEN).all(-1), (view == images.RED).all(-1)
    assert (ink == (old_lab > 0)).all() and (no_ink == ((old_sup > 0) & (old_lab == 0))).all()
    lab2, sup2, st = labels.add_base(lab, sup, {"ink_partial_mm2": 1.0}, ink, no_ink, PITCH)
    assert lab2[55, 55] and lab2[32, 15] and lab2[11, 15] and lab2[15, 15]      # ink wins, both ways
    assert sup2[75, 75] and not lab2[75, 75] and sup2[37, 15] and not lab2[37, 15]
    px = (PITCH / 1000) ** 2
    assert st["ink_base_mm2"] == pytest.approx(150 * px, abs=1e-3) and st["no_ink_base_mm2"] == pytest.approx(100 * px, abs=1e-3)
    assert st["ink_mm2"] == pytest.approx(250 * px, abs=1e-3) and st["ink_partial_mm2"] == 1.0


def test_training_view_colours():
    g = np.full((10, 10), 100, np.uint8)
    lab = np.zeros((10, 10), np.uint8)
    sup = np.zeros((10, 10), np.uint8)
    lab[2, 2] = sup[2, 2] = 1
    sup[5, 5] = 1
    v = labels.training_view(g, lab, sup)
    assert tuple(v[2, 2]) == images.GREEN
    assert v[5, 5, 0] > v[5, 5, 2]
    assert v[8, 8, 0] < 100
