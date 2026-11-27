"""Your drawings and the automatic labels -> the labels fine-tuning uses (docs/METHOD.md).

A drawing is `latest/training/<sheet>/<short>__draw.png` (marks painted on the sheet's grid image are read into it by
`ink-iter grid-marks`). Four colours, each a kind of label (the same colours as the grids' rules panel):

    green   certain ink: a stroke you can see (part of a letter, or all of it)
    orange  very likely ink: not trained on, but never taught as no ink either (protected)
    red     papyrus you are certain holds no ink
    blue    a whole letter: every stroke of one letter (its box's unpainted inside = no ink)

and two kinds found without drawing, from A's rules of one iteration (`--auto-from`, config labels.auto_from; by
default the current one), chosen by `--auto` (config labels.auto; no-ink by default):

    automatic ink     A smoothed at stroke scale at or above labels.auto_ink_level (the almost-certain rule, 0.75)
    automatic no ink  the almost-certainly-not-ink rule's pixels (approaches.certain_no_ink: A at most 0.28 everywhere
                      within ± 0.27 mm), taken in discs of no_ink_block_mm beyond the partial bands until they total
                      no_ink_ratio times the sheet's ink (3: ink is then 25 %, its share in A's training data)

What training sees, per pixel (config `labels:`; docs/METHOD.md §6):

    ink      green, blue, automatic ink
    no ink   red; inside each whole letter's bounding box (its strokes grouped within letter_gap_mm), every unpainted
             pixel; automatic no ink. What you drew wins (2026-10-26): automatic ink never on your red, a letter
             box or orange; automatic no ink never on any ink; among your marks ink wins over red and letter boxes
    ignored  orange; within partial_band_mm of a green stroke (the rest of its letter may be ink: never taught as
             automatic no ink, only red there), the edge_ignore_px rim just outside every ink mark (except where it is
             painted red), every other pixel, pixels off the surface and in the guard zone

Your marks are never left out of training: the drawn ink stays when the fine-tune caps the ink share
(ink9um_finetune.cap_ink_share), and red counts everywhere on the surface, up to the edge of any ink.

Priority: your ink marks, then red, orange and the letter boxes, then automatic ink, then automatic no ink. Only
saturated pixels count (brush edges down to 35 % saturation; specks under 4 px are dropped).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ink_iter import images


@dataclass
class Marks:
    partial: np.ndarray                 # green: certain ink (a stroke; nothing assumed about its surroundings)
    letter: np.ndarray                  # blue: a whole letter
    no_ink: np.ndarray                  # red
    likely: np.ndarray | None = None    # orange: very likely ink (protected)

    def __post_init__(self):
        if self.likely is None:
            self.likely = np.zeros_like(self.partial)

    @property
    def ink(self) -> np.ndarray:
        return self.partial | self.letter

    def any(self) -> bool:
        return bool(self.partial.any() or self.letter.any() or self.no_ink.any() or self.likely.any())

    def __or__(self, o: "Marks") -> "Marks":
        """Two sets of marks combined (several panels, a new drawing on top of an earlier one): ink wins over red, red
        over orange; a pixel green in one and blue in the other is blue (a stroke marked again as part of a whole
        letter: the letter keeps all its strokes, so its box is the whole letter's)."""
        letter = self.letter | o.letter
        ink = self.ink | o.ink
        no_ink = (self.no_ink | o.no_ink) & ~ink
        return Marks((self.partial | o.partial) & ~letter, letter, no_ink, (self.likely | o.likely) & ~ink & ~no_ink)

    @classmethod
    def empty(cls, shape) -> "Marks":
        z = np.zeros(shape, bool)
        return cls(z, z.copy(), z.copy(), z.copy())


def _ranges(v) -> list[tuple[float, float]]:
    """[lo, hi] or [[lo, hi], ...] in degrees; a range with lo > hi wraps through 0 (red: [345, 15])."""
    return [tuple(v)] if not isinstance(v[0], (list, tuple)) else [tuple(r) for r in v]


def _hue_mask(rgb: np.ndarray, hues, s_min: float, v_min: float, cand: np.ndarray) -> np.ndarray:
    r, g, b = (rgb[..., i][cand].astype(np.float32) for i in range(3))
    mx = np.maximum(np.maximum(r, g), b)
    c = mx - np.minimum(np.minimum(r, g), b)
    c_safe = np.maximum(c, 1e-6)
    h = np.where(mx == r, ((g - b) / c_safe) % 6, np.where(mx == g, (b - r) / c_safe + 2, (r - g) / c_safe + 4)) * 60
    in_hue = np.zeros(h.shape, bool)
    for lo, hi in _ranges(hues):
        in_hue |= ((h >= lo) & (h <= hi)) if lo <= hi else ((h >= lo) | (h <= hi))
    ok = (c >= s_min * mx) & (mx >= v_min * 255) & in_hue
    out = np.zeros(rgb.shape[:2], bool)
    out[cand] = ok
    return out


def _drop_specks(m: np.ndarray, min_px: int) -> np.ndarray:
    if min_px <= 1 or not m.any():
        return m
    from scipy.ndimage import label

    lab, n = label(m, structure=np.ones((3, 3), bool))
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_px
    keep[0] = False
    return keep[lab]


def _coloured(rgb: np.ndarray, alpha: np.ndarray | None, cfg: dict) -> np.ndarray:
    mx = rgb.max(axis=-1).astype(np.int16)
    cand = (mx - rgb.min(axis=-1).astype(np.int16)) >= cfg["min_saturation"] * mx
    cand &= mx >= cfg["min_value"] * 255
    return cand & alpha if alpha is not None else cand


def marks_in_rgb(rgb: np.ndarray, cfg: dict, alpha: np.ndarray | None = None) -> Marks:
    """The four kinds of mark in an RGB image (any size: a drawing, or one panel of a grid image)."""
    cand = _coloured(rgb, alpha, cfg)

    def kind(key: str) -> np.ndarray:
        return _drop_specks(_hue_mask(rgb, cfg[key], cfg["min_saturation"], cfg["min_value"], cand),
                            cfg["min_component_px"])

    partial, letter, no_ink, likely = (kind("ink_hue_deg"), kind("letter_hue_deg"), kind("no_ink_hue_deg"),
                                       kind("likely_hue_deg"))
    letter &= ~partial
    no_ink &= ~(partial | letter)
    return Marks(partial, letter, no_ink, likely & ~(partial | letter | no_ink))


def _load_rgb(path: Path, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray | None]:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(path)
    if (im.height, im.width) != tuple(shape):
        raise ValueError(f"{path}: {im.width} × {im.height} px, but the sheet is {shape[1]} × {shape[0]} px — "
                         f"draw on the image as delivered, without resizing or cropping")
    alpha = None
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        alpha = np.asarray(im)[..., 3] >= 128
    return np.asarray(im.convert("RGB")), alpha


def read_marks(path: Path, shape: tuple[int, int], cfg: dict) -> Marks:
    """The marks of a drawing; the drawing must have the sheet's pixel size."""
    rgb, alpha = _load_rgb(path, shape)
    return marks_in_rgb(rgb, cfg, alpha)


def unrecognised_px(path: Path, shape: tuple[int, int], cfg: dict) -> int:
    """Coloured pixels of a drawing that are none of the four colours (a brush of another colour is not read)."""
    rgb, alpha = _load_rgb(path, shape)
    m = marks_in_rgb(rgb, cfg, alpha)
    return int((_coloured(rgb, alpha, cfg) & ~(m.ink | m.no_ink | m.likely)).sum())


def paint(gray: np.ndarray, m: Marks) -> np.ndarray:
    """RGB: the grayscale background with the marks in their colours."""
    rgb = np.repeat(gray[..., None], 3, axis=2)
    rgb[m.no_ink] = images.RED
    rgb[m.likely] = images.ORANGE
    rgb[m.letter] = images.BLUE
    rgb[m.partial] = images.GREEN
    return rgb


# ------------------------------------------------------------------------------------------------- negatives
def _within(mask: np.ndarray, dist_px: float) -> np.ndarray:
    """Pixels within dist_px of `mask` (computed on the mask's bounding box, padded)."""
    from scipy.ndimage import distance_transform_edt

    out = np.zeros(mask.shape, bool)
    if not mask.any():
        return out
    ys, xs = np.nonzero(mask)
    p = int(np.ceil(dist_px)) + 2
    y0, y1 = max(0, ys.min() - p), min(mask.shape[0], ys.max() + p + 1)
    x0, x1 = max(0, xs.min() - p), min(mask.shape[1], xs.max() + p + 1)
    out[y0:y1, x0:x1] = distance_transform_edt(~mask[y0:y1, x0:x1]) <= dist_px
    return out


def letter_boxes(letter: np.ndarray, gap_px: float) -> np.ndarray:
    """The unpainted pixels inside each whole letter's bounding box; strokes closer than gap_px are one letter."""
    from scipy import ndimage

    out = np.zeros(letter.shape, bool)
    if not letter.any():
        return out
    groups, _ = ndimage.label(_within(letter, gap_px / 2), structure=np.ones((3, 3), bool))
    for sl in ndimage.find_objects(np.where(letter, groups, 0)):
        if sl is not None:
            out[sl] = True
    return out & ~letter


def auto_no_ink(pool: np.ndarray, ink: np.ndarray, partial: np.ndarray, usable: np.ndarray, pitch_um: float,
                cfg: dict, seed: int = 0, target: int | None = None) -> np.ndarray:
    """Automatic no ink: the no-ink rule's pixels (`pool`) on the surface, off the ink and beyond the partial bands,
    gathered in discs of no_ink_block_mm centred on such pixels at random (of each disc only such pixels) until they
    total no_ink_ratio times the ink's area (or `target` pixels). When the sheet holds no more than that, every such
    pixel is taken (the discs' centres lie on a grid and would miss small patches). Seeded: the same labels give the
    same pixels, and a larger target the same pixels and more."""
    out = np.zeros(ink.shape, bool)
    if not ink.any() and target is None:
        return out
    mm_px = 1000 / pitch_um
    R = max(1, int(round(cfg["no_ink_block_mm"] / 2 * mm_px)))
    ok = pool & usable & ~ink & ~_within(partial, cfg["partial_band_mm"] * mm_px)
    target, n = (cfg["no_ink_ratio"] * int(ink.sum()) if target is None else int(target)), 0
    if target <= 0:
        return out
    if int(ok.sum()) <= target:                                       # the sheet holds less than the target: all of it
        return ok.copy()
    cy, cx = np.nonzero(ok[::R, ::R])                                 # centres half a disc apart (they overlap)
    dy, dx = np.ogrid[-R:R + 1, -R:R + 1]
    disc = dy ** 2 + dx ** 2 <= R * R
    H, W = out.shape
    for i in np.random.default_rng(seed).permutation(len(cy)):
        if n >= target:
            break
        y0, x0 = cy[i] * R - R, cx[i] * R - R
        ys, xs = slice(max(0, y0), min(H, y0 + 2 * R + 1)), slice(max(0, x0), min(W, x0 + 2 * R + 1))
        new = disc[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0] & ok[ys, xs] & ~out[ys, xs]
        out[ys, xs] |= new
        n += int(new.sum())
    return out


# ------------------------------------------------------------------------------------------------- compile
def compile_labels(m: Marks, valid: np.ndarray, blank: np.ndarray, pitch_um: float, cfg: dict,
                   auto_ink: np.ndarray | None = None, no_ink_pool: np.ndarray | None = None,
                   seed: int = 0, auto_neg: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """(ink label uint8, supervision uint8, stats) on the sheet's pixel grid from the marks and, optionally, the
    automatic labels: auto_ink (a mask: automatic ink) and no_ink_pool (the no-ink rule's mask, drawn from by
    auto_no_ink), or auto_neg (the automatic no ink already chosen, e.g. tta_no_ink's)."""
    mm_px = 1000 / pitch_um
    usable = valid & ~blank
    # what you drew wins over the automatic labels (2026-10-26: "The labels that I drew have priority against
    # the automatic labels"): your red and your letters' boxes keep automatic ink out, as your orange does; among your
    # own marks ink wins (2026-10-15): your green and blue are never taken over by your red or a letter box
    box = letter_boxes(m.letter, cfg["letter_gap_mm"] * mm_px) & ~m.ink & ~m.likely
    drawn_neg = (m.no_ink | box) & ~m.ink
    auto = auto_ink & ~(m.ink | m.likely | drawn_neg) if auto_ink is not None else np.zeros(valid.shape, bool)
    ink = m.ink | auto
    red = m.no_ink & ~ink
    box = box & ~ink
    rim = _within(ink, cfg["edge_ignore_px"]) & ~ink
    rim_drawn = _within(m.ink, cfg["edge_ignore_px"]) & ~ink          # a letter box keeps clear of your own ink only
    band = _within(m.partial, cfg["partial_band_mm"] * mm_px) & ~ink
    if auto_neg is not None:
        neg_auto = auto_neg & usable & ~m.likely & ~band
    else:
        neg_auto = (auto_no_ink(no_ink_pool, ink & usable, m.partial, usable & ~m.likely, pitch_um, cfg, seed)
                    if no_ink_pool is not None else np.zeros(valid.shape, bool))
    neg = (red | (box & ~rim_drawn) | (neg_auto & ~rim)) & ~ink & usable   # your red counts up to the ink's edge
    lab = ink & usable
    sup = lab | neg
    px_mm2 = (pitch_um / 1000) ** 2

    def mm2(a) -> float:
        return round(float(a.sum()) * px_mm2, 3)

    from scipy.ndimage import label

    stats = {"ink_partial_mm2": mm2(m.partial & usable), "ink_letter_mm2": mm2(m.letter & usable),
             "ink_auto_mm2": mm2(auto & usable), "no_ink_red_mm2": mm2(red & neg),
             "no_ink_letter_box_mm2": mm2(box & neg & ~red), "no_ink_auto_mm2": mm2(neg_auto & neg & ~red & ~box),
             "ignored_band_mm2": mm2(band & usable & ~neg), "likely_mm2": mm2(m.likely & usable & ~ink),
             "ink_mm2": mm2(lab), "no_ink_mm2": mm2(neg),
             "supervised_mm2": mm2(sup), "strokes": int(label(lab, structure=np.ones((3, 3), bool))[1]),
             "letters": int(label(_within(m.letter, cfg["letter_gap_mm"] * mm_px / 2),
                                  structure=np.ones((3, 3), bool))[1]) if m.letter.any() else 0,
             "marks_in_guard_mm2": mm2((m.ink | m.no_ink | m.likely) & blank),
             "marks_outside_surface_mm2": mm2((m.ink | m.no_ink | m.likely) & ~valid)}
    return lab.astype(np.uint8), sup.astype(np.uint8), stats


def add_base(lab: np.ndarray, sup: np.ndarray, stats: dict, ink: np.ndarray, no_ink: np.ndarray,
             pitch_um: float) -> tuple[np.ndarray, np.ndarray, dict]:
    """Labels an earlier iteration trained on (`ink`, `no_ink` masks; --base-labels) under these: every pixel of
    theirs joins, ink always winning (an earlier ink pixel stays ink under new red; an earlier no-ink pixel that is ink
    now is ink). The stats count what they add (ink_base_mm2, no_ink_base_mm2) and the totals again."""
    from scipy.ndimage import label

    l0, s0 = lab > 0, sup > 0
    lab2 = l0 | ink
    sup2 = s0 | ink | no_ink
    px_mm2 = (pitch_um / 1000) ** 2

    def mm2(a) -> float:
        return round(float(a.sum()) * px_mm2, 3)

    stats = {**stats, "ink_base_mm2": mm2(ink & ~l0), "no_ink_base_mm2": mm2(no_ink & ~s0 & ~lab2),
             "ink_mm2": mm2(lab2), "no_ink_mm2": mm2(sup2 & ~lab2), "supervised_mm2": mm2(sup2),
             "strokes": int(label(lab2, structure=np.ones((3, 3), bool))[1])}
    return lab2.astype(np.uint8), sup2.astype(np.uint8), stats


def training_view(background: np.ndarray, lab: np.ndarray, sup: np.ndarray) -> np.ndarray:
    """RGB image of what training sees, in the label colours: ink green, no ink red (every kind alike), ignored pixels
    the background dimmed. `background`: the CT surface (it never holds marks)."""
    rgb = np.repeat((0.35 * background.astype(np.float32) + 0.5).astype(np.uint8)[..., None], 3, axis=2)
    rgb[(sup > 0) & (lab == 0)] = images.RED
    rgb[lab > 0] = images.GREEN
    return rgb
