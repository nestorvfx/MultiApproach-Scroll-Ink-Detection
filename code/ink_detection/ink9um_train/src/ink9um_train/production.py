"""The production data layout, prod1 (2026-10-01): one run on r1's corpus plus the official coarse (survey-scan)
renders of the labelled surfaces, with a validation object and test sets held out. The plan, the reasons and the
measured numbers are in ../research/PRODUCTION_DATA_PLAN.md ("Read first").

    $INK9UM_DATA/  (production: /workspace/ink9um_prod/data)
      labels/{aligned,native9}-scrollprizeorg-21slices/<case>/   the official ink_9um corpus, as r1 built it (the
                                  same-papyrus guard removes supervision where a case traces a held-out area again)
      extra/<object>/<name>/      fine S3 renders pooled to 9.6 um (0841 x3, 0009B); their training labels lose the
                                  test block and its 2 mm gap
      coarse/<object>/<name>/     the official coarse renders (8.64 / 9.36 um, 31 / 28 layers as published, the
                                  surface in the middle layer), cropped to the labels + 3 mm; labels moved from the
                                  fine canvas (area mean or bilinear onto the coarse grid, then the shift that best
                                  aligns the fine render's surface layer with the coarse one by phase correlation, then
                                  the model check `check_registration`), then the official label policy
      fragments/frag1..5/         Fragments 1-5 (as r1)
      validation/<name>/          PHerc0500P2, fine and coarse: the selection set (never trained on; the trainer's online
                                  validation, and the checkpoint / averaging choice after training)
      test/frag6/                 Fragment 6
      test/blocks/<name>/         labels of the held-out blocks of 0009B and 0841 x3, and of the official regions'
                                  coarse versions (0139-w016 and 0814): ink and scored planes, on that item's grid
      official_validation/<case>/ the three official online-validation masks (test, scored on the fine items)
      guard/                      the same-papyrus guard: the meshes it read and guard.json (what it removed, where)
      splits.json                 every item's role and representation, blocks, gaps, registration, acceptance
Order: official-labels, official-volumes, extra, validation, fragments, coarse, blocks, guard, dls, check-registration.
Every step skips what exists. Downloads are s5cmd batches (S3) and huggingface_hub (HF).
"""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ink9um_train import labels, paths
from ink9um_train.sources import ALIGNED, EXTRA, FRAGMENTS, S3_BUCKET

LAYOUT = "prod1"
GAP_MM = 2.0                 # held-out area -> training supervision. A training window holding a supervised pixel reaches
                             # 127 px along an axis from it, ~181 px with free rotation (1.74 mm at 9.6 um); 2 mm is 208 px
                             # on the fine grid and 213-231 px on the coarse grids
COARSE_MARGIN_MM = 3.0       # coarse crop: the supervision's bounding box plus this (context for edge windows)
SLACK_PX = 24                # crop room for the registration shift (a larger shift is refused)
PEAK_MIN = 0.02              # registration peak below this: refused (the coarse renders measured 0.04-0.15)
REG_TILE = 384               # affine registration: tiles of this many render px ...
REG_TILE_PEAK = 0.05         # ... whose phase-correlation peak reaches this
REG_MIN_TILES = 6            # fewer good tiles: the global shift only (the model check still applies)
REG_MAX_RESID = 3.0          # 90th percentile of the tiles' residual shift after the fit, render px: more is refused
REG_SPAN = 6                 # model check: label shifts within +-REG_SPAN px
REG_MIN_GAIN = 0.01          # ... applied when it beats the stored shift by this AUC and lies >= 2 px away
AUC_MIN = 0.65               # model check: an item below this (at its best shift) is not used for training
ORIENT_MARGIN = 0.02         # model check: forward must beat reversed by this AUC (else the depth order is wrong)
SAME_PAPYRUS_UM = 15.0       # same-papyrus guard: two segments' mesh points within this distance (~6 fine voxels) ...
MIN_DUP_MM2 = 0.05           # ... over a connected area of at least this trace the same sheet twice (a neighbouring
                             # wrap that touches in places is a different sheet and keeps its labels)

VALIDATION_SCROLL = "val-0500P2"   # never in a training batch (validation patches only)
FRAGMENT_TEST = "frag6"
S3B = f"s3://{S3_BUCKET}/"


@dataclass(frozen=True)
class Coarse:
    """An official coarse render of a labelled surface, as one more representation of that surface."""
    obj: str
    name: str             # item name
    scroll: str           # sampling group (batch quota key)
    physical: str         # physical-segment key, shared with the fine representation (the sampler splits its mass)
    fine: str             # the fine item: registration image, and the label source when labels == "aligned"
    fine_kind: str        # "extra" | "aligned" | "validation"
    segment: str          # S3 prefix of the segment
    volume: str           # coarse volume name: <segment>/surface-volumes/<volume>.zarr, level 0
    pitch_um: float
    labels: str           # "s3:<ink-labels prefix>" (fine canvas, level 0) or "aligned" (the fine item's labels)
    role: str = "train"   # "train" | "validation"
    regions: tuple = ()   # official validation regions to keep out (aligned case names whose masks apply)
    fine_pitch_um: float = 2.4

    @property
    def representation(self) -> str:
        return f"coarse_{str(self.pitch_um).replace('.', 'p')}_level0:{self.name}"


_SEG_0841 = {"pherc0841-w00": "PHerc0841/segments/20260220213127-w00",
             "pherc0841-ag0144552896": "PHerc0841/segments/20260220214732-auto_grown_20260220144552896",
             "pherc0841-ag0174252405": "PHerc0841/segments/20260221022814-auto_grown_20260220174252405"}
_LAB_0841 = "ink-labels/2.403um-volume-20260319124803/20260918"
_SEG_0009B = "PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr"
_SEG_0500P2 = "PHerc0500P2/segments/20250825181859--1"
_SEG_0814 = "PHerc0814/segments/20260226000000-46527_2um_try2"
_V139 = "9.362um-1.2m-113keV-volume-20250728140407"

COARSE = (
    Coarse("PHerc0009B", "pherc0009b-ag0055754487-c864", "0009B", "0009B:pherc0009b-ag0055754487",
           "pherc0009b-ag0055754487", "extra", _SEG_0009B, "8.64um-1.2m-116keV-volume-20250521125136", 8.64,
           f"s3:{_SEG_0009B}/ink-labels/2.401um-volume-20250820154339/20260918", fine_pitch_um=2.401),
    *(Coarse("PHerc0841", f"{n}-c936", "0841", f"0841:{n}", n, "extra", s,
             "9.366um-1.2m-113keV-volume-20250821151531", 9.366, f"s3:{s}/{_LAB_0841}", fine_pitch_um=2.403)
      for n, s in _SEG_0841.items()),
    Coarse("PHerc0814", "pherc0814-46527-c936", "0814", "0814:46527", "pherc0814-46527", "aligned", _SEG_0814,
           "9.362um-1.2m-113keV-volume-20250804134230", 9.362,
           f"s3:{_SEG_0814}/ink-labels/2.399um-volume-20260309142202/20260918", regions=("pherc0814-46527",),
           fine_pitch_um=2.399),
    # 0139 surfaces whose coarse render was never used (their labels exist only on the fine canvas); the aligned case
    # names differ from the S3 segment names (official ink_9um README table)
    Coarse("PHerc0139", "pherc0139-w016-c936", "0139", "0139:w016", "pherc0139-w016", "aligned",
           "PHerc0139/segments/20250108000004-w029_2025010827", _V139, 9.362, "aligned", regions=("pherc0139-w016",),
           fine_pitch_um=2.399),
    Coarse("PHerc0139", "pherc0139-w017-c936", "0139", "0139:w017", "pherc0139-w017", "aligned",
           "PHerc0139/segments/20250108000005-w030_2025010818", _V139, 9.362, "aligned", fine_pitch_um=2.399),
    Coarse("PHerc0139", "pherc0139-w043-c936", "0139", "0139:w043", "pherc0139-w043", "aligned",
           "PHerc0139/segments/20260112000000-w043_2026011217", _V139, 9.362, "aligned", fine_pitch_um=2.399),
    Coarse("PHerc0139", "pherc0139-w029-c936", "0139", "0139:w029", "pherc0139-w029", "aligned",
           "PHerc0139/segments/20260126000000-w045_2026012619", _V139, 9.362, "aligned", fine_pitch_um=2.399),
    Coarse("PHerc0500P2", "pherc0500p2-1-c936", VALIDATION_SCROLL, "0500P2:pherc0500p2-1", "pherc0500p2-1",
           "validation", _SEG_0500P2, "9.362um-1.2m-113keV-volume-20250820143440", 9.362,
           f"s3:{_SEG_0500P2}/ink-labels/2.215um-volume-20250526151718/20260918", role="validation",
           fine_pitch_um=2.215),
)

# Test blocks of the fine S3 surfaces (fine canvas, level-0 px; PRODUCTION_DATA_PLAN.md §3.4), each about 30 % of the
# supervision, on the canvas side away from most of it; the gap (2 mm) separates it from the training labels.
TEST_BLOCKS = {
    "pherc0841-w00": {"axis": 0, "block": (10454, 16460), "gap": (9622, 10454)},
    "pherc0841-ag0144552896": {"axis": 0, "block": (10898, 18080), "gap": (10066, 10898)},
    "pherc0841-ag0174252405": {"axis": 1, "block": (10540, 19100), "gap": (9708, 10540)},
    "pherc0009b-ag0055754487": {"axis": 1, "block": (12460, 20520), "gap": (11628, 12460)},
}
# the official regions held out on their fine items (as the official run) and, with a 2 mm gap, everywhere else
OFFICIAL_REGIONS = ("pherc0139-w016", "pherc0814-46527", "pherc1667-w029")
# the merged physical surface (official README: aligned w028 = S3 w044 = native w044)
PHYSICAL_ALIASES = {"pherc0139-w028": "0139:w044"}


def log(msg: str) -> None:
    print(f"[prod {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Refused(RuntimeError):
    """A gate refused an item (recorded in its record file; the build goes on with the next item)."""


# ------------------------------------------------------------------------------------------------- helpers
def _open(path: Path):
    import zarr

    node = zarr.open(str(path), mode="r")
    return node["0"] if hasattr(node, "keys") and "0" in node else node


def _centre(path: Path) -> np.ndarray:
    a = _open(path)
    return np.asarray(a[a.shape[0] // 2])


def _bin255(a: np.ndarray) -> np.ndarray:
    """A label / mask plane as 0 / 255 float32, whatever its stored encoding (0/1 or 0/255)."""
    return (np.asarray(a) > 0).astype(np.float32) * 255


def s5_fetch(prefix: str, dst: Path, workers: int = 256) -> dict:
    """Every object under an S3 prefix into dst by one s5cmd batch (sizes checked by data.fetch_s3)."""
    from ink9um_train import data

    return data.fetch_s3(prefix, dst, workers=workers)


def device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def sample_affine(src: np.ndarray, A, b, out_shape: tuple[int, int], out_origin=(0, 0), band: int = 2048
                  ) -> np.ndarray:
    """Bilinear samples of `src` at q = A @ p + b (src px; p = the output pixel's global index, out_origin included),
    in row bands, on the GPU when there is one; out-of-range samples are 0."""
    import torch
    import torch.nn.functional as F

    dev = device()
    A, b = np.asarray(A, np.float64), np.asarray(b, np.float64)
    h, w = out_shape
    H, W = src.shape
    t = torch.from_numpy(np.ascontiguousarray(src, dtype=np.float32)).to(dev)[None, None]
    out = np.zeros((h, w), np.float32)
    px = torch.arange(out_origin[1], out_origin[1] + w, dtype=torch.float64, device=dev)[None]
    for r0 in range(0, h, band):
        py = torch.arange(out_origin[0] + r0, out_origin[0] + min(h, r0 + band), dtype=torch.float64,
                          device=dev)[:, None]
        qy = A[0, 0] * py + A[0, 1] * px + b[0]
        qx = A[1, 0] * py + A[1, 1] * px + b[1]
        g = torch.stack([qx / max(W - 1, 1) * 2 - 1, qy / max(H - 1, 1) * 2 - 1], -1).float()
        out[r0:r0 + py.shape[0]] = F.grid_sample(t, g[None], mode="bilinear", padding_mode="zeros",
                                                 align_corners=True)[0, 0].cpu().numpy()
    del t
    return out


def shifts_batch(a: np.ndarray, b: np.ndarray, batch: int = 256, window: bool = True) -> np.ndarray:
    """Phase correlation of a stack of equal tiles (N, h, w), batched, float32 FFT on the GPU when there is one:
    (N, 3) rows of dy, dx, peak (b[i] ~ a[i] moved by (dy, dx))."""
    import torch

    dev = device()
    n, h, w = a.shape
    win = (torch.outer(torch.hann_window(h, periodic=False), torch.hann_window(w, periodic=False)).to(dev)
           if window else torch.ones((h, w), device=dev))
    out = np.zeros((n, 3))
    for i in range(0, n, batch):
        ta = torch.from_numpy(np.ascontiguousarray(a[i:i + batch], dtype=np.float32)).to(dev)
        tb = torch.from_numpy(np.ascontiguousarray(b[i:i + batch], dtype=np.float32)).to(dev)
        ta = (ta - ta.mean((-2, -1), keepdim=True)) * win
        tb = (tb - tb.mean((-2, -1), keepdim=True)) * win
        x = torch.fft.rfft2(tb) * torch.conj(torch.fft.rfft2(ta))
        c = torch.fft.irfft2(x / x.abs().clamp_min(1e-9), s=(h, w)).reshape(len(ta), -1)
        peak, idx = c.max(1)
        dy, dx = (idx // w).cpu().numpy(), (idx % w).cpu().numpy()
        out[i:i + len(ta), 0] = np.where(dy > h // 2, dy - h, dy)
        out[i:i + len(ta), 1] = np.where(dx > w // 2, dx - w, dx)
        out[i:i + len(ta), 2] = peak.double().cpu().numpy().round(3)
    return out


def scale_map(scale) -> tuple[np.ndarray, np.ndarray]:
    """(A, b) of the pixel-centre mapping onto an output grid whose pixel spans `scale` src px (number or (sy, sx))."""
    sy, sx = (scale, scale) if np.isscalar(scale) else scale
    return np.diag([sy, sx]).astype(np.float64), np.array([0.5 * sy - 0.5, 0.5 * sx - 0.5])


def sample_onto(src: np.ndarray, scale, out_shape: tuple[int, int], src_origin=(0, 0), out_origin=(0, 0)
                ) -> np.ndarray:
    """Bilinear samples of `src` at the centres of an output grid whose pixel spans `scale` src pixels (a number, or
    (row scale, column scale)); out-of-range samples are 0."""
    A, b = scale_map(scale)
    return sample_affine(src, A, b - np.asarray(src_origin, np.float64), out_shape, out_origin)


def register(fine: np.ndarray, render: np.ndarray, valid: np.ndarray, scale, origin) -> dict:
    """The affine map from a render crop (global origin `origin`) onto a fine image (level-2 grid):
    1. the pitch / extent scale, then the global phase-correlation shift of the fine surface layer against the render's;
    2. per REG_TILE tile with a peak >= REG_TILE_PEAK, the residual shift; an affine field fitted to them (three
       rounds, dropping tiles beyond 3 MAD), folded into the map;
    3. the tiles measured again through the fitted map: their residual is the registration error.
    Returns A, b (q = A p + b), the global shift and peak, and the tile statistics; `affine` False when too few tiles
    carry signal (the global shift alone is kept)."""
    A0, b0 = scale_map(scale)
    h, w = render.shape
    f_on = sample_affine(fine, A0, b0, (h, w), origin)
    dy, dx, peak = shift_between(f_on, render)
    b1 = b0 - A0 @ np.array([dy, dx], np.float64)

    def tiles(A, b):
        f = sample_affine(fine, A, b, (h, w), origin)
        at = []
        for ty in range(0, h - REG_TILE + 1, REG_TILE // 2):
            for tx in range(0, w - REG_TILE + 1, REG_TILE // 2):
                sl = (slice(ty, ty + REG_TILE), slice(tx, tx + REG_TILE))
                if valid[sl].mean() >= 0.9 and f[sl].std() > 0 and render[sl].std() > 0:
                    at.append((ty, tx))
        if not at:
            return np.zeros((0, 5))
        sh = shifts_batch(np.stack([f[y:y + REG_TILE, x:x + REG_TILE] for y, x in at]),
                          np.stack([render[y:y + REG_TILE, x:x + REG_TILE] for y, x in at]))
        rows = [(origin[0] + y + REG_TILE / 2, origin[1] + x + REG_TILE / 2, dy_, dx_, pk)
                for (y, x), (dy_, dx_, pk) in zip(at, sh)
                if pk >= REG_TILE_PEAK and max(abs(dy_), abs(dx_)) <= REG_TILE // 8]
        return np.array(rows, np.float64).reshape(-1, 5)

    t = tiles(A0, b1)
    out = {"global_shift_px": [dy, dx], "phase_corr_peak": peak, "tiles": int(len(t)), "affine": False}
    A, b = A0, b1
    if len(t) >= REG_MIN_TILES:
        # the field's slope only along axes the tiles span (a narrow strip cannot measure the other axis)
        axes = [i for i in (0, 1) if np.ptp(t[:, i]) >= 1.5 * REG_TILE]
        keep = np.ones(len(t), bool)
        X = np.c_[np.ones(len(t)), t[:, axes]]
        for _ in range(3):
            coef, *_ = np.linalg.lstsq(X[keep], t[keep][:, 2:4], rcond=None)
            r = np.linalg.norm(t[:, 2:4] - X @ coef, axis=1)
            mad = np.median(np.abs(r[keep] - np.median(r[keep]))) + 0.5
            keep = r <= np.median(r[keep]) + 3 * mad
        d0, D = coef[0], np.zeros((2, 2))                                # d(p) = d0 + D p
        for j, i in enumerate(axes):
            D[:, i] = coef[1 + j]
        if np.abs(D).max() > 0.03:
            raise Refused(f"registration field slope {D.round(4).tolist()} exceeds 3 %")
        A = A0 @ (np.eye(2) - D)
        b = b1 - A0 @ d0
        t2 = tiles(A, b)
        res = np.linalg.norm(t2[:, 2:4], axis=1) if len(t2) else np.array([np.inf])
        out.update({"affine": True, "tiles_kept": int(keep.sum()), "field_D": D.round(6).tolist(),
                    "residual_px_median": round(float(np.median(res)), 2),
                    "residual_px_p90": round(float(np.percentile(res, 90)), 2), "tiles_after": int(len(t2))})
    out.update({"A": A.tolist(), "b": b.tolist()})
    return out


def shift_between(a: np.ndarray, b: np.ndarray, window: bool = False) -> tuple[int, int, float]:
    """Integer shift (dy, dx) with b ~ a moved by (dy, dx), by phase correlation (float32 FFT, on the GPU when there
    is one), and the peak height. `window`: a Hann window first (small tiles: the periodic boundary otherwise pulls
    the peak to zero shift)."""
    h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
    dy, dx, peak = shifts_batch(np.asarray(a)[None, :h, :w], np.asarray(b)[None, :h, :w], window=window)[0]
    return int(dy), int(dx), round(float(peak), 3)


def shift(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """a moved by (dy, dx), zero-filled."""
    out = np.zeros_like(a)
    h, w = a.shape
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[yd, xd] = a[ys, xs]
    return out


def _range_mask(shape: tuple[int, int], axis: int, lo: float, hi: float) -> np.ndarray:
    """Pixels whose coordinate along `axis` lies in [lo, hi) (lo/hi in this grid's px, rounded outward)."""
    m = np.zeros(shape, bool)
    a, b = max(0, int(np.floor(lo))), min(shape[axis], int(np.ceil(hi)))
    if b > a:
        if axis == 0:
            m[a:b] = True
        else:
            m[:, a:b] = True
    return m


def _write_labels(d: Path, name: str, ink: np.ndarray, sup: np.ndarray, attrs: dict, depth: int,
                  validation: bool = False) -> None:
    outs = {"ink": d / f"{name}_inklabels.zarr", "sup": d / f"{name}_supervision_mask.zarr"}
    if validation:
        outs["val"] = d / f"{name}_validation_mask.zarr"
    for key, plane in (("ink", ink & sup), ("sup", sup), ("val", sup)):
        if key in outs and not outs[key].exists():
            labels.write_label(outs[key], plane, attrs, depth=depth)


def _rewrite(d: Path, name: str, planes: dict[str, np.ndarray], add: dict) -> None:
    """Replace label planes of an item ({"inklabels": .., "supervision_mask": .., ...}), each keeping its own attributes
    and depth plus `add`. Each array is written beside the old one and swapped in, so an interrupted rewrite leaves
    either the old or the new array (a rerun redoes it)."""
    for key, plane in planes.items():
        p = d / f"{name}_{key}.zarr"
        new, old = p.with_name(p.name + ".new"), p.with_name(p.name + ".old")
        if not p.exists() and new.exists():                     # interrupted between the two renames
            new.rename(p)
        for q in (new, old):
            if q.exists():
                shutil.rmtree(q)
        own = {k: v for k, v in _attrs(p).items() if k not in ("annotation_center_channel", "output_channels")}
        labels.write_label(new, plane, {**own, **add}, depth=int(_open(p).shape[0]))
        p.rename(old)
        new.rename(p)
        shutil.rmtree(old)


def _attrs(path: Path) -> dict:
    import zarr

    try:
        return dict(zarr.open_group(str(path), mode="r").attrs)
    except Exception:                                                  # noqa: BLE001
        return {}


# ------------------------------------------------------------------------------------------------- fine items
def fine_dir(kind: str, name: str) -> Path:
    if kind == "aligned":
        return paths.data("labels", ALIGNED, name)
    if kind == "validation":
        return paths.data("validation", name)
    obj = next(e.obj for e in EXTRA if e.name == name)
    return paths.data("extra", obj, name)


def build_validation_fine(workers: int | None = None) -> None:
    """PHerc0500P2's fine render as a validation item (r1 trained on it; here it is held out): data.build_extra's
    steps for that one segment, written to validation/ with a validation mask (= its supervision)."""
    from ink9um_train import data

    e = next(x for x in EXTRA if x.obj == "PHerc0500P2")
    d = paths.data("validation", e.name)
    if (d / f"{e.name}_validation_mask.zarr").exists():
        return
    if not d.exists():
        saved = data.EXTRA
        try:
            data.EXTRA = (e,)
            data.build_extra(workers)
        finally:
            data.EXTRA = saved
        src = paths.data("extra", e.obj, e.name)
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(d))
        shutil.rmtree(paths.data("extra", e.obj), ignore_errors=True)
    sup = _centre(d / f"{e.name}_supervision_mask.zarr") > 0
    labels.write_label(d / f"{e.name}_validation_mask.zarr", sup,
                       {"role": "validation (selection set; never trained on)", "layout": LAYOUT},
                       depth=_open(d / "surface-volume.zarr").shape[0])
    log(f"{e.name}: validation item (fine) ready")


def carve_fine_blocks() -> dict:
    """The fine extras' training labels lose the test block and its gap; the block's labels go to test/blocks/.
    Crash-safe: the test labels are written once, from the uncarved labels, before the training labels change."""
    rec = {}
    for name, b in TEST_BLOCKS.items():
        d = fine_dir("extra", name)
        tdir = paths.data("test", "blocks", name)
        done = tdir / "done.json"
        if done.exists():
            rec[name] = json.loads(done.read_text())
            continue
        sup_path = d / f"{name}_supervision_mask.zarr"
        carved = "test_block_removed" in _attrs(sup_path) and "test_block_removed" in _attrs(
            d / f"{name}_inklabels.zarr")
        sup = _centre(sup_path) > 0
        ink = _centre(d / f"{name}_inklabels.zarr") > 0
        blk = _range_mask(sup.shape, b["axis"], b["block"][0] / 4, b["block"][1] / 4)
        gap = _range_mask(sup.shape, b["axis"], b["gap"][0] / 4, b["gap"][1] / 4)
        tdir.mkdir(parents=True, exist_ok=True)
        if not (tdir / "labels.npz").exists():
            if "test_block_removed" in _attrs(sup_path):
                raise RuntimeError(f"{name}: labels already carved but test/blocks/{name}/labels.npz is missing")
            if not (sup & blk).any():
                raise RuntimeError(f"{name}: the test block holds no supervised pixel")
            np.savez_compressed(tdir / "labels.npz.partial.npz", ink=ink & sup & blk, scored=sup & blk)
            (tdir / "labels.npz.partial.npz").rename(tdir / "labels.npz")
        z = np.load(tdir / "labels.npz")
        keep = sup & ~blk & ~gap
        if not carved:
            add = {"layout": LAYOUT, "test_block_removed": b, "grid": "level 2 (fine level-0 px / 4)"}
            _rewrite(d, name, {"inklabels": ink & keep, "supervision_mask": keep}, add)
        px = (next(e.pitch_um for e in EXTRA if e.name == name) * 4 / 1000) ** 2
        info = {"item": name, "representation": "fine", "volume": str(d / "surface-volume.zarr"),
                "block_fine_level0": b, "test_scored_mm2": round(float(z["scored"].sum()) * px, 2),
                "test_ink_mm2": round(float(z["ink"].sum()) * px, 2),
                "train_scored_mm2": round(float(keep.sum()) * px, 2)}
        done.write_text(json.dumps(info, indent=1))
        rec[name] = info
    return rec


# ------------------------------------------------------------------------------------------------- coarse items
def coarse_dir(c: Coarse) -> Path:
    return paths.data("validation", c.name) if c.role == "validation" else paths.data("coarse", c.obj, c.name)


def _check_identity(c: Coarse, fd: Path) -> None:
    """An aligned fine item must come from the segment the coarse render belongs to."""
    if c.fine_kind != "aligned":
        return
    src = _attrs(fd / f"{c.fine}_inklabels.zarr").get("source_surface_volume", "")
    seg = c.segment.split("/segments/", 1)[1]
    if seg not in src:
        raise RuntimeError(f"{c.name}: fine item {c.fine} comes from {src!r}, not segment {seg}")


def build_coarse(c: Coarse) -> dict:
    """One coarse item: render (level 0, cropped), labels on its grid, registration, blocks, regions — with gates."""
    from scipy import ndimage

    d = coarse_dir(c)
    rec_path = d / "coarse.json"
    if rec_path.exists():
        return json.loads(rec_path.read_text())
    t0 = time.time()
    fd = fine_dir(c.fine_kind, c.fine)
    _check_identity(c, fd)
    fvol = _open(fd / "surface-volume.zarr")
    H2, W2 = int(fvol.shape[1]), int(fvol.shape[2])
    cache = paths.data("cache", "coarse", c.name)
    s5_fetch(f"{c.segment}/surface-volumes/{c.volume}.zarr/0", cache / "level0")
    cv = _open(cache / "level0")
    L, h, w = (int(v) for v in cv.shape)
    k2 = (H2 / h, W2 / w)                                  # fine level-2 px per coarse px, per axis
    expect = c.pitch_um / (c.fine_pitch_um * 4)
    if any(abs(k / expect - 1) > 0.02 for k in k2):
        raise RuntimeError(f"{c.name}: canvas ratio {k2} differs from the pitch ratio {expect:.4f} by > 2 %")
    # the labels as 0-255 means on the fine item's level-2 grid
    if c.labels.startswith("s3:"):
        lp = c.labels[3:]
        s5_fetch(f"{lp}/inklabels.zarr/0", cache / "ink0")
        s5_fetch(f"{lp}/supervision.zarr/0", cache / "sup0")
        ink0 = np.asarray(_open(cache / "ink0")[...]) > 0
        sup0 = np.asarray(_open(cache / "sup0")[...]) > 0
        ph, pw = labels.pooled_shape(ink0.shape, 4)
        if abs(ph - H2) > 1 or abs(pw - W2) > 1 or sup0.shape != ink0.shape:
            raise RuntimeError(f"{c.name}: fine item grid {(H2, W2)} is not level 2 of the label canvas {ink0.shape}")
        fit = lambda a: np.pad(a, ((0, max(0, H2 - a.shape[0])), (0, max(0, W2 - a.shape[1]))))[:H2, :W2]  # noqa: E731
        ink2 = fit(labels.pool_integer(ink0.astype(np.float32) * 255, 4))
        sup2 = fit(labels.pool_integer(sup0.astype(np.float32) * 255, 4))
        del ink0, sup0
        source = S3B + lp
    else:
        ink2 = _bin255(_centre(fd / f"{c.fine}_inklabels.zarr"))
        sup2 = _bin255(_centre(fd / f"{c.fine}_supervision_mask.zarr"))
        source = f"official ink_9um aligned labels of {c.fine} (level-2 grid)"
    reg2 = np.zeros((H2, W2), np.float32)
    for case in c.regions:
        m = _centre(paths.data("official_validation", case, f"{case}_validation_mask.zarr"))
        if not (m > 0).any():
            raise RuntimeError(f"{c.name}: official region {case} is empty")
        reg2 = np.maximum(reg2, _bin255(m))
    blk2 = gap2 = None
    b = TEST_BLOCKS.get(c.fine)
    if b:
        blk2 = _range_mask((H2, W2), b["axis"], b["block"][0] / 4, b["block"][1] / 4).astype(np.float32) * 255
        gap2 = _range_mask((H2, W2), b["axis"], b["gap"][0] / 4, b["gap"][1] / 4).astype(np.float32) * 255
    # the crop: the supervision's box on the coarse grid (by the scale) plus the margin
    margin = int(round(COARSE_MARGIN_MM * 1000 / c.pitch_um)) + SLACK_PX
    ys, xs = np.nonzero(sup2 > 0)
    y0, y1 = max(0, int(ys.min() / k2[0]) - margin), min(h, int(ys.max() / k2[0]) + 1 + margin)
    x0, x1 = max(0, int(xs.min() / k2[1]) - margin), min(w, int(xs.max() / k2[1]) + 1 + margin)
    vol = np.asarray(cv[:, y0:y1, x0:x1])
    surf = vol[L // 2].astype(np.float32)
    reg = register(np.asarray(fvol[fvol.shape[0] // 2]).astype(np.float32), surf, surf > 0, k2, (y0, x0))
    dy, dx = reg["global_shift_px"]
    peak = reg["phase_corr_peak"]
    if max(abs(dy), abs(dx)) > SLACK_PX or peak < PEAK_MIN:
        raise Refused(f"{c.name}: registration refused: shift {dy},{dx} (max {SLACK_PX}), peak {peak} "
                      f"(min {PEAK_MIN})")
    if reg["affine"] and reg["residual_px_p90"] > REG_MAX_RESID:
        raise Refused(f"{c.name}: registration residual {reg['residual_px_p90']} px (max {REG_MAX_RESID})")
    A, bb = np.array(reg["A"]), np.array(reg["b"])
    crop = (y1 - y0, x1 - x0)
    on = lambda a: sample_affine(a, A, bb, crop, (y0, x0))                  # noqa: E731
    ink_m, sup_m, reg_m = on(ink2), on(sup2), on(reg2)
    ink, sup, stats = labels.official_policy(ink_m, sup_m)
    gap_px = GAP_MM * 1000 / c.pitch_um
    held = np.zeros_like(sup)
    gap = np.zeros_like(sup)
    if b:
        held |= on(blk2) > 0
        gap |= (on(gap2) > 0) & ~held
    region = reg_m >= 128
    if c.regions and not region.any():
        raise Refused(f"{c.name}: the official region left the crop")
    if b and not (sup & held).any():
        raise Refused(f"{c.name}: the test block holds no supervised pixel on the coarse grid")
    if region.any():
        held |= region
        gap |= (ndimage.distance_transform_edt(~region) <= gap_px) & ~region
    test_scored = (sup & held) if b else region
    test_ink = (ink & test_scored) if b else ((ink_m >= 128) & region)
    train_sup = sup & ~held & ~gap
    d.mkdir(parents=True, exist_ok=True)
    vpath = d / "surface-volume.zarr"
    if not vpath.exists():
        group, arr = labels.create_full_depth(vpath.with_name(vpath.name + ".partial"), tuple(vol.shape))
        labels.write_parallel(arr, vol)
        group.attrs.update({"format": "ink9um-coarse-level0-v1", "source": S3B + f"{c.segment}/surface-volumes/"
                            f"{c.volume}.zarr", "source_level": "0", "crop_yx": [y0, y1, x0, x1],
                            "pitch_um": c.pitch_um, "layout": LAYOUT})
        labels._publish(vpath.with_name(vpath.name + ".partial"), vpath)
    attrs = {"format": "ink9um-coarse-labels-v1", "layout": LAYOUT, "source_labels": source,
             "transfer": "level-2 means (S3 labels pooled 4x4, or the aligned labels) sampled bilinearly through the "
                         "affine registration (production.register), official label policy",
             "registration": {k: v for k, v in reg.items() if k not in ("A", "b")}, "affine_A": reg["A"],
             "affine_b": reg["b"], "policy": stats, "crop_yx": [y0, y1, x0, x1]}
    validation = c.role == "validation"
    keep = sup if validation else train_sup
    _write_labels(d, c.name, ink & keep, keep, attrs, L, validation=validation)
    px = (c.pitch_um / 1000) ** 2
    rec = {"item": c.name, "role": c.role, "representation": c.representation, "physical": c.physical,
           "volume": str(vpath), "layers": L, "pitch_um": c.pitch_um, "crop_yx": [y0, y1, x0, x1],
           "registration": {k: v for k, v in reg.items() if k not in ("A", "b")}, "affine_A": reg["A"],
           "affine_b": reg["b"], "k2_yx": [round(v, 5) for v in k2], "supervised_mm2": round(float(sup.sum()) * px, 2),
           "ink_mm2": round(float((ink & sup).sum()) * px, 2),
           "train_supervised_mm2": 0.0 if validation else round(float(train_sup.sum()) * px, 2),
           "test_scored_mm2": 0.0 if validation else round(float(test_scored.sum()) * px, 2),
           "accepted": None, "seconds": round(time.time() - t0)}
    if not validation and (held | gap).any():
        np.savez_compressed(d / "heldout.npz", held=held | gap)        # for the same-papyrus guard (item grid)
    if not validation and test_scored.any():
        tdir = paths.data("test", "blocks", c.name)
        tdir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(tdir / "labels.npz", ink=test_ink, scored=test_scored)
        (tdir / "done.json").write_text(json.dumps({"item": c.name, "representation": "coarse", "volume": str(vpath),
                                                    "kind": "block" if b else "official region"}, indent=1))
    rec_path.write_text(json.dumps(rec, indent=1))
    shutil.rmtree(cache, ignore_errors=True)
    log(f"{c.name}: {tuple(vol.shape)}, shift {dy},{dx} (peak {peak}), affine {reg['affine']} "
        f"(tiles {reg['tiles']}, residual p90 {reg.get('residual_px_p90')}), supervised {rec['supervised_mm2']} mm2, "
        f"train {rec['train_supervised_mm2']}, test {rec['test_scored_mm2']} ({rec['seconds']} s)")
    return rec


def build_all_coarse() -> list[dict]:
    from ink9um_train import data

    data.fetch_official_validation_masks()
    out = []
    for c in COARSE:
        try:
            out.append(build_coarse(c))
        except Refused as e:
            rec = {"item": c.name, "role": c.role, "representation": c.representation, "accepted": False,
                   "build_refused": str(e)}
            coarse_dir(c).mkdir(parents=True, exist_ok=True)
            (coarse_dir(c) / "coarse.json").write_text(json.dumps(rec, indent=1))
            shutil.rmtree(paths.data("cache", "coarse", c.name), ignore_errors=True)
            log(f"{c.name}: REFUSED: {e}")
            out.append(rec)
    return out


# ------------------------------------------------------------------------------------------------- fragments
def build_fragments(workers: int | None = None) -> None:
    """Fragments 1-5 (training) and Fragment 6 (test/frag6), with ink9um_train's builder."""
    from ink9um_train import data

    def built(f) -> bool:
        d = paths.data("test" if f.key == FRAGMENT_TEST else "fragments", f.key)
        return all((d / n).exists() for n in ("surface-volume.zarr", f"{f.key}_inklabels.zarr",
                                              f"{f.key}_supervision_mask.zarr"))

    if all(built(f) for f in FRAGMENTS):                  # built, or restored from the production archive
        return
    data.build_fragments(workers)
    src, dst = paths.data("validation", FRAGMENT_TEST), paths.data("test", FRAGMENT_TEST)
    if src.exists() and not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        for p in dst.glob("*_validation_mask.zarr"):             # a test item carries no trainer validation mask
            shutil.rmtree(p)


# ------------------------------------------------------------------------------------------------- same-papyrus guard
# Two segments of one scroll can trace the same sheet (autosegmentation grows overlapping surfaces). A held-out area
# traced again by a training segment would leak into training through that segment's labels. The guard compares the
# official meshes: in each scan volume's frame (voxel coordinates of one volume), every point of a held-out area
# (test block + gap, official region + 2 mm, on the fine render; the same on the coarse render where native cases
# live on that volume) against every supervised pixel of the other segments of that scroll on the same volume.
def _vol_id(name: str) -> str:
    return name.rstrip("/").split("/")[-1].replace(".zarr", "").rsplit("-", 1)[-1]


def _vol_pitch(name: str) -> float:
    return float(name.rstrip("/").split("/")[-1].split("um", 1)[0])


def _segments() -> dict[str, dict]:
    """Every labelled scroll item: object, S3 segment, scan volume (its frame), pitch, label px per canvas px, dir."""
    from ink9um_train import data

    out = {}
    for c in data.official_cases():
        key = c["source"].split(".amazonaws.com/", 1)[-1].replace("index.html#", "").rstrip("/")
        parts = key.split("/")
        out[c["case"]] = {"obj": parts[0], "segment": "/".join(parts[:3]), "volume": _vol_id(parts[4]),
                          "pitch": _vol_pitch(parts[4]), "factor": 4 if c["set"] == ALIGNED else 1,
                          "dir": paths.data("labels", c["set"], c["case"]), "kind": c["set"]}
    for e in EXTRA:
        parts = e.render.split("/")
        kind = "validation" if e.obj == "PHerc0500P2" else "extra"
        out[e.name] = {"obj": parts[0], "segment": "/".join(parts[:3]), "volume": _vol_id(parts[4]),
                       "pitch": e.pitch_um, "factor": 4, "dir": fine_dir(kind, e.name), "kind": kind}
    return out


def mesh_scale(meta: dict) -> tuple[float, float]:
    """(row, column) scale of a tifxyz grid: mesh nodes per canvas px."""
    s = [float(v) for v in meta["scale"]]
    if abs(s[0] - s[1]) > 1e-6:
        raise RuntimeError(f"anisotropic tifxyz scale {s}")
    return s[1], s[0]


def _mesh(segment: str, volume: str):
    """The segment's official mesh on a volume (S3 `mesh/<id>-on-<volume>-<pitch>um.tifxyz`): X, Y, Z, valid, scale."""
    import subprocess

    import tifffile

    cache = paths.data("guard", "meshes", f"{segment.replace('/', '__')}__{volume}")
    if not (cache / "z.tif").exists():
        r = subprocess.run(["s5cmd", "--no-sign-request", "ls", f"{S3B}{segment}/mesh/*"], capture_output=True,
                           text=True)
        names = sorted({ln.split()[-1].split("/")[0] for ln in r.stdout.splitlines()
                        if f"-on-{volume}-" in ln and ln.split()[-1].endswith("/meta.json")})
        if len(names) != 1:
            raise RuntimeError(f"{segment}: {len(names)} meshes on volume {volume} ({names})")
        s5_fetch(f"{segment}/mesh/{names[0]}", cache)
    meta = json.loads((cache / "meta.json").read_text())
    X, Y, Z = (tifffile.imread(cache / f"{a}.tif").astype(np.float32) for a in "xyz")
    valid = (X >= 0) & (Y >= 0) & (Z >= 0) & np.isfinite(X) & np.isfinite(Y) & np.isfinite(Z)
    return X, Y, Z, valid, mesh_scale(meta)


def _mesh_points(mesh, mask: np.ndarray, factor: int, origin=(0, 0), pitch: float = 1.0):
    """Points (um, zyx in the volume's frame) of the pixels of `mask` (a label grid whose pixel spans `factor` canvas
    px, starting at canvas `origin`), and the flat indices of the pixels that landed on valid mesh nodes."""
    from scipy import ndimage

    X, Y, Z, valid, (sr, sc) = mesh
    r, c = np.nonzero(mask)
    gr = (origin[0] + r * factor + (factor - 1) / 2) * sr
    gc = (origin[1] + c * factor + (factor - 1) / 2) * sc
    ok = ndimage.map_coordinates(valid.astype(np.float32), [gr, gc], order=1, mode="constant", cval=0) > 0.999
    pts = np.stack([ndimage.map_coordinates(A, [gr[ok], gc[ok]], order=1) for A in (Z, Y, X)], -1) * pitch
    return pts, np.flatnonzero(mask.ravel())[ok]


def held_out_areas(segs: dict[str, dict]) -> list[dict]:
    """Every held-out area in every frame where it can be placed: name, owner (fine item), frame, mask, grid."""
    from scipy import ndimage

    out = []
    for name, b in TEST_BLOCKS.items():
        s = segs[name]
        shape = _open(s["dir"] / f"{name}_supervision_mask.zarr").shape[1:]
        m = _range_mask(tuple(shape), b["axis"], b["gap"][0] / 4, b["block"][1] / 4)
        out.append({"area": name, "owner": name, **{k: s[k] for k in ("obj", "segment", "volume", "pitch", "factor")},
                    "origin": (0, 0), "mask": m})
    for case in OFFICIAL_REGIONS:
        s = segs[case]
        reg = _centre(paths.data("official_validation", case, f"{case}_validation_mask.zarr")) > 0
        if not reg.any():
            raise RuntimeError(f"official region {case} is empty")
        m = ndimage.distance_transform_edt(~reg) <= GAP_MM * 1000 / (s["pitch"] * s["factor"])
        out.append({"area": case, "owner": case, **{k: s[k] for k in ("obj", "segment", "volume", "pitch", "factor")},
                    "origin": (0, 0), "mask": m})
    for c in COARSE:
        d = coarse_dir(c)
        if c.role != "train" or not (d / "heldout.npz").exists():
            continue
        held = np.load(d / "heldout.npz")["held"]
        if not held.any():                                    # a coarse item without a held-out area
            continue
        rec = json.loads((d / "coarse.json").read_text())
        out.append({"area": c.name, "owner": c.fine, "obj": c.obj, "segment": c.segment, "volume": _vol_id(c.volume),
                    "pitch": c.pitch_um, "factor": 1, "origin": (rec["crop_yx"][0], rec["crop_yx"][2]),
                    "mask": held})
    return out


def carve_same_papyrus() -> dict:
    """The same-papyrus guard (see above): a training segment's supervised pixels within SAME_PAPYRUS_UM of a held-out
    area's points, in connected areas of at least MIN_DUP_MM2, leave its labels (fine or native item, and its coarse
    item). Segments of the scroll on another volume cannot be compared and are listed as unchecked."""
    from scipy import ndimage
    from scipy.spatial import cKDTree

    done = paths.data("guard", "guard.json")
    if done.exists():
        return json.loads(done.read_text())
    segs = _segments()
    pairs, unchecked = [], {}
    for A in held_out_areas(segs):
        peers = {n: s for n, s in segs.items() if s["obj"] == A["obj"] and n != A["owner"] and s["kind"] != "validation"}
        targets = [n for n, s in peers.items() if s["volume"] == A["volume"]]
        others = [n for n, s in peers.items() if s["volume"] != A["volume"]]
        if others and A["factor"] == 4:
            unchecked[A["area"]] = others
        if not targets:
            continue
        pa, _ = _mesh_points(_mesh(A["segment"], A["volume"]), A["mask"], A["factor"], A["origin"], A["pitch"])
        if not len(pa):
            raise RuntimeError(f"{A['area']}: no held-out point on the mesh")
        tree = cKDTree(pa)
        for n in targets:
            s = segs[n]
            sup = _centre(s["dir"] / f"{n}_supervision_mask.zarr") > 0
            rm = paths.data("guard", "removed", f"{n}__{A['area']}.npz")
            if rm.exists():                                   # measured by an interrupted run: re-apply, not re-measure
                z = np.load(rm)
                dup, near_n, sup_n = z["dup"], int(z["near_px"]), int(z["supervised_px"])
            else:
                pb, idx = _mesh_points(_mesh(s["segment"], s["volume"]), sup, s["factor"], (0, 0), s["pitch"])
                dist, _ = tree.query(pb, distance_upper_bound=SAME_PAPYRUS_UM, workers=-1)
                near = np.zeros(sup.size, bool)
                near[idx[np.isfinite(dist)]] = True
                near = near.reshape(sup.shape)
                lab, k = ndimage.label(ndimage.binary_closing(near, iterations=2) & sup)
                size = np.bincount(lab.ravel(), minlength=k + 1)
                big = size >= MIN_DUP_MM2 * 1e6 / (s["pitch"] * s["factor"]) ** 2
                big[0] = False
                dup, near_n, sup_n = big[lab], int(near.sum()), int(sup.sum())
                rm.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(rm, dup=dup, near_px=near_n, supervised_px=sup_n)
            row = {"area": A["area"], "owner": A["owner"], "target": n, "frame": f"{A['obj']}:{A['volume']}",
                   "supervised_px": sup_n, "near_px": near_n, "removed_px": int(dup.sum()),
                   "removed_mm2": round(float(dup.sum()) * (s["pitch"] * s["factor"] / 1000) ** 2, 3)}
            pairs.append(row)
            if (dup & sup).any():
                _remove_from_item(n, s, dup, A["area"])
            log(f"guard: {A['area']} -> {n}: {row['near_px']} px near, {row['removed_px']} removed "
                f"({row['removed_mm2']} mm2)")
    out = {"same_papyrus_um": SAME_PAPYRUS_UM, "min_dup_mm2": MIN_DUP_MM2, "pairs": pairs,
           "unchecked_other_volume": unchecked}
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(json.dumps(out, indent=1))
    return out


def _remove_from_item(name: str, seg: dict, hit: np.ndarray, why: str) -> None:
    """Remove pixels from an item's training labels and, for a fine item, from its coarse item (mapped onto its grid)."""
    d = seg["dir"]
    sup = (_centre(d / f"{name}_supervision_mask.zarr") > 0) & ~hit
    ink = (_centre(d / f"{name}_inklabels.zarr") > 0) & sup
    removed = list(_attrs(d / f"{name}_supervision_mask.zarr").get("same_papyrus_removed", []))
    removed += [why] if why not in removed else []
    _rewrite(d, name, {"inklabels": ink, "supervision_mask": sup}, {"same_papyrus_removed": removed, "layout": LAYOUT})
    if seg["factor"] != 4:
        return
    for c in COARSE:
        cd = coarse_dir(c)
        if c.fine != name or c.role != "train" or not (cd / "coarse.json").exists():
            continue
        rec = json.loads((cd / "coarse.json").read_text())
        if rec.get("build_refused"):
            continue
        y0, y1, x0, x1 = rec["crop_yx"]
        hc = sample_affine(hit.astype(np.float32) * 255, rec["affine_A"], rec["affine_b"], (y1 - y0, x1 - x0),
                           (y0, x0)) > 0
        csup = (_centre(cd / f"{c.name}_supervision_mask.zarr") > 0) & ~hc
        cink = (_centre(cd / f"{c.name}_inklabels.zarr") > 0) & csup
        _rewrite(cd, c.name, {"inklabels": cink, "supervision_mask": csup}, {"same_papyrus_removed": removed})
        rec["same_papyrus_removed"] = removed
        (cd / "coarse.json").write_text(json.dumps(rec, indent=1))


def guarded_cases() -> set[str]:
    """Cases holding a held-out area or whose labels the guard cut (no Diamond render is made for them)."""
    p = paths.data("guard", "guard.json")
    if not p.exists():
        raise RuntimeError("the same-papyrus guard has not run (ink9um prod data --parts guard)")
    return set(OFFICIAL_REGIONS) | {r["target"] for r in json.loads(p.read_text())["pairs"] if r["removed_px"]}


# ------------------------------------------------------------------------------------------------- registration check
CHECK_TILE = 1536             # model check: tiles of this many px, spread evenly over the supervision ...
CHECK_FRACTION = 0.12         # ... covering about this share of the supervised area (at least CHECK_MIN_TILES)
CHECK_MIN_TILES = 4
CHECK_GAP = 128               # zero columns between the tiles of the mosaic
CHECK_MARGIN = 64             # tile border left out of the scores (the model's context)
CHECK_SAMPLE = 3_000_000      # supervised pixels scored per shift (a fixed random sample)
WIDE_SPAN = 18                # shifts within +-REG_SPAN every px, out to +-WIDE_SPAN every 2 px


def _check_tiles(sup: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Tiles (y, x, h, w) for the model check: CHECK_TILE squares at least 30 % supervised, evenly spaced through the
    surface, enough to cover CHECK_FRACTION of the supervised area; a small item is one tile."""
    T, (H, W) = CHECK_TILE, sup.shape
    if H < T or W < T or sup.sum() <= CHECK_MIN_TILES * T * T * 0.6:
        return [(0, 0, H, W)]
    cands = [(ty, tx) for ty in range(0, H - T + 1, T // 2) for tx in range(0, W - T + 1, T // 2)
             if sup[ty:ty + T, tx:tx + T].mean() >= 0.3]
    if not cands:
        return [(0, 0, H, W)]
    need = max(CHECK_MIN_TILES, int(np.ceil(CHECK_FRACTION * sup.sum() / (T * T * 0.6))))
    idx = np.unique(np.linspace(0, len(cands) - 1, min(need, len(cands))).round().astype(int))
    return [(*cands[i], T, T) for i in idx]


def _mosaic(d: Path, name: str, tiles) -> tuple[Path, list[int]]:
    """The tiles of an item's volume side by side (zero gaps between) as one temporary volume; tile column offsets."""
    vol = d / "surface-volume.zarr" / "0"
    L = int(_open(d / "surface-volume.zarr").shape[0])
    th = max(t[2] for t in tiles)
    offs = list(np.cumsum([0] + [t[3] + CHECK_GAP for t in tiles[:-1]]))
    m = np.zeros((L, th, offs[-1] + tiles[-1][3]), np.uint8)
    for (ty, tx, h, w), ox in zip(tiles, offs):
        m[:, :h, ox:ox + w] = labels.read_box(vol, ((0, L), (ty, ty + h), (tx, tx + w)))
    path = paths.data("cache", "regcheck", f"{name}-mosaic.zarr")
    shutil.rmtree(path, ignore_errors=True)
    labels.create_full_depth(path, tuple(m.shape))
    labels.write_direct(path / "0", m)
    return path, [int(o) for o in offs]


def _model_scores(c, d: Path, checkpoint: Path) -> dict:
    """The official inference of `checkpoint` (forward and reversed) on the item's check tiles; the AUC of the labels
    moved by every shift of the grid, and of the reversed reading."""
    import tifffile

    from ink9um_train import evaluate

    sup = _centre(d / f"{c.name}_supervision_mask.zarr") > 0
    ink = _centre(d / f"{c.name}_inklabels.zarr") > 0
    tiles = _check_tiles(sup)
    path, offs = _mosaic(d, c.name, tiles)
    outs = evaluate.infer(path, checkpoint, paths.data("cache", "regcheck", f"{c.name}.tif"), direction="both")
    pf = tifffile.imread(outs["forward"]).astype(np.float32) / 255.0
    pr = tifffile.imread(outs["reverse"]).astype(np.float32) / 255.0
    my, mx, y = [], [], []
    for (ty, tx, h, w), ox in zip(tiles, offs):
        m = CHECK_MARGIN if len(tiles) > 1 else WIDE_SPAN       # a whole item: its border is crop margin
        ly, lx = np.nonzero(sup[ty + m:ty + h - m, tx + m:tx + w - m])
        my.append(ly + m)
        mx.append(lx + m + ox)
        y.append(ink[ty + m + ly, tx + m + lx])
    my, mx, y = np.concatenate(my), np.concatenate(mx), np.concatenate(y)
    pick = np.random.default_rng(0).choice(len(my), min(len(my), CHECK_SAMPLE), replace=False)
    my, mx, y = my[pick], mx[pick], y[pick]
    shifts = [(sy, sx) for sy in range(-WIDE_SPAN, WIDE_SPAN + 1) for sx in range(-WIDE_SPAN, WIDE_SPAN + 1)
              if max(abs(sy), abs(sx)) <= REG_SPAN or (sy % 2 == 0 and sx % 2 == 0)]

    def auc(pred, sy, sx):                       # the label at q, moved by (sy, sx), lands on q + s
        py, px = my + sy, mx + sx
        ok = (py >= 0) & (py < pred.shape[0]) & (px >= 0) & (px < pred.shape[1])
        return evaluate.metrics(pred[py[ok], px[ok]], y[ok], np.ones(int(ok.sum()), bool))["auc"]

    grid = {sh: auc(pf, *sh) for sh in shifts}
    best = max(grid, key=grid.get)
    for f in path.parent.glob(f"{c.name}*"):
        shutil.rmtree(f) if f.is_dir() else f.unlink()
    return {"grid": grid, "best": best, "auc_reversed_at_best": auc(pr, *best), "tiles": len(tiles),
            "scored_px": int(len(my)), "area_share": round(sum(t[2] * t[3] for t in tiles) / max(1, sup.size), 3)}


def check_registration(checkpoint: Path, apply: bool = True) -> dict:
    """Each coarse and Diamond item without a model check yet: the official inference of `checkpoint`, forward and
    reversed, on check tiles covering ~CHECK_FRACTION of its supervision (_check_tiles), scored against its labels moved
    by every shift within +-REG_SPAN px (and every 2 px out to +-WIDE_SPAN).
    - A shift that beats the stored one by REG_MIN_GAIN AUC and lies >= 2 px away means the registration missed: with
      apply, every label plane of the item moves by it.
    - Reversed beating forward by ORIENT_MARGIN means the depth order is the opposite of the official one: the volume's
      layers are reversed (once), and the item is checked again.
    - Accepted when the AUC of the labels as finally stored is at least AUC_MIN and forward beats reversed by
      ORIENT_MARGIN (and, for Diamond items, the build gates passed).
    Items checked earlier on whole renders over +-REG_SPAN whose optimum lay on that range's edge get the wide grid
    here (model_check_wide; the same shift rule)."""
    from ink9um_train import production_dls as D

    out = {}
    targets = [(c, coarse_dir(c), "coarse.json") for c in COARSE if (coarse_dir(c) / "coarse.json").exists()]
    targets += [(x, D.dls_dir(x), "dls.json") for x in D.candidates() if (D.dls_dir(x) / "dls.json").exists()]
    for c, d, recname in targets:
        rec = json.loads((d / recname).read_text())
        mc = rec.get("model_check")
        if rec.get("build_refused") or rec.get("gate_ok") is False:
            out[c.name] = rec.get("build_refused") or {"gate": rec.get("gate")}
            continue
        edge = mc and max(abs(v) for v in mc["best_shift"]) >= REG_SPAN and not rec.get("model_check_wide")
        if mc and not edge:
            out[c.name] = mc
            continue
        while True:
            r = _model_scores(c, d, checkpoint)
            grid, best = r["grid"], r["best"]
            if not mc and not rec.get("depth_reversed") and r["auc_reversed_at_best"] - grid[best] >= ORIENT_MARGIN:
                _reverse_volume(d)
                rec["depth_reversed"] = True
                (d / recname).write_text(json.dumps(rec, indent=1))
                log(f"{c.name}: reversed reading wins: depth order reversed")
                continue
            break
        moved = apply and grid[best] - grid[(0, 0)] >= REG_MIN_GAIN and max(abs(best[0]), abs(best[1])) >= 2
        auc_final = grid[best] if moved else grid[(0, 0)]
        if moved:
            _move_item_labels(c, d, *best)
            if "affine_b" in rec:                    # label(p) = old(p - s) = fine(A (p - s) + b)
                rec["affine_b"] = (np.array(rec["affine_b"]) - np.array(rec["affine_A"]) @ np.array(best)).tolist()
        res = {"checkpoint": str(checkpoint), "method": "check tiles", "tiles": r["tiles"],
               "area_share": r["area_share"], "scored_px": r["scored_px"], "auc_stored": grid[(0, 0)],
               "best_shift": list(best), "auc_best": grid[best], "auc_reversed_at_best": r["auc_reversed_at_best"],
               "applied": bool(moved), "auc_final": auc_final}
        if mc:                                       # the wide grid after an edge optimum of the first check
            rec["model_check_wide"] = res
            if moved:
                ok = auc_final >= AUC_MIN and grid[best] - r["auc_reversed_at_best"] >= ORIENT_MARGIN
                rec["accepted"] = bool(ok and rec.get("gate_ok", True))
        else:
            ok = auc_final >= AUC_MIN and grid[best] - r["auc_reversed_at_best"] >= ORIENT_MARGIN
            res["passed"] = bool(ok)
            rec["model_check"] = res
            rec["accepted"] = bool(ok and rec.get("gate_ok", True))
        (d / recname).write_text(json.dumps(rec, indent=1))
        out[c.name] = res
        log(f"{c.name}: {'wide check' if mc else 'model check'} {res} -> "
            f"{'accepted' if rec['accepted'] else 'NOT accepted'}")
    return out


def _reverse_volume(d: Path) -> None:
    v = _open(d / "surface-volume.zarr")
    arr = np.asarray(v[:])[::-1].copy()
    attrs = _attrs(d / "surface-volume.zarr")
    new, old = d / "surface-volume.zarr.new", d / "surface-volume.zarr.old"
    for q in (new, old, new.with_name(new.name + ".partial")):
        shutil.rmtree(q, ignore_errors=True)
    group, a = labels.create_full_depth(new.with_name(new.name + ".partial"), tuple(arr.shape))
    a[:] = arr
    group.attrs.update({**attrs, "depth_reversed_by_model_check": True})
    labels._publish(new.with_name(new.name + ".partial"), new)
    (d / "surface-volume.zarr").rename(old)
    new.rename(d / "surface-volume.zarr")
    shutil.rmtree(old)


def _move_item_labels(c, d: Path, dy: int, dx: int) -> None:
    """Move every label plane of an item (and its held-out masks and test labels) by (dy, dx)."""
    names = ["inklabels", "supervision_mask"] + (["validation_mask"] if (d / f"{c.name}_validation_mask.zarr").exists()
                                                 else [])
    _rewrite(d, c.name, {n: shift(_centre(d / f"{c.name}_{n}.zarr") > 0, dy, dx) for n in names},
             {"model_check_shift_px": [dy, dx]})
    for f, keys in ((d / "heldout.npz", ("held",)), (paths.data("test", "blocks", c.name, "labels.npz"),
                                                     ("ink", "scored"))):
        if f.exists():
            z = np.load(f)
            np.savez_compressed(f, **{k: shift(z[k], dy, dx) for k in keys})


def coarse_state(c: Coarse):
    """None: not built or not checked yet; True: accepted; False: refused (by a build gate or the model check)."""
    p = coarse_dir(c) / "coarse.json"
    return json.loads(p.read_text()).get("accepted") if p.exists() else None


def coarse_accepted(c: Coarse) -> bool:
    return coarse_state(c) is True


# ------------------------------------------------------------------------------------------------- readiness
def problems(item: dict) -> list[str]:
    """Production checks added to data._stats: leakage guards ran, validation masks are whole, gates passed."""
    out = []
    d, name, kind = Path(item["dir"]), item["name"], item["kind"]
    all1 = paths.layout() == "all1"                       # the refit: the blocks train again (production_all)
    if name in TEST_BLOCKS and not all1 and "test_block_removed" not in _attrs(d / f"{name}_supervision_mask.zarr"):
        out.append("the test block was not removed from the training labels")
    if name in TEST_BLOCKS and all1 and "test_block_restored" not in _attrs(d / f"{name}_supervision_mask.zarr"):
        out.append("the test block was not restored to the training labels")
    if kind == "validation":
        v, s = d / f"{name}_validation_mask.zarr", d / f"{name}_supervision_mask.zarr"
        if not v.exists() or not np.array_equal(_centre(v) > 0, _centre(s) > 0):
            out.append("the validation mask is missing or differs from the supervision")
    if name.endswith(("-c936", "-c864")):
        rec = json.loads((d / "coarse.json").read_text()) if (d / "coarse.json").exists() else {}
        if not rec.get("model_check"):
            out.append("no model check (ink9um prod check-registration)")
        elif not rec.get("accepted"):
            out.append("not accepted by the model check")
    if kind == "dls":
        rec = json.loads((d / "dls.json").read_text())
        if not (rec.get("model_check") and rec.get("accepted")) and not (all1 and (rec.get("all1_check") or {})
                                                                          .get("trains")):
            out.append("Diamond item without a passed model check")
    if not paths.data("guard", "guard.json").exists():
        out.append("the same-papyrus guard has not run (ink9um prod data --parts guard)")
    return out


# ------------------------------------------------------------------------------------------------- run audit
def audit(run: str) -> dict:
    """A run's sampling record (the official trainer's sampling_observed.json) against the layout: validation never
    drawn, every training representation present with patches, the observed share per representation family against
    the expected one (ink9um_run.json)."""
    from ink9um_train import config

    out_dir = paths.runs(run)
    obs = json.loads((out_dir / "sampling_observed.json").read_text())
    meta = json.loads((out_dir / "ink9um_run.json").read_text())
    cfg = json.loads((out_dir / "train_config.json").read_text())
    by_rep = obs["observed_by_representation"]
    total = sum(by_rep.values())
    problems = []
    if VALIDATION_SCROLL in obs["observed_by_scroll"]:
        problems.append(f"{VALIDATION_SCROLL} was drawn for training")
    reps = [(d["sampling_scroll"] == VALIDATION_SCROLL, d["sampling_representation_keys"][seg])
            for d in cfg["datasets"] for seg in d["segments"]]
    val_reps = {r for v, r in reps if v}
    if val_reps & set(by_rep):
        problems.append(f"validation representations drawn: {sorted(val_reps & set(by_rep))}")
    train_reps = {r for v, r in reps if not v}
    src = obs["target"].get("source_patches_by_representation", {})
    missing = sorted(r for r in train_reps if not src.get(r))
    if missing:
        problems.append(f"training representations without patches: {missing}")
    fam: dict[str, float] = {}
    for r, n in by_rep.items():
        fam[r.split(":", 1)[0]] = fam.get(r.split(":", 1)[0], 0) + n
    observed = {k: round(v / total * cfg["batch_size"], 2) for k, v in sorted(fam.items())} if total else {}
    expected = meta.get("expected_patches_per_batch") or config.expected_shares(cfg)
    return {"run": run, "steps": obs.get("training_step_completed"), "samples": total,
            "observed_patches_per_batch": observed, "expected_patches_per_batch": expected,
            "source_patches_by_representation_family": {
                k: sum(v for r, v in src.items() if r.split(":", 1)[0] == k) for k in sorted(
                    {r.split(":", 1)[0] for r in src})},
            "problems": problems}


# ------------------------------------------------------------------------------------------------- splits
def write_splits() -> Path:
    """splits.json: every item's role and representation, the held-out blocks and regions, the coarse records (the all1
    layout: production_all.write_splits)."""
    from ink9um_train import data
    from ink9um_train import production_dls as D

    if paths.layout() == "all1":
        from ink9um_train import production_all

        return production_all.write_splits()

    items = []
    for c in data.official_cases():
        items.append({"name": c["case"], "role": "train", "kind": "official_" + ("aligned" if c["set"] == ALIGNED
                                                                                 else "native"),
                      "physical": PHYSICAL_ALIASES.get(c["case"]), "dir": str(paths.data("labels", c["set"],
                                                                                         c["case"]))})
    for e in EXTRA:
        role = "validation" if e.obj == "PHerc0500P2" else "train"
        items.append({"name": e.name, "role": role, "kind": "fine_s3", "representation": e.representation,
                      "dir": str(fine_dir("validation" if role == "validation" else "extra", e.name))})
    for c in COARSE:
        state = coarse_state(c)
        role = c.role if state else ("excluded" if state is False else "pending")
        items.append({"name": c.name, "role": role, "kind": "coarse", "representation": c.representation,
                      "physical": c.physical, "dir": str(coarse_dir(c))})
    for f in FRAGMENTS:
        items.append({"name": f.key, "role": "test" if f.key == FRAGMENT_TEST else "train", "kind": "fragment",
                      "dir": str(paths.data("test" if f.key == FRAGMENT_TEST else "fragments", f.key))})
    dls = {x.name: json.loads((D.dls_dir(x) / "dls.json").read_text()) for x in D.candidates()
           if (D.dls_dir(x) / "dls.json").exists()}
    capped = {x.name for x in D.in_training()[1]}
    for name, r in dls.items():
        role = "train" if r.get("accepted") else ("excluded" if r.get("accepted") is False else "pending")
        if name in capped:
            auc = (r.get("model_check") or {}).get("auc_final", 0)
            role = (f"excluded (ink visibility: model-check AUC {auc} < {D.TRAIN_AUC_MIN})" if auc < D.TRAIN_AUC_MIN
                    else "excluded (batch-share cap)")
        items.append({"name": name, "role": role, "kind": "dls_7p91",
                      "representation": r.get("representation"), "dir": str(paths.data("gated", "dls", name))})
    blocks = paths.data("test", "blocks")
    tests = {"fragment": str(paths.data("test", FRAGMENT_TEST)),
             "official_regions": {c: str(paths.data("official_validation", c)) for c in OFFICIAL_REGIONS},
             "blocks": {p.name: json.loads((p / "done.json").read_text())
                        for p in sorted(blocks.glob("*")) if (p / "done.json").exists()} if blocks.exists() else {}}
    coarse = {c.name: json.loads((coarse_dir(c) / "coarse.json").read_text()) for c in COARSE
              if (coarse_dir(c) / "coarse.json").exists()}
    guard = paths.data("guard", "guard.json")
    out = {"layout": LAYOUT, "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "gap_mm": GAP_MM,
           "items": items, "test": tests, "coarse": coarse, "dls": dls,
           "same_papyrus_guard": json.loads(guard.read_text()) if guard.exists() else None,
           "test_blocks_fine_level0": TEST_BLOCKS, "physical_aliases": PHYSICAL_ALIASES,
           "notes": ["The official regions keep the official handling on their own fine items (outside supervision, "
                     "no gap); on every other segment of the same papyrus (same-papyrus guard) and on the coarse "
                     "versions they are removed with a 2 mm gap.",
                     "A coarse or Diamond item trains only if it passed the model check (accepted)."]}
    p = paths.data("splits.json")
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return p


def items() -> list[dict]:
    """The production layout's trainer items (train + validation), for data.write_manifest / check_ready."""
    from ink9um_train import data
    from ink9um_train import production_dls as D
    from ink9um_train.sources import FRAGMENT_SCROLL, PROD_DATA_REPO

    out = []
    all1 = paths.layout() == "all1"                                  # 0500P2 trains in its own group (production_all)
    sentinel = "phercparis4-w02" if all1 else None                   # production_all.SENTINEL_CASE: validation only
    for c in data.official_cases():
        val = c["case"] == sentinel
        out.append({"kind": "validation" if val else "official_" + ("aligned" if c["set"] == ALIGNED else "native"),
                    "name": c["case"], "scroll": VALIDATION_SCROLL if val else c["scroll"],
                    "dir": str(paths.data("labels", c["set"], c["case"])),
                    "source": c["source"], "label_attrs": c["label_attrs"]})
    for e in EXTRA:
        val = e.obj == "PHerc0500P2"
        out.append({"kind": "validation" if val and not all1 else "extra", "name": e.name, "object": e.obj,
                    "scroll": ("0500P2" if all1 else VALIDATION_SCROLL) if val else e.scroll,
                    "representation": e.representation,
                    "dir": str(fine_dir("validation" if val else "extra", e.name)), "source": S3B + e.render,
                    "pitch_um": e.pitch_um * 4})
    for c in COARSE:
        if coarse_state(c) is False:
            continue                                               # refused: not a trainer item
        val = c.role == "validation" and not all1
        out.append({"kind": "validation" if val else "coarse", "name": c.name, "object": c.obj,
                    "scroll": "0500P2" if all1 and c.role == "validation" else c.scroll,
                    "representation": c.representation, "dir": str(coarse_dir(c)),
                    "source": S3B + f"{c.segment}/surface-volumes/{c.volume}.zarr", "pitch_um": c.pitch_um})
    group = {c["case"]: c["scroll"] for c in data.official_cases()}
    for x in D.in_training()[0]:
        out.append({"kind": "dls", "name": x.name, "object": x.obj, "scroll": group[x.case],
                    "representation": x.representation,
                    "dir": str(D.dls_dir(x)), "source": D.ZARR_URL[x.obj], "pitch_um": 7.91})
    for f in FRAGMENTS:
        if f.key == FRAGMENT_TEST:
            continue
        out.append({"kind": "fragment", "name": f.key, "object": f.obj, "scroll": FRAGMENT_SCROLL,
                    "representation": f.representation, "dir": str(paths.data("fragments", f.key)),
                    "source": f"official fragment {f.folder} (3.24 um); built copy in hf://datasets/{PROD_DATA_REPO}"})
    return out
