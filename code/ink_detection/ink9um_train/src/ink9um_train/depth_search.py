"""depth_search: A, B, C and D across the depth of the surface (experiments/depth_search/README.md: the test, its
metrics and results; SOURCES.md: where each item comes from and the checks against the official renders).

Every sentinel item is rendered again, thick, from its scan and its mesh, with the official renderer's geometry
(villa's vesuvius.tifxyz_label_transfer.self_render_tifxyz: vc_render_tifxyz XYZ and normals, canvas pixel r at grid
(r + 0.5) * stored / out) sampled trilinear on the GPU (ink_iter.ct: the scan's chunks, fetched once), then read at 17
depths (the surface moved -118 ... +118 um along its normal, 14.8 um apart) as volumes in the item's own format, each
depth the nearest plane of the thick volume's fine grid (SUB).

    INK9UM_DATA=/workspace/de/data INK9UM_RUNS=/workspace/de/runs INK9UM_LAYOUT=all1 \\
        python -m ink9um_train.depth_search <step>
steps: items (the parts), probe / probe_frag (the official renderer's conventions), thick (the thick volumes), full
(per item: its 17 depth renders and the official render, read by A-D, maps compacted), depths / infer (those two
alone), realize (the realized surfaces), score (depth_score.run: the readings, scores, report).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from ink9um_train import paths

ROOT = Path(os.environ.get("DS_ROOT", "/workspace/de"))       # thick volumes, depths, maps, results (kept)
ITER_SRC = Path(__file__).resolve().parents[4] / "ink_detection_iteration" / "src"   # ink_iter.ct: chunks, GPU sampler
S3 = "https://vesuvius-challenge-open-data.s3.amazonaws.com"
SHIFTS_UM = np.round(np.arange(-8, 9) * 14.8, 1)              # 17 depths: the viewer's +-16 presses, 2 apart
MARGIN_UM = 120.0                                              # beyond the last shift and the model's window (21 x 9.6)

# The official renders and what they were made from (SOURCES.md). Aligned: the S3 render at 2.399 um (109 planes,
# level 2 = 4x in y, x) -> the official preparer (planes 13..96, rounded 4-plane means -> 21 slices of 9.596 um).
ALIGNED = {
    "pherc0139-w016": ("PHerc0139/segments/20250108000004-w029_2025010827", "2.399um-0.22m-78keV-volume-20260102150214",
                       "PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr",
                       "20250108000004-on-20260102150214-2.399um.tifxyz"),
    "pherc0814-46527": ("PHerc0814/segments/20260226000000-46527_2um_try2", "2.399um-0.22m-78keV-volume-20260309142202",
                        "PHerc0814/volumes/20260309142202-2.399um-0.2m-78keV-masked.zarr",
                        "20260226000000-on-20260309142202-2.399um.tifxyz"),
    "pherc1667-w029": ("PHerc1667/segments/20251212185248-w029_20251212185248662_flatboi",
                       "2.399um-0.22m-78keV-volume-20251217075048",
                       "PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr",
                       "20251212185248-on-20251217075048-2.399um.tifxyz"),
    "phercparis4-w02": ("PHercParis4/segments/20231031143852", "2.4um-0.22m-78keV-volume-20260411134726",
                        "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr",
                        "20231031143852-on-20260411134726-2.4um.tifxyz"),
}
ALIGNED_UM, PREP_START, PREP_PLANES, PREP_POOL = 2.399, 13, 84, 4
ALIGNED_LEVEL = 1       # the 2.4 um scans' level 1 (4.8 um): level 0 would be > 100 GB of chunks for the four items
# Survey (coarse) items: the S3 render at 9.362 um, level 0, 28 planes, cropped (coarse.json crop_yx), as it is.
COARSE = {
    "pherc0139-w016-c936": ("PHerc0139/segments/20250108000004-w029_2025010827",
                            "9.362um-1.2m-113keV-volume-20250728140407",
                            "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
                            "20250108000004-on-20250728140407-9.362um.tifxyz", "PHerc0139"),
    "pherc0814-46527-c936": ("PHerc0814/segments/20260226000000-46527_2um_try2",
                             "9.362um-1.2m-113keV-volume-20250804134230",
                             "PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr",
                             "20260226000000-on-20250804134230-9.362um.tifxyz", "PHerc0814"),
}
COARSE_UM = 9.362


def log(msg: str) -> None:
    print(f"[depth_search {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _iter():
    if str(ITER_SRC) not in sys.path:
        sys.path.insert(0, str(ITER_SRC))
    from ink_iter import ct

    return ct


# ------------------------------------------------------------------------------------------------- items
def sentinel_items() -> list[dict]:
    """The sentinel's eight items exactly as sentinel.items() makes them (select_model.test_items's six held-out items,
    without the production layout's other test blocks, which this box does not hold; then Paris 4 w02), each tagged
    with where its canvas comes from (kind, source)."""
    from ink9um_train import production as P
    from ink9um_train import select_model as S
    from ink9um_train import sentinel as SN
    from ink9um_train.sources import ALIGNED as ALIGNED_DIR

    out = []
    d = paths.data("test", P.FRAGMENT_TEST)
    sup = S._centre(d / f"{P.FRAGMENT_TEST}_supervision_mask.zarr") > 0
    ink = S._centre(d / f"{P.FRAGMENT_TEST}_inklabels.zarr") > 0
    out.append({**S._item("test_frag6", d, 9.596, ink & sup, sup, crop=False), "kind": "frag", "source": "frag6"})
    for case in ("pherc0139-w016", "pherc0814-46527", "pherc1667-w029"):
        d = paths.data("labels", ALIGNED_DIR, case)
        region = S._centre(paths.data("official_validation", case, f"{case}_validation_mask.zarr")) > 0
        ink = S._centre(d / f"{case}_inklabels.zarr") > 0
        out.append({**S._item(f"test_region_{case}", d, 9.596, ink & region, region, crop=True), "kind": "aligned",
                    "source": case})
    for name, obj in (("pherc0139-w016-c936", "PHerc0139"), ("pherc0814-46527-c936", "PHerc0814")):
        z = np.load(paths.data("test", "blocks", name, "labels.npz"))
        d = paths.data("coarse", obj, name)
        out.append({**S._item(f"test_block_{name}", d, COARSE_UM, z["ink"] & z["scored"], z["scored"], crop=True),
                    "kind": "coarse", "source": name})
    for it in SN._w02_items():
        kind = "aligned" if it["id"] == "sent_w02_fine" else "dls"
        it["kind"], it["source"] = kind, ("phercparis4-w02" if kind == "aligned" else "phercparis4-w02-dls791")
        out.append(it)
    return out


def items() -> list[dict]:
    """The sentinel's eight items, each with its parts (id, the render cut for it, its box on the item's canvas,
    ink / scored / valid on the box) and where its canvas comes from (kind, source)."""
    return [it if "parts" in it else _one(it, it["kind"], it["source"]) for it in sentinel_items()]


def _one(it: dict, kind: str, source: str) -> dict:
    """A whole (uncropped, or cropped by _item) item as an item of one part."""
    import tifffile

    rd = Path(it["dir"])
    rec = json.loads((rd / "render.json").read_text())
    valid = tifffile.imread(rd / "valid.tif") > 0
    part = {**it, "box_yx": rec.get("box_yx"), "valid": valid, "scored": it["scored"] & valid,
            "ink": it["ink"] & valid}
    return {"id": it["id"], "pitch_um": it["pitch_um"], "parts": [part], "kind": kind, "source": source}


def parts_of(its: list[dict]) -> list[dict]:
    out = []
    for it in its:
        for p in it["parts"]:
            box = p.get("box_yx") or json.loads((Path(p["dir"]) / "render.json").read_text())["box_yx"]
            out.append({**p, "item": it["id"], "kind": it["kind"], "source": it["source"], "box_yx": list(box)})
    return out


# ------------------------------------------------------------------------------------------------- the renderer
class TifxyzRender:
    """One official mesh on one scan: the official render's geometry on its level-0 canvas (out_shape), sampled on
    the GPU at offsets (level-0 scan voxels along the normal). With `level` 1 the canvas has half the pixels per side
    (each pixel the centre of two level-0 ones) and the samples come from the scan's level 1 (2 x 2 x 2 means: 8x less
    data), its voxel i centred on level-0 coordinate 2i + 0.5."""

    def __init__(self, mesh_url: str, scan_url: str, out_shape: tuple[int, int], cache: Path, dev="cuda",
                 level: int = 0):
        from vesuvius.tifxyz_label_transfer.io import load_surface

        self.ct = _iter()
        mesh = _fetch_mesh(mesh_url, cache / "mesh")
        self.surface = load_surface(mesh)
        self.level = int(level)
        f = 2 ** self.level
        self.out_shape = (int(out_shape[0]) // f, int(out_shape[1]) // f)
        self.z = self.ct.RemoteZarr(f"{scan_url.rstrip('/').rsplit('/', 1)[0]}/{self.level}",
                                    cache / f"scan{self.level}")
        self.dev = dev

    def to_scan(self, xyz_l0):
        """Level-0 voxel coordinates (x, y, z) -> this level's (x, y, z)."""
        f = 2 ** self.level
        return xyz_l0 if f == 1 else (xyz_l0 - (f - 1) / 2) / f

    def geometry(self, r0: int, r1: int, c0: int, c1: int):
        from vesuvius.tifxyz_label_transfer.self_render_tifxyz import surface_tile_geometry

        return surface_tile_geometry(self.surface, self.out_shape, (r0, r1, c0, c1))

    def chunks_for(self, xyz, normals, valid, offsets, step: int = 8, margin: float = 10.0) -> np.ndarray:
        """The scan chunks the trilinear samples of these pixels at these offsets touch: the shell itself, sampled
        every `step` pixels and every `step` voxels along the normal, each sample widened by +-`margin` voxels on every
        axis (more than the gaps between samples and the +1 trilinear corner), not the box around it (~4x fewer)."""
        C = self.z.C
        sub = (slice(None, None, step), slice(None, None, step))
        p, n = xyz[sub][valid[sub]], normals[sub][valid[sub]]
        if not p.size:
            return np.zeros((0, 3), np.int64)
        lo_o, hi_o = float(min(offsets)), float(max(offsets))
        os_ = np.arange(lo_o, hi_o + step, step).clip(lo_o, hi_o)
        pts = self.to_scan((p[None] + os_[:, None, None] * n[None]).reshape(-1, 3))[:, ::-1]   # zyx, this level
        keys = set()
        for dz in (-margin, margin):
            for dy in (-margin, margin):
                for dx in (-margin, margin):
                    k = np.unique(np.floor((pts + (dz, dy, dx)) / C).astype(np.int64), axis=0)
                    keys.update(map(tuple, k.tolist()))
        a = np.array(sorted(keys), np.int64)
        nch = np.array(self.z.nchunks)
        return a[((a >= 0) & (a < nch)).all(1)]

    def render(self, r0: int, r1: int, c0: int, c1: int, offsets, tile: int = 256, pool: int = 1, evict: bool = False,
               pool_round: str = "rint"):
        """(len(offsets), (r1 - r0) // pool, (c1 - c0) // pool) uint8 and the valid mask on that grid: trilinear
        samples truncated to uint8 (the official renders truncate: the probe, 72 % of the values identical, mean
        difference 0.44 grey levels, against 44 % / 0.74 when rounded), then `pool` x `pool` means (the official
        level-2 surface volumes: pool 4), rounded by `pool_round` (rint / floor). Rendered in bands of tiles; with
        `evict`, each band's scan chunks are deleted once it is done (they are public and fetched again if needed)."""
        import torch

        offs = torch.as_tensor(np.asarray(offsets, np.float64), device=self.dev)
        H, W = (r1 - r0) // pool, (c1 - c0) // pool
        out = np.zeros((len(offsets), H, W), np.uint8)
        okm = np.zeros((H, W), bool)
        band = tile * 8
        for b0 in range(r0, r1, band):
            b1 = min(r1, b0 + band)
            geo, need = [], []
            for t0 in range(b0, b1, tile):
                for u0 in range(c0, c1, tile):
                    t1, u1 = min(b1, t0 + tile), min(c1, u0 + tile)
                    xyz, nrm, ok = self.geometry(t0, t1, u0, u1)
                    geo.append((t0, t1, u0, u1, xyz, nrm, ok))
                    if ok.any():
                        need.append(self.chunks_for(xyz, nrm, ok, offsets))
            keys = np.unique(np.concatenate(need), axis=0) if need else np.zeros((0, 3), np.int64)
            self.z.fetch(keys, what=f"band {b0}-{b1}")
            smp = self.ct.ChunkSampler(self.z, keys, self.dev)
            for t0, t1, u0, u1, xyz, nrm, ok in geo:
                if not ok.any():
                    continue
                p = torch.as_tensor(xyz, device=self.dev)
                n = torch.as_tensor(nrm, device=self.dev)
                pts = self.to_scan(p[None] + offs[:, None, None, None] * n[None])[..., [2, 1, 0]]   # zyx
                v = smp.sample(pts)
                v = torch.floor(v).clamp(0, 255)                       # the official renders truncate
                okt = torch.as_tensor(ok, device=self.dev)
                v = torch.where(okt[None], v, torch.zeros_like(v))
                if pool > 1:
                    h, w = (t1 - t0) // pool * pool, (u1 - u0) // pool * pool
                    v = v[:, :h, :w].reshape(len(offsets), h // pool, pool, w // pool, pool).mean((2, 4))
                    v = torch.round(v) if pool_round == "rint" else torch.floor(v)
                    okp = okt[:h, :w].reshape(h // pool, pool, w // pool, pool).all(3).all(1)
                else:
                    okp = okt
                y, x = (t0 - r0) // pool, (u0 - c0) // pool
                out[:, y:y + v.shape[1], x:x + v.shape[2]] = v.to(torch.uint8).cpu().numpy()
                okm[y:y + v.shape[1], x:x + v.shape[2]] = okp.cpu().numpy()
            del smp
            torch.cuda.empty_cache()
            if evict:
                for k in keys:
                    p = self.z._path(tuple(k))
                    if p.exists():
                        p.unlink()
        return out, okm


def _fetch_mesh(url: str, dst: Path) -> Path:
    """A tifxyz folder (x.tif, y.tif, z.tif, meta.json, mask.tif when present) from S3 over HTTPS, once."""
    import urllib.error
    import urllib.request

    d = dst / url.rstrip("/").split("/")[-1]
    if (d / "meta.json").exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    for f in ("x.tif", "y.tif", "z.tif", "mask.tif", "meta.json"):
        try:
            with urllib.request.urlopen(f"{url.rstrip('/')}/{f}", timeout=300) as r:
                (d / f).write_bytes(r.read())
        except urllib.error.HTTPError as e:
            if f != "mask.tif":
                raise RuntimeError(f"{url}/{f}: HTTP {e.code}")
    return d


def _s3_shape(url: str) -> tuple[int, ...]:
    """An S3 zarr level's shape (its .zarray)."""
    import urllib.request

    with urllib.request.urlopen(url.rstrip("/") + "/.zarray", timeout=120) as r:
        return tuple(json.loads(r.read())["shape"])


# ------------------------------------------------------------------------------------------------- the probe
def probe(kind: str, key: str, size: int = 128, search: float = 3.0) -> dict:
    """Our render against the official S3 render on one tile near the surface's centre: the plane offset (in steps of
    half a plane) and the normal's sign that reproduce each official plane k at offset sign * (k - L // 2 + delta), and
    the agreement there (share of exact values, largest and mean difference)."""
    seg, rend, scan, mesh = (ALIGNED[key] if kind == "aligned" else COARSE[key])[:4]
    off_url = f"{S3}/{seg}/surface-volumes/{rend}.zarr/0"
    L, H, W = _s3_shape(off_url)
    cache = ROOT / "cache" / key
    rr = TifxyzRender(f"{S3}/{seg}/mesh/{mesh}", f"{S3}/{scan}/0", (H, W), cache)
    sv = rr.surface.valid
    gy, gx = np.argwhere(sv).mean(0)
    cy, cx = int(gy * H / sv.shape[0]) // 128 * 128, int(gx * W / sv.shape[1]) // 128 * 128
    off = _read_official(off_url, (0, L, cy, cy + size, cx, cx + size))
    deltas = np.arange(-search, search + 0.25, 0.5)
    best = None
    for sign in (1.0, -1.0):
        offs = np.concatenate([sign * (np.arange(L) - L // 2 + d) for d in deltas])
        mine, ok = rr.render(cy, cy + size, cx, cx + size, offs, tile=size)
        for i, d in enumerate(deltas):
            m = mine[i * L:(i + 1) * L]
            diff = np.abs(m.astype(int) - off.astype(int))[:, ok]
            score = float((diff == 0).mean()) if diff.size else 0.0
            if best is None or score > best["exact_share"]:
                best = {"sign": sign, "delta_planes": float(d), "exact_share": round(score, 4),
                        "within_1": round(float((diff <= 1).mean()), 4) if diff.size else 0.0,
                        "max_diff": int(diff.max()) if diff.size else None,
                        "mean_abs_diff": round(float(diff.mean()), 4) if diff.size else None}
    best.update({"kind": kind, "key": key, "tile_yx": [cy, cx], "official_planes": L, "valid_px": int(ok.sum())})
    log(f"probe {key}: {best}")
    return best


def _read_official(url: str, box) -> np.ndarray:
    """A box (z0, z1, y0, y1, x0, x1) of one level of an official S3 render (zarr v2 over HTTPS, its own codec)."""
    import urllib.error
    import urllib.request

    import numcodecs

    with urllib.request.urlopen(url + "/.zarray", timeout=120) as r:
        za = json.loads(r.read())
    shape, ch = za["shape"], za["chunks"]
    sep = za.get("dimension_separator", ".")
    codec = numcodecs.get_codec(za["compressor"]) if za.get("compressor") else None
    z0, z1, y0, y1, x0, x1 = box
    out = np.zeros((z1 - z0, y1 - y0, x1 - x0), np.uint8)
    rng = [range(lo // c, (hi - 1) // c + 1) for lo, hi, c in ((z0, z1, ch[0]), (y0, y1, ch[1]), (x0, x1, ch[2]))]
    for kz in rng[0]:
        for ky in rng[1]:
            for kx in rng[2]:
                try:
                    with urllib.request.urlopen(f"{url}/{sep.join(map(str, (kz, ky, kx)))}", timeout=300) as r:
                        raw = r.read()
                except urllib.error.HTTPError:
                    continue
                c = np.frombuffer(codec.decode(raw) if codec else raw, np.uint8).reshape(ch)
                zs, ys, xs = kz * ch[0], ky * ch[1], kx * ch[2]
                a0, a1 = max(z0, zs), min(z1, zs + ch[0])
                b0, b1 = max(y0, ys), min(y1, ys + ch[1])
                e0, e1 = max(x0, xs), min(x1, xs + ch[2])
                out[a0 - z0:a1 - z0, b0 - y0:b1 - y0, e0 - x0:e1 - x0] = c[a0 - zs:a1 - zs, b0 - ys:b1 - ys,
                                                                             e0 - xs:e1 - xs]
    return out


# ------------------------------------------------------------------------------------------------- thick volumes
# Thick plane i of an aligned item = official plane i - ALIGNED_PAD (offset -(k - 54) scan voxels along the mesh normal,
# the probe's sign); of a survey item = official plane i - COARSE_PAD (offset -(k - 13.5)). Shifts go toward higher
# plane (= layer) index, toward the scroll axis: positive = the way VC3D's A pushes, negative = into the papyrus.
ALIGNED_PAD, COARSE_PAD = 41, 14
CONTEXT_PX = 256        # around the scored pixels: every window that holds a scored pixel lies on rendered papyrus


def render_box(part: dict) -> list[int]:
    """The part's scored pixels + CONTEXT_PX, on the part's own canvas (y0, y1, x0, x1)."""
    ys, xs = np.nonzero(part["scored"])
    h, w = part["scored"].shape
    return [max(0, int(ys.min()) - CONTEXT_PX), min(h, int(ys.max()) + 1 + CONTEXT_PX),
            max(0, int(xs.min()) - CONTEXT_PX), min(w, int(xs.max()) + 1 + CONTEXT_PX)]


def thick_path(pid: str) -> Path:
    return ROOT / "thick" / f"{pid}.zarr"


def _write_thick(pid: str, vol: np.ndarray, rec: dict) -> None:
    import zarr

    p = thick_path(pid)
    p.parent.mkdir(parents=True, exist_ok=True)
    z = zarr.open_array(str(p), mode="w", shape=vol.shape, chunks=(vol.shape[0], 256, 256), dtype="uint8")
    z[:] = vol
    (p.parent / f"{pid}.json").write_text(json.dumps(rec, indent=1))


def thick_aligned(part: dict) -> dict:
    """An aligned item's part, thick: the official render's level-0 canvas over the part's box x 4, 4 x 4 means to the
    item's level-2 grid, planes 2.399 um apart (ALIGNED_PAD beyond the official 109 on each side). The check: the
    official preparer (planes 13..96, rounded 4-plane means) on it against the item's 21 slices."""
    import zarr

    seg, rend, scan, mesh = ALIGNED[part["source"]]
    L, H0, W0 = _s3_shape(f"{S3}/{seg}/surface-volumes/{rend}.zarr/0")
    by, _, bx, _ = part["box_yx"]                                    # the part on the item's canvas
    ry0, ry1, rx0, rx1 = render_box(part)                            # the rendered box on the part
    y0, y1, x0, x1 = by + ry0, by + ry1, bx + rx0, bx + rx1
    n = L + 2 * ALIGNED_PAD
    offsets = -(np.arange(n) - ALIGNED_PAD - L // 2)
    t0 = time.time()
    lv = ALIGNED_LEVEL
    rr = TifxyzRender(f"{S3}/{seg}/mesh/{mesh}", f"{S3}/{scan}/0", (H0, W0), ROOT / "cache" / part["source"],
                      level=lv)
    k = 4 // 2 ** lv                                                 # canvas px per item px
    big = (y1 - y0) * (x1 - x0) > 4_000_000
    vol, ok = rr.render(k * y0, k * y1, k * x0, k * x1, offsets, pool=k, evict=big)
    item = np.asarray(zarr.open_array(str(Path(part["dir"]) / "surface.zarr"), mode="r")[:, ry0:ry1, rx0:rx1])
    mine = prepared(vol, 0.0)
    rec = {"part": part["id"], "kind": "aligned", "source": part["source"], "box_yx": part["box_yx"],
           "render_box_on_part": [ry0, ry1, rx0, rx1], "scan_level": lv, "sub": 1,
           "planes": int(n), "plane_um": ALIGNED_UM, "official_planes": int(L), "pad": ALIGNED_PAD,
           "offsets_voxels": [float(offsets[0]), float(offsets[-1])], "seconds": round(time.time() - t0),
           "check": _check(mine, item, part["valid"][ry0:ry1, rx0:rx1])}
    _write_thick(part["id"], vol, rec)
    log(f"thick {part['id']}: {vol.shape} in {rec['seconds']} s; check {rec['check']}")
    return rec


def thick_coarse(part: dict) -> dict:
    """A survey item's part, thick: the official render's level-0 canvas (the item's crop_yx), planes 9.362 um apart,
    COARSE_PAD beyond the official 28 on each side. The check: the central 28 planes against the item's."""
    import zarr

    seg, rend, scan, mesh, obj = COARSE[part["source"]]
    L, H0, W0 = _s3_shape(f"{S3}/{seg}/surface-volumes/{rend}.zarr/0")
    cj = json.loads(paths.data("coarse", obj, part["source"], "coarse.json").read_text())
    cy0, _, cx0, _ = cj["crop_yx"]
    by, _, bx, _ = part["box_yx"]
    ry0, ry1, rx0, rx1 = render_box(part)
    y0, y1, x0, x1 = by + ry0, by + ry1, bx + rx0, bx + rx1
    s = SUB["coarse"]
    n = s * (L - 1 + 2 * COARSE_PAD) + 1                          # plane i of the item = thick plane s * (i + PAD)
    offsets = -(np.arange(n) / s - COARSE_PAD - (L - 1) / 2)
    t0 = time.time()
    rr = TifxyzRender(f"{S3}/{seg}/mesh/{mesh}", f"{S3}/{scan}/0", (H0, W0), ROOT / "cache" / part["source"])
    vol, ok = rr.render(cy0 + y0, cy0 + y1, cx0 + x0, cx0 + x1, offsets)
    item = np.asarray(zarr.open_array(str(Path(part["dir"]) / "surface.zarr"), mode="r")[:, ry0:ry1, rx0:rx1])
    rec = {"part": part["id"], "kind": "coarse", "source": part["source"], "box_yx": part["box_yx"],
           "render_box_on_part": [ry0, ry1, rx0, rx1], "sub": s,
           "planes": int(n), "plane_um": COARSE_UM / s, "official_planes": int(L), "pad": COARSE_PAD,
           "offsets_voxels": [float(offsets[0]), float(offsets[-1])], "seconds": round(time.time() - t0),
           "check": _check(vol[::s][COARSE_PAD:COARSE_PAD + L], item, part["valid"][ry0:ry1, rx0:rx1])}
    _write_thick(part["id"], vol, rec)
    log(f"thick {part['id']}: {vol.shape} in {rec['seconds']} s; check {rec['check']}")
    return rec


DLS_PAD = 16            # Diamond layers (7.91 um) beyond the item's 31 on each side: +-126.6 um > the largest shift


def thick_dls(part: dict) -> dict:
    """A Paris 4 w02 Diamond part, thick: our own render (production_dls: the 7.91 um mesh, node normals, trilinear
    grid_sample, the item's sign and uint8 window) with DLS_PAD more layers on each side. The check: the central 31
    against the item's."""
    import torch
    import torch.nn.functional as F
    import zarr

    from ink9um_train import production_dls as PD

    d = PD.Dls("phercparis4-w02", "PHercParis4", "20231031143852", "20231031143852")
    g = zarr.open(str(paths.data("gated", "dls", d.name, "surface-volume.zarr")), mode="r")
    at = dict(g.attrs)
    cy0, _, cx0, _ = at["crop_yx"]
    sign, window, L = float(at["normal_sign"]), at["uint8_window"], int(at["layers"])
    by, _, bx, _ = part["box_yx"]
    ry0, ry1, rx0, rx1 = render_box(part)
    y0, y1, x0, x1 = cy0 + by + ry0, cy0 + by + ry1, cx0 + bx + rx0, cx0 + bx + rx1
    s = SUB["dls"]
    n_l = s * (L - 1 + 2 * DLS_PAD) + 1                          # layer i of the item = thick plane s * (i + PAD)
    need = context(part["valid"][ry0:ry1, rx0:rx1])              # outside: zero (never read by a window)
    sign_step = sign / s                                         # _tile_points: plane k at (k - n_l // 2) * sign_step
    t0 = time.time()
    dev = "cuda"
    cache = ROOT / "cache" / d.name
    X, Y, Z, nvalid, scale = PD.load_mesh(d, cache)
    Pn, n, du, dv = PD._node_normals(X, Y, Z, nvalid)
    keep = PD.LAYERS
    PD.LAYERS = n_l                                              # _tile_points reads it
    try:
        meta = PD._zarray(d.obj, cache)
        shape, cz, sep = tuple(meta["shape"]), tuple(meta["chunks"]), meta["dimension_separator"]
        keys = set()
        for ty in range(y0, y1, PD.TILE):
            for tx in range(x0, x1, PD.TILE):
                if not need[ty - y0:ty + PD.TILE - y0, tx - x0:tx + PD.TILE - x0].any():
                    continue
                pts, ok = PD._tile_points(Pn, n, nvalid, scale, ty, min(ty + PD.TILE, y1), tx, min(tx + PD.TILE, x1),
                                          sign_step, dev)
                q = pts[:, ok].reshape(-1, 3)
                if q.numel() == 0:
                    continue
                f = torch.floor(q).long()
                for dd in (0, 1):
                    k = torch.unique(torch.div(f + dd, torch.tensor(cz, device=dev), rounding_mode="floor"), dim=0)
                    keys.update(map(tuple, k.cpu().tolist()))
        nch = [-(-shape[i] // cz[i]) for i in range(3)]
        keys = {k for k in keys if all(0 <= k[i] < nch[i] for i in range(3))}
        st = PD.fetch_chunks(d.obj, keys, cache, sep)
        chunks = PD.decode_chunks(cache, keys, meta)
        img = np.zeros((n_l, y1 - y0, x1 - x0), np.uint8)
        okm = np.zeros((y1 - y0, x1 - x0), bool)
        for ty in range(y0, y1, PD.TILE):
            for tx in range(x0, x1, PD.TILE):
                ty1, tx1 = min(ty + PD.TILE, y1), min(tx + PD.TILE, x1)
                nt = need[ty - y0:ty1 - y0, tx - x0:tx1 - x0]
                if not nt.any():
                    continue
                pts, ok = PD._tile_points(Pn, n, nvalid, scale, ty, ty1, tx, tx1, sign_step, dev)
                q = pts[:, ok].reshape(-1, 3)
                if q.numel() == 0:
                    continue
                lo = [max(0, int(v)) for v in torch.floor(q.min(0).values).tolist()]
                hi = [min(int(v) + 2, shape[i]) for i, v in enumerate(torch.floor(q.max(0).values).tolist())]
                b = PD.block(chunks, lo, hi, meta)
                tb = torch.from_numpy(b if b.dtype == np.uint8 else b.astype(np.float32)).to(dev).float()
                size = torch.tensor([hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]], device=dev).float()
                rel = (pts - torch.tensor(lo, device=dev).float()) / (size - 1).clamp_min(1) * 2 - 1
                grid = rel[..., [2, 1, 0]].view(1, n_l, ty1 - ty, tx1 - tx, 3)
                v = F.grid_sample(tb[None, None], grid, mode="bilinear", align_corners=True)[0, 0]
                v = ((v - window[0]) * (255.0 / max(window[1] - window[0], 1e-6))).round().clamp(0, 255).to(torch.uint8)
                v[:, ~ok] = 0
                v[:, ~torch.as_tensor(nt, device=dev)] = 0
                img[:, ty - y0:ty1 - y0, tx - x0:tx1 - x0] = v.cpu().numpy()
                okm[ty - y0:ty1 - y0, tx - x0:tx1 - x0] = ok.cpu().numpy()
        chunks.clear()
    finally:
        PD.LAYERS = keep
    item = np.asarray(zarr.open_array(str(Path(part["dir"]) / "surface.zarr"), mode="r")[:, ry0:ry1, rx0:rx1])
    rec = {"part": part["id"], "kind": "dls", "source": d.name, "box_yx": part["box_yx"],
           "render_box_on_part": [ry0, ry1, rx0, rx1], "sub": s, "planes": int(n_l), "plane_um": 7.91 / s,
           "official_planes": L, "pad": DLS_PAD, "normal_sign": sign, "uint8_window": window, "chunks": st,
           "seconds": round(time.time() - t0),
           "check": _check(img[::s][DLS_PAD:DLS_PAD + L], item, part["valid"][ry0:ry1, rx0:rx1])}
    _write_thick(part["id"], img, rec)
    log(f"thick {part['id']}: {img.shape} in {rec['seconds']} s; check "
        f"{ {k: v for k, v in rec['check'].items() if k != 'per_plane_exact'} }")
    return rec


def dls_shifted(thick: np.ndarray, shift_um, n: int = 31) -> np.ndarray:
    """A Diamond part's 31 layers with the surface moved shift_um toward the scroll axis (thick: SUB planes per
    layer)."""
    s = SUB["dls"]
    return np.rint(_interp_planes(thick, _pos((DLS_PAD + np.arange(n)) * s, shift_um, 7.91 / s))).astype(np.uint8)


# Fragment 6 (PHerc51Cr4Fr8): the official surface processing's per-pixel map (result.ppm: each canvas pixel's point and
# normal on the 53 keV 3.24 um scan) -> layers along the normal (official layer l at offset sign * (l - 32), the probe's
# sign), sampled from the scan's level 1 (6.48 um means), then the item builder (data.resample_fragment): layers 2..63,
# area means to the 9.596 um grid and to 21 slices, the item's uint16 window to uint8.
FRAG = "https://dl.ash2txt.org/fragments/Frag6/PHerc51Cr4Fr8.volpkg"
FRAG_VOL = f"{FRAG}/volumes_zarr/53keV_3.24um_.zarr"
FRAG_SP = f"{FRAG}/working/PHerc0051Cr04Fr08_53keV_3.24um/surface_processing"
FRAG_UM, FRAG_LAYERS, FRAG_PAD, FRAG_LEVEL, FRAG_START, FRAG_WANT = 3.24, 65, 38, 1, 2, 62


class HttpZarr:
    """A zarr v2 level over HTTPS (any dtype, its codec), chunks mirrored into a folder; boxes assembled from them."""

    def __init__(self, url: str, cache: Path):
        import urllib.request

        self.url, self.cache = url.rstrip("/"), Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        zf = self.cache / ".zarray"
        if not zf.exists():
            with urllib.request.urlopen(self.url + "/.zarray", timeout=120) as r:
                zf.write_bytes(r.read())
        self.meta = json.loads(zf.read_text())
        self.shape, self.ch = tuple(self.meta["shape"]), tuple(self.meta["chunks"])
        self.sep = self.meta.get("dimension_separator", ".")
        self.dtype = np.dtype(self.meta["dtype"])

    def _p(self, k):
        return self.cache / self.sep.join(map(str, k))

    def fetch(self, keys, workers: int = 48) -> dict:
        import urllib.error
        import urllib.request
        from concurrent.futures import ThreadPoolExecutor

        todo = [k for k in keys if not self._p(k).exists()]

        def one(k):
            dst = self._p(k)
            dst.parent.mkdir(parents=True, exist_ok=True)
            for attempt in range(6):
                try:
                    with urllib.request.urlopen(f"{self.url}/{self.sep.join(map(str, k))}", timeout=120) as r:
                        b = r.read()
                    tmp = dst.with_name(dst.name + ".part")
                    tmp.write_bytes(b)
                    tmp.rename(dst)
                    return len(b)
                except urllib.error.HTTPError as e:
                    if e.code == 404:
                        dst.write_bytes(b"")
                        return 0
                    time.sleep(2 ** attempt)
                except Exception:                                      # noqa: BLE001 — network: retry
                    time.sleep(2 ** attempt)
            raise RuntimeError(f"{self.url}: chunk {k} failed")

        t0 = time.time()
        with ThreadPoolExecutor(workers) as pool:
            got = sum(pool.map(one, todo))
        log(f"{self.url.split('/')[-2]}: {len(keys)} chunks, {len(todo)} fetched ({got / 1e9:.2f} GB, "
            f"{time.time() - t0:.0f} s)")
        return {"chunks": len(keys), "fetched": len(todo), "bytes": int(got), "seconds": round(time.time() - t0)}

    def box(self, lo, hi) -> np.ndarray:
        import numcodecs

        codec = numcodecs.get_codec(self.meta["compressor"]) if self.meta.get("compressor") else None
        out = np.zeros(tuple(h - l for l, h in zip(lo, hi)), self.dtype)
        rng = [range(lo[i] // self.ch[i], (hi[i] - 1) // self.ch[i] + 1) for i in range(3)]
        for kz in rng[0]:
            for ky in rng[1]:
                for kx in rng[2]:
                    p = self._p((kz, ky, kx))
                    if not p.exists() or p.stat().st_size == 0:
                        continue
                    raw = p.read_bytes()
                    a = np.frombuffer(codec.decode(raw) if codec else raw, self.dtype).reshape(self.ch)
                    s_ = [max(lo[i], k * self.ch[i]) for i, k in enumerate((kz, ky, kx))]
                    e_ = [min(hi[i], (k + 1) * self.ch[i]) for i, k in enumerate((kz, ky, kx))]
                    out[s_[0] - lo[0]:e_[0] - lo[0], s_[1] - lo[1]:e_[1] - lo[1], s_[2] - lo[2]:e_[2] - lo[2]] = \
                        a[s_[0] - kz * self.ch[0]:e_[0] - kz * self.ch[0],
                          s_[1] - ky * self.ch[1]:e_[1] - ky * self.ch[1],
                          s_[2] - kx * self.ch[2]:e_[2] - kx * self.ch[2]]
        return out


def _ppm(path: Path):
    """A VC per-pixel map: (memmap (h, w, 6) float64: x, y, z, nx, ny, nz), h, w."""
    with open(path, "rb") as f:
        head = b""
        while not head.endswith(b"<>\n"):
            c = f.read(1)
            if not c:
                raise ValueError(f"{path}: no PPM header end")
            head += c
    meta = dict(line.split(": ", 1) for line in head.decode().splitlines() if ": " in line)
    h, w = int(meta["height"]), int(meta["width"])
    return np.memmap(path, np.float64, "r", offset=len(head), shape=(h, w, 6)), h, w


def _download(url: str, dst: Path) -> Path:
    import urllib.request

    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 24)
            if not b:
                break
            f.write(b)
    tmp.rename(dst)
    return dst


def frag_render(ppm, z: HttpZarr, r0, r1, c0, c1, offsets, sign: float, dev="cuda", tile: int = 256) -> np.ndarray:
    """(len(offsets), r1 - r0, c1 - c0) float32: the scan (level FRAG_LEVEL) along the per-pixel map's normals,
    trilinear on the GPU, 0 where the map has no point."""
    import torch
    import torch.nn.functional as F

    f = 2 ** FRAG_LEVEL
    out = np.zeros((len(offsets), r1 - r0, c1 - c0), np.float32)
    offs = torch.as_tensor(np.asarray(offsets, np.float64) * sign, device=dev)
    keys_all, tiles = set(), []
    for t0 in range(r0, r1, tile):
        for u0 in range(c0, c1, tile):
            t1, u1 = min(r1, t0 + tile), min(c1, u0 + tile)
            m = np.asarray(ppm[t0:t1, u0:u1])
            ok = np.isfinite(m).all(-1) & (np.abs(m[..., 3:]).sum(-1) > 0)
            if not ok.any():
                continue
            p, n = m[..., :3][ok], m[..., 3:][ok]
            ends = np.concatenate([p + n * float(min(offsets)) * sign, p + n * float(max(offsets)) * sign])
            q = (ends - (f - 1) / 2) / f                                    # xyz at this level
            lo = np.maximum(np.floor(q.min(0)).astype(int)[::-1] - 1, 0)    # zyx
            hi = np.minimum(np.floor(q.max(0)).astype(int)[::-1] + 3, z.shape)
            for kz in range(lo[0] // z.ch[0], (hi[0] - 1) // z.ch[0] + 1):
                for ky in range(lo[1] // z.ch[1], (hi[1] - 1) // z.ch[1] + 1):
                    for kx in range(lo[2] // z.ch[2], (hi[2] - 1) // z.ch[2] + 1):
                        keys_all.add((kz, ky, kx))
            tiles.append((t0, t1, u0, u1, ok, lo, hi))
    z.fetch(sorted(keys_all))
    for t0, t1, u0, u1, ok, lo, hi in tiles:
        m = torch.as_tensor(np.asarray(ppm[t0:t1, u0:u1]), device=dev)
        p, n = m[..., :3], m[..., 3:]
        pts = (p[None] + offs[:, None, None, None] * n[None] - (f - 1) / 2) / f        # xyz at this level
        blk = torch.as_tensor(z.box(lo.tolist(), hi.tolist()).astype(np.float32), device=dev)
        size = torch.tensor((hi - lo)[::-1].copy(), device=dev, dtype=torch.float64)    # xyz extents
        rel = (pts - torch.tensor(lo[::-1].copy(), device=dev, dtype=torch.float64)) / (size - 1).clamp_min(1) * 2 - 1
        g = rel.float().view(1, len(offsets), t1 - t0, u1 - u0, 3)
        v = F.grid_sample(blk[None, None], g, mode="bilinear", align_corners=True)[0, 0]
        v[:, ~torch.as_tensor(ok, device=dev)] = 0
        out[:, t0 - r0:t1 - r0, u0 - c0:u1 - c0] = v.cpu().numpy()
    return out


def _bins(n_in: int, n_out: int, i0: int, i1: int):
    """torch adaptive pooling's bins for outputs i0..i1-1: (start, end) in input index."""
    i = np.arange(i0, i1)
    return np.floor(i * n_in / n_out).astype(int), np.ceil((i + 1) * n_in / n_out).astype(int)


def thick_frag(part: dict, sign: float | None = None) -> dict:
    """Fragment 6's part, thick: FRAG_PAD more layers on each side of the official 65, each area-pooled to the item's
    9.596 um grid (uint16, the builder's bins). The check: the item builder on it at shift 0 against the item."""
    import zarr

    src = zarr.open(str(paths.data("test", "frag6", "surface-volume.zarr")), mode="r")
    at = dict(src.attrs)
    Hs, Ws = at["source_shape_yx"]
    Ho, Wo = at["output_shape_yx"]
    ry0, ry1, rx0, rx1 = render_box(part)
    cache = ROOT / "cache" / "frag6"
    ppm, h, w = _ppm(_download(f"{FRAG_SP}/result.ppm", cache / "result.ppm"))
    assert (h, w) == (Hs, Ws), f"result.ppm {h} x {w} != the item's source {Hs} x {Ws}"
    sign = sign if sign is not None else json.loads((ROOT / "records" / "probe_frag6.json").read_text())["sign"]
    z = HttpZarr(f"{FRAG_VOL}/{FRAG_LEVEL}", cache / f"scan{FRAG_LEVEL}")
    n = FRAG_LAYERS + 2 * FRAG_PAD
    offsets = np.arange(n) - FRAG_PAD - FRAG_LAYERS // 2                 # official layer l = i - PAD, offset l - 32
    rb, re_ = _bins(Hs, Ho, ry0, ry1)
    cb, ce = _bins(Ws, Wo, rx0, rx1)
    out = np.zeros((n, ry1 - ry0, rx1 - rx0), np.uint16)
    t0 = time.time()
    band = 64
    for o0 in range(ry0, ry1, band):
        o1 = min(ry1, o0 + band)
        s0, s1 = int(rb[o0 - ry0]), int(re_[o1 - 1 - ry0])
        vol = frag_render(ppm, z, s0, s1, int(cb[0]), int(ce[-1]), offsets, sign)
        ii = np.pad(vol.astype(np.float64).cumsum(1).cumsum(2), ((0, 0), (1, 0), (1, 0)))   # integral images
        ys0, ys1 = rb[o0 - ry0:o1 - ry0] - s0, re_[o0 - ry0:o1 - ry0] - s0
        xs0, xs1 = cb - cb[0], ce - cb[0]
        tot = (ii[:, ys1][:, :, xs1] - ii[:, ys0][:, :, xs1] - ii[:, ys1][:, :, xs0] + ii[:, ys0][:, :, xs0])
        area = ((ys1 - ys0)[:, None] * (xs1 - xs0)[None, :]).astype(np.float64)
        out[:, o0 - ry0:o1 - ry0] = np.clip(np.rint(tot / area), 0, 65535).astype(np.uint16)
        log(f"frag6 rows {o0}-{o1} of {ry0}-{ry1} ({time.time() - t0:.0f} s)")
    item = np.asarray(zarr.open_array(str(Path(part["dir"]) / "surface.zarr"), mode="r")[:, ry0:ry1, rx0:rx1])
    mine = frag_shifted(out, 0.0, at["intensity_window_uint16"])
    rec = {"part": part["id"], "kind": "frag", "source": "frag6", "box_yx": part["box_yx"],
           "render_box_on_part": [ry0, ry1, rx0, rx1], "planes": int(n), "plane_um": FRAG_UM,
           "official_planes": FRAG_LAYERS, "pad": FRAG_PAD, "scan_level": FRAG_LEVEL, "normal_sign": sign, "sub": 1,
           "seconds": round(time.time() - t0), "check": _check(mine, item, part["valid"][ry0:ry1, rx0:rx1])}
    p = thick_path(part["id"])
    p.parent.mkdir(parents=True, exist_ok=True)
    zz = zarr.open_array(str(p), mode="w", shape=out.shape, chunks=(n, 256, 256), dtype="uint16")
    zz[:] = out
    (p.parent / f"{part['id']}.json").write_text(json.dumps(rec, indent=1))
    log(f"thick {part['id']}: {out.shape} in {rec['seconds']} s; check "
        f"{ {k: v for k, v in rec['check'].items() if k != 'per_plane_exact'} }")
    return rec


def frag_shifted(thick: np.ndarray, shift_um, window) -> np.ndarray:
    """Fragment 6's 21 slices with the surface moved shift_um toward higher layers (as the scroll items): the item
    builder's layers (2..63) moved shift_um / 3.24, area means to 21 slices (its bins), its uint16 window to uint8."""
    planes = _interp_planes(thick, _pos(FRAG_PAD + FRAG_START + np.arange(FRAG_WANT), shift_um, FRAG_UM))
    zb, ze = _bins(FRAG_WANT, 21, 0, 21)
    sl = np.stack([planes[a_:b_].mean(0) for a_, b_ in zip(zb, ze)])
    lo, hi = window
    return np.clip(np.rint((sl - lo) / max(hi - lo, 1e-6) * 255.0), 0, 255).astype(np.uint8)


def probe_frag(size: int = 512) -> dict:
    """Our render against the official surface_volume layers (00, 16, 32, 48, 64) on a box at the canvas centre:
    the normal's sign and the agreement (correlation per layer; the official layers are uint16 as rendered)."""
    import tifffile

    cache = ROOT / "cache" / "frag6"
    ppm, h, w = _ppm(_download(f"{FRAG_SP}/result.ppm", cache / "result.ppm"))
    z = HttpZarr(f"{FRAG_VOL}/{FRAG_LEVEL}", cache / f"scan{FRAG_LEVEL}")
    cy, cx = h // 2, w // 2
    r0, r1, c0, c1 = cy - size // 2, cy + size // 2, cx - size // 2, cx + size // 2
    off = {l: tifffile.imread(_download(f"{FRAG_SP}/surface_volume/{l:02d}.tif", cache / "sv" / f"{l:02d}.tif"))
           [r0:r1, c0:c1].astype(np.float32) for l in (0, 16, 32, 48, 64)}
    res = {}
    for sign in (1.0, -1.0):
        mine = frag_render(ppm, z, r0, r1, c0, c1, [l - 32 for l in off], sign)
        cs = []
        for i, (l, o) in enumerate(off.items()):
            ok = (o > 0) & (mine[i] > 0)
            cs.append(round(float(np.corrcoef(mine[i][ok], o[ok])[0, 1]), 4) if ok.sum() > 100 else None)
        res[sign] = cs
    sign = max(res, key=lambda s_: np.nanmean([c for c in res[s_] if c is not None] or [-1]))
    rec = {"sign": sign, "corr_per_layer_0_16_32_48_64": {str(k): v for k, v in res.items()}, "box": [r0, r1, c0, c1]}
    (ROOT / "records").mkdir(parents=True, exist_ok=True)
    (ROOT / "records" / "probe_frag6.json").write_text(json.dumps(rec, indent=1))
    log(f"probe frag6: {rec}")
    return rec


def _check(mine: np.ndarray, item: np.ndarray, valid: np.ndarray) -> dict:
    """Ours against the item on its valid pixels: per plane the share of identical values and the mean difference."""
    if mine.shape != item.shape:
        return {"shape_mismatch": [list(mine.shape), list(item.shape)]}
    d = (mine.astype(np.int16) - item.astype(np.int16))[:, valid]
    per = [round(float((d[k] == 0).mean()), 3) for k in range(d.shape[0])]
    return {"exact_share": round(float((d == 0).mean()), 4), "within_2": round(float((np.abs(d) <= 2).mean()), 4),
            "mean_abs_diff": round(float(np.abs(d).mean()), 3), "signed_mean": round(float(d.mean()), 3),
            "per_plane_exact": per,
            "corr_centre": round(float(np.corrcoef(mine[mine.shape[0] // 2][valid].ravel(),
                                                   item[item.shape[0] // 2][valid].ravel())[0, 1]), 4)}


# Planes of the thick volumes per item plane: every depth reads the nearest thick plane, so no depth is blurred by
# interpolating between planes (depth 0 would be the only sharp one). The planes are 2.399 um (aligned), 9.362 / 4 um
# (survey), 7.91 / 4 um (Diamond) and 3.24 um (Fragment 6) apart: a depth lands within 1.2 / 1.2 / 1.0 / 1.6 um of its
# shift (render.json "shift_um_actual").
SUB = {"aligned": 1, "coarse": 4, "dls": 4, "frag": 1}
PLANE_UM = {"aligned": ALIGNED_UM, "coarse": COARSE_UM, "dls": 7.91, "frag": 3.24}


def actual_shift(kind: str, shift_um: float) -> float:
    step = PLANE_UM[kind] / SUB[kind]
    return float(np.rint(shift_um / step) * step)


def _interp_planes(vol: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """The nearest planes to fractional positions: pos (n,), or (n, h, w) per pixel."""
    idx = np.clip(np.rint(np.asarray(pos, np.float64)).astype(int), 0, vol.shape[0] - 1)
    if idx.ndim == 1:
        return vol[idx].astype(np.float32)
    return np.take_along_axis(vol, idx, 0).astype(np.float32)


def _pos(base: np.ndarray, shift_um, um: float) -> np.ndarray:
    """Plane positions moved by shift_um (a number, or an (h, w) map: one shift per pixel)."""
    if np.ndim(shift_um) == 0:
        return base + float(shift_um) / um
    return base[:, None, None] + np.asarray(shift_um, np.float64)[None] / um


def prepared(thick: np.ndarray, shift_um) -> np.ndarray:
    """An aligned item's 21 slices with the surface moved shift_um toward the scroll axis: the official preparer's
    rounded 4-plane means, over planes moved shift_um / 2.399 (fractional: linear between planes)."""
    planes = _interp_planes(thick, _pos(ALIGNED_PAD + PREP_START + np.arange(PREP_PLANES), shift_um, ALIGNED_UM))
    return np.rint(planes.reshape(PREP_PLANES // PREP_POOL, PREP_POOL, *planes.shape[1:]).mean(1)).astype(np.uint8)


def coarse_shifted(thick: np.ndarray, shift_um, n: int = 28) -> np.ndarray:
    """A survey item's 28 planes with the surface moved shift_um toward the scroll axis (thick: SUB planes per plane)."""
    s = SUB["coarse"]
    return np.rint(_interp_planes(thick, _pos((COARSE_PAD + np.arange(n)) * s, shift_um, COARSE_UM / s))
                   ).astype(np.uint8)


# ------------------------------------------------------------------------------------------------- the 17 depths
# The four approaches as in production (ink_detection_iteration config `references`): the model, its views (each read
# forward and depth-reversed) and its automatic-label thresholds (green = almost certain, orange = very likely, red =
# no ink), applied to the mean of its forward views.
MODELS = Path(os.environ.get("DS_MODELS", "/workspace/models"))
APPROACHES = {
    "A": {"file": "ink9um_all1-w256/A_ckpt_035000.pth", "views": ["base", "rot180"],
          "thr": {"green": 0.75, "orange": 0.6, "red": 0.28}},
    "B": {"file": "ink9um_all1-p128/ckpt_035000.pth", "views": ["base", "rot180"],
          "thr": {"green": 0.743, "orange": 0.6, "red": 0.307}},
    "C": {"file": "ink9um_all1-w256-pt1/C_pt1_avg_20k-30k.pth", "views": ["rot180", "flipy"],
          "thr": {"green": 0.765, "orange": 0.665, "red": 0.27}},
    "D": {"file": "ink9um_all1-r3d50/D_greedy_5k-20k-25k.pth", "views": ["base", "rs1.25_0.8", "rot180"],
          "arch": "r3d50", "thr": {"green": 0.75, "orange": 0.615, "red": 0.26}},
}
INFER = ITER_SRC / "ink_iter" / "ink9um_infer.py"                   # the fast engine (the official recipe's passes)
INFER_PY = ITER_SRC.parent / ".venv-official" / "bin" / "python"
OFFICIAL = "official"                                               # the sentinel's own render, as an 18th reading


def depth_name(shift_um: float) -> str:
    return f"s{shift_um:+06.1f}"                                    # s-118.4 ... s+000.0 ... s+118.4


def depth_dir(pid: str, name: str) -> Path:
    return ROOT / "depths" / pid / name


def maps_dir(pid: str, name: str) -> Path:
    return ROOT / "maps" / pid / name


def load_thick(pid: str) -> tuple[np.ndarray, dict]:
    import zarr

    rec = json.loads((thick_path(pid).parent / f"{pid}.json").read_text())
    if rec.get("sub", 1) != SUB[rec["kind"]]:
        raise RuntimeError(f"{pid}: thick volume with {rec.get('sub', 1)} planes per item plane, {SUB[rec['kind']]} "
                           "needed: rebuild it (thick --force)")
    return np.asarray(zarr.open_array(str(thick_path(pid)), mode="r")[:]), rec


def _frag_window() -> list[float]:
    import zarr

    return list(zarr.open(str(paths.data("test", "frag6", "surface-volume.zarr")), mode="r").attrs[
        "intensity_window_uint16"])


def item_volume(kind: str, thick: np.ndarray, shift_um, window=None, band: int = 256) -> np.ndarray:
    """The part in its item's format with the surface moved shift_um (a number, or an (h, w) map in um on the render
    box), row band by row band (per-pixel shifts gather every plane)."""
    fn = {"aligned": prepared, "coarse": coarse_shifted, "dls": dls_shifted,
          "frag": lambda t, s: frag_shifted(t, s, window)}[kind]
    out = []
    for y0 in range(0, thick.shape[1], band):
        s = shift_um if np.ndim(shift_um) == 0 else np.asarray(shift_um)[y0:y0 + band]
        out.append(fn(thick[:, y0:y0 + band], s))
    return np.concatenate(out, 1)


def _write_render(rd: Path, vol: np.ndarray, valid: np.ndarray, pitch_um: float, extra: dict) -> None:
    """ink9um_infer's render layout: surface.zarr, valid.png, render.json (the surface at the middle layer, as the
    sentinel's renders)."""
    import zarr
    from PIL import Image

    rd.mkdir(parents=True, exist_ok=True)
    z = zarr.open_array(str(rd / "surface.zarr"), mode="w", shape=vol.shape, chunks=(vol.shape[0], 256, 256),
                        dtype="uint8")
    z[:] = vol
    Image.fromarray(valid.astype(np.uint8) * 255).save(rd / "valid.png")
    (rd / "render.json").write_text(json.dumps({"surface_layer": int(vol.shape[0] // 2), "pitch_um": pitch_um,
                                                **extra}))


def read_valid(rd: Path) -> np.ndarray:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    return np.asarray(Image.open(rd / "valid.png")) > 0


MASKED_KINDS = ("aligned", "coarse")    # rendered from S3's masked scans: 0 = outside the scan's mask, not papyrus


def masked_zero(kind: str, thick: np.ndarray, band: int = 512) -> np.ndarray:
    """(h, w): pixels whose thick volume holds a masked-scan zero on some plane (the depths read nearly every plane),
    where the official render, made from the unmasked scan, has data. Only S3's masked scans have these zeros; the
    Diamond and Fragment 6 volumes come from unmasked scans, where a dark voxel may legitimately be 0."""
    out = np.zeros(thick.shape[1:], bool)
    if kind in MASKED_KINDS:
        for y0 in range(0, thick.shape[1], band):
            out[y0:y0 + band] = (thick[:, y0:y0 + band] == 0).any(0)
    return out


def depth_valid(part: dict, thick: np.ndarray, vol0: np.ndarray) -> tuple[np.ndarray, int]:
    """The pixels read at every depth: the part's own valid, where our depth-0 render has papyrus, without masked-scan
    zeros; and how many of the part's valid pixels the masked scan removed."""
    ry0, ry1, rx0, rx1 = render_box(part)
    base = part["valid"][ry0:ry1, rx0:rx1] & (vol0[vol0.shape[0] // 2] > 0)
    mz = masked_zero(part["kind"], thick)
    return base & ~mz, int((base & mz).sum())


def make_depths(part: dict) -> dict:
    """The part's 17 depth renders on its render box (valid: depth_valid, the same at every depth) and the sentinel's
    own render as it is (OFFICIAL, the whole part)."""
    import tifffile

    pid = part["id"]
    t0 = time.time()
    rd0 = depth_dir(pid, OFFICIAL)
    if not (rd0 / "render.json").exists():
        from PIL import Image

        rd0.mkdir(parents=True, exist_ok=True)
        if not (rd0 / "surface.zarr").exists():
            (rd0 / "surface.zarr").symlink_to(Path(part["dir"]) / "surface.zarr", target_is_directory=True)
        Image.fromarray((tifffile.imread(Path(part["dir"]) / "valid.tif") > 0).astype(np.uint8) * 255).save(
            rd0 / "valid.png")
        rec = json.loads((Path(part["dir"]) / "render.json").read_text())
        (rd0 / "render.json").write_text(json.dumps({"surface_layer": int(rec["surface_layer"]),
                                                     "pitch_um": part["pitch_um"], "official": part["dir"]}))
    names = [depth_name(s) for s in SHIFTS_UM]
    if all((depth_dir(pid, n) / "surface.zarr").exists() for n in names):
        return {"part": pid, "skipped": True}
    thick, trec = load_thick(pid)
    window = _frag_window() if part["kind"] == "frag" else None
    ry0, ry1, rx0, rx1 = render_box(part)
    vol0 = item_volume(part["kind"], thick, 0.0, window)
    valid, dropped = depth_valid(part, thick, vol0)
    far = ~context(valid)                                       # zeroed: never read, and it compresses away
    for s, n in zip(SHIFTS_UM, names):
        vol = vol0 if s == 0 else item_volume(part["kind"], thick, float(s), window)
        vol[:, far] = 0
        _write_render(depth_dir(pid, n), vol, valid, part["pitch_um"],
                      {"shift_um": float(s), "shift_um_actual": actual_shift(part["kind"], float(s)),
                       "render_box_on_part": [ry0, ry1, rx0, rx1], "thick": str(thick_path(pid))})
    rec = {"part": pid, "shape": list(vol0.shape), "valid_px": int(valid.sum()), "dropped_masked_scan": dropped,
           "scored_px": int(part["scored"].sum()),
           "scored_without_papyrus_here": int((part["scored"][ry0:ry1, rx0:rx1] & ~valid).sum()),
           "seconds": round(time.time() - t0)}
    log(f"depths {pid}: {rec}")
    return rec


def render_list(pids: list[str], names: list[str]) -> list[dict]:
    out = []
    for pid in pids:
        for n in names:
            rd = depth_dir(pid, n)
            out.append({"id": f"{pid}/{n}", "dir": str(rd), "out": str(maps_dir(pid, n)),
                        "surface_layer": int(json.loads((rd / "render.json").read_text())["surface_layer"])})
    return out


def infer(tag: str, renders: list[dict], approaches=tuple(APPROACHES), directions=("f", "r")) -> float:
    """ink9um_infer on the renders: every approach's views in the given directions, maps to <out>/<approach>.npz
    (maps already there are kept: a re-run resumes)."""
    import subprocess

    models = [{"id": a, "path": str(MODELS / APPROACHES[a]["file"]), "views": APPROACHES[a]["views"],
               "directions": list(directions), "stored": True,
               **({"arch": APPROACHES[a]["arch"]} if "arch" in APPROACHES[a] else {})} for a in approaches]
    jf = ROOT / "jobs" / f"{tag}.json"
    jf.parent.mkdir(parents=True, exist_ok=True)
    jf.write_text(json.dumps({"models": models, "renders": renders, "batch_size": 64, "compress": 1}, indent=1))
    t0 = time.time()
    subprocess.run([str(INFER_PY), str(INFER), str(jf)], check=True)
    log(f"infer {tag}: {len(renders)} renders x {len(models)} approaches in {time.time() - t0:.0f} s")
    return time.time() - t0


def compact(pid: str, names: list[str], approaches=tuple(APPROACHES)) -> None:
    """Depths other than 0 and the realized renders: each approach's maps reduced to the mean of its forward views
    ("f") and of its depth-reversed views ("r"), float16, in <approach>.mean.npz: the probability and decoy every
    reading uses. Depth 0 and the official render keep every view (the production reading)."""
    for n in names:
        if n in (depth_name(0.0), OFFICIAL):
            continue
        for a in approaches:
            f = maps_dir(pid, n) / f"{a}.npz"
            if not f.exists():
                continue
            views = APPROACHES[a]["views"]
            with np.load(f) as z:
                out = {d: np.mean([z[v + s].astype(np.float32) for v in views], 0).astype(np.float16)
                       for d, s in (("f", ""), ("r", "|r")) if all(v + s in z.files for v in views)}
            tmp = f.with_name(f"{a}.mean.part.npz")
            np.savez_compressed(tmp, **out)
            tmp.replace(f.with_name(f"{a}.mean.npz"))
            f.unlink()


def wait_thick(ps: list[dict], poll: int = 30) -> None:
    """Until every part's thick volume exists on the right plane grid (other jobs build them)."""
    def ready(p):
        j = thick_path(p["id"]).parent / f"{p['id']}.json"
        return j.exists() and json.loads(j.read_text()).get("sub", 1) == SUB[p["kind"]]

    while not all(ready(p) for p in ps):
        time.sleep(poll)


def full(ps: list[dict]) -> None:
    """Item by item (in the order given): wait for its thick volumes, make its depth renders, read them with the four
    approaches (17 depths + official, forward and reversed), compact the maps."""
    names = [depth_name(s) for s in SHIFTS_UM] + [OFFICIAL]
    order = list(dict.fromkeys(p["item"] for p in ps))
    for item in order:
        mine = [p for p in ps if p["item"] == item]
        wait_thick(mine)

        def read(pid, n):
            return all(any((maps_dir(pid, n) / f"{a}{e}.npz").exists() for e in ("", ".mean")) for a in APPROACHES)

        recs = [make_depths(p) for p in mine if not all(read(p["id"], n) for n in names)]
        (ROOT / "records").mkdir(parents=True, exist_ok=True)
        (ROOT / "records" / f"depths_{item}.json").write_text(json.dumps(recs, indent=1))
        todo = [r for r in render_list([p["id"] for p in mine], names) if not read(*r["id"].split("/"))]
        if todo:
            infer(f"full_{item}", todo)
        for p in mine:
            compact(p["id"], names)
            if item in TRANSIENT:
                import shutil

                for n in names[:-1]:
                    shutil.rmtree(depth_dir(p["id"], n) / "surface.zarr", ignore_errors=True)
        log(f"full {item}: done ({len(todo)} renders read)")


def main(argv: list[str] | None = None) -> int:
    import argparse

    a = argparse.ArgumentParser(prog="ink9um_train.depth_search")
    a.add_argument("step", choices=["items", "probe", "probe_frag", "thick", "depths", "infer", "full", "realize",
                                    "score"])
    a.add_argument("--parts", default=None, help="thick: comma-separated part ids (default all of the --kinds)")
    a.add_argument("--kinds", default="aligned,coarse")
    a.add_argument("--force", action="store_true", help="thick: rebuild parts already built")
    a.add_argument("--items", default=None, help="depths / infer / realize: comma-separated item ids (default all)")
    a.add_argument("--directions", default="f,r")
    a.add_argument("--approaches", default=",".join(APPROACHES), help="infer / realize / score: e.g. A or B,C,D")
    a.add_argument("--names", default=None, help="infer: depth renders (default the 17 and official), e.g. s+000.0")
    a.add_argument("--key", default=None)
    a.add_argument("--kind", default="aligned")
    a = a.parse_args(argv)
    if a.step in ("depths", "infer", "full", "realize"):
        ps = [p for p in parts_of(items()) if not a.items or p["item"] in a.items.split(",")]
        if a.parts:
            ps = [p for p in ps if p["id"] in a.parts.split(",")]
        if a.step == "depths":
            recs = [make_depths(p) for p in ps]
            (ROOT / "records").mkdir(parents=True, exist_ok=True)
            (ROOT / "records" / f"depths_{time.strftime('%H%M%S')}.json").write_text(json.dumps(recs, indent=1))
        elif a.step == "full":
            if a.items:                                      # the order given
                ps = sorted(ps, key=lambda p: a.items.split(",").index(p["item"]))
            full(ps)
        elif a.step == "infer":
            names = a.names.split(",") if a.names else [depth_name(s) for s in SHIFTS_UM] + [OFFICIAL]
            infer(f"depths_{time.strftime('%H%M%S')}", render_list([p["id"] for p in ps], names),
                  approaches=tuple(a.approaches.split(",")), directions=tuple(a.directions.split(",")))
        else:
            from ink9um_train import depth_score

            depth_score.realize(ps, approaches=tuple(a.approaches.split(",")))
        return 0
    if a.step == "score":
        from ink9um_train import depth_score

        depth_score.run(approaches=tuple(a.approaches.split(",")), item_ids=a.items.split(",") if a.items else None)
        return 0
    if a.step == "items":
        for p in parts_of(items()):
            print(json.dumps({k: p[k] for k in ("id", "item", "kind", "source", "box_yx", "pitch_um", "surface_layer")}
                             | {"scored_px": int(p["scored"].sum()), "ink_px": int(p["ink"].sum()),
                                "shape": list(p["scored"].shape)}), flush=True)
    elif a.step == "thick":
        ps = [p for p in parts_of(items()) if p["kind"] in a.kinds.split(",")]
        if a.parts:
            ps = [p for p in ps if p["id"] in a.parts.split(",")]
        recs = []
        for p in ps:
            if (thick_path(p["id"]).parent / f"{p['id']}.json").exists() and not a.force:
                recs.append(json.loads((thick_path(p["id"]).parent / f"{p['id']}.json").read_text()))
                continue
            try:
                recs.append({"aligned": thick_aligned, "coarse": thick_coarse, "dls": thick_dls,
                             "frag": thick_frag}[p["kind"]](p))
            except Exception as e:                                      # noqa: BLE001 — record it, build the rest
                import traceback

                traceback.print_exc()
                recs.append({"part": p["id"], "kind": p["kind"], "error": repr(e)})
                log(f"thick {p['id']}: FAILED {e!r}")
        (ROOT / "records").mkdir(parents=True, exist_ok=True)
        (ROOT / "records" / f"thick_{a.kinds.replace(',', '_')}.json").write_text(json.dumps(recs, indent=1))
    elif a.step == "probe_frag":
        probe_frag()
    elif a.step == "probe":
        keys = [a.key] if a.key else (list(ALIGNED) if a.kind == "aligned" else list(COARSE))
        res = [probe(a.kind, k) for k in keys]
        (ROOT / "records").mkdir(parents=True, exist_ok=True)
        (ROOT / "records" / f"probe_{a.kind}.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
