"""Gated production items: the native 7.91 um Diamond scans (53-54 keV) of the labelled PHerc Paris 4 and PHerc1667
surfaces, rendered here along each segment's official mesh on that volume, with the official ink_9um labels moved onto
them (PRODUCTION_DATA_PLAN.md §3.6). Real coarse scans of papyrus whose labels exist, from a second X-ray source.

Per segment (an official aligned case whose S3 segment has `mesh/<id>-on-<volume>-7.91um.tifxyz`; cases holding or
touching a held-out area are skipped — production.guarded_cases):
1. The mesh (S3, s5cmd). Canvas = the tifxyz grid / its scale; the node spacing must be ~1/scale voxels (one canvas px
   ~ one 7.91 um voxel) and the canvas / fine-grid extent ratio must match 7.91 / 9.596 per axis (2 %).
2. The crop: the case's supervision (level-2 grid of the fine render) mapped onto the canvas, plus 3 mm. The volume
   chunks that the crop's trilinear samples touch (both corners of every sample), fetched in parallel (HTTP, retried,
   sizes checked) into a local sparse zarr whose absent chunks read 0; more than 2 % absent chunks refuses the item.
3. Rendering: canvas pixel -> mesh point (bilinear on the node grid) and normal (cross product of the grid derivatives
   on nodes whose 3x3 neighbourhood is valid); LAYERS samples along the normal, one voxel apart (7.91 um), trilinear, on
   the GPU, in float. uint16 volumes are windowed to uint8 at the crop's 0.1 / 99.9 percentiles (the trainer normalises
   each patch by its median / MAD, so only a monotone, unsaturated mapping matters). The normal's sign is the one whose
   depth profile matches the fine render's on a probe at the supervision's centre; the model check confirms it
   (production.check_registration reverses the depth order when the reversed reading wins).
4. Labels: as for the coarse renders (production.register): the fine render's surface layer registered to the
   rendered one by the scale, the global phase-correlation shift (|shift| <= SLACK_PX, peak >= PEAK_MIN) and an affine
   field fitted to per-tile shifts (residual p90 <= REG_MAX_RESID); the binarised labels sampled through that map; the
   official label policy. The mesh canvases differ from the pitch ratio by up to ~1.3 % per axis, which a single shift
   cannot absorb over a whole surface.
5. Acceptance: the gates above (gate_ok), then production.check_registration (AUC_MIN, orientation margin). Refused
   items stay out of the training config; dls.json says why.
Items: gated/dls/<case>-dls791/ (surface-volume.zarr (LAYERS, h, w), labels at the centre layer, dls.json).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ink9um_train import labels, paths
from ink9um_train import production as P
from ink9um_train.sources import ALIGNED, OUTPUT_UM, S3_BUCKET

LAYERS = 31                 # as the 8.64 um coarse renders; the model reads the centre 17 (+-2 jitter)
PITCH_UM = 7.91
TILE = 512
MAX_ABSENT = 0.02           # absent (404) chunks among those the samples need: more refuses the item
PROFILE_CORR_MIN = 0.5      # the chosen sign's depth profile must correlate with the fine render's at least this much
ZARR_URL = {"PHercParis4": "https://dl.ash2txt.org/full-scrolls/Scroll1/PHercParis4.volpkg/volumes_zarr_standardized/"
                           "54keV_7.91um_Scroll1A.zarr/0",
            "PHerc1667": "https://dl.ash2txt.org/full-scrolls/Scroll4/PHerc1667.volpkg/volumes_zarr/"
                         "20231117161658.zarr/0"}
VOLUME_ID = {"PHercParis4": "20230205180739", "PHerc1667": "20231117161658"}


Refused = P.Refused          # a gate refused the item (recorded in dls.json; not an error of the build)


@dataclass(frozen=True)
class Dls:
    case: str             # official aligned case (labels, fine volume, physical key)
    obj: str
    segment: str          # S3 segment folder
    seg_id: str           # segment id (mesh file prefix)

    @property
    def name(self) -> str:
        return f"{self.case}-dls791"

    @property
    def representation(self) -> str:
        return f"dls_7p91_level0:{self.name}"

    @property
    def mesh(self) -> str:
        return f"{self.obj}/segments/{self.segment}/mesh/{self.seg_id}-on-{VOLUME_ID[self.obj]}-7.91um.tifxyz"


def candidates() -> list[Dls]:
    """Every official aligned Paris 4 / 1667 case (its S3 segment from the label attributes)."""
    from ink9um_train import data

    out = []
    for c in data.official_cases():
        if c["set"] != ALIGNED or not c["case"].startswith(("phercparis4", "pherc1667")):
            continue
        key = c["source"].split(".amazonaws.com/", 1)[-1].replace("index.html#", "")
        obj, _, segment = key.split("/")[:3]
        out.append(Dls(c["case"], obj, segment, segment.split("-")[0]))
    return out


def dls_dir(d: Dls) -> Path:
    return paths.data("gated", "dls", d.name)


# ------------------------------------------------------------------------------------------------- mesh
def mesh_exists(d: Dls) -> bool:
    r = subprocess.run(["s5cmd", "--no-sign-request", "ls", f"s3://{S3_BUCKET}/{d.mesh}/meta.json"],
                       capture_output=True, text=True)
    return r.returncode == 0 and "meta.json" in r.stdout


def load_mesh(d: Dls, cache: Path):
    import tifffile
    from scipy import ndimage

    P.s5_fetch(d.mesh, cache / "mesh")
    meta = json.loads((cache / "mesh" / "meta.json").read_text())
    X, Y, Z = (tifffile.imread(cache / "mesh" / f"{a}.tif").astype(np.float32) for a in "xyz")
    valid = (X >= 0) & (Y >= 0) & (Z >= 0) & np.isfinite(X) & np.isfinite(Y) & np.isfinite(Z)
    valid = ndimage.binary_erosion(valid, np.ones((3, 3), bool))      # central differences need both neighbours
    return X, Y, Z, valid, P.mesh_scale(meta)


def _node_normals(X, Y, Z, valid):
    """Node positions (zyx voxels), unit normals (cross product of the central row / column derivatives) and the
    derivatives."""
    Pn = np.stack([Z, Y, X], -1)
    du = np.zeros_like(Pn)
    dv = np.zeros_like(Pn)
    du[:, 1:-1] = (Pn[:, 2:] - Pn[:, :-2]) / 2
    dv[1:-1] = (Pn[2:] - Pn[:-2]) / 2
    n = np.cross(dv, du)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    n[~valid] = 0
    return Pn, n, du, dv


def _interp(grid: np.ndarray, rows: np.ndarray, cols: np.ndarray, dev):
    """Bilinear samples of a (gh, gw, C) node grid at fractional node coordinates (rows, cols) -> (len, C)."""
    import torch
    import torch.nn.functional as F

    gh, gw = grid.shape[:2]
    t = torch.from_numpy(np.ascontiguousarray(grid.transpose(2, 0, 1))).float().to(dev)[None]
    gy = torch.from_numpy(rows / max(gh - 1, 1) * 2 - 1).float().to(dev)
    gx = torch.from_numpy(cols / max(gw - 1, 1) * 2 - 1).float().to(dev)
    g = torch.stack([gx, gy], -1).view(1, -1, 1, 2)
    return F.grid_sample(t, g, mode="bilinear", align_corners=True)[0, :, :, 0].T


def _tile_points(Pn, n, nvalid, scale, y0, y1, x0, x1, sign, dev):
    """Sample points (LAYERS, th, tw, 3) zyx and validity (th, tw) for canvas rows y0:y1, cols x0:x1."""
    import torch

    yy, xx = np.meshgrid(np.arange(y0, y1), np.arange(x0, x1), indexing="ij")
    rows, cols = (yy.ravel() + 0.5) * scale[0] - 0.5, (xx.ravel() + 0.5) * scale[1] - 0.5
    pos = _interp(Pn, rows, cols, dev)
    nor = _interp(n, rows, cols, dev)
    ok = _interp(nvalid[..., None].astype(np.float32), rows, cols, dev)[:, 0] > 0.999
    nor = nor / nor.norm(dim=-1, keepdim=True).clamp_min(1e-6) * sign
    k = torch.arange(LAYERS, device=dev, dtype=torch.float32) - LAYERS // 2
    pts = pos[None] + k[:, None, None] * nor[None]
    th, tw = y1 - y0, x1 - x0
    return pts.view(LAYERS, th, tw, 3), ok.view(th, tw)


# ------------------------------------------------------------------------------------------------- volume chunks
def _zarray(obj: str, cache: Path) -> dict:
    """The remote .zarray, and a local copy for the sparse cache: same chunks / dtype / codec / separator, fill 0."""
    root = cache / "vol"
    remote = cache / "remote.zarray"
    if not remote.exists():
        root.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-s", "-f", "--retry", "5", "-o", str(remote), f"{ZARR_URL[obj]}/.zarray"], check=True)
    meta = json.loads(remote.read_text())
    if meta.get("zarr_format") != 2 or meta.get("order", "C") != "C" or len(meta["shape"]) != 3:
        raise Refused(f"{obj}: unexpected volume metadata {meta}")
    local = {**meta, "fill_value": 0, "dimension_separator": meta.get("dimension_separator", ".")}
    (root / ".zarray").write_text(json.dumps(local))
    return local


def _key(k, sep: str) -> str:
    return sep.join(map(str, k))


def decode_chunks(cache: Path, keys, meta: dict, workers: int = 64) -> dict:
    """Every fetched chunk decoded once, in parallel: {key: (cz, cy, cx) array}; absent chunks are left out (zero)."""
    import numcodecs

    if meta.get("filters"):
        raise Refused(f"volume filters {meta['filters']} are not supported")
    codec = numcodecs.get_codec(meta["compressor"]) if meta.get("compressor") else None
    dt, cz, sep = np.dtype(meta["dtype"]), tuple(meta["chunks"]), meta["dimension_separator"]

    def one(k):
        p = cache / "vol" / _key(k, sep)
        if not p.exists():
            return k, None
        raw = p.read_bytes()
        return k, np.frombuffer(codec.decode(raw) if codec else raw, dt).reshape(cz)

    with ThreadPoolExecutor(workers) as pool:
        return {k: a for k, a in pool.map(one, keys) if a is not None}


def block(chunks: dict, lo, hi, meta: dict) -> np.ndarray:
    """The volume box [lo, hi) (voxels, zyx) assembled from decoded chunks (zero where none)."""
    cz, dt = tuple(meta["chunks"]), np.dtype(meta["dtype"])
    out = np.zeros(tuple(h - l for l, h in zip(lo, hi)), dt)
    rng = [range(lo[i] // cz[i], (hi[i] - 1) // cz[i] + 1) for i in range(3)]
    for kz in rng[0]:
        for ky in rng[1]:
            for kx in rng[2]:
                a = chunks.get((kz, ky, kx))
                if a is None:
                    continue
                s = [max(lo[i], k * cz[i]) for i, k in enumerate((kz, ky, kx))]
                e = [min(hi[i], (k + 1) * cz[i]) for i, k in enumerate((kz, ky, kx))]
                out[s[0] - lo[0]:e[0] - lo[0], s[1] - lo[1]:e[1] - lo[1], s[2] - lo[2]:e[2] - lo[2]] = \
                    a[s[0] - kz * cz[0]:e[0] - kz * cz[0], s[1] - ky * cz[1]:e[1] - ky * cz[1],
                      s[2] - kx * cz[2]:e[2] - kx * cz[2]]
    return out


def fetch_chunks(obj: str, keys: set[tuple[int, int, int]], cache: Path, sep: str, workers: int = 32) -> dict:
    """The volume chunks (z, y, x) into cache/vol, in parallel, retried, length-checked; absent chunks (404) stay
    absent and are counted."""
    import urllib.error
    import urllib.request

    root = cache / "vol"
    todo = [k for k in keys if not (root / _key(k, sep)).exists()]

    def one(k):
        dst = root / _key(k, sep)
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"{ZARR_URL[obj]}/{_key(k, sep)}"
        for attempt in range(6):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    length = r.headers.get("Content-Length")
                    b = r.read()
                if length is not None and int(length) != len(b):
                    raise IOError(f"short read {len(b)} of {length}")
                tmp = dst.with_name(dst.name + ".part")
                tmp.write_bytes(b)
                tmp.rename(dst)
                return len(b)
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return -1
                time.sleep(2 ** attempt)
            except Exception:                                          # noqa: BLE001 — network: retry
                time.sleep(2 ** attempt)
        raise RuntimeError(f"chunk {url} failed")

    t0 = time.time()
    with ThreadPoolExecutor(workers) as pool:
        sizes = list(pool.map(one, todo))
    return {"chunks": len(keys), "fetched": len(todo), "absent": sum(s < 0 for s in sizes),
            "bytes": int(sum(s for s in sizes if s > 0)), "seconds": round(time.time() - t0)}


# ------------------------------------------------------------------------------------------------- build
def _refuse(d: Dls, why: str, **extra) -> dict:
    out = dls_dir(d)
    out.mkdir(parents=True, exist_ok=True)
    rec = {"item": d.name, "case": d.case, "representation": d.representation, "accepted": False,
           "build_refused": why, **extra}
    (out / "dls.json").write_text(json.dumps(rec, indent=1))
    P.log(f"{d.name}: REFUSED: {why}")
    return rec


def build_dls(d: Dls) -> dict:
    import torch
    import torch.nn.functional as F

    out = dls_dir(d)
    rec_path = out / "dls.json"
    if rec_path.exists():
        return json.loads(rec_path.read_text())
    if d.case in P.guarded_cases():
        return _refuse(d, "holds or touches a held-out area (same-papyrus guard)")
    if not mesh_exists(d):
        return _refuse(d, f"no 7.91 um mesh ({d.mesh})")
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cache = paths.data("cache", "dls", d.name)
    X, Y, Z, nvalid, scale = load_mesh(d, cache)
    Pn, n, du, dv = _node_normals(X, Y, Z, nvalid)
    step = (float(np.median(np.linalg.norm(dv[nvalid], axis=-1))) * scale[0],
            float(np.median(np.linalg.norm(du[nvalid], axis=-1))) * scale[1])
    if any(abs(s - 1) > 0.15 for s in step):
        return _refuse(d, f"a canvas px is {step} voxels, not ~1 (mesh scale {scale})")
    gh, gw = X.shape
    h, w = int(round(gh / scale[0])), int(round(gw / scale[1]))
    fd = P.fine_dir("aligned", d.case)
    fvol = P._open(fd / "surface-volume.zarr")
    H2, W2 = int(fvol.shape[1]), int(fvol.shape[2])
    k2 = (H2 / h, W2 / w)                                             # level-2 px per canvas px, per axis
    expect = PITCH_UM / OUTPUT_UM
    if any(abs(k / expect - 1) > 0.02 for k in k2):
        return _refuse(d, f"canvas / fine extent ratio {k2} differs from {expect:.4f} by > 2 %")
    sup2 = P._centre(fd / f"{d.case}_supervision_mask.zarr") > 0
    ys, xs = np.nonzero(sup2)
    margin = int(round(P.COARSE_MARGIN_MM * 1000 / PITCH_UM)) + P.SLACK_PX
    y0, y1 = max(0, int(ys.min() / k2[0]) - margin), min(h, int(ys.max() / k2[0]) + 1 + margin)
    x0, x1 = max(0, int(xs.min() / k2[1]) - margin), min(w, int(xs.max() / k2[1]) + 1 + margin)
    meta = _zarray(d.obj, cache)
    shape, cz, sep = tuple(meta["shape"]), tuple(meta["chunks"]), meta["dimension_separator"]
    nch = [-(-shape[i] // cz[i]) for i in range(3)]
    cz_t = torch.tensor(cz, device=dev)
    # pass 1: the chunks every trilinear sample needs (both corners), for both normal signs (the stack is symmetric)
    codes = []                                     # chunk keys as one int64 each (1-D unique on the GPU)
    mul = torch.tensor([(nch[1] + 2) * (nch[2] + 2), nch[2] + 2, 1], device=dev)
    top = torch.tensor(nch, device=dev) + 1        # out-of-volume keys clamp to -1 / nch and are dropped below
    for ty in range(y0, y1, TILE):
        for tx in range(x0, x1, TILE):
            pts, ok = _tile_points(Pn, n, nvalid, scale, ty, min(ty + TILE, y1), tx, min(tx + TILE, x1), 1.0, dev)
            p = pts[:, ok].reshape(-1, 3)
            if p.numel() == 0:
                continue
            f = torch.floor(p).long()
            c = torch.minimum((torch.cat([f // cz_t, (f + 1) // cz_t]) + 1).clamp_min(0), top)   # 0 .. nch+1
            codes.append(torch.unique((c * mul).sum(1)).cpu())   # a copy: the GPU result views its sort buffer
    u = torch.unique(torch.cat(codes)).numpy() if codes else np.zeros(0, np.int64)
    kz, rem = np.divmod(u, (nch[1] + 2) * (nch[2] + 2))
    ky, kx = np.divmod(rem, nch[2] + 2)
    keys = {(int(a) - 1, int(b) - 1, int(c) - 1) for a, b, c in zip(kz, ky, kx)}
    keys = {k for k in keys if all(0 <= k[i] < nch[i] for i in range(3))}
    st = fetch_chunks(d.obj, keys, cache, sep)
    P.log(f"{d.name}: {st['chunks']} chunks ({st['bytes'] / 1e9:.2f} GB fetched in {st['seconds']} s, "
          f"{st['absent']} absent)")
    if st["absent"] > MAX_ABSENT * max(1, st["fetched"]):
        return _refuse(d, f"{st['absent']} of {st['fetched']} chunks absent", chunks=st)
    t1 = time.time()
    chunks = decode_chunks(cache, keys, meta)
    times = {"mesh_keys_s": round(t1 - t0 - st["seconds"]), "fetch_s": st["seconds"],
             "decode_s": round(time.time() - t1)}

    def render(sign: float, ry0, ry1, rx0, rx1, window=None):
        """Tiles on the GPU; each tile's volume box is assembled on CPU threads ahead of the GPU (prefetch). With
        `window` (lo, hi), the samples are mapped to uint8 on the GPU; without it they stay float."""
        img = np.zeros((LAYERS, ry1 - ry0, rx1 - rx0), np.float32 if window is None else np.uint8)
        okm = np.zeros((ry1 - ry0, rx1 - rx0), bool)
        tiles, boxes = [], []
        for ty in range(ry0, ry1, TILE):
            for tx in range(rx0, rx1, TILE):
                ty1, tx1 = min(ty + TILE, ry1), min(tx + TILE, rx1)
                pts, ok = _tile_points(Pn, n, nvalid, scale, ty, ty1, tx, tx1, sign, dev)
                p = pts[:, ok].reshape(-1, 3)
                if p.numel() == 0:
                    continue
                lo = [max(0, int(v)) for v in torch.floor(p.min(0).values).tolist()]
                hi = [min(int(v) + 2, shape[i]) for i, v in enumerate(torch.floor(p.max(0).values).tolist())]
                tiles.append((ty, ty1, tx, tx1))
                boxes.append((lo, hi))
        with ThreadPoolExecutor(8) as pool:
            futs = {}
            for i, ((ty, ty1, tx, tx1), (lo, hi)) in enumerate(zip(tiles, boxes)):
                for j in range(i, min(i + 16, len(tiles))):          # keep 16 boxes assembling ahead
                    if j not in futs:
                        futs[j] = pool.submit(lambda b_: (lambda v: v if v.dtype == np.uint8 else v.astype(
                            np.float32))(block(chunks, b_[0], b_[1], meta)), boxes[j])
                tb = torch.from_numpy(futs.pop(i).result()).to(dev).float()   # uint16 converts on the CPU threads
                pts, ok = _tile_points(Pn, n, nvalid, scale, ty, ty1, tx, tx1, sign, dev)
                size = torch.tensor([hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]], device=dev).float()
                rel = (pts - torch.tensor(lo, device=dev).float()) / (size - 1).clamp_min(1) * 2 - 1
                grid = rel[..., [2, 1, 0]].view(1, LAYERS, ty1 - ty, tx1 - tx, 3)
                s = F.grid_sample(tb[None, None], grid, mode="bilinear", align_corners=True)[0, 0]
                if window is not None:
                    s = ((s - window[0]) * (255.0 / max(window[1] - window[0], 1e-6))).round().clamp(0, 255)
                    s = s.to(torch.uint8)
                s[:, ~ok] = 0
                img[:, ty - ry0:ty1 - ry0, tx - rx0:tx1 - rx0] = s.cpu().numpy()
                okm[ty - ry0:ty1 - ry0, tx - rx0:tx1 - rx0] = ok.cpu().numpy()
                del tb, s
        return img, okm

    # the normal's sign: the depth profile over a probe at the supervision's centre, against the fine render's
    cy, cx = int(np.median(ys) / k2[0]), int(np.median(xs) / k2[1])
    probe = (max(y0, cy - 512), min(y1, cy + 512), max(x0, cx - 512), min(x1, cx + 512))
    # the fine volume's box around the crop, read once (a chunk holds every layer: per-layer reads decode it 21x)
    fm = int(margin * max(k2)) + 8
    fy0, fy1 = max(0, int(ys.min()) - fm), min(H2, int(ys.max()) + 1 + fm)
    fx0, fx1 = max(0, int(xs.min()) - fm), min(W2, int(xs.max()) + 1 + fm)
    fblk = labels.read_box(fd / "surface-volume.zarr" / "0", ((0, int(fvol.shape[0])), (fy0, fy1), (fx0, fx1)))
    fsurf = np.zeros((H2, W2), np.float32)
    fsurf[fy0:fy1, fx0:fx1] = fblk[fblk.shape[0] // 2]
    msk = sup2[fy0:fy1, fx0:fx1]
    fprof = np.array([float(fblk[z][msk].mean()) for z in range(fblk.shape[0])])
    del fblk
    zs_f = (np.arange(len(fprof)) - len(fprof) // 2) * OUTPUT_UM
    corr, probes = {}, {}
    for sign in (1.0, -1.0):
        im, okp = render(sign, *probe)
        prof = np.array([float(im[z][okp].mean()) if okp.any() else 0.0 for z in range(LAYERS)])
        ours = np.interp(zs_f, (np.arange(LAYERS) - LAYERS // 2) * PITCH_UM, prof)
        corr[sign] = float(np.corrcoef(ours, fprof)[0, 1]) if ours.std() > 0 else 0.0
        probes[sign] = im[:, okp]
    sign = max(corr, key=corr.get)
    # the uint8 window: the probe's 0.1 / 99.9 percentiles (uint16 volumes), applied on the GPU while rendering
    if np.dtype(meta["dtype"]) == np.uint8:
        window = [0.0, 255.0]
    else:
        v = probes[sign].ravel()
        v = v[np.random.default_rng(0).integers(0, v.size, min(v.size, 4_000_000))]
        window = [round(float(x), 1) for x in np.percentile(v, [0.1, 99.9])]
    del probes
    times["probe_s"] = round(time.time() - t1) - times["decode_s"]
    t2 = time.time()
    img, okm = render(sign, y0, y1, x0, x1, window)
    chunks.clear()
    times["render_s"] = round(time.time() - t2)
    t2 = time.time()
    # registration (as build_coarse), then the binarised labels through the map, then the policy
    reg = P.register(fsurf, img[LAYERS // 2].astype(np.float32), okm, k2, (y0, x0))
    dy, dx = reg["global_shift_px"]
    peak = reg["phase_corr_peak"]
    gate = {"peak": peak >= P.PEAK_MIN, "shift": max(abs(dy), abs(dx)) <= P.SLACK_PX,
            "profile": corr[sign] >= PROFILE_CORR_MIN,
            "residual": (not reg["affine"]) or reg["residual_px_p90"] <= P.REG_MAX_RESID}
    crop = (y1 - y0, x1 - x0)
    ink_m = P.sample_affine(P._bin255(P._centre(fd / f"{d.case}_inklabels.zarr")), reg["A"], reg["b"], crop, (y0, x0))
    sup_m = P.sample_affine(sup2.astype(np.float32) * 255, reg["A"], reg["b"], crop, (y0, x0))
    times["register_s"] = round(time.time() - t2)
    t2 = time.time()
    ink, sup, stats = labels.official_policy(ink_m, sup_m)
    sup &= okm
    times["policy_s"] = round(time.time() - t2)
    t2 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    vpath = out / "surface-volume.zarr"
    if not vpath.exists():
        group, arr = labels.create_full_depth(vpath.with_name(vpath.name + ".partial"), tuple(img.shape))
        labels.write_direct(vpath.with_name(vpath.name + ".partial") / "0", img)
        group.attrs.update({"format": "ink9um-dls-render-v1", "mesh": f"s3://{S3_BUCKET}/{d.mesh}",
                            "volume": ZARR_URL[d.obj], "crop_yx": [y0, y1, x0, x1], "layers": LAYERS,
                            "layer_step_voxels": 1, "normal_sign": sign, "uint8_window": window, "layout": P.LAYOUT})
        labels._publish(vpath.with_name(vpath.name + ".partial"), vpath)
    P._write_labels(out, d.name, ink & sup, sup, {"layout": P.LAYOUT, "source_labels": f"official aligned {d.case}",
                                                  "registration": {k: v for k, v in reg.items() if k not in ("A", "b")},
                                                  "policy": stats}, LAYERS)
    times["write_s"] = round(time.time() - t2)
    px = (PITCH_UM / 1000) ** 2
    rec = {"item": d.name, "case": d.case, "representation": d.representation, "accepted": None,
           "gate": gate, "gate_ok": all(gate.values()), "phase_corr_peak": peak, "shift_px": [dy, dx],
           "registration": {k: v for k, v in reg.items() if k not in ("A", "b")}, "affine_A": reg["A"],
           "affine_b": reg["b"],
           "normal_sign": sign, "profile_corr": corr, "sign_margin": round(abs(corr[1.0] - corr[-1.0]), 3),
           "node_step_voxels": [round(s, 3) for s in step], "k2_yx": [round(k, 5) for k in k2],
           "crop_yx": [y0, y1, x0, x1], "shape": list(img.shape), "uint8_window": window,
           "supervised_mm2": round(float(sup.sum()) * px, 2), "ink_mm2": round(float((ink & sup).sum()) * px, 2),
           "chunks": st, "times": times, "seconds": round(time.time() - t0)}
    if not rec["gate_ok"]:
        rec["accepted"] = False
    rec_path.write_text(json.dumps(rec, indent=1))
    shutil.rmtree(cache, ignore_errors=True)
    P.log(f"{d.name}: {img.shape}, peak {peak}, shift {dy},{dx}, affine {reg['affine']} (tiles {reg['tiles']}, "
          f"residual p90 {reg.get('residual_px_p90')}), sign {sign} ({corr}), supervised "
          f"{rec['supervised_mm2']} mm2, gates {'passed' if rec['gate_ok'] else gate} ({rec['seconds']} s: {times})")
    return rec


def build_all() -> list[dict]:
    out = []
    for d in candidates():
        try:
            out.append(build_dls(d))
        except Refused as e:
            out.append(_refuse(d, str(e)))
    return out


def accepted() -> list[Dls]:
    """Items that passed the gates and the model check."""
    out = []
    for d in candidates():
        p = dls_dir(d) / "dls.json"
        if p.exists() and json.loads(p.read_text()).get("accepted") is True:
            out.append(d)
    return out


def batch_share(items: list[Dls]) -> float:
    """Expected Diamond patches per batch: each group's quota splits equally over its physical segments (the official
    keys), and a segment with a Diamond item splits its share between the fine and the Diamond representation."""
    from ink9um_train import config

    phys = {}
    for ds in config.official()["datasets"]:
        for seg in ds["segments"]:
            phys[seg] = (ds["sampling_scroll"], (ds.get("sampling_physical_segment_keys") or {}).get(seg, seg))
    n_phys = {g: len({k for gg, k in phys.values() if gg == g}) for g, _ in phys.values()}
    return sum(config.PROD_QUOTAS[phys[x.case][0]] / n_phys[phys[x.case][0]] / 2 for x in items)


TRAIN_AUC_MIN = 0.75          # a Diamond item trains only when its ink is clearly visible to the referee (see below)


def _rec(x: Dls) -> dict:
    return json.loads((dls_dir(x) / "dls.json").read_text())


def visible(x: Dls) -> bool:
    """Ink clearly visible in the render: model-check AUC (labels as stored) >= TRAIN_AUC_MIN. A Diamond item takes half
    of its fine surface's batch share, so a render whose labelled ink the referee (r1, which knows these surfaces from
    the fine scans) barely finds (0.65-0.75) would trade strong in-format supervision for ink the scan hardly shows,
    from a 53 keV source unlike the prize scans (PRODUCTION_DATA_PLAN.md §3.6)."""
    return (_rec(x).get("model_check") or {}).get("auc_final", 0) >= TRAIN_AUC_MIN


def in_training() -> tuple[list[Dls], list[Dls]]:
    """The accepted items that train, and those left out: below TRAIN_AUC_MIN (visibility), then by the batch-share cap
    (config.PROD_DLS_MAX_SHARE: while over it, the item with the least supervised area leaves)."""
    from ink9um_train import config

    if paths.layout() == "all1":                     # the refit: every render but the sentinel's (production_all)
        from ink9um_train import production_all

        return production_all.dls_in_training()
    cap = config.PROD_DLS_MAX_SHARE * sum(config.PROD_QUOTAS.values())
    keep = [x for x in accepted() if visible(x)]
    out = [x for x in accepted() if not visible(x)]
    area = {x.name: _rec(x).get("supervised_mm2", 0) for x in keep}
    while keep and batch_share(keep) > cap + 1e-9:
        drop = min(keep, key=lambda x: area[x.name])
        keep.remove(drop)
        out.append(drop)
    return keep, out
