"""Patch storage: one zarr v2 group per sheet, one index line per sheet, a state file per volume.

<out>/<volume>/patches/<site>_w<sheet>.zarr/
    image    uint8 (21, H, W), chunks (21, 128, 128), blosc zstd 3: the rendered layers (0 outside the sheet)
    valid    uint8 (H, W), chunks (128, 128): 1 where the sheet is
    origins  int32 (n, 2), one chunk: top-left corners (stride 32) of the 256 x 256 crops with >= 98 % valid pixels
    .zattrs  the patch's metadata (volume, scan, pitch, site, sheet index, place in the scroll, fit statistics)
<out>/<volume>/index.jsonl    one line per patch (its metadata + path + n_origins)
<out>/<volume>/state.json     sites done (with their statistics) and the accepted area so far

The zarr v2 files are written and read here directly (numcodecs only), so neither the zarr-python version on a box nor
its API changes matter; any zarr v2 reader opens them.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np

CHUNK = 128


def _codec():
    import numcodecs

    return numcodecs.Blosc(cname="zstd", clevel=3, shuffle=numcodecs.Blosc.NOSHUFFLE)


def _write_array(d: Path, a: np.ndarray, chunks: tuple, compress: bool = True) -> None:
    d.mkdir(parents=True, exist_ok=True)
    codec = _codec() if compress else None
    meta = {"zarr_format": 2, "shape": list(a.shape), "chunks": list(chunks), "dtype": a.dtype.str,
            "compressor": codec.get_config() if codec else None, "fill_value": 0, "order": "C", "filters": None,
            "dimension_separator": "."}
    (d / ".zarray").write_text(json.dumps(meta), encoding="utf-8")
    grid = [range(0, s, c) for s, c in zip(a.shape, chunks)]
    for idx in np.ndindex(*[len(g) for g in grid]):
        lo = [g[i] for g, i in zip(grid, idx)]
        block = a[tuple(slice(l, l + c) for l, c in zip(lo, chunks))]
        if block.shape != tuple(chunks):                       # edge chunks are stored full size, zero padded
            full = np.zeros(chunks, a.dtype)
            full[tuple(slice(0, s) for s in block.shape)] = block
            block = full
        buf = np.ascontiguousarray(block).tobytes()
        (d / ".".join(str(i) for i in idx)).write_bytes(codec.encode(buf) if codec else buf)


def write_patch(path: Path, image: np.ndarray, valid: np.ndarray, origins: np.ndarray, meta: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    (tmp / ".zgroup").write_text(json.dumps({"zarr_format": 2}), encoding="utf-8")
    (tmp / ".zattrs").write_text(json.dumps(meta), encoding="utf-8")
    L = image.shape[0]
    _write_array(tmp / "image", np.ascontiguousarray(image, np.uint8), (L, CHUNK, CHUNK))
    _write_array(tmp / "valid", np.ascontiguousarray(valid, np.uint8), (CHUNK, CHUNK))
    o = np.ascontiguousarray(origins, np.int32).reshape(-1, 2)
    _write_array(tmp / "origins", o, (max(1, o.shape[0]), 2), compress=False)
    if path.exists():
        shutil.rmtree(path)
    os.replace(tmp, path)


class LocalArray:
    """Box reads from a zarr v2 array this module wrote (or any v2 array with '.' separators)."""

    def __init__(self, d: Path):
        import numcodecs

        self.d = Path(d)
        m = json.loads((self.d / ".zarray").read_text(encoding="utf-8"))
        self.shape = tuple(m["shape"])
        self.chunks = tuple(m["chunks"])
        self.dtype = np.dtype(m["dtype"])
        self.codec = numcodecs.get_codec(m["compressor"]) if m["compressor"] else None
        self.sep = m.get("dimension_separator", ".")

    def _chunk(self, idx):
        p = self.d / self.sep.join(str(i) for i in idx)
        if not p.exists():
            return np.zeros(self.chunks, self.dtype)
        b = p.read_bytes()
        if self.codec is not None:
            b = self.codec.decode(b)
        return np.frombuffer(b, self.dtype).reshape(self.chunks)

    def read(self, lo, hi) -> np.ndarray:
        out = np.zeros([h - l for l, h in zip(lo, hi)], self.dtype)
        rng = [range(l // c, (h - 1) // c + 1) for l, h, c in zip(lo, hi, self.chunks)]
        for idx in np.ndindex(*[len(r) for r in rng]):
            k = [r[i] for r, i in zip(rng, idx)]
            s0 = [ki * c for ki, c in zip(k, self.chunks)]
            a = self._chunk(k)
            g0 = [max(l, s) for l, s in zip(lo, s0)]
            g1 = [min(h, s + c) for h, s, c in zip(hi, s0, self.chunks)]
            out[tuple(slice(a_ - l, b_ - l) for a_, b_, l in zip(g0, g1, lo))] = \
                a[tuple(slice(a_ - s, b_ - s) for a_, b_, s in zip(g0, g1, s0))]
        return out

    def all(self) -> np.ndarray:
        return self.read([0] * len(self.shape), list(self.shape))


def append_index(vol_dir: Path, line: dict) -> None:
    with open(vol_dir / "index.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")


def read_index(vol_dir: Path) -> list[dict]:
    p = vol_dir / "index.jsonl"
    if not p.exists():
        return []
    rows = {}
    for ln in p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            d = json.loads(ln)
            rows[d["path"]] = d                       # a re-extracted patch replaces its earlier line
    return list(rows.values())


def load_state(vol_dir: Path) -> dict:
    p = vol_dir / "state.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"sites": {}, "accepted_area_cm2": 0.0, "patches": 0}


def save_state(vol_dir: Path, state: dict) -> None:
    tmp = vol_dir / "state.json.tmp"
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    os.replace(tmp, vol_dir / "state.json")
