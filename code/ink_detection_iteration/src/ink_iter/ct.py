"""The scan (CT) around the sheets: chunks of the public open-data zarr, fetched once into data/ct/<sample>/ in the
zarr's own layout, then sampled on the GPU.

The prize volumes are uint8, level 0, 128³ chunks, uncompressed; chunks outside the scan mask are not stored (HTTP
404) and read as zero — a fetched 404 is kept as a zero-size file so a complete fetch is distinguishable from a
partial one. Downloads go through s5cmd when it is installed (the stored chunks listed per z-slab, fetched as one
parallel batch, sizes checked); otherwise anonymous HTTPS threads. No credentials either way.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from ink_iter.log import log


def _s3_url(url: str) -> str | None:
    """s3://bucket/key for an S3 URL (s3://, or https virtual-hosted / path style); None for any other host."""
    import re

    if url.startswith("s3://"):
        return url.rstrip("/")
    m = re.match(r"https?://([^./]+)\.s3[.-]?[^/]*\.amazonaws\.com/(.+)", url) or \
        re.match(r"https?://s3[.-]?[^/]*\.amazonaws\.com/([^/]+)/(.+)", url)
    return f"s3://{m.group(1)}/{m.group(2).rstrip('/')}" if m else None


def _http(url: str, tries: int = 8) -> bytes:
    """GET with retries: throttling (429), server errors (5xx) and dropped connections back off and retry; any other
    HTTP status (404 = not stored) is raised at once."""
    import http.client

    for a in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500 or a == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, http.client.HTTPException):
            if a == tries - 1:
                raise
        time.sleep(min(30.0, 0.5 * 2 ** a))
    raise RuntimeError("unreachable")


class RemoteZarr:
    """One zarr v2 array level over HTTPS, mirrored chunk by chunk into a local folder."""

    def __init__(self, url: str, cache: Path):
        self.url = url.rstrip("/")
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        zf = self.cache / ".zarray"
        if not zf.exists():
            zf.write_bytes(_http(self.url + "/.zarray"))
        z = json.loads(zf.read_text())
        self.shape = tuple(int(v) for v in z["shape"])
        self.C = int(z["chunks"][0])
        if len(set(z["chunks"])) != 1 or np.dtype(z["dtype"]) != np.uint8:
            raise ValueError(f"{self.url}: expected cubic uint8 chunks, got {z['chunks']} {z['dtype']}")
        if z.get("order", "C") != "C" or z.get("filters") or (z.get("fill_value") or 0) != 0:
            raise ValueError(f"{self.url}: expected C order, no filters and fill value 0 (.zarray {z})")
        self.sep = z.get("dimension_separator", ".")
        self.compressor = z.get("compressor")
        self.nchunks = tuple((s + self.C - 1) // self.C for s in self.shape)

    def _key(self, c) -> str:
        return self.sep.join(str(int(v)) for v in c)

    def _path(self, c) -> Path:
        return self.cache.joinpath(*(str(int(v)) for v in c))

    def fetch(self, chunks: np.ndarray, threads: int = 48, what: str = "CT") -> dict:
        """Download the chunks [n, 3] not yet present. Returns counts and bytes. With s5cmd on the PATH and an S3
        volume, the chunks go as one listed, parallel s5cmd batch (_fetch_s5cmd); otherwise by HTTPS threads."""
        todo = [tuple(c) for c in chunks if not self._path(c).exists()]
        t0, got, absent, errors = time.time(), 0, 0, []
        if todo:
            log(f"{what}: {len(chunks)} chunks, {len(todo)} to fetch (<= {len(todo) * self.C ** 3 / 1e9:.1f} GB)")
        s3 = _s3_url(self.url)
        if todo and s3 and shutil.which("s5cmd"):
            got, absent = self._fetch_s5cmd(s3, todo)
            dt = time.time() - t0
            log(f"{what}: fetched {got / 1e9:.2f} GB ({absent} outside the scan mask) in {dt / 60:.1f} min (s5cmd)")
            return {"chunks": int(len(chunks)), "fetched": len(todo), "bytes": got, "absent": absent,
                    "seconds": round(dt, 1)}

        def one(c):
            dst = self._path(c)
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                b = _http(f"{self.url}/{self._key(c)}")
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    return c, -1
                b = b""                                         # outside the scan mask
            tmp = dst.with_suffix(".part")
            tmp.write_bytes(b)
            os.replace(tmp, dst)
            return c, len(b)

        with cf.ThreadPoolExecutor(threads) as ex:
            for i, (c, n) in enumerate(ex.map(one, todo), 1):
                if n < 0:
                    errors.append(c)
                elif n == 0:
                    absent += 1
                else:
                    got += n
                if i % 1000 == 0:
                    log(f"  {i}/{len(todo)} chunks, {got / 1e9:.2f} GB")
        if errors:
            raise RuntimeError(f"{what}: {len(errors)} chunks failed (first {errors[:3]}); rerun to retry")
        dt = time.time() - t0
        if todo:
            log(f"{what}: fetched {got / 1e9:.2f} GB ({absent} outside the scan mask) in {dt / 60:.1f} min")
        return {"chunks": int(len(chunks)), "fetched": len(todo), "bytes": got, "absent": absent, "seconds": round(dt, 1)}

    def _fetch_s5cmd(self, s3: str, todo: list[tuple]) -> tuple[int, int]:
        """The stored objects among `todo` are listed (one s5cmd ls per z-slab of chunks), fetched as one s5cmd batch
        and size-checked; chunks that are not stored (outside the scan mask) get their zero-size marker."""
        import subprocess
        import tempfile

        stored: dict[str, int] = {}
        for cz in sorted({c[0] for c in todo}):
            pat = f"{s3}/{cz}/*" if self.sep == "/" else f"{s3}/{cz}.*"
            r = subprocess.run(["s5cmd", "--no-sign-request", "--json", "ls", pat], capture_output=True, text=True)
            for line in r.stdout.splitlines():
                d = json.loads(line)
                if d.get("type") != "directory" and d.get("key", "").startswith(s3 + "/"):
                    stored[d["key"][len(s3) + 1:]] = int(d.get("size", 0))
        get = [c for c in todo if self._key(c) in stored]
        for c in get:
            self._path(c).parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("\n".join(f'cp "{s3}/{self._key(c)}" "{self._path(c).with_suffix(".part")}"' for c in get))
            cmds = f.name
        subprocess.run(["s5cmd", "--no-sign-request", "--numworkers", os.environ.get("S5CMD_WORKERS", "128"), "run", cmds], capture_output=True,
                       text=True)
        os.unlink(cmds)
        got, bad = 0, []
        for c in get:
            part = self._path(c).with_suffix(".part")
            if part.exists() and part.stat().st_size == stored[self._key(c)]:
                os.replace(part, self._path(c))
                got += stored[self._key(c)]
            else:
                bad.append(c)
        if bad:
            raise RuntimeError(f"{len(bad)} chunks missing or of the wrong size after s5cmd (first {bad[:3]}); "
                               f"rerun to retry")
        absent = 0
        for c in todo:
            if self._key(c) not in stored:
                p = self._path(c)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"")                              # outside the scan mask
                absent += 1
        return got, absent

    def read_chunk(self, c, out: np.ndarray) -> bool:
        """Decode chunk c into out (C³ uint8); False (out untouched) where it is absent or empty."""
        p = self._path(c)
        if not p.exists() or p.stat().st_size == 0:
            return False
        raw = p.read_bytes()
        if self.compressor is None:
            out[...] = np.frombuffer(raw, np.uint8).reshape(out.shape)
        else:
            import numcodecs

            codec = numcodecs.get_codec(self.compressor)
            out[...] = np.frombuffer(codec.decode(raw), np.uint8).reshape(out.shape)
        return True


class ChunkSampler:
    """Trilinear sampling on the GPU from a set of chunks held on the device."""

    def __init__(self, z: RemoteZarr, chunks: np.ndarray, device, threads: int = 16):
        import torch

        self.z, self.C = z, z.C
        self.dev = torch.device(device)
        n = len(chunks)
        host = np.zeros((max(n, 1), self.C, self.C, self.C), np.uint8)
        stored = np.zeros(n, bool)

        def one(i):
            stored[i] = z.read_chunk(tuple(chunks[i]), host[i])

        with cf.ThreadPoolExecutor(threads) as ex:
            list(ex.map(one, range(n)))
        self.vol = torch.from_numpy(host).to(self.dev)
        self.table = torch.full(z.nchunks, -1, dtype=torch.int32, device=self.dev)
        if n:
            idx = torch.as_tensor(chunks, dtype=torch.long, device=self.dev)
            slot = torch.arange(n, dtype=torch.int32, device=self.dev)
            slot[torch.as_tensor(~stored, device=self.dev)] = -1           # absent chunks read as zero
            self.table[idx[:, 0], idx[:, 1], idx[:, 2]] = slot
        self.shape = torch.as_tensor(z.shape, device=self.dev)
        self.stored = int(stored.sum())

    def sample(self, pts):
        """pts [..., 3] float voxel coordinates (z, y, x) -> float32 [...] trilinear values (0 outside)."""
        import torch

        base = torch.floor(pts)
        frac = (pts - base).float()
        base = base.long()
        out = torch.zeros(pts.shape[:-1], dtype=torch.float32, device=self.dev)
        C = self.C
        nz, ny, nx = self.table.shape
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    c = base + torch.tensor((dz, dy, dx), device=self.dev)
                    inb = ((c >= 0) & (c < self.shape)).all(-1)
                    ci = torch.div(c, C, rounding_mode="floor")
                    slot = self.table[ci[..., 0].clamp(0, nz - 1), ci[..., 1].clamp(0, ny - 1), ci[..., 2].clamp(0, nx - 1)]
                    ok = inb & (slot >= 0)
                    li = c - ci * C
                    v = self.vol[slot.clamp(min=0).long(), li[..., 0].clamp(0, C - 1), li[..., 1].clamp(0, C - 1),
                                 li[..., 2].clamp(0, C - 1)].float()
                    w = (frac[..., 0] if dz else 1 - frac[..., 0]) * (frac[..., 1] if dy else 1 - frac[..., 1]) \
                        * (frac[..., 2] if dx else 1 - frac[..., 2])
                    out += torch.where(ok, w * v, torch.zeros_like(v))
        return out
