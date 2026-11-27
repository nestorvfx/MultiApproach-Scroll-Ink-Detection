#!/usr/bin/env python3
"""Move the iteration images and your drawings between this computer and the GPU machine, over ssh.
Python 3.8+ standard library only; needs ssh here and tar + md5sum on the machine.

    python scripts/sync.py pull <user@host> <port> <SCROLL> [ssh key]
        The machine's iterations/<sample>/ (latest/, history/, experiments/, drawing_backups/, state.json) ->
        iterations/<sample>/ here. Only content that is not here yet is downloaded: each iteration's history comes
        once, files that did not change (the CT views) are not downloaded again, and a history file that is also in
        latest/ is downloaded once and copied. latest/ then matches the machine; the other folders here only grow.
        Folders named _* (the models' whole-sheet outputs, e.g. history/iter_NN/_sheets/) stay on the machine.
        A drawing here that changed since the last push or pull (not sent yet) is kept as
        <short>__draw.local-<time>.png before it is replaced.
    python scripts/sync.py push <user@host> <port> <SCROLL> [ssh key]
        Your drawings here (iterations/<sample>/latest/training/*/*__draw.png) -> the machine.

With --archive: iterations/archive/<sample>/ on both sides; a custom sample (iterations/Custom/<sample>/ here) likewise.
The ssh key defaults to ~/.ssh/vast_ed25519. The machine's copy is in $REMOTE_ROOT
(default /workspace/vesuvius/ink_detection_iteration).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
REMOTE_ROOT = os.environ.get("REMOTE_ROOT", "/workspace/vesuvius/ink_detection_iteration")
MARK = ".synced"                                   # latest/.synced: touched after every pull and push
DRAW = "__draw.png"


def _ssh(a: argparse.Namespace, command: str) -> list[str]:
    return ["ssh", "-i", str(Path(a.key).expanduser()), "-p", str(a.port), "-o", "StrictHostKeyChecking=accept-new",
            "-o", "LogLevel=ERROR", a.target, command]


def _md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _remote_files(a: argparse.Namespace, remote: str) -> dict[str, str]:
    """{path under iterations/<sample>: md5} of the machine's latest/, history/, experiments/, drawing_backups/ and
    state.json, without the folders named _* (the whole-sheet model outputs, kept on the machine)."""
    cmd = (f"cd '{remote}' && test -f state.json && "
           "{ find latest history experiments drawing_backups state.json -type d -name '_*' -prune -o -type f "
           "! -name '*.log' -print0"
           " 2>/dev/null"
           " | xargs -0 -r md5sum; }")
    r = subprocess.run(_ssh(a, cmd), capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        sys.exit(f"cannot list {a.target}:{remote} (not initialised?): {r.stderr.strip()[-400:]}")
    out = {}
    for line in r.stdout.splitlines():
        h, p = line.split("  ", 1)
        out[p] = h
    return out


def _local_files(local: Path) -> dict[str, str]:
    out = {}
    for top in ("latest", "history", "experiments", "drawing_backups"):
        for p in (local / top).rglob("*") if (local / top).exists() else ():
            if p.is_file() and p.name != MARK:
                out[p.relative_to(local).as_posix()] = _md5(p)
    if (local / "state.json").exists():
        out["state.json"] = _md5(local / "state.json")
    return out


def _download(a: argparse.Namespace, remote: str, names: list[str], into: Path) -> None:
    """The machine's iterations/<sample>/<name> for every name, into `into`, as one tar stream."""
    proc = subprocess.Popen(_ssh(a, f"cd '{remote}' && tar cf - --null -T -"), stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE)
    listing = b"".join(n.encode() + b"\0" for n in names)

    def feed() -> None:
        proc.stdin.write(listing)
        proc.stdin.close()

    threading.Thread(target=feed, daemon=True).start()
    wanted = set(names)
    safe = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
    with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
        for m in tf:
            if m.isfile() and m.name in wanted:
                tf.extract(m, into, **safe)
    while proc.stdout.read(1 << 16):               # the archive's end padding: ssh exits only once it is read
        pass
    if proc.wait() != 0:
        sys.exit(f"download from {a.target} failed (exit {proc.returncode})")


def pull(a: argparse.Namespace, sample: str, local: Path) -> None:
    remote = f"{REMOTE_ROOT}/iterations/{sample}"
    there = _remote_files(a, remote)
    here = _local_files(local)
    have: dict[str, str] = {}                      # content here -> one file holding it
    for p, h in here.items():
        have.setdefault(h, p)
    need = sorted(p for p, h in there.items() if here.get(p) != h)
    first: dict[str, str] = {}                     # content not here -> the one file downloaded for it
    for p in need:
        if there[p] not in have:
            first.setdefault(there[p], p)
    local.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".sync-", dir=local))
    try:
        if first:
            _download(a, remote, sorted(first.values()), stage)
        for p in need:                             # the rest: copies of content downloaded now or already here
            src = stage / first[there[p]] if there[p] in first else local / have[there[p]]
            if src != stage / p:
                (stage / p).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, stage / p)
        mark = local / "latest" / MARK
        stamp = time.strftime("%Y%m%d_%H%M%S")
        for p in need:
            cur = local / p
            if p.startswith("latest/") and p.endswith(DRAW) and cur.exists() and (
                    not mark.exists() or cur.stat().st_mtime > mark.stat().st_mtime):
                kept = cur.with_name(cur.name[: -len(DRAW)] + f"__draw.local-{stamp}.png")
                shutil.copy2(cur, kept)
                print(f"your drawing had changed here since the last sync: kept as {kept.relative_to(local)}")
        for p in need:
            (local / p).parent.mkdir(parents=True, exist_ok=True)
            os.replace(stage / p, local / p)
            if p.endswith(DRAW):
                os.utime(local / p)                # as of this pull (the mark below is newer)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    removed = 0                                    # latest/ matches the machine; drawings and kept copies stay
    composed = any(p.startswith("latest/") and p.endswith("__prediction.png") for p in there)
    if not composed and (local / "latest").exists():   # the machine has not composed an iteration (a fresh `init`)
        print("the machine's latest/ holds no iteration yet: nothing is removed here")
    for q in sorted((local / "latest").rglob("*"), reverse=True) if composed and (local / "latest").exists() else ():
        if q.is_file() and q.relative_to(local).as_posix() not in there and not (
                q.name.endswith(DRAW) or "__draw.local-" in q.name or q.name == MARK):
            q.unlink()
            removed += 1
        elif q.is_dir() and not any(q.iterdir()):
            q.rmdir()
    (local / "latest").mkdir(parents=True, exist_ok=True)
    (local / "latest" / MARK).touch()
    if need or removed:                            # Windows dates a folder by its direct entries only: every folder
        top, done = HERE / "iterations", set()     # above what arrived gets this pull's time, up to iterations/
        for d in {(local / p).parent for p in need} | {local / "latest"}:
            while d != top and top in d.parents and d not in done:
                done.add(d)
                if d.is_dir():
                    os.utime(d)
                d = d.parent
    mb = sum((local / p).stat().st_size for p in first.values()) / 2**20
    print(f"pulled -> {local}: {len(first)} files downloaded ({mb:.1f} MB), {len(need) - len(first)} copied from "
          f"content already here, {len(there) - len(need)} unchanged"
          + (f", {removed} files of an earlier iteration removed from latest/" if removed else ""))


def push(a: argparse.Namespace, sample: str, local: Path) -> None:
    remote = f"{REMOTE_ROOT}/iterations/{sample}"
    files = sorted((local / "latest" / "training").glob(f"*/*{DRAW}"))
    if not files:
        sys.exit(f"no drawings under {local / 'latest' / 'training'}")
    proc = subprocess.Popen(_ssh(a, f"tar xf - --no-same-owner -C '{remote}'"), stdin=subprocess.PIPE)
    with tarfile.open(fileobj=proc.stdin, mode="w|") as tf:
        for f in files:
            tf.add(f, arcname=f.relative_to(local).as_posix())
    proc.stdin.close()
    if proc.wait() != 0:
        sys.exit(f"push to {a.target} failed (exit {proc.returncode})")
    (local / "latest" / MARK).touch()
    print(f"pushed {len(files)} drawing(s) -> {a.target}:{remote}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("pull", "push"))
    ap.add_argument("target", help="user@host")
    ap.add_argument("port", type=int)
    ap.add_argument("scroll", help="scroll id (1218) or sample name (PHerc1218)")
    ap.add_argument("key", nargs="?", default="~/.ssh/vast_ed25519", help="ssh key (default ~/.ssh/vast_ed25519)")
    ap.add_argument("--archive", action="store_true", help="the scroll in iterations/archive/ (both sides)")
    a = ap.parse_args()
    sample = a.scroll if a.scroll.startswith("PHerc") else f"PHerc{a.scroll}"
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", sample):
        sys.exit(f"not a scroll id: {a.scroll}")
    rel = f"archive/{sample}" if a.archive else sample
    if not a.archive and not (HERE / "iterations" / sample).exists() and (HERE / "iterations" / "Custom" / sample).is_dir():
        rel = f"Custom/{sample}"                   # a custom sample (paths.iterations), at the same place on both sides
    (pull if a.mode == "pull" else push)(a, rel, HERE / "iterations" / rel)


if __name__ == "__main__":
    main()
