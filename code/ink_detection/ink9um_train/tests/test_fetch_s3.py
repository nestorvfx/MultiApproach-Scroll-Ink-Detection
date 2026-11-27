"""The s5cmd download: exactly the listed objects, size-checked, present files skipped (a fake s5cmd on PATH)."""
import json
import os
import sys

import pytest

from ink9um_train.data import fetch_s3

OBJECTS = {"zarr.json": 30, "0/zarr.json": 20, "0/c/0/0": 500}

FAKE = r'''#!{python}
import json, os, sys
args = sys.argv[1:]
objects, short = json.loads(os.environ["FAKE_OBJECTS"]), os.environ.get("FAKE_SHORT", "")
if "ls" in args:
    src = args[-1].rstrip("*")
    for k, n in objects.items():
        print(json.dumps({{"key": src + k, "type": "file", "size": n}}))
elif "run" in args:
    with open(os.environ["FAKE_LOG"], "a") as log:
        for line in open(args[-1]):
            _, s, d = line.split()
            s, d = s.strip('"'), d.strip('"')
            key = max((k for k in objects if s.endswith("/" + k)), key=len)
            log.write(key + "\n")
            open(d, "wb").write(b"x" * (objects[key] - (1 if key == short else 0)))
'''


@pytest.fixture
def fake_s5cmd(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "s5cmd"
    exe.write_text(FAKE.format(python=sys.executable))
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_OBJECTS", json.dumps(OBJECTS))
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "fetched.log"))
    return tmp_path


@pytest.mark.skipif(sys.platform == "win32", reason="the fake s5cmd is a script with a shebang")
def test_fetch_s3_downloads_the_listing_and_skips_present_files(fake_s5cmd):
    dst = fake_s5cmd / "out" / "inklabels.zarr"
    first = fetch_s3("some/labels/inklabels.zarr", dst)
    assert first["objects"] == 3 and first["fetched"] == 3 and first["bytes"] == 550
    assert all((dst / k).stat().st_size == n for k, n in OBJECTS.items())
    again = fetch_s3("some/labels/inklabels.zarr/", dst)
    assert again["fetched"] == 0
    assert len((fake_s5cmd / "fetched.log").read_text().split()) == 3


@pytest.mark.skipif(sys.platform == "win32", reason="the fake s5cmd is a script with a shebang")
def test_fetch_s3_refuses_a_short_file(fake_s5cmd, monkeypatch):
    monkeypatch.setenv("FAKE_SHORT", "0/c/0/0")
    with pytest.raises(RuntimeError, match="1 of 3 objects missing or short"):
        fetch_s3("some/labels/inklabels.zarr", fake_s5cmd / "out" / "inklabels.zarr")
