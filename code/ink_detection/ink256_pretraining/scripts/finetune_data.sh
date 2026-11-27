#!/usr/bin/env bash
# A's fine-tuning data (ink9um_train layout all1) on this box: the prod1 archive from Hugging Face
# (INK9UM_DATA_REPO, ~92 GB), unpacked stream by stream into the all1 data folder (parts are fed to
# the decompressor one at a time and deleted, so the disk peak is the tree (~89 GB) plus one ~11 GB part; with the
# environment ~110 GB in all), then `ink256pt finetune-data` (A's all1 build,
# the w07 re-check replayed from A's record, the splits checked against A's). Resumable: unpacked streams are listed in
# $INK9UM_DATA/.restored_streams.
#
#   bash scripts/finetune_data.sh            # needs HF_TOKEN (read) in /workspace/.env
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$here/../ink9um_train/scripts/env_all1.sh"
mkdir -p "$INK9UM_DATA"
dl="${WORKSPACE:-/workspace}/prod_archive"
mkdir -p "$dl"
done_list="$INK9UM_DATA/.restored_streams"
touch "$done_list"

python - "$dl" "$INK9UM_DATA" "$done_list" <<'EOF'
import os, re, subprocess, sys, time
from huggingface_hub import HfApi, hf_hub_download

dl, data, done_list = sys.argv[1:4]
repo = os.environ["INK9UM_DATA_REPO"]
tok = os.environ.get("HF_TOKEN") or os.environ.get("HF_WRITE_TOKEN")
files = HfApi(token=tok).list_repo_files(repo, repo_type="dataset")
streams = {}
for f in files:
    m = re.match(r"(.+\.tar\.zst)\.part\d+$", f)
    if m:
        streams.setdefault(m.group(1), []).append(f)
done = set(open(done_list).read().split())
t0 = time.time()
for i, (s, parts) in enumerate(sorted(streams.items())):
    if s in done:
        continue
    # one part on disk at a time: each is fed into the decompressor and deleted before the next is fetched (the
    # labels stream is 4 x 10.7 GB; holding them all would need ~43 GB beside the unpacked tree)
    unpack = subprocess.Popen(f"zstd -dc | tar x -C '{data}'", shell=True, stdin=subprocess.PIPE)
    for name in sorted(parts):
        p = hf_hub_download(repo, name, repo_type="dataset", token=tok, local_dir=dl)
        with open(p, "rb") as fh:
            while chunk := fh.read(64 << 20):
                unpack.stdin.write(chunk)
        os.unlink(p)
    unpack.stdin.close()
    if unpack.wait() != 0:
        sys.exit(f"unpacking {s} failed")
    open(done_list, "a").write(s + "\n")
    print(f"[{i + 1}/{len(streams)}] {s} ({len(parts)} parts) {time.time() - t0:.0f} s", flush=True)
for f in ("splits.json", "manifest.json", "ink_9um_README.md"):
    if f in files and not os.path.exists(os.path.join(data, f)):
        p = hf_hub_download(repo, f, repo_type="dataset", token=tok, local_dir=dl)
        os.replace(p, os.path.join(data, f))
print("archive restored", flush=True)
EOF

ink256pt finetune-data
echo "FINETUNE_DATA_DONE"
