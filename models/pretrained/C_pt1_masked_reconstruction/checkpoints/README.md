# Checkpoints

The export C starts from is one level up: `../export.pth` (191.7 MB). Here the pretraining's other states, in
the Hugging Face model repository; sha256 in `SHA256SUMS`. `step_*.pth` hold the reconstruction network (`{model, step, config,
format}`; `ink256pt export` turns one into an ink checkpoint); `latest_full.pth` is the complete state: as
`$PT_RUNS/pt1/latest.pth`, `ink256pt pretrain --run pt1` resumes it.

| File | Size | What |
|---|---|---|
| `latest_full.pth` | 574.9 MB | the pretraining's last complete state (step 21,890), to resume it |
| `step_005000.pth` | 191.7 MB | step 5,000 of the pretraining (the reconstruction network), weights |
| `step_010000.pth` | 191.7 MB | step 10,000 of the pretraining (the reconstruction network), weights |
| `step_015000.pth` | 191.7 MB | step 15,000 of the pretraining (the reconstruction network), weights |
| `step_020000.pth` | 191.7 MB | step 20,000 of the pretraining (the reconstruction network), weights |
| `step_021890.pth` | 191.7 MB | step 21,890 of the pretraining (the reconstruction network), weights |
