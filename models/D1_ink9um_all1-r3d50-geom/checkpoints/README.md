# Checkpoints

The model itself is one level up: `../d1_avg_20k-25k.pth` (333.6 MB). Here every other checkpoint kept from its
run, in the Hugging Face model repository; sha256 in `SHA256SUMS`. The weights-only files load like the model (`{model, config,
step}`); the complete checkpoint resumes the run with the trainer's `--resume`.

| File | Size | What |
|---|---|---|
| `ckpt_005000.pth` | 333.6 MB | step 5,000, weights only (inference) |
| `ckpt_010000.pth` | 333.6 MB | step 10,000, weights only (inference) |
| `ckpt_015000.pth` | 333.6 MB | step 15,000, weights only (inference) |
| `ckpt_020000.pth` | 333.6 MB | step 20,000, weights only (inference) |
| `ckpt_025000.pth` | 333.6 MB | step 25,000, weights only (inference) |
| `ckpt_025000_full.pth` | 1,000.3 MB | step 25,000: the complete checkpoint (model, optimiser, schedule, step), to resume the run |
