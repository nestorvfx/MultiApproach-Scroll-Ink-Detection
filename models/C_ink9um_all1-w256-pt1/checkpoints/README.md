# Checkpoints

The model itself is one level up: `../C_pt1_avg_20k-30k.pth` (191.6 MB). Here every other checkpoint kept from its
run, in the Hugging Face model repository; sha256 in `SHA256SUMS`. The weights-only files load like the model (`{model, config,
step}`); the complete checkpoint resumes the run with the trainer's `--resume`.

| File | Size | What |
|---|---|---|
| `ckpt_005000.pth` | 191.7 MB | step 5,000, weights only (inference) |
| `ckpt_010000.pth` | 191.7 MB | step 10,000, weights only (inference) |
| `ckpt_015000.pth` | 191.7 MB | step 15,000, weights only (inference) |
| `ckpt_020000.pth` | 191.7 MB | step 20,000, weights only (inference) |
| `ckpt_025000.pth` | 191.7 MB | step 25,000, weights only (inference) |
| `ckpt_030000.pth` | 191.7 MB | step 30,000, weights only (inference) |
| `ckpt_030000_full.pth` | 383.3 MB | step 30,000: the complete checkpoint (model, optimiser, schedule, step), to resume the run |
| `cooldown_033000.pth` | 191.7 MB | the run resumed and its learning rate cooled to 0 at step 33,000, weights only |
