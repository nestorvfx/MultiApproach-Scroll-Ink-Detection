# Checkpoints

The model itself is one level up: `../A_ckpt_035000.pth` (191.7 MB). Here every other checkpoint kept from its
run, in the Hugging Face model repository; sha256 in `SHA256SUMS`. The weights-only files load like the model (`{model, config,
step}`); the complete checkpoint resumes the run with the trainer's `--resume`.

| File | Size | What |
|---|---|---|
| `ckpt_040000.pth` | 191.7 MB | step 40,000, weights only (inference) |
| `ckpt_040000_full.pth` | 383.3 MB | step 40,000: the complete checkpoint (model, optimiser, schedule, step), to resume the run |
| `greedy_avg_20k-30k-35k.pth` | 191.6 MB | weight average of the run's checkpoints 20k, 30k, 35k, weights only |
