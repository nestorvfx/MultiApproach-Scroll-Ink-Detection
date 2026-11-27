# C's pretraining: masked reconstruction on 41 scan volumes (`pt1`)

The network C starts from: A's network (`vesuvius_unet_3d_stem_2d` at 256 px) with a reconstruction head, trained
without any label to reconstruct hidden columns of the CT around the papyrus surface.

| | |
|---|---|
| File | `export.pth` (191.7 MB): step 21,890, written by `ink256pt export`; C's supervised run starts from it with a fresh ink head |
| Data | flattened sheets fitted to the official m7 surface predictions of 41 official scan volumes (`configs/volumes.json` in `code/ink_detection/ink256_pretraining/`): 27 survey scans at level 0 and 14 fine scans at level 2, rendered 21 layers deep; 17,234 cm², 63,389 patches, 5,552,216 crop positions (`records/data_summary.json`) |
| Exclusions | the held-out items' surfaces, with a 2 mm margin (`configs/sentinel.json` → `ink256pt exclusions`). PHerc0211 20250821151803 is one of the 41 volumes |
| Objective | 17 × 256 × 256 crops (± 2 layers of depth jitter), 60 % of the 16-px columns hidden, the hidden voxels reconstructed |
| Schedule | AdamW 3e-4 (betas 0.9 / 0.95, weight decay 0.05), batch 64, bf16; warm-up 2,000 steps, constant rate, then a 4,000-step linear cool-down started by hand at step 17,890 (loss flat, gradient norms rising), ending at 21,890; loss 0.472 → 0.450 over the cool-down; seed 0 (`records/config.json`, `final.json`) |
| Cost | 21,890 steps, 4.4 h on an RTX 3090; the extraction ~2.6 h |
| Extracted data | Hugging Face `nestorvfx/vesuvius-ink256-pretrain-sheets` (one tar per volume) |

Method: `code/ink_detection/ink256_pretraining/docs/METHOD.md`. `records/`: `config.json`, `data_summary.json`,
`final.json`, `metrics.jsonl` (loss, learning rate, gradient norm and speed every 50 steps). `checkpoints/`: the weights
at 5k, 10k, 15k, 20k and 21,890 (`step_*.pth`) and the last complete state (`latest_full.pth`, to resume). Licence: CC BY-NC 4.0.
