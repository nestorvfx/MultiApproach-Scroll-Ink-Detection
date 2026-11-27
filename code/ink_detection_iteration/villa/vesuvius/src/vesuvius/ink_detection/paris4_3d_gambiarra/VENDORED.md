# Vendored: the PHercParis4 3D ink model "gambiarra" (inference files only)

Copied unchanged from [ScrollPrize/villa](https://github.com/ScrollPrize/villa), branch `ink-paris4-3d-gambiarra`,
commit `c9ca2dc52a7a47ba0df2bfef377639e4b96f16a1`, folder `vesuvius/src/vesuvius/ink_detection/paris4_3d_gambiarra/`:
`README.md`, `__init__.py`, `student.py` (the network: a vesuvius NetworkFromConfig U-Net, 24,500,769 parameters),
and the official dense inference `infer_volume.py`, `volume.py`, `ct.py`, `runtime.py` (for reference: they read the
PHercParis4 2.4 µm volume). The training files of that folder (teacher, labels, losses, sampling, views, ...) are not
copied.

Weights: [scrollprize/ink_paris4_3d_4.8um_gambiarra](https://huggingface.co/scrollprize/ink_paris4_3d_4.8um_gambiarra)
`model.safetensors`, sha256 `a3986efb473364251af075bbcfa1a982a21a08106d7a5d48b9e954dfeca1a433` (MIT).

How this repository runs it on other scrolls (8.64 µm scans):
[ink3d](../../../../../../../ink_detection/ink9um_train/experiments/sheet_scan/ink3d/README.md). Only
`student.build_network` and `student.load_weights` are used there; the network is called directly on the 64³ input at
4.8 µm under fp16 autocast (the official code's bf16 autocast is not available on the T4).
