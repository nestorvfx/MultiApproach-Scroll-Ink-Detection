# PHerc1447: the models on an 8.64 µm scroll none of them trained on

`scores.json`: A, B, C, D, D1 and E on two windings of PHerc1447 with public human ink labels (the numbers of
[`../../../SUPPLEMENTARY.md`](../../../SUPPLEMENTARY.md) §2), measured after every model, reading and threshold was chosen.

| | |
|---|---|
| Data | w058 and w060 of the [PHerc. 1447 surfaces](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces) (CC BY-NC 4.0): 24-layer renders of volume `20250521151220` (8.64 µm), the refined ink labels and their certainty mask |
| Cut | each winding cut to its mask's bounding box + 384 px of CT; maps made within 192 px of the mask |
| Depth | the layers read in reverse order (the order the dataset's own models read them), surface layer 11 of the reversed stack; the models' 17-layer window centred on it |
| Scored | the certainty mask; ink = label > 127 (w058: 3.86 Mpx, 24.2 % ink; w060: 3.23 Mpx, 26.0 % ink) |
| Readings | the production readings of SUPPLEMENTARY.md §2 (A, B: plain + 180°; C: 180° + mirror y; D: plain + depth ×1.25 / in-plane ×0.8 + 180°; D1: its 20 views; E: the mean of A–D), forward |
| Protocol | the sentinel's (§1): ink found at FPR 0.5 % per winding with a 1 mm block bootstrap (fixed draws: paired), AUC, AP, false ink next to strokes; the mean of the two windings |
| Engine | `code/ink_detection_iteration/src/ink_iter/ink9um_infer.py`, the official inference recipe; one T4 |
