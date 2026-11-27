# Third-party material in `code/`

The code in this folder is MIT-licensed, Copyright (c) 2026 Mihajlo Nestorović ([`LICENSE`](LICENSE)), except for
the material listed below, which keeps its own licence.

## 1. ScrollPrize/villa `vesuvius` package (vendored)

`ink_detection_iteration/villa/` is ScrollPrize/villa (https://github.com/ScrollPrize/villa) at commit
`542c6deac11a14986c471fdea97525aa030ef075`. It is MIT-licensed, Copyright (c) 2024 Vesuvius Challenge, and its
licence is in `ink_detection_iteration/villa/LICENSE`. Three files are changed, as listed in
`ink_detection_iteration/villa/VENDORED.md`.

Some files inside the package say in their own headers or docstrings that they come from other projects. They are kept
exactly as ScrollPrize/villa distributes them (paths under `ink_detection_iteration/villa/vesuvius/src/vesuvius/`):

| File(s) | What the file says | Upstream licence |
|---|---|---|
| `utils/models/ddp_allgather.py` | Copyright 2020 DKFZ, Apache License 2.0 (header) | Apache-2.0; full text in [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt) |
| `models/utils.py`, `models/utilities/utils.py` | "a significant part of this code is copied from nnUNetv2" | Apache-2.0, https://github.com/MIC-DKFZ/nnUNet |
| `models/build/encoder.py`, `decoder.py`, `resblocks.py`, `simple_conv_blocks.py` | copied from dynamic-network-architectures | Apache-2.0, https://github.com/MIC-DKFZ/dynamic-network-architectures |
| `models/build/mednext/` | adapted from MedNeXt | Apache-2.0, https://github.com/MIC-DKFZ/MedNeXt |
| `models/training/loss/ect_loss.py` | follows dect | BSD-3-Clause, Copyright (c) 2022 Ernst Roell, https://github.com/aidos-lab/dect |
| `models/training/loss/betti_losses.py` | from Betti-matching | MIT, https://github.com/nstucki/Betti-matching |
| `models/training/trainers/semi_supervised/train_mean_teacher.py`, `train_uncertainty_aware_mean_teacher.py` | adapted from / reimplemented from SSL4MIS | MIT, https://github.com/HiLab-git/SSL4MIS |
| `models/training/trainers/semi_supervised/ramps.py` | Copyright (c) 2018 Curious AI Ltd, CC BY-NC 4.0 (header) | CC-BY-NC-4.0, https://github.com/CuriousAI/mean-teacher. Only the two mean-teacher trainers import it; the ink pipeline does not use it |
| `models/training/trainers/self_supervised/train_unet_mae.py` | a reimplementation of nnssl's MAE trainer | nnssl is CC-BY-SA-4.0, https://github.com/MIC-DKFZ/nnssl |

## 2. The PHerc. 1667 network (approaches D and D1)

`ink_detection/ink9um_train/src/ink9um_train/r3d.py` and its copy `ink_detection_iteration/src/ink_iter/ink9um_r3d.py`
(identical apart from a two-line header) contain the ResNet3D-50 encoder and 2-D U-Net decoder of the
official PHerc. 1667 ink models (`modeling_inkdetection.py` of https://huggingface.co/scrollprize/PHerc.1667-iteration-5,
licence: MIT). That file includes ResNet3D-50 from 3D-ResNets-PyTorch, which is MIT-licensed:

```
MIT License

Copyright (c) 2017 Kensho Hara

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

(https://github.com/kenshohara/3D-ResNets-PyTorch/blob/master/LICENSE)

## 3. Used but not included

| What | Licence | How it is used |
|---|---|---|
| s5cmd | MIT, https://github.com/peak/s5cmd | `ink_detection_iteration/scripts/setup.sh` and `ink_detection/ink9um_train/scripts/setup.sh` download the release binary |
| Python packages | each package's own licence | pinned by `ink_detection/ink_train/uv.lock` and `ink_detection_iteration/villa/vesuvius/uv.lock`, installed by the packages' `scripts/setup.sh` |
