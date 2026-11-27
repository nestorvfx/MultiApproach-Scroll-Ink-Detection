# Vendored verbatim from ../ink_detection/ink9um_train/src/ink9um_train/r3d.py (2026-10-11): candidate approach D's
# network for ink9um_infer.py (a reference with `arch: r3d50`). Keep it identical to the source.
"""The official PHerc. 1667 ink network (ResNet3D-50 encoder + 2-D U-Net decoder; `scrollprize/PHerc.1667-iteration-*`,
MIT) as an alternative network for the production layouts, trained by the official trainer like A (2026-10-11: "the same data A and C were trained on ... same augmentations").

Everything but the network is A's run (config.build_production): the all1 data and batch quotas, the curated GPU
augmentation, the 17 x 256 x 256 window at 9.6 um, the robust normalisation, the cosine over 104,167 steps stopped at
40k, checkpoints and online validation every 5k. The network-specific settings are the 1667 recipe's (Supplementary
Table 2 of arXiv 2606.29085 and the model cards): the encoder from Hara, Kataoka & Satoh's Kinetics-700 + Moments in Time
release `r3d50_KM_200ep.pth` (MIT; conv1's RGB weights summed into one channel), a freshly initialised decoder, AdamW at
3e-4 (weight decay 0.01, AdamW's default as the 1667 code used it). The loss is the recipe's (BCE with label smoothing
0.5 + Dice), against the label at the network's output size (the official trainer's prepare_loss_inputs takes the
label to it, as the 1667 recipe did).

How it enters the official code without changing it (as train.compiled does for torch.compile):
- `install()` replaces `make_model` in vesuvius.ink_detection.models.model (the trainer imports it from there when it
  runs) and in vesuvius.ink_detection.inference.infer (configure_model rebuilds a checkpoint's network with it): with
  INK9UM_ARCH=r3d50 in the environment it builds this network. The training JSON keeps the recipe's model fields (the
  official config validation accepts only its own model types); the run's ink9um_run.json records the network.
- The official trainer He-initialises every weight unless a pretrained backbone is configured; for this network that
  step is skipped (`skip_he_init`), so the Kinetics encoder and PyTorch's default decoder initialisation stay.
- At inference the network's quarter-resolution logits are restored to the window by the official
  logits_to_probabilities (bilinear), as for any flat model.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ARCH = "r3d50"
ENV = "INK9UM_ARCH"
KINETICS_ENV = "INK9UM_R3D_INIT"          # the Kinetics weights file (training only; inference loads a checkpoint)
CHECKPOINT_ENV = "INK9UM_R3D_CHECKPOINT"  # "1": activation checkpointing of the encoder stages (the recipe's batch of
                                          # 64 in one pass on 32 GB; the same gradients, the activations recomputed)
OPTIMIZER = {"optimizer": "adamw", "learning_rate": 3e-4, "weight_decay": 0.01}


def active() -> bool:
    return os.environ.get(ENV, "") == ARCH


# ---------------------------------------------------------------- the published network (MIT), without transformers
def _conv3x3x3(i, o, stride=1):
    return nn.Conv3d(i, o, kernel_size=3, stride=stride, padding=1, bias=False)


def _conv1x1x1(i, o, stride=1):
    return nn.Conv3d(i, o, kernel_size=1, stride=stride, bias=False)


class _Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = _conv1x1x1(in_planes, planes)
        self.bn1 = nn.BatchNorm3d(planes)
        self.conv2 = _conv3x3x3(planes, planes, stride)
        self.bn2 = nn.BatchNorm3d(planes)
        self.conv3 = _conv1x1x1(planes, planes * self.expansion)
        self.bn3 = nn.BatchNorm3d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        r = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            r = self.downsample(x)
        return self.relu(out + r)


class _ResNet3D(nn.Module):
    def __init__(self, layers=(3, 4, 6, 3), inplanes=(64, 128, 256, 512)):
        super().__init__()
        self.in_planes = inplanes[0]
        self.conv1 = nn.Conv3d(1, self.in_planes, kernel_size=(7, 7, 7), stride=(1, 2, 2), padding=(3, 3, 3),
                               bias=False)
        self.bn1 = nn.BatchNorm3d(self.in_planes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        self.layer1 = self._make(inplanes[0], layers[0], 1)
        self.layer2 = self._make(inplanes[1], layers[1], 2)
        self.layer3 = self._make(inplanes[2], layers[2], 2)
        self.layer4 = self._make(inplanes[3], layers[3], 2)

    def _make(self, planes, blocks, stride):
        down = None
        if stride != 1 or self.in_planes != planes * 4:
            down = nn.Sequential(_conv1x1x1(self.in_planes, planes * 4, stride), nn.BatchNorm3d(planes * 4))
        ls = [_Bottleneck(self.in_planes, planes, stride, down)]
        self.in_planes = planes * 4
        ls += [_Bottleneck(self.in_planes, planes) for _ in range(1, blocks)]
        return nn.Sequential(*ls)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        return [x1, x2, x3, self.layer4(x3)]


class _Decoder(nn.Module):
    def __init__(self, dims=(256, 512, 1024, 2048)):
        super().__init__()
        self.convs = nn.ModuleList([nn.Sequential(nn.Conv2d(dims[i] + dims[i - 1], dims[i - 1], 3, 1, 1, bias=False),
                                                  nn.BatchNorm2d(dims[i - 1]), nn.ReLU(inplace=True))
                                    for i in range(1, len(dims))])
        self.logit = nn.Conv2d(dims[0], 1, 1, 1, 0)

    def forward(self, fm):
        for i in range(len(fm) - 1, 0, -1):
            f = torch.cat([fm[i - 1], F.interpolate(fm[i], scale_factor=2, mode="bilinear")], dim=1)
            fm[i - 1] = self.convs[i - 1](f)
        return self.logit(fm[0])


class R3DInk(nn.Module):
    """(B, 1, Z, Y, X) -> {"ink": logits (B, 1, Y/4, X/4)}: the 1667 network with the official trainer's output
    mapping. Each encoder stage is collapsed over depth by its maximum before the 2-D decoder."""

    def __init__(self):
        super().__init__()
        self.backbone = _ResNet3D()
        self.decoder = _Decoder()

    def forward(self, image_BCZYX: torch.Tensor):
        if self.training and os.environ.get(CHECKPOINT_ENV) == "1":          # same values, activations recomputed
            from torch.utils.checkpoint import checkpoint

            b = self.backbone
            x = checkpoint(lambda t: b.maxpool(b.relu(b.bn1(b.conv1(t)))), image_BCZYX, use_reentrant=False)
            fs = []
            for layer in (b.layer1, b.layer2, b.layer3, b.layer4):
                for block in layer:                                         # each residual block on its own
                    x = checkpoint(block, x, use_reentrant=False)
                fs.append(x)
        else:
            fs = self.backbone(image_BCZYX)
        return {"ink": self.decoder([torch.max(f, dim=2)[0] for f in fs])}


def load_kinetics(model: R3DInk, path: Path) -> None:
    """The encoder from r3d50_KM_200ep.pth: conv1's RGB weights summed into one channel, the video-class head
    dropped; strict (every encoder weight present)."""
    sd = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
    sd["conv1.weight"] = sd["conv1.weight"].sum(dim=1, keepdim=True)
    model.backbone.load_state_dict(sd, strict=True)


def build(config=None) -> R3DInk:
    """The network for training (encoder from $INK9UM_R3D_INIT when set) or for a checkpoint (weights loaded after)."""
    m = R3DInk()
    init = os.environ.get(KINETICS_ENV)
    if init:
        load_kinetics(m, Path(init))
    return m


# ---------------------------------------------------------------- the hooks into the official code
def install() -> None:
    """With INK9UM_ARCH=r3d50: make_model builds this network (trainer and inference), the trainer's He initialisation
    is skipped for it. Without it: nothing changes."""
    if not active():
        return
    import vesuvius.ink_detection.models.model as M

    original = M.make_model

    def make_model(config):
        return build(config) if active() else original(config)

    M.make_model = make_model
    try:
        import vesuvius.ink_detection.inference.infer as I

        I.make_model = make_model
    except ImportError:
        pass


def skip_he_init(official_train_module) -> None:
    """The trainer's initialize_training_model He-initialises the whole model when no pretrained backbone is
    configured: for this network (Kinetics encoder, default-initialised decoder) it is left out."""
    original = official_train_module.initialize_training_model

    def initialize_training_model(model, config):
        if isinstance(getattr(model, "_orig_mod", model), R3DInk) or active():
            return
        original(model, config)

    official_train_module.initialize_training_model = initialize_training_model
