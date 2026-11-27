"""Masked reconstruction (MAE for a CNN) around A's network, unchanged except for its output head.

The network is the official `vesuvius_unet_3d_stem_2d` built from A's own training config (configs/reference/
all1-w256_train_config.json): a 3-D depth-fusion stem (17 layers -> 32 channels) and a 2-D residual U-Net, 47.9 M
parameters. Pretraining swaps only the final 1x1 head `network.task_heads.ink` (32 -> 1, the ink logit) for a 32 -> 17
head: per pixel, the 17-layer intensity profile. Every other weight (stem, encoder, decoder) is what fine-tuning
starts from; export.py puts a freshly initialised ink head back.

Masking (the masked-convolution form of sparse masked modelling for CNNs: SparK, ConvNeXt V2 FCMAE, the 3-D S3D of
Wald et al. 2024): the 256 x 256 plane is cut into UNIT x UNIT columns through all 17 layers; RATIO of them are hidden.
The input is zero where hidden (the robust-normalised median), and the mask is applied again to the output of the
depth-fusion stem and of every encoder stage (max-pooled to the stage's resolution: a coarse cell stays visible if any
of its pixels is), so hidden columns do not leak into the encoder through convolution borders. The decoder sees the
masked skips and fills the hidden columns. The loss is the mean squared error over hidden, valid (sheet) pixels, all 17
layers, on the normalised and augmented input (the target the network had to infer).
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


def build_ink_model(reference_config: str | Path):
    """The official ink model of A's training config, randomly initialised (the official builder, unmodified)."""
    from vesuvius.ink_detection.config import TrainingConfig, resolve_training_mapping
    from vesuvius.ink_detection.models.model import make_model

    ref = json.loads(Path(reference_config).read_text(encoding="utf-8"))
    tc = TrainingConfig.from_mapping(resolve_training_mapping(ref))
    return make_model(tc.ink), tc


class MaskedReconstruction(nn.Module):
    def __init__(self, ink_model: nn.Module, out_layers: int = 17):
        super().__init__()
        self.net = ink_model
        head = ink_model.network.task_heads["ink"]
        ink_model.network.task_heads["ink"] = nn.Conv2d(head.in_channels, out_layers, kernel_size=1, bias=True)
        self.out_layers = out_layers
        self._mask = None
        enc = ink_model.network.shared_encoder
        hooked = [ink_model.depth_fusion]
        if getattr(enc, "stem", None) is not None:
            hooked.append(enc.stem)
        hooked.extend(list(enc.stages))
        self._handles = [m.register_forward_hook(self._remask) for m in hooked]

    def _remask(self, module, inputs, output):
        m = self._mask
        if m is None or not torch.is_tensor(output):
            return output
        if output.shape[-2:] != m.shape[-2:]:
            m = F.adaptive_max_pool2d(m, output.shape[-2:])
        return output * m.to(output.dtype)

    def forward(self, x: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
        """x (B, 1, Z, Y, X) normalised; visible (B, 1, Y, X) {0, 1}. Returns (B, Z_out, Y, X)."""
        self._mask = visible
        try:
            out = self.net(x * visible[:, :, None])
        finally:
            self._mask = None
        return out["ink"] if isinstance(out, dict) else out


def random_mask(batch: int, size: int, unit: int, ratio: float, device, generator=None) -> torch.Tensor:
    """(B, 1, size, size) float {0, 1}: 1 = visible. Exactly round(ratio * n) of the n = (size/unit)^2 columns hidden."""
    g = size // unit
    n = g * g
    n_hide = int(round(ratio * n))
    noise = torch.rand(batch, n, device=device, generator=generator)
    order = noise.argsort(1)
    vis = torch.ones(batch, n, device=device)
    vis.scatter_(1, order[:, :n_hide], 0.0)
    vis = vis.view(batch, 1, g, g)
    return F.interpolate(vis, scale_factor=unit, mode="nearest")


def reconstruction_loss(pred: torch.Tensor, target: torch.Tensor, visible: torch.Tensor, valid: torch.Tensor,
                        visible_weight: float = 0.0) -> tuple[torch.Tensor, dict]:
    """pred (B, Z, Y, X), target (B, Z, Y, X), visible (B, 1, Y, X), valid (B, Y, X). MSE over hidden valid pixels
    (+ visible_weight x over visible valid pixels)."""
    err = (pred.float() - target.float()) ** 2                      # (B, Z, Y, X)
    v = valid[:, None].float()
    hid = (1 - visible) * v
    vis = visible * v
    z = pred.shape[1]
    l_hid = (err * hid).sum() / (hid.sum() * z).clamp_min(1)
    loss = l_hid
    stats = {"loss_hidden": float(l_hid.detach())}
    if visible_weight > 0:
        l_vis = (err * vis).sum() / (vis.sum() * z).clamp_min(1)
        loss = loss + visible_weight * l_vis
        stats["loss_visible"] = float(l_vis.detach())
    return loss, stats
