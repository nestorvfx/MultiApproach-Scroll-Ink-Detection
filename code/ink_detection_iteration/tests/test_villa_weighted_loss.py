"""The vendored trainer's weighted supervision (villa/VENDORED.md "Changes"): binary masks give the official loss,
a weight w counts a pixel w times in the BCE term."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "villa" / "vesuvius" / "src"))
try:
    from vesuvius.ink_detection.training.losses import LabelSmoothedDCAndBCELoss
    from vesuvius.ink_detection.training.train import prepare_loss_inputs
except Exception as exc:                                              # the official package's dependencies
    pytest.skip(f"villa package not importable here: {exc}", allow_module_level=True)


def _loss():
    return LabelSmoothedDCAndBCELoss(bce_kwargs={}, soft_dice_kwargs={"label_smoothing": 0.0}, weight_dice=0.0,
                                     weight_ce=1.0, use_ignore_label=True, bce_label_smoothing=0.5)


def test_binary_mask_is_the_official_bce_and_weights_count_pixels():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(2, 1, 8, 8, generator=g)
    target = (torch.rand(2, 1, 8, 8, generator=g) > 0.5).float()
    sup = torch.zeros(2, 1, 8, 8)
    sup[:, :, :, :5] = 1
    ce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target * 0.5 + 0.25, reduction="none")
    official = (ce * sup).sum() / sup.sum()
    assert torch.allclose(_loss()(logits, torch.cat([target, 1 - sup], 1)), official)
    w = sup.clone()
    w[:, :, :, :2] = 4.0                                               # these pixels count four times
    weighted = (ce * w).sum() / w.sum()
    assert torch.allclose(_loss()(logits, torch.cat([target, 1 - w], 1)), weighted)


def test_prepare_loss_inputs_turns_supervision_values_into_weights():
    b = {"inklabels": torch.zeros(1, 1, 3, 4, 4), "supervision_mask": torch.zeros(1, 1, 3, 4, 4)}
    b["supervision_mask"][0, 0, 1, :, :2] = 25.0
    b["supervision_mask"][0, 0, 1, :, 2] = 100.0
    pred = torch.zeros(1, 1, 4, 4)
    _, _, ig = prepare_loss_inputs(pred, b, mode="flat", supervision_weight_unit=25.0)
    assert torch.allclose(1 - ig[0, 0, 0], torch.tensor([1.0, 1.0, 4.0, 0.0]))
    _, _, ig0 = prepare_loss_inputs(pred, b, mode="flat")
    assert torch.equal(ig0[0, 0, 0], torch.tensor([0.0, 0.0, 0.0, 1.0]))          # unset: the official 0 / 1 mask
