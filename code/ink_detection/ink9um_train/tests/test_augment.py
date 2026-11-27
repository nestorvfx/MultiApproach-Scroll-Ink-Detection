"""The GPU augmentation against the official transforms: each batched transform at the official transform's parameters
(on the CPU and, when present, the GPU), the normalisation bit for bit, the label slabs, the illumination defects in
distribution, and the whole graph's shapes, label values and determinism."""
import math

import numpy as np
import pytest
import torch

pytest.importorskip("vesuvius")

from ink9um_train import augment  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
PATCH = (17, 64, 64)


def aug(device, patch=PATCH, seed=0):
    return augment.GpuAugment(patch, seed=seed, device=device)


def img(seed=0, n=1, patch=PATCH):
    return torch.from_numpy(np.random.default_rng(seed).normal(size=(n, 1, *patch)).astype(np.float32))


def test_normalization_matches_official_bit_for_bit():
    from vesuvius.image_proc.intensity.normalization import normalize_robust as official

    rng = np.random.default_rng(1)
    crops = [rng.integers(0, 256, (17, 40, 40)).astype(np.uint8),
             np.clip(rng.normal(120, 30, (17, 48, 48)), 0, 255).round().astype(np.uint8),
             np.where(rng.random((9, 30, 30)) < 0.6, 0, 200).astype(np.uint8),
             np.full((5, 16, 16), 7, np.uint8),                               # degenerate MAD: official fallback
             np.where(rng.random((5, 16, 16)) < 0.97, 9, 10).astype(np.uint8)]
    for device in DEVICES:
        a = aug(device, patch=(17, 48, 48))
        for c in crops:
            ref = official(c.astype(np.float32), percentile_lower=1.0, percentile_upper=99.0)
            const = torch.tensor([augment.normalization_constants(c)], dtype=torch.float64)
            u8 = torch.zeros((1, 1, 17, 48, 48), dtype=torch.uint8)
            u8[0, 0, :c.shape[0], :c.shape[1], :c.shape[2]] = torch.from_numpy(c)
            box = torch.tensor([[0, c.shape[0], 0, c.shape[1], 0, c.shape[2]]])
            out = a.normalize(u8.to(device), const, box)[0, 0].cpu().numpy()
            assert np.array_equal(out[:c.shape[0], :c.shape[1], :c.shape[2]], ref), device
            assert not out[c.shape[0]:].any() and not out[:, c.shape[1]:].any()      # padding stays 0


@pytest.mark.parametrize("device", DEVICES)
def test_spatial_matches_official_image_and_labels(device):
    from vesuvius.models.augmentation.transforms.spatial.spatial import SpatialTransform, create_affine_matrix_3d

    sp = SpatialTransform(PATCH, patch_center_dist_from_border=[s // 2 for s in PATCH], random_crop=False,
                          mode_seg="nearest", bg_style_seg_sampling=False)
    a = aug(device)
    rng = np.random.default_rng(2)
    x = img(3, n=4)
    lab = (torch.rand((4, *PATCH), generator=torch.Generator().manual_seed(4)) > 0.7).to(torch.uint8)
    lab[:, :2] = 0                                                         # depth structure, as real labels
    lab[1, 8:] = 0
    theta = rng.uniform(-math.pi, math.pi, 4)
    scale = np.array([1.0, 0.86, 0.93, 0.999])
    slabs = torch.stack([torch.stack([lab[i, k:PATCH[0] - k].amax(0) for k in range(augment.SLABS)])
                         for i in range(4)]).float()
    xo, ink, _ = a.spatial(x.clone().to(device), slabs.to(device), slabs.to(device), np.arange(4), theta, scale)
    for i in range(4):
        params = {"affine": create_affine_matrix_3d([theta[i], 0, 0], [scale[i]] * 3), "elastic_offsets": None,
                  "center_location_in_pixels": [s / 2 for s in PATCH]}
        ref = sp._apply_to_image(x[i].clone(), **params)
        assert torch.allclose(xo[i].cpu(), ref, atol=2e-4), (i, (xo[i].cpu() - ref).abs().max())
        ref_lab = sp._apply_to_segmentation(lab[i][None].float(), **params)[0].amax(0)
        assert (ink[i].cpu() != ref_lab).float().mean() < 1e-3, i


@pytest.mark.parametrize("device", DEVICES)
def test_rot90_and_transpose_match_official(device):
    from vesuvius.models.augmentation.transforms.spatial.rot90 import Rot90Transform
    from vesuvius.models.augmentation.transforms.spatial.transpose import TransposeAxesTransform

    a = aug(device)
    x = img(5, n=3)
    lab = torch.rand((3, PATCH[1], PATCH[2]))
    xo, lo, _ = a.rot90(x.clone().to(device), lab.clone().to(device), lab.clone().to(device), np.arange(3),
                        np.array([1, 2, 3]))
    r = Rot90Transform(allowed_axes={1, 2})
    for i, k in enumerate((1, 2, 3)):
        p = {"num_rot_per_combination": [k], "axis_combinations": [[2, 3]]}
        assert torch.equal(xo[i].cpu(), r._apply_to_image(x[i], **p))
        assert torch.equal(lo[i].cpu(), r._apply_to_image(lab[i][None, None], **p)[0, 0])
    xt, _, _ = a.transpose(x.clone().to(device), lab.clone().to(device), lab.clone().to(device), np.arange(3))
    t = TransposeAxesTransform(allowed_axes={1, 2})
    assert torch.equal(xt[0].cpu(), t._apply_to_image(x[0], axis_order=[0, 1, 3, 2]))


@pytest.mark.parametrize("device", DEVICES)
def test_smear_matches_official(device):
    from vesuvius.models.augmentation.transforms.noise.extranoisetransforms import SmearTransform

    x = img(6, n=2)
    out = aug(device).smear(x.clone().to(device), np.arange(2))
    ref = SmearTransform(shift=(5, 0), alpha=0.2, num_prev_slices=3, smear_axis=3)
    for i in range(2):
        assert torch.allclose(out[i].cpu(), ref._apply_to_image(x[i].clone()), atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_blur_sharpen_contrast_lowres_gamma_match_official(device):
    from vesuvius.models.augmentation.transforms.intensity.contrast import BGContrast, ContrastTransform
    from vesuvius.models.augmentation.transforms.intensity.gamma import GammaTransform
    from vesuvius.models.augmentation.transforms.noise.gaussian_blur import blur_dimension
    from vesuvius.models.augmentation.transforms.noise.sharpen import SharpeningTransform
    from vesuvius.models.augmentation.transforms.spatial.low_resolution import SimulateLowResolutionTransform

    a = aug(device)
    x = img(7, n=3)
    sig = np.array([[0.3, 1.5, 0.8], [1.2, 0.31, 1.49], [0.5, 0.5, 0.5]])
    out = a.blur(x.clone().to(device), np.arange(3), sig)
    for i in range(3):
        ref = x[i].clone()
        for d in range(3):
            ref = blur_dimension(ref, float(sig[i, d]), d)
        assert torch.allclose(out[i].cpu(), ref, atol=1e-5)
    out = a.sharpen(x.clone().to(device), np.arange(2), np.array([0.4, 1.3]), np.array([True, False]))
    sh = SharpeningTransform()
    for i, (s, c) in enumerate(((0.4, True), (1.3, False))):
        ref = sh._apply_to_image(x[i].clone(), strengths=[s], clamp_flags=[c], ndim=3)
        assert torch.allclose(out[i].cpu(), ref, atol=1e-5)
    out = a.contrast(x.clone().to(device), np.arange(2), np.array([0.8, 1.2]))
    ct = ContrastTransform(BGContrast((0.75, 1.25)), preserve_range=True, synchronize_channels=False)
    for i, m in enumerate((0.8, 1.2)):
        ref = ct._apply_to_image(x[i].clone(), apply_to_channel=torch.tensor([0]), multipliers=torch.tensor([m]))
        assert torch.allclose(out[i].cpu(), ref, atol=1e-5)
    out = a.low_resolution(x.clone().to(device), np.arange(3), np.array([0.25, 0.61, 0.97]))
    lr = SimulateLowResolutionTransform(scale=(0.25, 1), synchronize_channels=False, synchronize_axes=True,
                                        ignore_axes=None)
    for i, s in enumerate((0.25, 0.61, 0.97)):
        ref = lr._apply_to_image(x[i].clone(), apply_to_channel=torch.tensor([0]), scales=torch.tensor([[s] * 3]))
        assert torch.allclose(out[i].cpu(), ref, atol=1e-5)
    for invert in (True, False):
        out = a.gamma(x.clone().to(device), np.arange(2), np.array([0.7, 1.45]), invert=invert)
        gt = GammaTransform(BGContrast((0.7, 1.5)), p_invert_image=float(invert), synchronize_channels=False,
                            p_per_channel=1, p_retain_stats=1)
        for i, g in enumerate((0.7, 1.45)):
            ref = gt._apply_to_image(x[i].clone(), apply_to_channel=torch.tensor([0]),
                                     retain_stats=torch.tensor([True]), invert_image=torch.tensor([invert]),
                                     gamma=torch.tensor([g]))
            assert torch.allclose(out[i].cpu(), ref, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_gradient_matches_official(device):
    from vesuvius.models.augmentation.transforms.local.brightness_gradient import BrightnessGradientAdditiveTransform

    bg = BrightnessGradientAdditiveTransform(scale=(min(PATCH) / 6, min(PATCH) / 2), loc=(-0.5, 1.5),
                                             max_strength=0.5, same_for_all_channels=False, mean_centered=True,
                                             clip_intensities=False, p_per_channel=1.0)
    x = img(8)
    np.random.seed(11)
    params = bg.get_parameters(image=x[0])
    ref = bg._apply_to_image(x[0].clone(), **params)
    np.random.seed(11)
    np.random.rand()                                                       # the per-channel gate
    draws = [np.random.uniform(-0.5, 1.5) if j % 2 == 0 else np.random.uniform(min(PATCH) / 6, min(PATCH) / 2)
             for j in range(6)]
    out = aug(device).gradient(x.clone().to(device), np.arange(1), np.array([draws[0::2]]),
                               np.array([draws[1::2]]), 0.5)
    assert torch.allclose(out[0].cpu(), ref, atol=1e-5)


def test_illumination_defects_match_official_in_distribution():
    from vesuvius.models.augmentation.transforms.intensity.illumination import InhomogeneousSliceIlluminationTransform

    il = InhomogeneousSliceIlluminationTransform(num_defects=(2, 5), defect_width=(25, 50),
                                                 mult_brightness_reduction_at_defect=(0.3, 1.5), base_p=(0.2, 0.4),
                                                 base_red=(0.5, 0.9))
    np.random.seed(0)
    torch.manual_seed(0)
    ref = torch.stack([il._build_defects_torch(17, "cpu", torch.float32) for _ in range(3000)]).numpy()
    a = aug("cpu", patch=(17, 8, 8))
    ours = np.stack([a.illumination_factors() for _ in range(3000)])
    assert np.abs(ours.mean(0) - ref.mean(0)).max() < 0.02
    assert np.abs(ours.std(0) - ref.std(0)).max() < 0.02


def test_noise_has_the_drawn_std():
    a = aug("cpu", patch=(17, 32, 32))
    x = torch.zeros((2, 1, 17, 32, 32))
    out = a.noise(x, np.arange(2), np.array([0.05, 0.2]))
    assert abs(out[0].std().item() - 0.05) < 0.005 and abs(out[1].std().item() - 0.2) < 0.01


@pytest.mark.parametrize("device", DEVICES)
def test_graph_shapes_labels_and_determinism(device):
    def batch(seed):
        rng = np.random.default_rng(seed)
        B, (Z, Y, X) = 6, PATCH
        lab = (rng.random((B, augment.SLABS, Y, X)) < 0.2).astype(np.uint8)
        sup = np.ones((B, augment.SLABS, Y, X), np.uint8)
        return {"image_u8": torch.from_numpy(rng.integers(0, 256, (B, 1, Z, Y, X)).astype(np.uint8)).to(device),
                "norm_const": torch.tensor([[10.0, 240.0, 128.0, 40.0]] * B, dtype=torch.float64).to(device),
                "valid_box": torch.tensor([[0, Z, 0, Y, 0, X]] * B).to(device),
                "ink_slabs": torch.from_numpy(lab).to(device), "sup_slabs": torch.from_numpy(sup).to(device),
                "is_unlabeled": torch.zeros(B, dtype=torch.bool).to(device)}

    outs = []
    for _ in range(2):
        b = aug(device, seed=5)(batch(1))
        assert tuple(b["image"].shape) == (6, 1, *PATCH) and b["image"].dtype == torch.float32
        assert tuple(b["inklabels"].shape) == (6, 1, 1, PATCH[1], PATCH[2])
        assert set(b["inklabels"].unique().tolist()) <= {0.0, 1.0}
        assert bool(torch.isfinite(b["image"]).all()) and "image_u8" not in b
        outs.append(b["image"].cpu())
    assert torch.equal(outs[0], outs[1])                                   # same seed, same augmentation


def test_install_marks_training_datasets_raw():
    import vesuvius.ink_detection.data.augmentations as A
    from vesuvius.ink_detection.data.dataset import InkDataset

    original = A.create_default_training_transforms
    try:
        augment.install()
        assert isinstance(A.build_augmentations("default", PATCH, rotation_axes=(0,)), augment.RawForGpu)
        assert InkDataset._tensor_sample is augment.raw_sample
    finally:
        A.create_default_training_transforms = original
