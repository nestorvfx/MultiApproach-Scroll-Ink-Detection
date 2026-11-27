"""The fine-tune's training options (ink9um_finetune.finetune_options) and the job's hooks (ink9um_job.py): the
augmentation and depth jitter in the official configuration, training only some layers, Selective Projection Decay."""
import json
from pathlib import Path

import pytest

try:      # torch before the pipeline's modules: on Windows its DLLs can fail to initialise when loaded after them
    import torch  # noqa: F401                                                   # (WinError 1114, this file alone)
except Exception:  # noqa: BLE001 - no torch: the torch tests skip
    pass

from ink_iter import config, ink9um_finetune, ink9um_job, paths  # noqa: E402


def test_defaults_are_the_configured_recipe():
    config.use_sample(None)
    o = ink9um_finetune.finetune_options(None, None)
    assert o == {"augmentation": "spatial_only", "depth_jitter": 2, "depth_warp": 0.0, "geom_aug": None, "anchor": None,
                 "anchor_strength": 1.0, "learning_rate": 2e-3, "train_only": None, "optimizer": None,
                 "weight_decay": None, "ema_decay": 0.99, "warmup_steps": None}
    assert ink9um_finetune.finetune_options({"ema_decay": 0.999}, {})["ema_decay"] == 0.999
    d = ink9um_finetune.finetune_options(None, {"finetune": {"optimizer": "adamw", "weight_decay": 0.01}})
    assert d["optimizer"] == "adamw" and d["weight_decay"] == 0.01                  # the approach's own (D)
    b = ink9um_finetune.finetune_options({"optimizer": "adamw", "weight_decay": 0.01, "learning_rate": 3e-6}, {})
    assert (b["optimizer"], b["weight_decay"], b["learning_rate"]) == ("adamw", 0.01, 3e-6)
    with pytest.raises(ValueError):
        ink9um_finetune.finetune_options({"optimizer": "lion"}, {})
    with pytest.raises(ValueError):                                                 # the warp runs in the curated graph
        ink9um_finetune.finetune_options({"depth_warp": 4}, {})
    assert ink9um_finetune.finetune_options({"depth_warp": 4, "augmentation": "curated"}, {})["depth_warp"] == 4
    d = {"arch": "r3d50", "finetune": {"learning_rate": 3e-6}}
    assert ink9um_finetune.finetune_options({}, d)["learning_rate"] == 3e-6       # the approach's own rate


def test_geom_aug_option():
    """D1's fine-tune: --augmentation curated --geom-aug default (approach D1's geometric / contact / ink mix)."""
    config.use_sample(None)
    o = ink9um_finetune.finetune_options({"augmentation": "curated", "geom_aug": "default"}, {})
    assert o["geom_aug"] == "default"
    for off in ("off", "none", "0", "", None):
        assert ink9um_finetune.finetune_options({"augmentation": "curated", "geom_aug": off}, {})["geom_aug"] is None
    assert ink9um_finetune.finetune_options({"geom_aug": "off"}, {})["geom_aug"] is None   # off needs no graph
    with pytest.raises(ValueError):                                                 # it runs in the curated graph
        ink9um_finetune.finetune_options({"geom_aug": "default"}, {})
    with pytest.raises(ValueError):                                                 # the job refuses it as well
        ink9um_job.install_augmentation({"augmentation": "spatial_only", "geom_aug": "default"}, {})
    d1 = {"arch": "r3d50", "finetune": {"optimizer": "adamw", "learning_rate": 6e-5, "weight_decay": 0.01,
                                        "augmentation": "curated", "geom_aug": "default"}}  # config's D1 entry
    o = ink9um_finetune.finetune_options(None, d1)
    assert (o["augmentation"], o["geom_aug"], o["optimizer"]) == ("curated", "default", "adamw")
    o = ink9um_finetune.finetune_options({"augmentation": "spatial_only", "geom_aug": "off"}, d1)   # options win
    assert (o["augmentation"], o["geom_aug"]) == ("spatial_only", None)


def test_vendored_geom_aug():
    """ink9um_geom_aug.py is ink9um_train's geom_aug.py below its header (the code D1 was trained with)."""
    from ink_iter import ink9um_geom_aug as G

    original = paths.ROOT.parent / "ink_detection" / "ink9um_train" / "src" / "ink9um_train" / "geom_aug.py"
    if original.exists():
        ours = Path(G.__file__).read_text(encoding="utf-8")
        theirs = original.read_text(encoding="utf-8")
        assert ours.endswith(theirs[len('"""'):]), "ink9um_geom_aug.py drifted from ink9um_train's geom_aug.py"
    assert G.load_spec("default") == G.load_spec(None)
    assert G.load_spec('{"contact": "off"}')["contact"] is None
    with pytest.raises(ValueError):
        G.load_spec('{"nothing": {}}')

    class Graph:                                                                     # the curated graph's shape
        def __call__(self, batch):
            return "graph"

    G.install(Graph, "default")
    first = Graph.__call__
    assert first._geom_aug
    G.install(Graph, "default")                                                      # twice: patched once
    assert Graph.__call__ is first


def test_options_override_and_stem_alias():
    config.use_sample(None)
    o = ink9um_finetune.finetune_options({"augmentation": "curated", "depth_jitter": 4, "anchor": "spd",
                                          "anchor_strength": 2.2, "train_only": "stem", "learning_rate": 1e-3}, {})
    assert o["augmentation"] == "curated" and o["depth_jitter"] == 4 and o["anchor"] == "spd"
    assert o["anchor_strength"] == 2.2 and o["learning_rate"] == 1e-3
    assert o["train_only"] == ["depth_fusion."]                                     # A, B, C: the 3-D stem
    d = ink9um_finetune.finetune_options({"train_only": "stem"}, {"arch": "r3d50"})
    assert d["train_only"][0] == "backbone.conv1."                                  # D: the encoder's first stage
    assert ink9um_finetune.finetune_options({"train_only": "a.,b."}, {})["train_only"] == ["a.", "b."]
    assert ink9um_finetune.finetune_options({"anchor": "none"}, {})["anchor"] is None
    with pytest.raises(ValueError):
        ink9um_finetune.finetune_options({"depth_jitter": 9}, {})
    with pytest.raises(ValueError):
        ink9um_finetune.finetune_options({"anchor": "l2"}, {})
    with pytest.raises(ValueError):
        ink9um_finetune.finetune_options({"steps": 3}, {})


def test_job_config_depth_and_augmentation(tmp_path):
    recipe = json.loads(paths.official_recipe().read_text(encoding="utf-8"))
    assert ink9um_job.segment_depth(recipe, 2) == 21                                # the recipe's 17-of-21
    assert ink9um_job.segment_depth(recipe, 4) == 25
    job = {"recipe": str(paths.official_recipe()), "init_checkpoint": str(tmp_path / "none.pth"), "sample": "S",
           "steps": 10, "learning_rate": 1e-4, "warmup_steps": 1, "batch_size": 2, "augmentation": "curated",
           "depth_jitter": 4, "workers": 1, "surfaces": [{"name": "s1"}]}
    cfg = ink9um_job.config(job, tmp_path / "seg", tmp_path / "run")
    assert cfg["augmentation_preset"] == "default"                                   # the curated graph's slot
    assert cfg["flat_z_window_jitter"]["max_offset"] == 4
    assert cfg["flat_z_window_jitter"]["window_depth"] == 17
    job.update(augmentation="spatial_only", depth_jitter=2)
    cfg = ink9um_job.config(job, tmp_path / "seg", tmp_path / "run")
    assert cfg["augmentation_preset"] == "spatial_only" and cfg["flat_z_window_jitter"]["max_offset"] == 2


def test_trainable_only():
    torch = pytest.importorskip("torch")
    m = torch.nn.Sequential()
    m.add_module("depth_fusion", torch.nn.Linear(2, 2))
    m.add_module("network", torch.nn.Linear(2, 2))
    kept = ink9um_job.trainable_only(m, ["depth_fusion."])
    assert kept == ["depth_fusion.weight", "depth_fusion.bias"]
    assert all(p.requires_grad for p in m.depth_fusion.parameters())
    assert not any(p.requires_grad for p in m.network.parameters())
    with pytest.raises(ValueError):
        ink9um_job.trainable_only(m, ["nothing."])


def test_depth_warp():
    torch = pytest.importorskip("torch")
    from ink_iter import ink9um_depthwarp as W

    x = torch.arange(5, dtype=torch.float32).view(1, 1, 5, 1, 1).repeat(1, 1, 1, 2, 3)     # layer z holds z
    assert torch.equal(W.warp_depth(x, torch.zeros(1, 2, 3)), x)                          # no offset: unchanged
    up = W.warp_depth(x, torch.ones(1, 2, 3))                                             # +1: layer z shows z + 1
    assert up[0, 0, :, 0, 0].tolist() == [1, 2, 3, 4, 4]                                   # the last layer repeated
    half = W.warp_depth(x, torch.full((1, 2, 3), -0.5))
    assert half[0, 0, :, 1, 2].tolist() == [0, 0.5, 1.5, 2.5, 3.5]
    g = torch.Generator().manual_seed(0)
    f = W.smooth_field(3, 16, 16, 4.0, g, "cpu")
    assert f.shape == (3, 16, 16) and float(f.abs().max()) <= 4.0
    assert float((f[:, 1:] - f[:, :-1]).abs().max()) < 2.0                                # smooth across the window


def _spd_two_steps(torch, strength: float, second_grad):
    p = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.SGD([p], lr=1.0, momentum=0.0)
    counts = ink9um_job.selective_projection_decay(opt, [p], strength)
    p.grad = torch.tensor([-1.0, 0.0])                     # step 1: from θ0 = (0, 0) to (1, 0); c = 0, kept
    opt.step()
    assert torch.allclose(p.detach(), torch.tensor([1.0, 0.0]))
    p.grad = torch.tensor(second_grad)
    opt.step()
    return p.detach(), counts


def test_selective_projection_decay():
    torch = pytest.importorskip("torch")
    # the gradient (1, -5) disagrees with the way away from θ0 (c = -g · (1, 0) = -1 < 0) and the SGD step (0, 5)
    # grows the distance 1 -> 5: λ 1 projects it back to the previous distance (r = 4 / 5)
    p, counts = _spd_two_steps(torch, 1.0, [1.0, -5.0])
    assert torch.allclose(p, torch.tensor([0.0, 1.0]))
    assert counts == {"steps": 2, "checked": 2, "pulled_back": 1}
    p, _ = _spd_two_steps(torch, 1.25, [1.0, -5.0])         # λ 1.25: (0, 5) - 1.25 · 0.8 · (0, 5) = (0, 0)
    assert torch.allclose(p, torch.tensor([0.0, 0.0]), atol=1e-6)
    # the gradient agrees (c = -(-1) · 1 = 1 > 0): the step (2, 0) stands
    p, counts = _spd_two_steps(torch, 1.0, [-1.0, 0.0])
    assert torch.allclose(p, torch.tensor([2.0, 0.0])) and counts["pulled_back"] == 0


def test_spd_under_an_lr_scheduler():
    """The trainer builds its LR scheduler after the optimiser: torch wraps optimizer.step through __func__."""
    torch = pytest.importorskip("torch")
    p = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.SGD([p], lr=1.0)
    counts = ink9um_job.selective_projection_decay(opt, [p], 1.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    p.grad = torch.tensor([-1.0, 0.0])
    opt.step()
    sched.step()
    assert counts["steps"] == 1 and torch.allclose(p.detach(), torch.tensor([1.0, 0.0]))
