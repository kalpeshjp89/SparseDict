"""Roadmap Phase 3 training-side fixes: defaults reproduce run 4, switches work,
and the ablation runner produces one comparable row per variant."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from data.degradations import synthesize
from data.universal_loader import UniversalRestorationDataset
from models.modules.entropy_gate import EntropyGate
from models.moe_topk_restorer import MasterMoETopKRestorer

TINY = {"d": 16, "atoms_per_expert": 8, "top_k": 4, "noise_std": 0.0,
        "aux_weight": 0.01, "entropy_kappa": 0.1, "global_context_dim": 8}


def _generator(seed: int = 3) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


# --- depth-dependent haze -------------------------------------------------

def test_default_haze_is_unchanged_and_explicit_uniform_matches() -> None:
    clean = torch.rand(3, 32, 40, generator=_generator(0))
    legacy = synthesize(clean, "dehaze", _generator())
    assert torch.equal(legacy, synthesize(clean, "dehaze", _generator(), "uniform"))
    generator = _generator()
    atmosphere = 0.8 + 0.2 * torch.rand((3, 1, 1), generator=generator)
    transmission = 0.65 + 0.25 * torch.rand((), generator=generator)
    assert torch.equal(legacy, clean * transmission + atmosphere * (1 - transmission))


def test_depth_haze_is_heavier_spatially_varying_and_reproducible() -> None:
    clean = torch.full((3, 64, 64), 0.2)
    depth = synthesize(clean, "dehaze", _generator(), "depth")
    assert depth.shape == clean.shape and 0 <= depth.min() and depth.max() <= 1
    assert torch.equal(depth, synthesize(clean, "dehaze", _generator(), "depth"))
    # far (top) rows are hazier than near (bottom) rows
    assert depth[:, :8].mean() > depth[:, -8:].mean()
    # the per-pixel haze varies, unlike the homogeneous model
    uniform = synthesize(clean, "dehaze", _generator(), "uniform")
    assert depth.mean(0).std() > 10 * uniform.mean(0).std()
    hazier = [synthesize(clean, "dehaze", _generator(seed), "depth").mean() for seed in range(20)]
    lighter = [synthesize(clean, "dehaze", _generator(seed), "uniform").mean() for seed in range(20)]
    assert sum(hazier) / 20 > sum(lighter) / 20


def test_mixed_haze_uses_both_models_and_other_tasks_ignore_it() -> None:
    clean = torch.full((3, 32, 32), 0.3)
    spatial_std = {round(float(synthesize(clean, "dehaze", _generator(seed), "mixed").mean(0).std()) > 1e-4)
                   for seed in range(16)}
    assert spatial_std == {False, True}
    for task in ("denoise25", "jpeg", "lowlight"):
        assert torch.equal(synthesize(clean, task, _generator(), "depth"), synthesize(clean, task, _generator()))
    with pytest.raises(ValueError):
        synthesize(clean, "dehaze", _generator(), "fog")


def test_loader_passes_haze_model(tmp_path: Path) -> None:
    image = tmp_path / "a.png"
    Image.new("RGB", (40, 40), (50, 60, 70)).save(image)
    manifest = tmp_path / "m.csv"
    manifest.write_text(f"image_path,task\n{image},dehaze\n")
    uniform = UniversalRestorationDataset(manifest, patch_size=16, seed=1)[0].low_quality
    depth = UniversalRestorationDataset(manifest, patch_size=16, seed=1, haze_model="depth")[0].low_quality
    assert not torch.equal(uniform, depth)
    with pytest.raises(ValueError):
        UniversalRestorationDataset(manifest, haze_model="fog")


# --- entropy gate straight-through ----------------------------------------

def _gate_pass(ste: float) -> tuple[torch.Tensor, EntropyGate]:
    torch.manual_seed(0)
    gate = EntropyGate(channels=8, vocab_size=16, kappa=0.1)
    gate.ste_temperature = ste
    gate.train()
    features = torch.randn(2, 40, 8, requires_grad=True)
    result = gate(features)
    result.output.square().mean().backward()
    return result.output.detach(), gate


def test_gate_ste_keeps_forward_values_and_adds_vocab_gradient() -> None:
    hard_output, hard_gate = _gate_pass(0.0)
    ste_output, ste_gate = _gate_pass(1.0)
    assert torch.allclose(hard_output, ste_output, atol=1e-6)
    hard_grad = hard_gate.vocab_proj.weight.grad
    assert hard_grad is None or float(hard_grad.abs().sum()) == 0.0
    assert float(ste_gate.vocab_proj.weight.grad.abs().sum()) > 0.0
    assert set(hard_gate.state_dict()) == set(ste_gate.state_dict())


def test_gate_ste_is_inactive_in_eval() -> None:
    gate = EntropyGate(channels=8, vocab_size=16)
    gate.ste_temperature = 1.0
    gate.train()
    gate(torch.randn(1, 20, 8))  # initialise running statistics
    gate.eval()
    features = torch.randn(1, 20, 8, requires_grad=True)
    gate(features).output.sum().backward()
    assert gate.vocab_proj.weight.grad is None


# --- trainer config and evaluator routing ---------------------------------

def _trainer_args(**overrides):
    from experiments import train_universal

    parser_argv = ["--phase", "fine_tune", "--train-manifest", "x", "--validation-manifest", "y",
                   "--output-dir", "z"]
    namespace = {"fine_tune_active_experts": 1, "entropy_gate_ste_temperature": 0.0,
                 "haze_model": "uniform", "coherence_smooth_max_weight": 0.0,
                 "coherence_smooth_max_temperature": 0.005}
    namespace.update(overrides)
    return train_universal, parser_argv, namespace


def test_training_config_only_records_non_default_fixes(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    train_universal, _, fixes = _trainer_args()
    manifest = tmp_path / "m.csv"
    manifest.write_text("image_path,task\n")
    base = dict(
        phase="fine_tune", train_manifest=manifest, validation_manifest=manifest,
        init_checkpoint=None, dictionary_checkpoint=None, steps_per_epoch=1, patch_size=16,
        validation_samples_per_task=1, learning_rate=1e-3, warmup_epochs=0, gdl_weight=0.1,
        coherence_weight=0.0, coherence_target=0.2, coherence_adaptive="off",
        coherence_lagrangian_threshold=0.18, coherence_lagrangian_gain=15.0,
        coherence_squeeze=False, coherence_squeeze_threshold=0.195, coherence_squeeze_steps=1,
        coherence_squeeze_lr=0.005, mu_check_steps=25, weight_decay=0.0,
        freeze_dictionary_epochs=0, dictionary_lr_scale=1.0, monotonic_eps_psnr=0.0,
        monotonic_eps_ssim=0.0, monotonic_mode="eps", normalize_task_losses=True,
        fine_tune_jitter_steps=0, entropy_kappa=0.1, global_context_dim=0,
        collapsed_aux_weight=0.05, collapsed_expert_threshold=0.45, checkpoint_every_steps=1,
        log_every_steps=1, seed=0, dim=16, atoms_per_expert=8, top_k=4, logit_jitter=0.1,
        aux_weight=0.01,
    )
    default = train_universal._training_config(SimpleNamespace(**base, **fixes))
    assert not set(train_universal.TRAINING_FIX_DEFAULTS) & set(default)
    changed = train_universal._training_config(
        SimpleNamespace(**base, **{**fixes, "fine_tune_active_experts": 2, "haze_model": "mixed"})
    )
    assert changed["fine_tune_active_experts"] == 2 and changed["haze_model"] == "mixed"
    assert "entropy_gate_ste_temperature" not in changed


def test_evaluator_applies_saved_active_experts(tmp_path: Path) -> None:
    from experiments.eval_benchmarks import load_model

    model = MasterMoETopKRestorer(**TINY)
    old, new = tmp_path / "old.pt", tmp_path / "new.pt"
    torch.save({"model_state_dict": model.state_dict(), "model_config": TINY}, old)
    torch.save({"model_state_dict": model.state_dict(), "model_config": TINY,
                "inference_config": {"active_experts": 2}}, new)
    loaded_old, report_old = load_model(old, torch.device("cpu"))
    loaded_new, report_new = load_model(new, torch.device("cpu"))
    assert loaded_old.dual_domain.spatial_router.active_experts == 1 and report_old["active_experts"] == 1
    assert loaded_new.dual_domain.spatial_router.active_experts == 2 and report_new["active_experts"] == 2


# --- end-to-end runner -----------------------------------------------------

def _image(path: Path, value: int, size=(48, 48)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = torch.rand(size[1], size[0], 3, generator=_generator(value)).mul(255).byte().numpy()
    Image.fromarray(pixels).save(path)


def test_ablation_runner_end_to_end(tmp_path: Path) -> None:
    from experiments.run_ablations import main

    train_dir = tmp_path / "train"
    rows = ["image_path,task"]
    for index in range(3):
        _image(train_dir / f"{index}.png", index)
        rows += [f"{train_dir / f'{index}.png'},{task}" for task in ("sr2", "denoise25", "dehaze")]
    manifest = tmp_path / "train.csv"
    manifest.write_text("\n".join(rows) + "\n")
    data_root = tmp_path / "datasets"
    for index in range(2):
        _image(data_root / "SOTS" / "outdoor" / "clear" / f"{index:04d}.png", 10 + index)
        _image(data_root / "SOTS" / "outdoor" / "hazy" / f"{index:04d}_0.8_0.2.png", 20 + index)
    torch.manual_seed(0)
    init, decayed = tmp_path / "e40.pt", tmp_path / "decayed.pt"
    for path in (init, decayed):
        torch.save({"model_state_dict": MasterMoETopKRestorer(**TINY).state_dict(), "model_config": TINY}, path)
    output = tmp_path / "ablations"
    argv = [
        "--variants", "baseline", "top2", "decayed_frozen",
        "--init-checkpoint", str(init), "--decayed-checkpoint", str(decayed),
        "--train-manifest", str(manifest), "--validation-manifest", str(manifest),
        "--data-root", str(data_root), "--output-root", str(output),
        "--epochs", "1", "--steps-per-epoch", "9", "--patch-size", "16",
        "--validation-samples-per-task", "1", "--checkpoint-every-steps", "5",
        "--eval-datasets", "sots_outdoor", "--eval-tasks", "dehaze", "--eval-max-images", "2",
        "--device", "cpu",
    ]
    assert main(argv) == 0
    with (output / "ablation_summary.csv").open(newline="") as handle:
        table = {row["variant"]: row for row in csv.DictReader(handle)}
    assert set(table) == {"baseline", "top2", "decayed_frozen"}
    assert table["top2"]["active_experts"] == "2" and table["baseline"]["active_experts"] == "1"
    assert table["baseline"]["delta_val_psnr"] == "0.0"
    assert "sots_outdoor/dehaze/psnr" in table["baseline"]
    top2 = torch.load(output / "top2" / "latest.pt", map_location="cpu", weights_only=False)
    assert top2["inference_config"] == {"active_experts": 2}
    assert top2["training_config"]["fine_tune_active_experts"] == 2
    frozen = torch.load(output / "decayed_frozen" / "latest.pt", map_location="cpu", weights_only=False)
    start = torch.load(decayed, map_location="cpu", weights_only=False)["model_state_dict"]
    key = "dual_domain.dictionary"
    assert torch.equal(frozen["model_state_dict"][key], start[key])
    # a second call skips finished variants and rebuilds the same table
    assert main(argv) == 0
    rows_again = json.loads((output / "ablation_summary.json").read_text())
    assert [row["variant"] for row in rows_again] == ["baseline", "top2", "decayed_frozen"]
