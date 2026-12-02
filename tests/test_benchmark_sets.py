"""Benchmark sets keep only clean ground truth and pair real degradations;
the harness runs end to end on a tiny checkpoint."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from evaluation.benchmark_sets import load_benchmark_set, paired_set, synthetic_set


def _img(path: Path, size=(40, 32), value=128) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (value, value // 2, 255 - value)).save(path)
    return path


@pytest.fixture()
def data_root(tmp_path: Path) -> Path:
    root = tmp_path / "datasets"
    # CBSD68: clean PNG + JPEG copy + noisy copies (the old harness counted all 8 folders).
    cbsd = root / "CBSD68" / "CBSD68-dataset-master" / "CBSD68"
    for i in range(3):
        _img(cbsd / "original_png" / f"{i}.png", value=10 * i)
        _img(cbsd / "original" / f"{i}.jpg", value=10 * i)
        for sigma in (5, 15, 50):
            _img(cbsd / f"noisy{sigma}" / f"{i}.png", value=10 * i + 1)
    # SOTS: indoor clear 1400 with hazy 1400_1/1400_2, outdoor 0001 with hazy 0001_0.8_0.2.
    _img(root / "SOTS" / "indoor" / "clear" / "1400.png", value=50)
    _img(root / "SOTS" / "indoor" / "hazy" / "1400_1.png", value=200)
    _img(root / "SOTS" / "indoor" / "hazy" / "1400_2.png", value=210)
    _img(root / "SOTS" / "outdoor" / "clear" / "0001.png", size=(44, 36), value=60)
    _img(root / "SOTS" / "outdoor" / "hazy" / "0001_0.8_0.2.jpg", value=220)
    _img(root / "SOTS" / "outdoor" / "hazy" / "9999_0.8_0.2.jpg", value=220)  # no GT
    # Rain100L with rain-/norain- names.
    for i in (1, 2):
        _img(root / "Outdoor-Rain" / "test" / "Rain100L" / "input" / f"rain-{i:03d}.png", value=230)
        _img(root / "Outdoor-Rain" / "test" / "Rain100L" / "target" / f"norain-{i:03d}.png", value=70)
    # Urban100 HR plus a stray LR file.
    _img(root / "Urban100" / "img_001.png", value=90)
    _img(root / "Urban100" / "img_002.png", value=95)
    _img(root / "Urban100" / "img_001_LR.png", value=90)
    return root


def test_cbsd68_uses_one_clean_folder_only(data_root: Path) -> None:
    bench = synthetic_set("cbsd68", data_root)
    assert len(bench) == 3
    assert all(path.parent.name == "original_png" for path in bench.targets)


def test_sots_synthetic_excludes_hazy_copies(data_root: Path) -> None:
    bench = synthetic_set("sots", data_root)
    assert sorted(path.name for path in bench.targets) == ["0001.png", "1400.png"]


def test_urban100_drops_low_resolution_copies(data_root: Path) -> None:
    bench = synthetic_set("urban100", data_root)
    assert sorted(path.name for path in bench.targets) == ["img_001.png", "img_002.png"]


def test_sots_pairs_hazy_inputs_with_clear_ground_truth(data_root: Path) -> None:
    indoor = paired_set("sots_indoor", data_root)
    assert indoor.task == "dehaze"
    assert [(t.name, i.name) for t, i in zip(indoor.targets, indoor.inputs)] == [
        ("1400.png", "1400_1.png"), ("1400.png", "1400_2.png"),
    ]
    outdoor = paired_set("sots_outdoor", data_root)
    assert [(t.name, i.name) for t, i in zip(outdoor.targets, outdoor.inputs)] == [
        ("0001.png", "0001_0.8_0.2.jpg"),
    ]
    assert any("unmatched_inputs=1" in note for note in outdoor.notes)


def test_rain100_pairs_rain_and_norain_names(data_root: Path) -> None:
    bench = paired_set("rain100l", data_root)
    assert bench.task == "derain"
    assert [(t.name, i.name) for t, i in zip(bench.targets, bench.inputs)] == [
        ("norain-001.png", "rain-001.png"), ("norain-002.png", "rain-002.png"),
    ]


def test_fingerprint_is_stable_and_sensitive(data_root: Path) -> None:
    first = synthetic_set("cbsd68", data_root).fingerprint(data_root)
    assert first == synthetic_set("cbsd68", data_root).fingerprint(data_root)
    _img(data_root / "CBSD68" / "CBSD68-dataset-master" / "CBSD68" / "original_png" / "3.png")
    assert first != synthetic_set("cbsd68", data_root).fingerprint(data_root)


def test_missing_sets_raise_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_benchmark_set("rain100h", tmp_path)


def test_harness_runs_end_to_end_on_tiny_checkpoint(data_root: Path, tmp_path: Path) -> None:
    from experiments.eval_benchmarks import main
    from models.moe_topk_restorer import MasterMoETopKRestorer

    config = {"d": 16, "atoms_per_expert": 8, "top_k": 4, "noise_std": 0.0,
              "aux_weight": 0.01, "entropy_kappa": 0.1, "global_context_dim": 8}
    torch.manual_seed(0)
    model = MasterMoETopKRestorer(**config)
    checkpoint = tmp_path / "tiny.pt"
    torch.save({"model_state_dict": model.state_dict(), "model_config": config}, checkpoint)
    output = tmp_path / "summary.json"
    code = main([
        "--checkpoint", str(checkpoint), "--data-root", str(data_root), "--output", str(output),
        "--device", "cpu", "--iterations", "1", "--skip-flops",
        "--tasks", "sr2", "denoise25", "dehaze", "derain",
        "--datasets", "cbsd68", "sots_indoor", "rain100l", "rain100h",
    ])
    assert code == 0
    summary = json.loads(output.read_text())
    assert summary["load_report"]["missing_keys"] == []
    assert summary["load_report"]["model_config"]["atoms_per_expert"] == 8
    cbsd = summary["datasets"]["cbsd68"]
    assert cbsd["num_images"] == 3 and set(cbsd["tasks"]) == {"sr2", "denoise25", "dehaze", "derain"}
    for metrics in cbsd["tasks"].values():
        assert {"psnr", "psnr_y", "ssim", "ssim_rgb", "latency_ms"} <= set(metrics)
        assert 0.0 <= metrics["ssim"] <= 1.0
    assert set(summary["datasets"]["sots_indoor"]["tasks"]) == {"dehaze"}
    assert set(summary["datasets"]["rain100l"]["tasks"]) == {"derain"}
    assert "error" in summary["datasets"]["rain100h"]


def test_load_model_rejects_mismatched_architecture(tmp_path: Path) -> None:
    from experiments.eval_benchmarks import load_model
    from models.moe_topk_restorer import MasterMoETopKRestorer

    model = MasterMoETopKRestorer(d=16, atoms_per_expert=8, top_k=4, global_context_dim=8)
    checkpoint = tmp_path / "no_config.pt"
    torch.save({"model_state_dict": model.state_dict()}, checkpoint)  # no model_config
    with pytest.raises(RuntimeError, match="does not match"):
        load_model(checkpoint, torch.device("cpu"))
