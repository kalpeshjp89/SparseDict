"""Roadmap TODO 1.3: the dehaze diagnostic runs end to end and reports every
requested quantity, on synthetic haze and on real SOTS-style pairs."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image

from experiments.diagnose_dehaze import dark_channel_transmission, main
from models.moe_topk_restorer import MasterMoETopKRestorer


def _checkpoint(tmp_path: Path, name: str, seed: int) -> Path:
    config = {"d": 16, "atoms_per_expert": 8, "top_k": 4, "noise_std": 0.0,
              "aux_weight": 0.01, "entropy_kappa": 0.1, "global_context_dim": 16}
    torch.manual_seed(seed)
    path = tmp_path / name
    torch.save({"model_state_dict": MasterMoETopKRestorer(**config).state_dict(), "model_config": config}, path)
    return path


def _check_report(report: dict) -> None:
    for result in report["checkpoints"].values():
        for key in ("psnr", "ssim", "psnr_input", "psnr_train_patch", "gate_active_textured_hazy",
                    "gate_active_flat_hazy", "k_hazy", "v_global_norm_hazy", "film_gamma_std_hazy"):
            assert key in result, key
        assert abs(sum(result["routing_hazy"].values()) - 1.0) < 1e-4
        assert abs(sum(result["branch_share_full"].values()) - 1.0) < 1e-4
    assert report["findings"]


def test_diagnostic_on_synthetic_haze_compares_checkpoints(tmp_path: Path) -> None:
    first, second = _checkpoint(tmp_path, "pre.pt", 0), _checkpoint(tmp_path, "post.pt", 1)
    output = tmp_path / "diag.json"
    assert main(["--checkpoints", str(first), str(second), "--synthetic", "--count", "2",
                 "--size", "48", "--train-patch", "24", "--device", "cpu", "--output", str(output)]) == 0
    report = json.loads(output.read_text())
    assert report["data"]["source"] == "synthetic_random"
    assert set(report["checkpoints"]) == {"pre.pt", "post.pt"}
    assert 0.6 <= report["data"]["known_transmission"]["min"] <= report["data"]["known_transmission"]["max"] <= 0.9
    _check_report(report)
    assert any("post.pt vs pre.pt" in line for line in report["findings"])


def test_diagnostic_prefers_real_sots_pairs(tmp_path: Path) -> None:
    root = tmp_path / "datasets"
    for index in range(2):
        for folder, stem, value in (("clear", f"{index:04d}", 60), ("hazy", f"{index:04d}_0.8_0.2", 200)):
            path = root / "SOTS" / "outdoor" / folder / f"{stem}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (50, 40), (value, value, value - 20)).save(path)
    output = tmp_path / "diag.json"
    assert main(["--checkpoints", str(_checkpoint(tmp_path, "m.pt", 0)), "--data-root", str(root),
                 "--count", "2", "--size", "32", "--train-patch", "16", "--device", "cpu",
                 "--output", str(output)]) == 0
    report = json.loads(output.read_text())
    assert report["data"]["source"] == "real_sots_pairs"
    _check_report(report)


def test_dark_channel_transmission_is_lower_for_hazier_images() -> None:
    clean = torch.rand(3, 32, 32) * 0.5
    light = clean * 0.9 + 0.1
    heavy = clean * 0.5 + 0.5
    assert dark_channel_transmission(heavy).mean() < dark_channel_transmission(light).mean()
