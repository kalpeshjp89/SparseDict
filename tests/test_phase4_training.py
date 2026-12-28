"""Roadmap Phase 4 trainer and real-pair builder."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import torch
from PIL import Image

from experiments import train_phase4 as p4
from models.moe_topk_restorer import MasterMoETopKRestorer

TINY = {"d": 16, "atoms_per_expert": 8, "top_k": 4, "noise_std": 0.0,
        "aux_weight": 0.01, "entropy_kappa": 0.1, "global_context_dim": 8}


def _image(path: Path, value: int, size=(48, 48), smooth: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = torch.rand(size[1], size[0], 3, generator=torch.Generator().manual_seed(value))
    if smooth:  # photo-like low-frequency content, so a resized copy stays similar
        coarse = torch.rand(1, 3, 6, 6, generator=torch.Generator().manual_seed(value))
        pixels = torch.nn.functional.interpolate(coarse, size=(size[1], size[0]), mode="bilinear",
                                                 align_corners=False)[0].permute(1, 2, 0)
    Image.fromarray(pixels.mul(255).byte().numpy()).save(path)


def _fixture(tmp_path: Path) -> dict[str, Path]:
    clean = tmp_path / "clean"
    rows = ["image_path,task"]
    for index in range(4):
        _image(clean / f"{index}.png", index)
        rows += [f"{clean / f'{index}.png'},{task}" for task in ("sr2", "sr3", "denoise25", "derain", "dehaze")]
    synthetic = tmp_path / "train.csv"
    synthetic.write_text("\n".join(rows) + "\n")
    paired_rows = ["image_path,low_quality_path,task"]
    for index in range(3):
        _image(tmp_path / "rain" / "target" / f"{index}.png", 100 + index)
        _image(tmp_path / "rain" / "input" / f"{index}.png", 200 + index)
        paired_rows.append(f"{tmp_path / 'rain' / 'target' / f'{index}.png'},"
                           f"{tmp_path / 'rain' / 'input' / f'{index}.png'},derain")
    paired = tmp_path / "pairs.csv"
    paired.write_text("\n".join(paired_rows) + "\n")
    init = tmp_path / "init.pt"
    torch.manual_seed(0)
    torch.save({"model_state_dict": MasterMoETopKRestorer(**TINY).state_dict(), "model_config": TINY}, init)
    return {"synthetic": synthetic, "paired": paired, "init": init}


def _argv(files: dict[str, Path], output: Path, *extra: str) -> list[str]:
    return [
        "--init-checkpoint", str(files["init"]),
        "--train-manifest", str(files["synthetic"]), "--validation-manifest", str(files["synthetic"]),
        "--paired-train-manifest", str(files["paired"]), "--paired-validation-manifest", str(files["paired"]),
        "--output-dir", str(output), "--patch-size", "24", "--batch-size", "2", "--accum", "2",
        "--total-steps", "6", "--warmup-steps", "2", "--validate-every", "3",
        "--validation-per-group", "1", "--checkpoint-every", "1", "--log-every", "2",
        "--num-workers", "0", "--device", "cpu", "--abort-after-steps", "1000", *extra,
    ]


# --- schedule / EMA / augmentation ----------------------------------------

def test_learning_rate_warmup_then_cosine_to_floor() -> None:
    lr = [p4.learning_rate_at(s, 100, 10, 2e-4, 1e-6) for s in range(100)]
    assert math.isclose(lr[0], 2e-5) and math.isclose(lr[9], 2e-4)
    assert all(a >= b for a, b in zip(lr[9:], lr[10:]))
    assert math.isclose(p4.learning_rate_at(100, 100, 10, 2e-4, 1e-6), 1e-6)
    mid = p4.learning_rate_at(55, 100, 10, 2e-4, 1e-6)
    assert math.isclose(mid, 1e-6 + 0.5 * (2e-4 - 1e-6))


def test_ema_update_matches_formula_and_copies_frozen() -> None:
    model, ema = torch.nn.Linear(3, 2), torch.nn.Linear(3, 2)
    model.bias.requires_grad_(False)
    before = ema.weight.detach().clone()
    p4.ema_update(ema, model, 0.9)
    assert torch.allclose(ema.weight, 0.9 * before + 0.1 * model.weight)
    assert torch.equal(ema.bias, model.bias)
    assert p4.ema_decay_at(0, 0.999) < 0.2 and p4.ema_decay_at(10**6, 0.999) == 0.999


def test_dihedral_ops_are_the_eight_symmetries_and_keep_pairs_aligned() -> None:
    image = torch.arange(2 * 4 * 4, dtype=torch.float32).view(2, 4, 4)
    outputs = {tuple(p4.dihedral(image, op).flatten().tolist()) for op in range(8)}
    assert len(outputs) == 8
    # an SR pair stays aligned: downsample-then-transform == transform-then-downsample
    low = torch.nn.functional.avg_pool2d(image.unsqueeze(0), 2).squeeze(0)
    for op in range(8):
        transformed = torch.nn.functional.avg_pool2d(p4.dihedral(image, op).unsqueeze(0), 2).squeeze(0)
        assert torch.equal(transformed, p4.dihedral(low, op))


def test_micro_batches_are_single_task_deterministic_and_use_real_pairs(tmp_path: Path) -> None:
    from data.universal_loader import UniversalRestorationDataset

    files = _fixture(tmp_path)
    synthetic = UniversalRestorationDataset(files["synthetic"], 24, 1)
    paired = UniversalRestorationDataset(files["paired"], 24, 2)
    batches = p4.MicroBatches(synthetic, paired, 3, 0.7, seed=5)
    seen_real = seen_synthetic_derain = 0
    for k in range(60):
        batch = batches[k]
        scale = batch["scale"]
        assert batch["low_quality"].shape == (3, 3, 24 // scale, 24 // scale)
        assert batch["clean"].shape == (3, 3, 24, 24)
        if batch["task"] == "derain":
            seen_real += batch["real"]
            seen_synthetic_derain += not batch["real"]
        else:
            assert not batch["real"]
    assert seen_real > 0 and seen_synthetic_derain > 0
    again = p4.MicroBatches(synthetic, paired, 3, 0.7, seed=5)[17]
    assert torch.equal(again["low_quality"], batches[17]["low_quality"])
    assert again["task"] == batches[17]["task"]


# --- trainer end to end ---------------------------------------------------

def test_trainer_runs_exports_ema_checkpoint_and_freezes_dictionary(tmp_path: Path) -> None:
    from experiments.eval_benchmarks import load_model

    files = _fixture(tmp_path)
    output = tmp_path / "run"
    assert p4.main(_argv(files, output)) == 0
    status = json.loads((output / "trainer_status.json").read_text())
    assert status["status"] == "completed" and status["global_step"] == 6
    history = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert [record["global_step"] for record in history] == [0, 3, 6]
    assert {"derain", "derain_real", "sr2"} <= set(history[-1]["groups"])
    model, report = load_model(output / "best_ema.pt", torch.device("cpu"))
    assert report["missing_keys"] == [] and report["unexpected_keys"] == []
    final = torch.load(output / "final_ema.pt", map_location="cpu", weights_only=False)
    start = torch.load(files["init"], map_location="cpu", weights_only=False)["model_state_dict"]
    assert torch.equal(final["model_state_dict"]["dual_domain.dictionary"], start["dual_domain.dictionary"])
    assert not torch.equal(final["model_state_dict"]["fusion.weight"], start["fusion.weight"])
    assert final["inference_config"] == {"active_experts": 1}


def test_pause_and_resume_is_bit_identical_to_one_run(tmp_path: Path) -> None:
    files = _fixture(tmp_path)
    straight, split = tmp_path / "straight", tmp_path / "split"
    assert p4.main(_argv(files, straight, "--active-experts", "2")) == 0
    # pause after the first step (any positive minute budget trips after a step)
    assert p4.main(_argv(files, split, "--active-experts", "2", "--stop-after-minutes", "1e-9")) == 3
    assert json.loads((split / "trainer_status.json").read_text())["status"] == "paused"
    assert p4.main(_argv(files, split, "--active-experts", "2")) == 0
    a = torch.load(straight / "final_ema.pt", map_location="cpu", weights_only=False)["model_state_dict"]
    b = torch.load(split / "final_ema.pt", map_location="cpu", weights_only=False)["model_state_dict"]
    assert all(torch.equal(a[key], b[key]) for key in a)


def test_resume_with_changed_settings_or_corrupt_checkpoint_fails_loudly(tmp_path: Path) -> None:
    files = _fixture(tmp_path)
    output = tmp_path / "run"
    assert p4.main(_argv(files, output, "--stop-after-minutes", "1e-9")) == 3
    metrics_before = (output / "metrics.jsonl").read_text()
    assert p4.main(_argv(files, output, "--learning-rate", "1e-3")) == 2
    assert json.loads((output / "trainer_status.json").read_text())["status"] == "resume_failed"
    (output / "latest.pt").write_bytes(b"not a checkpoint")
    assert p4.main(_argv(files, output)) == 2
    assert (output / "metrics.jsonl").read_text() == metrics_before  # logs never wiped


def test_validation_guard_aborts_a_degrading_run(tmp_path: Path) -> None:
    files = _fixture(tmp_path)
    output = tmp_path / "run"
    code = p4.main(_argv(files, output, "--learning-rate", "5.0", "--warmup-steps", "0",
                         "--abort-after-steps", "3", "--abort-drop-db", "0.0"))
    status = json.loads((output / "trainer_status.json").read_text())
    if code == 4:
        assert status["status"] == "aborted"
    else:  # a huge lr can also blow up; either way the run must not report success
        assert code != 0 or status["status"] != "completed"


def test_probe_reports_each_batch_size(tmp_path: Path) -> None:
    files = _fixture(tmp_path)
    output = tmp_path / "probe"
    argv = _argv(files, output, "--probe-batch-sizes", "1", "2", "--probe-experts", "1", "--probe-steps", "1")
    assert p4.main(argv) == 0
    results = json.loads((output / "probe.json").read_text())["results"]
    assert set(results) == {"experts1_batch1", "experts1_batch2"}
    assert all(item["ok"] and item["patches_per_second"] > 0 for item in results.values())


# --- real-pair builder ----------------------------------------------------

def test_token_chunking_gives_the_same_outputs_and_gradients() -> None:
    import copy
    torch.manual_seed(0)
    plain = MasterMoETopKRestorer(**TINY)
    plain.dual_domain.spatial_router.noise_std = 0.0
    plain.train()
    chunked = copy.deepcopy(plain)
    p4.enable_token_chunking(chunked, 256)  # 16x16 image, batch 2 -> several chunks
    image, target = torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32)
    for experts in (1, 2):
        grads = []
        for net in (plain, chunked):
            net.dual_domain.spatial_router.active_experts = experts
            net.zero_grad(set_to_none=True)
            prediction, losses, _ = net(image, reference=target, scale_factor=1, return_details=True)
            (losses["charbonnier"] + 0.1 * losses["gradient_difference"] + losses["load_balance"]).backward()
            grads.append((prediction.detach(),
                          [q.grad.clone() for q in net.parameters() if q.grad is not None]))
        (p0, g0), (p1, g1) = grads
        assert torch.allclose(p0, p1, atol=1e-6)
        assert len(g0) == len(g1) and all(torch.allclose(a, b, atol=1e-6) for a, b in zip(g0, g1))
    with torch.no_grad():
        assert torch.allclose(plain(image)[0], chunked(image)[0], atol=1e-6)
    assert set(plain.state_dict()) == set(chunked.state_dict())
    p4.enable_token_chunking(chunked, 0)
    assert "_mixture" not in chunked.dual_domain.__dict__


def test_pair_builder_matches_drops_test_copies_and_splits_by_clean_group(tmp_path: Path) -> None:
    from scripts.make_phase4_pairs import main

    data_root = tmp_path / "datasets"
    # benchmark: Rain100L with one test pair
    _image(data_root / "Outdoor-Rain" / "test" / "Rain100L" / "target" / "1.png", 900, smooth=True)
    _image(data_root / "Outdoor-Rain" / "test" / "Rain100L" / "input" / "1.png", 901)
    train = data_root / "Outdoor-Rain" / "train"
    for index in range(10):
        _image(train / "target" / f"{index}.png", 300 + index)
        _image(train / "input" / f"{index}.png", 400 + index)
    # an exact copy of the test clean image and a resized copy
    (train / "target" / "leak.png").write_bytes(
        (data_root / "Outdoor-Rain" / "test" / "Rain100L" / "target" / "1.png").read_bytes())
    _image(train / "input" / "leak.png", 500)
    with Image.open(data_root / "Outdoor-Rain" / "test" / "Rain100L" / "target" / "1.png") as image:
        image.resize((96, 96), Image.BICUBIC).save(train / "target" / "near.png")
    _image(train / "input" / "near.png", 501)
    _image(train / "input" / "orphan.png", 502)
    out = tmp_path / "pairs"
    assert main([
        "--source", "derain", str(train / "input"), str(train / "target"),
        "--data-root", str(data_root), "--test-sets", "rain100l",
        "--train-output", str(out / "train.csv"), "--validation-output", str(out / "val.csv"),
        "--stats-output", str(out / "stats.json"), "--validation-fraction", "0.2",
    ]) == 0
    stats = json.loads((out / "stats.json").read_text())
    source = next(iter(stats["sources"].values()))
    assert source["pairs"] == 12 and source["unmatched_degraded"] == 1
    assert source["dropped_exact_test_match"] == 1 and source["dropped_near_test_match"] == 1
    assert source["kept"] == 10
    with (out / "train.csv").open(newline="") as handle:
        train_rows = list(csv.DictReader(handle))
    with (out / "val.csv").open(newline="") as handle:
        val_rows = list(csv.DictReader(handle))
    assert len(train_rows) == 8 and len(val_rows) == 2
    assert not {r["image_path"] for r in train_rows} & {r["image_path"] for r in val_rows}
    assert all(Path(r["low_quality_path"]).name == Path(r["image_path"]).name for r in train_rows)


# --- pilot gate / win-loss table -----------------------------------------

def _bench(values: dict[str, float]) -> dict:
    datasets: dict = {}
    for cell, psnr in values.items():
        dataset, task = cell.split("/")
        datasets.setdefault(dataset, {"tasks": {}})["tasks"][task] = {"psnr": psnr}
    return {"datasets": datasets}


def test_gate_and_table(tmp_path: Path) -> None:
    from experiments.phase4_compare import cells, gate, main

    base = {"rain100l/derain": 25.6, "rain100h/derain": 13.6, "sots_outdoor/dehaze": 20.2, "cbsd68/sr2": 29.7}
    frozen = {**base, "sots_outdoor/dehaze": 21.7}
    good = {"rain100l/derain": 27.0, "rain100h/derain": 15.0, "sots_outdoor/dehaze": 22.5, "cbsd68/sr2": 29.6}
    assert gate(good, frozen, base)["passed"]  # sr2 -0.1 dB is within the 0.15 tolerance
    bad_cell = {**good, "cbsd68/sr2": 29.4}
    result = gate(bad_cell, frozen, base)
    assert not result["passed"] and result["worst_cell"] == "cbsd68/sr2"
    no_real_gain = {**good, "rain100h/derain": 13.5}
    assert not gate(no_real_gain, frozen, base)["checks"]["real_pairs_above_floor"]
    assert cells(_bench(good)) == good
    paths = {}
    for name, values in (("cand", good), ("baseline", base), ("decayed_frozen", frozen)):
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(json.dumps(_bench(values)))
    argv = ["--candidate", str(paths["cand"]), "--reference", f"baseline={paths['baseline']}",
            "--reference", f"decayed_frozen={paths['decayed_frozen']}", "--gate",
            "--output", str(tmp_path / "out.json")]
    assert main(argv) == 0
    out = json.loads((tmp_path / "out.json").read_text())
    assert out["wins_vs_baseline"] == 3 and out["cells_vs_baseline"] == 4
    paths["cand"].write_text(json.dumps(_bench(bad_cell)))
    assert main(argv) == 1
