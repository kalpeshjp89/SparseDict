"""Universal Multi-Task Benchmarking Harness (Task 7.2c, roadmap TODO 1.1/1.2).

Evaluates a MasterMoETopKRestorer checkpoint and exports a summary JSON.

Benchmark sets (see ``evaluation/benchmark_sets.py``):

- Synthetic: ``urban100``, ``cbsd68``, ``sots`` - clean ground truth only
  (degraded copies such as CBSD68 ``noisy*`` or SOTS ``hazy`` are excluded);
  every task's input is produced by ``data.degradations.synthesize``, the
  exact degradation used in training, with a fixed per-image seed.
- Paired (real degradations, the protocols papers report):
  ``sots_indoor``/``sots_outdoor`` (dehaze), ``rain100l``/``rain100h``
  (derain). Missing sets are recorded and skipped, not fatal.

Metrics (``evaluation/metrics.py``), on 8-bit-quantized images:
``psnr`` (RGB), ``psnr_y`` and ``ssim`` (BT.601 Y channel, standard 11x11
Gaussian SSIM), ``ssim_rgb``. SR tasks mod-crop the ground truth to the
scale and shave ``scale`` border pixels.

Baselines (SwinIR, Restormer, HAT-L) are recorded as "pending" until their
checkpoints are wired in (roadmap TODO 4.2).

Usage (Colab / local GPU):
    python experiments/eval_benchmarks.py \\
        --checkpoint /content/drive/MyDrive/SparseDict/phase7/stage_c_run4/best.pt \\
        --data-root /content/datasets \\
        --output results/benchmark_summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.degradations import DEGRADATION_PARAMETERS, TASK_SCALES, synthesize
from evaluation.benchmark_sets import PAIRED_SETS, SYNTHETIC_SETS, BenchmarkSet, load_benchmark_set
from evaluation.metrics import full_reference_metrics
from models.moe_topk_restorer import MasterMoETopKRestorer

TASKS = ["sr2", "sr3", "sr4", "denoise15", "denoise25", "denoise50",
         "derain", "dehaze", "jpeg"]
BASELINE_NAMES = ["SwinIR", "Restormer", "HAT-L"]
BENCHMARK_DATASETS = list(SYNTHETIC_SETS) + sorted(PAIRED_SETS)
EVAL_SEED = 2027
METRIC_KEYS = ("psnr", "psnr_y", "ssim", "ssim_rgb")
DEFAULT_MODEL_CONFIG = {
    "d": 64, "atoms_per_expert": 1024, "top_k": 16, "noise_std": 0.1,
    "aux_weight": 0.01, "entropy_kappa": 0.1, "global_context_dim": 0,
}


# ---------------------------------------------------------------------------
# Image I/O
# ---------------------------------------------------------------------------

def _to_tensor(img: Image.Image) -> torch.Tensor:
    rgb = img.convert("RGB")
    pixels = torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8).view(
        rgb.height, rgb.width, 3
    )
    return pixels.permute(2, 0, 1).contiguous().to(torch.float32).div_(255.0)


def _load(path: Path, max_side: int) -> torch.Tensor:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        width, height = rgb.size
        if max_side > 0 and max(width, height) > max_side:
            ratio = max_side / max(width, height)
            rgb = rgb.resize(
                (max(1, round(width * ratio)), max(1, round(height * ratio))), Image.BICUBIC
            )
        return _to_tensor(rgb)


def _mod_crop(image: torch.Tensor, scale: int) -> torch.Tensor:
    height, width = image.shape[-2:]
    return image[:, : height - height % scale, : width - width % scale]


def _center_crop_to(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
    top = (image.size(-2) - height) // 2
    left = (image.size(-1) - width) // 2
    return image[:, top : top + height, left : left + width]


def degrade(clean: torch.Tensor, task: str, seed: int = 0) -> torch.Tensor:
    """Training-identical degradation with a fixed seed (kept for callers)."""
    return synthesize(clean, task, torch.Generator(device="cpu").manual_seed(seed))


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(
    checkpoint_path: Path,
    device: torch.device,
    global_context_dim: int | None = None,
    allow_missing_keys: bool = False,
) -> tuple[MasterMoETopKRestorer, dict[str, Any]]:
    """Build the model from the checkpoint's own ``model_config`` and load it.

    Falls back to the historical defaults (plus ``global_context_dim``) for
    checkpoints without a saved config. Missing or shape-mismatched weights
    raise unless ``allow_missing_keys``: silently random layers would
    invalidate the benchmark.
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = dict(DEFAULT_MODEL_CONFIG)
    saved = ckpt.get("model_config")
    if isinstance(saved, dict):
        config.update({key: saved[key] for key in config if key in saved})
    if global_context_dim is not None:
        if isinstance(saved, dict) and saved.get("global_context_dim", global_context_dim) != global_context_dim:
            raise ValueError(
                f"--global-context-dim {global_context_dim} conflicts with the checkpoint's "
                f"model_config ({saved.get('global_context_dim')})"
            )
        config["global_context_dim"] = global_context_dim
    model = MasterMoETopKRestorer(**config).to(device)
    state = ckpt.get("model_state_dict")
    if state is None:
        raise ValueError(f"{checkpoint_path} has no model_state_dict")
    expected = model.state_dict()
    mismatched = [
        key for key, value in state.items()
        if key in expected and tuple(expected[key].shape) != tuple(value.shape)
    ]
    loadable = {key: value for key, value in state.items() if key not in mismatched}
    result = model.load_state_dict(loadable, strict=False)
    problems = {
        "missing_keys": list(result.missing_keys) + mismatched,
        "unexpected_keys": list(result.unexpected_keys),
    }
    if (problems["missing_keys"] or problems["unexpected_keys"]) and not allow_missing_keys:
        raise RuntimeError(f"checkpoint does not match the model: {problems}")
    # Checkpoints trained with top-2 Stage C routing record it here; older
    # checkpoints have no inference_config and keep top-1 routing.
    inference = dict(ckpt.get("inference_config") or {})
    active_experts = int(inference.get("active_experts", 1))
    model.dual_domain.spatial_router.active_experts = active_experts
    model.eval()
    return model, {"model_config": config, "active_experts": active_experts, **problems}


# ---------------------------------------------------------------------------
# Inference + latency
# ---------------------------------------------------------------------------

def _forward(model, inp: torch.Tensor, scale: int) -> torch.Tensor:
    height, width = inp.shape[-2:]
    out_size = (height * scale, width * scale)
    return model(inp, output_size=out_size, scale_factor=scale)[0]


@torch.no_grad()
def run_inference(model, degraded: torch.Tensor, task: str, device: torch.device) -> torch.Tensor:
    """Restore one (3, h, w) input; output is (3, s*h, s*w) in [0, 1]."""
    scale = TASK_SCALES[task]
    height, width = degraded.shape[-2:]
    pad_h, pad_w = height % 2, width % 2  # the model needs even sizes
    inp = degraded.unsqueeze(0)
    if pad_h or pad_w:
        inp = F.pad(inp, (0, pad_w, 0, pad_h), mode="reflect")
    output = _forward(model, inp.to(device), scale).squeeze(0).float().cpu().clamp(0.0, 1.0)
    return output[:, : height * scale, : width * scale]


@torch.no_grad()
def measure_latency(model, degraded: torch.Tensor, task: str, device: torch.device,
                    iterations: int = 100) -> float:
    """Mean forward latency in ms (CUDA events on GPU, perf_counter on CPU)."""
    scale = TASK_SCALES[task]
    height, width = degraded.shape[-2:]
    inp = degraded.unsqueeze(0)
    if height % 2 or width % 2:
        inp = F.pad(inp, (0, width % 2, 0, height % 2), mode="reflect")
    inp = inp.to(device)
    for _ in range(5):
        _forward(model, inp, scale)
    if device.type == "cuda":
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            _forward(model, inp, scale)
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iterations
    begin = time.perf_counter()
    for _ in range(iterations):
        _forward(model, inp, scale)
    return (time.perf_counter() - begin) * 1000.0 / iterations


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def _pairs_for_task(bench: BenchmarkSet, task: str, max_side: int, index: int):
    """Return (degraded input, ground truth, shave) for one image of a set."""
    scale = TASK_SCALES[task]
    if bench.kind == "paired":
        target = _load(bench.targets[index], max_side)
        source = _load(bench.inputs[index], max_side)
        if source.shape != target.shape:
            height = min(source.size(-2), target.size(-2))
            width = min(source.size(-1), target.size(-1))
            source = _center_crop_to(source, height, width)
            target = _center_crop_to(target, height, width)
        return source, target, 0
    target = _mod_crop(_load(bench.targets[index], max_side), scale)
    generator = torch.Generator(device="cpu").manual_seed(EVAL_SEED + index)
    return synthesize(target, task, generator), target, scale if scale > 1 else 0


def evaluate_set(
    model,
    bench: BenchmarkSet,
    tasks: list[str],
    device: torch.device,
    max_side: int = 256,
    iterations: int = 100,
) -> dict[str, Any]:
    set_tasks = [bench.task] if bench.kind == "paired" else tasks
    set_tasks = [task for task in set_tasks if task in tasks]
    results: dict[str, Any] = {
        "dataset": bench.name,
        "kind": bench.kind,
        "num_images": len(bench),
        "notes": bench.notes,
        "tasks": {},
    }
    for task in set_tasks:
        totals = {key: 0.0 for key in METRIC_KEYS}
        size_adjusted = 0
        for index in range(len(bench)):
            degraded, target, shave = _pairs_for_task(bench, task, max_side, index)
            prediction = run_inference(model, degraded, task, device)
            if prediction.shape != target.shape:
                size_adjusted += 1
                height = min(prediction.size(-2), target.size(-2))
                width = min(prediction.size(-1), target.size(-1))
                prediction, target = prediction[:, :height, :width], target[:, :height, :width]
            for key, value in full_reference_metrics(prediction, target, shave=shave).items():
                totals[key] += value
        sample_input, _, _ = _pairs_for_task(bench, task, max_side, 0)
        results["tasks"][task] = {
            **{key: round(value / len(bench), 4) for key, value in totals.items()},
            "num_images": len(bench),
            "size_adjusted": size_adjusted,
            "latency_ms": round(measure_latency(model, sample_input, task, device, iterations), 4),
        }
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/benchmark_summary.json"))
    parser.add_argument("--tasks", nargs="+", default=TASKS)
    parser.add_argument("--datasets", nargs="+", default=BENCHMARK_DATASETS)
    parser.add_argument("--max-images", type=int, default=0, help="0 = all")
    parser.add_argument(
        "--max-side", type=int, default=256,
        help="resize so the longer side is at most this many pixels (0 = full resolution, "
             "the standard protocol; needs enough GPU memory)",
    )
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument(
        "--global-context-dim", type=int, default=None,
        help="only for checkpoints without a saved model_config",
    )
    parser.add_argument("--allow-missing-keys", action="store_true")
    parser.add_argument("--baselines", nargs="*", default=[])
    parser.add_argument("--baseline-weights", type=Path, default=None)
    parser.add_argument("--skip-flops", action="store_true")
    args = parser.parse_args(argv)
    unknown = [task for task in args.tasks if task not in TASK_SCALES]
    if unknown:
        parser.error(f"unknown tasks: {unknown}")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    model, load_report = load_model(
        args.checkpoint, device, args.global_context_dim, args.allow_missing_keys
    )
    print(f"Loaded checkpoint: {args.checkpoint} ({load_report['model_config']})")

    summary: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "model": "MasterMoETopKRestorer (SparseDict)",
        "load_report": load_report,
        "tasks": args.tasks,
        "protocol": {
            "eval_seed": EVAL_SEED,
            "max_side": args.max_side,
            "max_images": args.max_images,
            "metrics": "8-bit quantized; psnr=RGB, psnr_y/ssim=BT.601 Y, ssim_rgb=per-channel mean; "
                       "SSIM 11x11 Gaussian sigma 1.5 (skimage parity); SR mod-crop + shave=scale",
            "synthetic_degradations": DEGRADATION_PARAMETERS,
        },
        "datasets": {},
        "baselines": {},
    }

    for dataset_name in args.datasets:
        print(f"\n=== Evaluating {dataset_name} ===")
        try:
            bench = load_benchmark_set(dataset_name, args.data_root)
        except (FileNotFoundError, ValueError) as error:
            summary["datasets"][dataset_name] = {"error": str(error)}
            print(f"  skipped: {error}")
            continue
        if args.max_images > 0:
            bench.targets, bench.inputs = bench.targets[: args.max_images], bench.inputs[: args.max_images]
        result = evaluate_set(model, bench, args.tasks, device, args.max_side, args.iterations)
        result["fingerprint"] = bench.fingerprint(args.data_root)
        summary["datasets"][dataset_name] = result
        for task, metrics in result["tasks"].items():
            print(f"  {task}: PSNR={metrics['psnr']:.3f} PSNR_Y={metrics['psnr_y']:.3f} "
                  f"SSIM={metrics['ssim']:.4f} latency={metrics['latency_ms']:.2f}ms")

    for baseline in args.baselines:
        summary["baselines"][baseline] = {"status": "pending", "note": "baseline checkpoint not provided"}

    if not args.skip_flops:
        try:
            import subprocess
            flop_result = subprocess.run(
                [sys.executable, str(REPO_ROOT / "scripts" / "measure_flops.py"), "--patch", "144", "--json"],
                capture_output=True, text=True, timeout=120,
            )
            if flop_result.returncode == 0:
                summary["flop_reduction"] = json.loads(flop_result.stdout.strip())
        except Exception as error:  # FLOPs are informative only
            summary["flop_reduction"] = {"error": str(error)}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"\nSummary written to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
