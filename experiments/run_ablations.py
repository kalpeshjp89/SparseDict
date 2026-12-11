"""Roadmap Phase 3: small-budget training-fix ablations with one results row each.

Every variant fine-tunes the same starting checkpoint on the same locked
splits with the same seed and budget, then is scored by the standard
benchmark harness (`experiments/eval_benchmarks.py`). Only the switch under
test differs. Results are collected into ``ablation_summary.csv`` and
``ablation_summary.json`` in ``--output-root``.

The architecture is fixed (senior decision, 2026-12-05); every variant is a
training-side change exposed by `experiments/train_universal.py`:

- ``baseline``          run-4 Stage C recipe (top-1 routing, hard entropy
                        gate, uniform haze, Lagrangian coherence, dictionary
                        lr scale 0.01).
- ``top2``              top-2 routing in fine-tune so the router keeps a
                        gradient (obs #59, ablation D).
- ``gate_ste``          straight-through gradient for the entropy gate
                        (obs #59/#60, ablation D).
- ``depth_haze``        half of the dehaze rows use depth-dependent haze
                        (obs #60, ablation B).
- ``smooth_max``        in-loop smooth-max coherence term with a 10x larger
                        dictionary lr (ablation C, option a).
- ``decayed_frozen``    start from the post-hoc decayed dictionary
                        (mu 0.1985) and keep it frozen, so the network adapts
                        to the incoherent dictionary (ablation C, option b).
- ``combined``          top2 + gate_ste + depth_haze + decayed_frozen.
- ``frozen_top2``       top2 + decayed_frozen only: the Phase 4 candidate
                        without the two fixes that hurt alone (obs #62).

The run is resumable: a finished variant (``trainer_status.json`` completed
and ``benchmark.json`` present) is skipped, and an interrupted one resumes
from its own ``latest.pt``. If the trainer ever reports that it could not
resume an existing ``latest.pt`` it is killed at once, so its fresh-start
fallback can never wipe a variant's logs.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINER = REPO_ROOT / "experiments" / "train_universal.py"
EVALUATOR = REPO_ROOT / "experiments" / "eval_benchmarks.py"

# Run-4 Stage C hyperparameters (from stage_c_run4/latest.pt training_config),
# minus the 35-epoch dictionary freeze: the ablations start from epoch 40,
# where the dictionary was already training at lr * 0.01.
BASE_FLAGS = [
    "--phase", "fine_tune",
    "--learning-rate", "2e-4",
    "--gdl-weight", "0.1",
    "--coherence-weight", "0.05",
    "--coherence-target", "0.2",
    "--coherence-adaptive", "lagrangian",
    "--coherence-lagrangian-threshold", "0.18",
    "--coherence-lagrangian-gain", "15.0",
    "--mu-check-steps", "25",
    "--weight-decay", "0.01",
    "--dictionary-lr-scale", "0.01",
    "--monotonic-eps-psnr", "0.01",
    "--monotonic-eps-ssim", "0.001",
    "--monotonic-mode", "combined",
    "--fine-tune-jitter-steps", "500",
    "--collapsed-aux-weight", "0.05",
    "--collapsed-expert-threshold", "0.45",
    "--warmup-epochs", "0",
    "--seed", "2027",
]

TOP2 = ["--fine-tune-active-experts", "2"]
GATE_STE = ["--entropy-gate-ste-temperature", "1.0"]
DEPTH_HAZE = ["--haze-model", "mixed"]
FROZEN = ["--freeze-dictionary-epochs", "1000"]

# name -> (extra trainer flags, start from the decayed checkpoint?)
VARIANTS: dict[str, tuple[list[str], bool]] = {
    "baseline": ([], False),
    "top2": (TOP2, False),
    "gate_ste": (GATE_STE, False),
    "depth_haze": (DEPTH_HAZE, False),
    "smooth_max": (
        ["--coherence-smooth-max-weight", "1.0", "--dictionary-lr-scale", "0.1"], False
    ),
    "decayed_frozen": (FROZEN, True),
    "combined": (TOP2 + GATE_STE + DEPTH_HAZE + FROZEN, True),
    "frozen_top2": (TOP2 + FROZEN, True),
}

EVAL_DATASETS = ["sots_outdoor", "rain100l", "rain100h", "cbsd68", "urban100"]
EVAL_TASKS = ["sr2", "sr4", "denoise25", "denoise50", "derain", "dehaze", "jpeg"]


def _model_flags(checkpoint: Path) -> list[str]:
    """Model-shape flags taken from the starting checkpoint itself."""
    config = torch.load(checkpoint, map_location="cpu", weights_only=False)["model_config"]
    return [
        "--dim", str(config["d"]),
        "--atoms-per-expert", str(config["atoms_per_expert"]),
        "--top-k", str(config["top_k"]),
        "--aux-weight", str(config["aux_weight"]),
        "--entropy-kappa", str(config["entropy_kappa"]),
        "--global-context-dim", str(config["global_context_dim"]),
        "--logit-jitter", str(config["noise_std"] or 0.1),
    ]


def trainer_argv(name: str, args: argparse.Namespace) -> list[str]:
    extra, decayed = VARIANTS[name]
    init = args.decayed_checkpoint if decayed else args.init_checkpoint
    if init is None:
        raise ValueError(f"variant {name} needs --decayed-checkpoint")
    return [
        sys.executable, str(TRAINER),
        *BASE_FLAGS,
        *_model_flags(init),
        "--init-checkpoint", str(init),
        "--train-manifest", str(args.train_manifest),
        "--validation-manifest", str(args.validation_manifest),
        "--output-dir", str(args.output_root / name),
        "--epochs", str(args.epochs),
        "--steps-per-epoch", str(args.steps_per_epoch),
        "--patch-size", str(args.patch_size),
        "--validation-samples-per-task", str(args.validation_samples_per_task),
        "--checkpoint-every-steps", str(args.checkpoint_every_steps),
        "--device", args.device,
        *extra,
        *args.trainer_extra,
    ]


def evaluator_argv(name: str, args: argparse.Namespace) -> list[str]:
    run_dir = args.output_root / name
    return [
        sys.executable, str(EVALUATOR),
        "--checkpoint", str(run_dir / "latest.pt"),
        "--data-root", str(args.data_root),
        "--output", str(run_dir / "benchmark.json"),
        "--datasets", *args.eval_datasets,
        "--tasks", *args.eval_tasks,
        "--max-images", str(args.eval_max_images),
        "--max-side", str(args.eval_max_side),
        "--iterations", "5",
        "--skip-flops",
        "--device", args.device,
    ]


def _status(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "trainer_status.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def _run_streaming(argv: list[str], log_path: Path, guard_resume: bool) -> int:
    """Run a child process, tee its output, and kill it on a failed resume."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(argv)}\n")
        process = subprocess.Popen(
            argv, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
            if guard_resume and ("Could not resume" in line or "starting a fresh run" in line):
                process.kill()
                process.wait()
                raise RuntimeError(
                    f"trainer could not resume {log_path.parent / 'latest.pt'}; killed it before "
                    "the fresh-start fallback could overwrite the run. Inspect train.log."
                )
        return process.wait()


def run_variant(name: str, args: argparse.Namespace) -> None:
    run_dir = args.output_root / name
    status = _status(run_dir)
    if status.get("status") != "completed":
        guard = (run_dir / "latest.pt").is_file()
        started = time.monotonic()
        code = _run_streaming(trainer_argv(name, args), run_dir / "train.log", guard)
        timing_path = run_dir / "timing.json"
        timing = json.loads(timing_path.read_text()) if timing_path.is_file() else {"seconds": 0.0}
        timing["seconds"] += time.monotonic() - started
        timing_path.write_text(json.dumps(timing))
        status = _status(run_dir)
        # 2 = training finished but the trainer's acceptance gates failed; the
        # ablation still has a valid result row.
        if code not in (0, 2) or status.get("status") != "completed":
            raise RuntimeError(f"variant {name}: trainer exited with {code}; see {run_dir / 'train.log'}")
    if not (run_dir / "benchmark.json").is_file():
        code = _run_streaming(evaluator_argv(name, args), run_dir / "eval.log", False)
        if code != 0:
            raise RuntimeError(f"variant {name}: evaluation exited with {code}")


def summary_row(name: str, run_dir: Path) -> dict[str, Any] | None:
    status = _status(run_dir)
    metrics_path = run_dir / "metrics.jsonl"
    if status.get("status") != "completed" or not metrics_path.is_file():
        return None
    history = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
    last = history[-1]
    validation = last["validation"]
    row: dict[str, Any] = {
        "variant": name,
        "flags": " ".join(VARIANTS.get(name, ([], False))[0]) or "(baseline)",
        "start": "decayed" if VARIANTS.get(name, ([], False))[1] else "e40",
        "epochs": last["epoch"],
        "global_step": last["global_step"],
        "active_experts": last.get("active_experts"),
        "val_psnr": round(validation["mean_psnr"], 4),
        "val_ssim_trainer": round(validation["mean_ssim"], 4),
        "val_dehaze_psnr": round(validation["tasks"].get("dehaze", {}).get("psnr", float("nan")), 4),
        "mu": round(validation["mutual_coherence_max"], 5),
        "entropy_active_fraction": round(validation["entropy_active_fraction"], 4),
        "expert_load": " ".join(f"{value:.3f}" for value in validation["expert_load"]),
        "acceptance_passed": status.get("acceptance", {}).get("passed"),
    }
    timing_path = run_dir / "timing.json"
    if timing_path.is_file() and last["global_step"]:
        seconds = json.loads(timing_path.read_text())["seconds"]
        row["train_minutes"] = round(seconds / 60, 1)
    benchmark_path = run_dir / "benchmark.json"
    if benchmark_path.is_file():
        benchmark = json.loads(benchmark_path.read_text())
        psnrs = []
        for dataset, result in sorted(benchmark["datasets"].items()):
            for task, values in sorted(result.get("tasks", {}).items()):
                row[f"{dataset}/{task}/psnr"] = values["psnr"]
                row[f"{dataset}/{task}/ssim"] = values["ssim"]
                psnrs.append(values["psnr"])
        if psnrs:
            row["bench_mean_psnr"] = round(sum(psnrs) / len(psnrs), 4)
    return row


def write_summary(output_root: Path, names: list[str]) -> list[dict[str, Any]]:
    rows = [row for name in names if (row := summary_row(name, output_root / name))]
    baseline = next((row for row in rows if row["variant"] == "baseline"), None)
    if baseline is not None:
        for row in rows:
            for key in ("val_psnr", "bench_mean_psnr", "sots_outdoor/dehaze/psnr"):
                if key in row and key in baseline:
                    row[f"delta_{key}"] = round(row[key] - baseline[key], 4)
    columns: list[str] = []
    for row in rows:
        columns += [key for key in row if key not in columns]
    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / "ablation_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    (output_root / "ablation_summary.json").write_text(json.dumps(rows, indent=2))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument("--init-checkpoint", type=Path, required=True, help="run-4 best.pt (e40)")
    parser.add_argument("--decayed-checkpoint", type=Path, help="run-4 final_incoherent.pth")
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--steps-per-epoch", type=int, default=1000)
    parser.add_argument("--patch-size", type=int, default=144)
    parser.add_argument("--validation-samples-per-task", type=int, default=24)
    parser.add_argument("--checkpoint-every-steps", type=int, default=100)
    parser.add_argument("--eval-datasets", nargs="+", default=EVAL_DATASETS)
    parser.add_argument("--eval-tasks", nargs="+", default=EVAL_TASKS)
    parser.add_argument("--eval-max-images", type=int, default=50)
    parser.add_argument("--eval-max-side", type=int, default=256)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dry-run", action="store_true", help="print the commands only")
    parser.add_argument(
        "--trainer-extra", nargs=argparse.REMAINDER, default=[],
        help="flags appended to every trainer command (must come last)",
    )
    args = parser.parse_args(argv)
    for name in args.variants:
        if VARIANTS[name][1] and args.decayed_checkpoint is None:
            parser.error(f"variant {name} needs --decayed-checkpoint")
    if args.dry_run:
        for name in args.variants:
            print(name, " ".join(trainer_argv(name, args)))
            print(name, " ".join(evaluator_argv(name, args)))
        return 0
    failures = []
    for name in args.variants:
        print(f"\n######## ablation {name} ########", flush=True)
        try:
            run_variant(name, args)
        except RuntimeError as error:
            failures.append(f"{name}: {error}")
            print(f"!! {error}", flush=True)
            if "could not resume" in str(error):
                break
        write_summary(args.output_root, list(VARIANTS))
    rows = write_summary(args.output_root, list(VARIANTS))
    print(f"\nsummary: {args.output_root / 'ablation_summary.csv'} ({len(rows)} rows)")
    for failure in failures:
        print(f"FAILED {failure}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
