"""Roadmap Phase 4 trainer: the long fine-tune of the frozen architecture.

Built from what Phases 1-3 measured (obs #57-#62); ``train_universal.py`` is
left untouched so earlier runs stay reproducible. Differences from it:

- mini-batches: every micro-batch holds ``--batch-size`` crops of one task (so
  one scale), and ``--accum`` micro-batches form one optimizer step, so each
  step mixes tasks (run 4 used one crop per step);
- schedule: linear warmup, then cosine decay to ``--min-learning-rate``,
  computed from the step so a resume continues exactly (run 4: constant lr,
  validation fell after epoch 2 in every Phase 3 variant);
- EMA weights (``--ema-decay``), used for validation and for the exported
  checkpoints;
- dihedral augmentation (flips + 90-degree rotations) applied identically to
  input and target;
- real pairs: with ``--paired-train-manifest`` (``scripts/make_phase4_pairs.py``)
  a derain/dehaze micro-batch is drawn from real pairs with probability
  ``--real-pair-prob``, otherwise from synthetic degradations;
- the dictionary is frozen (mu stays at the decayed value, obs #62);
- safety: a resume that cannot load exits with an error and never starts
  over; validation more than ``--abort-drop-db`` below the start checkpoint
  after ``--abort-after-steps`` stops the run; ``--stop-after-minutes`` pauses
  cleanly before a Colab session ends.

Outputs in ``--output-dir``: ``latest.pt`` (resume state), ``best_ema.pt`` and
``final_ema.pt`` (EMA weights as ``model_state_dict`` with ``model_config`` and
``inference_config``, readable by ``eval_benchmarks.py``), ``metrics.jsonl``,
``steps.jsonl``, ``trainer_status.json``. Exit codes: 0 finished, 3 paused,
4 aborted by the validation guard, 2 usage/resume error.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
import types
import gc
from pathlib import Path
from typing import Any

import torch
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.degradations import TASK_SCALES  # noqa: E402
from data.universal_loader import UniversalRestorationDataset  # noqa: E402
from experiments.eval_benchmarks import load_model  # noqa: E402
from experiments.train_universal import (  # noqa: E402
    _atomic_checkpoint,
    _atomic_json,
    _metrics,
    _restore_rng_state,
    _rng_state,
    _seed_everything,
)
from models.moe_topk_restorer import mutual_coherence_of  # noqa: E402

PAIRED_TASKS = ("derain", "dehaze")
# Keys whose change would make a resumed run a different experiment.
RESUME_KEYS = (
    "total_steps", "warmup_steps", "learning_rate", "min_learning_rate", "weight_decay",
    "batch_size", "accum", "patch_size", "active_experts", "ema_decay", "real_pair_prob",
    "gdl_weight", "seed", "logit_jitter", "logit_jitter_steps", "train_manifest",
    "paired_train_manifest",
)


# ---------------------------------------------------------------------------
# Schedule, EMA, augmentation
# ---------------------------------------------------------------------------

def learning_rate_at(step: int, total: int, warmup: int, peak: float, floor: float) -> float:
    """Linear warmup to ``peak`` over ``warmup`` steps, then cosine to ``floor``."""
    if warmup > 0 and step < warmup:
        return peak * (step + 1) / warmup
    span = max(1, total - warmup)
    progress = min(1.0, max(0.0, (step - warmup) / span))
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * progress))


def ema_decay_at(step: int, decay: float) -> float:
    """BasicSR-style EMA with a short ramp so early averages are not stale."""
    return min(decay, (1.0 + step) / (10.0 + step))


@torch.no_grad()
def ema_update(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for ema_param, param in zip(ema.parameters(), model.parameters()):
        if param.requires_grad:
            ema_param.mul_(decay).add_(param.detach(), alpha=1.0 - decay)
        else:
            ema_param.copy_(param.detach())
    for ema_buffer, buffer in zip(ema.buffers(), model.buffers()):
        ema_buffer.copy_(buffer)


def dihedral(image: torch.Tensor, op: int) -> torch.Tensor:
    """One of the 8 flips/rotations of a (C, H, W) tensor; op in [0, 8)."""
    if op & 4:
        image = image.flip(-1)
    return torch.rot90(image, op & 3, dims=(-2, -1))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

class MicroBatches(Dataset):
    """Item ``k`` is the k-th micro-batch, a pure function of (seed, k).

    That makes a resume exact (restart the sampler at ``step * accum``) and
    lets DataLoader workers build batches in any order.
    """

    def __init__(
        self,
        synthetic: UniversalRestorationDataset,
        paired: UniversalRestorationDataset | None,
        batch_size: int,
        real_pair_prob: float,
        seed: int,
        augment: bool = True,
    ) -> None:
        self.synthetic = synthetic
        self.paired = paired
        self.batch_size = int(batch_size)
        self.real_pair_prob = float(real_pair_prob)
        self.seed = int(seed)
        self.augment = augment
        self.synthetic_by_task: dict[str, list[int]] = {}
        for index, (_, task, _) in enumerate(synthetic.rows):
            self.synthetic_by_task.setdefault(task, []).append(index)
        self.paired_by_task: dict[str, list[int]] = {}
        if paired is not None:
            for index, (_, task, low_quality) in enumerate(paired.rows):
                if low_quality is None:
                    raise ValueError("paired manifest rows need a low_quality_path")
                self.paired_by_task.setdefault(task, []).append(index)
        self.tasks = sorted(set(self.synthetic_by_task) | set(self.paired_by_task))
        if not self.tasks:
            raise ValueError("no training rows")

    def __len__(self) -> int:  # sampler supplies the indices; length is unused
        return 2**62

    def choose(self, k: int) -> tuple[str, bool, list[int], list[int]]:
        rng = random.Random(self.seed * 1_000_003 + k)
        task = self.tasks[rng.randrange(len(self.tasks))]
        has_real = task in self.paired_by_task
        has_synthetic = task in self.synthetic_by_task
        real = has_real and (not has_synthetic or rng.random() < self.real_pair_prob)
        pool = self.paired_by_task[task] if real else self.synthetic_by_task[task]
        rows = [pool[rng.randrange(len(pool))] for _ in range(self.batch_size)]
        ops = [rng.randrange(8) if self.augment else 0 for _ in range(self.batch_size)]
        return task, real, rows, ops

    def __getitem__(self, k: int) -> dict[str, Any]:
        task, real, rows, ops = self.choose(int(k))
        source = self.paired if real else self.synthetic
        # The crop seed is seed + epoch * len(rows) + index: using k as the
        # "epoch" gives every micro-batch its own crops and degradations.
        source.set_epoch(int(k))
        low, clean = [], []
        for index, op in zip(rows, ops):
            sample = source[index]
            low.append(dihedral(sample.low_quality, op))
            clean.append(dihedral(sample.clean, op))
        return {
            "low_quality": torch.stack(low),
            "clean": torch.stack(clean),
            "task": task,
            "real": real,
            "scale": TASK_SCALES[task],
        }


def validation_items(
    dataset: UniversalRestorationDataset, per_group: int, seed: int, suffix: str
) -> list[tuple[str, int]]:
    by_task: dict[str, list[int]] = {}
    for index, (_, task, _) in enumerate(dataset.rows):
        by_task.setdefault(task, []).append(index)
    items = []
    for task in sorted(by_task):
        indices = list(by_task[task])
        random.Random(seed).shuffle(indices)
        items.extend((task + suffix, index) for index in sorted(indices[:per_group]))
    return items


@torch.no_grad()
def validate(model, sources, device, active_experts: int) -> dict[str, Any]:
    """PSNR/SSIM per group on fixed crops; ``sources`` = [(dataset, items)]."""
    model.eval()
    model.dual_domain.spatial_router.active_experts = active_experts
    model.dual_domain.spatial_router.noise_std = 0.0
    groups: dict[str, list[dict[str, float]]] = {}
    for dataset, items in sources:
        dataset.set_epoch(0)
        for group, index in items:
            sample = dataset[index]
            prediction = model(
                sample.low_quality.unsqueeze(0).to(device), scale_factor=sample.scale_factor
            )
            if isinstance(prediction, tuple):
                prediction = prediction[0]
            groups.setdefault(group, []).append(
                _metrics(prediction.clamp(0, 1), sample.clean.unsqueeze(0).to(device))
            )
    per_group = {
        name: {
            "psnr": sum(r["psnr"] for r in records) / len(records),
            "ssim": sum(r["ssim"] for r in records) / len(records),
            "samples": len(records),
        }
        for name, records in sorted(groups.items())
    }
    return {
        "groups": per_group,
        "mean_psnr": sum(v["psnr"] for v in per_group.values()) / len(per_group),
        "mean_ssim": sum(v["ssim"] for v in per_group.values()) / len(per_group),
        "mutual_coherence_max": float(
            mutual_coherence_of(model.dual_domain.dictionary.detach()).item()
        ),
    }


# ---------------------------------------------------------------------------
# Model, optimizer, checkpoints
# ---------------------------------------------------------------------------

def make_optimizer(model, args) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (no_decay if param.ndim < 2 else decay).append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": args.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=args.learning_rate,
        betas=(0.9, 0.999),
    )


def export_payload(ema, model_config, args, step: int, validation: dict | None) -> dict[str, Any]:
    return {
        "format_version": 1,
        "model_state_dict": ema.state_dict(),
        "model_config": model_config,
        "inference_config": {"active_experts": int(args.active_experts)},
        "phase4": {"global_step": step, "validation": validation, "config": run_config(args)},
    }


def run_config(args) -> dict[str, Any]:
    values = {}
    for key in RESUME_KEYS:
        value = getattr(args, key)
        values[key] = str(value) if isinstance(value, Path) else value
    return values


def write_status(output_dir: Path, status: str, step: int, args, **extra) -> None:
    _atomic_json(
        output_dir / "trainer_status.json",
        {"status": status, "global_step": step, "total_steps": args.total_steps,
         "updated_unix": time.time(), **extra},
    )


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


# ---------------------------------------------------------------------------
# Probe
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Memory: token-chunked, recomputed dictionary attention (same maths)
# ---------------------------------------------------------------------------

def _chunked_mixture(self, query_tokens, branch, bank, top_k, gates=None):
    """Run the per-token dictionary mixture in token chunks.

    Every token's top-k mixture is independent of the other tokens, so
    splitting the token axis gives the same result. With gradients on, each
    chunk is recomputed in the backward pass (activation checkpointing), so
    the (tokens x atoms) score tensors of only one chunk are alive at a time.
    The router noise is drawn before this call, so recomputation is exact.
    """
    original = type(self)._mixture
    batch, tokens = query_tokens.shape[:2]
    chunk = max(256, int(self.token_chunk) // max(1, batch))
    if self.token_chunk <= 0 or tokens <= chunk:
        if torch.is_grad_enabled() and self.token_chunk > 0:
            return checkpoint(original, self, query_tokens, branch, bank, top_k, gates,
                              use_reentrant=False)
        return original(self, query_tokens, branch, bank, top_k, gates)
    outputs = []
    for start in range(0, tokens, chunk):
        q = query_tokens[:, start:start + chunk]
        g = None if gates is None else gates[:, start:start + chunk]
        if torch.is_grad_enabled():
            outputs.append(checkpoint(original, self, q, branch, bank, top_k, g,
                                      use_reentrant=False))
        else:
            outputs.append(original(self, q, branch, bank, top_k, g))
    return torch.cat(outputs, dim=1)


def enable_token_chunking(model, token_chunk: int) -> None:
    """Patch this model instance only; weights and state_dict are unchanged."""
    dual = model.dual_domain
    dual.token_chunk = int(token_chunk)
    if token_chunk > 0:
        dual._mixture = types.MethodType(_chunked_mixture, dual)
    elif "_mixture" in dual.__dict__:
        del dual._mixture


def probe(model, args, device) -> dict[str, Any]:
    """Peak memory and speed of forward+backward per batch size (worst case: 1x scale)."""
    results: dict[str, Any] = {}
    optimizer = make_optimizer(model, args)
    for experts in args.probe_experts:
        model.dual_domain.spatial_router.active_experts = experts
        for batch in args.probe_batch_sizes:
            key = f"experts{experts}_batch{batch}"
            try:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                image = torch.rand(batch, 3, args.patch_size, args.patch_size, device=device)
                times = []
                for repeat in range(3 + args.probe_steps):
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    started = time.perf_counter()
                    optimizer.zero_grad(set_to_none=True)
                    model.train()
                    _, losses, _ = model(image, reference=image, scale_factor=1, return_details=True)
                    (losses["charbonnier"] + args.gdl_weight * losses["gradient_difference"]).backward()
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    if repeat >= 3:
                        times.append(time.perf_counter() - started)
                seconds = sum(times) / len(times)
                peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None
                results[key] = {"ok": True, "seconds_per_micro_batch": seconds,
                                "patches_per_second": batch / seconds, "peak_gib": peak}
            except torch.cuda.OutOfMemoryError:
                results[key] = {"ok": False, "error": "out of memory"}
            finally:
                image = losses = None
                optimizer.zero_grad(set_to_none=True)
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            print(key, json.dumps(results[key]), flush=True)
    optimizer.zero_grad(set_to_none=True)
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--global-context-dim", type=int, default=None)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--paired-train-manifest", type=Path, default=None)
    parser.add_argument("--paired-validation-manifest", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--total-steps", type=int, default=20000)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--min-learning-rate", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=144)
    parser.add_argument("--active-experts", type=int, choices=(1, 2), default=1)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--real-pair-prob", type=float, default=0.7)
    parser.add_argument("--gdl-weight", type=float, default=0.1)
    parser.add_argument("--logit-jitter", type=float, default=0.1)
    parser.add_argument("--logit-jitter-steps", type=int, default=500)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--validate-every", type=int, default=1000)
    parser.add_argument("--validation-per-group", type=int, default=24)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--abort-drop-db", type=float, default=0.3)
    parser.add_argument("--abort-after-steps", type=int, default=3000)
    parser.add_argument("--stop-after-minutes", type=float, default=0.0,
                        help="pause cleanly (exit 3) after this many minutes; 0 = never")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--probe-batch-sizes", type=int, nargs="*", default=None,
                        help="measure memory/speed for these batch sizes and exit")
    parser.add_argument("--probe-experts", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--probe-steps", type=int, default=5)
    parser.add_argument("--token-chunk", type=int, default=4096,
                        help="tokens (summed over the batch) per recomputed attention chunk; "
                             "0 = off. Same maths, much less memory")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.total_steps <= 0 or args.batch_size <= 0 or args.accum <= 0:
        parser.error("--total-steps, --batch-size and --accum must be positive")
    if not 0.0 <= args.real_pair_prob <= 1.0:
        parser.error("--real-pair-prob must be in [0, 1]")
    if not 0.0 < args.ema_decay < 1.0:
        parser.error("--ema-decay must be in (0, 1)")
    device = torch.device(args.device)
    _seed_everything(args.seed)
    if not args.init_checkpoint.is_file():
        parser.error(f"init checkpoint does not exist: {args.init_checkpoint}")
    model, report = load_model(args.init_checkpoint, device, global_context_dim=args.global_context_dim)
    model_config = report["model_config"]
    model.dual_domain.dictionary.requires_grad_(False)
    enable_token_chunking(model, args.token_chunk)

    if args.probe_batch_sizes:
        results = probe(model, args, device)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        _atomic_json(args.output_dir / "probe.json", {"patch_size": args.patch_size,
                     "token_chunk": args.token_chunk, "results": results})
        return 0

    synthetic = UniversalRestorationDataset(args.train_manifest, args.patch_size, args.seed)
    paired = (
        UniversalRestorationDataset(args.paired_train_manifest, args.patch_size, args.seed + 1)
        if args.paired_train_manifest else None
    )
    batches = MicroBatches(synthetic, paired, args.batch_size, args.real_pair_prob,
                           args.seed, augment=not args.no_augment)
    validation_sources = []
    val_synthetic = UniversalRestorationDataset(args.validation_manifest, args.patch_size, args.seed)
    validation_sources.append(
        (val_synthetic, validation_items(val_synthetic, args.validation_per_group, args.seed, ""))
    )
    if args.paired_validation_manifest:
        val_paired = UniversalRestorationDataset(args.paired_validation_manifest, args.patch_size, args.seed)
        validation_sources.append(
            (val_paired, validation_items(val_paired, args.validation_per_group, args.seed, "_real"))
        )

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    latest = output / "latest.pt"
    steps_log, metrics_log = output / "steps.jsonl", output / "metrics.jsonl"
    ema = copy.deepcopy(model)
    enable_token_chunking(ema, args.token_chunk)
    optimizer = make_optimizer(model, args)
    config = run_config(args)
    history: list[dict[str, Any]] = []
    best_psnr, start_psnr, step = -math.inf, None, 0

    if latest.is_file():
        try:
            state = torch.load(latest, map_location=device, weights_only=False)
            saved = state["phase4_config"]
            changed = {k: (saved.get(k), v) for k, v in config.items() if saved.get(k) != v}
            if changed:
                raise ValueError(f"run settings differ from the checkpoint: {changed}")
            model.load_state_dict(state["model_state_dict"])
            ema.load_state_dict(state["ema_state_dict"])
            optimizer.load_state_dict(state["optimizer_state_dict"])
            step = int(state["global_step"])
            history = list(state["history"])
            best_psnr = float(state["best_psnr"])
            start_psnr = state["start_psnr"]
            _restore_rng_state(state["rng_state"])
        except Exception as exc:  # never fall back to a fresh run (obs #51/#55)
            print(f"!! could not resume from {latest}: {exc}", flush=True)
            write_status(output, "resume_failed", step, args, error=str(exc))
            return 2
        print(f"Resuming phase4 at step={step}/{args.total_steps}", flush=True)
    else:
        for path in (steps_log, metrics_log):
            path.unlink(missing_ok=True)
        print(f"Starting phase4 from {args.init_checkpoint} (load report: "
              f"missing={report['missing_keys']} unexpected={report['unexpected_keys']})", flush=True)

    def save_latest() -> None:
        _atomic_checkpoint(latest, {
            "format_version": 1,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": ema.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_config": model_config,
            "inference_config": {"active_experts": int(args.active_experts)},
            "phase4_config": config,
            "global_step": step,
            "history": history,
            "best_psnr": best_psnr,
            "start_psnr": start_psnr,
            "rng_state": _rng_state(),
        })
        write_status(output, "in_progress", step, args, best_ema_psnr=best_psnr)

    def run_validation() -> dict[str, Any]:
        nonlocal best_psnr
        result = validate(ema, validation_sources, device, args.active_experts)
        record = {"global_step": step, "learning_rate": learning_rate_at(
            min(step, args.total_steps - 1), args.total_steps, args.warmup_steps,
            args.learning_rate, args.min_learning_rate), **result}
        history.append(record)
        append_jsonl(metrics_log, record)
        improved = result["mean_psnr"] > best_psnr
        if improved:
            best_psnr = result["mean_psnr"]
            _atomic_checkpoint(output / "best_ema.pt", export_payload(ema, model_config, args, step, result))
        groups = " ".join(f"{k}={v['psnr']:.2f}" for k, v in result["groups"].items())
        print(f"validation step={step} ema_psnr={result['mean_psnr']:.3f} "
              f"ssim={result['mean_ssim']:.4f} mu={result['mutual_coherence_max']:.4f} "
              f"best={best_psnr:.3f}{' *' if improved else ''} | {groups}", flush=True)
        return result

    if start_psnr is None:
        start_psnr = run_validation()["mean_psnr"]
        print(f"start checkpoint validation psnr={start_psnr:.3f}", flush=True)
        save_latest()

    total_micro = args.total_steps * args.accum
    loader = DataLoader(
        batches, batch_size=None, sampler=range(step * args.accum, total_micro),
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
        persistent_workers=False,
        # own generator: creating the iterator must not consume the global
        # RNG (the router jitter draws from it), or a resume would diverge
        generator=torch.Generator().manual_seed(args.seed),
    )
    started = time.monotonic()
    model.train()
    running: dict[str, float] = {}
    task_counts: dict[str, int] = {}
    micro = 0
    for batch in loader:
        if micro == 0:
            lr = learning_rate_at(step, args.total_steps, args.warmup_steps,
                                  args.learning_rate, args.min_learning_rate)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            model.train()
            model.dual_domain.spatial_router.active_experts = args.active_experts
            model.dual_domain.spatial_router.noise_std = (
                args.logit_jitter if step < args.logit_jitter_steps else 0.0
            )
        low = batch["low_quality"].to(device, non_blocking=True)
        clean = batch["clean"].to(device, non_blocking=True)
        _, losses, _ = model(low, reference=clean, scale_factor=int(batch["scale"]), return_details=True)
        loss = losses["charbonnier"] + args.gdl_weight * losses["gradient_difference"] + losses["load_balance"]
        if not bool(torch.isfinite(loss)):
            write_status(output, "failed", step, args, error="non-finite loss")
            raise FloatingPointError(f"non-finite loss at step {step} task {batch['task']}")
        (loss / args.accum).backward()
        key = batch["task"] + ("_real" if batch["real"] else "")
        task_counts[key] = task_counts.get(key, 0) + 1
        running["loss"] = running.get("loss", 0.0) + float(loss.detach())
        running["charbonnier"] = running.get("charbonnier", 0.0) + float(losses["charbonnier"].detach())
        micro += 1
        if micro < args.accum:
            continue
        micro = 0
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        step += 1
        ema_update(ema, model, ema_decay_at(step, args.ema_decay))

        if step % args.log_every == 0:
            count = args.log_every * args.accum
            record = {"global_step": step, "learning_rate": lr,
                      **{k: v / count for k, v in running.items()}, "task_counts": task_counts,
                      "elapsed_seconds": time.monotonic() - started}
            append_jsonl(steps_log, record)
            print(f"step={step}/{args.total_steps} lr={lr:.2e} loss={record['loss']:.4f}", flush=True)
            running, task_counts = {}, {}
        finished = step >= args.total_steps
        if step % args.validate_every == 0 or finished:
            result = run_validation()
            if step >= args.abort_after_steps and result["mean_psnr"] < start_psnr - args.abort_drop_db:
                save_latest()
                write_status(output, "aborted", step, args, best_ema_psnr=best_psnr,
                             reason=f"validation {result['mean_psnr']:.3f} < start {start_psnr:.3f} - {args.abort_drop_db}")
                print("!! aborted: EMA validation fell below the start checkpoint", flush=True)
                return 4
        if step % args.checkpoint_every == 0 or finished:
            save_latest()
        if finished:
            break
        if args.stop_after_minutes and (time.monotonic() - started) / 60.0 >= args.stop_after_minutes:
            save_latest()
            write_status(output, "paused", step, args, best_ema_psnr=best_psnr)
            print(f"paused at step={step}; rerun the same command to continue", flush=True)
            return 3

    _atomic_checkpoint(output / "final_ema.pt", export_payload(ema, model_config, args, step, history[-1] if history else None))
    write_status(output, "completed", step, args, best_ema_psnr=best_psnr, start_psnr=start_psnr)
    print(f"completed step={step}; best EMA validation psnr={best_psnr:.3f} (start {start_psnr:.3f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
