"""Roadmap TODO 2.2: routing balance, entropy gate and coherence sanity check.

Runs a short optimization on synthetic micro-data (random smooth images with
the training degradations) in two phases that mirror the Stage C curriculum:

1. dictionary frozen (``requires_grad=False``) for ``--frozen-steps`` steps:
   the mutual coherence mu(D) must stay bit-for-bit constant;
2. dictionary unfrozen at ``lr * --dictionary-lr-scale`` with the in-model
   coherence loss weighted by ``--coherence-weight`` for ``--unfrozen-steps``:
   all losses must stay finite; mu(D) drift is reported.

Throughout it logs expert-bank utilization, the entropy-gate active ratio,
and the coherence decomposition (frame potential vs its tight-frame floor,
Welch hinge, smooth-max) from ``evaluation.architecture_audit``.

Usage:
    python experiments/routing_sanity_check.py --output results/routing_sanity.json
    python experiments/routing_sanity_check.py --checkpoint .../best.pt --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.degradations import TASK_SCALES, synthesize
from evaluation.architecture_audit import coherence_terms
from models.moe_topk_restorer import MasterMoETopKRestorer, mutual_coherence_of

TASKS = ("sr2", "denoise25", "derain", "dehaze", "lowlight", "jpeg")


def _batch(step: int, size: int, device: torch.device, seed: int):
    generator = torch.Generator().manual_seed(seed + step)
    task = TASKS[step % len(TASKS)]
    clean = torch.rand((1, 3, size // 8, size // 8), generator=generator)
    clean = torch.nn.functional.interpolate(clean, size=(size, size), mode="bicubic", align_corners=False)
    clean = clean.clamp(0, 1)[0]
    degraded = synthesize(clean, task, generator)
    return task, degraded.unsqueeze(0).to(device), clean.unsqueeze(0).to(device)


def _build(args, device: torch.device) -> MasterMoETopKRestorer:
    if args.checkpoint:
        from experiments.eval_benchmarks import load_model

        model, _ = load_model(args.checkpoint, device)
        return model
    torch.manual_seed(args.seed)
    return MasterMoETopKRestorer(
        d=args.dim, atoms_per_expert=args.atoms_per_expert, top_k=args.top_k,
        noise_std=0.1, entropy_kappa=0.1, global_context_dim=args.global_context_dim,
    ).to(device)


def run(args) -> dict[str, Any]:
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model = _build(args, device)
    model.train()
    model.dual_domain.spatial_router.active_experts = args.active_experts
    dictionary = model.dual_domain.dictionary
    others = [p for p in model.parameters() if p is not dictionary]
    optimizer = torch.optim.AdamW(
        [{"params": others, "weight_decay": 0.01},
         {"params": [dictionary], "weight_decay": 0.0, "lr": args.lr * args.dictionary_lr_scale}],
        lr=args.lr,
    )
    log: list[dict[str, Any]] = []
    load_totals = torch.zeros(4)
    gate_fractions: list[float] = []
    nonfinite = 0
    mu_start = float(mutual_coherence_of(dictionary.detach()))
    mu_after_frozen = None
    total_steps = args.frozen_steps + args.unfrozen_steps
    for step in range(total_steps):
        frozen = step < args.frozen_steps
        dictionary.requires_grad_(not frozen)
        task, degraded, clean = _batch(step, args.patch, device, args.seed)
        scale = TASK_SCALES[task]  # SR inputs are (patch/s)^2; the clean patch is the target
        optimizer.zero_grad(set_to_none=True)
        prediction, losses, details = model(
            degraded, reference=clean, scale_factor=scale, return_details=True
        )
        loss = (losses["charbonnier"] + 0.1 * losses["gradient_difference"]
                + losses["load_balance"] + args.coherence_weight * losses["coherence"])
        if not torch.isfinite(loss):
            nonfinite += 1
            continue
        loss.backward()
        optimizer.step()
        load_totals += details["expert_load"].float().cpu()
        gate_fractions.append(float(details["entropy_active_fraction"]))
        if step + 1 == args.frozen_steps:
            mu_after_frozen = float(mutual_coherence_of(dictionary.detach()))
        if step % args.log_every == 0 or step == total_steps - 1:
            log.append({
                "step": step, "phase": "frozen" if frozen else "unfrozen", "task": task,
                "loss": float(loss.detach()), "charbonnier": float(losses["charbonnier"]),
                "coherence_loss": float(losses["coherence"]),
                "mu": float(mutual_coherence_of(dictionary.detach())),
                "expert_load": [round(float(v), 4) for v in details["expert_load"]],
                "entropy_active_fraction": float(details["entropy_active_fraction"]),
            })
    mu_end = float(mutual_coherence_of(dictionary.detach()))
    utilization = (load_totals / max(1, load_totals.sum())).tolist()
    report = {
        "config": {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()},
        "frozen_phase": {
            "steps": args.frozen_steps,
            "mu_start": mu_start,
            "mu_end": mu_after_frozen if mu_after_frozen is not None else mu_start,
            "mu_drift": (mu_after_frozen - mu_start) if mu_after_frozen is not None else 0.0,
        },
        "unfrozen_phase": {
            "steps": args.unfrozen_steps,
            "mu_end": mu_end,
            "mu_drift": mu_end - (mu_after_frozen if mu_after_frozen is not None else mu_start),
        },
        "nonfinite_steps": nonfinite,
        "expert_utilization": [round(value, 4) for value in utilization],
        "collapsed": max(utilization) > 0.9,
        "entropy_gate_active_fraction": {
            "mean": sum(gate_fractions) / max(1, len(gate_fractions)),
            "min": min(gate_fractions, default=math.nan),
            "max": max(gate_fractions, default=math.nan),
        },
        "coherence_terms_end": coherence_terms(dictionary.detach().cpu()),
        "log": log,
    }
    report["checks"] = {
        "frozen_mu_drift_is_zero": report["frozen_phase"]["mu_drift"] == 0.0,
        "all_steps_finite": nonfinite == 0,
    }
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("results/routing_sanity.json"))
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--dim", type=int, default=16)
    parser.add_argument("--atoms-per-expert", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--global-context-dim", type=int, default=16)
    parser.add_argument("--active-experts", type=int, default=1, choices=(1, 2, 3, 4))
    parser.add_argument("--patch", type=int, default=24)
    parser.add_argument("--frozen-steps", type=int, default=100)
    parser.add_argument("--unfrozen-steps", type=int, default=50)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--dictionary-lr-scale", type=float, default=0.01)
    parser.add_argument("--coherence-weight", type=float, default=0.05)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args(argv)
    if args.patch % 12:
        parser.error("--patch must be divisible by 12 (SR x3/x4 and even sizes)")
    report = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "frozen_phase", "unfrozen_phase", "expert_utilization", "collapsed",
        "entropy_gate_active_fraction", "checks")}, indent=2))
    terms = report["coherence_terms_end"]
    print(f"coherence: mu={terms['mu']:.4f} frame_potential_excess={terms['frame_potential_excess']:.3f} "
          f"hinge={terms['hinge']:.5f} smooth_max={terms['smooth_max']:.4f}")
    print(f"report: {args.output}")
    return 0 if all(report["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
