"""Roadmap TODO 1.3: root-cause diagnostic for dehazing (and low-light/noise).

Runs a small fixed batch of hazy images through one or more checkpoints and
records, for each checkpoint:

1. input/target intensity ranges and the haze transmission distribution
   (dark-channel-prior estimate on real pairs; known t/A on synthetic haze);
2. GlobalContextStem output norm and FiLM (gamma, beta) spread, hazy vs clear;
3. EntropyGate active (non-bypassed) fraction and adaptive k, split into
   textured vs flat tokens, hazy vs clear;
4. per-bank routing weights (spatial D1/D2, wavelet LL, Fourier), hazy vs clear;
5. dehaze PSNR/SSIM (pass several checkpoints, e.g. pre-decay ``latest.pt`` /
   ``best.pt`` vs post-decay ``final_incoherent.pth``);
6. resolution sensitivity: the Fourier branch uses an unnormalized FFT, so
   its share of the fused features depends on image size; we report each
   branch's share and dehaze PSNR at the training patch size vs ``--size``.

Data: real SOTS pairs when ``--data-root`` holds SOTS (indoor/outdoor
``hazy`` + ``clear``); otherwise synthetic haze from the training operator on
the clean images found there (or random smooth images with ``--synthetic``).

Usage (Colab):
    python experiments/diagnose_dehaze.py --data-root /content/datasets \\
        --checkpoints .../best.pt .../latest.pt .../final_incoherent.pth \\
        --output .../dehaze_diagnostic.json --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import mean
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.degradations import synthesize
from evaluation.benchmark_sets import load_benchmark_set
from evaluation.metrics import psnr, ssim
from experiments.eval_benchmarks import _load, load_model

BANKS = ("spatial_D1", "spatial_D2", "wavelet_LL", "fourier")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _center_crop(image: torch.Tensor, size: int) -> torch.Tensor:
    height, width = image.shape[-2:]
    size_h, size_w = min(size, height - height % 2), min(size, width - width % 2)
    top, left = (height - size_h) // 2, (width - size_w) // 2
    return image[:, top : top + size_h, left : left + size_w]


def load_batch(data_root: Path | None, count: int, size: int, synthetic: bool, seed: int):
    """Return (source, hazy, clear, extra) lists; extra holds known t/A for synthetic haze."""
    hazy, clear, extra = [], [], []
    if data_root is not None and not synthetic:
        for name in ("sots_outdoor", "sots_indoor"):
            try:
                bench = load_benchmark_set(name, data_root)
            except (FileNotFoundError, ValueError):
                continue
            step = max(1, len(bench) // count)
            for index in range(0, len(bench), step):
                if len(hazy) >= count:
                    break
                target = _load(bench.targets[index], 0)
                source = _load(bench.inputs[index], 0)
                height = min(source.size(-2), target.size(-2))
                width = min(source.size(-1), target.size(-1))
                hazy.append(_center_crop(source[:, :height, :width], size))
                clear.append(_center_crop(target[:, :height, :width], size))
                extra.append({"source": name, "file": bench.inputs[index].name})
            if len(hazy) >= count:
                return "real_sots_pairs", hazy, clear, extra
        hazy, clear, extra = [], [], []
    generator = torch.Generator().manual_seed(seed)
    clean_images: list[torch.Tensor] = []
    if data_root is not None and not synthetic:
        for name in ("sots", "cbsd68", "urban100"):
            try:
                bench = load_benchmark_set(name, data_root)
            except (FileNotFoundError, ValueError):
                continue
            clean_images += [_center_crop(_load(path, 0), size) for path in bench.targets[:count]]
            if len(clean_images) >= count:
                break
    while len(clean_images) < count:
        low = torch.rand((1, 3, size // 16, size // 16), generator=generator)
        clean_images.append(F.interpolate(low, size=(size, size), mode="bicubic", align_corners=False).clamp(0, 1)[0])
    for image in clean_images[:count]:
        state = generator.get_state()
        degraded = synthesize(image, "dehaze", generator)
        replay = torch.Generator().manual_seed(0)
        replay.set_state(state)
        airlight = (0.8 + 0.2 * torch.rand((3, 1, 1), generator=replay)).flatten().tolist()
        transmission = float(0.65 + 0.25 * torch.rand((), generator=replay))
        hazy.append(degraded)
        clear.append(image)
        extra.append({"source": "synthetic", "transmission": transmission, "airlight": airlight})
    return "synthetic_haze" if not synthetic else "synthetic_random", hazy, clear, extra


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def _summary(values: list[float]) -> dict[str, float]:
    tensor = torch.tensor(values, dtype=torch.float64)
    if tensor.numel() == 0:
        return {}
    return {
        "mean": float(tensor.mean()), "std": float(tensor.std(unbiased=False)),
        "min": float(tensor.min()), "p10": float(tensor.quantile(0.1)),
        "p50": float(tensor.quantile(0.5)), "p90": float(tensor.quantile(0.9)),
        "max": float(tensor.max()),
    }


def dark_channel_transmission(hazy: torch.Tensor, patch: int = 15, omega: float = 0.95) -> torch.Tensor:
    """He et al. dark-channel-prior transmission estimate t(x) (per pixel)."""
    dark = -F.max_pool2d(-hazy.min(dim=0, keepdim=True).values.unsqueeze(0), patch, 1, patch // 2)[0, 0]
    flat = dark.flatten()
    top = flat.topk(max(1, flat.numel() // 1000)).indices
    airlight = hazy.flatten(1)[:, top].mean(dim=1).clamp_min(1e-3).view(3, 1, 1)
    normalized = (hazy / airlight).min(dim=0, keepdim=True).values.unsqueeze(0)
    dark_normalized = -F.max_pool2d(-normalized, patch, 1, patch // 2)[0, 0]
    return (1 - omega * dark_normalized).clamp(0.05, 1.0)


class Probe:
    """Forward hooks capturing internals of MasterMoETopKRestorer."""

    def __init__(self, model) -> None:
        self.model = model
        self.records: dict[str, Any] = {}
        self.handles = [
            model.entropy_gate.register_forward_hook(self._gate),
            model.dual_domain.spatial_router.register_forward_hook(self._router),
            model.dual_domain.fusion_conv.register_forward_pre_hook(self._fusion),
        ]
        if model.global_context_stem is not None:
            self.handles.append(model.global_context_stem.register_forward_hook(self._context))

    def _gate(self, module, inputs, output) -> None:
        self.records["gate"] = output.gate.detach().float().cpu()
        self.records["k"] = output.k.detach().float().cpu()
        self.records["entropy"] = output.entropy.detach().float().cpu()

    def _router(self, module, inputs, output) -> None:
        self.records["router_gates"] = output.detach().float().cpu()

    def _fusion(self, module, inputs) -> None:
        fused = inputs[0].detach().float()
        parts = fused.chunk(3, dim=1)
        self.records["branch_norms"] = [float(part.norm()) for part in parts]

    def _context(self, module, inputs, output) -> None:
        v_global = output.detach()
        film = self.model.film_layer
        self.records["v_global_norm"] = float(v_global.norm(dim=-1).mean())
        self.records["film_gamma"] = film.gamma_proj(v_global).detach().float().cpu()
        self.records["film_beta"] = film.beta_proj(v_global).detach().float().cpu()

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


@torch.no_grad()
def _run(model, image: torch.Tensor, device: torch.device):
    prediction, _ = model(image.unsqueeze(0).to(device), scale_factor=1)
    return prediction[0].float().cpu().clamp(0, 1)


def _texture_mask(clear: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """True for tokens whose 5x5 neighbourhood std (on the clean image) is above median."""
    luma = clear.mean(dim=0, keepdim=True).unsqueeze(0)
    local_mean = F.avg_pool2d(luma, 5, 1, 2)
    local_std = (F.avg_pool2d(luma * luma, 5, 1, 2) - local_mean**2).clamp_min(0).sqrt()
    local_std = F.interpolate(local_std, size=(height, width), mode="nearest").flatten()
    return local_std > local_std.median()


def diagnose_checkpoint(model, hazy, clear, device, train_patch: int) -> dict[str, Any]:
    probe = Probe(model)
    stats: dict[str, list[float]] = {key: [] for key in (
        "psnr", "ssim", "psnr_input", "psnr_train_patch", "psnr_input_train_patch",
        "gate_active_textured_hazy", "gate_active_flat_hazy", "gate_active_clear",
        "k_hazy", "k_clear", "v_global_norm_hazy", "v_global_norm_clear",
        "film_gamma_std_hazy", "film_gamma_std_clear", "film_beta_std_hazy", "film_beta_std_clear",
    )}
    bank_hazy, bank_clear = torch.zeros(4), torch.zeros(4)
    branch_share_full, branch_share_patch = torch.zeros(3), torch.zeros(3)
    try:
        for source, target in zip(hazy, clear):
            height, width = source.shape[-2:]
            prediction = _run(model, source, device)
            rec = probe.records
            stats["psnr"].append(psnr(prediction, target))
            stats["ssim"].append(ssim(prediction, target, y_channel=True))
            stats["psnr_input"].append(psnr(source, target))
            texture = _texture_mask(target, height, width)
            gate = rec["gate"][0]
            stats["gate_active_textured_hazy"].append(float(gate[texture].mean()))
            stats["gate_active_flat_hazy"].append(float(gate[~texture].mean()))
            stats["k_hazy"].append(float(rec["k"].mean()))
            bank_hazy += rec["router_gates"][0].mean(dim=0)
            norms = torch.tensor(rec["branch_norms"])
            branch_share_full += norms / norms.sum()
            if "v_global_norm" in rec:
                stats["v_global_norm_hazy"].append(rec["v_global_norm"])
                stats["film_gamma_std_hazy"].append(float(rec["film_gamma"].std()))
                stats["film_beta_std_hazy"].append(float(rec["film_beta"].std()))
            # Same image on the clean input: what the routing/gating does without haze.
            _run(model, target, device)
            rec = probe.records
            stats["gate_active_clear"].append(float(rec["gate"].mean()))
            stats["k_clear"].append(float(rec["k"].mean()))
            bank_clear += rec["router_gates"][0].mean(dim=0)
            if "v_global_norm" in rec:
                stats["v_global_norm_clear"].append(rec["v_global_norm"])
                stats["film_gamma_std_clear"].append(float(rec["film_gamma"].std()))
                stats["film_beta_std_clear"].append(float(rec["film_beta"].std()))
            # Resolution sensitivity: the same content at the training patch size.
            small_source, small_target = _center_crop(source, train_patch), _center_crop(target, train_patch)
            small_prediction = _run(model, small_source, device)
            stats["psnr_train_patch"].append(psnr(small_prediction, small_target))
            stats["psnr_input_train_patch"].append(psnr(small_source, small_target))
            norms = torch.tensor(probe.records["branch_norms"])
            branch_share_patch += norms / norms.sum()
    finally:
        probe.close()
    count = len(hazy)
    result = {key: _summary(values) for key, values in stats.items() if values}
    result["routing_hazy"] = dict(zip(BANKS, (bank_hazy / count).tolist()))
    result["routing_clear"] = dict(zip(BANKS, (bank_clear / count).tolist()))
    result["branch_share_full"] = dict(zip(("spatial", "wavelet", "fourier"), (branch_share_full / count).tolist()))
    result["branch_share_train_patch"] = dict(zip(("spatial", "wavelet", "fourier"), (branch_share_patch / count).tolist()))
    return result


def findings(per_checkpoint: dict[str, dict[str, Any]], size: int, train_patch: int) -> list[str]:
    """Plain-language flags derived from the numbers (not conclusions)."""
    notes = []
    for name, result in per_checkpoint.items():
        gain = result["psnr"]["mean"] - result["psnr_input"]["mean"]
        gain_patch = result["psnr_train_patch"]["mean"] - result["psnr_input_train_patch"]["mean"]
        notes.append(f"{name}: dehaze gain over input {gain:+.2f} dB at {size}px vs {gain_patch:+.2f} dB at {train_patch}px")
        if gain_patch - gain > 0.5:
            notes.append(f"{name}: gain drops at larger size -> resolution-dependent behaviour (check Fourier share)")
        fourier_full = result["branch_share_full"]["fourier"]
        fourier_patch = result["branch_share_train_patch"]["fourier"]
        if fourier_patch > 0 and abs(fourier_full - fourier_patch) / fourier_patch > 0.3:
            notes.append(f"{name}: Fourier branch share {fourier_patch:.3f} at {train_patch}px vs {fourier_full:.3f} at {size}px")
        spatial = result["routing_hazy"]["spatial_D1"] + result["routing_hazy"]["spatial_D2"]
        if spatial < 0.05:
            notes.append(f"{name}: spatial banks receive {spatial:.1%} of hazy tokens (routing collapse)")
        gate_flat = result["gate_active_flat_hazy"]["mean"]
        gate_tex = result["gate_active_textured_hazy"]["mean"]
        if abs(gate_tex - gate_flat) < 0.05:
            notes.append(f"{name}: entropy gate does not separate textured ({gate_tex:.2f}) from flat ({gate_flat:.2f}) tokens")
    names = list(per_checkpoint)
    if len(names) > 1:
        base = per_checkpoint[names[0]]["psnr"]["mean"]
        for other in names[1:]:
            notes.append(f"{other} vs {names[0]}: dehaze PSNR {per_checkpoint[other]['psnr']['mean'] - base:+.2f} dB")
    return notes


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--synthetic", action="store_true", help="ignore data and use random smooth images")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--size", type=int, default=256, help="center-crop size for the main pass")
    parser.add_argument("--train-patch", type=int, default=144)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--output", type=Path, default=Path("results/dehaze_diagnostic.json"))
    args = parser.parse_args(argv)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    source, hazy, clear, extra = load_batch(args.data_root, args.count, args.size, args.synthetic, args.seed)
    data_stats = {
        "source": source,
        "count": len(hazy),
        "size": list(hazy[0].shape[-2:]),
        "hazy_intensity": _summary([float(v) for image in hazy for v in (image.min(), image.mean(), image.max())]),
        "clear_intensity": _summary([float(v) for image in clear for v in (image.min(), image.mean(), image.max())]),
        "hazy_mean": mean(float(image.mean()) for image in hazy),
        "clear_mean": mean(float(image.mean()) for image in clear),
        "dcp_transmission": _summary([float(dark_channel_transmission(image).mean()) for image in hazy]),
        "dcp_transmission_on_clear": _summary([float(dark_channel_transmission(image).mean()) for image in clear]),
    }
    if source.startswith("synthetic"):
        data_stats["known_transmission"] = _summary([item["transmission"] for item in extra])

    per_checkpoint: dict[str, Any] = {}
    for checkpoint in args.checkpoints:
        model, report = load_model(checkpoint, device)
        model.eval()
        model.dual_domain.spatial_router.active_experts = report["active_experts"]
        result = diagnose_checkpoint(model, hazy, clear, device, args.train_patch)
        result["model_config"] = report["model_config"]
        per_checkpoint[checkpoint.name if checkpoint.name not in per_checkpoint else str(checkpoint)] = result
        print(f"{checkpoint.name}: dehaze PSNR {result['psnr']['mean']:.3f} (input {result['psnr_input']['mean']:.3f}) "
              f"SSIM {result['ssim']['mean']:.4f}; at {args.train_patch}px PSNR {result['psnr_train_patch']['mean']:.3f}")
        print(f"  routing hazy {', '.join(f'{k}={v:.3f}' for k, v in result['routing_hazy'].items())}")
        print(f"  branch share {args.size}px {result['branch_share_full']} | {args.train_patch}px {result['branch_share_train_patch']}")
        del model

    summary = {
        "data": data_stats,
        "checkpoints": per_checkpoint,
        "findings": findings(per_checkpoint, args.size, args.train_patch),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nFindings:")
    for line in summary["findings"]:
        print(" -", line)
    print(f"\nreport: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
