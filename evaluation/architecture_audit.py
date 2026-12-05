"""Architecture, gradient-flow and routing audits (roadmap TODO 2.1 / 2.2).

Used by ``tests/test_architecture_audit.py`` (CPU, tiny model) and by
``experiments/diagnose_dehaze.py`` / ``experiments/routing_sanity_check.py``
on real checkpoints.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from models.modules.dual_domain_moe import haar_dwt2, haar_idwt2
from models.moe_topk_restorer import MasterMoETopKRestorer, charbonnier_loss, mutual_coherence_of

# Parameters that receive no gradient by construction, with the reason.
# The audit test asserts the observed dead set equals this list, so a fix (or
# a new dead branch) shows up as a test failure that must be acknowledged.
KNOWN_ZERO_GRADIENT = {
    "entropy_gate.vocab_proj.weight": (
        "EntropyGate uses entropy only through a hard 0/1 threshold and the "
        "adaptive k, which forward() never uses (_effective_top_k is dead code)"
    ),
    "dual_domain.spatial_router.global_context_proj.weight": (
        "router projects global context only when its width differs from "
        "global_context_dim, but gc_proj already outputs that width"
    ),
    "dual_domain.spatial_router.global_context_proj.bias": "same as global_context_proj.weight",
}
# Extra dead parameters when the router keeps a single expert (Stage C).
# Load-balance loss cannot help either: its inputs are the exact 0/1 gates.
TOP1_ZERO_GRADIENT = {
    "dual_domain.spatial_router.fc1.weight": "top-1 softmax over one logit is exactly 1",
    "dual_domain.spatial_router.fc1.bias": "top-1 softmax over one logit is exactly 1",
    "dual_domain.spatial_router.fc2.weight": "top-1 softmax over one logit is exactly 1",
    "dual_domain.spatial_router.fc2.bias": "top-1 softmax over one logit is exactly 1",
    "dual_domain.spatial_router.scale_embedding.weight": "router input; router is gradient-free in top-1",
    "gc_proj.weight": "only feeds the router (exists when d != global_context_dim)",
    "gc_proj.bias": "only feeds the router (exists when d != global_context_dim)",
}


def expected_dead(parameter_names: set[str], active_experts: int, scale_factor: int) -> set[str]:
    """Parameters the audit expects to receive no gradient (after training starts)."""
    expected = set(KNOWN_ZERO_GRADIENT)
    if active_experts == 1:
        expected |= set(TOP1_ZERO_GRADIENT)
    # Heads for other output scales are legitimately unused.
    unused_heads = [str(s) for s in (2, 3, 4) if s != scale_factor]
    expected |= {n for n in parameter_names if any(n.startswith(f"super_resolution_heads.{s}.") for s in unused_heads)}
    if scale_factor != 1:
        expected |= {"reconstruction.weight", "reconstruction.bias"}
    return expected & parameter_names


def gradient_norms(
    model: MasterMoETopKRestorer,
    image: torch.Tensor,
    reference: torch.Tensor,
    scale_factor: int,
    loss_keys: tuple[str, ...] = ("charbonnier", "gradient_difference", "load_balance", "coherence"),
) -> dict[str, float]:
    """Backward one batch and return the gradient L2 norm of every trainable
    parameter (0.0 when it received no gradient)."""
    model.zero_grad(set_to_none=True)
    _, losses = model(image, reference=reference, scale_factor=scale_factor)
    total = sum(losses[key] for key in loss_keys)
    if not torch.isfinite(total):
        raise FloatingPointError(f"non-finite loss {float(total)}")
    total.backward()
    norms = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        grad = parameter.grad
        norms[name] = 0.0 if grad is None else float(grad.norm())
    return norms


def dead_parameters(norms: dict[str, float]) -> set[str]:
    return {name for name, norm in norms.items() if norm == 0.0}


def transform_roundtrip_errors(channels: int = 8, size: int = 32, seed: int = 0) -> dict[str, float]:
    """Max abs reconstruction error of Haar DWT and real FFT round trips (fp32)."""
    x = torch.randn(2, channels, size, size, generator=torch.Generator().manual_seed(seed))
    haar = (haar_idwt2(*haar_dwt2(x)) - x).abs().max().item()
    spectrum = torch.fft.rfft2(x, norm="backward")
    amplitude, phase = spectrum.abs(), torch.angle(spectrum)
    fft = (torch.fft.irfft2(torch.polar(amplitude, phase), s=x.shape[-2:], norm="backward") - x).abs().max().item()
    return {"haar_dwt": haar, "rfft_polar": fft}


def active_atom_rows(model: MasterMoETopKRestorer, image: torch.Tensor, scale_factor: int) -> list[int]:
    """Number of leading dictionary rows per bank that receive gradient from
    the restoration loss alone (verifies dynamic dictionary slicing)."""
    model.zero_grad(set_to_none=True)
    batch, _, height, width = image.shape
    reference = torch.rand(batch, 3, height * scale_factor, width * scale_factor)
    prediction, _ = model(image, reference=reference, scale_factor=scale_factor)
    charbonnier_loss(prediction, reference).backward()
    grad = model.dual_domain.dictionary.grad
    rows = []
    for bank in range(grad.size(0)):
        nonzero = (grad[bank].abs().sum(dim=-1) > 0).nonzero().flatten()
        rows.append(int(nonzero.max()) + 1 if nonzero.numel() else 0)
    return rows


def coherence_terms(dictionary: torch.Tensor, temperature: float = 0.005) -> dict[str, Any]:
    """Decompose the in-model coherence loss for a (E, M, d) dictionary.

    Reports the frame potential against its tight-frame floor
    E * (M^2/d - M): when the two match, the frame-potential term has no
    useful gradient left, so only the (heavily down-weighted) hinge and the
    optional smooth-max limb can move the mutual coherence.
    """
    with torch.no_grad():
        banks, atoms, dim = dictionary.shape
        normalized = dictionary / (dictionary.norm(dim=-1, keepdim=True) + 1e-8)
        gram = normalized @ normalized.transpose(-1, -2)
        identity = torch.eye(atoms, dtype=gram.dtype)
        off = (gram * (1 - identity)).abs()
        frame_potential = float(((gram - identity) ** 2).sum())
        floor = banks * (atoms * atoms / dim - atoms) if atoms > dim else 0.0
        welch = math.sqrt((atoms - dim) / (dim * (atoms - 1))) if atoms > dim else 0.0
        hinge = float((off - welch).clamp_min(0).pow(2).sum() / (atoms * (atoms - 1)))
        smooth_max = float(temperature * torch.logsumexp(off.flatten(1) / temperature, dim=-1).max())
        per_bank_mu = [float(mutual_coherence_of(dictionary[bank])) for bank in range(banks)]
    return {
        "frame_potential": frame_potential,
        "frame_potential_floor": floor,
        "frame_potential_excess": frame_potential - floor,
        "hinge": hinge,
        "welch_bound": welch,
        "smooth_max": smooth_max,
        "mu_per_bank": per_bank_mu,
        "mu": max(per_bank_mu),
    }
