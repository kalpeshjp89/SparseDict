"""Roadmap TODO 2.1: end-to-end shape, finiteness, transform, slicing and
gradient-flow audit of MasterMoETopKRestorer.

Dead parameters are pinned in ``evaluation/architecture_audit.py``
(KNOWN_ZERO_GRADIENT / TOP1_ZERO_GRADIENT) with reasons. If a fix brings one
back to life, or a new dead branch appears, these tests fail on purpose.
"""

from __future__ import annotations

import pytest
import torch

from evaluation.architecture_audit import (
    active_atom_rows,
    dead_parameters,
    expected_dead,
    gradient_norms,
    transform_roundtrip_errors,
)
from models.moe_topk_restorer import MasterMoETopKRestorer

ATOMS = 16


def _model(global_context_dim: int = 16) -> MasterMoETopKRestorer:
    torch.manual_seed(0)
    model = MasterMoETopKRestorer(
        d=16, atoms_per_expert=ATOMS, top_k=4, noise_std=0.1,
        entropy_kappa=0.1, global_context_dim=global_context_dim,
    )
    model.train()
    return model


def _warm_start(model: MasterMoETopKRestorer) -> None:
    """One SGD step on every scale so zero-initialized output layers (affine
    head, FiLM, reconstruction) stop masking upstream gradients."""
    model.dual_domain.spatial_router.active_experts = 2
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    for scale in (1, 2, 3, 4):
        optimizer.zero_grad()
        image = torch.rand(2, 3, 12, 12)
        _, losses = model(image, reference=torch.rand(2, 3, 12 * scale, 12 * scale), scale_factor=scale)
        (losses["charbonnier"] + losses["gradient_difference"]).backward()
        optimizer.step()


@pytest.mark.parametrize("scale", [1, 2, 3, 4])
@pytest.mark.parametrize("global_context_dim", [0, 16])
def test_output_shape_and_finiteness(scale: int, global_context_dim: int) -> None:
    model = _model(global_context_dim).eval()
    with torch.no_grad():
        prediction, losses = model(torch.rand(2, 3, 12, 10), scale_factor=scale)
    assert prediction.shape == (2, 3, 12 * scale, 10 * scale)
    assert torch.isfinite(prediction).all()
    assert all(torch.isfinite(value) for value in losses.values())


def test_transforms_reconstruct_exactly() -> None:
    errors = transform_roundtrip_errors()
    assert errors["haar_dwt"] < 1e-5
    assert errors["rfft_polar"] < 1e-5


@pytest.mark.parametrize("scale,limit", [(1, ATOMS), (2, ATOMS // 2), (3, 3 * ATOMS // 4), (4, ATOMS)])
def test_dynamic_slicing_limits_active_atoms(scale: int, limit: int) -> None:
    model = _model()
    model.dual_domain.spatial_router.active_experts = 4  # route to every bank
    rows = active_atom_rows(model, torch.rand(2, 3, 12, 12), scale)
    assert max(rows) <= limit, rows
    assert max(rows) > limit - 3, rows  # the slice is actually used, not just bounded


@pytest.mark.parametrize("active_experts", [2, 1])
@pytest.mark.parametrize("scale", [1, 2, 3, 4])
def test_gradient_flow_matches_documented_dead_set(active_experts: int, scale: int) -> None:
    model = _model()
    _warm_start(model)
    model.dual_domain.spatial_router.active_experts = active_experts
    torch.manual_seed(scale)
    norms = gradient_norms(
        model, torch.rand(2, 3, 12, 12), torch.rand(2, 3, 12 * scale, 12 * scale), scale
    )
    assert all(torch.isfinite(torch.tensor(value)) for value in norms.values())
    dead = dead_parameters(norms)
    expected = expected_dead(set(norms), active_experts, scale)
    assert dead == expected, {"unexpected_dead": sorted(dead - expected), "now_alive": sorted(expected - dead)}


def test_core_components_receive_gradients_in_top1() -> None:
    model = _model()
    _warm_start(model)
    model.dual_domain.spatial_router.active_experts = 1
    norms = gradient_norms(model, torch.rand(2, 3, 12, 12), torch.rand(2, 3, 12, 12), 1)
    for prefix in ("stem.", "global_context_stem.", "film_layer.", "affine_head.",
                   "dual_domain.projections.", "dual_domain.dictionary", "dual_domain.fusion_conv.",
                   "reconstruction."):
        alive = [name for name, value in norms.items() if name.startswith(prefix) and value > 0]
        assert alive, f"no gradient reaches {prefix}"
