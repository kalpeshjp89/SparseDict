"""Roadmap TODO 2.2: frozen dictionary keeps mu(D) exactly constant for >=100
steps; a low-LR unfrozen phase with coherence regularization stays finite."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.routing_sanity_check import main


def test_frozen_dictionary_mu_is_constant_and_training_stays_finite(tmp_path: Path) -> None:
    output = tmp_path / "routing.json"
    code = main([
        "--output", str(output), "--patch", "12", "--atoms-per-expert", "16", "--top-k", "4",
        "--frozen-steps", "100", "--unfrozen-steps", "10", "--log-every", "50",
    ])
    report = json.loads(output.read_text())
    assert code == 0
    assert report["frozen_phase"]["mu_drift"] == 0.0
    assert report["nonfinite_steps"] == 0
    assert abs(sum(report["expert_utilization"]) - 1.0) < 1e-3
    terms = report["coherence_terms_end"]
    assert terms["frame_potential"] >= terms["frame_potential_floor"] - 1e-3
    assert 0.0 <= report["entropy_gate_active_fraction"]["mean"] <= 1.0
