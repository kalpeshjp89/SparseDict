"""Compare ``eval_benchmarks.py`` outputs cell by cell (roadmap Phase 4).

A *cell* is one (dataset, task) PSNR. ``gate`` is the pilot go/no-go rule from
the Phase 4 plan; ``table`` marks every cell of a candidate as a win or loss
against each reference. CLI:

    python experiments/phase4_compare.py --candidate cand.json \
        --reference baseline=base.json --reference decayed_frozen=df.json \
        [--gate --mean-reference decayed_frozen --floor-reference baseline]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REAL_PAIR_CELLS = ("rain100l/derain", "rain100h/derain", "sots_outdoor/dehaze")


def cells(benchmark: dict[str, Any], metric: str = "psnr") -> dict[str, float]:
    out = {}
    for dataset, block in benchmark.get("datasets", {}).items():
        for task, values in block.get("tasks", {}).items():
            if metric in values:
                out[f"{dataset}/{task}"] = float(values[metric])
    return out


def mean(values: dict[str, float]) -> float:
    return sum(values.values()) / len(values) if values else float("nan")


def gate(
    candidate: dict[str, float],
    mean_reference: dict[str, float],
    floor_reference: dict[str, float],
    tolerance_db: float = 0.15,
) -> dict[str, Any]:
    """Pilot rule: beat the mean reference on average, beat the floor
    reference on every real-pair cell, and lose no cell to it by more than
    ``tolerance_db``. Only cells present in all three are compared."""
    shared = sorted(set(candidate) & set(mean_reference) & set(floor_reference))
    if not shared:
        raise ValueError("no benchmark cells in common")
    cand = {k: candidate[k] for k in shared}
    mean_ref = {k: mean_reference[k] for k in shared}
    floor = {k: floor_reference[k] for k in shared}
    checks = {
        "mean_above_mean_reference": mean(cand) > mean(mean_ref),
        "real_pairs_above_floor": all(cand[k] > floor[k] for k in REAL_PAIR_CELLS if k in cand),
        "no_cell_below_floor_minus_tolerance": all(cand[k] >= floor[k] - tolerance_db for k in shared),
    }
    worst = min(shared, key=lambda k: cand[k] - floor[k])
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "candidate_mean": mean(cand),
        "mean_reference_mean": mean(mean_ref),
        "worst_cell": worst,
        "worst_delta_db": cand[worst] - floor[worst],
        "cells": len(shared),
    }


def table(candidate: dict[str, float], references: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    rows = []
    for key in sorted(candidate):
        row: dict[str, Any] = {"cell": key, "candidate": round(candidate[key], 4)}
        for name, reference in references.items():
            if key in reference:
                delta = candidate[key] - reference[key]
                row[name] = round(reference[key], 4)
                row[f"delta_{name}"] = round(delta, 4)
                row[f"win_{name}"] = delta > 0
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--reference", action="append", default=[], metavar="NAME=PATH", required=True)
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--mean-reference", default="decayed_frozen")
    parser.add_argument("--floor-reference", default="baseline")
    parser.add_argument("--tolerance-db", type=float, default=0.15)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    candidate = cells(json.loads(args.candidate.read_text()))
    references = {}
    for item in args.reference:
        name, _, path = item.partition("=")
        if not path:
            parser.error(f"--reference must be NAME=PATH; got {item!r}")
        references[name] = cells(json.loads(Path(path).read_text()))
    result: dict[str, Any] = {"table": table(candidate, references), "candidate_mean": mean(candidate)}
    for name, reference in references.items():
        shared = set(candidate) & set(reference)
        result[f"wins_vs_{name}"] = sum(candidate[k] > reference[k] for k in shared)
        result[f"cells_vs_{name}"] = len(shared)
    if args.gate:
        result["gate"] = gate(candidate, references[args.mean_reference],
                              references[args.floor_reference], args.tolerance_db)
    if args.output:
        args.output.write_text(json.dumps(result, indent=1), encoding="utf-8")
    for row in result["table"]:
        print(json.dumps(row))
    summary = {k: v for k, v in result.items() if k != "table"}
    print(json.dumps(summary, indent=1))
    return 0 if not args.gate or result["gate"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
