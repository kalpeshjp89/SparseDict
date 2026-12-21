"""Build the Phase 4 real-pair manifests (roadmap Phase 4, obs #62).

Pairs a degraded folder with its clean folder by relative path (falling back to
the file stem), e.g. Rain13K ``train/input`` <-> ``train/target`` and RESIDE-6K
``train/hazy`` <-> ``train/GT``. Two guards keep the test sets out of training:

- exact: SHA-256 of the file bytes of every clean *and* degraded training image
  against every image of the benchmark sets (``evaluation.benchmark_sets``);
- near-duplicate: 32x32 grayscale thumbnails, zero-mean and unit-norm, with a
  correlation above ``--near-threshold`` against any benchmark clean image
  (catches resized or re-encoded copies).

Pairs are split train/validation by clean-image content group, so the same
clean picture never appears on both sides. Output CSVs have the columns
``image_path,low_quality_path,task`` read by ``data.universal_loader``.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.degradations import TASK_SCALES  # noqa: E402
from data.micro_loader import SUPPORTED_EXTENSIONS  # noqa: E402
from evaluation.benchmark_sets import content_hash, load_benchmark_set  # noqa: E402

DEFAULT_TEST_SETS = ("sots_outdoor", "sots_indoor", "rain100l", "rain100h", "cbsd68", "urban100")


def _images(directory: Path) -> list[Path]:
    return sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def pair_folders(degraded_dir: Path, clean_dir: Path) -> tuple[list[tuple[Path, Path]], int]:
    """Match degraded -> clean by relative path, then by stem. Returns (pairs, unmatched)."""
    clean = _images(clean_dir)
    by_relative = {path.relative_to(clean_dir).with_suffix("").as_posix(): path for path in clean}
    by_stem: dict[str, Path] = {}
    for path in clean:
        by_stem.setdefault(path.stem, path)
    pairs: list[tuple[Path, Path]] = []
    unmatched = 0
    for degraded in _images(degraded_dir):
        key = degraded.relative_to(degraded_dir).with_suffix("").as_posix()
        target = by_relative.get(key) or by_stem.get(degraded.stem)
        if target is None:
            unmatched += 1
            continue
        pairs.append((target, degraded))
    return pairs, unmatched


def thumbnail(path: Path, size: int = 32) -> torch.Tensor:
    """Zero-mean, unit-norm grayscale thumbnail used for near-duplicate search."""
    with Image.open(path) as image:
        gray = image.convert("L")
        pixels = torch.frombuffer(bytearray(gray.tobytes()), dtype=torch.uint8)
        tensor = pixels.view(1, 1, gray.height, gray.width).to(torch.float32)
    small = F.interpolate(tensor, size=(size, size), mode="area").flatten()
    small = small - small.mean()
    return small / small.norm().clamp_min(1e-6)


def test_fingerprints(data_root: Path, names: list[str]) -> tuple[set[str], torch.Tensor, dict[str, int]]:
    """Exact hashes of every test image and thumbnails of every clean test image."""
    hashes: set[str] = set()
    thumbs: list[torch.Tensor] = []
    counts: dict[str, int] = {}
    for name in names:
        try:
            bench = load_benchmark_set(name, data_root)
        except FileNotFoundError:
            counts[name] = 0
            continue
        counts[name] = len(bench)
        for target, source in zip(bench.targets, bench.inputs):
            hashes.add(content_hash(target))
            if source is not None:
                hashes.add(content_hash(source))
        for target in dict.fromkeys(bench.targets):
            thumbs.append(thumbnail(target))
    matrix = torch.stack(thumbs) if thumbs else torch.zeros(0, 32 * 32)
    return hashes, matrix, counts


def build(
    sources: list[tuple[str, Path, Path]],
    data_root: Path,
    test_sets: list[str],
    validation_fraction: float,
    seed: int,
    near_threshold: float,
) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, Any]]:
    test_hashes, test_thumbs, test_counts = test_fingerprints(data_root, test_sets)
    stats: dict[str, Any] = {
        "options": {
            "validation_fraction": validation_fraction,
            "seed": seed,
            "near_threshold": near_threshold,
            "test_sets": test_counts,
        },
        "sources": {},
    }
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for task, degraded_dir, clean_dir in sources:
        if task not in TASK_SCALES or TASK_SCALES[task] != 1:
            raise ValueError(f"paired task must be a same-size task; got {task!r}")
        pairs, unmatched = pair_folders(degraded_dir, clean_dir)
        clean_hash: dict[Path, str] = {}
        near_cache: dict[str, bool] = {}
        exact_dropped = near_dropped = 0
        kept = 0
        for target, degraded in pairs:
            digest = clean_hash.get(target)
            if digest is None:
                digest = clean_hash[target] = content_hash(target)
            if digest in test_hashes or content_hash(degraded) in test_hashes:
                exact_dropped += 1
                continue
            if digest not in near_cache:
                near = False
                if len(test_thumbs):
                    near = bool((test_thumbs @ thumbnail(target)).max() > near_threshold)
                near_cache[digest] = near
            if near_cache[digest]:
                near_dropped += 1
                continue
            groups[digest].append(
                {"image_path": str(target), "low_quality_path": str(degraded), "task": task}
            )
            kept += 1
        stats["sources"][f"{task}:{degraded_dir}"] = {
            "pairs": len(pairs),
            "unmatched_degraded": unmatched,
            "unique_clean": len(set(clean_hash.values())),
            "dropped_exact_test_match": exact_dropped,
            "dropped_near_test_match": near_dropped,
            "kept": kept,
        }
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    validation_count = int(round(len(keys) * validation_fraction))
    validation_keys = set(keys[:validation_count])
    train = [row for key in sorted(groups) if key not in validation_keys for row in groups[key]]
    validation = [row for key in sorted(groups) if key in validation_keys for row in groups[key]]
    per_task: dict[str, dict[str, int]] = defaultdict(lambda: {"train": 0, "validation": 0})
    for row in train:
        per_task[row["task"]]["train"] += 1
    for row in validation:
        per_task[row["task"]]["validation"] += 1
    stats["splits"] = {
        "train_rows": len(train),
        "validation_rows": len(validation),
        "clean_groups": len(keys),
        "validation_groups": validation_count,
        "per_task": dict(per_task),
    }
    return train, validation, stats


def _write(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_path", "low_quality_path", "task"])
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--source", nargs=3, action="append", metavar=("TASK", "DEGRADED_DIR", "CLEAN_DIR"), required=True,
        help="e.g. --source derain Rain13K/train/input Rain13K/train/target (repeatable)",
    )
    parser.add_argument("--data-root", type=Path, required=True, help="root holding the benchmark sets")
    parser.add_argument("--test-sets", nargs="+", default=list(DEFAULT_TEST_SETS))
    parser.add_argument("--train-output", type=Path, required=True)
    parser.add_argument("--validation-output", type=Path, required=True)
    parser.add_argument("--stats-output", type=Path, required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--near-threshold", type=float, default=0.98)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args(argv)
    if not 0.0 <= args.validation_fraction < 1.0:
        parser.error("--validation-fraction must be in [0, 1)")
    sources = []
    for task, degraded, clean in args.source:
        degraded_dir, clean_dir = Path(degraded), Path(clean)
        if not degraded_dir.is_dir() or not clean_dir.is_dir():
            parser.error(f"source folders must exist: {degraded_dir}, {clean_dir}")
        sources.append((task.strip().lower(), degraded_dir, clean_dir))
    train, validation, stats = build(
        sources, args.data_root, args.test_sets, args.validation_fraction, args.seed, args.near_threshold
    )
    if not train:
        parser.error("no training pairs left after matching and leakage filtering")
    _write(args.train_output, train)
    _write(args.validation_output, validation)
    args.stats_output.parent.mkdir(parents=True, exist_ok=True)
    args.stats_output.write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps({"splits": stats["splits"], "sources": stats["sources"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
