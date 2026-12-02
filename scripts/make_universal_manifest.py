"""Create reproducible train/validation CSV manifests from clean image folders."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.micro_loader import SUPPORTED_EXTENSIONS
from data.universal_loader import TASK_SCALES


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image-dir",
        type=Path,
        action="append",
        required=True,
        help="Clean image directory; repeat for additional dataset directories.",
    )
    parser.add_argument(
        "--tasks",
        default="sr2,sr3,sr4,denoise15,denoise25,denoise50,derain,desnow,dehaze,lowlight,jpeg",
        help="Comma-separated task names from data.universal_loader.TASK_SCALES.",
    )
    parser.add_argument(
        "--paired-manifest",
        type=Path,
        action="append",
        default=[],
        help=(
            "Optional CSV with image_path,low_quality_path,task columns; "
            "repeat to add real paired examples."
        ),
    )
    parser.add_argument("--train-output", type=Path, required=True)
    parser.add_argument("--validation-output", type=Path, required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument(
        "--stratify",
        action="store_true",
        help=(
            "Split each --image-dir separately (same fraction per source dataset) and "
            "interleave validation rows across sources, so the trainer's first-N "
            "validation samples cover every dataset. Off = legacy global split."
        ),
    )
    parser.add_argument(
        "--exclude-dir",
        type=Path,
        action="append",
        default=[],
        help=(
            "Benchmark/test image directory whose images (matched by file content) "
            "must not appear in train or validation; repeat for several sets."
        ),
    )
    parser.add_argument(
        "--dedupe-content",
        action="store_true",
        help="Drop byte-identical duplicate images (keeps the first by sorted path).",
    )
    parser.add_argument(
        "--stats-output",
        type=Path,
        help="Write a JSON report: images/rows per dataset, split, and task, split hashes, leakage.",
    )
    args = parser.parse_args(argv)

    tasks = [task.strip().lower() for task in args.tasks.split(",") if task.strip()]
    if not tasks or any(task not in TASK_SCALES for task in tasks):
        parser.error(f"--tasks must use names from {', '.join(TASK_SCALES)}")
    if not 0.0 < args.validation_fraction < 1.0:
        parser.error("--validation-fraction must be between 0 and 1")

    images: set[Path] = set()
    source_of: dict[Path, str] = {}
    for directory in args.image_dir:
        if not directory.is_dir():
            parser.error(f"image directory does not exist: {directory}")
        found = {
            path.resolve()
            for path in directory.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        }
        label = str(directory.resolve())
        for path in found:
            source_of.setdefault(path, label)
        images.update(found)
    paired_rows: dict[Path, list[tuple[str, Path]]] = defaultdict(list)
    for paired_manifest in args.paired_manifest:
        if not paired_manifest.is_file():
            parser.error(f"paired manifest does not exist: {paired_manifest}")
        with paired_manifest.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            required = {"image_path", "low_quality_path", "task"}
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                parser.error(
                    f"{paired_manifest} must contain columns "
                    "image_path,low_quality_path,task"
                )
            for line, row in enumerate(reader, start=2):
                target = _resolve_path(paired_manifest, row["image_path"])
                low_quality = _resolve_path(
                    paired_manifest, row["low_quality_path"]
                )
                task = row["task"].strip().lower()
                if task not in TASK_SCALES:
                    parser.error(
                        f"unsupported paired task {task!r} at "
                        f"{paired_manifest}:{line}"
                    )
                if not target.is_file() or not low_quality.is_file():
                    parser.error(
                        f"paired paths must exist at {paired_manifest}:{line}"
                    )
                images.add(target)
                source_of.setdefault(target, f"paired:{paired_manifest.resolve()}")
                paired_rows[target].append((task, low_quality))

    duplicates_removed: list[str] = []
    if args.dedupe_content:
        seen: dict[str, Path] = {}
        for path in sorted(images):
            digest = _content_hash(path)
            if digest in seen:
                images.discard(path)
                duplicates_removed.append(str(path))
            else:
                seen[digest] = path
    excluded: list[str] = []
    if args.exclude_dir:
        test_hashes: set[str] = set()
        for directory in args.exclude_dir:
            if not directory.is_dir():
                parser.error(f"exclude directory does not exist: {directory}")
            test_hashes.update(
                _content_hash(path)
                for path in directory.rglob("*")
                if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
            )
        for path in sorted(images):
            if _content_hash(path) in test_hashes:
                images.discard(path)
                excluded.append(str(path))

    images = sorted(images)
    if len(images) < 2:
        parser.error("at least two readable image files are required")

    if args.stratify:
        rng = random.Random(args.seed)
        groups: dict[str, list[Path]] = defaultdict(list)
        for path in images:
            groups[source_of[path]].append(path)
        validation_groups, training_images = [], []
        for label in sorted(groups):
            members = sorted(groups[label])
            rng.shuffle(members)
            count = round(len(members) * args.validation_fraction) if len(members) > 1 else 0
            validation_groups.append(members[:count])
            training_images.extend(members[count:])
        validation_images = _interleave(validation_groups)
        if not validation_images:
            parser.error("the stratified split left no validation images")
    else:
        random.Random(args.seed).shuffle(images)
        validation_count = max(1, round(len(images) * args.validation_fraction))
        validation_images = images[:validation_count]
        training_images = images[validation_count:]
    if not training_images:
        parser.error("the split left no training images")

    _write_manifest(args.train_output, training_images, tasks, paired_rows)
    _write_manifest(args.validation_output, validation_images, tasks, paired_rows)
    if args.stats_output:
        stats = {
            "options": {
                "seed": args.seed,
                "validation_fraction": args.validation_fraction,
                "stratify": args.stratify,
                "dedupe_content": args.dedupe_content,
                "tasks": tasks,
                "image_dirs": [str(path.resolve()) for path in args.image_dir],
                "exclude_dirs": [str(path.resolve()) for path in args.exclude_dir],
            },
            "splits": {
                name: _split_stats(split, tasks, paired_rows, source_of)
                for name, split in (("train", training_images), ("validation", validation_images))
            },
            "duplicates_removed": {"count": len(duplicates_removed), "paths": duplicates_removed},
            "excluded_test_images": {"count": len(excluded), "paths": excluded},
            "train_validation_overlap": len(set(training_images) & set(validation_images)),
        }
        args.stats_output.parent.mkdir(parents=True, exist_ok=True)
        args.stats_output.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(
        f"images={len(images)} train_images={len(training_images)} "
        f"validation_images={len(validation_images)} tasks={len(tasks)}"
        + (f" duplicates_removed={len(duplicates_removed)}" if args.dedupe_content else "")
        + (f" excluded_test_images={len(excluded)}" if args.exclude_dir else "")
    )
    print(f"train_manifest={args.train_output}")
    print(f"validation_manifest={args.validation_output}")
    if args.stats_output:
        print(f"stats={args.stats_output}")
    return 0


def _content_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _interleave(groups: list[list[Path]]) -> list[Path]:
    """Round-robin across groups so any prefix covers every dataset."""
    ordered: list[Path] = []
    for position in range(max((len(group) for group in groups), default=0)):
        ordered.extend(group[position] for group in groups if position < len(group))
    return ordered


def _split_hash(paths: list[Path]) -> str:
    return hashlib.sha256("\n".join(sorted(path.as_posix() for path in paths)).encode()).hexdigest()


def _split_stats(
    paths: list[Path],
    tasks: list[str],
    paired_rows: dict[Path, list[tuple[str, Path]]],
    source_of: dict[Path, str],
) -> dict:
    per_source: dict[str, int] = defaultdict(int)
    rows_per_task: dict[str, int] = defaultdict(int)
    for path in paths:
        per_source[source_of[path]] += 1
        for task in tasks:
            rows_per_task[task] += 1
        for task, _ in paired_rows.get(path, []):
            rows_per_task[f"{task} (paired)"] += 1
    return {
        "images": len(paths),
        "rows": sum(rows_per_task.values()),
        "images_per_source": dict(sorted(per_source.items())),
        "rows_per_task": dict(sorted(rows_per_task.items())),
        "image_set_sha256": _split_hash(paths),
    }


def _resolve_path(manifest: Path, value: str) -> Path:
    path = Path(value.strip()).expanduser()
    if not path.is_absolute():
        path = manifest.parent / path
    return path.resolve()


def _write_manifest(
    path: Path,
    images: list[Path],
    tasks: list[str],
    paired_rows: dict[Path, list[tuple[str, Path]]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("image_path", "task", "low_quality_path"))
        for image in images:
            for task in tasks:
                writer.writerow((str(image), task, ""))
            for task, low_quality in paired_rows.get(image, []):
                writer.writerow((str(image), task, str(low_quality)))


if __name__ == "__main__":
    raise SystemExit(main())
