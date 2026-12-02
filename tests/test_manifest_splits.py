"""Manifest builder: legacy output unchanged, plus stratified splits, test-set
exclusion, de-duplication, and a stats report with stable split hashes."""

from __future__ import annotations

import csv
import json
import random
import shutil
from pathlib import Path

import pytest
from PIL import Image

from scripts.make_universal_manifest import main


def _make_dir(root: Path, name: str, count: int, offset: int) -> Path:
    directory = root / name
    directory.mkdir(parents=True)
    for index in range(count):
        Image.new("RGB", (8, 8), color=(offset + index, 7, 9)).save(directory / f"{index:03d}.png")
    return directory


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def _images(path: Path) -> list[str]:
    seen: list[str] = []
    for row in _rows(path):
        if row["image_path"] not in seen:
            seen.append(row["image_path"])
    return seen


def _run(tmp_path: Path, dirs: list[Path], *extra: str) -> tuple[Path, Path]:
    train, validation = tmp_path / "train.csv", tmp_path / "val.csv"
    argv = []
    for directory in dirs:
        argv += ["--image-dir", str(directory)]
    argv += ["--tasks", "sr2,denoise25", "--train-output", str(train),
             "--validation-output", str(validation), "--validation-fraction", "0.2",
             "--seed", "2027", *extra]
    assert main(argv) == 0
    return train, validation


@pytest.fixture()
def dirs(tmp_path: Path) -> list[Path]:
    root = tmp_path / "data"
    return [_make_dir(root, "big", 40, 0), _make_dir(root, "small_a", 5, 100),
            _make_dir(root, "small_b", 5, 200)]


def test_default_split_is_unchanged_legacy_algorithm(tmp_path: Path, dirs: list[Path]) -> None:
    train, validation = _run(tmp_path, dirs)
    images = sorted(p.resolve() for d in dirs for p in d.rglob("*.png"))
    random.Random(2027).shuffle(images)
    count = max(1, round(len(images) * 0.2))
    assert _images(validation) == [str(p) for p in images[:count]]
    assert _images(train) == [str(p) for p in images[count:]]


def test_stratified_split_covers_every_dataset_early(tmp_path: Path, dirs: list[Path]) -> None:
    train, validation = _run(tmp_path, dirs, "--stratify")
    val_images = _images(validation)
    parents = [Path(p).parent.name for p in val_images]
    assert parents.count("big") == 8 and parents.count("small_a") == 1 and parents.count("small_b") == 1
    # The trainer validates on the first N images: the first 3 must span all sources.
    assert set(parents[:3]) == {"big", "small_a", "small_b"}
    assert not set(val_images) & set(_images(train))


def test_exclude_dir_removes_test_images_by_content(tmp_path: Path, dirs: list[Path]) -> None:
    benchmark = tmp_path / "benchmark"
    benchmark.mkdir()
    shutil.copy(dirs[1] / "000.png", benchmark / "renamed_test_image.png")
    stats = tmp_path / "stats.json"
    train, validation = _run(tmp_path, dirs, "--exclude-dir", str(benchmark), "--stats-output", str(stats))
    used = set(_images(train)) | set(_images(validation))
    assert str((dirs[1] / "000.png").resolve()) not in used
    report = json.loads(stats.read_text())
    assert report["excluded_test_images"]["count"] == 1


def test_dedupe_content_drops_byte_identical_copies(tmp_path: Path, dirs: list[Path]) -> None:
    copy_dir = tmp_path / "data" / "copies"
    copy_dir.mkdir()
    shutil.copy(dirs[0] / "001.png", copy_dir / "dup.png")
    stats = tmp_path / "stats.json"
    train, validation = _run(tmp_path, dirs + [copy_dir], "--dedupe-content", "--stats-output", str(stats))
    report = json.loads(stats.read_text())
    assert report["duplicates_removed"]["count"] == 1
    used = set(_images(train)) | set(_images(validation))
    assert len(used) == 50


def test_stats_report_counts_and_stable_hashes(tmp_path: Path, dirs: list[Path]) -> None:
    stats = tmp_path / "stats.json"
    _run(tmp_path, dirs, "--stratify", "--stats-output", str(stats))
    first = json.loads(stats.read_text())
    assert first["splits"]["validation"]["images"] == 10
    assert first["splits"]["train"]["images"] == 40
    assert first["splits"]["train"]["rows_per_task"] == {"denoise25": 40, "sr2": 40}
    assert first["train_validation_overlap"] == 0
    assert sum(first["splits"]["train"]["images_per_source"].values()) == 40
    _run(tmp_path, dirs, "--stratify", "--stats-output", str(stats))
    second = json.loads(stats.read_text())
    for split in ("train", "validation"):
        assert first["splits"][split]["image_set_sha256"] == second["splits"][split]["image_set_sha256"]
