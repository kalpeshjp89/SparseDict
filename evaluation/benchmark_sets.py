"""Benchmark test sets with clean-only ground truth.

Two kinds of sets:

- *Synthetic* sets list clean ground-truth images only; every task's input is
  synthesized from them with :func:`data.degradations.synthesize` (the exact
  training degradations). Degraded copies that ship next to the clean images
  (CBSD68 ``noisy*``, SOTS ``hazy``, Rain ``input``) are excluded.
- *Paired* sets use the real degraded inputs that ship with the benchmark
  (SOTS indoor/outdoor hazy -> clear, Rain100L/H rainy -> clean). These are
  the protocols papers report for dehazing and deraining.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
CLEAN_FOLDER_NAMES = {"clear", "gt", "ground_truth", "clean", "target", "norain"}
DEGRADED_FOLDER_NAMES = {"hazy", "haze", "input", "rain", "rainy", "lr", "low", "degraded"}
_DEGRADED_FOLDER_PATTERN = re.compile(r"^(noisy\d*|lr_?x?\d*|x\d)$", re.IGNORECASE)

SYNTHETIC_SETS = ("urban100", "cbsd68", "sots")
PAIRED_SETS = {
    "sots_indoor": ("dehaze", ("SOTS", "indoor")),
    "sots_outdoor": ("dehaze", ("SOTS", "outdoor")),
    "rain100l": ("derain", ("Outdoor-Rain", "test", "Rain100L")),
    "rain100h": ("derain", ("Outdoor-Rain", "test", "Rain100H")),
}


@dataclass
class BenchmarkSet:
    name: str
    kind: str  # "synthetic" or "paired"
    targets: list[Path]
    inputs: list[Path | None]
    task: str | None = None  # fixed task for paired sets
    notes: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.targets)

    def fingerprint(self, root: Path) -> str:
        """SHA-256 of the sorted (target, input) relative paths: a split hash."""
        digest = hashlib.sha256()
        for target, source in zip(self.targets, self.inputs):
            digest.update(_relative(target, root).encode())
            digest.update(b"|")
            digest.update(_relative(source, root).encode() if source else b"-")
            digest.update(b"\n")
        return digest.hexdigest()


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _images(directory: Path) -> list[Path]:
    return sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _is_degraded_folder(name: str) -> bool:
    lowered = name.casefold()
    return lowered in DEGRADED_FOLDER_NAMES or bool(_DEGRADED_FOLDER_PATTERN.match(lowered))


def _clean_images(directory: Path) -> list[Path]:
    """Images under ``directory`` that do not sit in a degraded-copy folder."""
    return [
        path for path in _images(directory)
        if not any(_is_degraded_folder(part) for part in path.relative_to(directory).parts[:-1])
    ]


def _find_dir(root: Path, *candidates: str) -> Path | None:
    for name in candidates:
        path = root / name
        if path.is_dir():
            return path
    lowered = {name.casefold() for name in candidates}
    if root.is_dir():
        for child in root.iterdir():
            if child.is_dir() and child.name.casefold() in lowered:
                return child
    return None


def synthetic_set(name: str, data_root: Path) -> BenchmarkSet:
    """Clean ground truth for a synthetic-degradation benchmark."""
    data_root = Path(data_root)
    if name == "urban100":
        root = _find_dir(data_root, "Urban100", "urban100")
        if root is None:
            raise FileNotFoundError(f"Urban100 not found under {data_root}")
        targets = _clean_images(root)
        # Some mirrors ship LR files next to HR with an _LR/_x{s} suffix.
        targets = [p for p in targets if not re.search(r"(_lr|_x\d|lrbi)", p.stem, re.IGNORECASE)]
        notes = []
    elif name == "cbsd68":
        root = _find_dir(data_root, "CBSD68", "cbsd68")
        if root is None:
            raise FileNotFoundError(f"CBSD68 not found under {data_root}")
        # One clean copy only: prefer lossless PNG over the JPEG 'original'.
        chosen = None
        for preferred in ("original_png", "original", "clean", "gt"):
            matches = sorted(
                p for p in root.rglob("*") if p.is_dir() and p.name.casefold() == preferred
            )
            matches = [p for p in matches if _images(p)]
            if matches:
                chosen = matches[0]
                break
        targets = _images(chosen) if chosen else _clean_images(root)
        notes = [f"clean folder: {_relative(chosen, data_root) if chosen else 'root'}"]
    elif name == "sots":
        root = _find_dir(data_root, "SOTS", "sots")
        if root is None:
            raise FileNotFoundError(f"SOTS not found under {data_root}")
        folders = sorted(
            p for p in root.rglob("*")
            if p.is_dir() and p.name.casefold() in CLEAN_FOLDER_NAMES and _images(p)
        )
        targets = sorted({img for folder in folders for img in _images(folder)})
        notes = [f"clean folders: {[_relative(f, data_root) for f in folders]}"]
    else:
        raise ValueError(f"unknown synthetic benchmark {name!r}; use one of {SYNTHETIC_SETS}")
    if not targets:
        raise FileNotFoundError(f"no clean images found for {name} under {data_root}")
    return BenchmarkSet(name, "synthetic", targets, [None] * len(targets), notes=notes)


def _pair_key(stem: str) -> str:
    """Map a degraded filename stem to its ground-truth stem.

    SOTS hazy files are ``<id>_<beta>[_<A>]`` (indoor ``1400_1``, outdoor
    ``0001_0.8_0.2``); Rain100 mirrors use identical names or
    ``rain-<n>`` / ``norain-<n>``.
    """
    stem = re.sub(r"^(no)?rain[-_]?", "", stem, flags=re.IGNORECASE)
    return stem.split("_")[0]


def paired_set(name: str, data_root: Path) -> BenchmarkSet:
    """Real degraded/clean pairs (SOTS hazy, Rain100 rainy)."""
    if name not in PAIRED_SETS:
        raise ValueError(f"unknown paired benchmark {name!r}; use one of {sorted(PAIRED_SETS)}")
    task, parts = PAIRED_SETS[name]
    root = Path(data_root)
    for part in parts:
        found = _find_dir(root, part)
        if found is None:
            raise FileNotFoundError(f"{name}: {'/'.join(parts)} not found under {data_root}")
        root = found
    clean_dir = _find_dir(root, "clear", "gt", "target", "norain", "clean", "ground_truth")
    degraded_dir = _find_dir(root, "hazy", "haze", "input", "rain", "rainy")
    if clean_dir is None or degraded_dir is None:
        raise FileNotFoundError(f"{name}: need clean and degraded folders under {root}")
    clean_by_key: dict[str, Path] = {}
    for path in _images(clean_dir):
        clean_by_key.setdefault(_pair_key(path.stem), path)
    targets, inputs, unmatched = [], [], 0
    for degraded in _images(degraded_dir):
        target = clean_by_key.get(_pair_key(degraded.stem))
        if target is None:
            unmatched += 1
            continue
        targets.append(target)
        inputs.append(degraded)
    if not targets:
        raise FileNotFoundError(f"{name}: no degraded image matched a clean image")
    notes = [
        f"clean: {_relative(clean_dir, Path(data_root))}",
        f"degraded: {_relative(degraded_dir, Path(data_root))}",
        f"pairs={len(targets)} unmatched_inputs={unmatched}",
    ]
    return BenchmarkSet(name, "paired", targets, inputs, task=task, notes=notes)


def load_benchmark_set(name: str, data_root: Path) -> BenchmarkSet:
    if name in PAIRED_SETS:
        return paired_set(name, data_root)
    return synthetic_set(name, data_root)


def content_hash(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()
