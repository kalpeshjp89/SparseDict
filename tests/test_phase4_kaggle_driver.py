"""Kaggle driver: folder layout and cell adaptation (no GPU, no network)."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _driver(tmp_path: Path):
    spec = importlib.util.spec_from_file_location("phase4_driver", ROOT / "kaggle_runs" / "phase4_driver.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.INPUTS = tmp_path / "input"
    module.WORKING = tmp_path / "working"
    module.MIRROR = module.WORKING / "drive_mirror" / "SparseDict"
    module.CONTENT = tmp_path / "content"
    return module


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_layout_seeds_inputs_then_previous_run_and_copies_sots(tmp_path: Path) -> None:
    d = _driver(tmp_path)
    # Kaggle unwraps the uploaded SparseDict/ folder: the inputs dataset has phase7/ at its root
    _write(d.INPUTS / "sparsedict-phase4-inputs" / "phase7/roadmap_phase4/plan.json", '{"from": "inputs"}')
    _write(d.INPUTS / "sparsedict-phase4-inputs" / "phase7/stage_c_run4/best.pt", "ckpt")
    _write(d.INPUTS / "sparsedict-p4-run1" / "drive_mirror/SparseDict/phase7/roadmap_phase4/plan.json",
           '{"from": "run1"}')
    _write(d.INPUTS / d.SOTS_SLUG / "SOTS" / "outdoor" / "gt" / "1.png", "img")
    symlinked = True
    try:
        d.setup_layout()
    except OSError:  # symlinks need extra rights on Windows; the link is the last step
        if os.name != "nt":
            raise
        symlinked = False
    assert json.loads((d.MIRROR / "phase7/roadmap_phase4/plan.json").read_text()) == {"from": "run1"}
    assert (d.MIRROR / "phase7/stage_c_run4/best.pt").read_text() == "ckpt"
    # the dataset root is copied as a whole: same tree as `kaggle datasets download --unzip`
    assert (d.CONTENT / "datasets" / "SOTS" / "SOTS" / "outdoor" / "gt" / "1.png").is_file()
    if symlinked:
        link = d.CONTENT / "drive" / "MyDrive" / "SparseDict"
        assert (link / "phase7/stage_c_run4/best.pt").is_file()


def test_layout_requires_the_inputs_dataset(tmp_path: Path) -> None:
    d = _driver(tmp_path)
    (d.INPUTS / d.SOTS_SLUG).mkdir(parents=True)
    with pytest.raises(AssertionError, match="inputs dataset"):
        d.setup_layout()


def test_adapt_drops_drive_mount_and_sets_session_minutes(tmp_path: Path) -> None:
    d = _driver(tmp_path)
    cells = json.loads((ROOT / "experiments" / "roadmap_phase4_colab.ipynb").read_text(encoding="utf-8"))["cells"]
    sources = ["".join(c["source"]) for c in cells]
    setup = d.adapt(1, sources[1])
    assert "drive.mount" not in setup and "google.colab" not in setup
    main_cell = d.adapt(10, sources[10])
    minutes = int(main_cell.split("SESSION_MINUTES = ")[1].split()[0])
    assert 500 <= minutes <= int((d.SESSION_HOURS - d.FINAL_RESERVE_HOURS) * 60)
    for index in (1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12):
        compile(d.adapt(index, sources[index]), f"cell{index}", "exec")
