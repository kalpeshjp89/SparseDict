"""Run the Phase 4 Colab notebook cells unattended in a Kaggle GPU session.

The Colab notebook (experiments/roadmap_phase4_colab.ipynb) stays the single
source of truth: this driver clones the repo, rebuilds Colab's folder layout
under /content with symlinks, and executes the notebook's own cells in order.

* /content/drive/MyDrive/SparseDict -> /kaggle/working/drive_mirror/SparseDict
  (seeded from the private inputs dataset, then from the previous run's output)
  so every path, manifest hash and resume check matches the Colab runs.
* /content/datasets holds the downloads (VM disk, not saved).
* SOTS comes from the attached Kaggle dataset, so no Kaggle key is needed.

Each run continues where the previous one stopped (pilot -> main -> final);
cells whose results already exist finish instantly. Status for the operator:
/kaggle/working/run_status.json and run.log.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

RUN_NAME = os.environ.get("P4_RUN_NAME", "run")
BRANCH = "roadmap/phase4-training"
SESSION_HOURS = 11.0          # Kaggle GPU sessions end at 12 h; keep a margin
FINAL_RESERVE_HOURS = 1.3     # time kept for cells 11-12 after the main run
STARTED = time.time()

WORKING = Path("/kaggle/working")
INPUTS = Path("/kaggle/input")
MIRROR = WORKING / "drive_mirror" / "SparseDict"
CONTENT = Path("/content")
REPO = CONTENT / "SparseDict"
STATUS = WORKING / "run_status.json"
status: dict = {"run": RUN_NAME, "cells": {}, "started_unix": STARTED}


def hours() -> float:
    return (time.time() - STARTED) / 3600.0


def save_status(**extra) -> None:
    status.update(extra, elapsed_hours=round(hours(), 3), updated_unix=time.time())
    STATUS.write_text(json.dumps(status, indent=1))


SOTS_SLUG = "synthetic-objective-testing-set-sots-reside"


def input_dirs(name: str) -> list[Path]:
    """Directories called ``name`` under /kaggle/input (dataset/kernel mounts vary in depth)."""
    if not INPUTS.is_dir():
        return []
    found = []
    for root, dirs, _ in os.walk(INPUTS, followlinks=True):   # Kaggle mounts can be symlinks
        if name in dirs:
            found.append(Path(root) / name)
        if Path(root).name == SOTS_SLUG:   # do not walk the thousands of SOTS images
            dirs[:] = []
    return sorted(found)


def setup_layout() -> None:
    MIRROR.mkdir(parents=True, exist_ok=True)
    # Kaggle unwraps the uploaded SparseDict/ folder, so the inputs dataset holds phase7/ at its root;
    # earlier runs' outputs keep drive_mirror/SparseDict/phase7.
    phase7 = [p for p in input_dirs("phase7") if (p / "stage_c_run4").is_dir() or (p / "roadmap_phase4").is_dir()]
    seeds = [p for p in phase7 if "drive_mirror" not in p.parts]      # private inputs dataset
    previous = [p for p in phase7 if "drive_mirror" in p.parts]       # earlier runs' outputs
    assert seeds, "private inputs dataset (phase7/...) is not attached"
    for source in seeds + previous:   # newest state wins
        shutil.copytree(source, MIRROR / "phase7", dirs_exist_ok=True)
        print("seeded from", source, flush=True)
    data = CONTENT / "datasets"
    data.mkdir(parents=True, exist_ok=True)
    # same tree as `kaggle datasets download --unzip` into DATA_ROOT/SOTS on Colab
    sots = input_dirs(SOTS_SLUG)
    assert sots, f"SOTS dataset (balraj98/{SOTS_SLUG}) is not attached"
    if not (data / "SOTS").exists():
        shutil.copytree(sots[0], data / "SOTS")
    print("SOTS from", sots[0], flush=True)
    drive = CONTENT / "drive" / "MyDrive"
    drive.mkdir(parents=True, exist_ok=True)
    link = drive / "SparseDict"
    if not link.exists():
        link.symlink_to(MIRROR, target_is_directory=True)


def gpu_check() -> None:
    import torch
    assert torch.cuda.is_available(), "no GPU in this Kaggle session (enable_gpu must be true)"
    name = torch.cuda.get_device_name(0)
    x = torch.randn(2, 3, 64, 64, device="cuda")
    torch.nn.functional.conv2d(x, torch.randn(8, 3, 3, 3, device="cuda")).sum().item()
    status["gpu"] = name
    status["torch"] = torch.__version__
    print("GPU OK:", name, "torch", torch.__version__, flush=True)


def clone() -> None:
    if not REPO.exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/kalpeshjp89/SparseDict.git", str(REPO)], check=True)
    subprocess.run(["git", "-C", str(REPO), "fetch", "-q", "origin", BRANCH], check=True)
    subprocess.run(["git", "-C", str(REPO), "checkout", "-q", "-B", BRANCH, f"origin/{BRANCH}"], check=True)


def notebook_cells() -> list[str]:
    nb = json.loads((REPO / "experiments" / "roadmap_phase4_colab.ipynb").read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"]]


def adapt(index: int, source: str) -> str:
    if index == 1:  # no Drive mount on Kaggle: the symlinked mirror stands in for it
        source = source.replace("from google.colab import drive\n", "")
        source = source.replace("drive.mount('/content/drive', force_remount=True)\n", "")
        assert "drive.mount" not in source
    if index == 10:  # one long Kaggle session instead of 150-minute Colab chunks
        minutes = max(10, int((SESSION_HOURS - FINAL_RESERVE_HOURS - hours()) * 60))
        old = "SESSION_MINUTES = 150"
        assert old in source
        source = source.replace(old, f"SESSION_MINUTES = {minutes}")
    return source


def main() -> int:
    WORKING.mkdir(parents=True, exist_ok=True)
    log = open(WORKING / "run.log", "a", buffering=1)

    class Tee:  # Kaggle's own log plus run.log in the saved output
        def __init__(self, stream):
            self.stream = stream
        def write(self, text):
            self.stream.write(text); log.write(text)
        def flush(self):
            self.stream.flush(); log.flush()
        def __getattr__(self, name):  # isatty, encoding, fileno ... from the real stream
            return getattr(self.stream, name)
    sys.stdout, sys.stderr = Tee(sys.__stdout__), Tee(sys.__stderr__)
    save_status(state="starting")
    try:
        gpu_check()
        setup_layout()
        clone()
        cells = notebook_cells()
        namespace: dict = {"__name__": "__main__", "display": print}
        order = [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]  # cell 2 = Kaggle key for SOTS: not needed here
        for index in order:
            title = cells[index].splitlines()[0]
            if index == 7 and (MIRROR / "phase7" / "roadmap_phase4" / "pytest_phase4_kaggle.txt").is_file():
                continue
            if index in (11, 12):
                main_status = MIRROR / "phase7" / "roadmap_phase4" / "main" / "trainer_status.json"
                done = main_status.is_file() and json.loads(main_status.read_text()).get("status") == "completed"
                if not done or hours() > SESSION_HOURS - FINAL_RESERVE_HOURS + 0.3:
                    save_status(state="stopped_before_final", reason="main run not completed or no time left")
                    return 0
            print(f"\n########## cell {index}: {title} ({hours():.2f} h)", flush=True)
            save_status(state="running", cell=index)
            started = time.time()
            exec(compile(adapt(index, cells[index]), f"cell{index}", "exec"), namespace)
            status["cells"][str(index)] = round((time.time() - started) / 60, 1)
            if index == 7:
                shutil.copy(MIRROR / "phase7" / "roadmap_phase4" / "pytest_phase4_t4.txt",
                            MIRROR / "phase7" / "roadmap_phase4" / "pytest_phase4_kaggle.txt")
            if index == 10:
                trainer = json.loads((MIRROR / "phase7" / "roadmap_phase4" / "main" / "trainer_status.json").read_text())
                status["main"] = trainer
                if trainer.get("status") != "completed":
                    save_status(state=f"main_{trainer.get('status')}")
                    return 0
        save_status(state="finished")
    except BaseException as exc:  # keep the outputs: report instead of crashing the kernel
        traceback.print_exc()
        save_status(state="error", error=f"{type(exc).__name__}: {exc}"[:2000])
    finally:
        log.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
