"""Push Phase 4 Kaggle runs from this machine (needs ~/.kaggle/kaggle.json).

  python kaggle_runs/push_phase4.py inputs STAGING_DIR   # create/update the private inputs dataset
  python kaggle_runs/push_phase4.py run N                # push run N (run N>1 continues run N-1)

STAGING_DIR must contain SparseDict/phase7/... (checkpoints, locked split, Phase 3
references, Phase 4 state). Runs are private, GPU + internet, and read the SOTS
test set from its public Kaggle dataset.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUTS_SLUG = "sparsedict-phase4-inputs"
SOTS = "balraj98/synthetic-objective-testing-set-sots-reside"


def username() -> str:
    """The token's own account handle (kaggle.json's username field may differ for KGAT tokens)."""
    import os
    if os.environ.get("KAGGLE_OWNER"):
        return os.environ["KAGGLE_OWNER"]
    r = subprocess.run(["kaggle", "kernels", "list", "--mine", "--csv", "--page-size", "5"],
                       capture_output=True, text=True, env=kaggle_env(), check=True)
    owners = {line.split(",")[0].split("/")[0] for line in r.stdout.splitlines()[1:] if "/" in line}
    if len(owners) == 1:
        return owners.pop()
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    return api.config_values["username"]


def kaggle_env() -> dict:
    """New-style KGAT_ tokens must be sent as a Bearer token (KAGGLE_API_TOKEN)."""
    import os
    env = dict(os.environ)
    token_file = Path.home() / ".kaggle" / "kaggle.json"
    if "KAGGLE_API_TOKEN" not in env and token_file.is_file():
        key = json.loads(token_file.read_text()).get("key", "")
        if key.startswith("KGAT_"):
            env["KAGGLE_API_TOKEN"] = key
    return env


def kaggle(*args: str) -> None:
    print("$ kaggle", " ".join(args), flush=True)
    subprocess.run(["kaggle", *args], check=True, env=kaggle_env())


def push_inputs(staging: Path) -> None:
    assert (staging / "SparseDict" / "phase7").is_dir(), "staging dir must contain SparseDict/phase7"
    user = username()
    meta = {"title": INPUTS_SLUG, "id": f"{user}/{INPUTS_SLUG}", "licenses": [{"name": "other"}]}
    (staging / "dataset-metadata.json").write_text(json.dumps(meta, indent=1))
    exists = subprocess.run(["kaggle", "datasets", "status", f"{user}/{INPUTS_SLUG}"],
                            capture_output=True, text=True, env=kaggle_env()).returncode == 0
    if exists:
        kaggle("datasets", "version", "-p", str(staging), "-m", "update", "--dir-mode", "zip")
    else:
        kaggle("datasets", "create", "-p", str(staging), "--dir-mode", "zip")  # private by default


def push_run(number: int) -> None:
    user = username()
    slug = f"sparsedict-p4-run{number}"
    folder = Path(tempfile.mkdtemp(prefix=slug))
    driver = (HERE / "phase4_driver.py").read_text(encoding="utf-8")
    old = 'RUN_NAME = os.environ.get("P4_RUN_NAME", "run")'
    assert old in driver
    (folder / "phase4_driver.py").write_text(driver.replace(old, f'RUN_NAME = "{slug}"'), encoding="utf-8")
    meta = {
        "id": f"{user}/{slug}", "title": slug, "code_file": "phase4_driver.py",
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [f"{user}/{INPUTS_SLUG}", SOTS],
        "kernel_sources": [f"{user}/sparsedict-p4-run{number - 1}"] if number > 1 else [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    kaggle("kernels", "push", "-p", str(folder))
    shutil.rmtree(folder, ignore_errors=True)
    print(f"pushed {user}/{slug}; check with: kaggle kernels status {user}/{slug}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inputs").add_argument("staging", type=Path)
    sub.add_parser("run").add_argument("number", type=int)
    args = parser.parse_args()
    if args.command == "inputs":
        push_inputs(args.staging)
    else:
        push_run(args.number)
    return 0


if __name__ == "__main__":
    sys.exit(main())
