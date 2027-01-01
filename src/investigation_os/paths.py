"""Centralized repository path constants (single source of truth).

STUDY GUIDE — WHY THIS FILE EXISTS:
- Motive: Different computers (Windows, Mac, Linux, or cloud servers) store the project
  folder in different places. If 10 different scripts each typed out folder names by hand,
  moving or renaming one folder would break the whole project.
- What it adds: Every script asks THIS one file where data, trained models, and JSON
  exports live. `Path(__file__).resolve().parents[2]` automatically finds the main
  `semiconductor-investigation-os` folder no matter whose computer runs the code.
"""

from pathlib import Path

# Main root folder of the repository (`semiconductor-investigation-os/`).
REPO_ROOT = Path(__file__).resolve().parents[2]

# `src/` holds all reusable Python code; `synthetic/` holds the 5,450 simulated wafer datasets.
SRC_DIR = REPO_ROOT / "src"
SYNTHETIC_DIR = SRC_DIR / "investigation_os" / "synthetic"

# `outputs/` holds everything our trained Process Correlation Agent produces:
#   - `artifacts/`: the saved trained XGBoost model (`.ubj`), healthy baseline (`.npz`), and scores.
#   - `exports/`  : the per-wafer 8-key JSON result files (`.jsonl`) ready for downstream agents.
OUTPUTS_DIR = REPO_ROOT / "outputs"
PC_OUTPUTS_DIR = OUTPUTS_DIR / "process_correlation"
PC_ARTIFACTS_DIR = PC_OUTPUTS_DIR / "artifacts"
PC_EXPORTS_DIR = PC_OUTPUTS_DIR / "exports"
