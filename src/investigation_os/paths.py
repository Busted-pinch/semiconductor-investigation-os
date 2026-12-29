"""Centralized repository path constants (single source of truth)."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
SYNTHETIC_DIR = SRC_DIR / "investigation_os" / "synthetic"

OUTPUTS_DIR = REPO_ROOT / "outputs"
PC_OUTPUTS_DIR = OUTPUTS_DIR / "process_correlation"
PC_ARTIFACTS_DIR = PC_OUTPUTS_DIR / "artifacts"
PC_EXPORTS_DIR = PC_OUTPUTS_DIR / "exports"
