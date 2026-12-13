"""Shared paths and defaults. Every path can be overridden with an environment variable."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
# Recordings (HDF5) downloaded from the dataset or written by the recorder
LOGS_DIR = Path(os.getenv("ROVERNAV_LOGS", REPO_ROOT / "logs"))
# Everything generated: maps, caches, evaluation results, navigation logs
OUTPUTS_DIR = Path(os.getenv("ROVERNAV_OUTPUTS", REPO_ROOT / "outputs"))
DATASET_REPO = os.getenv("ROVERNAV_DATASET", "Ernie-Coding/earthrover-data")
SDK_URL = os.getenv("SDK_URL", "http://127.0.0.1:8000")

# Route length of one recorded lap, measured from the track survey (start cone to finish cone)
DEFAULT_ROUTE_LENGTH_M = 131.8
