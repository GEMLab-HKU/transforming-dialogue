"""Filesystem layout and global constants.

Three locations are configurable (environment variables or CLI flags):

* ``TD_DATA_DIR``         raw public corpora (see the README)
* ``TD_ANNOTATIONS_DIR``  returned annotation sheets (see the README)
* ``TD_WORK_DIR``         everything the pipeline generates

The frozen episode manifests shipped with the repository live in ``design/``.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DESIGN_DIR = REPO_ROOT / "design"
CODEBOOK_PATH = REPO_ROOT / "codebook" / "CODEBOOK_THEORY_GROUNDED_V1.0.md"

DATA_DIR = Path(os.environ.get("TD_DATA_DIR", REPO_ROOT / "data" / "raw")).expanduser().resolve()
ANNOTATIONS_DIR = Path(os.environ.get("TD_ANNOTATIONS_DIR", REPO_ROOT / "annotations")).expanduser().resolve()
WORK_DIR = Path(os.environ.get("TD_WORK_DIR", REPO_ROOT / "work")).expanduser().resolve()

DATASETS = ("qatd", "talkmoves", "bridge")
DATASET_LABEL = {"qatd": "QATD", "talkmoves": "TalkMoves", "bridge": "Bridge"}
T_LEVELS = ("T1", "T2", "T3", "T4")

CODEBOOK_SHA256 = "0928f284e4b2a383d75603ec55575d4ed5a1fdb6300c7a94bee1400290e72375"

# Frozen seeds
SEED_ASSIGNMENT = 20260918
SEED_BRIDGE = SEED_ASSIGNMENT + 3
BOOTSTRAP_SEED = 20261128
ANALYSIS_SEED = 20260919


def materials_dir(dataset: str) -> Path:
    p = WORK_DIR / "materials" / dataset
    p.mkdir(parents=True, exist_ok=True)
    return p


def sheet_path(dataset: str, coder: str) -> Path:
    """Blank coder-facing sheet (coder is 'A' or 'B')."""
    return materials_dir(dataset) / f"sheet_coder{coder}.csv"


def key_path(dataset: str) -> Path:
    """Researcher-side key mapping opaque item ids to episodes and conditions."""
    return materials_dir(dataset) / "key.csv"


def pairs_path(dataset: str) -> Path:
    p = WORK_DIR / "pairs"
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{dataset}.csv"


def stage_dir(name: str) -> Path:
    p = WORK_DIR / "results" / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def annotation_path(name: str, coder: str) -> Path:
    """Returned annotation sheet, e.g. ``qatd_transformation`` / ``A``."""
    return ANNOTATIONS_DIR / f"{name}_coder{coder}.csv"


def resolve_raw(dataset: str) -> Path:
    """Locate a raw corpus inside ``DATA_DIR`` and fail with a clear message."""
    candidates = {
        "qatd": [DATA_DIR / "qatd2k" / "train.csv", DATA_DIR / "qatd" / "train.csv"],
        "talkmoves": [
            DATA_DIR / "talkmoves" / "data" / "Subset 2",
            DATA_DIR / "talkmoves" / "Subset 2",
        ],
        "bridge": [DATA_DIR / "bridge" / "official_hf", DATA_DIR / "bridge"],
    }[dataset]
    for c in candidates:
        if dataset == "bridge":
            if (c / "train.json").exists():
                return c
        elif c.exists():
            return c
    raise FileNotFoundError(
        f"Raw corpus '{dataset}' not found. Looked in: "
        + ", ".join(str(c) for c in candidates)
        + ". See the README for download instructions."
    )
