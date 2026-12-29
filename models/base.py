"""Base interfaces, status models, and explicit errors for pretrained models.

This application is strictly inference-only and refuses to fabricate model
architectures, invent checkpoint weights, or substitute one model for another.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple


class ModelUnavailableError(RuntimeError):
    """Base error raised when a requested pretrained model cannot be run."""


class ModelArchitectureMissingError(ModelUnavailableError):
    """Raised when the exact Colab PyTorch architecture has not been supplied yet."""


class CheckpointMissingError(ModelUnavailableError):
    """Raised when the expected pretrained `.pt` checkpoint file is absent."""


class CheckpointLoadError(ModelUnavailableError):
    """Raised when a checkpoint file exists but cannot be loaded into the architecture."""


@dataclass(frozen=True)
class ModelStatus:
    """Live readiness status for a single model."""

    key: str
    display_name: str
    short_name: str
    architecture_available: bool
    checkpoint_exists: bool
    checkpoint_path: Path
    architecture_rel_path: str
    ready: bool
    status_label: str
    detail_message: str


# Expected output head names matching the 4-attribute event representation.
ATTRIBUTE_HEADS: Tuple[str, ...] = ("pitch", "duration", "velocity", "time")


def expected_head_sizes() -> Dict[str, int]:
    """Return exact vocabulary sizes derived from the Colab encoding constants."""
    from services.config import DURATION_BINS, PITCH_CLASSES, TIME_BINS, VELOCITY_BINS

    return {
        "pitch": PITCH_CLASSES,
        "duration": DURATION_BINS,
        "velocity": VELOCITY_BINS,
        "time": TIME_BINS,
    }
