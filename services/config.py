"""Central configuration, constants, and verified project metadata."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_CSV_PATH = PROJECT_ROOT / "results" / "final_test_results.csv"
ASSETS_DIR = PROJECT_ROOT / "assets"
DEFAULT_SEED_MIDI_PATH = ASSETS_DIR / "default_seed.mid"

# ---------------------------------------------------------------------------
# Exact Colab event encoding & decoding constants (DO NOT MODIFY)
# ---------------------------------------------------------------------------
MIN_PITCH = 21
MAX_PITCH = 108
PITCH_CLASSES = 88
DURATION_BINS = 100
VELOCITY_BINS = 16
TIME_BINS = 201
DURATION_STEP = 0.05  # seconds
TIME_STEP = 0.01  # seconds
SEQUENCE_LENGTH = 64

# ---------------------------------------------------------------------------
# Verified dataset metadata (MAESTRO v3)
# ---------------------------------------------------------------------------
DATASET_INFO: Dict[str, object] = {
    "name": "MAESTRO v3",
    "total_records": 1276,
    "train_records": 962,
    "validation_records": 137,
    "test_records": 177,
    "event_representation": "Pitch, Duration, Velocity, and Time Shift",
    "sequence_length": SEQUENCE_LENGTH,
}

# ---------------------------------------------------------------------------
# Visual palette (Warm Ivory & Acoustic Studio)
# ---------------------------------------------------------------------------
PALETTE: Dict[str, str] = {
    "bg": "#FAF8F5",
    "surface": "#FFFFFF",
    "sidebar": "#F3EFEA",
    "border": "#E6DFD6",
    "ink": "#1D1B19",
    "ink_muted": "#615B53",
    "accent": "#1F6E6C",
    "accent_soft": "#E6F1F0",
    "copper": "#C46D3B",
    "copper_soft": "#F8ECE4",
    "plum": "#6B4E8A",
    "plum_soft": "#F1ECF6",
    "slate": "#6C7F92",
    "slate_soft": "#EEF2F5",
    "warning_bg": "#FDF5E6",
    "warning_border": "#E4C07A",
    "warning_ink": "#7B5313",
    "danger_bg": "#FCEEEB",
    "danger_border": "#E3A79B",
    "danger_ink": "#8E2F1E",
    "success_bg": "#E8F4EF",
    "success_border": "#9CC8B7",
    "success_ink": "#1B5E46",
}

# ---------------------------------------------------------------------------
# Model catalog
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    key: str
    csv_name: str
    display_name: str
    short_name: str
    architecture_type: str
    checkpoint_file: str
    architecture_module: str
    architecture_rel_path: str
    color: str
    soft_color: str
    summary: str
    strength_note: str


MODEL_SPECS: Dict[str, ModelSpec] = {
    "lstm": ModelSpec(
        key="lstm",
        csv_name="LSTM",
        display_name="LSTM",
        short_name="LSTM",
        architecture_type="Recurrent Neural Network",
        checkpoint_file="lstm_best.pt",
        architecture_module="models.lstm_model",
        architecture_rel_path="models/lstm_model.py",
        color=PALETTE["slate"],
        soft_color=PALETTE["slate_soft"],
        summary=(
            "A classic recurrent neural network that processes musical events step by step, "
            "carrying a hidden state across time to model local phrasing."
        ),
        strength_note="Compact sequential baseline for comparing against attention-based models.",
    ),
    "transformer": ModelSpec(
        key="transformer",
        csv_name="Transformer",
        display_name="Transformer",
        short_name="Transformer",
        architecture_type="Attention-Based Sequence Model",
        checkpoint_file="transformer_best.pt",
        architecture_module="models.transformer_model",
        architecture_rel_path="models/transformer_model.py",
        color=PALETTE["accent"],
        soft_color=PALETTE["accent_soft"],
        summary=(
            "Uses multi-head self-attention to weigh relationships between all events in the "
            "64-step context window simultaneously."
        ),
        strength_note="Strong overall test loss (2.0431) and balanced accuracy across all four attributes.",
    ),
    "hybrid": ModelSpec(
        key="hybrid",
        csv_name="Hybrid",
        display_name="Hybrid LSTM-Transformer",
        short_name="Hybrid",
        architecture_type="Hybrid Recurrent + Attention Model",
        checkpoint_file="hybrid_best.pt",
        architecture_module="models.hybrid_model",
        architecture_rel_path="models/hybrid_model.py",
        color=PALETTE["copper"],
        soft_color=PALETTE["copper_soft"],
        summary=(
            "Combines LSTM sequential memory with Transformer attention layers to capture both "
            "immediate rhythmic flow and longer-range harmonic structure."
        ),
        strength_note="Lowest test loss (2.0379) and highest duration accuracy (50.7541%).",
    ),
    "weighted_hybrid": ModelSpec(
        key="weighted_hybrid",
        csv_name="Weighted Hybrid",
        display_name="Weighted Hybrid LSTM-Transformer",
        short_name="Weighted Hybrid",
        architecture_type="Duration-Weighted Hybrid Model",
        checkpoint_file="hybrid_weighted_best.pt",
        architecture_module="models.hybrid_model",
        architecture_rel_path="models/hybrid_model.py",
        color=PALETTE["plum"],
        soft_color=PALETTE["plum_soft"],
        summary=(
            "Fine-tuned from the Hybrid architecture using duration class weights to reduce "
            "the short-duration collapse observed in the original Hybrid model."
        ),
        strength_note="Highest pitch (32.5965%), velocity (33.4836%), and time (29.6764%) accuracy.",
    ),
}

MODEL_ORDER = ["lstm", "transformer", "hybrid", "weighted_hybrid"]
