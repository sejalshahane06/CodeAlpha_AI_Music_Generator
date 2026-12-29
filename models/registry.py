"""Lazy model registry, availability checks, and cached checkpoint loader."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Dict, List

from models.base import (
    CheckpointLoadError,
    CheckpointMissingError,
    ModelArchitectureMissingError,
    ModelStatus,
)
from services.config import CHECKPOINTS_DIR, MODEL_ORDER, MODEL_SPECS, ModelSpec


@dataclass(frozen=True)
class LoadedModelBundle:
    """Cached bundle containing a loaded PyTorch model and its adapter module."""

    spec: ModelSpec
    model: Any
    adapter: ModuleType
    device: str


def _import_adapter(spec: ModelSpec) -> ModuleType:
    return importlib.import_module(spec.architecture_module)


def get_spec(model_key: str) -> ModelSpec:
    if model_key not in MODEL_SPECS:
        raise KeyError(f"Unknown model key: {model_key!r}")
    return MODEL_SPECS[model_key]


def get_model_status(model_key: str) -> ModelStatus:
    """Inspect whether both the exact Colab architecture and checkpoint file exist."""
    spec = get_spec(model_key)
    checkpoint_path = CHECKPOINTS_DIR / spec.checkpoint_file
    checkpoint_exists = checkpoint_path.is_file() and checkpoint_path.stat().st_size > 0

    try:
        adapter = _import_adapter(spec)
        architecture_available = bool(getattr(adapter, "ARCHITECTURE_AVAILABLE", False))
    except Exception:
        architecture_available = False

    if architecture_available and checkpoint_exists:
        ready = True
        status_label = "Ready"
        detail_message = f"Exact architecture and `{spec.checkpoint_file}` are available for inference."
    elif not architecture_available and not checkpoint_exists:
        ready = False
        status_label = "Setup Required"
        detail_message = (
            f"Missing both the exact Colab model definition (`{spec.architecture_rel_path}`) "
            f"and checkpoint file (`checkpoints/{spec.checkpoint_file}`)."
        )
    elif not architecture_available:
        ready = False
        status_label = "Architecture Pending"
        detail_message = (
            f"Checkpoint `checkpoints/{spec.checkpoint_file}` was found, but the exact Colab "
            f"model class is still needed in `{spec.architecture_rel_path}`."
        )
    else:
        ready = False
        status_label = "Checkpoint Missing"
        detail_message = (
            f"Model definition is ready, but `checkpoints/{spec.checkpoint_file}` has not been "
            "placed in the `checkpoints/` folder yet."
        )

    return ModelStatus(
        key=spec.key,
        display_name=spec.display_name,
        short_name=spec.short_name,
        architecture_available=architecture_available,
        checkpoint_exists=checkpoint_exists,
        checkpoint_path=checkpoint_path,
        architecture_rel_path=spec.architecture_rel_path,
        ready=ready,
        status_label=status_label,
        detail_message=detail_message,
    )


def get_all_model_statuses() -> List[ModelStatus]:
    return [get_model_status(key) for key in MODEL_ORDER]


def select_device() -> str:
    """Choose CUDA if available, otherwise CPU."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _load_model_uncached(model_key: str, device: str) -> LoadedModelBundle:
    """Load one pretrained model strictly without substitution or weight fabrication."""
    spec = get_spec(model_key)
    status = get_model_status(model_key)

    if not status.architecture_available:
        raise ModelArchitectureMissingError(
            f"Cannot load {spec.display_name}: exact Colab architecture is missing from "
            f"`{spec.architecture_rel_path}`. Please paste the original model class definition "
            "from your Colab notebook."
        )

    if not status.checkpoint_exists:
        raise CheckpointMissingError(
            f"Cannot load {spec.display_name}: checkpoint file not found at "
            f"`checkpoints/{spec.checkpoint_file}`. Place the trained `.pt` file there and try again."
        )

    try:
        import torch
    except ImportError as exc:
        raise CheckpointLoadError(
            "PyTorch is required to load pretrained model checkpoints."
        ) from exc

    try:
        checkpoint_obj = torch.load(status.checkpoint_path, map_location=device, weights_only=False)
    except Exception as exc:
        raise CheckpointLoadError(
            f"Failed to read checkpoint `checkpoints/{spec.checkpoint_file}`: {exc}"
        ) from exc

    adapter = _import_adapter(spec)
    try:
        model = adapter.build_model(checkpoint_obj, device=device)
        if hasattr(model, "eval"):
            model.eval()
    except ModelArchitectureMissingError:
        raise
    except Exception as exc:
        raise CheckpointLoadError(
            f"Checkpoint `checkpoints/{spec.checkpoint_file}` could not be loaded into "
            f"`{spec.architecture_rel_path}`: {exc}"
        ) from exc

    return LoadedModelBundle(spec=spec, model=model, adapter=adapter, device=device)


def load_pretrained_model(model_key: str, use_streamlit_cache: bool = True) -> LoadedModelBundle:
    """Lazily load and cache a pretrained model checkpoint."""
    device = select_device()
    if not use_streamlit_cache:
        return _load_model_uncached(model_key, device)

    try:
        import streamlit as st
        in_runtime = bool(getattr(st, "runtime", None) and st.runtime.exists())
    except Exception:
        in_runtime = False

    if not in_runtime:
        return _load_model_uncached(model_key, device)

    return _cached_load(model_key, device, st)


def _cached_load(model_key: str, device: str, st: Any) -> LoadedModelBundle:
    if not hasattr(_cached_load, "_fn"):
        @st.cache_resource(show_spinner=False)
        def _inner(key: str, dev: str) -> LoadedModelBundle:
            return _load_model_uncached(key, dev)

        _cached_load._fn = _inner  # type: ignore[attr-defined]
    return _cached_load._fn(model_key, device)  # type: ignore[attr-defined]
