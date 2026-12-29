"""Inference-only music generation pipeline.

Strictly enforces:
- No training or fine-tuning inside the app.
- No silent fallback or substitution between models.
- Uses the exact loaded checkpoint and adapter module for the selected model.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

from models.base import ATTRIBUTE_HEADS, ModelUnavailableError
from models.registry import load_pretrained_model
from services.config import SEQUENCE_LENGTH
from services.midi_processor import (
    EventTuple,
    MIDISummary,
    decode_events_to_midi_bytes,
    encode_midi_to_events,
    extract_midi_summary,
    load_midi_from_bytes,
    prepare_seed_window,
)


@dataclass(frozen=True)
class GenerationSettings:
    """User-configurable sampling parameters."""

    generation_length: int = 128
    temperature: float = 1.0
    top_k: int = 16
    random_seed: Optional[int] = None


@dataclass(frozen=True)
class GenerationOutput:
    """Result returned after a successful pretrained inference run."""

    model_key: str
    model_display_name: str
    midi_bytes: bytes
    filename: str
    summary: MIDISummary
    generated_events_count: int
    settings: GenerationSettings
    created_at: str
    device: str


def sample_next_token(
    logits,
    temperature: float = 1.0,
    top_k: int = 0,
    generator=None,
) -> int:
    """Sample a single token index using temperature scaling and optional top-k filtering."""
    import torch

    if logits.ndim > 1:
        logits = logits.reshape(-1)

    if temperature <= 0.0:
        return int(torch.argmax(logits).item())

    scaled = logits.float() / float(temperature)

    if top_k is not None and 0 < int(top_k) < scaled.numel():
        k = int(top_k)
        top_vals, _ = torch.topk(scaled, k)
        threshold = top_vals[-1]
        scaled = scaled.masked_fill(scaled < threshold, float("-inf"))

    probs = torch.softmax(scaled, dim=-1)
    # Guard against numerical edge cases
    if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
        return int(torch.argmax(logits).item())

    sampled = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(sampled.item())


def generate_music(
    model_key: str,
    seed_midi_bytes: bytes,
    seed_filename: str,
    settings: GenerationSettings,
) -> GenerationOutput:
    """Generate symbolic music from a seed MIDI using the selected pretrained model.

    Raises `ModelArchitectureMissingError`, `CheckpointMissingError`, or
    `CheckpointLoadError` if the requested model is not ready — never substitutes.
    """
    import torch

    # Validate the seed MIDI first so users get immediate feedback on bad uploads.
    seed_midi = load_midi_from_bytes(seed_midi_bytes, filename=seed_filename)
    seed_events = encode_midi_to_events(seed_midi)
    context: List[EventTuple] = prepare_seed_window(seed_events, SEQUENCE_LENGTH)

    # Strictly load the requested model (lazy + cached in Streamlit).
    bundle = load_pretrained_model(model_key)

    generator = None
    if settings.random_seed is not None:
        generator = torch.Generator(device="cpu").manual_seed(int(settings.random_seed))

    generated: List[EventTuple] = []
    with torch.no_grad():
        for _ in range(int(settings.generation_length)):
            window: Sequence[EventTuple] = context[-SEQUENCE_LENGTH:]
            logits_by_head: Dict[str, torch.Tensor] = bundle.adapter.predict_next_logits(
                bundle.model, window, device=bundle.device
            )

            missing_heads = [h for h in ATTRIBUTE_HEADS if h not in logits_by_head]
            if missing_heads:
                raise ModelUnavailableError(
                    f"Model adapter for `{bundle.spec.display_name}` did not return expected "
                    f"logit heads: {', '.join(missing_heads)}."
                )

            sampled_values = []
            for head in ATTRIBUTE_HEADS:
                val = sample_next_token(
                    logits_by_head[head].detach().to("cpu"),
                    temperature=settings.temperature,
                    top_k=settings.top_k,
                    generator=generator,
                )
                # Original Colab convention: duration_head predicts 0..99, while
                # duration_embedding (101 rows) and events_to_midi use 1-indexed 1..100.
                if head == "duration":
                    val += 1
                sampled_values.append(val)

            next_event: Tuple[int, int, int, int] = tuple(sampled_values)  # type: ignore[assignment]
            generated.append(next_event)
            context.append(next_event)

    full_sequence = context[-len(generated) - min(len(seed_events), SEQUENCE_LENGTH):]
    midi_bytes = decode_events_to_midi_bytes(full_sequence)
    output_midi = load_midi_from_bytes(midi_bytes, filename="generated.mid")
    summary = extract_midi_summary(output_midi, raw_bytes=midi_bytes)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"ai_music_studio_{bundle.spec.key}_{timestamp}.mid"

    return GenerationOutput(
        model_key=bundle.spec.key,
        model_display_name=bundle.spec.display_name,
        midi_bytes=midi_bytes,
        filename=filename,
        summary=summary,
        generated_events_count=len(generated),
        settings=settings,
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        device=bundle.device,
    )
