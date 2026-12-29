"""MIDI validation, metadata extraction, and Colab-compatible event encoding/decoding.

Exact encoding constants preserved from the original Colab notebook:
- MIN_PITCH = 21, MAX_PITCH = 108, PITCH_CLASSES = 88
- DURATION_BINS = 100 (DURATION_STEP = 0.05 s)
- VELOCITY_BINS = 16
- TIME_BINS = 201 (TIME_STEP = 0.01 s)
- SEQUENCE_LENGTH = 64

NOTE: When you provide your original Colab notebook, confirm any subtle
binning/clamping/rounding edge cases (e.g., velocity bin formula or EOS/pad
token conventions) match your exact preprocessing cell.
"""

from __future__ import annotations

import io
import sys
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from services.config import (
    DEFAULT_SEED_MIDI_PATH,
    DURATION_BINS,
    DURATION_STEP,
    MAX_PITCH,
    MIN_PITCH,
    PITCH_CLASSES,
    SEQUENCE_LENGTH,
    TIME_BINS,
    TIME_STEP,
    VELOCITY_BINS,
)

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

# Encoded event tuple: (pitch_idx, duration_idx, velocity_idx, time_shift_idx)
EventTuple = Tuple[int, int, int, int]


class MIDIValidationError(ValueError):
    """Raised when an uploaded or generated MIDI file is invalid or empty."""


class PrettyMIDIMissingError(RuntimeError):
    """Raised when the `pretty_midi` package is not installed."""


@dataclass(frozen=True)
class MIDISummary:
    """Concise summary of a MIDI file's actual contents."""

    total_notes: int
    unique_pitches: int
    pitch_min: int
    pitch_max: int
    pitch_min_name: str
    pitch_max_name: str
    duration_seconds: float
    note_density: float
    tempo_bpm: float
    instrument_count: int
    file_size_bytes: Optional[int]


def _require_pretty_midi():
    try:
        import pretty_midi

        return pretty_midi
    except ImportError as exc:
        raise PrettyMIDIMissingError(
            "`pretty_midi` is not installed in the active Python environment "
            f"(`{sys.executable}`). Install it with: "
            f"`\"{sys.executable}\" -m pip install pretty_midi` "
            "and restart Streamlit."
        ) from exc


def load_default_seed_bytes() -> Optional[Tuple[bytes, str]]:
    """Load the bundled default MIDI seed file if present on disk."""
    if DEFAULT_SEED_MIDI_PATH.is_file() and DEFAULT_SEED_MIDI_PATH.stat().st_size > 0:
        return DEFAULT_SEED_MIDI_PATH.read_bytes(), DEFAULT_SEED_MIDI_PATH.name
    return None


def midi_pitch_to_name(pitch: int) -> str:
    """Convert MIDI pitch number (e.g. 60) to scientific pitch name (e.g. 'C4')."""
    pitch_int = int(pitch)
    octave = (pitch_int // 12) - 1
    note = NOTE_NAMES[pitch_int % 12]
    return f"{note}{octave}"


def load_midi_from_bytes(midi_bytes: bytes, filename: str = "input.mid"):
    """Validate and parse raw MIDI bytes into a PrettyMIDI object."""
    pretty_midi = _require_pretty_midi()

    if not midi_bytes:
        raise MIDIValidationError(f"`{filename}` is empty (0 bytes).")

    # Basic SMF / RMID header check before calling PrettyMIDI
    if not (midi_bytes.startswith(b"MThd") or (midi_bytes.startswith(b"RIFF") and b"RMID" in midi_bytes[:16])):
        raise MIDIValidationError(
            f"`{filename}` does not appear to be a valid Standard MIDI file (missing MThd header)."
        )

    try:
        midi_obj = pretty_midi.PrettyMIDI(io.BytesIO(midi_bytes))
    except Exception as exc:
        raise MIDIValidationError(f"Could not parse `{filename}` as MIDI: {exc}") from exc

    notes = extract_all_notes(midi_obj)
    if not notes:
        raise MIDIValidationError(f"`{filename}` contains no playable note events.")

    return midi_obj


def extract_all_notes(midi_obj) -> List[object]:
    """Return all non-drum notes sorted by start time, then pitch."""
    notes = []
    for instrument in midi_obj.instruments:
        if getattr(instrument, "is_drum", False):
            continue
        notes.extend(instrument.notes)
    if not notes:
        # Fallback: include drum notes only if there are no pitched notes at all
        for instrument in midi_obj.instruments:
            notes.extend(instrument.notes)
    notes.sort(key=lambda n: (n.start, n.pitch, n.end))
    return notes


def extract_midi_summary(midi_obj, raw_bytes: Optional[bytes] = None) -> MIDISummary:
    """Calculate summary metadata from an actual PrettyMIDI object."""
    notes = extract_all_notes(midi_obj)
    if not notes:
        raise MIDIValidationError("Cannot summarize a MIDI file with zero notes.")

    pitches = np.array([int(n.pitch) for n in notes], dtype=int)
    pitch_min = int(pitches.min())
    pitch_max = int(pitches.max())
    duration = float(midi_obj.get_end_time())
    if duration <= 0.0:
        duration = max(float(n.end) for n in notes) - min(float(n.start) for n in notes)
    density = float(len(notes) / duration) if duration > 0 else 0.0

    try:
        tempo_bpm = float(midi_obj.estimate_tempo())
    except Exception:
        tempo_bpm = 120.0

    return MIDISummary(
        total_notes=int(len(notes)),
        unique_pitches=int(len(np.unique(pitches))),
        pitch_min=pitch_min,
        pitch_max=pitch_max,
        pitch_min_name=midi_pitch_to_name(pitch_min),
        pitch_max_name=midi_pitch_to_name(pitch_max),
        duration_seconds=duration,
        note_density=density,
        tempo_bpm=tempo_bpm,
        instrument_count=len(midi_obj.instruments),
        file_size_bytes=len(raw_bytes) if raw_bytes is not None else None,
    )


def validate_event_constants() -> bool:
    """Sanity-check that pitch range matches the exact number of pitch classes."""
    return (MAX_PITCH - MIN_PITCH + 1) == PITCH_CLASSES


def encode_midi_to_events(midi_obj) -> List[EventTuple]:
    """Encode PrettyMIDI notes matching `midi_to_events` from AI_Music_Generation_Project.ipynb (Cell 07).

    Exact ranges:
    - pitch:      [21, 108] -> 0..87 (notes outside range skipped)
    - duration:   max(1, min(100, round((end - start) / 0.05))) -> 1..100 (1-indexed!)
    - velocity:   min(15, max(0, int((note.velocity - 1) * 16 / 128))) -> 0..15
    - time_shift: min(200, max(0, round((note.start - previous_start) / 0.01))) -> 0..200
                  with previous_start initialized to 0.0
    """
    notes = []
    for instrument in midi_obj.instruments:
        for note in instrument.notes:
            if MIN_PITCH <= note.pitch <= MAX_PITCH:
                notes.append(note)

    if not notes:
        raise MIDIValidationError("No playable piano notes found in the valid pitch range (21–108).")

    notes.sort(key=lambda n: (n.start, n.pitch, n.end))

    events: List[EventTuple] = []
    previous_start = 0.0

    for note in notes:
        pitch = int(note.pitch) - MIN_PITCH

        duration = max(
            1,
            min(
                DURATION_BINS,
                int(round((float(note.end) - float(note.start)) / DURATION_STEP)),
            ),
        )

        velocity = min(
            VELOCITY_BINS - 1,
            max(0, int((int(note.velocity) - 1) * VELOCITY_BINS / 128)),
        )

        time_shift = min(
            TIME_BINS - 1,
            max(0, int(round((float(note.start) - previous_start) / TIME_STEP))),
        )

        events.append((pitch, duration, velocity, time_shift))
        previous_start = float(note.start)

    return events


def decode_events_to_midi_bytes(
    events: Sequence[EventTuple],
    program: int = 0,
    instrument_name: str = "Acoustic Grand Piano",
) -> bytes:
    """Decode (pitch, duration, velocity, time_shift) matching `events_to_midi` (Cell 61).

    Reverses the exact Colab encoding:
    - pitch:      pitch_token + 21
    - duration:   duration_token * 0.05  (duration_token in 1..100)
    - velocity:   max(1, min(127, int((velocity_token + 0.5) * 128 / 16)))
    - time_shift: time_token * 0.01
    """
    if not events:
        raise MIDIValidationError("Cannot decode an empty event sequence to MIDI.")

    pretty_midi = _require_pretty_midi()
    midi_obj = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=program, name=instrument_name)

    current_time = 0.0
    for pitch_tok, dur_tok, vel_tok, time_tok in events:
        pitch = int(np.clip(pitch_tok, 0, PITCH_CLASSES - 1)) + MIN_PITCH
        d_tok = int(np.clip(dur_tok, 1, DURATION_BINS))
        v_tok = int(np.clip(vel_tok, 0, VELOCITY_BINS - 1))
        t_tok = int(np.clip(time_tok, 0, TIME_BINS - 1))

        duration = d_tok * DURATION_STEP
        velocity = max(1, min(127, int((v_tok + 0.5) * 128 / VELOCITY_BINS)))

        current_time += t_tok * TIME_STEP
        note = pretty_midi.Note(
            velocity=velocity,
            pitch=pitch,
            start=float(current_time),
            end=float(current_time + duration),
        )
        instrument.notes.append(note)

    midi_obj.instruments.append(instrument)
    buffer = io.BytesIO()
    midi_obj.write(buffer)
    return buffer.getvalue()


def prepare_seed_window(
    events: Sequence[EventTuple],
    sequence_length: int = SEQUENCE_LENGTH,
) -> List[EventTuple]:
    """Return the trailing context window of up to `sequence_length` events."""
    if not events:
        raise MIDIValidationError("Seed event sequence is empty.")
    if len(events) >= sequence_length:
        return list(events[-sequence_length:])
    # Left-pad with the first event only if shorter than the required window
    pad_needed = sequence_length - len(events)
    return [events[0]] * pad_needed + list(events)
