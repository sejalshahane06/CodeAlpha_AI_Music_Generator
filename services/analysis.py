"""Real MIDI analysis calculations and Plotly chart builders.

All music analysis metrics are computed strictly from actual MIDI note data.
No values are hardcoded for uploaded or generated MIDI files.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from services.config import MODEL_ORDER, MODEL_SPECS, PALETTE, RESULTS_CSV_PATH
from services.midi_processor import (
    NOTE_NAMES,
    extract_all_notes,
    load_midi_from_bytes,
    midi_pitch_to_name,
)

CHART_FONT = "Plus Jakarta Sans, -apple-system, BlinkMacSystemFont, sans-serif"


@dataclass(frozen=True)
class MIDIAnalysisResult:
    """Comprehensive note-level statistics calculated from a MIDI file."""

    label: str
    total_notes: int
    unique_pitches: int
    pitch_min: int
    pitch_max: int
    pitch_min_name: str
    pitch_max_name: str
    pitch_range_semitones: int
    duration_seconds: float
    note_density: float
    pitch_diversity_ratio: float
    pitch_entropy_bits: float
    mean_velocity: float
    std_velocity: float
    min_velocity: int
    max_velocity: int
    mean_duration: float
    median_duration: float
    std_duration: float
    min_duration: float
    max_duration: float
    mean_ioi: float
    median_ioi: float
    std_ioi: float
    ioi_cv: float
    simultaneous_onset_ratio: float
    notes_df: pd.DataFrame
    iois: np.ndarray


def _apply_studio_layout(fig: go.Figure, title: str, x_title: str = "", y_title: str = "", height: int = 340) -> go.Figure:
    """Apply consistent Warm Ivory & Acoustic Studio styling to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(family=CHART_FONT, size=15, color=PALETTE["ink"]), x=0.0, xanchor="left"),
        font=dict(family=CHART_FONT, size=12, color=PALETTE["ink_muted"]),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=PALETTE["surface"],
        height=height,
        margin=dict(l=48, r=24, t=48, b=46),
        xaxis=dict(
            title=x_title,
            gridcolor="#EFEAE3",
            linecolor=PALETTE["border"],
            zeroline=False,
        ),
        yaxis=dict(
            title=y_title,
            gridcolor="#EFEAE3",
            linecolor=PALETTE["border"],
            zeroline=False,
        ),
        hoverlabel=dict(
            bgcolor=PALETTE["ink"],
            font=dict(family=CHART_FONT, size=12, color="#FFFFFF"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    return fig


def analyze_midi_bytes(midi_bytes: bytes, label: str = "MIDI File") -> MIDIAnalysisResult:
    """Compute real note-list statistics and rhythmic features from raw MIDI bytes."""
    midi_obj = load_midi_from_bytes(midi_bytes, filename=label)
    notes = extract_all_notes(midi_obj)

    rows = []
    for n in notes:
        pitch = int(n.pitch)
        start = float(n.start)
        end = float(n.end)
        dur = max(0.0, end - start)
        rows.append(
            {
                "pitch": pitch,
                "pitch_name": midi_pitch_to_name(pitch),
                "pitch_class": NOTE_NAMES[pitch % 12],
                "pitch_class_idx": pitch % 12,
                "start": start,
                "end": end,
                "duration": dur,
                "velocity": int(n.velocity),
            }
        )

    notes_df = pd.DataFrame(rows)
    pitches = notes_df["pitch"].to_numpy(dtype=int)
    velocities = notes_df["velocity"].to_numpy(dtype=float)
    durations = notes_df["duration"].to_numpy(dtype=float)
    starts = np.sort(notes_df["start"].to_numpy(dtype=float))

    total_notes = len(notes_df)
    unique_pitches = int(notes_df["pitch"].nunique())
    pitch_min = int(pitches.min())
    pitch_max = int(pitches.max())

    total_duration = float(midi_obj.get_end_time())
    if total_duration <= 0.0:
        total_duration = float(notes_df["end"].max() - notes_df["start"].min())
    note_density = float(total_notes / total_duration) if total_duration > 0 else 0.0

    # Pitch diversity ratio and Shannon entropy (bits)
    pitch_diversity_ratio = float(unique_pitches / total_notes) if total_notes > 0 else 0.0
    _, counts = np.unique(pitches, return_counts=True)
    probs = counts / counts.sum()
    pitch_entropy = float(-np.sum(probs * np.log2(probs + 1e-12)))

    # Inter-onset intervals (IOI) for basic rhythmic characterization
    raw_iois = np.diff(starts) if len(starts) > 1 else np.array([], dtype=float)
    # Simultaneous onset threshold: 10 ms (chords/grace stacks)
    sim_count = int(np.sum(raw_iois <= 0.01)) if len(raw_iois) > 0 else 0
    sim_ratio = float(sim_count / len(raw_iois)) if len(raw_iois) > 0 else 0.0
    positive_iois = raw_iois[raw_iois > 0.01]

    if len(positive_iois) > 0:
        mean_ioi = float(np.mean(positive_iois))
        median_ioi = float(np.median(positive_iois))
        std_ioi = float(np.std(positive_iois))
        ioi_cv = float(std_ioi / mean_ioi) if mean_ioi > 0 else 0.0
    else:
        mean_ioi = median_ioi = std_ioi = ioi_cv = 0.0

    return MIDIAnalysisResult(
        label=label,
        total_notes=total_notes,
        unique_pitches=unique_pitches,
        pitch_min=pitch_min,
        pitch_max=pitch_max,
        pitch_min_name=midi_pitch_to_name(pitch_min),
        pitch_max_name=midi_pitch_to_name(pitch_max),
        pitch_range_semitones=pitch_max - pitch_min,
        duration_seconds=total_duration,
        note_density=note_density,
        pitch_diversity_ratio=pitch_diversity_ratio,
        pitch_entropy_bits=pitch_entropy,
        mean_velocity=float(np.mean(velocities)),
        std_velocity=float(np.std(velocities)),
        min_velocity=int(velocities.min()),
        max_velocity=int(velocities.max()),
        mean_duration=float(np.mean(durations)),
        median_duration=float(np.median(durations)),
        std_duration=float(np.std(durations)),
        min_duration=float(durations.min()),
        max_duration=float(durations.max()),
        mean_ioi=mean_ioi,
        median_ioi=median_ioi,
        std_ioi=std_ioi,
        ioi_cv=ioi_cv,
        simultaneous_onset_ratio=sim_ratio,
        notes_df=notes_df,
        iois=positive_iois,
    )


# ---------------------------------------------------------------------------
# Single-MIDI Plotly charts
# ---------------------------------------------------------------------------
def build_piano_roll_chart(result: MIDIAnalysisResult, max_notes: int = 800) -> go.Figure:
    """Interactive piano-roll timeline chart showing note pitch, onset, duration, and velocity."""
    df = result.notes_df
    if len(df) > max_notes:
        df = df.iloc[:max_notes].copy()
        title_suffix = f" (first {max_notes} of {result.total_notes} notes)"
    else:
        title_suffix = ""

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["start"],
            y=df["pitch"],
            mode="markers",
            marker=dict(
                size=np.clip(df["duration"] * 22, 5, 20),
                color=df["velocity"],
                colorscale=[
                    [0.0, "#D6E6E5"],
                    [0.5, PALETTE["accent"]],
                    [1.0, PALETTE["copper"]],
                ],
                colorbar=dict(title="Velocity", thickness=12),
                opacity=0.88,
                line=dict(width=0.5, color=PALETTE["surface"]),
            ),
            customdata=np.stack(
                [df["pitch_name"], df["duration"], df["velocity"]], axis=-1
            ),
            hovertemplate=(
                "<b>%{customdata[0]}</b> (MIDI %{y})<br>"
                "Onset: %{x:.2f}s<br>"
                "Duration: %{customdata[1]:.2f}s<br>"
                "Velocity: %{customdata[2]}<extra></extra>"
            ),
            name="Notes",
        )
    )
    return _apply_studio_layout(
        fig,
        title=f"Piano-Roll Timeline{title_suffix}",
        x_title="Time (seconds)",
        y_title="MIDI Pitch",
        height=340,
    )


def build_pitch_distribution_chart(result: MIDIAnalysisResult) -> go.Figure:
    """Histogram of MIDI pitch occurrences across the piece."""
    df = result.notes_df
    counts = df["pitch"].value_counts().sort_index()
    names = [midi_pitch_to_name(int(p)) for p in counts.index]
    fig = go.Figure(
        data=[
            go.Bar(
                x=list(counts.index),
                y=counts.values,
                marker_color=PALETTE["accent"],
                customdata=names,
                hovertemplate="<b>%{customdata}</b> (MIDI %{x})<br>Notes: %{y}<extra></extra>",
            )
        ]
    )
    return _apply_studio_layout(
        fig,
        title="Pitch Distribution",
        x_title="MIDI Pitch Number",
        y_title="Note Count",
        height=320,
    )


def build_pitch_class_chart(result: MIDIAnalysisResult) -> go.Figure:
    """Bar chart of the 12 chromatic pitch classes (C through B)."""
    df = result.notes_df
    ordered_counts = [int((df["pitch_class"] == name).sum()) for name in NOTE_NAMES]
    fig = go.Figure(
        data=[
            go.Bar(
                x=list(NOTE_NAMES),
                y=ordered_counts,
                marker_color=PALETTE["plum"],
                hovertemplate="<b>%{x}</b><br>Notes: %{y}<extra></extra>",
            )
        ]
    )
    return _apply_studio_layout(
        fig,
        title="Pitch-Class Profile (C–B)",
        x_title="Pitch Class",
        y_title="Note Count",
        height=320,
    )


def build_duration_distribution_chart(result: MIDIAnalysisResult) -> go.Figure:
    """Histogram of note durations in seconds."""
    fig = go.Figure(
        data=[
            go.Histogram(
                x=result.notes_df["duration"],
                nbinsx=min(35, max(10, result.total_notes // 4)),
                marker_color=PALETTE["copper"],
                opacity=0.9,
                hovertemplate="Duration: %{x:.2f}s<br>Notes: %{y}<extra></extra>",
            )
        ]
    )
    return _apply_studio_layout(
        fig,
        title="Note Duration Distribution",
        x_title="Duration (seconds)",
        y_title="Note Count",
        height=320,
    )


def build_velocity_distribution_chart(result: MIDIAnalysisResult) -> go.Figure:
    """Histogram of MIDI note velocities (dynamics)."""
    fig = go.Figure(
        data=[
            go.Histogram(
                x=result.notes_df["velocity"],
                nbinsx=min(24, max(8, result.total_notes // 6)),
                marker_color=PALETTE["slate"],
                opacity=0.9,
                hovertemplate="Velocity: %{x}<br>Notes: %{y}<extra></extra>",
            )
        ]
    )
    fig.update_xaxes(range=[0, 128])
    return _apply_studio_layout(
        fig,
        title="Velocity Distribution (Dynamics)",
        x_title="MIDI Velocity (0–127)",
        y_title="Note Count",
        height=320,
    )


def build_ioi_distribution_chart(result: MIDIAnalysisResult) -> go.Figure:
    """Histogram of inter-onset intervals (>10 ms) showing rhythmic spacing."""
    fig = go.Figure()
    if len(result.iois) == 0:
        fig.add_annotation(
            text="Not enough distinct note onsets to compute inter-onset intervals.",
            showarrow=False,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            font=dict(size=13, color=PALETTE["ink_muted"]),
        )
    else:
        capped = np.clip(result.iois, 0, np.percentile(result.iois, 98))
        fig.add_trace(
            go.Histogram(
                x=capped,
                nbinsx=min(30, max(8, len(capped) // 4)),
                marker_color=PALETTE["accent"],
                opacity=0.88,
                hovertemplate="IOI: %{x:.2f}s<br>Count: %{y}<extra></extra>",
            )
        )
    return _apply_studio_layout(
        fig,
        title="Inter-Onset Interval Distribution (Rhythm)",
        x_title="Time Between Consecutive Onsets (seconds)",
        y_title="Occurrences",
        height=320,
    )


# ---------------------------------------------------------------------------
# Multi-MIDI comparison charts
# ---------------------------------------------------------------------------
def build_multi_midi_metrics_df(results: Sequence[MIDIAnalysisResult]) -> pd.DataFrame:
    """Summarize multiple analyzed MIDI outputs into a comparison DataFrame."""
    rows = []
    for r in results:
        rows.append(
            {
                "Label": r.label,
                "Notes": r.total_notes,
                "Unique Pitches": r.unique_pitches,
                "Range (st)": r.pitch_range_semitones,
                "Duration (s)": round(r.duration_seconds, 2),
                "Density (n/s)": round(r.note_density, 2),
                "Pitch Diversity": round(r.pitch_diversity_ratio, 3),
                "Pitch Entropy (bits)": round(r.pitch_entropy_bits, 2),
                "Mean Velocity": round(r.mean_velocity, 1),
                "Mean Duration (s)": round(r.mean_duration, 3),
                "Mean IOI (s)": round(r.mean_ioi, 3),
                "Chord Ratio (%)": round(r.simultaneous_onset_ratio * 100, 1),
            }
        )
    return pd.DataFrame(rows)


def build_multi_midi_comparison_chart(
    results: Sequence[MIDIAnalysisResult],
    metric_col: str,
    title: str,
    y_title: str,
) -> go.Figure:
    """Grouped bar chart comparing a single structural metric across multiple MIDIs."""
    df = build_multi_midi_metrics_df(results)
    colors = [PALETTE["accent"], PALETTE["copper"], PALETTE["plum"], PALETTE["slate"]]
    bar_colors = [colors[i % len(colors)] for i in range(len(df))]
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["Label"],
                y=df[metric_col],
                marker_color=bar_colors,
                text=df[metric_col],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>" + y_title + ": %{y}<extra></extra>",
            )
        ]
    )
    return _apply_studio_layout(fig, title=title, x_title="", y_title=y_title, height=320)


# ---------------------------------------------------------------------------
# Held-out model evaluation data & comparison charts
# ---------------------------------------------------------------------------
def load_comparison_results() -> pd.DataFrame:
    """Load verified held-out test metrics from `results/final_test_results.csv`."""
    df = pd.read_csv(RESULTS_CSV_PATH)
    # Preserve canonical model ordering
    order_map = {MODEL_SPECS[k].csv_name: i for i, k in enumerate(MODEL_ORDER)}
    df["_order"] = df["model"].map(order_map).fillna(99)
    df = df.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)
    return df


def _model_color_map() -> Dict[str, str]:
    return {spec.csv_name: spec.color for spec in MODEL_SPECS.values()}


def build_loss_comparison_chart(df: pd.DataFrame) -> go.Figure:
    """Bar chart comparing held-out Test Loss across all four models (lower is better)."""
    color_map = _model_color_map()
    colors = [color_map.get(m, PALETTE["accent"]) for m in df["model"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["model"],
                y=df["test_loss"],
                marker_color=colors,
                text=[f"{v:.4f}" for v in df["test_loss"]],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Test Loss: %{y:.4f}<extra></extra>",
            )
        ]
    )
    fig.update_yaxes(range=[1.9, 2.38])
    return _apply_studio_layout(
        fig,
        title="Held-Out Test Loss (Lower Is Better)",
        x_title="",
        y_title="Test Loss",
        height=350,
    )


def build_validation_loss_chart(df: pd.DataFrame) -> go.Figure:
    """Validation loss chart clearly distinguishing Weighted Hybrid's weighted objective."""
    color_map = _model_color_map()
    unweighted = df[df["validation_loss_comparable"] == True]  # noqa: E712
    weighted = df[df["validation_loss_comparable"] == False]  # noqa: E712

    fig = go.Figure()
    if not unweighted.empty:
        fig.add_trace(
            go.Bar(
                name="Unweighted Objective",
                x=unweighted["model"],
                y=unweighted["validation_loss"],
                marker_color=[color_map.get(m, PALETTE["accent"]) for m in unweighted["model"]],
                text=[f"{v:.4f}" for v in unweighted["validation_loss"]],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Unweighted Val Loss: %{y:.4f}<extra></extra>",
            )
        )
    if not weighted.empty:
        fig.add_trace(
            go.Bar(
                name="Weighted Obj. (Not Comparable)",
                x=weighted["model"],
                y=weighted["validation_loss"],
                marker=dict(
                    color="rgba(107, 78, 138, 0.45)",
                    line=dict(color=PALETTE["plum"], width=2),
                ),
                text=[f"{v:.4f}*" for v in weighted["validation_loss"]],
                textposition="outside",
                hovertemplate=(
                    "<b>%{x}</b><br>Weighted Val Loss: %{y:.4f}*<br>"
                    "Not directly comparable to unweighted losses<extra></extra>"
                ),
            )
        )

    fig.update_yaxes(range=[1.95, 2.52])
    fig = _apply_studio_layout(
        fig,
        title="Validation Loss (*Weighted Obj.)",
        x_title="",
        y_title="Validation Loss",
        height=370,
    )
    fig.update_layout(
        margin=dict(l=48, r=20, t=54, b=82),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="center",
            x=0.5,
            font=dict(size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    return fig


def build_accuracy_comparison_chart(df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart of held-out attribute accuracies across all four models."""
    metrics = [
        ("pitch_accuracy_pct", "Pitch Accuracy"),
        ("duration_accuracy_pct", "Duration Accuracy"),
        ("velocity_accuracy_pct", "Velocity Accuracy"),
        ("time_accuracy_pct", "Time Accuracy"),
    ]
    color_map = _model_color_map()
    fig = go.Figure()
    for _, row in df.iterrows():
        model_name = row["model"]
        fig.add_trace(
            go.Bar(
                name=model_name,
                x=[label for _, label in metrics],
                y=[row[col] for col, _ in metrics],
                marker_color=color_map.get(model_name, PALETTE["accent"]),
                text=[f"{row[col]:.2f}%" for col, _ in metrics],
                textposition="outside",
                textfont=dict(size=10),
                hovertemplate=f"<b>{model_name}</b><br>%{{x}}: %{{y:.4f}}%<extra></extra>",
            )
        )
    fig.update_layout(barmode="group", bargap=0.22, bargroupgap=0.06)
    fig.update_yaxes(range=[0, 58])
    return _apply_studio_layout(
        fig,
        title="Held-Out Attribute Accuracies (Higher Is Better)",
        x_title="",
        y_title="Accuracy (%)",
        height=400,
    )
