"""Music Analysis page — friendly visual exploration of any MIDI track."""

from __future__ import annotations

import logging
from typing import List, Tuple

import streamlit as st

from services.analysis import (
    MIDIAnalysisResult,
    analyze_midi_bytes,
    build_duration_distribution_chart,
    build_ioi_distribution_chart,
    build_multi_midi_comparison_chart,
    build_piano_roll_chart,
    build_pitch_distribution_chart,
    build_velocity_distribution_chart,
)
from services.config import MODEL_SPECS
from services.midi_processor import MIDIValidationError, PrettyMIDIMissingError
from utils.ui import (
    render_callout,
    render_footer,
    render_metric_tile,
    render_page_header,
)

logger = logging.getLogger("ai_music_studio.analysis")

render_page_header(
    title="Explore Your Music",
    subtitle="Upload a MIDI file or pick a track you created to see its notes, dynamics, and rhythm.",
)

tab_single, tab_compare = st.tabs(["Single Track", "Compare Tracks"])

# ---------------------------------------------------------------------------
# Single Track Tab
# ---------------------------------------------------------------------------
with tab_single:
    history = st.session_state.get("generated_history", [])
    source_options = ["Upload a MIDI file"]
    if history:
        source_options.insert(0, "Use music you created in this session")

    source_mode = st.radio(
        "Choose a track",
        options=source_options,
        horizontal=True,
        label_visibility="collapsed",
    )

    target_bytes: bytes | None = None
    target_label: str = ""

    if source_mode == "Use music you created in this session" and history:
        choice_idx = st.selectbox(
            "Select a track",
            options=list(range(len(history))),
            format_func=lambda i: f"{MODEL_SPECS[history[i].model_key].csv_name if history[i].model_key in MODEL_SPECS else history[i].model_display_name} — {history[i].created_at}",
        )
        selected_gen = history[choice_idx]
        target_bytes = selected_gen.midi_bytes
        target_label = selected_gen.filename
    else:
        uploaded_midi = st.file_uploader(
            "Upload a `.mid` or `.midi` file",
            type=["mid", "midi"],
            key="analysis_single_upload",
        )
        if uploaded_midi is not None:
            target_bytes = uploaded_midi.getvalue()
            target_label = uploaded_midi.name

    if target_bytes is None:
        render_callout(
            "Upload any MIDI file above to explore its notes, loudness, and rhythmic feel.",
            variant="info",
        )
    else:
        try:
            analysis = analyze_midi_bytes(target_bytes, label=target_label)

            # Simple headline metrics
            m1, m2, m3, m4 = st.columns(4, gap="medium")
            with m1:
                render_metric_tile("Total notes", f"{analysis.total_notes:,}")
            with m2:
                render_metric_tile("Music duration", f"{analysis.duration_seconds:.1f}s")
            with m3:
                render_metric_tile(
                    "Pitch range",
                    f"{analysis.pitch_min_name} – {analysis.pitch_max_name}",
                    f"{analysis.unique_pitches} different notes used",
                )
            with m4:
                pace_label = (
                    "Relaxed"
                    if analysis.note_density < 2.5
                    else ("Moderate" if analysis.note_density < 6.0 else "Lively")
                )
                render_metric_tile(
                    "Rhythm feel",
                    pace_label,
                    f"{analysis.note_density:.1f} notes per second",
                )

            st.write("")

            with st.container(border=True):
                st.plotly_chart(build_piano_roll_chart(analysis), width="stretch")
                st.caption("A visual map of every note played over time — brighter colors show louder notes.")

            c1, c2 = st.columns(2, gap="medium")
            with c1:
                with st.container(border=True):
                    st.plotly_chart(build_pitch_distribution_chart(analysis), width="stretch")
                    st.caption("Shows which notes appear most often across your piece.")
            with c2:
                with st.container(border=True):
                    st.plotly_chart(build_duration_distribution_chart(analysis), width="stretch")
                    st.caption("Shows whether notes tend to be short and crisp or long and sustained.")

            c3, c4 = st.columns(2, gap="medium")
            with c3:
                with st.container(border=True):
                    st.plotly_chart(build_velocity_distribution_chart(analysis), width="stretch")
                    st.caption("Shows how softly or loudly notes are played (dynamics).")
            with c4:
                with st.container(border=True):
                    st.plotly_chart(build_ioi_distribution_chart(analysis), width="stretch")
                    st.caption("Shows the spacing between notes — tighter clusters feel steadier in rhythm.")

        except PrettyMIDIMissingError as exc:
            logger.error("PrettyMIDI missing during analysis: %s", exc)
            st.error("Audio file tools are still getting set up. Please restart the studio and try again.")
        except MIDIValidationError as exc:
            logger.warning("Invalid MIDI in analysis ('%s'): %s", target_label, exc)
            st.error("We couldn't read that MIDI file. Please upload a valid, non-empty `.mid` or `.midi` file.")
        except Exception:
            logger.exception("Unexpected error during MIDI analysis ('%s')", target_label)
            st.error("Something went wrong while exploring that file. Please try another MIDI file.")

# ---------------------------------------------------------------------------
# Compare Tracks Tab
# ---------------------------------------------------------------------------
with tab_compare:
    items_to_compare: List[Tuple[str, bytes]] = []

    history = st.session_state.get("generated_history", [])
    if history:
        selected_indices = st.multiselect(
            "Include tracks you created",
            options=list(range(len(history))),
            default=list(range(min(len(history), 4))),
            format_func=lambda i: f"{MODEL_SPECS[history[i].model_key].csv_name if history[i].model_key in MODEL_SPECS else history[i].model_display_name} — {history[i].created_at}",
        )
        for i in selected_indices:
            label_name = (
                MODEL_SPECS[history[i].model_key].csv_name
                if history[i].model_key in MODEL_SPECS
                else history[i].model_display_name
            )
            items_to_compare.append((f"{label_name} #{i + 1}", history[i].midi_bytes))

    uploaded_multi = st.file_uploader(
        "Upload two or more MIDI files to compare side by side",
        type=["mid", "midi"],
        accept_multiple_files=True,
        key="analysis_multi_upload",
    )
    if uploaded_multi:
        for f in uploaded_multi:
            items_to_compare.append((f.name, f.getvalue()))

    if len(items_to_compare) < 2:
        render_callout(
            "Add at least <strong>two</strong> MIDI files to compare their notes, pace, and loudness side by side.",
            variant="info",
        )
    else:
        results: List[MIDIAnalysisResult] = []
        for label, raw in items_to_compare:
            try:
                results.append(analyze_midi_bytes(raw, label=label))
            except Exception as exc:
                logger.warning("Skipped '%s' during comparison: %s", label, exc)
                st.warning(f"Skipped `{label}` because it couldn't be read as a valid MIDI file.")

        if len(results) >= 2:
            mc1, mc2 = st.columns(2, gap="medium")
            with mc1:
                with st.container(border=True):
                    st.plotly_chart(
                        build_multi_midi_comparison_chart(
                            results, "Density (n/s)", "Pace (Notes per Second)", "Notes / sec"
                        ),
                        width="stretch",
                    )
            with mc2:
                with st.container(border=True):
                    st.plotly_chart(
                        build_multi_midi_comparison_chart(
                            results, "Mean Velocity", "Average Loudness", "Loudness"
                        ),
                        width="stretch",
                    )

            mc3, mc4 = st.columns(2, gap="medium")
            with mc3:
                with st.container(border=True):
                    st.plotly_chart(
                        build_multi_midi_comparison_chart(
                            results, "Mean Duration (s)", "Average Note Length", "Seconds"
                        ),
                        width="stretch",
                    )
            with mc4:
                with st.container(border=True):
                    st.plotly_chart(
                        build_multi_midi_comparison_chart(
                            results, "Unique Pitches", "Note Variety", "Unique Notes"
                        ),
                        width="stretch",
                    )

render_footer()
