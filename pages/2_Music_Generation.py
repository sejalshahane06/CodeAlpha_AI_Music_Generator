"""Create Music page — simple 5-step consumer music creation flow."""

from __future__ import annotations

import hashlib
import html
import logging

import streamlit as st

from models.base import ModelUnavailableError
from models.registry import get_model_status
from services.audio_renderer import get_audio_backend_status, render_midi_to_wav
from services.config import DEFAULT_SEED_MIDI_PATH, MODEL_ORDER, MODEL_SPECS, PITCH_CLASSES
from services.generation import GenerationOutput, GenerationSettings, generate_music
from services.midi_processor import (
    MIDIValidationError,
    PrettyMIDIMissingError,
    extract_midi_summary,
    load_default_seed_bytes,
    load_midi_from_bytes,
)
from utils.ui import (
    render_callout,
    render_footer,
    render_metric_tile,
    render_page_header,
    render_step_header,
)

logger = logging.getLogger("ai_music_studio.create_music")

render_page_header(
    title="Create Music",
    subtitle="Turn a simple musical idea into a brand-new piece in five easy steps.",
)

# ---------------------------------------------------------------------------
# Step 1: Choose your starting point
# ---------------------------------------------------------------------------
EXAMPLE_OPTION = "Start with Example Music (Recommended)"
UPLOAD_OPTION = "Upload Your Own MIDI"

with st.container(border=True):
    render_step_header("Step 1", "Choose your starting point")

    seed_mode = st.radio(
        "Starting point",
        options=[EXAMPLE_OPTION, UPLOAD_OPTION],
        index=0,
        horizontal=True,
        key="seed_source_mode",
        label_visibility="collapsed",
    )

    seed_bytes: bytes | None = None
    seed_filename: str = ""
    seed_valid = False

    if seed_mode == EXAMPLE_OPTION:
        default_seed = load_default_seed_bytes()
        if default_seed is None:
            logger.warning("Default seed MIDI missing at %s", DEFAULT_SEED_MIDI_PATH)
            st.warning(
                "No built-in example file is available yet. "
                f"Please add a valid MIDI file at `{DEFAULT_SEED_MIDI_PATH.name}` in the `assets/` folder, "
                "or switch to **Upload Your Own MIDI**."
            )
        else:
            raw_default, default_name = default_seed
            try:
                default_midi = load_midi_from_bytes(raw_default, filename=default_name)
                default_summary = extract_midi_summary(default_midi, raw_bytes=raw_default)
                seed_bytes = raw_default
                seed_filename = default_name
                seed_valid = True

                st.markdown(
                    f"""
                    <div class="ams-file-chip">
                        <span>♪</span>
                        <span>Using built-in example</span>
                        <span style="font-weight:400;color:#615B53;font-size:0.84rem;">
                            · {html.escape(default_name)} · {default_summary.duration_seconds:.1f}s · {default_summary.total_notes:,} notes
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            except PrettyMIDIMissingError as exc:
                logger.error("PrettyMIDI missing while loading default seed: %s", exc)
                st.error("Audio file tools are still getting set up. Please restart the studio and try again.")
            except MIDIValidationError as exc:
                logger.warning("Default seed MIDI invalid: %s", exc)
                st.error("The built-in example file could not be read. Please try uploading your own MIDI file.")
    else:
        st.caption("Upload a short `.mid` or `.midi` file to inspire your music. You can remove or replace it anytime.")

        uploader_key = f"seed_midi_uploader_{st.session_state.get('seed_uploader_key', 0)}"
        uploaded_seed = st.file_uploader(
            "Upload a starting MIDI file",
            type=["mid", "midi"],
            key=uploader_key,
            label_visibility="collapsed",
        )

        if uploaded_seed is not None:
            raw = uploaded_seed.getvalue()
            try:
                seed_midi = load_midi_from_bytes(raw, filename=uploaded_seed.name)
                seed_summary = extract_midi_summary(seed_midi, raw_bytes=raw)
                seed_bytes = raw
                seed_filename = uploaded_seed.name
                seed_valid = True

                chip_col, remove_col = st.columns([3.5, 1.0], vertical_alignment="center")
                with chip_col:
                    st.markdown(
                        f"""
                        <div class="ams-file-chip">
                            <span>♪</span>
                            <span>{html.escape(uploaded_seed.name)}</span>
                            <span style="font-weight:400;color:#615B53;font-size:0.84rem;">
                                · {seed_summary.duration_seconds:.1f}s · {seed_summary.total_notes:,} notes
                            </span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with remove_col:
                    if st.button("Remove", key="remove_seed_btn", type="secondary", width="stretch"):
                        st.session_state["seed_uploader_key"] = st.session_state.get("seed_uploader_key", 0) + 1
                        st.rerun()
            except PrettyMIDIMissingError as exc:
                logger.error("PrettyMIDI missing while parsing uploaded file: %s", exc)
                st.error("Audio file tools are still getting set up. Please restart the studio and try again.")
            except MIDIValidationError as exc:
                logger.warning("Invalid uploaded MIDI '%s': %s", uploaded_seed.name, exc)
                st.error("We couldn't read that MIDI file. Please upload a valid, non-empty `.mid` or `.midi` file.")
            except Exception:
                logger.exception("Unexpected error reading uploaded MIDI '%s'", uploaded_seed.name)
                st.error("Something went wrong while reading that file. Please try a different MIDI file.")

st.write("")

# ---------------------------------------------------------------------------
# Step 2: Choose a generation option
# ---------------------------------------------------------------------------
with st.container(border=True):
    render_step_header("Step 2", "Choose a generation option")

    selected_key: str = st.session_state.get("selected_model_key", "hybrid")
    if selected_key not in MODEL_SPECS:
        selected_key = "hybrid"

    opt_cols = st.columns(4, gap="small")
    for col, key in zip(opt_cols, MODEL_ORDER):
        spec = MODEL_SPECS[key]
        is_selected = key == selected_key
        card_cls = "ams-option-card ams-option-card-selected" if is_selected else "ams-option-card"
        with col:
            st.markdown(
                f"""
                <div class="{card_cls}">
                    <span class="ams-option-dot" style="background:{spec.color};"></span>
                    <span class="ams-option-name">{html.escape(spec.csv_name)}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(
                "Selected" if is_selected else "Choose",
                key=f"choose_model_{key}",
                type="primary" if is_selected else "secondary",
                width="stretch",
            ):
                st.session_state["selected_model_key"] = key
                st.rerun()

    selected_spec = MODEL_SPECS[selected_key]
    selected_status = get_model_status(selected_key)
    if not selected_status.ready:
        logger.info(
            "Selected model '%s' is unavailable: %s",
            selected_spec.csv_name,
            selected_status.detail_message,
        )
        render_callout(
            f"<strong>{html.escape(selected_spec.csv_name)}</strong> isn't available in this studio right now. "
            "You can still explore the controls or choose another option once it's ready.",
            variant="neutral",
        )

st.write("")

# ---------------------------------------------------------------------------
# Step 3: Customize your music
# ---------------------------------------------------------------------------
with st.container(border=True):
    render_step_header("Step 3", "Customize your music")

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        generation_length = st.slider(
            "Generation length",
            min_value=16,
            max_value=512,
            value=128,
            step=16,
            help="Choose how long you want your new music clip to be.",
        )
    with c2:
        temperature = st.slider(
            "Creativity",
            min_value=0.1,
            max_value=2.0,
            value=1.0,
            step=0.05,
            help="Lower stays calm and familiar; higher explores bolder, more surprising melodies.",
        )
    with c3:
        top_k = st.slider(
            "Variation",
            min_value=0,
            max_value=PITCH_CLASSES,
            value=16,
            step=1,
            help="Higher opens up more note choices; lower keeps things focused and cohesive. Set to 0 for no limit.",
        )

    with st.expander("More Settings"):
        use_fixed_seed = st.checkbox(
            "Repeat the exact same result",
            value=False,
            help="Turn this on to recreate the same musical pattern with the same number below.",
        )
        random_seed = (
            int(st.number_input("Seed number", min_value=0, max_value=999999, value=42, step=1))
            if use_fixed_seed
            else None
        )

st.write("")

# ---------------------------------------------------------------------------
# Step 4: Generate
# ---------------------------------------------------------------------------
render_step_header("Step 4", "Ready to listen?")
_, gen_center, _ = st.columns([0.6, 1.8, 0.6])
with gen_center:
    generate_clicked = st.button(
        "Generate My Music",
        type="primary",
        width="stretch",
        key="generate_my_music_btn",
    )

if generate_clicked:
    if not seed_valid or seed_bytes is None:
        if seed_mode == UPLOAD_OPTION:
            st.info("Please upload a valid MIDI file in Step 1, or switch to **Start with Example Music**.")
        else:
            st.info("The built-in example file isn't available right now. Please switch to **Upload Your Own MIDI**.")
    else:
        settings = GenerationSettings(
            generation_length=generation_length,
            temperature=temperature,
            top_k=top_k,
            random_seed=random_seed,
        )
        try:
            with st.spinner("Composing your music…"):
                output = generate_music(
                    model_key=selected_key,
                    seed_midi_bytes=seed_bytes,
                    seed_filename=seed_filename,
                    settings=settings,
                )
            st.session_state["latest_generation"] = output
            st.session_state["generated_history"].insert(0, output)
            st.success("Your music is ready!")
        except ModelUnavailableError as exc:
            logger.warning("Model unavailable during generation (%s): %s", selected_spec.csv_name, exc)
            st.warning(
                f"{selected_spec.csv_name} isn't ready to generate music yet. "
                "Please add its model files to the studio or try another option."
            )
        except PrettyMIDIMissingError as exc:
            logger.error("PrettyMIDI missing during generation: %s", exc)
            st.error("Audio file tools aren't available right now. Please restart the studio and try again.")
        except MIDIValidationError as exc:
            logger.warning("MIDI validation failed during generation: %s", exc)
            st.error("We couldn't use that MIDI clip. Please upload a different `.mid` or `.midi` file.")
        except Exception:
            logger.exception("Unexpected error during music generation")
            st.error("We ran into a problem creating your music. Please try again in a moment.")

# ---------------------------------------------------------------------------
# Step 5: Listen and Download
# ---------------------------------------------------------------------------
latest: GenerationOutput | None = st.session_state.get("latest_generation")
if latest is not None:
    st.markdown('<div class="ams-divider"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        render_step_header("Step 5", "Listen and download")

        audio_status = get_audio_backend_status()
        audio_res = None
        if audio_status.available:
            midi_hash = hashlib.sha256(latest.midi_bytes).hexdigest()
            wav_cache = st.session_state.setdefault("wav_cache", {})
            if midi_hash in wav_cache:
                audio_res = wav_cache[midi_hash]
            else:
                with st.spinner("Preparing audio preview…"):
                    audio_res = render_midi_to_wav(latest.midi_bytes)
                if audio_res.wav_bytes:
                    wav_cache[midi_hash] = audio_res
                else:
                    logger.warning("WAV rendering failed: %s", audio_res.message)
        else:
            logger.info("Audio backend unavailable: %s", audio_status.message)

        if audio_res is not None and audio_res.wav_bytes:
            st.audio(audio_res.wav_bytes, format="audio/wav")
        else:
            render_callout(
                "Audio preview isn't available right now — you can still download your MIDI file "
                "and play it in any music app.",
                variant="neutral",
            )

        info_col1, info_col2 = st.columns(2, gap="medium")
        with info_col1:
            render_metric_tile("Duration", f"{latest.summary.duration_seconds:.1f} seconds")
        with info_col2:
            style_label = MODEL_SPECS.get(latest.model_key).csv_name if latest.model_key in MODEL_SPECS else latest.model_display_name
            render_metric_tile("Option used", style_label)

        st.write("")
        a1, a2, a3, a4 = st.columns(4, gap="small")
        with a1:
            st.download_button(
                "Download MIDI",
                data=latest.midi_bytes,
                file_name=latest.filename,
                mime="audio/midi",
                type="primary",
                width="stretch",
            )
        with a2:
            if audio_res is not None and audio_res.wav_bytes:
                st.download_button(
                    "Download WAV",
                    data=audio_res.wav_bytes,
                    file_name=latest.filename.replace(".mid", ".wav"),
                    mime="audio/wav",
                    type="secondary",
                    width="stretch",
                )
            else:
                st.button("Download WAV", disabled=True, width="stretch", help="Audio playback is not available right now.")
        with a3:
            if st.button("Generate Again", type="secondary", width="stretch"):
                st.rerun()
        with a4:
            other_models = [k for k in MODEL_ORDER if k != selected_key]
            if st.button("Try Another Model", type="secondary", width="stretch"):
                st.session_state["selected_model_key"] = other_models[0]
                st.rerun()

render_footer()
