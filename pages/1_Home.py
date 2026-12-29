"""Consumer-facing landing page for AI Music Studio."""

from __future__ import annotations

import streamlit as st

from utils.ui import render_footer, render_svg_asset

# ---------------------------------------------------------------------------
# Hero section
# ---------------------------------------------------------------------------
hero_left, hero_right = st.columns([1.12, 1.0], gap="large", vertical_alignment="center")

with hero_left:
    st.markdown('<div class="ams-eyebrow">♪ AI Music Studio</div>', unsafe_allow_html=True)
    st.markdown(
        '<h1 class="ams-hero-title">Your Ideas. Your Music. Powered by AI.</h1>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="ams-hero-subtitle">Create original music in just a few clicks.</p>',
        unsafe_allow_html=True,
    )

    btn_col, _ = st.columns([1.05, 1.35])
    with btn_col:
        if st.button("Start Creating", type="primary", width="stretch"):
            st.switch_page("pages/2_Music_Generation.py")

with hero_right:
    render_svg_asset("hero_waveform.svg", alt="Musical piano roll and soundwave illustration")

st.markdown('<div class="ams-divider"></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Small preview of the music creation experience
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="ams-preview-shell">
        <div class="ams-section-title" style="font-size:1.35rem;">From idea to finished track</div>
        <div style="font-size:0.95rem;color:#615B53;">A simple studio built so you can focus on the sound.</div>
        <div class="ams-preview-row">
            <div class="ams-preview-pill">
                <div class="ams-preview-step">Step 1</div>
                <div class="ams-preview-label">Add a starting melody</div>
            </div>
            <div class="ams-preview-pill">
                <div class="ams-preview-step">Step 2</div>
                <div class="ams-preview-label">Pick a music option</div>
            </div>
            <div class="ams-preview-pill">
                <div class="ams-preview-step">Step 3</div>
                <div class="ams-preview-label">Tune creativity</div>
            </div>
            <div class="ams-preview-pill">
                <div class="ams-preview-step">Step 4</div>
                <div class="ams-preview-label">Listen &amp; save</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="ams-divider"></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Three simple features: Create, Listen, Download
# ---------------------------------------------------------------------------
f1, f2, f3 = st.columns(3, gap="medium")

with f1:
    st.markdown(
        """
        <div class="ams-feature-card">
            <div class="ams-feature-icon" style="background:#E6F1F0;color:#1F6E6C;">♪</div>
            <div class="ams-feature-title">Create</div>
            <p class="ams-feature-desc">
                Start with your own short melody, adjust the feel, and generate fresh musical ideas effortlessly.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with f2:
    st.markdown(
        """
        <div class="ams-feature-card">
            <div class="ams-feature-icon" style="background:#F8ECE4;color:#C46D3B;">♫</div>
            <div class="ams-feature-title">Listen</div>
            <p class="ams-feature-desc">
                Preview your newly generated music right in the studio and explore its notes and rhythm visually.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with f3:
    st.markdown(
        """
        <div class="ams-feature-card">
            <div class="ams-feature-icon" style="background:#F1ECF6;color:#6B4E8A;">↓</div>
            <div class="ams-feature-title">Download</div>
            <p class="ams-feature-desc">
                Save your creations as MIDI or audio files whenever playback is ready, and keep building your sound.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

render_footer()
