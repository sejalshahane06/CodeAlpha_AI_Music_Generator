"""AI Music Studio — Streamlit multi-page application entry point."""

from __future__ import annotations

import logging

import streamlit as st

from utils.ui import (
    init_session_state,
    inject_studio_css,
    render_sidebar_brand,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

st.set_page_config(
    page_title="AI Music Studio",
    page_icon="♪",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_studio_css()
init_session_state()
render_sidebar_brand()

pages = [
    st.Page("pages/1_Home.py", title="Home", icon=":material/home:", default=True),
    st.Page("pages/2_Music_Generation.py", title="Create Music", icon=":material/music_note:"),
    st.Page("pages/3_Model_Comparison.py", title="Compare Models", icon=":material/bar_chart:"),
    st.Page("pages/4_Music_Analysis.py", title="Music Analysis", icon=":material/graphic_eq:"),
]

navigation = st.navigation(pages)
navigation.run()
