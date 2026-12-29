"""Shared consumer-facing visual design system and reusable UI components."""

from __future__ import annotations

import base64
import html
from pathlib import Path
from typing import Optional

import streamlit as st

from services.config import ASSETS_DIR, PALETTE


def inject_studio_css() -> None:
    """Inject clean, modern, responsive styling for a consumer AI music product."""
    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    :root {{
        --ams-bg: {PALETTE["bg"]};
        --ams-surface: {PALETTE["surface"]};
        --ams-sidebar: {PALETTE["sidebar"]};
        --ams-border: {PALETTE["border"]};
        --ams-ink: {PALETTE["ink"]};
        --ams-muted: {PALETTE["ink_muted"]};
        --ams-accent: {PALETTE["accent"]};
        --ams-accent-soft: {PALETTE["accent_soft"]};
        --ams-copper: {PALETTE["copper"]};
    }}

    html, body, [class*="css"] {{
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--ams-ink);
    }}

    .stApp {{
        background: radial-gradient(circle at 88% 8%, rgba(31, 110, 108, 0.06) 0%, rgba(250, 248, 245, 0) 42%),
                    radial-gradient(circle at 8% 85%, rgba(196, 109, 59, 0.05) 0%, rgba(250, 248, 245, 0) 38%),
                    var(--ams-bg);
    }}

    .block-container {{
        max-width: 1120px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }}

    /* Sidebar */
    section[data-testid="stSidebar"] {{
        background-color: var(--ams-sidebar);
        border-right: 1px solid var(--ams-border);
    }}

    section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a {{
        border-radius: 12px;
        margin: 4px 10px;
        padding: 0.5rem 0.75rem;
        font-weight: 500;
        transition: background-color 0.16s ease, transform 0.14s ease;
    }}

    /* Visually highlight the primary "Create Music" nav link (2nd item) when inactive */
    section[data-testid="stSidebar"] [data-testid="stSidebarNav"] li:nth-child(2) a:not([aria-current="page"]) {{
        background-color: var(--ams-accent-soft);
        border: 1px solid rgba(31, 110, 108, 0.24);
        font-weight: 700;
        color: var(--ams-accent);
    }}

    section[data-testid="stSidebar"] [data-testid="stSidebarNav"] li:nth-child(2) a:not([aria-current="page"]):hover {{
        background-color: rgba(31, 110, 108, 0.16);
    }}

    section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"] {{
        background-color: var(--ams-accent);
        color: #FFFFFF;
        box-shadow: 0 4px 12px rgba(31, 110, 108, 0.22);
    }}

    section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"] span,
    section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"] p {{
        color: #FFFFFF !important;
    }}

    /* Brand lockup */
    .ams-brand {{
        padding: 0.35rem 0.35rem 1.05rem 0.35rem;
        border-bottom: 1px solid var(--ams-border);
        margin-bottom: 0.8rem;
    }}

    .ams-brand-name {{
        font-family: 'Fraunces', Georgia, serif;
        font-size: 1.38rem;
        font-weight: 600;
        color: var(--ams-ink);
        line-height: 1.15;
    }}

    .ams-brand-sub {{
        font-size: 0.78rem;
        color: var(--ams-muted);
        margin-top: 0.2rem;
    }}

    /* Typography */
    .ams-eyebrow {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        color: var(--ams-accent);
        background: var(--ams-accent-soft);
        border: 1px solid rgba(31, 110, 108, 0.18);
        padding: 6px 14px;
        border-radius: 999px;
        margin-bottom: 1rem;
    }}

    .ams-hero-title {{
        font-family: 'Fraunces', Georgia, serif;
        font-size: clamp(2.35rem, 4.5vw, 3.5rem);
        font-weight: 600;
        line-height: 1.08;
        letter-spacing: -0.025em;
        color: var(--ams-ink);
        margin: 0.15rem 0 1rem 0;
    }}

    .ams-hero-subtitle {{
        font-size: 1.14rem;
        line-height: 1.65;
        color: var(--ams-muted);
        max-width: 480px;
        margin-bottom: 1.6rem;
    }}

    .ams-page-title {{
        font-family: 'Fraunces', Georgia, serif;
        font-size: clamp(1.95rem, 3.2vw, 2.55rem);
        font-weight: 600;
        letter-spacing: -0.02em;
        margin: 0 0 0.35rem 0;
        color: var(--ams-ink);
    }}

    .ams-page-subtitle {{
        font-size: 1rem;
        color: var(--ams-muted);
        line-height: 1.6;
        margin: 0 0 1.6rem 0;
    }}

    .ams-section-title {{
        font-family: 'Fraunces', Georgia, serif;
        font-size: 1.65rem;
        font-weight: 600;
        letter-spacing: -0.015em;
        margin: 0 0 0.35rem 0;
        color: var(--ams-ink);
    }}

    .ams-section-lead {{
        font-size: 0.98rem;
        color: var(--ams-muted);
        margin-bottom: 1.35rem;
    }}

    /* Feature cards on Home */
    .ams-feature-card {{
        background: var(--ams-surface);
        border: 1px solid var(--ams-border);
        border-radius: 20px;
        padding: 1.6rem 1.55rem;
        height: 100%;
        box-shadow: 0 4px 18px rgba(29, 27, 25, 0.035);
        transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
    }}

    .ams-feature-card:hover {{
        transform: translateY(-3px);
        box-shadow: 0 12px 28px rgba(29, 27, 25, 0.07);
        border-color: #D6CEC3;
    }}

    .ams-feature-icon {{
        width: 44px;
        height: 44px;
        border-radius: 14px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 1.25rem;
        margin-bottom: 1rem;
    }}

    .ams-feature-title {{
        font-size: 1.15rem;
        font-weight: 700;
        color: var(--ams-ink);
        margin: 0 0 0.45rem 0;
    }}

    .ams-feature-desc {{
        font-size: 0.95rem;
        line-height: 1.6;
        color: var(--ams-muted);
        margin: 0;
    }}

    /* Creation preview bar on Home */
    .ams-preview-shell {{
        background: var(--ams-surface);
        border: 1px solid var(--ams-border);
        border-radius: 22px;
        padding: 1.5rem 1.65rem;
        box-shadow: 0 10px 30px rgba(29, 27, 25, 0.045);
    }}

    .ams-preview-row {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.9rem;
        margin-top: 1rem;
    }}

    .ams-preview-pill {{
        background: #FAF8F5;
        border: 1px solid var(--ams-border);
        border-radius: 14px;
        padding: 0.95rem 1rem;
    }}

    .ams-preview-step {{
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--ams-accent);
        margin-bottom: 0.3rem;
    }}

    .ams-preview-label {{
        font-size: 0.95rem;
        font-weight: 600;
        color: var(--ams-ink);
    }}

    /* Simple option cards on Create Music */
    .ams-option-card {{
        background: var(--ams-surface);
        border: 1.5px solid var(--ams-border);
        border-radius: 16px;
        padding: 1.15rem 1rem;
        text-align: center;
        box-shadow: 0 2px 10px rgba(29, 27, 25, 0.025);
        transition: all 0.16s ease;
        margin-bottom: 0.45rem;
    }}

    .ams-option-card-selected {{
        border: 2px solid var(--ams-accent);
        background: var(--ams-accent-soft);
        box-shadow: 0 8px 20px rgba(31, 110, 108, 0.12);
    }}

    .ams-option-dot {{
        width: 10px;
        height: 10px;
        border-radius: 999px;
        display: inline-block;
        margin-right: 7px;
        vertical-align: middle;
    }}

    .ams-option-name {{
        font-size: 1.02rem;
        font-weight: 700;
        color: var(--ams-ink);
    }}

    /* Step heading label */
    .ams-step-badge {{
        display: inline-flex;
        align-items: center;
        gap: 8px;
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--ams-accent);
        margin-bottom: 0.25rem;
    }}

    .ams-step-heading {{
        font-family: 'Fraunces', Georgia, serif;
        font-size: 1.38rem;
        font-weight: 600;
        color: var(--ams-ink);
        margin: 0 0 0.75rem 0;
    }}

    /* Metric tiles */
    .ams-metric {{
        background: var(--ams-surface);
        border: 1px solid var(--ams-border);
        border-radius: 16px;
        padding: 1.05rem 1.2rem;
        box-shadow: 0 2px 10px rgba(29, 27, 25, 0.025);
        height: 100%;
    }}

    .ams-metric-label {{
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--ams-muted);
        margin-bottom: 0.35rem;
    }}

    .ams-metric-value {{
        font-size: 1.48rem;
        font-weight: 700;
        color: var(--ams-ink);
        line-height: 1.2;
    }}

    .ams-metric-sub {{
        font-size: 0.82rem;
        color: var(--ams-muted);
        margin-top: 0.28rem;
    }}

    /* Callouts */
    .ams-callout {{
        border-radius: 14px;
        padding: 0.95rem 1.15rem;
        font-size: 0.92rem;
        line-height: 1.55;
        margin: 0.55rem 0 1rem 0;
    }}

    .ams-callout-info {{
        background: {PALETTE["accent_soft"]};
        border: 1px solid rgba(31, 110, 108, 0.22);
        color: #164C4A;
    }}

    .ams-callout-warning {{
        background: {PALETTE["warning_bg"]};
        border: 1px solid {PALETTE["warning_border"]};
        color: {PALETTE["warning_ink"]};
    }}

    .ams-callout-neutral {{
        background: #F4EFE8;
        border: 1px solid var(--ams-border);
        color: var(--ams-ink);
    }}

    /* Uploaded file chip */
    .ams-file-chip {{
        display: flex;
        align-items: center;
        gap: 10px;
        background: var(--ams-accent-soft);
        border: 1px solid rgba(31, 110, 108, 0.22);
        border-radius: 12px;
        padding: 0.65rem 0.95rem;
        font-size: 0.92rem;
        font-weight: 600;
        color: var(--ams-ink);
    }}

    /* Buttons */
    div.stButton > button, div.stDownloadButton > button {{
        border-radius: 12px;
        font-weight: 600;
        transition: transform 0.14s ease, box-shadow 0.16s ease, background-color 0.16s ease;
    }}

    div.stButton > button[kind="primary"], div.stDownloadButton > button[kind="primary"] {{
        background-color: var(--ams-accent);
        border: 1px solid var(--ams-accent);
        color: #FFFFFF;
        padding: 0.65rem 1.35rem;
        box-shadow: 0 6px 16px rgba(31, 110, 108, 0.2);
    }}

    div.stButton > button[kind="primary"]:hover, div.stDownloadButton > button[kind="primary"]:hover {{
        background-color: #185856;
        border-color: #185856;
        transform: translateY(-1px);
        box-shadow: 0 10px 22px rgba(31, 110, 108, 0.26);
    }}

    div.stButton > button[kind="secondary"], div.stDownloadButton > button[kind="secondary"] {{
        background-color: var(--ams-surface);
        border: 1px solid var(--ams-border);
        color: var(--ams-ink);
        padding: 0.6rem 1.15rem;
    }}

    div.stButton > button[kind="secondary"]:hover, div.stDownloadButton > button[kind="secondary"]:hover {{
        border-color: var(--ams-accent);
        color: var(--ams-accent);
    }}

    /* Containers */
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        border-color: var(--ams-border);
        border-radius: 18px;
        background: var(--ams-surface);
        box-shadow: 0 3px 14px rgba(29, 27, 25, 0.03);
    }}

    /* Dividers & footer */
    .ams-divider {{
        height: 1px;
        background: var(--ams-border);
        margin: 2.2rem 0 1.85rem 0;
    }}

    .ams-footer {{
        margin-top: 2.8rem;
        padding-top: 1.1rem;
        border-top: 1px solid var(--ams-border);
        font-size: 0.84rem;
        color: var(--ams-muted);
        text-align: center;
    }}

    /* Responsive adjustments */
    @media (max-width: 768px) {{
        .block-container {{
            padding-top: 1.25rem;
            padding-left: 1rem;
            padding-right: 1rem;
        }}
        .ams-preview-row {{
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }}
        .ams-hero-title {{
            font-size: 2.1rem;
        }}
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def render_sidebar_brand() -> None:
    """Render minimal studio brand header in the sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div class="ams-brand">
                <div class="ams-brand-name">♪ AI Music Studio</div>
                <div class="ams-brand-sub">Create original music effortlessly</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_page_header(title: str, subtitle: str, eyebrow: Optional[str] = None) -> None:
    """Render consistent editorial page header."""
    eyebrow_html = f'<div class="ams-eyebrow">{html.escape(eyebrow)}</div>' if eyebrow else ""
    st.markdown(
        f"""
        {eyebrow_html}
        <h1 class="ams-page-title">{html.escape(title)}</h1>
        <p class="ams-page-subtitle">{html.escape(subtitle)}</p>
        """,
        unsafe_allow_html=True,
    )


def render_step_header(step_label: str, heading: str) -> None:
    """Render a clean numbered step heading."""
    st.markdown(
        f"""
        <div class="ams-step-badge">{html.escape(step_label)}</div>
        <div class="ams-step-heading">{html.escape(heading)}</div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_tile(label: str, value: str, sub: str = "", accent_color: Optional[str] = None) -> None:
    """Render a clean rounded KPI tile."""
    value_style = f' style="color:{accent_color};"' if accent_color else ""
    sub_html = f'<div class="ams-metric-sub">{html.escape(sub)}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="ams-metric">
            <div class="ams-metric-label">{html.escape(label)}</div>
            <div class="ams-metric-value"{value_style}>{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_callout(text_html: str, variant: str = "info") -> None:
    """Render a clean soft callout banner."""
    st.markdown(
        f'<div class="ams-callout ams-callout-{variant}">{text_html}</div>',
        unsafe_allow_html=True,
    )


def render_svg_asset(filename: str, alt: str = "Illustration") -> None:
    """Inline an SVG illustration cleanly so it scales responsively."""
    svg_path: Path = ASSETS_DIR / filename
    if not svg_path.is_file():
        return
    encoded = base64.b64encode(svg_path.read_bytes()).decode("ascii")
    st.markdown(
        f'<img src="data:image/svg+xml;base64,{encoded}" alt="{html.escape(alt)}" '
        f'style="width:100%;height:auto;display:block;border-radius:22px;'
        f'box-shadow:0 16px 40px rgba(29,27,25,0.08);" />',
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    """Render minimal consumer-friendly footer."""
    st.markdown(
        '<div class="ams-footer">♪ <strong>AI Music Studio</strong> — Create, listen, and download original music.</div>',
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    """Initialize shared Streamlit session state keys."""
    if "selected_model_key" not in st.session_state:
        st.session_state["selected_model_key"] = "hybrid"
    if "generated_history" not in st.session_state:
        st.session_state["generated_history"] = []
    if "latest_generation" not in st.session_state:
        st.session_state["latest_generation"] = None
    if "seed_uploader_key" not in st.session_state:
        st.session_state["seed_uploader_key"] = 0
