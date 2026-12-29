"""Compare Models page — clean, optional performance overview."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from services.analysis import (
    build_accuracy_comparison_chart,
    build_loss_comparison_chart,
    build_validation_loss_chart,
    load_comparison_results,
)
from services.config import PALETTE
from utils.ui import (
    render_callout,
    render_footer,
    render_metric_tile,
    render_page_header,
)

render_page_header(
    title="Explore Model Performance",
    subtitle="See how each of the four options performed on our saved comparison tests.",
)

df = load_comparison_results()

# ---------------------------------------------------------------------------
# Simple highlight cards
# ---------------------------------------------------------------------------
best_test_loss_row = df.loc[df["test_loss"].idxmin()]
best_pitch_row = df.loc[df["pitch_accuracy_pct"].idxmax()]
best_dur_row = df.loc[df["duration_accuracy_pct"].idxmax()]
best_vel_row = df.loc[df["velocity_accuracy_pct"].idxmax()]
best_time_row = df.loc[df["time_accuracy_pct"].idxmax()]

c1, c2, c3, c4, c5 = st.columns(5, gap="small")
with c1:
    render_metric_tile(
        "Best overall test loss",
        f"{best_test_loss_row['test_loss']:.4f}",
        str(best_test_loss_row["model"]),
        accent_color=PALETTE["copper"],
    )
with c2:
    render_metric_tile(
        "Best pitch accuracy",
        f"{best_pitch_row['pitch_accuracy_pct']:.4f}%",
        str(best_pitch_row["model"]),
        accent_color=PALETTE["plum"],
    )
with c3:
    render_metric_tile(
        "Best duration accuracy",
        f"{best_dur_row['duration_accuracy_pct']:.4f}%",
        str(best_dur_row["model"]),
        accent_color=PALETTE["copper"],
    )
with c4:
    render_metric_tile(
        "Best velocity accuracy",
        f"{best_vel_row['velocity_accuracy_pct']:.4f}%",
        str(best_vel_row["model"]),
        accent_color=PALETTE["plum"],
    )
with c5:
    render_metric_tile(
        "Best timing accuracy",
        f"{best_time_row['time_accuracy_pct']:.4f}%",
        str(best_time_row["model"]),
        accent_color=PALETTE["plum"],
    )

st.write("")
render_callout(
    "<strong>Note (*):</strong> Weighted Hybrid's validation loss (<strong>2.4086*</strong>) comes from "
    "a weighted training objective, so it is <strong>not directly comparable</strong> to the other validation losses.",
    variant="warning",
)

# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
loss_left, loss_right = st.columns(2, gap="medium")
with loss_left:
    with st.container(border=True):
        st.plotly_chart(build_loss_comparison_chart(df), width="stretch")
with loss_right:
    with st.container(border=True):
        st.plotly_chart(build_validation_loss_chart(df), width="stretch")

with st.container(border=True):
    st.plotly_chart(build_accuracy_comparison_chart(df), width="stretch")

# ---------------------------------------------------------------------------
# Clean summary table
# ---------------------------------------------------------------------------
st.markdown("#### Full Results")

display_df = pd.DataFrame(
    {
        "Option": df["model"],
        "Validation Loss": [
            f"{row['validation_loss']:.4f}" if row["validation_loss_comparable"] else f"{row['validation_loss']:.4f}*"
            for _, row in df.iterrows()
        ],
        "Test Loss": [f"{v:.4f}" for v in df["test_loss"]],
        "Pitch Accuracy": [f"{v:.4f}%" for v in df["pitch_accuracy_pct"]],
        "Duration Accuracy": [f"{v:.4f}%" for v in df["duration_accuracy_pct"]],
        "Velocity Accuracy": [f"{v:.4f}%" for v in df["velocity_accuracy_pct"]],
        "Timing Accuracy": [f"{v:.4f}%" for v in df["time_accuracy_pct"]],
    }
)
st.dataframe(display_df, hide_index=True, width="stretch")
st.caption(
    "Each option has different strengths — no single option leads every measure. "
    "*Weighted Hybrid validation loss (2.4086) uses a weighted objective and is not directly comparable to the others."
)

render_footer()
