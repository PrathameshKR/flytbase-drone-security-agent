"""Streamlit dashboard for the FlytBase Drone Security Analyst Agent.

The initial dashboard provides the application shell and video intake. Perception,
scene understanding, polygon editing, and event analysis are wired in later stages.
"""

from __future__ import annotations

import io
from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="Drone Security Analyst",
    page_icon="🚁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Session state is intentionally explicit: proposed zones must never become
# active monitoring zones until the operator confirms them.
if "proposed_zones" not in st.session_state:
    st.session_state.proposed_zones = []
if "confirmed_zones" not in st.session_state:
    st.session_state.confirmed_zones = []
if "active_video_name" not in st.session_state:
    st.session_state.active_video_name = None
if "video_summary" not in st.session_state:
    st.session_state.video_summary = None

st.title("🚁 Drone Security Analyst")
st.caption(
    "Natural-language-driven surveillance analysis · "
    "Detection, tracking, scene understanding and security events"
)

with st.sidebar:
    st.header("Monitoring controls")
    st.markdown("Configure the analysis job before processing a video.")
    sample_fps = st.select_slider(
        "Sampling rate",
        options=[1, 2, 5, 10],
        value=1,
        help="Number of frames analysed per second. Higher rates increase compute use.",
    )
    max_samples = st.number_input(
        "Maximum sampled frames",
        min_value=30,
        max_value=18000,
        value=900,
        step=30,
    )
    enable_scene_analysis = st.checkbox(
        "Enable Gemini scene understanding",
        value=True,
        help="Scene understanding will run on selected keyframes, not every frame.",
    )
    scene_every = st.number_input(
        "Scene analysis interval (sampled frames)",
        min_value=1,
        max_value=300,
        value=10,
        disabled=not enable_scene_analysis,
    )
    operator_request = st.text_area(
        "Operator instruction",
        value=(
            "Describe the visible scene, identify relevant objects, and suggest "
            "areas that may require security monitoring."
        ),
        height=110,
        disabled=not enable_scene_analysis,
    )
    st.divider()
    st.caption("Analysis only. This application does not issue drone flight commands.")

left, right = st.columns([1.55, 1], gap="large")

with left:
    st.subheader("Video monitoring")
    uploaded_video = st.file_uploader(
        "Upload a surveillance video",
        type=["mp4", "mov", "avi", "mkv"],
        help="Choose a video file for a bounded analysis job.",
    )

    if uploaded_video is not None:
        st.session_state.active_video_name = uploaded_video.name
        video_bytes = uploaded_video.getvalue()
        st.video(video_bytes)
        st.success(f"Video loaded: {uploaded_video.name}")
        st.caption(f"File size: {len(video_bytes) / (1024 * 1024):.1f} MB")
    else:
        st.info("Upload a video to begin. Video processing is not connected yet.")

    st.subheader("Analysis controls")
    st.write(
        f"Sampling: **{sample_fps} FPS** · "
        f"Frame limit: **{int(max_samples):,}**"
    )
    if enable_scene_analysis:
        st.write(
            f"Gemini scene analysis: **every {int(scene_every)} sampled frames**"
        )
    else:
        st.write("Gemini scene analysis: **disabled**")

    st.button(
        "Run video analysis",
        type="primary",
        use_container_width=True,
        disabled=uploaded_video is None,
        help="Video-processing integration is the next implementation milestone.",
    )
    st.caption(
        "The analysis button is a placeholder in this milestone; it does not "
        "start inference yet."
    )

with right:
    st.subheader("Video summary")
    if st.session_state.video_summary:
        st.write(st.session_state.video_summary)
    else:
        st.info("The one-line summary will appear here after video analysis.")

    st.subheader("Detection overview")
    metric_cols = st.columns(2)
    metric_cols[0].metric("Unique objects", "—")
    metric_cols[1].metric("Frames analysed", "—")
    st.caption("Detection statistics will populate after the perception pipeline is wired.")

st.divider()
st.subheader("Security zones")

zone_col1, zone_col2 = st.columns(2)
with zone_col1:
    st.markdown("**Gemini-proposed zones**")
    if st.session_state.proposed_zones:
        st.write(st.session_state.proposed_zones)
    else:
        st.info("No proposed zones yet. Gemini scene analysis has not run.")

with zone_col2:
    st.markdown("**Operator-confirmed zones**")
    if st.session_state.confirmed_zones:
        st.write(st.session_state.confirmed_zones)
    else:
        st.info("No active zones. Only operator-confirmed polygons will be monitored.")

st.warning(
    "Camera movement limitation: confirmed polygons remain fixed in image "
    "coordinates. If the camera view changes, the operator must redraw or "
    "reconfirm the affected zones."
)

st.divider()
st.subheader("Security events")
st.info(
    "Timestamped restricted-zone entry and loitering events will appear here "
    "after confirmed-zone analysis is integrated."
)

with st.expander("Analysis architecture"):
    st.markdown(
        """
        - **YOLO + ByteTrack:** object detection and persistent track IDs.
        - **Gemini:** operator-instruction interpretation and selected-keyframe
          scene understanding.
        - **Behaviour analysis:** rule-based restricted-zone entry and loitering.
        - **Operator confirmation:** Gemini region suggestions are never activated
          as restricted zones automatically.
        """
    )
