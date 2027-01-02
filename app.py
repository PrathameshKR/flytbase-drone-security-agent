"""Streamlit dashboard for video-based drone surveillance analysis."""

from __future__ import annotations

import csv
import io
import json
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import streamlit as st
from google import genai

from src.drone_agent.agent.tools.analytics import summarize_object_activity
from src.drone_agent.config import get_settings
from src.drone_agent.perception.pipeline import PerceptionPipeline
from src.drone_agent.dashboard.store import DashboardStore
from src.drone_agent.agent.report_builder import build_investigation_report

st.set_page_config(
    page_title="Drone Security Analyst",
    page_icon="🚁",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Compact, restrained dark operations-console styling. */
    /* Research-assistant-inspired workspace styling. */
    [data-testid="stSidebar"] {
        background: #202326;
        border-right: 1px solid #34393d;
    }
    [data-testid="stSidebar"] .block-container {
        padding-top: 1.1rem !important;
    }
    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 10px;
        color: #f2f5f6;
        font-size: 1.12rem;
        font-weight: 700;
        padding: 0.25rem 0 1.2rem;
    }
    .brand-mark {
        color: #43c8ae;
        font-size: 1.45rem;
    }
    .nav-item {
        color: #c5cbce;
        padding: 0.62rem 0.75rem;
        margin: 0.18rem 0;
        border-radius: 0.55rem;
        font-size: 0.9rem;
    }
    .nav-item.active {
        background: #343a3e;
        color: #ffffff;
        font-weight: 600;
    }
    .main-heading {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        padding: 0.45rem 0 1.15rem;
        border-bottom: 1px solid #34393d;
        margin-bottom: 1rem;
    }
    .main-heading h1 {
        margin: 0 !important;
        font-size: 1.55rem !important;
        font-weight: 650;
    }
    .eyebrow {
        color: #48c5ad;
        font-size: 0.65rem;
        letter-spacing: 0.14em;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .subheading {
        color: #929b9f;
        font-size: 0.78rem;
        margin-top: 0.3rem;
    }
    .system-pill {
        border: 1px solid #3b5552;
        background: #202d2b;
        color: #a6d8ce;
        border-radius: 999px;
        padding: 0.38rem 0.65rem;
        font-size: 0.62rem;
        letter-spacing: 0.06em;
        white-space: nowrap;
    }
    .system-pill span {
        display: inline-block;
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: #43c8ae;
        margin: 0 0.35rem 1px 0;
    }
    /* Make the main reviewer navigation easier to notice and scan. */
    [data-testid="stTabs"] [role="tablist"] {
        display: grid !important;
        grid-template-columns: repeat(4, minmax(0, 1fr)) !important;
        align-items: stretch !important;
        width: 100% !important;
        column-gap: 1.25rem !important;
        border-bottom: 1px solid #465158 !important;
        padding: 0.35rem 0 0.55rem !important;
    }
    [data-testid="stTabs"] button[role="tab"] {
        display: flex !important;
        width: 100% !important;
        min-width: 0 !important;
        justify-content: center !important;
        min-height: 3.35rem !important;
        padding: 0.85rem 1.4rem !important;
        border-radius: 0.55rem 0.55rem 0 0 !important;
        color: #d4dcdf !important;
        font-size: 0.98rem !important;
        font-weight: 650 !important;
        letter-spacing: 0.005em !important;
        background: #242a2e !important;
        border: 1px solid #394349 !important;
        border-bottom: 3px solid transparent !important;
        opacity: 1 !important;
    }
    [data-testid="stTabs"] button[role="tab"]:hover {
        color: #ffffff !important;
        background: #30393e !important;
        border-color: #526168 !important;
    }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #74dfca !important;
        background: #20332f !important;
        border-color: #3c655c !important;
        border-bottom: 3px solid #43c8ae !important;
    }
    [data-testid="stTabs"] button[role="tab"] p {
        font-size: 0.98rem !important;
        font-weight: 650 !important;
    }
    .block-container {
        max-width: 1800px;
        padding-top: 0.35rem !important;
        padding-bottom: 0.35rem !important;
        padding-left: 1.25rem !important;
        padding-right: 1.25rem !important;
    }
    [data-testid="stAppViewContainer"] .main .block-container {
        min-height: 100vh;
    }
    [data-testid="stVerticalBlock"] {
        gap: 0.45rem !important;
    }
    header[data-testid="stHeader"] {
        height: 2.25rem;
        background: transparent;
    }
    h1 {
        font-size: 1.55rem !important;
        line-height: 1.15 !important;
        letter-spacing: -0.035em;
        margin-bottom: 0.2rem !important;
    }
    h2 {
        font-size: 0.95rem !important;
        line-height: 1.25 !important;
    }
    h3 {
        font-size: 1.05rem !important;
        line-height: 1.25 !important;
    }
    p, li, label, .stMarkdown, .stCaption {
        font-size: 0.88rem;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.55rem !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.78rem !important;
    }
    div[data-testid="stVideo"] {
        width: 100% !important;
        max-width: 220px !important;
        max-height: 18vh !important;
        overflow: hidden !important;
        display: flex !important;
        align-items: flex-start !important;
        justify-content: flex-start !important;
        background: #111820;
        border: 1px solid #263746;
        border-radius: 10px;
    }
    div[data-testid="stVideo"] video {
        display: block !important;
        width: auto !important;
        height: auto !important;
        max-width: 100% !important;
        max-height: 18vh !important;
        object-fit: contain !important;
    }
    div[data-testid="stVideo"] iframe {
        max-width: 360px !important;
        max-height: 34vh !important;
    }
    [data-testid="stFileUploader"] section {
        padding: 0.65rem 0.8rem !important;
    }
    /* Make the chat attachment control visibly read as an add button. */
    [data-testid="stPopover"] > button {
        min-width: 2.8rem !important;
        width: 2.8rem !important;
        height: 2.8rem !important;
        padding: 0 !important;
        border-radius: 0.8rem !important;
        justify-content: center !important;
        color: #f3f6f6 !important;
        border: 1px solid #4a5358 !important;
        background: #292e31 !important;
        font-size: 1.15rem !important;
    }
    [data-testid="stPopover"] > button svg {
        color: #f3f6f6 !important;
    }
    .attachment-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.65rem;
        max-width: 100%;
        padding: 0.5rem 0.75rem;
        margin: 0.15rem 0 0.45rem;
        border: 1px solid #42494d;
        border-radius: 0.8rem;
        background: #252a2d;
        color: #e9eeee;
        font-size: 0.78rem;
    }
    .attachment-chip small {
        color: #9ca7aa;
        font-size: 0.68rem;
    }
    .attachment-icon {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 2rem;
        height: 2rem;
        border-radius: 0.5rem;
        background: #354247;
        color: #7ed8c7;
        font-size: 1.1rem;
    }
    [data-testid="stChatMessage"] {
        padding: 0.55rem 0.75rem;
        border-radius: 0.65rem;
    }
    div.stButton > button[kind="primary"] {
        background: #167d8d;
        border: 1px solid #2395a5;
        color: white;
    }
    div.stButton > button[kind="primary"]:hover {
        background: #126a78;
        border-color: #38a8b7;
        color: white;
    }
    [data-testid="stAlert"] {
        padding: 0.55rem 0.75rem;
    }
    hr {
        margin: 0.8rem 0 !important;
        border-color: #283541 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


for key, default in {
    "proposed_zones": [],
    "confirmed_zones": [],
    "active_video_name": None,
    "video_summary": None,
    "analysis_result": None,
    "chat_history": [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def answer_operator_message(message: str, analysis_result: dict | None) -> str:
    """Answer operator questions using Gemini and the current video context."""
    settings = get_settings()
    if not settings.has_gemini_api_key:
        raise RuntimeError(
            "Gemini API key is missing. Configure GEMINI_API_KEY in .env "
            "or Streamlit Secrets."
        )

    context = "No video has been analysed in this session."
    if analysis_result:
        scenes = [
            item.get("scene_description", "")
            for item in analysis_result.get("scene_records", [])
            if item.get("scene_description")
        ]
        context = {
            "video_summary": analysis_result.get("summary"),
            "frames_processed": analysis_result.get("frames_processed"),
            "object_analytics": analysis_result.get("analytics"),
            "scene_descriptions": scenes,
            "proposed_zones": analysis_result.get("proposed_zones"),
            "confirmed_zones": st.session_state.confirmed_zones,
        }

    transcript = "\\n".join(
        f"{item['role'].upper()}: {item['content']}"
        for item in st.session_state.chat_history[-12:]
    )
    prompt = (
        "You are the conversational analyst in a drone surveillance analysis "
        "application. Answer the operator clearly and concisely. Use only the "
        "provided video-analysis context; never invent detections, timestamps, "
        "events, or zone confirmations. Distinguish observed evidence from "
        "uncertainty. Gemini-proposed regions are suggestions, not active zones. "
        "The application is analysis-only and cannot control a drone.\\n\\n"
        f"CURRENT VIDEO ANALYSIS CONTEXT:\\n{context}\\n\\n"
        f"CONVERSATION:\\n{transcript}\\n"
        f"OPERATOR: {message}\\nASSISTANT:"
    )
    client = genai.Client(api_key=settings.require_gemini_api_key())
    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=prompt,
    )
    answer = getattr(response, "text", None)
    if not answer:
        raise RuntimeError("Gemini returned an empty response.")
    return answer.strip()


def process_uploaded_video(
    video_bytes: bytes,
    suffix: str,
    *,
    sample_fps: int,
    max_samples: int,
    enable_scene_analysis: bool,
    scene_every: int,
    operator_request: str,
) -> dict:
    """Run sequential YOLO + ByteTrack analysis on a bounded video sample."""
    settings = get_settings()
    pipeline = PerceptionPipeline(settings=settings)
    frame_results: list[dict] = []
    scene_errors: list[str] = []

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
        temp_file.write(video_bytes)
        video_path = temp_file.name

    capture = cv2.VideoCapture(video_path)
    try:
        if not capture.isOpened():
            raise RuntimeError("OpenCV could not open the uploaded video.")

        source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if source_fps <= 0 or total_frames <= 0:
            raise RuntimeError("The uploaded video has invalid FPS or frame metadata.")

        duration = total_frames / source_fps
        interval = 1.0 / sample_fps
        sample_count = min(max_samples, int(duration * sample_fps) + 1)
        progress = st.progress(0, text="Starting video analysis…")
        status = st.empty()
        video_start = datetime.now(timezone.utc)

        for sample_index in range(sample_count):
            seconds = sample_index * interval
            if seconds >= duration:
                break
            source_index = min(int(round(seconds * source_fps)), total_frames - 1)
            capture.set(cv2.CAP_PROP_POS_FRAMES, source_index)
            ok, frame = capture.read()
            if not ok:
                break

            frame_id = f"sample_{sample_index:06d}"
            timestamp = video_start + timedelta(seconds=seconds)
            run_scene = (
                enable_scene_analysis
                and bool(operator_request.strip())
                and sample_index % scene_every == 0
            )
            try:
                record = pipeline.process_frame(
                    frame,
                    frame_id=frame_id,
                    timestamp=timestamp,
                    operator_request=operator_request if run_scene else None,
                    analyze_scene=run_scene,
                )
                frame_results.append(record)
            except Exception as exc:
                # Do not silently discard a scene-analysis failure.
                scene_errors.append(f"{frame_id}: {type(exc).__name__}: {exc}")
                if run_scene:
                    # The tracker has already processed this frame before the
                    # optional Gemini call. Continue with the next sampled frame.
                    pass
                else:
                    raise

            progress.progress(
                min((sample_index + 1) / max(sample_count, 1), 1.0),
                text=f"Analysing sample {sample_index + 1}/{sample_count}",
            )
            status.caption(
                f"Processed {len(frame_results)} frames · "
                f"scene-analysis errors: {len(scene_errors)}"
            )

        progress.empty()
        status.empty()
    finally:
        capture.release()
        Path(video_path).unlink(missing_ok=True)

    tracked_records = []
    for frame in frame_results:
        for detection in frame["object_perception"]["detections"]:
            track_id = detection.get("track_id")
            if track_id is None:
                continue
            tracked_records.append({
                "frame_id": frame["frame_id"],
                "timestamp": frame["timestamp"],
                "track_id": str(track_id),
                "category": detection["category"],
                "confidence": detection["confidence"],
            })

    analytics = (
        summarize_object_activity(detections=tracked_records)
        if tracked_records
        else {
            "status": "no_tracked_objects",
            "unique_object_count": 0,
            "counts_by_category": [],
            "objects": [],
        }
    )

    scene_records = [
        frame["scene_understanding"]["scene"]
        for frame in frame_results
        if frame["scene_understanding"].get("scene")
    ]
    scene_descriptions = list(dict.fromkeys(
        scene["scene_description"].strip()
        for scene in scene_records
        if scene.get("scene_description", "").strip()
    ))
    if scene_descriptions:
        scene_text = " ".join(scene_descriptions[:3])
        category_counts = ", ".join(
            f"{item['category']}: {item['unique_object_count']}"
            for item in analytics.get("counts_by_category", [])
        ) or "no tracked objects"
        summary = f"{scene_text} Detected tracked objects — {category_counts}."
    else:
        category_counts = ", ".join(
            f"{item['category']}: {item['unique_object_count']}"
            for item in analytics.get("counts_by_category", [])
        ) or "no tracked objects"
        summary = (
            f"Analysed {len(frame_results)} sampled frames; "
            f"identified {analytics['unique_object_count']} unique tracked objects "
            f"({category_counts}). Scene description was not available."
        )

    proposed_zones = []
    if scene_records:
        latest_scene = scene_records[-1]
        for index, region in enumerate(latest_scene.get("regions", []), start=1):
            proposed_zones.append({
                "zone_id": f"proposal_{index}",
                "name": region["label"].replace("_", " ").title(),
                "description": region["description"],
                "confidence": region["confidence"],
                "polygon": [
                    (point["x"], point["y"]) for point in region["polygon"]
                ],
                "source": "Gemini keyframe suggestion; operator confirmation required",
            })

    return {
        "frames_processed": len(frame_results),
        "analytics": analytics,
        "scene_records": scene_records,
        "proposed_zones": proposed_zones,
        "summary": summary,
        "scene_errors": scene_errors,
        "source_fps": source_fps,
        "duration_seconds": duration,
        "sampled_fps": sample_fps,
        "frame_results": frame_results,
    }


store = DashboardStore()
for key, default in {
    "current_run_id": None,
    "run_mode": "Video",
    "run_events": [],
    "active_tab": "Overview",
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# Compact ingestion bar: keep the evidence workspace full-width.
st.markdown(
    """
    <style>
    [data-testid="stSidebar"], [data-testid="collapsedControl"] {
        display: none !important;
    }
    .block-container {
        max-width: 100% !important;
        padding-left: 1.25rem !important;
        padding-right: 1.25rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

uploaded_video = None
preset_name = None
sample_fps = 1
max_samples = 900
enable_scene_analysis = True
scene_every = 10
operator_request = "Describe the visible scene and suggest areas requiring security monitoring."
loitering_seconds = 30
alert_cooldown = 60

def reset_current_run() -> None:
    """Clear run outputs and uploaded files before Streamlit rebuilds widgets."""
    keys_to_clear = (
        "analysis_result",
        "video_summary",
        "proposed_zones",
        "confirmed_zones",
        "active_video_name",
        "analysed_video_bytes",
        "analysed_video_name",
        "current_run_id",
        "telemetry_records",
        "telemetry_file_name",
        "review_multi_input_upload",
        "qa_prompt",
    )
    for key in keys_to_clear:
        st.session_state.pop(key, None)
    st.session_state.chat_history = []


# Keep the controls on one aligned row and give the configuration panel room.
st.markdown(
    """
    <style>
    /* Match the upload control height to the adjacent action buttons. */
    [data-testid="stFileUploaderDropzone"] {
        min-height: 52px !important;
        height: 52px !important;
        padding: 0.35rem 0.65rem !important;
        display: flex !important;
        align-items: center !important;
    }
    [data-testid="stFileUploaderDropzone"] > div {
        flex-direction: row !important;
        align-items: center !important;
        gap: 0.6rem !important;
    }
    /* Keep the Upload action compact inside the larger dropzone. */
    [data-testid="stFileUploaderDropzone"] button {
        min-height: 1.7rem !important;
        height: 1.7rem !important;
        padding: 0.18rem 0.55rem !important;
        font-size: 0.72rem !important;
        line-height: 1 !important;
        border-radius: 0.45rem !important;
        flex: 0 0 auto !important;
    }
    [data-testid="stFileUploaderDropzone"] button p {
        font-size: 0.72rem !important;
        margin: 0 !important;
        line-height: 1 !important;
    }
    /* Hide Streamlit's add-more-files control after a file is selected. */
    [data-testid="stFileUploader"]:has([data-testid="stFileUploaderFile"]) [data-testid="stFileUploaderDropzone"] button {
        display: none !important;
    }
    [data-testid="stFileUploaderDropzone"] small {
        display: none !important;
    }
    [data-testid="stFileUploaderDropzone"]::after {
        content: "Supports video, telemetry CSV/JSON, or both";
        display: block;
        color: #b8c0c4;
        font-size: 0.82rem;
        line-height: 1.25;
        margin-left: 0.8rem;
        white-space: nowrap;
        align-self: center;
        min-width: 0;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    /* Constrain the whole uploader, including Streamlit's selected-file row.
       The selected file is rendered outside the dropzone in some Streamlit versions. */
    [data-testid="stFileUploader"] {
        width: 100% !important;
        min-width: 0 !important;
        max-width: 100% !important;
        overflow: hidden !important;
    }
    [data-testid="stFileUploader"]:has([data-testid="stFileUploaderFile"]) section {
        height: auto !important;
        min-height: 52px !important;
        max-height: 52px !important;
        overflow: hidden !important;
    }
    [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] {
        box-sizing: border-box !important;
        display: flex !important;
        width: fit-content !important;
        max-width: 100% !important;
        min-width: 0 !important;
        overflow: hidden !important;
        margin: 0.25rem 0 !important;
    }
    [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] > div {
        min-width: 0 !important;
        max-width: 100% !important;
        overflow: hidden !important;
    }
    [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] span {
        min-width: 0 !important;
        max-width: 100% !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
        white-space: nowrap !important;
    }
    @media (max-width: 900px) {
        [data-testid="stFileUploaderDropzone"]::after {
            white-space: normal !important;
            font-size: 0.72rem !important;
        }
    }
    [data-testid="stPopoverBody"] {
        width: min(760px, 88vw) !important;
        max-width: 88vw !important;
        max-height: 86vh !important;
        overflow-y: auto !important;
        padding: 1.25rem !important;
    }
    [data-testid="stPopoverBody"] [data-testid="stVerticalBlock"] {
        gap: 0.8rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("### Drone Security Analyst")
st.caption("Reviewer workspace · Evidence-led analysis · No drone flight commands")
bar_mode, bar_upload, bar_run, bar_config, bar_reset = st.columns(
    [1.0, 2.55, 1.05, 1.25, 1.0],
    vertical_alignment="bottom",
)
with bar_mode:
    source_mode = st.selectbox(
        "Input mode", ["Auto-detect", "Video", "Telemetry", "Video + Telemetry", "Preset", "Custom"],
        index=0, key="review_input_mode",
    )
    st.session_state.run_mode = source_mode
with bar_upload:
    uploaded_files = st.file_uploader(
        "Video and/or simulated telemetry",
        type=["mp4", "mov", "avi", "mkv", "csv", "json"],
        accept_multiple_files=True,
        key="review_multi_input_upload",
        label_visibility="collapsed",
        help="Use this single upload control for video, telemetry CSV/JSON, or both.",
    )
    uploaded_video = next(
        (item for item in uploaded_files
         if Path(item.name).suffix.lower() in (".mp4", ".mov", ".avi", ".mkv")),
        None,
    )
    telemetry_file = next(
        (item for item in uploaded_files
         if Path(item.name).suffix.lower() in (".csv", ".json")),
        None,
    )
with bar_run:
    run_clicked = st.button(
        "▶ Run analysis",
        type="primary",
        use_container_width=True,
        disabled=(
            source_mode in ("Preset", "Custom")
            or (source_mode == "Video" and uploaded_video is None)
            or (source_mode == "Telemetry" and telemetry_file is None)
            or (source_mode == "Video + Telemetry" and (uploaded_video is None or telemetry_file is None))
            or (source_mode == "Auto-detect" and not uploaded_files)
        ),
    )

with bar_config:
    with st.popover("⚙ Configure Run", use_container_width=True):
        st.markdown("**Confirmed restricted zones**")
        st.caption("Enter polygons in normalized image coordinates (0–1). Gemini proposals are never activated automatically.")
        zone_json = st.text_area("Zone definitions (JSON)", value=json.dumps(st.session_state.get("confirmed_zones", []), indent=2), height=130, key="confirmed_zone_json_editor")
        if st.button("Apply confirmed zones", key="apply_confirmed_zones"):
            try:
                parsed_zones = json.loads(zone_json or "[]")
                if not isinstance(parsed_zones, list):
                    raise ValueError("Zone definitions must be a JSON array.")
                from src.drone_agent.agent.tools.behavior import RestrictedZone
                st.session_state.confirmed_zones = [RestrictedZone.model_validate(item).model_dump(mode="json") for item in parsed_zones]
                st.success(f"Applied {len(parsed_zones)} confirmed zone(s).")
            except Exception as exc:
                st.error(f"Invalid zone definitions: {exc}")

        st.markdown("### Run configuration")
        sampling_col, limits_col = st.columns(2)
        with sampling_col:
            st.markdown("**Sampling**")
            sample_fps = st.select_slider(
                "Sampling FPS", options=[1, 2, 5, 10], value=1
            )
            max_samples = st.number_input(
                "Maximum frames", min_value=30, max_value=18000,
                value=900, step=30,
            )
        with limits_col:
            st.markdown("**Alert rules**")
            loitering_seconds = st.number_input(
                "Loitering threshold (seconds)",
                min_value=5, max_value=600, value=30,
            )
            alert_cooldown = st.number_input(
                "Alert cooldown (seconds)",
                min_value=0, max_value=3600, value=60,
            )
        st.divider()
        st.markdown("**Gemini scene understanding**")
        enable_scene_analysis = st.checkbox(
            "Enable scene understanding", value=True
        )
        scene_every = st.number_input(
            "Gemini interval (sampled frames)",
            min_value=1, max_value=300, value=10,
            disabled=not enable_scene_analysis,
        )
        operator_request = st.text_area(
            "Scene instruction",
            value=operator_request,
            height=110,
            disabled=not enable_scene_analysis,
        )
        st.caption(
            "Settings are applied to video analysis. Alert thresholds are "
            "configuration values; rule-triggered alerts are not yet wired "
            "into the video pipeline."
        )

with bar_reset:
    st.button(
        "↺ Reset run",
        use_container_width=True,
        on_click=reset_current_run,
        help="Clear the current analysis, uploaded files and conversation.",
    )

# Parse telemetry selected through the shared video/telemetry uploader.
telemetry_records = []
telemetry_error = None
if telemetry_file is not None:
    try:
        telemetry_text = telemetry_file.getvalue().decode("utf-8-sig")
        if telemetry_file.name.lower().endswith(".csv"):
            telemetry_records = list(csv.DictReader(io.StringIO(telemetry_text)))
        else:
            payload = json.loads(telemetry_text)
            if isinstance(payload, list):
                telemetry_records = payload
            elif isinstance(payload, dict):
                telemetry_records = payload.get("telemetry", payload.get("records", []))
            else:
                raise ValueError("JSON must contain a list or an object with 'telemetry'/'records'.")
        if not isinstance(telemetry_records, list) or not all(
            isinstance(item, dict) for item in telemetry_records
        ):
            raise ValueError("Telemetry must be a list of record objects.")
        if not telemetry_records:
            raise ValueError("The telemetry file contains no records.")
        st.success(f"Loaded {len(telemetry_records):,} telemetry records from {telemetry_file.name}.")
    except Exception as exc:
        telemetry_error = f"{type(exc).__name__}: {exc}"
        telemetry_records = []
        st.error(f"Could not read telemetry file: {telemetry_error}")

st.divider()
workspace_col = st.container()
with workspace_col:
    # Header and run identity.
    current_run = (
        store.get_run(st.session_state.current_run_id)
        if st.session_state.current_run_id else None
    )
    run_label = st.session_state.current_run_id or "Not started"
    settings = get_settings()
    model_label = getattr(settings, "gemini_model", None) or "Gemini not configured"
    st.markdown(
        f"""<div class="main-heading">
          <div><div class="eyebrow">SECURITY OPERATIONS · REVIEWER DEMO</div>
          <h1>Drone Security Analyst</h1>
          <div class="subheading">Evidence-led video monitoring and investigation</div></div>
          <div class="system-pill"><span></span> {source_mode.upper()} · {model_label} · {run_label}</div>
        </div>""",
        unsafe_allow_html=True,
    )
    
    if run_clicked and (source_mode == "Telemetry" or (source_mode == "Auto-detect" and uploaded_video is None)):
        if telemetry_error or not telemetry_records:
            st.error("Upload a valid simulated telemetry CSV or JSON file before starting.")
            st.stop()
        telemetry_run_id = store.create_run(
            source_mode="telemetry",
            source_name=telemetry_file.name,
            model_name=model_label,
            metadata={"telemetry_file": telemetry_file.name, "telemetry_records": telemetry_records},
        )
        st.session_state.current_run_id = telemetry_run_id
        st.session_state.telemetry_records = telemetry_records
        st.session_state.telemetry_file_name = telemetry_file.name
        store.add_event(
            telemetry_run_id,
            "telemetry_ingested",
            f"Loaded {len(telemetry_records)} telemetry records from {telemetry_file.name}",
            details={"record_count": len(telemetry_records), "file_name": telemetry_file.name},
        )
        report = build_investigation_report(
            run_id=telemetry_run_id,
            telemetry_name=telemetry_file.name,
            telemetry_records=telemetry_records,
        )
        telemetry_summary = report.executive_summary
        store.complete_run(
            telemetry_run_id,
            summary=telemetry_summary,
            metadata={
                "telemetry_file": telemetry_file.name,
                "telemetry_record_count": len(telemetry_records),
                "telemetry_records": telemetry_records,
                "investigation_report": report.model_dump(mode="json"),
            },
        )
        store.add_event(
            telemetry_run_id, "report_generated",
            "Evidence-backed telemetry investigation report generated.",
            details={"report_id": report.report_id, "finding_count": len(report.findings)},
        )
        st.session_state.investigation_report = report.model_dump(mode="json")
        st.session_state.video_summary = telemetry_summary
        st.rerun()

    if run_clicked and source_mode == "Video + Telemetry" and (uploaded_video is None or not telemetry_records):
        st.error("Video + Telemetry mode requires a valid telemetry CSV or JSON file.")
        st.stop()

    if run_clicked and uploaded_video is not None and source_mode in ("Auto-detect", "Video", "Video + Telemetry"):
        if source_mode == "Video + Telemetry" and not telemetry_records:
            st.error("Video + Telemetry mode requires both a video and a valid telemetry file.")
            st.stop()
        if telemetry_error:
            st.error("Fix the telemetry input before starting this run.")
            st.stop()
        run_id = store.create_run(
            source_mode="video_with_telemetry" if telemetry_records else "video",
            source_name=uploaded_video.name,
            model_name=model_label,
            metadata={
                "sample_fps": sample_fps,
                "max_frames": int(max_samples),
                "telemetry_file": telemetry_file.name if telemetry_file else None,
                "telemetry_records": telemetry_records,
            },
        )
        st.session_state.current_run_id = run_id
        store.add_event(run_id, "video_uploaded", f"Uploaded {uploaded_video.name}")
        if telemetry_records:
            st.session_state.telemetry_records = telemetry_records
            st.session_state.telemetry_file_name = telemetry_file.name
            store.add_event(
                run_id,
                "telemetry_ingested",
                f"Loaded {len(telemetry_records)} telemetry records from {telemetry_file.name}",
                details={"record_count": len(telemetry_records), "file_name": telemetry_file.name},
            )
        try:
            with st.status("Agent is analysing the video…", expanded=True) as status_box:
                analysis = process_uploaded_video(
                    uploaded_video.getvalue(),
                    Path(uploaded_video.name).suffix or ".mp4",
                    sample_fps=int(sample_fps),
                    max_samples=int(max_samples),
                    enable_scene_analysis=enable_scene_analysis,
                    scene_every=int(scene_every),
                    operator_request=operator_request,
                )
                status_box.update(label="Video analysis completed", state="complete")
            st.session_state.analysis_result = analysis
            st.session_state.video_summary = analysis["summary"]
            st.session_state.active_video_name = uploaded_video.name
            st.session_state.analysed_video_bytes = uploaded_video.getvalue()
            st.session_state.analysed_video_name = uploaded_video.name
            st.session_state.proposed_zones = analysis["proposed_zones"]
            for frame in analysis.get("frame_results", []):
                detections = frame.get("object_perception", {}).get("detections", [])
                store.add_frame(run_id, {
                    "frame_id": frame["frame_id"],
                    "timestamp": frame["timestamp"],
                    "caption": ", ".join(sorted({d.get("category", "object") for d in detections})),
                    "entities": [
                        {"category": d.get("category"), "track_id": d.get("track_id")}
                        for d in detections
                    ],
                    "extraction": frame,
                })
            report = build_investigation_report(
                run_id=run_id,
                video_name=uploaded_video.name,
                video_analysis=analysis,
                telemetry_name=telemetry_file.name if telemetry_records else None,
                telemetry_records=telemetry_records,
                confirmed_zones=st.session_state.get("confirmed_zones", []),
                loitering_threshold_seconds=loitering_seconds,
            )
            for finding in report.findings:
                if finding.category not in {"restricted_zone_entry", "loitering", "telemetry_threshold"}:
                    continue
                first_evidence = finding.evidence[0] if finding.evidence else None
                store.add_alert(run_id, {
                    "timestamp": first_evidence.timestamp.isoformat() if first_evidence and first_evidence.timestamp else datetime.now(timezone.utc).isoformat(),
                    "severity": finding.severity,
                    "zone": None,
                    "reason": f"{finding.title}: {finding.description}",
                    "frame_id": first_evidence.frame_id if first_evidence else None,
                    "dedupe_key": finding.finding_id,
                })
            store.complete_run(
                run_id, summary=report.executive_summary,
                metadata={
                    "frames_processed": analysis["frames_processed"],
                    "analytics": analysis["analytics"],
                    "telemetry_file": telemetry_file.name if telemetry_records else None,
                    "telemetry_record_count": len(telemetry_records),
                    "telemetry_records": telemetry_records,
                    "investigation_report": report.model_dump(mode="json"),
                },
            )
            store.add_event(
                run_id, "report_generated",
                "Evidence-backed investigation report generated.",
                details={"report_id": report.report_id, "finding_count": len(report.findings)},
            )
            st.session_state.investigation_report = report.model_dump(mode="json")
            store.add_event(run_id, "analysis_completed",
                            f"Processed {analysis['frames_processed']} sampled frames")
            st.session_state.chat_history.append({
                "role": "assistant", "content": "Video analysis completed. " + analysis["summary"]
            })
            st.rerun()
        except Exception as exc:
            store.fail_run(run_id, f"{type(exc).__name__}: {exc}")
            store.add_event(run_id, "analysis_failed", str(exc), severity="high")
            st.error(f"Analysis failed: {type(exc).__name__}: {exc}")
    
    analysis = st.session_state.get("analysis_result")
    run_id = st.session_state.get("current_run_id")
    run_row = store.get_run(run_id) if run_id else None
    summary = (analysis or {}).get("summary") or (run_row or {}).get("summary")
    if summary:
        st.info("**Monitoring summary**  " + summary)
    else:
        st.info("**Ready for review**  Upload a video or select a scenario preset to begin. A completed evidence-backed demo run will be added as the next milestone.")
    
    analytics = (analysis or {}).get("analytics", {})
    frames_count = (analysis or {}).get("frames_processed", 0)
    entities_count = analytics.get("unique_object_count", 0)
    alerts = store.list_alerts(run_id) if run_id else []
    events = store.list_events(run_id) if run_id else []
    kpi_cols = st.columns(5)
    kpi_cols[0].metric("Frames indexed", frames_count)
    kpi_cols[1].metric("Active / high alerts", sum(not a["acknowledged"] for a in alerts))
    kpi_cols[2].metric("Unique entities", entities_count)
    kpi_cols[3].metric("Motion-skipped", "—")
    kpi_cols[4].metric("LLM calls", len((analysis or {}).get("scene_records", [])))
    
    overview_tab, index_tab, qa_tab, trace_tab = st.tabs(
        ["Overview", "Frame Index", "Analyst Q&A", "Run Trace & Tests"]
    )
    
    with overview_tab:
        alert_col, activity_col = st.columns([1, 1], gap="large")
        with alert_col:
            st.subheader("Alerts")
            if alerts:
                for alert in alerts:
                    sev = alert["severity"].upper()
                    badge = "🔴" if sev in ("HIGH", "CRITICAL") else "🟠" if sev == "MEDIUM" else "🔵"
                    st.markdown(f"{badge} **{sev}** · {alert['timestamp']} · {alert.get('zone') or 'Zone unspecified'}")
                    st.write(alert["reason"])
                    if not alert["acknowledged"] and st.button("Acknowledge", key=f"ack_{alert['alert_id']}"):
                        store.acknowledge_alert(alert["alert_id"])
                        st.rerun()
            else:
                st.caption("No rule-triggered alerts have been persisted for this run.")
        with activity_col:
            st.subheader("Activity logs")
            if events:
                for event in events:
                    st.caption(f"{event['timestamp']} · {event['event_type']}")
                    st.write(event["message"])
            elif analysis:
                st.caption("Frame observations are available in the index. Behaviour alerts require confirmed zones.")
            else:
                st.caption("Run activity will appear here.")
        st.subheader("Entity ledger")
        objects = analytics.get("objects", [])
        if objects:
            import pandas as pd
            entity_rows = [{
                "entity_key": item["track_id"],
                "category": item["category"],
                "visits": 1,
                "first_seen": item["first_seen"],
                "last_seen": item["last_seen"],
                "observations": item["observation_count"],
            } for item in objects]
            st.dataframe(pd.DataFrame(entity_rows), use_container_width=True, hide_index=True)
            st.caption("Track IDs are scoped to this video run; they are not cross-video identities.")
        else:
            st.caption("No tracked entities indexed yet.")
        if st.session_state.get("analysed_video_bytes"):
            with st.expander("Analysed video preview"):
                st.video(st.session_state.analysed_video_bytes, width=260)
    
    with index_tab:
        st.subheader("Evidence frame index")
        if analysis:
            import pandas as pd
            frame_rows = []
            for frame in analysis.get("frame_results", []):
                detections = frame.get("object_perception", {}).get("detections", [])
                frame_rows.append({
                    "frame_id": frame["frame_id"],
                    "timestamp": str(frame["timestamp"]),
                    "objects": ", ".join(sorted({d.get("category", "object") for d in detections})),
                    "detection_count": len(detections),
                    "scene": (frame.get("scene_understanding", {}).get("scene") or {}).get("scene_description", ""),
                })
            if frame_rows:
                frame_df = pd.DataFrame(frame_rows)
                search_term = st.text_input("Search entity or frame")
                if search_term:
                    frame_df = frame_df[
                        frame_df.astype(str).apply(
                            lambda row: row.str.contains(search_term, case=False).any(), axis=1
                        )
                    ]
                selected_frame = st.selectbox("Inspect frame", frame_df["frame_id"].tolist())
                st.dataframe(frame_df, use_container_width=True, hide_index=True)
                selected_record = next(
                    item for item in analysis["frame_results"]
                    if item["frame_id"] == selected_frame
                )
                with st.expander("Raw extraction JSON"):
                    st.json(selected_record)
            else:
                st.caption("No frame records were returned.")
        else:
            st.caption("Upload and analyse a video to populate the evidence index.")
    
    with qa_tab:
        st.subheader("Analyst Q&A")
        starters = [
            "What objects were detected in this video?",
            "Summarise the visible scene.",
            "Which findings need operator verification?",
            "What evidence supports the current summary?",
        ]
        starter_cols = st.columns(4)
        for idx, prompt_text in enumerate(starters):
            if starter_cols[idx].button(prompt_text, key=f"qa_starter_{idx}"):
                st.session_state.qa_prompt = prompt_text
        for item in st.session_state.chat_history[-12:]:
            with st.chat_message(item["role"]):
                st.markdown(item["content"])
        question = st.text_input("Ask the analyst", key="qa_prompt",
                                 placeholder="Ask about detections, frames or scene observations")
        if st.button("Ask Gemini", type="primary", disabled=not question.strip()):
            st.session_state.chat_history.append({"role": "user", "content": question})
            try:
                response_text = answer_operator_message(question, analysis)
                st.session_state.chat_history.append({"role": "assistant", "content": response_text})
            except Exception as exc:
                st.session_state.chat_history.append({
                    "role": "assistant", "content": f"Unable to answer: {type(exc).__name__}: {exc}"
                })
            st.rerun()
        with st.expander("Retrieved context"):
            st.json({
                "run_id": run_id,
                "frames_available": frames_count,
                "analytics": analytics,
                "scene_records": (analysis or {}).get("scene_records", []),
            })
    
    with trace_tab:
        st.subheader("Pipeline events")
        if events:
            import pandas as pd
            st.dataframe(pd.DataFrame(events), use_container_width=True, hide_index=True)
        else:
            st.caption("No pipeline trace events recorded yet.")
        st.subheader("Scenario checks")
        st.info("Executable preset checks will appear here when the deterministic scenario engine is implemented.")
        st.caption("A test is only marked passed after its assertion executes successfully.")
    
    with st.expander("Security zone proposals and operating limitations"):
        for zone in st.session_state.get("proposed_zones", []):
            st.markdown(f"**{zone['name']}** · confidence {zone['confidence']:.2f}")
            st.caption(zone["description"])
        if not st.session_state.get("proposed_zones"):
            st.caption("No Gemini zone proposals are available.")
        st.warning("Proposed polygons are not active zones. Operators must confirm them. Camera movement requires zones to be redrawn or reconfirmed.")
    