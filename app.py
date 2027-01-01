"""Streamlit dashboard for video-based drone surveillance analysis."""

from __future__ import annotations

import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import streamlit as st
from google import genai

from src.drone_agent.agent.tools.analytics import summarize_object_activity
from src.drone_agent.config import get_settings
from src.drone_agent.perception.pipeline import PerceptionPipeline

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
    }


st.markdown(
    """
    <div class="main-heading">
        <div>
            <div class="eyebrow">INTELLIGENCE WORKSPACE</div>
            <h1>Drone Security Analyst</h1>
            <div class="subheading">Understand activity. Investigate events. Monitor with confidence.</div>
        </div>
        <div class="system-pill"><span></span> ANALYSIS SYSTEM</div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <span class="brand-mark">◉</span>
            <span>Drone Analyst</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("＋  New analysis", use_container_width=True, type="primary"):
        st.session_state.analysis_result = None
        st.session_state.video_summary = None
        st.session_state.proposed_zones = []
        st.session_state.chat_history = []
        st.session_state.active_video_name = None
        st.rerun()

    st.markdown("**WORKSPACE**")
    st.markdown(
        """
        <div class="nav-item active">▣ &nbsp; Video monitoring</div>
        <div class="nav-item">⌘ &nbsp; Security zones</div>
        <div class="nav-item">◷ &nbsp; Security events</div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown("**RECENT ANALYSIS**")
    if st.session_state.active_video_name:
        st.caption("◉  " + st.session_state.active_video_name)
    else:
        st.caption("Your analysed videos will appear here.")

    with st.expander("Analysis settings", expanded=True):
        sample_fps = st.select_slider(
            "Sampling rate", options=[1, 2, 5, 10], value=1,
            help="Frames analysed per second.",
        )
        max_samples = st.number_input(
            "Maximum sampled frames", min_value=30, max_value=18000,
            value=900, step=30,
        )
        enable_scene_analysis = st.checkbox(
            "Gemini scene understanding", value=True,
            help="Gemini runs on selected keyframes, not every sampled frame.",
        )
        scene_every = st.number_input(
            "Scene interval (sampled frames)", min_value=1,
            max_value=300, value=10, disabled=not enable_scene_analysis,
        )
        operator_request = st.text_area(
            "Scene instruction",
            value=(
                "Describe the visible scene, identify relevant objects, and "
                "suggest areas that may require security monitoring."
            ),
            height=90, disabled=not enable_scene_analysis,
        )
    st.caption("Analysis only · No drone flight commands")

result = st.session_state.analysis_result

# Integrated conversation and video-analysis workspace.
chat_col, video_col = st.columns([1, 1.08], gap="medium")

with chat_col:
    st.subheader("Chat with agent")

    if "chat_input_version" not in st.session_state:
        st.session_state.chat_input_version = 0
    chat_input_key = f"chat_draft_{st.session_state.chat_input_version}"
    if chat_input_key not in st.session_state:
        st.session_state[chat_input_key] = ""

    chat_area = st.container(height=285, border=True)
    with chat_area:
        if not st.session_state.chat_history:
            st.markdown("### Ask about this video")
            st.caption("Choose a prompt to get started, or type your own question below.")

        for chat_item in st.session_state.chat_history[-10:]:
            with st.chat_message(chat_item["role"]):
                st.markdown(chat_item["content"])

        # Keep starter prompts visible throughout the conversation.
        st.markdown("**Suggested prompts**")
        suggestions = [
            "Summarise what is happening in this video",
            "What objects and vehicles were detected?",
            "Which areas may need security monitoring?",
            "Explain any unusual activity visible in the video",
        ]
        suggestion_cols = st.columns(2)
        for index, suggestion in enumerate(suggestions):
            with suggestion_cols[index % 2]:
                if st.button(
                    suggestion,
                    key=f"chat_suggestion_{index}",
                    use_container_width=True,
                ):
                    st.session_state[chat_input_key] = suggestion
                    st.rerun()

    if "upload_widget_version" not in st.session_state:
        st.session_state.upload_widget_version = 0
    upload_key = f"chat_video_upload_{st.session_state.upload_widget_version}"

    plus_col, input_col, send_col = st.columns(
        [0.65, 5.2, 1.15], vertical_alignment="bottom"
    )
    with plus_col:
        with st.popover("＋", icon=":material/add:", help="Attach media"):
            st.markdown("**Add to your message**")
            st.file_uploader(
                "Video",
                type=["mp4", "mov", "avi", "mkv"],
                key=upload_key,
                label_visibility="collapsed",
                help="Attach a surveillance video to analyse.",
            )

    uploaded_video = st.session_state.get(upload_key)
    if uploaded_video is not None:
        attachment_col, remove_col = st.columns([8, 1], vertical_alignment="center")
        with attachment_col:
            st.markdown(
                f"""
                <div class="attachment-chip">
                    <span class="attachment-icon">▣</span>
                    <span><strong>{uploaded_video.name}</strong><br/>
                    <small>Video · {uploaded_video.size / (1024 * 1024):.1f} MB</small></span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with remove_col:
            if st.button("×", key="remove_chat_video", help="Remove attachment"):
                st.session_state.upload_widget_version += 1
                st.rerun()

    with input_col:
        st.text_input(
            "Ask a question",
            key=chat_input_key,
            placeholder="Message the security analysis agent…",
            label_visibility="collapsed",
        )
    with send_col:
        send_message = st.button(
            "Analyse" if uploaded_video is not None else "Send",
            type="primary",
            use_container_width=True,
            disabled=not (
                st.session_state[chat_input_key].strip() or uploaded_video is not None
            ),
            help=(
                "Analyse the attached video"
                if uploaded_video is not None
                else "Send message to the agent"
            ),
        )

    if send_message and uploaded_video is not None:
        video_bytes = uploaded_video.getvalue()
        st.session_state.active_video_name = uploaded_video.name
        st.session_state.proposed_zones = []
        st.session_state.video_summary = None
        st.session_state.analysis_result = None
        st.session_state.chat_history = []
        try:
            with chat_area:
                with st.chat_message("assistant"):
                    st.markdown("**Analysing the attached video**")
                    st.caption(
                        f"Processing {uploaded_video.name}. "
                        "I'll post the results here when analysis is complete."
                    )
                    with st.spinner("Agent is analysing the attached video…"):
                        analysis = process_uploaded_video(
                            video_bytes,
                            Path(uploaded_video.name).suffix or ".mp4",
                            sample_fps=int(sample_fps),
                            max_samples=int(max_samples),
                            enable_scene_analysis=enable_scene_analysis,
                            scene_every=int(scene_every),
                            operator_request=operator_request,
                        )
            st.session_state.analysis_result = analysis
            st.session_state.video_summary = analysis["summary"]
            st.session_state.proposed_zones = analysis["proposed_zones"]
            st.session_state.analysed_video_bytes = video_bytes
            st.session_state.analysed_video_name = uploaded_video.name
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": "Video analysis completed. " + analysis["summary"],
            })
            st.session_state.upload_widget_version += 1
            st.rerun()
        except Exception as exc:
            st.error(f"Video analysis failed: {type(exc).__name__}: {exc}")

    elif send_message:
        operator_message = st.session_state[chat_input_key].strip()
        st.session_state.chat_history.append({
            "role": "user", "content": operator_message
        })
        st.session_state.chat_input_version += 1
        try:
            with st.spinner("Agent is thinking…"):
                answer = answer_operator_message(
                    operator_message, st.session_state.analysis_result
                )
            st.session_state.chat_history.append({
                "role": "assistant", "content": answer
            })
        except Exception as exc:
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": f"Gemini chat failed: {type(exc).__name__}: {exc}",
            })
        st.rerun()

with video_col:
    st.subheader("Analysed video")
    if st.session_state.get("analysed_video_bytes"):
        st.caption(st.session_state.get("analysed_video_name", "Processed video"))
        st.video(st.session_state.analysed_video_bytes, width=220)
        analysis = st.session_state.analysis_result
        if analysis:
            metric_a, metric_b = st.columns(2)
            metric_a.metric(
                "Unique objects", analysis["analytics"]["unique_object_count"]
            )
            metric_b.metric("Frames analysed", analysis["frames_processed"])
            st.caption(
                f"Duration {analysis['duration_seconds']:.1f}s · "
                f"Sampling {analysis['sampled_fps']} FPS"
            )
            st.markdown("**Video summary**")
            st.write(analysis["summary"])
    else:
        st.info(
            "Your analysed video will appear here after you attach a video "
            "in chat and run analysis."
        )

st.divider()

# Lower workspace: zone suggestions/confirmation and live event feed.
zones_col, events_col = st.columns([1.2, 0.8], gap="medium")
with zones_col:
    st.subheader("Security zones")
    proposed_col, confirmed_col = st.columns(2)
    with proposed_col:
        st.markdown("**Agent-proposed zones**")
        if st.session_state.proposed_zones:
            for zone in st.session_state.proposed_zones[:3]:
                st.caption(
                    f"{zone['name']} · confidence {zone['confidence']:.2f} · "
                    f"{len(zone['polygon'])} vertices"
                )
        else:
            st.caption("No proposals yet.")
    with confirmed_col:
        st.markdown("**Confirmed zones**")
        if st.session_state.confirmed_zones:
            for zone in st.session_state.confirmed_zones[:3]:
                st.caption(zone["name"])
        else:
            st.caption("No active zones.")
    st.caption(
        "Proposals are not active until operator confirmation. Camera movement "
        "requires zones to be redrawn or reconfirmed."
    )

with events_col:
    st.subheader("Security events")
    st.caption(
        "Live analysis for alerts: restricted-zone entry and loitering events "
        "will appear here once zone confirmation and event processing are wired."
    )

with st.expander("Analysis architecture"):
    st.markdown(
        """
        - **YOLO + ByteTrack:** object detection and persistent track IDs.
        - **Gemini:** selected-keyframe scene understanding and region proposals.
        - **Behaviour analysis:** rule-based entry and loitering checks (next stage).
        - **Operator confirmation:** proposed polygons never become active automatically.
        """
    )
