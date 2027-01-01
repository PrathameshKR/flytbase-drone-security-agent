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
    .block-container {
        max-width: 1600px;
        padding-top: 1rem !important;
        padding-bottom: 1.5rem !important;
    }
    header[data-testid="stHeader"] {
        height: 2.25rem;
        background: transparent;
    }
    h1 {
        font-size: 1.85rem !important;
        line-height: 1.15 !important;
        letter-spacing: -0.035em;
        margin-bottom: 0.2rem !important;
    }
    h2 {
        font-size: 1.25rem !important;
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
        max-width: 360px !important;
        max-height: 34vh !important;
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
        max-height: 34vh !important;
        object-fit: contain !important;
    }
    div[data-testid="stVideo"] iframe {
        max-width: 360px !important;
        max-height: 34vh !important;
    }
    [data-testid="stFileUploader"] section {
        padding: 0.65rem 0.8rem !important;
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


st.title("🚁 Drone Security Analyst")
st.caption(
    "Natural-language-driven surveillance analysis · "
    "Detection, tracking, scene understanding and security events"
)

with st.sidebar:
    st.header("Monitoring controls")
    sample_fps = st.select_slider(
        "Sampling rate",
        options=[1, 2, 5, 10],
        value=1,
        help="Frames analysed per second.",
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
        help="Gemini runs on selected keyframes, not every sampled frame.",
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
    st.caption("Analysis only. No drone flight commands are issued.")

summary_col, video_col = st.columns([1, 1.55], gap="large")

with video_col:
    st.subheader("Video monitoring")
    uploaded_video = st.file_uploader(
        "Upload a surveillance video",
        type=["mp4", "mov", "avi", "mkv"],
    )
    if uploaded_video is not None:
        video_bytes = uploaded_video.getvalue()
        st.video(video_bytes, width=360)
        st.caption(
            f"{uploaded_video.name} · {len(video_bytes) / (1024 * 1024):.1f} MB"
        )
    else:
        video_bytes = None
        st.info("Upload a video to begin.")

    run_clicked = st.button(
        "Run video analysis",
        type="primary",
        use_container_width=True,
        disabled=uploaded_video is None,
    )
    if run_clicked and uploaded_video is not None:
        st.session_state.active_video_name = uploaded_video.name
        st.session_state.proposed_zones = []
        st.session_state.video_summary = None
        st.session_state.analysis_result = None
        try:
            with st.spinner("Loading perception models and analysing video…"):
                result = process_uploaded_video(
                    video_bytes,
                    Path(uploaded_video.name).suffix or ".mp4",
                    sample_fps=int(sample_fps),
                    max_samples=int(max_samples),
                    enable_scene_analysis=enable_scene_analysis,
                    scene_every=int(scene_every),
                    operator_request=operator_request,
                )
            st.session_state.analysis_result = result
            st.session_state.video_summary = result["summary"]
            st.session_state.proposed_zones = result["proposed_zones"]
            st.success("Video analysis completed.")
        except Exception as exc:
            st.error(f"Video analysis failed: {type(exc).__name__}: {exc}")

with summary_col:
    st.subheader("Video summary")
    result = st.session_state.analysis_result
    if result:
        st.write(st.session_state.video_summary)
        metrics = st.columns(2)
        metrics[0].metric(
            "Unique tracked objects",
            result["analytics"]["unique_object_count"],
        )
        metrics[1].metric("Frames analysed", result["frames_processed"])
        st.caption(
            f"Video duration: {result['duration_seconds']:.1f}s · "
            f"Sampling: {result['sampled_fps']} FPS"
        )
    else:
        st.info("The one-line summary will appear here after video analysis.")

    st.divider()
    st.subheader("Chat with Gemini")
    st.caption(
        "Ask about the analysed video, detections, scene observations, or "
        "monitoring requirements."
    )
    for chat_item in st.session_state.chat_history:
        with st.chat_message(chat_item["role"]):
            st.markdown(chat_item["content"])

    operator_message = st.chat_input(
        "Ask Gemini about this video…",
        key="operator_chat_input",
    )
    if operator_message:
        st.session_state.chat_history.append({
            "role": "user",
            "content": operator_message,
        })
        with st.chat_message("user"):
            st.markdown(operator_message)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Gemini is thinking…"):
                    answer = answer_operator_message(
                        operator_message,
                        st.session_state.analysis_result,
                    )
                st.markdown(answer)
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer,
                })
            except Exception as exc:
                error_message = f"Gemini chat failed: {type(exc).__name__}: {exc}"
                st.error(error_message)
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": error_message,
                })

st.divider()
st.subheader("Security zones")
zone_col1, zone_col2 = st.columns(2)
with zone_col1:
    st.markdown("**Gemini-proposed zones**")
    if st.session_state.proposed_zones:
        for zone in st.session_state.proposed_zones:
            st.write(
                f"**{zone['name']}** · confidence {zone['confidence']:.2f}"
            )
            st.caption(zone["description"])
            st.caption(f"{len(zone['polygon'])} polygon vertices · not active")
    else:
        st.info("No proposed zones available yet.")

with zone_col2:
    st.markdown("**Operator-confirmed zones**")
    if st.session_state.confirmed_zones:
        for zone in st.session_state.confirmed_zones:
            st.write(f"**{zone['name']}**")
    else:
        st.info("No active zones. Suggestions are not activated automatically.")

if result and result["scene_errors"]:
    with st.expander("Scene-analysis warnings"):
        for warning in result["scene_errors"]:
            st.warning(warning)

st.warning(
    "Camera movement limitation: polygons remain fixed in image coordinates. "
    "If the camera view changes, the operator must redraw or reconfirm zones."
)

st.divider()
st.subheader("Security events")
st.info(
    "Restricted-zone entry and loitering analysis will be connected after "
    "operator polygon drawing and zone confirmation are implemented."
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
