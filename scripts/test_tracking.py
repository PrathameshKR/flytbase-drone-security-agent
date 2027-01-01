"""Run YOLO + ByteTrack at 5 FPS and save JSON, analytics, and an annotated clip."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.drone_agent.config import get_settings
from src.drone_agent.agent.tools.analytics import summarize_object_activity
from src.drone_agent.agent.tools.behavior import analyze_security_events
from src.drone_agent.perception.detectors import YOLODetector
from src.drone_agent.perception.frame_preprocessing import FramePreprocessor
from src.drone_agent.perception.tracking import YOLOTrackingSession


def annotate_frame(frame, detections: list[dict], frame_number: int):
    """Draw detection boxes, categories, and tracker IDs on a frame."""
    annotated = frame.copy()
    for detection in detections:
        x1, y1, x2, y2 = (
            int(round(value)) for value in detection["bbox_xyxy"]
        )
        track_id = detection.get("track_id")
        track_label = f"ID {track_id}" if track_id is not None else "ID pending"
        label = (
            f"{detection['category']} | {track_label} | "
            f"{detection['confidence']:.2f}"
        )
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(
            annotated, label, (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2, cv2.LINE_AA,
        )

    cv2.putText(
        annotated, f"Source frame: {frame_number}", (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA,
    )
    return annotated


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run standard YOLO + ByteTrack on sampled video frames."
    )
    parser.add_argument("--video", required=True, help="Path to a video file.")
    parser.add_argument(
        "--sample-interval", type=float, default=0.2,
        help="Seconds between processed frames (default: 0.2 = 5 FPS).",
    )
    parser.add_argument(
        "--max-samples", type=int, default=3000,
        help="Maximum number of sampled frames to process (default: 3000).",
    )
    parser.add_argument(
        "--zones",
        default=None,
        help="Optional JSON file containing normalized restricted-zone polygons.",
    )
    parser.add_argument("--output", default="outputs/tracking_results.json")
    parser.add_argument(
        "--annotated-output", default="outputs/tracking_annotated.mp4"
    )
    args = parser.parse_args()

    if args.sample_interval <= 0:
        parser.error("--sample-interval must be greater than zero.")
    if args.max_samples < 1:
        parser.error("--max-samples must be at least 1.")

    video_path = Path(args.video)
    if not video_path.is_file():
        raise SystemExit(f"Video file not found: {video_path}")

    settings = get_settings()
    detector = YOLODetector(
        model_path=settings.yolo_model,
        image_size=settings.image_size,
        confidence_threshold=settings.confidence_threshold,
    )
    session = YOLOTrackingSession(detector)
    preprocessor = FramePreprocessor(
        target_width=settings.image_size,
        target_height=settings.image_size,
    )

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0:
        capture.release()
        raise SystemExit("Could not determine a valid video FPS.")

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    video_start_time = datetime.now(timezone.utc)
    frame_results = []
    source_frame_indices = []
    writer = None
    annotated_path = Path(args.annotated_output)
    processed = 0

    try:
        while processed < args.max_samples:
            target_seconds = processed * args.sample_interval
            target_frame = int(round(target_seconds * fps))
            if total_frames and target_frame >= total_frames:
                break

            capture.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
            ok, frame = capture.read()
            if not ok:
                break

            timestamp = video_start_time + timedelta(seconds=target_seconds)
            prepared = preprocessor.prepare(frame)
            canonical_frame = prepared.image

            result = session.track_frame(
                canonical_frame,
                frame_id=f"{video_path.stem}_{target_frame:06d}",
                timestamp=timestamp,
            )
            result["frame_transform"] = prepared.transform.to_dict()
            frame_results.append(result)
            source_frame_indices.append(target_frame)

            annotated = annotate_frame(
                canonical_frame, result["detections"], target_frame
            )
            if writer is None:
                annotated_path.parent.mkdir(parents=True, exist_ok=True)
                height, width = annotated.shape[:2]
                writer = cv2.VideoWriter(
                    str(annotated_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    1.0 / args.sample_interval,
                    (width, height),
                )
                if not writer.isOpened():
                    raise RuntimeError(
                        f"Could not create annotated video: {annotated_path}"
                    )
            writer.write(annotated)

            processed += 1
            print(
                f"Sample {processed}: source frame {target_frame}; "
                f"detections={result['detection_count']}; "
                f"tracked={result['tracking']['tracked_detection_count']}"
            )
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    tracks: dict[str, dict] = {}
    analytics_records = []
    for frame_result in frame_results:
        for detection in frame_result["detections"]:
            track_id = detection.get("track_id")
            if track_id is None:
                continue

            analytics_records.append({
                "frame_id": detection["frame_id"],
                "timestamp": detection["timestamp"],
                "track_id": str(track_id),
                "category": detection["category"],
                "confidence": detection["confidence"],
            })
            track = tracks.setdefault(
                str(track_id),
                {
                    "track_id": str(track_id),
                    "category": detection["category"],
                    "first_frame": detection["frame_id"],
                    "last_frame": detection["frame_id"],
                    "observation_count": 0,
                },
            )
            track["last_frame"] = detection["frame_id"]
            track["observation_count"] += 1

    analytics = (
        summarize_object_activity(detections=analytics_records)
        if analytics_records
        else {
            "status": "no_tracked_objects",
            "unique_object_count": 0,
            "counts_by_category": [],
            "objects": [],
        }
    )

    security_events = None
    if args.zones:
        zones_path = Path(args.zones)
        if not zones_path.is_file():
            raise SystemExit(f"Restricted-zone file not found: {zones_path}")

        zones_config = json.loads(zones_path.read_text(encoding="utf-8"))
        if not isinstance(zones_config, list):
            raise SystemExit("Restricted-zone JSON must contain a list of zones.")

        observations = []
        for frame_result in frame_results:
            for detection in frame_result["detections"]:
                track_id = detection.get("track_id")
                bbox = detection.get("bbox_normalized")
                if track_id is None or bbox is None:
                    continue
                observations.append({
                    "frame_id": detection["frame_id"],
                    "timestamp": detection["timestamp"],
                    "track_id": str(track_id),
                    "category": detection["category"],
                    "bbox_xyxy": bbox,
                    "confidence": detection["confidence"],
                })

        security_events = analyze_security_events(
            observations=observations,
            restricted_zones=zones_config,
        )

    summary = {
        "video": str(video_path),
        "model": settings.yolo_model,
        "tracker": "bytetrack.yaml",
        "sampling_interval_seconds": args.sample_interval,
        "effective_sampling_fps": round(1.0 / args.sample_interval, 3),
        "video_fps_reported": round(fps, 3),
        "video_total_frames_reported": total_frames,
        "source_frame_indices": source_frame_indices,
        "frames_processed": processed,
        "unique_track_ids": len(tracks),
        "tracks": list(tracks.values()),
        "analytics": analytics,
        "security_events": security_events,
        "frames": frame_results,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nTracking and analytics test complete.")
    print(f"Sampling interval: {args.sample_interval} second(s)")
    print(f"Effective sampling rate: {1.0 / args.sample_interval:.2f} FPS")
    print(f"Frames processed: {processed}")
    print(f"Unique track IDs: {len(tracks)}")
    print(f"Unique objects in analytics: {analytics['unique_object_count']}")
    print(f"Counts by category: {analytics['counts_by_category']}")
    if security_events is not None:
        print(f"Security events found: {security_events['event_count']}")
        for event in security_events["events"]:
            print(
                f"  {event['event_type']} | {event['category']} "
                f"| track {event['track_id']} | zone {event['zone_name']} "
                f"| frame {event.get('frame_id', event.get('evidence_frame_ids', []))}"
            )
    print(f"JSON results: {output_path.resolve()}")
    if writer is not None:
        print(f"Annotated video: {annotated_path.resolve()}")


if __name__ == "__main__":
    main()
