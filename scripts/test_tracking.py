"""Run YOLO + ByteTrack on sampled frames and save JSON plus an annotated clip."""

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
from src.drone_agent.perception.detectors import YOLODetector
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
        text_y = max(y1 - 8, 20)
        cv2.putText(
            annotated,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 220, 0),
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        annotated,
        f"Sample frame: {frame_number}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return annotated


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Smoke-test YOLO + ByteTrack on sampled video frames."
    )
    parser.add_argument("--video", required=True, help="Path to a video file.")
    parser.add_argument(
        "--sample-interval",
        type=float,
        default=1.0,
        help="Seconds between processed frames (default: 1.0 = 1 FPS).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=300,
        help="Maximum number of sampled frames to process (default: 300).",
    )
    parser.add_argument(
        "--output",
        default="outputs/tracking_results.json",
        help="JSON output path.",
    )
    parser.add_argument(
        "--annotated-output",
        default="outputs/tracking_annotated.mp4",
        help="Annotated sampled-video output path.",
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
            result = session.track_frame(
                frame,
                frame_id=f"{video_path.stem}_{target_frame:06d}",
                timestamp=timestamp,
            )
            frame_results.append(result)
            source_frame_indices.append(target_frame)

            annotated = annotate_frame(frame, result["detections"], target_frame)
            if writer is None:
                annotated_path.parent.mkdir(parents=True, exist_ok=True)
                height, width = annotated.shape[:2]
                output_fps = 1.0 / args.sample_interval
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(
                    str(annotated_path),
                    fourcc,
                    output_fps,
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
    for frame_result in frame_results:
        for detection in frame_result["detections"]:
            track_id = detection.get("track_id")
            if track_id is None:
                continue
            track = tracks.setdefault(
                track_id,
                {
                    "track_id": track_id,
                    "category": detection["category"],
                    "first_frame": detection["frame_id"],
                    "last_frame": detection["frame_id"],
                    "observation_count": 0,
                },
            )
            track["last_frame"] = detection["frame_id"]
            track["observation_count"] += 1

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
        "frames": frame_results,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nTracking test complete.")
    print(f"Sampling interval: {args.sample_interval} second(s)")
    print(f"Frames processed: {processed}")
    print(f"Unique track IDs: {len(tracks)}")
    print(f"JSON results: {output_path.resolve()}")
    if writer is not None:
        print(f"Annotated video: {annotated_path.resolve()}")


if __name__ == "__main__":
    main()
