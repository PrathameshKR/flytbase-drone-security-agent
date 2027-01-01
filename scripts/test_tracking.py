"""Run standard YOLO + ByteTrack on a video sampled at a fixed interval."""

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
        help="JSON output path (default: outputs/tracking_results.json).",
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
    processed = 0
    source_frame_indices = []

    try:
        while processed < args.max_samples:
            target_seconds = processed * args.sample_interval
            target_frame = int(round(target_seconds * fps))
            if total_frames and target_frame >= total_frames:
                break

            # Seek to the source frame corresponding to each sampling instant.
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
            processed += 1

            print(
                f"Sample {processed}: source frame {target_frame}; "
                f"detections={result['detection_count']}; "
                f"tracked={result['tracking']['tracked_detection_count']}"
            )
    finally:
        capture.release()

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


if __name__ == "__main__":
    main()
