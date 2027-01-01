"""ByteTrack sessions built around the standard YOLO detector.

Create one session per video. Its persistent Ultralytics tracker state is then
shared only by sequential frames from that video.
"""

from __future__ import annotations

from datetime import datetime, timezone
from time import perf_counter
from typing import Any

import numpy as np

from src.drone_agent.perception.detectors import (
    DetectorError,
    YOLODetector,
    _validate_frame,
)


class YOLOTrackingSession:
    """Run standard YOLO with persistent ByteTrack identities for one video."""

    def __init__(
        self,
        detector: YOLODetector | None = None,
        *,
        tracker_config: str = "bytetrack.yaml",
    ) -> None:
        self.detector = detector or YOLODetector(
            model_path="yolo11n.pt",
            image_size=640,
            confidence_threshold=0.25,
        )
        self.tracker_config = tracker_config

    def track_frame(
        self,
        frame: np.ndarray,
        *,
        frame_id: str,
        timestamp: datetime | None = None,
    ) -> dict[str, Any]:
        """Detect and associate objects in the next sequential video frame."""
        _validate_frame(frame)
        if not frame_id.strip():
            raise ValueError("frame_id cannot be empty.")
        observed_at = timestamp or datetime.now(timezone.utc)

        try:
            model = self.detector.model
            model_load_ms = float(self.detector._model_load_ms or 0.0)
            start = perf_counter()
            results = model.track(
                source=frame,
                persist=True,
                tracker=self.tracker_config,
                imgsz=self.detector.image_size,
                conf=self.detector.confidence_threshold,
                verbose=False,
            )
            inference_ms = (perf_counter() - start) * 1000
        except Exception as exc:
            raise DetectorError(
                f"YOLO ByteTrack failed for frame {frame_id!r}: {exc}"
            ) from exc

        output = self.detector._normalize(
            results,
            frame=frame,
            frame_id=frame_id,
            timestamp=observed_at,
            inference_ms=inference_ms,
            model_load_ms=model_load_ms,
        )

        # Preserve the tracker identity from each Ultralytics result box.
        result_items = results if isinstance(results, (list, tuple)) else [results]
        track_ids: list[str | None] = []
        for result in result_items:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                track_id = getattr(box, "id", None)
                track_ids.append(
                    str(int(track_id.item())) if track_id is not None else None
                )

        # _normalize filters invalid boxes; retain alignment for normal valid
        # detector output and expose missing IDs explicitly as null.
        for index, detection in enumerate(output["detections"]):
            detection["track_id"] = (
                track_ids[index] if index < len(track_ids) else None
            )

        output["tracking"] = {
            "enabled": True,
            "tracker": self.tracker_config,
            "tracked_detection_count": sum(
                item["track_id"] is not None for item in output["detections"]
            ),
        }
        return output
