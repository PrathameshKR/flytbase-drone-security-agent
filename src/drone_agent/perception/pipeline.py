"""Unified frame-level perception pipeline for drone surveillance analysis.

Each input frame is letterboxed once. The resulting canonical frame is shared
by YOLO + ByteTrack and, when requested, Gemini scene understanding. Scene
analysis is opt-in per call so video processing can invoke it only on selected
keyframes rather than paying for a Gemini request on every sampled frame.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np

from src.drone_agent.config import Settings, get_settings
from src.drone_agent.perception.detectors import YOLODetector
from src.drone_agent.perception.frame_preprocessing import (
    FramePreprocessor,
    FrameTransform,
)
from src.drone_agent.perception.scene_understanding import (
    SceneUnderstandingService,
)
from src.drone_agent.perception.tracking import YOLOTrackingSession


class PerceptionPipeline:
    """Combine canonical preprocessing, object tracking, and optional scene AI.

    Create one pipeline per video stream and call :meth:`process_frame` in
    chronological order. A separate instance should be used for each stream
    because ByteTrack maintains persistent state between calls.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        preprocessor: FramePreprocessor | None = None,
        tracking_session: YOLOTrackingSession | None = None,
        scene_service: SceneUnderstandingService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.preprocessor = preprocessor or FramePreprocessor(
            target_width=self.settings.image_size,
            target_height=self.settings.image_size,
        )
        detector = YOLODetector(
            model_path=self.settings.yolo_model,
            image_size=self.settings.image_size,
            confidence_threshold=self.settings.confidence_threshold,
        )
        self.tracking_session = tracking_session or YOLOTrackingSession(detector)
        self.scene_service = scene_service

    def process_frame(
        self,
        frame: np.ndarray,
        *,
        frame_id: str,
        timestamp: datetime | None = None,
        operator_request: str | None = None,
        analyze_scene: bool = False,
    ) -> dict[str, Any]:
        """Process one source BGR frame and return a unified frame record.

        Set `analyze_scene=True` only for selected keyframes. When enabled,
        a non-empty operator_request is required. Region polygons are candidate
        suggestions and are never treated as confirmed restricted zones here.
        """
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("frame must be a non-empty NumPy image.")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be a three-channel BGR image.")
        if not isinstance(frame_id, str) or not frame_id.strip():
            raise ValueError("frame_id cannot be empty.")
        if analyze_scene and not (operator_request and operator_request.strip()):
            raise ValueError(
                "operator_request is required when analyze_scene=True."
            )

        observed_at = timestamp or datetime.now(timezone.utc)
        if observed_at.tzinfo is None:
            observed_at = observed_at.replace(tzinfo=timezone.utc)

        prepared = self.preprocessor.prepare(frame)
        canonical_frame = prepared.image

        tracking_result = self.tracking_session.track_frame(
            canonical_frame,
            frame_id=frame_id,
            timestamp=observed_at,
        )

        scene_result: dict[str, Any] = {
            "status": "not_requested",
            "analysis_performed": False,
            "scene": None,
        }
        if analyze_scene:
            if self.scene_service is None:
                self.scene_service = SceneUnderstandingService(self.settings)
            scene = self.scene_service.analyze_frame(
                canonical_frame,
                operator_request=operator_request or "",
                color_order="BGR",
                frame_transform=prepared.transform,
            )
            scene_result = {
                "status": "completed",
                "analysis_performed": True,
                "scene": scene.model_dump(mode="json"),
                "regions_require_operator_confirmation": True,
            }

        return {
            "schema_version": "1.0",
            "frame_id": frame_id,
            "timestamp": observed_at.isoformat(),
            "frame_width": int(canonical_frame.shape[1]),
            "frame_height": int(canonical_frame.shape[0]),
            "frame_transform": prepared.transform.to_dict(),
            "object_perception": {
                "detector": tracking_result["detector"],
                "detection_count": tracking_result["detection_count"],
                "tracked_detection_count": tracking_result["tracking"][
                    "tracked_detection_count"
                ],
                "detections": tracking_result["detections"],
                "inference_ms": tracking_result["inference_ms"],
                "model_load_ms": tracking_result["model_load_ms"],
                "tracking": tracking_result["tracking"],
            },
            "scene_understanding": scene_result,
        }


__all__ = ["PerceptionPipeline", "FrameTransform"]
