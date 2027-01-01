"""Configurable YOLO and YOLO-World detection adapters.

The adapters return a shared, tracker-ready detection schema. Tracking is
intentionally separate so detector benchmarking can compare raw detections.
"""

from __future__ import annotations

from datetime import datetime, timezone
from time import perf_counter
from typing import Any, Protocol

import numpy as np

from src.drone_agent.config import Settings, get_settings


class DetectorError(RuntimeError):
    """Raised when a detector cannot be initialized or run."""


class DetectorAdapter(Protocol):
    """Common interface implemented by supported detection backends."""

    name: str

    def detect(
        self,
        frame: np.ndarray,
        *,
        frame_id: str,
        timestamp: datetime | None = None,
    ) -> dict[str, Any]:
        """Return detections and inference timing for one frame."""


def _validate_frame(frame: np.ndarray) -> None:
    if not isinstance(frame, np.ndarray):
        raise TypeError("frame must be a NumPy array.")
    if frame.ndim not in (2, 3) or frame.size == 0:
        raise ValueError("frame must be a non-empty image array.")
    if frame.ndim == 3 and frame.shape[2] not in (1, 3, 4):
        raise ValueError("frame must have 1, 3, or 4 channels.")


class _UltralyticsAdapter:
    """Shared inference and output normalization for Ultralytics models."""

    name = "ultralytics"

    def __init__(
        self,
        *,
        model_path: str,
        image_size: int,
        confidence_threshold: float,
        model: Any | None = None,
    ) -> None:
        self.model_path = model_path
        self.image_size = image_size
        self.confidence_threshold = confidence_threshold
        self._model = model
        self._model_load_ms = 0.0 if model is not None else None

    def _load_model(self) -> Any:
        raise NotImplementedError

    @property
    def model(self) -> Any:
        if self._model is None:
            try:
                start = perf_counter()
                self._model = self._load_model()
                self._model_load_ms = (perf_counter() - start) * 1000
            except Exception as exc:
                raise DetectorError(
                    f"Could not load {self.name} model "
                    f"{self.model_path!r}: {exc}"
                ) from exc
        return self._model

    def _normalize(
        self,
        results: Any,
        *,
        frame: np.ndarray,
        frame_id: str,
        timestamp: datetime,
        inference_ms: float,
        model_load_ms: float,
    ) -> dict[str, Any]:
        height, width = frame.shape[:2]
        detections: list[dict[str, Any]] = []
        result_items = results if isinstance(results, (list, tuple)) else [results]

        for result in result_items:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue

            names = getattr(result, "names", {}) or {}
            for box in boxes:
                class_id = int(box.cls.item())
                confidence = float(box.conf.item())
                x1, y1, x2, y2 = (
                    float(value) for value in box.xyxy[0].tolist()
                )
                x1 = min(max(x1, 0.0), float(width))
                x2 = min(max(x2, 0.0), float(width))
                y1 = min(max(y1, 0.0), float(height))
                y2 = min(max(y2, 0.0), float(height))
                if x2 <= x1 or y2 <= y1:
                    continue

                if isinstance(names, dict):
                    category = str(names.get(class_id, class_id))
                else:
                    category = str(names[class_id])

                detections.append({
                    "detection_id": f"{frame_id}:{self.name}:{len(detections)}",
                    "frame_id": frame_id,
                    "timestamp": timestamp.isoformat(),
                    "category": category,
                    "class_id": class_id,
                    "confidence": round(confidence, 6),
                    "bbox_xyxy": [
                        round(x1, 3), round(y1, 3),
                        round(x2, 3), round(y2, 3),
                    ],
                    "bbox_normalized": [
                        round(x1 / width, 6), round(y1 / height, 6),
                        round(x2 / width, 6), round(y2 / height, 6),
                    ],
                    "detector": self.name,
                })

        return {
            "detector": self.name,
            "model": self.model_path,
            "frame_id": frame_id,
            "timestamp": timestamp.isoformat(),
            "model_load_ms": round(model_load_ms, 3),
            "inference_ms": round(inference_ms, 3),
            "detection_count": len(detections),
            "detections": detections,
        }

    def detect(
        self,
        frame: np.ndarray,
        *,
        frame_id: str,
        timestamp: datetime | None = None,
    ) -> dict[str, Any]:
        _validate_frame(frame)
        if not frame_id.strip():
            raise ValueError("frame_id cannot be empty.")
        observed_at = timestamp or datetime.now(timezone.utc)

        try:
            # Resolve lazy model loading before starting the inference timer.
            model = self.model
            model_load_ms = float(self._model_load_ms or 0.0)
            start = perf_counter()
            results = model.predict(
                source=frame,
                imgsz=self.image_size,
                conf=self.confidence_threshold,
                verbose=False,
            )
            inference_ms = (perf_counter() - start) * 1000
        except Exception as exc:
            raise DetectorError(
                f"{self.name} inference failed for frame {frame_id!r}: {exc}"
            ) from exc

        return self._normalize(
            results,
            frame=frame,
            frame_id=frame_id,
            timestamp=observed_at,
            inference_ms=inference_ms,
            model_load_ms=model_load_ms,
        )


class YOLODetector(_UltralyticsAdapter):
    """Closed-vocabulary detector using a standard Ultralytics YOLO model."""

    name = "yolo"

    def _load_model(self) -> Any:
        from ultralytics import YOLO

        return YOLO(self.model_path)


class YOLOWorldDetector(_UltralyticsAdapter):
    """Open-vocabulary detector configured with operator-provided text classes."""

    name = "yolo_world"

    def __init__(
        self,
        *,
        model_path: str,
        classes: tuple[str, ...],
        image_size: int,
        confidence_threshold: float,
        model: Any | None = None,
    ) -> None:
        super().__init__(
            model_path=model_path,
            image_size=image_size,
            confidence_threshold=confidence_threshold,
            model=model,
        )
        cleaned = tuple(dict.fromkeys(
            value.strip() for value in classes if value.strip()
        ))
        if not cleaned:
            raise ValueError("YOLO-World requires at least one text class.")
        self.classes = cleaned

    def _load_model(self) -> Any:
        from ultralytics import YOLOWorld

        model = YOLOWorld(self.model_path)
        model.set_classes(list(self.classes))
        return model


class PerceptionManager:
    """Create the configured detector(s) and run them on identical frames."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        yolo_model: Any | None = None,
        yolo_world_model: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.mode = self.settings.detector_mode
        self.detectors: dict[str, DetectorAdapter] = {}

        if self.mode in {"yolo", "compare"}:
            self.detectors["yolo"] = YOLODetector(
                model_path=self.settings.yolo_model,
                image_size=self.settings.image_size,
                confidence_threshold=self.settings.confidence_threshold,
                model=yolo_model,
            )
        if self.mode in {"yolo_world", "compare"}:
            self.detectors["yolo_world"] = YOLOWorldDetector(
                model_path=self.settings.yolo_world_model,
                classes=self.settings.yolo_world_classes,
                image_size=self.settings.image_size,
                confidence_threshold=self.settings.confidence_threshold,
                model=yolo_world_model,
            )

    def detect(
        self,
        frame: np.ndarray,
        *,
        frame_id: str,
        timestamp: datetime | None = None,
    ) -> dict[str, Any]:
        """Run the selected backend(s) against the same frame."""
        _validate_frame(frame)
        observed_at = timestamp or datetime.now(timezone.utc)
        outputs = {
            name: detector.detect(
                frame,
                frame_id=frame_id,
                timestamp=observed_at,
            )
            for name, detector in self.detectors.items()
        }
        return {
            "mode": self.mode,
            "frame_id": frame_id,
            "timestamp": observed_at.isoformat(),
            "results": outputs,
            "comparison": {
                name: {
                    "model_load_ms": output["model_load_ms"],
                    "inference_ms": output["inference_ms"],
                    "detection_count": output["detection_count"],
                }
                for name, output in outputs.items()
            },
        }
