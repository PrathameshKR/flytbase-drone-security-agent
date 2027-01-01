"""Unit tests for the unified frame-level perception pipeline."""

import unittest
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np

from src.drone_agent.perception.pipeline import PerceptionPipeline


class FakeTrackingSession:
    def __init__(self):
        self.calls = []

    def track_frame(self, frame, *, frame_id, timestamp):
        self.calls.append((frame.copy(), frame_id, timestamp))
        return {
            "detector": "yolo",
            "detection_count": 1,
            "detections": [
                {
                    "category": "person",
                    "confidence": 0.95,
                    "bbox_xyxy": [10.0, 20.0, 30.0, 40.0],
                    "bbox_normalized": [0.015625, 0.03125, 0.046875, 0.0625],
                    "track_id": "7",
                }
            ],
            "inference_ms": 12.5,
            "model_load_ms": 0.0,
            "tracking": {
                "enabled": True,
                "tracker": "bytetrack.yaml",
                "tracked_detection_count": 1,
            },
        }


class FakeSceneService:
    def __init__(self):
        self.calls = []

    def analyze_frame(
        self,
        frame,
        *,
        operator_request,
        color_order,
        frame_transform,
    ):
        self.calls.append({
            "frame": frame.copy(),
            "operator_request": operator_request,
            "color_order": color_order,
            "frame_transform": frame_transform,
        })
        return SimpleNamespace(model_dump=lambda mode="json": {
            "scene_description": "A test scene.",
            "regions": [],
            "uncertainty_notes": [],
            "frame_width": frame.shape[1],
            "frame_height": frame.shape[0],
        })


class PerceptionPipelineTests(unittest.TestCase):
    def setUp(self):
        self.settings = SimpleNamespace(
            image_size=640,
            yolo_model="test-yolo.pt",
            confidence_threshold=0.25,
        )
        self.tracker = FakeTrackingSession()
        self.scene = FakeSceneService()
        self.pipeline = PerceptionPipeline(
            settings=self.settings,
            tracking_session=self.tracker,
            scene_service=self.scene,
        )
        self.frame = np.zeros((480, 854, 3), dtype=np.uint8)
        self.timestamp = datetime(2027, 1, 1, 12, 0, tzinfo=timezone.utc)

    def test_processes_canonical_frame_and_returns_unified_record(self):
        result = self.pipeline.process_frame(
            self.frame,
            frame_id="sample_000001",
            timestamp=self.timestamp,
        )

        self.assertEqual(result["frame_id"], "sample_000001")
        self.assertEqual(result["timestamp"], self.timestamp.isoformat())
        self.assertEqual((result["frame_width"], result["frame_height"]), (640, 640))
        self.assertEqual(result["object_perception"]["detection_count"], 1)
        self.assertEqual(
            result["object_perception"]["detections"][0]["track_id"], "7"
        )
        self.assertEqual(result["scene_understanding"]["status"], "not_requested")
        self.assertEqual(len(self.tracker.calls), 1)
        self.assertEqual(self.tracker.calls[0][0].shape, (640, 640, 3))
        self.assertEqual(self.scene.calls, [])

    def test_runs_scene_understanding_only_when_requested(self):
        result = self.pipeline.process_frame(
            self.frame,
            frame_id="sample_000002",
            timestamp=self.timestamp,
            operator_request="Identify the parking area.",
            analyze_scene=True,
        )

        self.assertEqual(result["scene_understanding"]["status"], "completed")
        self.assertTrue(
            result["scene_understanding"]["regions_require_operator_confirmation"]
        )
        self.assertEqual(len(self.scene.calls), 1)
        scene_call = self.scene.calls[0]
        self.assertEqual(scene_call["operator_request"], "Identify the parking area.")
        self.assertEqual(scene_call["color_order"], "BGR")
        self.assertEqual(scene_call["frame"].shape, (640, 640, 3))
        self.assertEqual(
            scene_call["frame_transform"].target_width,
            640,
        )

    def test_requires_operator_request_when_scene_analysis_is_enabled(self):
        with self.assertRaisesRegex(ValueError, "operator_request is required"):
            self.pipeline.process_frame(
                self.frame,
                frame_id="sample_000003",
                analyze_scene=True,
            )

        self.assertEqual(self.tracker.calls, [])
        self.assertEqual(self.scene.calls, [])

    def test_rejects_invalid_source_frame(self):
        with self.assertRaisesRegex(ValueError, "three-channel BGR image"):
            self.pipeline.process_frame(
                np.zeros((480, 854), dtype=np.uint8),
                frame_id="sample_000004",
            )


if __name__ == "__main__":
    unittest.main()
