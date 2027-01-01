"""Unit tests for scene-region validation against letterbox padding."""

import json
import unittest
from types import SimpleNamespace

import numpy as np

from src.drone_agent.perception.frame_preprocessing import FramePreprocessor
from src.drone_agent.perception.scene_understanding import (
    SceneUnderstandingError,
    SceneUnderstandingService,
)


class FakeModels:
    def __init__(self, payload):
        self.payload = payload

    def generate_content(self, **kwargs):
        return SimpleNamespace(text=json.dumps(self.payload))


class FakeClient:
    def __init__(self, payload):
        self.models = FakeModels(payload)


class SceneUnderstandingPaddingTests(unittest.TestCase):
    def setUp(self):
        source = np.zeros((1024, 576, 3), dtype=np.uint8)
        prepared = FramePreprocessor(640, 640).prepare(source)
        self.frame = prepared.image
        self.transform = prepared.transform
        self.settings = SimpleNamespace(gemini_model="test-model")

    @staticmethod
    def payload(polygon):
        return {
            "scene_description": "A test scene.",
            "regions": [
                {
                    "label": "parking_area",
                    "description": "Visible paved area.",
                    "polygon": polygon,
                    "confidence": 0.9,
                }
            ],
            "uncertainty_notes": [],
        }

    def test_accepts_polygon_inside_actual_image_content(self):
        payload = self.payload([[300, 200], [700, 200], [700, 800], [300, 800]])
        service = SceneUnderstandingService(
            settings=self.settings,
            client=FakeClient(payload),
        )

        result = service.analyze_frame(
            self.frame,
            operator_request="Identify the parking area.",
            frame_transform=self.transform,
        )

        self.assertEqual(len(result.regions), 1)
        self.assertAlmostEqual(result.regions[0].polygon[0].x, 0.3)
        self.assertAlmostEqual(result.regions[0].polygon[0].y, 0.2)

    def test_omits_polygon_vertex_in_left_letterbox_padding_without_failing_scene(self):
        payload = self.payload([[100, 200], [700, 200], [700, 800], [300, 800]])
        service = SceneUnderstandingService(
            settings=self.settings,
            client=FakeClient(payload),
        )

        result = service.analyze_frame(
            self.frame,
            operator_request="Identify the parking area.",
            frame_transform=self.transform,
        )

        self.assertEqual(result.regions, [])
        self.assertTrue(
            any("was omitted because vertex 0" in note for note in result.uncertainty_notes)
        )


if __name__ == "__main__":
    unittest.main()
