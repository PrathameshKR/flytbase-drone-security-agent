"""Gemini-based visual scene understanding for surveillance frames.

Gemini proposes semantic scene regions in canonical-frame normalized
coordinates. Letterbox padding is excluded when transform metadata is supplied.
Regions remain unconfirmed until an operator explicitly approves them.
"""

from __future__ import annotations

import json
from typing import Any, Literal

import numpy as np
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.drone_agent.config import Settings, get_settings
from src.drone_agent.perception.frame_preprocessing import FrameTransform


RegionLabel = Literal[
    "parking_area",
    "road",
    "building",
    "entrance",
    "exit",
    "footpath",
    "open_ground",
    "restricted_area_candidate",
    "unknown",
]


class PolygonPoint(BaseModel):
    """One normalized image-coordinate polygon vertex."""

    model_config = ConfigDict(extra="forbid")

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)


class SceneRegion(BaseModel):
    """A semantically labelled region in normalized frame coordinates."""

    model_config = ConfigDict(extra="forbid")

    label: RegionLabel
    description: str
    polygon: list[PolygonPoint] = Field(min_length=3)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("polygon")
    @classmethod
    def validate_polygon(cls, polygon: list[PolygonPoint]) -> list[PolygonPoint]:
        if len({(point.x, point.y) for point in polygon}) < 3:
            raise ValueError("A region polygon needs at least three distinct vertices.")
        return polygon


class SceneUnderstanding(BaseModel):
    """Structured visual interpretation of one surveillance frame."""

    model_config = ConfigDict(extra="forbid")

    scene_description: str
    regions: list[SceneRegion] = Field(default_factory=list)
    uncertainty_notes: list[str] = Field(default_factory=list)
    frame_width: int = Field(ge=1)
    frame_height: int = Field(ge=1)


SCENE_ANALYSIS_INSTRUCTIONS = """
You are the visual scene-understanding component of a drone security
surveillance analysis system. Analyze the supplied image and the operator's
request. Report only information supported by visible evidence.

APPROVED REGION LABELS (use exactly one per region):
- parking_area
- road
- building
- entrance
- exit
- footpath
- open_ground
- restricted_area_candidate
- unknown

TASK:
1. Write a concise description of the visible scene.
2. Identify visible spatial regions relevant to the operator's request.
3. Assign each region exactly one approved label.
4. Describe the visible evidence for each region.
5. Estimate a polygon around each region.
6. Record ambiguities, occlusions, perspective limitations, and uncertain
   boundaries in uncertainty_notes.

OUTPUT CONTRACT:
Return ONLY one valid JSON object. Do not return Markdown, code fences,
commentary, or text before or after the JSON. Use exactly these top-level
keys: scene_description, regions, uncertainty_notes.

Each item in regions MUST contain exactly these keys:
label, description, polygon, confidence.

The polygon MUST be an array of at least three distinct [x, y] integer pairs.
Use a normalized coordinate scale from 0 to 1000 for BOTH axes:
(0, 0) is the top-left corner and (1000, 1000) is the bottom-right corner.
x increases to the right and y increases downward. Every coordinate must be
between 0 and 1000 inclusive. Never return pixel coordinates, original-frame
coordinates, bounding boxes, or [y_min, x_min, y_max, x_max] arrays.
Before returning JSON, verify every vertex is within the 0–1000 range.
If a boundary cannot be estimated reliably, omit that region and explain why
in uncertainty_notes.

confidence must be a number between 0.0 and 1.0.
uncertainty_notes must be an array of strings. If there are no relevant
regions, return an empty regions array and explain why in uncertainty_notes.

SAFETY AND EVIDENCE:
- Never invent a boundary that cannot be visually supported.
- Do not infer that an area is legally or operationally restricted merely
  because it looks private or enclosed.
- Use restricted_area_candidate only when the operator explicitly asks to
  identify a possible restricted area and visible evidence supports it.
- A single frame may not establish a complete boundary, especially with
  occlusion, perspective, or camera movement.
- All returned regions are suggestions for operator review, never confirmed
  or active security zones.
"""


class SceneUnderstandingError(RuntimeError):
    """Raised when visual scene analysis fails or returns invalid output."""


class SceneUnderstandingService:
    """Use Gemini vision to propose labelled regions from a BGR or RGB frame."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = genai.Client(
                api_key=self.settings.require_gemini_api_key()
            )
        return self._client

    def analyze_frame(
        self,
        frame: np.ndarray,
        *,
        operator_request: str,
        color_order: str = "BGR",
        frame_transform: FrameTransform | None = None,
    ) -> SceneUnderstanding:
        """Analyze one frame and return validated, normalized candidate regions."""
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("frame must be a non-empty NumPy image.")
        if frame.ndim != 3 or frame.shape[2] not in (3, 4):
            raise ValueError("frame must have three or four color channels.")

        request = operator_request.strip()
        if not request:
            raise ValueError("operator_request cannot be empty.")
        if color_order not in {"BGR", "RGB"}:
            raise ValueError("color_order must be 'BGR' or 'RGB'.")

        height, width = frame.shape[:2]
        if frame_transform is None:
            content_left, content_top = 0.0, 0.0
            content_right, content_bottom = 1000.0, 1000.0
        else:
            if (frame_transform.target_width, frame_transform.target_height) != (width, height):
                raise ValueError(
                    "frame_transform target dimensions must match the supplied frame."
                )
            content_left = frame_transform.pad_left / width * 1000.0
            content_top = frame_transform.pad_top / height * 1000.0
            content_right = (
                frame_transform.pad_left + frame_transform.resized_width
            ) / width * 1000.0
            content_bottom = (
                frame_transform.pad_top + frame_transform.resized_height
            ) / height * 1000.0

        image_array = frame[:, :, :3]
        if color_order == "BGR":
            image_array = image_array[:, :, ::-1]
        image = Image.fromarray(np.ascontiguousarray(image_array))

        prompt = (
            f"{SCENE_ANALYSIS_INSTRUCTIONS}\\n\\n"
            f"OPERATOR REQUEST: {request}\\n"
            f"CANONICAL FRAME DIMENSIONS: width={width}, height={height}.\\n"
            "Return polygon vertices on the required normalized 0–1000 scale.\\n"
            f"VALID IMAGE CONTENT BOUNDS (normalized 0–1000): x={content_left:.2f} "
            f"to {content_right:.2f}, y={content_top:.2f} to {content_bottom:.2f}.\\n"
            "The area outside these bounds is artificial letterbox padding, not "
            "part of the scene. Do not describe it or include it in any polygon. "
            "Keep every polygon vertex within the valid image content bounds."
        )

        try:
            response = self._get_client().models.generate_content(
                model=self.settings.gemini_model,
                contents=[prompt, image],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                ),
            )
            output_text = getattr(response, "text", None)
            if not output_text:
                raise SceneUnderstandingError(
                    "Gemini returned an empty scene analysis."
                )

            try:
                payload = json.loads(output_text)
            except json.JSONDecodeError as exc:
                raise SceneUnderstandingError(
                    f"Gemini returned invalid JSON: {exc}"
                ) from exc

            if not isinstance(payload, dict):
                raise SceneUnderstandingError(
                    "Gemini output must be one JSON object matching the scene contract."
                )

            required_keys = {"scene_description", "regions", "uncertainty_notes"}
            if set(payload) != required_keys:
                missing = sorted(required_keys - set(payload))
                unexpected = sorted(set(payload) - required_keys)
                raise SceneUnderstandingError(
                    f"Gemini output keys do not match the contract. "
                    f"Missing: {missing}; unexpected: {unexpected}."
                )

            if not isinstance(payload["regions"], list):
                raise SceneUnderstandingError("Gemini 'regions' must be a JSON array.")

            normalized_regions = []
            for index, region in enumerate(payload["regions"]):
                if not isinstance(region, dict):
                    raise SceneUnderstandingError(
                        f"Region {index} must be a JSON object."
                    )
                expected_region_keys = {"label", "description", "polygon", "confidence"}
                if set(region) != expected_region_keys:
                    raise SceneUnderstandingError(
                        f"Region {index} must contain exactly "
                        f"{sorted(expected_region_keys)}."
                    )

                polygon = region["polygon"]
                if not isinstance(polygon, list) or len(polygon) < 3:
                    raise SceneUnderstandingError(
                        f"Region {index} polygon must contain at least three vertices."
                    )

                normalized_polygon = []
                invalid_padding_vertex = None
                for point_index, point in enumerate(polygon):
                    if not isinstance(point, list) or len(point) != 2:
                        raise SceneUnderstandingError(
                            f"Region {index}, vertex {point_index} must be [x, y]."
                        )
                    x, y = point
                    if (
                        isinstance(x, bool) or isinstance(y, bool)
                        or not isinstance(x, (int, float))
                        or not isinstance(y, (int, float))
                    ):
                        raise SceneUnderstandingError(
                            f"Region {index}, vertex {point_index} coordinates "
                            "must be numeric."
                        )
                    if not (0 <= x <= 1000 and 0 <= y <= 1000):
                        raise SceneUnderstandingError(
                            f"Region {index} returned point ({x}, {y}) outside "
                            "the required normalized 0–1000 coordinate range."
                        )
                    if not (
                        content_left <= x <= content_right
                        and content_top <= y <= content_bottom
                    ):
                        invalid_padding_vertex = (point_index, x, y)
                        break
                    normalized_polygon.append(
                        {
                            "x": float(x) / 1000.0,
                            "y": float(y) / 1000.0,
                        }
                    )

                if invalid_padding_vertex is not None:
                    point_index, x, y = invalid_padding_vertex
                    payload["uncertainty_notes"].append(
                        f"Region {index} was omitted because vertex {point_index} "
                        f"({x}, {y}) falls in letterbox padding, outside the "
                        "valid image content."
                    )
                    continue

                normalized_regions.append(
                    {
                        "label": region["label"],
                        "description": region["description"],
                        "polygon": normalized_polygon,
                        "confidence": region["confidence"],
                    }
                )

            result = SceneUnderstanding.model_validate(
                {
                    "scene_description": payload["scene_description"],
                    "regions": normalized_regions,
                    "uncertainty_notes": payload["uncertainty_notes"],
                    "frame_width": width,
                    "frame_height": height,
                }
            )
            return result
        except SceneUnderstandingError:
            raise
        except Exception as exc:
            raise SceneUnderstandingError(
                f"Scene understanding failed: {type(exc).__name__}: {exc}"
            ) from exc
