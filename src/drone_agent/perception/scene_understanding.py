"""Gemini-based visual scene understanding for surveillance frames.

This module proposes candidate regions only. It does not activate restricted
zones or treat model-generated polygons as operator-confirmed geometry.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.drone_agent.config import Settings, get_settings


class PolygonPoint(BaseModel):
    """One normalized image-coordinate polygon vertex."""

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)


class SceneRegion(BaseModel):
    """A visually identified region in normalized frame coordinates."""

    model_config = ConfigDict(extra="forbid")

    label: str
    description: str
    polygon: list[PolygonPoint] = Field(
        min_length=3,
        description="Polygon vertices normalized to [0, 1] in image coordinates.",
    )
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
    relevant_regions: list[SceneRegion] = Field(default_factory=list)
    uncertainty_notes: list[str] = Field(default_factory=list)
    frame_width: int = Field(ge=1)
    frame_height: int = Field(ge=1)


SCENE_ANALYSIS_INSTRUCTIONS = """
You are a visual scene-understanding component for a surveillance analysis agent.

Inspect the supplied image and the operator's requested area. Describe only
what is visibly supported by the frame. Identify candidate regions that may
match the operator's description.

For each candidate region:
- Give a short label and visual description.
- Return polygon vertices as [x, y] integer pixel-coordinate pairs in the
  ORIGINAL supplied image dimensions stated below. Do not use a resized,
  rotated, landscape, or 1000-point coordinate system.
- Use image coordinates: origin at top-left, x increases right, y increases down.
- Keep every x between 0 and width-1 and every y between 0 and height-1.
- Include at least three distinct vertices.
- Estimate confidence from 0.0 to 1.0.

Do not invent hidden boundaries or claim that a region is legally restricted.
If the requested region cannot be identified confidently, return no candidate
polygon and explain what is uncertain. A single frame may not establish the
full boundary, especially with occlusion, perspective, or camera movement.

All polygons are suggestions for operator review. Never state or imply that
they are confirmed or active.
"""


class SceneUnderstandingError(RuntimeError):
    """Raised when visual scene analysis fails or returns invalid output."""


class SceneUnderstandingService:
    """Use Gemini vision to propose scene regions from a BGR or RGB frame."""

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
    ) -> SceneUnderstanding:
        """Analyze one frame and return normalized candidate polygons."""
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
        image_array = frame[:, :, :3]
        if color_order == "BGR":
            image_array = image_array[:, :, ::-1]
        image = Image.fromarray(np.ascontiguousarray(image_array))

        prompt = (
            f"{SCENE_ANALYSIS_INSTRUCTIONS}\n\n"
            f"Operator's requested area or objective: {request}\n"
            f"Image dimensions: width={width}, height={height}. "
            "Polygon coordinates MUST be pixel coordinates in this original frame. "
            "Return each vertex as a two-number array [x, y], not an object."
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
            # Gemini JSON mode may return the region array directly instead
            # of the complete object. Normalize that valid shape before validation.
            try:
                payload = json.loads(output_text)
            except json.JSONDecodeError as exc:
                raise SceneUnderstandingError(
                    f"Gemini returned invalid JSON: {exc}"
                ) from exc

            if isinstance(payload, list):
                payload = {
                    "scene_description": (
                        "Candidate regions identified from the supplied frame."
                    ),
                    "relevant_regions": payload,
                    "uncertainty_notes": [
                        "Gemini returned a region list rather than the full scene object."
                    ],
                    "frame_width": width,
                    "frame_height": height,
                }
            elif isinstance(payload, dict):
                # Accept Gemini's concise "regions" key as an alias for
                # the application's canonical "relevant_regions" field.
                if "relevant_regions" not in payload:
                    for alias in ("regions", "box_2d"):
                        if alias in payload:
                            payload["relevant_regions"] = payload.pop(alias)
                            break
                # Discard unrelated top-level model metadata; the application
                # validates only the fields in its own scene-understanding contract.
                allowed_keys = {
                    "scene_description", "relevant_regions",
                    "uncertainty_notes", "frame_width", "frame_height"
                }
                payload = {key: value for key, value in payload.items() if key in allowed_keys}
                payload.setdefault(
                    "scene_description",
                    "Scene regions identified from the supplied frame."
                )
                payload.setdefault("uncertainty_notes", [])
                payload.setdefault("frame_width", width)
                payload.setdefault("frame_height", height)
            else:
                raise SceneUnderstandingError(
                    "Gemini returned JSON in an unsupported shape; expected an object or region list."
                )

            # Gemini returns [x, y] pixel pairs. Convert them to normalized
            # PolygonPoint objects only after checking against the original frame.
            regions = payload.get("relevant_regions", []) if isinstance(payload, dict) else []
            for region in regions:
                polygon = region.get("polygon", [])
                normalized_polygon = []
                for point in polygon:
                    if not isinstance(point, (list, tuple)) or len(point) != 2:
                        raise SceneUnderstandingError(
                            "Gemini polygon vertices must be [x, y] pixel-coordinate pairs."
                        )
                    x, y = float(point[0]), float(point[1])
                    if not (0 <= x < width and 0 <= y < height):
                        raise SceneUnderstandingError(
                            f"Gemini returned polygon point ({x}, {y}) outside "
                            f"the original frame bounds ({width}x{height}). "
                            "The candidate polygon was rejected rather than rescaled."
                        )
                    normalized_polygon.append(
                        {"x": x / max(width - 1, 1), "y": y / max(height - 1, 1)}
                    )
                region["polygon"] = normalized_polygon

            result = SceneUnderstanding.model_validate(payload)
            if result.frame_width != width or result.frame_height != height:
                raise SceneUnderstandingError(
                    "Gemini returned frame dimensions that do not match the input."
                )
            return result
        except SceneUnderstandingError:
            raise
        except Exception as exc:
            raise SceneUnderstandingError(
                f"Scene understanding failed: {type(exc).__name__}: {exc}"
            ) from exc
