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


class SceneRegion(BaseModel):
    """A visually identified region in normalized frame coordinates."""

    model_config = ConfigDict(extra="forbid")

    label: str
    description: str
    polygon: list[tuple[float, float]] = Field(
        min_length=3,
        description="Polygon vertices normalized to [0, 1] in image coordinates.",
    )
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("polygon")
    @classmethod
    def validate_polygon(
        cls, polygon: list[tuple[float, float]]
    ) -> list[tuple[float, float]]:
        if len(polygon) < 3:
            raise ValueError("A region polygon needs at least three vertices.")
        for x, y in polygon:
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError("Polygon coordinates must be normalized to [0, 1].")
        if len(set(polygon)) < 3:
            raise ValueError("A region polygon needs at least three distinct vertices.")
        return polygon


class SceneUnderstanding(BaseModel):
    """Structured visual interpretation of one surveillance frame."""

    model_config = ConfigDict(extra="forbid")

    scene_description: str
    relevant_regions: list[SceneRegion] = Field(default_factory=list)
    uncertainty_notes: list[str] = Field(default_factory=list)
    frame_width: int = Field(gt=0)
    frame_height: int = Field(gt=0)


SCENE_ANALYSIS_INSTRUCTIONS = """
You are a visual scene-understanding component for a surveillance analysis agent.

Inspect the supplied image and the operator's requested area. Describe only
what is visibly supported by the frame. Identify candidate regions that may
match the operator's description.

For each candidate region:
- Give a short label and visual description.
- Return a polygon around the visible region using normalized image
  coordinates (x and y each from 0.0 to 1.0).
- Use image coordinates: origin at top-left, x increases right, y increases down.
- Include at least three distinct vertices and keep the polygon inside the frame.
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
            "Return polygons in normalized coordinates."
        )

        try:
            response = self._get_client().models.generate_content(
                model=self.settings.gemini_model,
                contents=[prompt, image],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=SceneUnderstanding,
                ),
            )
            output_text = getattr(response, "text", None)
            if not output_text:
                raise SceneUnderstandingError(
                    "Gemini returned an empty scene analysis."
                )
            result = SceneUnderstanding.model_validate_json(output_text)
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
