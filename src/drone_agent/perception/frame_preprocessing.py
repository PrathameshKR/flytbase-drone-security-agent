"""Canonical video-frame preprocessing shared by perception components.

Frames are resized with aspect ratio preserved and letterboxed to a fixed
square canvas. The returned image is the canonical frame that downstream
components should all consume.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class FrameTransform:
    """Geometry metadata describing the original-to-canonical mapping."""

    original_width: int
    original_height: int
    target_width: int
    target_height: int
    scale: float
    pad_left: int
    pad_top: int
    resized_width: int
    resized_height: int

    def to_dict(self) -> dict[str, int | float]:
        return {
            "original_width": self.original_width,
            "original_height": self.original_height,
            "target_width": self.target_width,
            "target_height": self.target_height,
            "scale": self.scale,
            "pad_left": self.pad_left,
            "pad_top": self.pad_top,
            "resized_width": self.resized_width,
            "resized_height": self.resized_height,
        }


@dataclass(frozen=True, slots=True)
class PreparedFrame:
    """Canonical BGR frame and its source geometry metadata."""

    image: np.ndarray
    transform: FrameTransform


class FramePreprocessor:
    """Letterbox frames onto a fixed-size canvas without distorting geometry."""

    def __init__(
        self,
        target_width: int = 640,
        target_height: int = 640,
        *,
        pad_value: int = 114,
    ) -> None:
        if target_width < 1 or target_height < 1:
            raise ValueError("Target frame dimensions must be positive.")
        if not 0 <= pad_value <= 255:
            raise ValueError("pad_value must be between 0 and 255.")
        self.target_width = target_width
        self.target_height = target_height
        self.pad_value = pad_value

    def prepare(self, frame: np.ndarray) -> PreparedFrame:
        """Return a fixed-size BGR frame using centered aspect-ratio letterboxing."""
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("frame must be a non-empty NumPy image.")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be a three-channel BGR image.")

        original_height, original_width = frame.shape[:2]
        scale = min(
            self.target_width / original_width,
            self.target_height / original_height,
        )
        resized_width = max(1, min(self.target_width, int(round(original_width * scale))))
        resized_height = max(1, min(self.target_height, int(round(original_height * scale))))

        interpolation = (
            cv2.INTER_AREA
            if scale < 1.0
            else cv2.INTER_LINEAR
        )
        resized = cv2.resize(
            frame,
            (resized_width, resized_height),
            interpolation=interpolation,
        )

        remaining_width = self.target_width - resized_width
        remaining_height = self.target_height - resized_height
        pad_left = remaining_width // 2
        pad_right = remaining_width - pad_left
        pad_top = remaining_height // 2
        pad_bottom = remaining_height - pad_top

        canonical = cv2.copyMakeBorder(
            resized,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_CONSTANT,
            value=(self.pad_value, self.pad_value, self.pad_value),
        )

        if canonical.shape[:2] != (self.target_height, self.target_width):
            raise RuntimeError(
                "Frame preprocessing produced an unexpected output shape: "
                f"{canonical.shape[:2]}."
            )

        transform = FrameTransform(
            original_width=original_width,
            original_height=original_height,
            target_width=self.target_width,
            target_height=self.target_height,
            scale=scale,
            pad_left=pad_left,
            pad_top=pad_top,
            resized_width=resized_width,
            resized_height=resized_height,
        )
        return PreparedFrame(image=canonical, transform=transform)
