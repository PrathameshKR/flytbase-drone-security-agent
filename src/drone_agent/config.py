"""Application configuration for local and Streamlit Community Cloud runs."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv


def _read_secret(*names: str, default: str | None = None) -> str | None:
    """Read a setting from environment variables, then Streamlit secrets."""
    for name in names:
        value = os.getenv(name)
        if value is not None and value.strip():
            return value.strip()

    try:
        import streamlit as st

        for name in names:
            value = st.secrets.get(name)
            if value is not None and str(value).strip():
                return str(value).strip()
    except Exception:
        # Local development without Streamlit secrets is expected.
        pass

    return default


def _read_int(name: str, *, default: int, minimum: int, maximum: int) -> int:
    raw_value = _read_secret(name, default=str(default))
    try:
        value = int(raw_value or default)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer.") from exc

    if not minimum <= value <= maximum:
        raise ValueError(
            f"{name} must be between {minimum} and {maximum}; got {value}."
        )
    return value


def _read_float(
    name: str, *, default: float, minimum: float, maximum: float
) -> float:
    raw_value = _read_secret(name, default=str(default))
    try:
        value = float(raw_value or default)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number.") from exc

    if not minimum <= value <= maximum:
        raise ValueError(
            f"{name} must be between {minimum} and {maximum}; got {value}."
        )
    return value


def _read_detector_mode() -> str:
    value = (_read_secret("DETECTOR_MODE", default="yolo_world") or "yolo_world").lower()
    allowed = {"yolo", "yolo_world", "compare"}
    if value not in allowed:
        raise ValueError(
            f"DETECTOR_MODE must be one of {sorted(allowed)}; got {value!r}."
        )
    return value


def _read_world_classes() -> tuple[str, ...]:
    raw_value = _read_secret(
        "YOLO_WORLD_CLASSES",
        default="person,car,bicycle,motorcycle,backpack",
    ) or ""
    classes = tuple(dict.fromkeys(
        item.strip() for item in raw_value.split(",") if item.strip()
    ))
    if not classes:
        raise ValueError("YOLO_WORLD_CLASSES must contain at least one class.")
    return classes


@dataclass(frozen=True, slots=True)
class Settings:
    """Validated runtime settings."""

    gemini_api_key: str | None
    gemini_model: str
    gemini_reasoning_model: str | None
    max_agent_iterations: int
    detector_mode: str
    yolo_model: str
    yolo_world_model: str
    yolo_world_classes: tuple[str, ...]
    image_size: int
    confidence_threshold: float

    @property
    def has_gemini_api_key(self) -> bool:
        return bool(self.gemini_api_key)

    def require_gemini_api_key(self) -> str:
        if not self.gemini_api_key:
            raise RuntimeError(
                "Gemini API key is missing. Set GEMINI_API_KEY in your local "
                ".env file or in Streamlit Community Cloud app Secrets."
            )
        return self.gemini_api_key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings once per process."""
    load_dotenv(override=False)

    return Settings(
        gemini_api_key=_read_secret("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        gemini_model=(
            _read_secret(
                "GEMINI_MODEL",
                default="gemini-3.5-flash-lite",
            )
            or "gemini-3.5-flash-lite"
        ),
        gemini_reasoning_model=_read_secret("GEMINI_REASONING_MODEL"),
        max_agent_iterations=_read_int(
            "MAX_AGENT_ITERATIONS",
            default=6,
            minimum=1,
            maximum=12,
        ),
        detector_mode=_read_detector_mode(),
        yolo_model=(
            _read_secret("YOLO_MODEL", default="yolo11n.pt") or "yolo11n.pt"
        ),
        yolo_world_model=(
            _read_secret(
                "YOLO_WORLD_MODEL",
                default="yolov8s-worldv2.pt",
            )
            or "yolov8s-worldv2.pt"
        ),
        yolo_world_classes=_read_world_classes(),
        image_size=_read_int(
            "IMAGE_SIZE",
            default=640,
            minimum=320,
            maximum=1536,
        ),
        confidence_threshold=_read_float(
            "CONFIDENCE_THRESHOLD",
            default=0.25,
            minimum=0.0,
            maximum=1.0,
        ),
    )
