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

    # Streamlit secrets are only available when Streamlit is installed and
    # configured. Keep this module importable in plain Python and in tests.
    try:
        import streamlit as st

        for name in names:
            value = st.secrets.get(name)
            if value is not None and str(value).strip():
                return str(value).strip()
    except Exception:
        # A missing local secrets.toml is normal; environment variables remain
        # the supported fallback for local development and automated tests.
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


@dataclass(frozen=True, slots=True)
class Settings:
    """Validated runtime settings.

    Consequential actions are governed by the safety layer, not by a
    user-configurable flag in this settings object.
    """

    gemini_api_key: str | None
    gemini_model: str
    max_agent_iterations: int

    @property
    def has_gemini_api_key(self) -> bool:
        return bool(self.gemini_api_key)

    def require_gemini_api_key(self) -> str:
        """Return the API key or raise an actionable configuration error."""
        if not self.gemini_api_key:
            raise RuntimeError(
                "Gemini API key is missing. Set GEMINI_API_KEY in your local "
                ".env file or in Streamlit Community Cloud app Secrets."
            )
        return self.gemini_api_key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings once per process.

    Local development reads .env. On Community Cloud, configure the same keys
    in App settings -> Secrets. Secrets must never be committed to Git.
    """
    load_dotenv(override=False)

    return Settings(
        gemini_api_key=_read_secret("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        gemini_model=_read_secret("GEMINI_MODEL", default="gemini-helium")
        or "gemini-helium",
        max_agent_iterations=_read_int(
            "MAX_AGENT_ITERATIONS",
            default=6,
            minimum=1,
            maximum=12,
        ),
    )
