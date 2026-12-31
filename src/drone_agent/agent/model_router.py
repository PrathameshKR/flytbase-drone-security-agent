"""Task-based Gemini model routing and conservative request retry handling."""

from __future__ import annotations

import random
import threading
import time
from collections.abc import Callable
from typing import TypeVar

from src.drone_agent.config import Settings, get_settings

T = TypeVar("T")

# Conservative defaults. Adjust after checking the actual limits in AI Studio.
DEFAULT_RPM = {
    "primary": 12,
    "reasoning": 4,
}


class ModelRateLimiter:
    """Process-local rate limiter for each configured model."""

    def __init__(self, requests_per_minute: int) -> None:
        if requests_per_minute < 1:
            raise ValueError("requests_per_minute must be at least 1.")
        self._interval = 60.0 / requests_per_minute
        self._last_request = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            delay = self._interval - (now - self._last_request)
            if delay > 0:
                time.sleep(delay)
            self._last_request = time.monotonic()


class ModelRouter:
    """Choose a model by task and execute calls with bounded 429 retries.

    The router does not create a Gemini client; callers supply an operation.
    This keeps routing testable and avoids coupling it to a specific SDK API.
    """

    PRIMARY_TASKS = {
        "triage",
        "classification",
        "telemetry",
        "planning",
        "synthesis",
    }

    REASONING_TASKS = {"complex_reasoning", "investigation"}

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        primary_rpm: int = DEFAULT_RPM["primary"],
        reasoning_rpm: int = DEFAULT_RPM["reasoning"],
        max_retries: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 30.0,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative.")
        self.settings = settings or get_settings()
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self._limiters: dict[str, ModelRateLimiter] = {
            self.settings.gemini_model: ModelRateLimiter(primary_rpm)
        }
        if self.settings.gemini_reasoning_model:
            self._limiters[self.settings.gemini_reasoning_model] = (
                ModelRateLimiter(reasoning_rpm)
            )

    def select_model(self, task: str) -> str:
        """Return the configured model for a named task."""
        normalized = task.strip().lower()
        if normalized not in self.PRIMARY_TASKS | self.REASONING_TASKS:
            raise ValueError(f"Unsupported model task: {task!r}")

        if normalized in self.REASONING_TASKS:
            return (
                self.settings.gemini_reasoning_model
                or self.settings.gemini_model
            )
        return self.settings.gemini_model

    @staticmethod
    def _is_rate_limit_error(exc: Exception) -> bool:
        status = getattr(exc, "status_code", None)
        if status is None:
            status = getattr(exc, "code", None)
        return status == 429

    def execute(self, task: str, operation: Callable[[str], T]) -> T:
        """Run operation(model_name), retrying rate-limit errors only."""
        model = self.select_model(task)
        limiter = self._limiters[model]

        for attempt in range(self.max_retries + 1):
            limiter.wait()
            try:
                return operation(model)
            except Exception as exc:
                if not self._is_rate_limit_error(exc):
                    raise
                if attempt >= self.max_retries:
                    raise RuntimeError(
                        f"Gemini rate limit persisted after "
                        f"{self.max_retries} retries for model {model!r}."
                    ) from exc

                delay = min(self.max_delay, self.base_delay * (2**attempt))
                time.sleep(delay + random.uniform(0, delay * 0.25))

        raise RuntimeError("Model execution ended unexpectedly.")
