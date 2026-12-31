"""Mission lifecycle state and step-result tracking."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from threading import RLock
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from src.drone_agent.agent.mission_planner import MissionPlan


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class MissionStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class StepExecutionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step_index: int = Field(ge=0)
    tool_name: str
    status: StepStatus = StepStatus.PENDING
    result: Any | None = None
    error: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None


class MissionState(BaseModel):
    """Serializable snapshot of one mission's lifecycle."""

    model_config = ConfigDict(extra="forbid")

    mission_id: str = Field(default_factory=lambda: str(uuid4()))
    instruction: str
    plan: MissionPlan
    context: dict[str, Any] = Field(default_factory=dict)
    status: MissionStatus = MissionStatus.PENDING
    approval_granted: bool = False
    step_records: list[StepExecutionRecord] = Field(default_factory=list)
    error: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    finished_at: datetime | None = None


class MissionStateManager:
    """Thread-safe in-memory mission state store.

    This is process-local state for the first development iteration. It is not
    durable across restarts and must later be replaced or backed by a database.
    """

    _TERMINAL = {
        MissionStatus.COMPLETED,
        MissionStatus.FAILED,
        MissionStatus.CANCELLED,
    }

    def __init__(self) -> None:
        self._missions: dict[str, MissionState] = {}
        self._lock = RLock()

    def create(
        self,
        instruction: str,
        plan: MissionPlan,
        *,
        context: dict[str, Any] | None = None,
    ) -> MissionState:
        clean_instruction = instruction.strip()
        if not clean_instruction:
            raise ValueError("Mission instruction cannot be empty.")

        state = MissionState(
            instruction=clean_instruction,
            plan=plan,
            context=context or {},
            status=(
                MissionStatus.AWAITING_APPROVAL
                if plan.approval_required
                else MissionStatus.PENDING
            ),
            step_records=[
                StepExecutionRecord(
                    step_index=index,
                    tool_name=step.tool.value,
                )
                for index, step in enumerate(plan.steps)
            ],
        )
        with self._lock:
            self._missions[state.mission_id] = state
        return state.model_copy(deep=True)

    def get(self, mission_id: str) -> MissionState:
        with self._lock:
            state = self._missions.get(mission_id)
            if state is None:
                raise KeyError(f"Unknown mission: {mission_id}")
            return state.model_copy(deep=True)

    def list_missions(self) -> list[MissionState]:
        with self._lock:
            return [
                state.model_copy(deep=True)
                for state in self._missions.values()
            ]

    def grant_approval(self, mission_id: str) -> MissionState:
        with self._lock:
            state = self._require(mission_id)
            if state.status != MissionStatus.AWAITING_APPROVAL:
                raise ValueError("Mission is not awaiting approval.")
            state.approval_granted = True
            state.status = MissionStatus.PENDING
            state.updated_at = utc_now()
            return state.model_copy(deep=True)

    def start(self, mission_id: str) -> MissionState:
        with self._lock:
            state = self._require(mission_id)
            if state.status != MissionStatus.PENDING:
                raise ValueError(
                    f"Cannot start mission in status {state.status.value}."
                )
            state.status = MissionStatus.RUNNING
            state.updated_at = utc_now()
            return state.model_copy(deep=True)

    def start_step(self, mission_id: str, step_index: int) -> MissionState:
        with self._lock:
            state = self._require_running(mission_id)
            record = self._step(state, step_index)
            if record.status != StepStatus.PENDING:
                raise ValueError("Only pending steps can be started.")
            record.status = StepStatus.RUNNING
            record.started_at = utc_now()
            state.updated_at = utc_now()
            return state.model_copy(deep=True)

    def complete_step(
        self,
        mission_id: str,
        step_index: int,
        result: Any = None,
    ) -> MissionState:
        with self._lock:
            state = self._require_running(mission_id)
            record = self._step(state, step_index)
            if record.status != StepStatus.RUNNING:
                raise ValueError("Only running steps can be completed.")
            record.status = StepStatus.COMPLETED
            record.result = result
            record.finished_at = utc_now()
            state.updated_at = utc_now()
            return state.model_copy(deep=True)

    def fail_step(
        self,
        mission_id: str,
        step_index: int,
        error: str,
    ) -> MissionState:
        with self._lock:
            state = self._require_running(mission_id)
            record = self._step(state, step_index)
            if record.status != StepStatus.RUNNING:
                raise ValueError("Only running steps can be failed.")
            record.status = StepStatus.FAILED
            record.error = error
            record.finished_at = utc_now()
            state.status = MissionStatus.FAILED
            state.error = error
            state.finished_at = utc_now()
            state.updated_at = state.finished_at
            self._skip_pending_steps(state)
            return state.model_copy(deep=True)

    def complete(self, mission_id: str) -> MissionState:
        with self._lock:
            state = self._require_running(mission_id)
            if any(
                record.status != StepStatus.COMPLETED
                for record in state.step_records
            ):
                raise ValueError("All mission steps must complete first.")
            state.status = MissionStatus.COMPLETED
            state.finished_at = utc_now()
            state.updated_at = state.finished_at
            return state.model_copy(deep=True)

    def fail(self, mission_id: str, error: str) -> MissionState:
        with self._lock:
            state = self._require(mission_id)
            if state.status in self._TERMINAL:
                raise ValueError("Mission is already in a terminal state.")
            state.status = MissionStatus.FAILED
            state.error = error
            state.finished_at = utc_now()
            state.updated_at = state.finished_at
            self._skip_pending_steps(state)
            return state.model_copy(deep=True)

    def cancel(self, mission_id: str) -> MissionState:
        with self._lock:
            state = self._require(mission_id)
            if state.status in self._TERMINAL:
                raise ValueError("Mission is already in a terminal state.")
            state.status = MissionStatus.CANCELLED
            state.finished_at = utc_now()
            state.updated_at = state.finished_at
            self._skip_pending_steps(state)
            return state.model_copy(deep=True)

    def _require(self, mission_id: str) -> MissionState:
        state = self._missions.get(mission_id)
        if state is None:
            raise KeyError(f"Unknown mission: {mission_id}")
        return state

    def _require_running(self, mission_id: str) -> MissionState:
        state = self._require(mission_id)
        if state.status != MissionStatus.RUNNING:
            raise ValueError("Mission is not running.")
        return state

    @staticmethod
    def _step(state: MissionState, step_index: int) -> StepExecutionRecord:
        if not 0 <= step_index < len(state.step_records):
            raise IndexError(f"Invalid mission step index: {step_index}")
        return state.step_records[step_index]

    @staticmethod
    def _skip_pending_steps(state: MissionState) -> None:
        for record in state.step_records:
            if record.status == StepStatus.PENDING:
                record.status = StepStatus.SKIPPED
                record.finished_at = utc_now()
