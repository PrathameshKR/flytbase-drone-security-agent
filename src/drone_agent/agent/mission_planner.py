"""Convert operator instructions into validated surveillance mission plans."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from google import genai
from pydantic import BaseModel, ConfigDict, Field

from src.drone_agent.agent.model_router import ModelRouter
from src.drone_agent.config import Settings, get_settings


class MissionIntent(str, Enum):
    DETECT = "detect"
    TRACK = "track"
    MONITOR = "monitor"
    SEARCH_HISTORY = "search_history"
    INVESTIGATE = "investigate"
    SUMMARIZE = "summarize"


class MissionTool(str, Enum):
    ANALYZE_VIDEO = "analyze_video"
    DETECT_OBJECTS = "detect_objects"
    TRACK_OBJECTS = "track_objects"
    INSPECT_TELEMETRY = "inspect_telemetry"
    ANALYZE_SECURITY_EVENTS = "analyze_security_events"
    CHECK_RESTRICTED_ZONES = "check_restricted_zones"
    SEARCH_EVENT_HISTORY = "search_event_history"
    SUMMARIZE_EVIDENCE = "summarize_evidence"
    SUMMARIZE_OBJECT_ACTIVITY = "summarize_object_activity"


class MissionStep(BaseModel):
    """One proposed analytical operation; it does not execute the operation."""

    model_config = ConfigDict(extra="forbid")

    tool: MissionTool
    purpose: str = Field(description="Why this operation is needed.")
    parameters: dict[str, Any] = Field(
        default_factory=dict,
        description="Arguments for the named analytical tool.",
    )
    depends_on: list[int] = Field(
        default_factory=list,
        description="Zero-based indices of prerequisite steps.",
    )


class AlertCondition(BaseModel):
    """A proposed in-application alert condition."""

    model_config = ConfigDict(extra="forbid")

    condition: str
    severity: Literal["info", "low", "medium", "high", "critical"] = "medium"
    evidence_required: str = ""


class MissionPlan(BaseModel):
    """Validated, inspectable plan produced from an operator instruction."""

    model_config = ConfigDict(extra="forbid")

    goal: str
    intent: MissionIntent
    target_objects: list[str] = Field(default_factory=list)
    target_attributes: list[str] = Field(default_factory=list)
    time_window: str | None = None
    steps: list[MissionStep] = Field(default_factory=list, max_length=10)
    alert_conditions: list[AlertCondition] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    clarifying_questions: list[str] = Field(default_factory=list)
    approval_required: bool = Field(
        default=False,
        description=(
            "True when the requested workflow includes an external or "
            "consequential action requiring explicit operator authorization."
        ),
    )


SYSTEM_INSTRUCTIONS = """
You are the mission-planning component of a drone security analysis agent.

Convert the operator's natural-language request into a concise, executable
SURVEILLANCE ANALYSIS PLAN. You only propose analytical steps; you do not
execute tools, control a drone, change flight paths, contact people, or
dispatch external notifications.

Rules:
- Use only the available MissionTool values in the response schema.
- More importantly, use only tool names listed in available_context.available_tools. If the required capability is not registered, do not invent a tool call; explain the limitation in clarifying_questions.
- Identify target objects, relevant attributes, time constraints, and useful
  telemetry or restricted-zone checks when relevant.
- Order steps logically and use depends_on only for real prerequisites.
- Put only tool configuration in step parameters. Do not invent runtime sensor values or add check_* flags; the application injects trusted telemetry/context at preparation time.
- Do not invent detections, telemetry, locations, timestamps, or past events.
- If an essential detail is missing or the request has multiple materially
  different interpretations, ask a concise, context-specific question in
  clarifying_questions. In that case return an empty steps list: do not guess,
  create a provisional execution step, or execute anything.
- If clarification is not required, return an empty clarifying_questions list
  and provide the smallest useful executable plan.
- Put uncertain but non-blocking interpretations in assumptions.
- Create alert_conditions only when the operator requests monitoring or alerts,
  or when they are clearly necessary to the stated goal.
- Set approval_required when the request implies an external or consequential
  action. This flag is informational; a separate safety layer must enforce
  authorization. Never treat this plan as authorization.
- Prefer the smallest useful plan. Do not add computer-vision steps unrelated
  to the operator's goal.
"""


class MissionPlanner:
    """Generate a schema-validated mission plan with the configured Gemini model."""

    def __init__(
        self,
        settings: Settings | None = None,
        router: ModelRouter | None = None,
        client: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.router = router or ModelRouter(self.settings)
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = genai.Client(
                api_key=self.settings.require_gemini_api_key()
            )
        return self._client

    def plan(
        self,
        instruction: str,
        *,
        context: dict[str, Any] | None = None,
    ) -> MissionPlan:
        """Return a validated plan; never execute the plan's proposed tools."""
        clean_instruction = instruction.strip()
        if not clean_instruction:
            raise ValueError("Mission instruction cannot be empty.")

        request: dict[str, Any] = {"operator_instruction": clean_instruction}
        if context:
            request["available_context"] = context

        prompt = (
            f"{SYSTEM_INSTRUCTIONS}\n\n"
            f"Operator request and available context:\n{request}"
        )
        client = self._get_client()

        interaction = self.router.execute(
            "planning",
            lambda model: client.interactions.create(
                model=model,
                input=prompt,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": MissionPlan.model_json_schema(),
                },
            ),
        )

        output_text = getattr(interaction, "output_text", None)
        if not output_text:
            raise RuntimeError("Gemini returned an empty mission plan.")
        return MissionPlan.model_validate_json(output_text)
