"""Coordinate mission planning, safety review, and registered tool execution.

Only explicitly registered analytical handlers can run. Safety is checked
before preparation and again immediately before each handler invocation.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.drone_agent.agent.mission_planner import MissionPlan, MissionPlanner
from src.drone_agent.agent.safety import (
    SafetyAssessment,
    SafetyDecision,
    SafetyPolicy,
)
from src.drone_agent.agent.state import MissionState, MissionStateManager, MissionStatus
from src.drone_agent.agent.tool_registry import PreparedToolCall, ToolRegistry
from src.drone_agent.agent.tools.telemetry import register_telemetry_tool
from src.drone_agent.agent.tools.behavior import register_behaviour_tool
from src.drone_agent.agent.tools.analytics import register_object_analytics_tool


class MissionOrchestrationError(RuntimeError):
    """Raised when a mission cannot safely move to its next stage."""


@dataclass(frozen=True, slots=True)
class MissionSubmission:
    """Result of translating an instruction into a stored mission."""

    state: MissionState
    plan: MissionPlan
    safety: SafetyAssessment


@dataclass(frozen=True, slots=True)
class MissionPreparation:
    """Validated tool calls; no handler has been invoked."""

    state: MissionState
    calls: tuple[PreparedToolCall, ...]
    safety_checks: tuple[SafetyAssessment, ...]


@dataclass(frozen=True, slots=True)
class MissionExecution:
    """Outcome of an executed analytical mission."""

    state: MissionState
    results: tuple[dict, ...]


class MissionOrchestrator:
    """Coordinate planning, validation, and guarded analytical tool execution."""

    def __init__(
        self,
        *,
        planner: MissionPlanner | None = None,
        registry: ToolRegistry | None = None,
        state_manager: MissionStateManager | None = None,
        safety_policy: SafetyPolicy | None = None,
    ) -> None:
        self.planner = planner or MissionPlanner()
        if registry is None:
            self.registry = ToolRegistry()
            register_telemetry_tool(self.registry)
            register_behaviour_tool(self.registry)
            register_object_analytics_tool(self.registry)
        else:
            self.registry = registry
        self.state_manager = state_manager or MissionStateManager()
        self.safety_policy = safety_policy or SafetyPolicy()

    def available_tools(self) -> list[dict[str, str]]:
        """Return the explicitly registered tools available to this agent."""
        return self.registry.available_tools()

    def submit(
        self,
        instruction: str,
        *,
        context: dict | None = None,
    ) -> MissionSubmission:
        """Plan, safety-assess, and store an instruction without running tools."""
        planning_context = dict(context or {})
        planning_context["available_tools"] = self.registry.available_tools()
        plan = self.planner.plan(instruction, context=planning_context)

        # Restricted-zone analysis is only executable when the application
        # supplies a polygon that has been explicitly confirmed by the operator.
        zone_dependent = any(
            step.tool.value == "analyze_security_events" for step in plan.steps
        )
        zones = planning_context.get("restricted_zones")
        zones_confirmed = planning_context.get("restricted_zones_confirmed") is True
        if zone_dependent and not (isinstance(zones, list) and zones and zones_confirmed):
            question = (
                "The parking/restricted area boundary has not been configured "
                "and confirmed. Please provide the video so the area can be "
                "outlined, or supply a restricted-zone polygon and explicitly "
                "confirm it before monitoring can run."
            )
            questions = list(plan.clarifying_questions)
            if question not in questions:
                questions.append(question)
            plan = plan.model_copy(update={
                "steps": [],
                "clarifying_questions": questions,
                "assumptions": [
                    assumption for assumption in plan.assumptions
                    if "defined as a restricted zone polygon" not in assumption
                ],
            })

        assessment = self.safety_policy.assess_plan(plan)

        if assessment.decision == SafetyDecision.DENY:
            raise MissionOrchestrationError(assessment.reason)

        # The state manager uses this flag to place the mission behind the
        # approval gate. Preserve a safety-layer requirement even if the model
        # did not set the flag itself.
        if assessment.decision == SafetyDecision.REQUIRE_APPROVAL:
            plan = plan.model_copy(update={"approval_required": True})

        state = self.state_manager.create(instruction, plan, context=context)
        return MissionSubmission(
            state=state,
            plan=plan,
            safety=assessment,
        )

    def prepare(self, mission_id: str) -> MissionPreparation:
        """Validate registered tools and safety checks; never invoke handlers."""
        state = self.state_manager.get(mission_id)

        if state.status == MissionStatus.AWAITING_APPROVAL:
            raise MissionOrchestrationError(
                "Mission is awaiting explicit operator approval."
            )
        if state.status != MissionStatus.PENDING:
            raise MissionOrchestrationError(
                f"Mission must be pending before preparation; "
                f"current status is {state.status.value}."
            )

        if state.plan.clarifying_questions:
            raise MissionOrchestrationError(
                "Mission requires operator clarification before execution: "
                + " ".join(state.plan.clarifying_questions)
            )
        if not state.plan.steps:
            raise MissionOrchestrationError(
                "Mission has no executable steps."
            )

        try:
            prepared_steps = []
            for step in state.plan.steps:
                parameters = dict(step.parameters)
                if step.tool.value == "inspect_telemetry":
                    telemetry = state.context.get("telemetry")
                    if not isinstance(telemetry, dict) or not telemetry:
                        raise MissionOrchestrationError(
                            "Telemetry inspection requires a non-empty "
                            "telemetry dictionary in mission context."
                        )
                    # Sensor/context values are authoritative. Ignore model-made
                    # check flags and never let the model replace supplied data.
                    parameters.pop("check_battery", None)
                    parameters.pop("check_altitude", None)
                    parameters.pop("check_speed", None)
                    parameters["telemetry"] = telemetry
                    for key in ("low_battery_threshold", "max_altitude_m", "max_speed_mps"):
                        if key in state.context:
                            parameters[key] = state.context[key]
                elif step.tool.value == "summarize_object_activity":
                    detections = state.context.get("detections")
                    if not isinstance(detections, list) or not detections:
                        raise MissionOrchestrationError(
                            "Object analytics requires detection records in mission context."
                        )
                    parameters["detections"] = detections
                    if "min_confidence" in state.context:
                        parameters["min_confidence"] = state.context["min_confidence"]
                elif step.tool.value == "analyze_security_events":
                    observations = state.context.get("observations")
                    if not isinstance(observations, list) or not observations:
                        raise MissionOrchestrationError(
                            "Security-event analysis requires tracked object "
                            "observations in mission context."
                        )
                    parameters["observations"] = observations
                    parameters["restricted_zones"] = state.context.get(
                        "restricted_zones", []
                    )
                    for key in (
                        "loitering_threshold_seconds",
                        "max_observation_gap_seconds",
                        "min_confidence",
                    ):
                        if key in state.context:
                            parameters[key] = state.context[key]
                prepared_steps.append(step.model_copy(update={"parameters": parameters}))

            calls = self.registry.prepare_plan(prepared_steps)
        except Exception as exc:
            raise MissionOrchestrationError(
                f"Mission tool validation failed: {exc}"
            ) from exc

        assessments = tuple(
            self.safety_policy.assess_tool(call, state) for call in calls
        )
        for assessment in assessments:
            if assessment.decision == SafetyDecision.DENY:
                raise MissionOrchestrationError(assessment.reason)
            if assessment.decision == SafetyDecision.REQUIRE_APPROVAL:
                raise MissionOrchestrationError(assessment.reason)

        return MissionPreparation(
            state=state,
            calls=tuple(calls),
            safety_checks=assessments,
        )

    def execute(self, mission_id: str) -> MissionExecution:
        """Execute a prepared mission's registered handlers in dependency order."""
        preparation = self.prepare(mission_id)
        state = self.state_manager.start(mission_id)
        results: list[dict] = []

        for index, (step, call) in enumerate(
            zip(state.plan.steps, preparation.calls)
        ):
            current = self.state_manager.get(mission_id)
            completed_indices = {
                record.step_index
                for record in current.step_records
                if record.status.value == "completed"
            }
            missing_dependencies = [
                dependency
                for dependency in step.depends_on
                if dependency not in completed_indices
            ]
            if missing_dependencies:
                message = (
                    f"Step {index} prerequisites are incomplete: "
                    f"{missing_dependencies}"
                )
                self.state_manager.fail(mission_id, message)
                raise MissionOrchestrationError(message)

            self.state_manager.start_step(mission_id, index)
            current = self.state_manager.get(mission_id)
            assessment = self.safety_policy.assess_tool(call, current)

            if assessment.decision != SafetyDecision.ALLOW:
                self.state_manager.fail_step(
                    mission_id, index, assessment.reason
                )
                raise MissionOrchestrationError(
                    f"Execution blocked by safety policy: {assessment.reason}"
                )

            try:
                result = call.handler(**call.arguments)
            except Exception as exc:
                self.state_manager.fail_step(
                    mission_id, index, f"{type(exc).__name__}: {exc}"
                )
                raise MissionOrchestrationError(
                    f"Tool {call.name.value} failed: {exc}"
                ) from exc

            self.state_manager.complete_step(mission_id, index, result)
            results.append({
                "step_index": index,
                "tool": call.name.value,
                "result": result,
            })

        final_state = self.state_manager.complete(mission_id)
        return MissionExecution(state=final_state, results=tuple(results))
