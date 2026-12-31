"""Safety checks for mission plans and consequential tool execution."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from src.drone_agent.agent.mission_planner import MissionPlan, MissionTool
from src.drone_agent.agent.state import MissionState, MissionStatus
from src.drone_agent.agent.tool_registry import PreparedToolCall


class SafetyDecision(str, Enum):
    ALLOW = "allow"
    REQUIRE_APPROVAL = "require_approval"
    DENY = "deny"


@dataclass(frozen=True, slots=True)
class SafetyAssessment:
    decision: SafetyDecision
    reason: str


class SafetyPolicy:
    """Fail-closed policy for consequential operations.

    This initial agent only supports analytical surveillance tools. Real drone
    control, external notifications, dispatch, and other consequential actions
    are not registered as executable tools. If introduced later, they must be
    marked consequential and pass explicit approval checks.
    """

    # These tools must never be treated as ordinary analysis operations.
    ALWAYS_CONSEQUENTIAL = {
        "control_drone",
        "change_flight_path",
        "dispatch_response",
        "contact_authorities",
        "send_external_notification",
        "delete_evidence",
    }

    def assess_plan(self, plan: MissionPlan) -> SafetyAssessment:
        requested_consequential = plan.approval_required or any(
            step.tool.value in self.ALWAYS_CONSEQUENTIAL
            for step in plan.steps
        )
        if requested_consequential:
            return SafetyAssessment(
                decision=SafetyDecision.REQUIRE_APPROVAL,
                reason=(
                    "The plan includes or implies a consequential action. "
                    "Explicit operator authorization is required."
                ),
            )

        return SafetyAssessment(
            decision=SafetyDecision.ALLOW,
            reason="The plan contains analytical operations only.",
        )

    def assess_tool(
        self,
        tool_call: PreparedToolCall,
        mission: MissionState,
    ) -> SafetyAssessment:
        if tool_call.name.value in self.ALWAYS_CONSEQUENTIAL:
            return SafetyAssessment(
                decision=SafetyDecision.DENY,
                reason=(
                    "This consequential tool is not enabled in the current "
                    "surveillance-analysis application."
                ),
            )

        if tool_call.consequential and not mission.approval_granted:
            return SafetyAssessment(
                decision=SafetyDecision.REQUIRE_APPROVAL,
                reason="Explicit operator approval is required for this tool.",
            )

        if mission.status in {
            MissionStatus.FAILED,
            MissionStatus.CANCELLED,
            MissionStatus.COMPLETED,
        }:
            return SafetyAssessment(
                decision=SafetyDecision.DENY,
                reason=f"Mission is in terminal state: {mission.status.value}.",
            )

        return SafetyAssessment(
            decision=SafetyDecision.ALLOW,
            reason="Tool is permitted by the current safety policy.",
        )
