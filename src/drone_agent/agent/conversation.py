"""Stateful operator conversation loop for surveillance mission planning.

The conversation layer retains operator turns and asks the mission planner to
re-evaluate the complete request after each clarification. It does not execute
analytical tools automatically.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import RLock
from typing import Any
from uuid import uuid4

from src.drone_agent.agent.mission_planner import MissionPlan
from src.drone_agent.agent.orchestrator import (
    MissionExecution,
    MissionOrchestrationError,
    MissionOrchestrator,
    MissionSubmission,
)
from src.drone_agent.agent.state import MissionStatus


class ConversationError(RuntimeError):
    """Raised when an operator conversation cannot move to its next stage."""


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    role: str
    content: str


@dataclass(slots=True)
class ConversationSession:
    session_id: str
    original_instruction: str
    context: dict[str, Any]
    turns: list[ConversationTurn] = field(default_factory=list)
    submission: MissionSubmission | None = None


@dataclass(frozen=True, slots=True)
class ConversationResponse:
    session_id: str
    mission_id: str
    status: str
    message: str
    clarifying_questions: tuple[str, ...]
    plan: MissionPlan


class MissionConversation:
    """Manage clarification turns around the existing mission orchestrator.

    Sessions are held in memory for this initial implementation. A database-
    backed conversation store should replace this before multi-worker hosting.
    """

    def __init__(self, orchestrator: MissionOrchestrator | None = None) -> None:
        self.orchestrator = orchestrator or MissionOrchestrator()
        self._sessions: dict[str, ConversationSession] = {}
        self._lock = RLock()

    def start(
        self,
        instruction: str,
        *,
        context: dict[str, Any] | None = None,
    ) -> ConversationResponse:
        clean_instruction = instruction.strip()
        if not clean_instruction:
            raise ValueError("Operator instruction cannot be empty.")

        session = ConversationSession(
            session_id=str(uuid4()),
            original_instruction=clean_instruction,
            context=dict(context or {}),
            turns=[ConversationTurn(role="operator", content=clean_instruction)],
        )
        submission = self.orchestrator.submit(
            clean_instruction,
            context=self._planning_context(session),
        )
        session.submission = submission

        with self._lock:
            self._sessions[session.session_id] = session

        return self._response(session)

    def reply(self, session_id: str, message: str) -> ConversationResponse:
        """Apply an operator clarification and generate a revised mission plan."""
        clean_message = message.strip()
        if not clean_message:
            raise ValueError("Operator reply cannot be empty.")

        with self._lock:
            session = self._get_session(session_id)
            if session.submission is None:
                raise ConversationError("Conversation has no active mission.")
            if not session.submission.plan.clarifying_questions:
                raise ConversationError(
                    "This mission has no pending clarification question."
                )

            previous_submission = session.submission
            proposed_turns = [
                *session.turns,
                ConversationTurn(role="operator", content=clean_message),
            ]
            planning_instruction = self._transcript(
                session.original_instruction, proposed_turns
            )
            planning_context = dict(session.context)
            planning_context["conversation_history"] = [
                {"role": turn.role, "content": turn.content}
                for turn in proposed_turns
            ]
            planning_context["available_tools"] = (
                self.orchestrator.available_tools()
            )

        # Re-plan before retiring the previous pending mission. If Gemini or
        # safety validation fails, the previous conversation state stays intact.
        revised_submission = self.orchestrator.submit(
            planning_instruction,
            context=planning_context,
        )

        previous_state = self.orchestrator.state_manager.get(
            previous_submission.state.mission_id
        )
        if previous_state.status not in {
            MissionStatus.COMPLETED,
            MissionStatus.FAILED,
            MissionStatus.CANCELLED,
        }:
            self.orchestrator.state_manager.cancel(
                previous_submission.state.mission_id
            )

        with self._lock:
            session = self._get_session(session_id)
            session.turns = proposed_turns
            session.submission = revised_submission
            return self._response(session)

    def execute(self, session_id: str) -> MissionExecution:
        """Execute the current resolved mission; clarification is never bypassed."""
        with self._lock:
            session = self._get_session(session_id)
            if session.submission is None:
                raise ConversationError("Conversation has no active mission.")
            if session.submission.plan.clarifying_questions:
                raise ConversationError(
                    "The agent still needs operator clarification."
                )
            mission_id = session.submission.state.mission_id

        return self.orchestrator.execute(mission_id)

    def get(self, session_id: str) -> ConversationResponse:
        with self._lock:
            return self._response(self._get_session(session_id))

    def _get_session(self, session_id: str) -> ConversationSession:
        session = self._sessions.get(session_id)
        if session is None:
            raise KeyError(f"Unknown conversation session: {session_id}")
        return session

    @staticmethod
    def _transcript(
        original_instruction: str,
        turns: list[ConversationTurn],
    ) -> str:
        lines = [
            f"Original operator request: {original_instruction}",
            "Conversation so far:",
        ]
        for turn in turns[1:]:
            lines.append(f"{turn.role.capitalize()}: {turn.content}")
        lines.append(
            "Use the original request and the operator's answers together. "
            "Ask another question if an essential ambiguity remains; otherwise "
            "produce the smallest useful executable plan."
        )
        return "\n".join(lines)

    @staticmethod
    def _planning_context(
        session: ConversationSession,
    ) -> dict[str, Any]:
        context = dict(session.context)
        context["conversation_history"] = [
            {"role": turn.role, "content": turn.content}
            for turn in session.turns
        ]
        return context

    @staticmethod
    def _response(session: ConversationSession) -> ConversationResponse:
        if session.submission is None:
            raise ConversationError("Conversation has no active mission.")

        plan = session.submission.plan
        questions = tuple(plan.clarifying_questions)
        if questions:
            message = "I need a little more information: " + " ".join(questions)
            status = "awaiting_clarification"
        else:
            message = (
                "I have prepared the mission plan. Review it before execution."
            )
            status = "ready"

        return ConversationResponse(
            session_id=session.session_id,
            mission_id=session.submission.state.mission_id,
            status=status,
            message=message,
            clarifying_questions=questions,
            plan=plan,
        )
