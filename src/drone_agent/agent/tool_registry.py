"""Registry for approved, locally implemented surveillance analysis tools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

from pydantic import BaseModel, ConfigDict, ValidationError

from src.drone_agent.agent.mission_planner import MissionStep, MissionTool


class EmptyArguments(BaseModel):
    """Arguments schema for tools that take no parameters."""

    model_config = ConfigDict(extra="forbid")


class ToolRegistryError(RuntimeError):
    """Raised when a mission references an unavailable or invalid tool."""


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """A registered tool with an explicit argument schema and callable."""

    name: MissionTool
    description: str
    arguments_model: type[BaseModel]
    handler: Callable[..., Any]
    consequential: bool = False


@dataclass(frozen=True, slots=True)
class PreparedToolCall:
    """Validated call ready for a later execution layer."""

    name: MissionTool
    description: str
    arguments: dict[str, Any]
    handler: Callable[..., Any]
    consequential: bool


class ToolRegistry:
    """Allow-list and validate tools proposed by the mission planner.

    Registration does not make a tool executable by itself. The application
    must explicitly register a real handler. This module never executes calls.
    """

    def __init__(self) -> None:
        self._tools: dict[MissionTool, ToolDefinition] = {}

    def register(
        self,
        *,
        name: MissionTool,
        description: str,
        arguments_model: type[BaseModel] = EmptyArguments,
        handler: Callable[..., Any],
        consequential: bool = False,
    ) -> None:
        if name in self._tools:
            raise ToolRegistryError(f"Tool already registered: {name.value}")
        if not description.strip():
            raise ValueError("Tool description cannot be empty.")
        if not callable(handler):
            raise TypeError("Tool handler must be callable.")
        self._tools[name] = ToolDefinition(
            name=name,
            description=description.strip(),
            arguments_model=arguments_model,
            handler=handler,
            consequential=consequential,
        )

    def unregister(self, name: MissionTool) -> None:
        self._tools.pop(name, None)

    def available_tools(self) -> list[dict[str, str]]:
        return [
            {"name": item.name.value, "description": item.description}
            for item in self._tools.values()
        ]

    def prepare(self, step: MissionStep) -> PreparedToolCall:
        """Resolve a planned step and validate its arguments without running it."""
        definition = self._tools.get(step.tool)
        if definition is None:
            raise ToolRegistryError(
                f"Tool is not registered or enabled: {step.tool.value}"
            )

        try:
            validated = definition.arguments_model.model_validate(
                step.parameters
            )
        except ValidationError as exc:
            raise ToolRegistryError(
                f"Invalid arguments for {step.tool.value}: {exc}"
            ) from exc

        return PreparedToolCall(
            name=definition.name,
            description=definition.description,
            arguments=validated.model_dump(),
            handler=definition.handler,
            consequential=definition.consequential,
        )

    def prepare_plan(
        self,
        steps: list[MissionStep],
    ) -> list[PreparedToolCall]:
        """Validate every step and dependency before any execution is possible."""
        prepared: list[PreparedToolCall] = []

        for index, step in enumerate(steps):
            for dependency in step.depends_on:
                if dependency < 0 or dependency >= index:
                    raise ToolRegistryError(
                        f"Step {index} has invalid dependency index {dependency}; "
                        "dependencies must refer to earlier steps."
                    )
            prepared.append(self.prepare(step))

        return prepared

    def get_definition(self, name: MissionTool) -> ToolDefinition:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise ToolRegistryError(
                f"Tool is not registered or enabled: {name.value}"
            ) from exc
