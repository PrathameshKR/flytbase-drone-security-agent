"""Read-only telemetry inspection tool for surveillance missions."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.drone_agent.agent.mission_planner import MissionTool
from src.drone_agent.agent.tool_registry import ToolRegistry


class TelemetryInspectionArguments(BaseModel):
    """Input contract for inspecting one supplied telemetry snapshot."""

    model_config = ConfigDict(extra="forbid")

    telemetry: dict[str, Any] = Field(
        description=(
            "Telemetry values supplied by the application, such as "
            "battery_percent, altitude_m, speed_mps, heading_deg, latitude, "
            "longitude, and timestamp. Unknown fields are preserved but not "
            "interpreted."
        )
    )
    low_battery_threshold: float = Field(default=20.0, ge=0.0, le=100.0)
    max_altitude_m: float | None = Field(default=None, gt=0.0)
    max_speed_mps: float | None = Field(default=None, gt=0.0)

    @field_validator("telemetry")
    @classmethod
    def telemetry_must_not_be_empty(
        cls, value: dict[str, Any]
    ) -> dict[str, Any]:
        if not value:
            raise ValueError("telemetry must contain at least one value.")
        return value


def _numeric_value(
    telemetry: dict[str, Any],
    key: str,
) -> float | None:
    value = telemetry.get(key)
    if value is None or isinstance(value, bool):
        return None
    if not isinstance(value, (int, float)):
        return None
    return float(value)


def inspect_telemetry(
    *,
    telemetry: dict[str, Any],
    low_battery_threshold: float = 20.0,
    max_altitude_m: float | None = None,
    max_speed_mps: float | None = None,
) -> dict[str, Any]:
    """Inspect known numeric telemetry fields and report explicit findings."""
    battery = _numeric_value(telemetry, "battery_percent")
    altitude = _numeric_value(telemetry, "altitude_m")
    speed = _numeric_value(telemetry, "speed_mps")

    findings: list[dict[str, str]] = []
    unavailable: list[str] = []

    if battery is None:
        unavailable.append("battery_percent")
    elif not 0.0 <= battery <= 100.0:
        findings.append({
            "severity": "warning",
            "field": "battery_percent",
            "message": "Battery percentage is outside the valid 0–100 range.",
        })
    elif battery < low_battery_threshold:
        findings.append({
            "severity": "high",
            "field": "battery_percent",
            "message": (
                f"Battery is below the configured threshold "
                f"({battery:g}% < {low_battery_threshold:g}%)."
            ),
        })

    if max_altitude_m is not None:
        if altitude is None:
            unavailable.append("altitude_m")
        elif altitude > max_altitude_m:
            findings.append({
                "severity": "high",
                "field": "altitude_m",
                "message": (
                    f"Altitude exceeds the configured analysis threshold "
                    f"({altitude:g} m > {max_altitude_m:g} m)."
                ),
            })

    if max_speed_mps is not None:
        if speed is None:
            unavailable.append("speed_mps")
        elif speed > max_speed_mps:
            findings.append({
                "severity": "medium",
                "field": "speed_mps",
                "message": (
                    f"Speed exceeds the configured analysis threshold "
                    f"({speed:g} m/s > {max_speed_mps:g} m/s)."
                ),
            })

    return {
        "status": "findings" if findings else "no_findings",
        "findings": findings,
        "unavailable_fields": sorted(set(unavailable)),
        "observed": {
            key: telemetry[key]
            for key in (
                "battery_percent",
                "altitude_m",
                "speed_mps",
                "heading_deg",
                "latitude",
                "longitude",
                "timestamp",
            )
            if key in telemetry
        },
        "note": (
            "This is a read-only analysis of supplied values. It does not "
            "verify sensor accuracy or issue flight commands."
        ),
    }


def register_telemetry_tool(registry: ToolRegistry) -> None:
    """Register telemetry inspection with the agent's explicit tool allow-list."""
    registry.register(
        name=MissionTool.INSPECT_TELEMETRY,
        description=(
            "Inspect a supplied telemetry snapshot for configured battery, "
            "altitude, and speed threshold violations."
        ),
        arguments_model=TelemetryInspectionArguments,
        handler=inspect_telemetry,
        consequential=False,
    )
