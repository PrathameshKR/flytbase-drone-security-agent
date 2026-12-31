"""Evidence-based restricted-zone and loitering analysis over tracked objects."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.drone_agent.agent.mission_planner import MissionTool
from src.drone_agent.agent.tool_registry import ToolRegistry


class TrackObservation(BaseModel):
    """One object observation from a frame, using normalized image coordinates."""

    model_config = ConfigDict(extra="forbid")

    frame_id: str = Field(min_length=1)
    timestamp: datetime
    track_id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    bbox_xyxy: tuple[float, float, float, float] = Field(
        description="Normalized x1, y1, x2, y2 coordinates in the range 0–1."
    )
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("bbox_xyxy")
    @classmethod
    def validate_bbox(
        cls, value: tuple[float, float, float, float]
    ) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = value
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError("bbox_xyxy must be ordered and normalized to 0–1.")
        return value


class RestrictedZone(BaseModel):
    """A polygonal region in normalized image coordinates."""

    model_config = ConfigDict(extra="forbid")

    zone_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    polygon: list[tuple[float, float]] = Field(min_length=3)
    alert_on_entry: bool = True
    alert_on_loitering: bool = True
    severity: Literal["low", "medium", "high", "critical"] = "high"

    @field_validator("polygon")
    @classmethod
    def validate_polygon(
        cls, value: list[tuple[float, float]]
    ) -> list[tuple[float, float]]:
        if any(not (0 <= x <= 1 and 0 <= y <= 1) for x, y in value):
            raise ValueError("Zone polygon coordinates must be normalized to 0–1.")
        if len(set(value)) < 3:
            raise ValueError("Zone polygon must contain at least three unique points.")
        return value


class BehaviourAnalysisArguments(BaseModel):
    """Validated inputs for event analysis."""

    model_config = ConfigDict(extra="forbid")

    observations: list[TrackObservation] = Field(min_length=1)
    restricted_zones: list[RestrictedZone] = Field(default_factory=list)
    loitering_threshold_seconds: float = Field(default=30.0, gt=0.0)
    max_observation_gap_seconds: float = Field(default=5.0, gt=0.0)
    min_confidence: float = Field(default=0.3, ge=0.0, le=1.0)


def _inside_polygon(
    point: tuple[float, float],
    polygon: list[tuple[float, float]],
) -> bool:
    """Ray-casting point-in-polygon test."""
    x, y = point
    inside = False
    previous = polygon[-1]

    for current in polygon:
        x1, y1 = previous
        x2, y2 = current
        crosses = (y1 > y) != (y2 > y)
        if crosses:
            intersection_x = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < intersection_x:
                inside = not inside
        previous = current

    return inside


def _centroid(
    bbox: tuple[float, float, float, float],
) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2, (y1 + y2) / 2


def analyze_security_events(
    *,
    observations: list[TrackObservation] | list[dict],
    restricted_zones: list[RestrictedZone] | list[dict] | None = None,
    loitering_threshold_seconds: float = 30.0,
    max_observation_gap_seconds: float = 5.0,
    min_confidence: float = 0.3,
) -> dict:
    """Detect observed zone-entry transitions and sustained presence (loitering).

    A track first seen inside a zone is not labelled as an entry because the
    outside-to-inside transition was not observed. Loitering is emitted only
    when a continuous sequence of sufficiently confident observations spans
    the configured duration.
    """
    args = BehaviourAnalysisArguments(
        observations=observations,
        restricted_zones=restricted_zones or [],
        loitering_threshold_seconds=loitering_threshold_seconds,
        max_observation_gap_seconds=max_observation_gap_seconds,
        min_confidence=min_confidence,
    )
    ordered = sorted(
        (item for item in args.observations if item.confidence >= args.min_confidence),
        key=lambda item: (item.track_id, item.timestamp),
    )
    events: list[dict] = []

    for zone in args.restricted_zones:
        by_track: dict[str, list[TrackObservation]] = {}
        for observation in ordered:
            by_track.setdefault(observation.track_id, []).append(observation)

        for track_id, track_items in by_track.items():
            inside_items = [
                item for item in track_items
                if _inside_polygon(_centroid(item.bbox_xyxy), zone.polygon)
            ]

            if zone.alert_on_entry:
                previous_inside: bool | None = None
                previous_timestamp: datetime | None = None
                for item in track_items:
                    current_inside = _inside_polygon(
                        _centroid(item.bbox_xyxy), zone.polygon
                    )
                    if previous_timestamp is not None:
                        gap = (item.timestamp - previous_timestamp).total_seconds()
                        if gap > args.max_observation_gap_seconds:
                            previous_inside = None
                    if previous_inside is False and current_inside:
                        events.append({
                            "event_type": "restricted_zone_entry",
                            "zone_id": zone.zone_id,
                            "zone_name": zone.name,
                            "track_id": track_id,
                            "category": item.category,
                            "timestamp": item.timestamp.isoformat(),
                            "frame_id": item.frame_id,
                            "severity": zone.severity,
                            "evidence_frame_ids": [item.frame_id],
                            "explanation": (
                                "The tracked object's centroid transitioned "
                                "from outside to inside the configured zone."
                            ),
                        })
                    previous_inside = current_inside
                    previous_timestamp = item.timestamp

            if not zone.alert_on_loitering:
                continue

            segments: list[list[TrackObservation]] = []
            segment: list[TrackObservation] = []
            for item in track_items:
                current_inside = _inside_polygon(
                    _centroid(item.bbox_xyxy), zone.polygon
                )
                if not current_inside:
                    if segment:
                        segments.append(segment)
                        segment = []
                    continue
                if segment:
                    gap = (item.timestamp - segment[-1].timestamp).total_seconds()
                    if gap > args.max_observation_gap_seconds:
                        segments.append(segment)
                        segment = []
                segment.append(item)
            if segment:
                segments.append(segment)

            for run in segments:
                duration = (run[-1].timestamp - run[0].timestamp).total_seconds()
                if len(run) < 2 or duration < args.loitering_threshold_seconds:
                    continue
                events.append({
                    "event_type": "loitering",
                    "zone_id": zone.zone_id,
                    "zone_name": zone.name,
                    "track_id": track_id,
                    "category": run[0].category,
                    "start_timestamp": run[0].timestamp.isoformat(),
                    "end_timestamp": run[-1].timestamp.isoformat(),
                    "duration_seconds": duration,
                    "severity": zone.severity,
                    "evidence_frame_ids": [item.frame_id for item in run],
                    "explanation": (
                        "The same tracked object remained inside the configured "
                        "zone across continuous observations for at least the "
                        "configured loitering duration."
                    ),
                })

    events.sort(
        key=lambda event: event.get("timestamp", event.get("start_timestamp", ""))
    )
    return {
        "status": "events_found" if events else "no_events",
        "event_count": len(events),
        "events": events,
        "observations_received": len(args.observations),
        "observations_used": len(ordered),
        "observations_below_confidence": len(args.observations) - len(ordered),
        "note": (
            "Events are rule-based findings from supplied detections and track "
            "IDs. They are not proof of intent or wrongdoing. A track first "
            "observed inside a zone is not reported as an entry."
        ),
    }


def register_behaviour_tool(registry: ToolRegistry) -> None:
    """Register read-only behavioural event analysis."""
    registry.register(
        name=MissionTool.ANALYZE_SECURITY_EVENTS,
        description=(
            "Analyse tracked object observations for restricted-zone entry "
            "and loitering in configured polygon zones."
        ),
        arguments_model=BehaviourAnalysisArguments,
        handler=analyze_security_events,
        consequential=False,
    )
