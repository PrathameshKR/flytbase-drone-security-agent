"""Aggregate tracked detections into auditable object activity summaries."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.drone_agent.agent.mission_planner import MissionTool
from src.drone_agent.agent.tool_registry import ToolRegistry


class DetectionRecord(BaseModel):
    """One tracked object observation from a processed image or video frame."""

    model_config = ConfigDict(extra="forbid")

    frame_id: str = Field(min_length=1)
    timestamp: datetime
    track_id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class ObjectAnalyticsArguments(BaseModel):
    """Validated detection records and optional confidence filter."""

    model_config = ConfigDict(extra="forbid")

    detections: list[DetectionRecord] = Field(min_length=1)
    min_confidence: float = Field(default=0.3, ge=0.0, le=1.0)


def summarize_object_activity(
    *,
    detections: list[DetectionRecord] | list[dict[str, Any]],
    min_confidence: float = 0.3,
) -> dict[str, Any]:
    """Summarize categories and unique tracks without treating frames as objects.

    A unique object is identified by its tracker-provided track_id. Counts are
    therefore only as reliable as the upstream tracker and its ID continuity.
    """
    args = ObjectAnalyticsArguments(
        detections=detections,
        min_confidence=min_confidence,
    )
    accepted = [
        item for item in args.detections
        if item.confidence >= args.min_confidence
    ]
    accepted.sort(key=lambda item: (item.timestamp, item.frame_id, item.track_id))

    tracks: dict[str, list[DetectionRecord]] = defaultdict(list)
    for item in accepted:
        tracks[item.track_id].append(item)

    category_tracks: dict[str, set[str]] = defaultdict(set)
    category_observations: dict[str, int] = defaultdict(int)
    for track_id, items in tracks.items():
        # A tracker ID should have one category. If it changes, retain the
        # majority category and expose the distinct labels for auditability.
        labels: dict[str, int] = defaultdict(int)
        for item in items:
            labels[item.category] += 1
        category = sorted(labels, key=lambda label: (-labels[label], label))[0]
        category_tracks[category].add(track_id)
        category_observations[category] += len(items)

    object_tracks = []
    for track_id, items in sorted(
        tracks.items(), key=lambda pair: (pair[1][0].timestamp, pair[0])
    ):
        labels = sorted({item.category for item in items})
        confidences = [item.confidence for item in items]
        object_tracks.append({
            "track_id": track_id,
            "category": max(labels, key=lambda label: (
                sum(item.category == label for item in items), label
            )),
            "category_labels_observed": labels,
            "first_seen": items[0].timestamp.isoformat(),
            "last_seen": items[-1].timestamp.isoformat(),
            "observation_count": len(items),
            "frame_ids": list(dict.fromkeys(item.frame_id for item in items)),
            "average_confidence": round(sum(confidences) / len(confidences), 4),
            "max_confidence": round(max(confidences), 4),
        })

    by_category = [
        {
            "category": category,
            "unique_object_count": len(category_tracks[category]),
            "observation_count": category_observations[category],
        }
        for category in sorted(category_tracks)
    ]
    return {
        "status": "objects_found" if object_tracks else "no_objects_above_threshold",
        "unique_object_count": len(object_tracks),
        "observation_count": len(args.detections),
        "observations_used": len(accepted),
        "observations_below_confidence": len(args.detections) - len(accepted),
        "counts_by_category": by_category,
        "objects": object_tracks,
        "note": (
            "Unique-object counts use supplied track IDs. ID switches, duplicate "
            "tracks, or category errors from the upstream tracker can affect counts."
        ),
    }


def register_object_analytics_tool(registry: ToolRegistry) -> None:
    """Register read-only object activity aggregation."""
    registry.register(
        name=MissionTool.SUMMARIZE_OBJECT_ACTIVITY,
        description=(
            "Summarize tracked detections into unique object counts by category, "
            "first/last seen times, observation counts, and confidence."
        ),
        arguments_model=ObjectAnalyticsArguments,
        handler=summarize_object_activity,
        consequential=False,
    )
