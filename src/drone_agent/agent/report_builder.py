"""Build deterministic investigation reports from observed analysis outputs.

No LLM-generated facts are accepted here. Findings are derived only from
perception analytics and the read-only telemetry inspection tool.
"""

from __future__ import annotations

from collections import Counter
from typing import Any
from uuid import uuid4

from src.drone_agent.agent.report import (
    EvidenceReference,
    InputAssessment,
    InvestigationFinding,
    InvestigationMetrics,
    InvestigationReport,
    InvestigationStage,
)
from src.drone_agent.agent.tools.telemetry import inspect_telemetry
from src.drone_agent.agent.tools.behavior import analyze_security_events


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _normalize_telemetry_record(record: dict[str, Any]) -> dict[str, Any]:
    """Convert CSV numeric strings while preserving unrecognised source fields."""
    normalized = dict(record)
    for key in ("battery_percent", "altitude_m", "speed_mps", "heading_deg", "latitude", "longitude"):
        if key in normalized:
            numeric = _number(normalized[key])
            if numeric is not None:
                normalized[key] = numeric
    return normalized


def build_investigation_report(
    *,
    run_id: str,
    video_name: str | None = None,
    video_analysis: dict[str, Any] | None = None,
    telemetry_name: str | None = None,
    telemetry_records: list[dict[str, Any]] | None = None,
    mission_objective: str | None = None,
    low_battery_threshold: float = 20.0,
    max_altitude_m: float | None = None,
    max_speed_mps: float | None = None,
    confirmed_zones: list[dict[str, Any]] | None = None,
    loitering_threshold_seconds: float = 30.0,
    max_observation_gap_seconds: float = 5.0,
) -> InvestigationReport:
    """Create a report with traceable references from supplied run outputs."""
    video = video_analysis or {}
    telemetry = telemetry_records or []
    findings: list[InvestigationFinding] = []
    stages: list[InvestigationStage] = []
    limitations: list[str] = []
    recommendations: list[str] = []

    frames = video.get("frame_results", [])
    analytics = video.get("analytics", {})
    objects = analytics.get("objects", [])
    scene_errors = video.get("scene_errors", [])
    scene_records = video.get("scene_records", [])

    video_present = bool(video_name or video)
    if video_present:
        stages.append(InvestigationStage(
            name="video_perception",
            status="partial" if scene_errors else "completed",
            summary=(
                f"Processed {len(frames)} sampled frames and identified "
                f"{analytics.get('unique_object_count', 0)} unique tracker IDs."
            ),
            items_processed=len(frames),
            error="; ".join(scene_errors) if scene_errors else None,
        ))
        if scene_errors:
            limitations.append(
                f"Scene understanding failed on {len(scene_errors)} sampled frame(s)."
            )
        if not frames:
            limitations.append("No video frames were successfully processed.")

        if objects:
            evidence = []
            for item in objects:
                frame_ids = item.get("frame_ids") or []
                if frame_ids:
                    evidence.append(EvidenceReference(
                        frame_id=str(frame_ids[0]),
                        timestamp=item.get("first_seen"),
                        track_id=str(item.get("track_id")),
                        source="video",
                    ))
            categories = ", ".join(
                f"{item['category']}: {item['unique_object_count']}"
                for item in analytics.get("counts_by_category", [])
            ) or "categories unavailable"
            findings.append(InvestigationFinding(
                finding_id=f"FND-{uuid4().hex[:10].upper()}",
                title="Tracked object activity",
                category="object_activity",
                severity="info",
                status="observed",
                description=(
                    f"Detected {len(objects)} unique tracker IDs across the "
                    f"sampled video ({categories})."
                ),
                rationale=(
                    "This is a summary of detector and tracker output, not an "
                    "assessment of suspicious intent."
                ),
                evidence=evidence,
                limitations=[
                    "Tracker IDs are session-level and do not establish identity "
                    "across separate videos."
                ],
            ))
    else:
        stages.append(InvestigationStage(
            name="video_perception",
            status="skipped",
            summary="No video input was supplied.",
        ))

    # Behaviour analysis consumes the detector's normalized bbox coordinates.
    # These coordinates and confirmed polygons share the canonical frame space.
    behaviour_events: list[dict[str, Any]] = []
    behaviour_observations: list[dict[str, Any]] = []
    confirmed_zones = confirmed_zones or []
    for frame in frames:
        frame_id = str(frame.get("frame_id", ""))
        timestamp = frame.get("timestamp")
        for detection in frame.get("object_perception", {}).get("detections", []):
            track_id = detection.get("track_id")
            bbox = detection.get("bbox_normalized")
            if track_id is None or not bbox or len(bbox) != 4:
                continue
            try:
                behaviour_observations.append({
                    "frame_id": frame_id,
                    "timestamp": timestamp,
                    "track_id": str(track_id),
                    "category": str(detection.get("category", "object")),
                    "bbox_xyxy": tuple(float(value) for value in bbox),
                    "confidence": float(detection.get("confidence", 1.0)),
                })
            except (TypeError, ValueError):
                continue

    if confirmed_zones and behaviour_observations:
        behaviour_result = analyze_security_events(
            observations=behaviour_observations,
            restricted_zones=confirmed_zones,
            loitering_threshold_seconds=loitering_threshold_seconds,
            max_observation_gap_seconds=max_observation_gap_seconds,
        )
        behaviour_events = behaviour_result.get("events", [])
        for event in behaviour_events:
            event_type = event["event_type"]
            evidence_ids = event.get("evidence_frame_ids") or ([event.get("frame_id")] if event.get("frame_id") else [])
            evidence = [EvidenceReference(
                frame_id=str(frame_id),
                timestamp=event.get("timestamp") if event_type == "restricted_zone_entry" else event.get("end_timestamp"),
                track_id=str(event.get("track_id")),
                source="video",
            ) for frame_id in evidence_ids if frame_id]
            findings.append(InvestigationFinding(
                finding_id=f"FND-{uuid4().hex[:10].upper()}",
                title="Restricted-zone entry" if event_type == "restricted_zone_entry" else "Loitering detected",
                category=event_type,
                severity=event.get("severity", "high"),
                status="needs_review",
                description=event.get("explanation", "A rule-based behaviour condition was met."),
                rationale=(f"Track {event.get('track_id')} ({event.get('category')}) met the configured rule for zone '{event.get('zone_name')}'. This is an automated observation requiring operator review."),
                evidence=evidence,
                limitations=["Zone analysis uses image-space polygons and sampled detections; it does not establish intent."],
                recommended_follow_up="Review the linked frames and confirm the zone configuration and event context.",
            ))
        stages.append(InvestigationStage(
            name="behaviour_analysis", status="completed",
            summary=f"Evaluated {len(behaviour_observations)} tracked observations against {len(confirmed_zones)} operator-confirmed zone(s); produced {len(behaviour_events)} event(s).",
            items_processed=len(behaviour_observations),
        ))
    elif not confirmed_zones:
        stages.append(InvestigationStage(
            name="behaviour_analysis", status="skipped",
            summary="No operator-confirmed restricted zones were supplied. Gemini proposals were not activated.",
            items_processed=0,
        ))
    else:
        stages.append(InvestigationStage(
            name="behaviour_analysis", status="partial",
            summary="Confirmed zones were supplied, but no tracked observations with normalized bounding boxes were available.",
            items_processed=0,
        ))
        limitations.append("Behaviour analysis could not run because usable tracked bounding-box observations were unavailable.")

    telemetry_findings = 0
    if telemetry:
        for index, record in enumerate(telemetry):
            if not isinstance(record, dict):
                limitations.append(
                    f"Telemetry record {index} was not an object and was skipped."
                )
                continue
            normalized_record = _normalize_telemetry_record(record)
            result = inspect_telemetry(
                telemetry=normalized_record,
                low_battery_threshold=low_battery_threshold,
                max_altitude_m=max_altitude_m,
                max_speed_mps=max_speed_mps,
            )
            for item in result["findings"]:
                field = item["field"]
                timestamp = normalized_record.get("timestamp")
                evidence = [EvidenceReference(
                    telemetry_record_index=index,
                    timestamp=timestamp if timestamp else None,
                    source="telemetry",
                )]
                severity = item["severity"]
                findings.append(InvestigationFinding(
                    finding_id=f"FND-{uuid4().hex[:10].upper()}",
                    title=f"Telemetry threshold: {field}",
                    category="telemetry_threshold",
                    severity=severity if severity in {
                        "info", "low", "medium", "high", "critical"
                    } else "medium",
                    status="needs_review",
                    description=item["message"],
                    rationale=(
                        "A supplied telemetry value crossed a configured "
                        "analysis threshold. Sensor accuracy is not independently verified."
                    ),
                    evidence=evidence,
                    limitations=["Telemetry values are treated as supplied; sensor accuracy is unknown."],
                    recommended_follow_up="Review the source telemetry and relevant operational context.",
                ))
                telemetry_findings += 1
        stages.append(InvestigationStage(
            name="telemetry_analysis",
            status="completed",
            summary=(
                f"Inspected {len(telemetry)} supplied telemetry records; "
                f"identified {telemetry_findings} threshold finding(s)."
            ),
            items_processed=len(telemetry),
        ))
    else:
        stages.append(InvestigationStage(
            name="telemetry_analysis",
            status="skipped",
            summary="No telemetry input was supplied.",
        ))

    if video_present and telemetry:
        stages.append(InvestigationStage(
            name="timestamp_correlation",
            status="skipped",
            summary="Video-to-telemetry timestamp correlation is not implemented.",
        ))
        limitations.append(
            "Video and telemetry were analysed independently; timestamps were not correlated."
        )
    else:
        stages.append(InvestigationStage(
            name="timestamp_correlation",
            status="skipped",
            summary="Correlation was not applicable because both input types were not supplied.",
        ))

    if scene_records:
        stages.append(InvestigationStage(
            name="scene_understanding",
            status="partial" if scene_errors else "completed",
            summary=f"Gemini scene descriptions were returned for {len(scene_records)} keyframe(s).",
            items_processed=len(scene_records),
            error="; ".join(scene_errors) if scene_errors else None,
        ))
    elif video_present:
        stages.append(InvestigationStage(
            name="scene_understanding",
            status="failed" if scene_errors else "skipped",
            summary="No scene descriptions were available.",
            items_processed=0,
            error="; ".join(scene_errors) if scene_errors else None,
        ))

    severity_counts = dict(Counter(item.severity for item in findings))
    if findings:
        assessment = "findings_require_review"
        summary = (
            f"Investigation completed with {len(findings)} evidence-linked finding(s). "
            f"{len(objects)} unique tracker IDs were observed and "
            f"{telemetry_findings} telemetry threshold finding(s) were identified."
        )
        recommendations.append(
            "Review each finding against its linked source evidence before taking action."
        )
    elif not video_present and not telemetry:
        assessment = "insufficient_evidence"
        summary = "No usable video or telemetry input was available for investigation."
    elif limitations:
        assessment = "analysis_incomplete"
        summary = (
            "The available inputs were analysed, but limitations prevent a complete "
            "assessment. No reportable threshold or behaviour findings were produced."
        )
    else:
        assessment = "no_significant_findings"
        summary = (
            f"Analysis completed. {len(objects)} unique tracker IDs were observed; "
            "no configured telemetry threshold findings were produced. "
            "This does not establish that the environment was free of security risk."
        )

    status = "partial" if limitations else "completed"
    if not video_present and not telemetry:
        status = "failed"

    return InvestigationReport(
        report_id=f"RPT-{uuid4().hex[:12].upper()}",
        run_id=run_id,
        status=status,
        mission_objective=mission_objective or (
            "Conduct a general security assessment of the supplied surveillance inputs."
        ),
        executive_summary=summary,
        overall_assessment=assessment,
        input_assessment=InputAssessment(
            video_provided=video_present,
            video_name=video_name,
            video_duration_seconds=video.get("duration_seconds"),
            video_frames_processed=len(frames),
            telemetry_provided=bool(telemetry),
            telemetry_name=telemetry_name,
            telemetry_records_received=len(telemetry),
            telemetry_records_valid=sum(1 for item in telemetry if isinstance(item, dict)),
            timestamp_correlation_status=(
                "not_attempted" if video_present and telemetry else "not_applicable"
            ),
            data_quality_notes=limitations.copy(),
        ),
        metrics=InvestigationMetrics(
            unique_tracked_objects=int(analytics.get("unique_object_count", 0)),
            tracked_observations=int(analytics.get("observation_count", 0)),
            findings_total=len(findings),
            findings_by_severity=severity_counts,
            scene_analysis_calls=len(scene_records) + len(scene_errors),
            scene_analysis_failures=len(scene_errors),
        ),
        findings=findings,
        stages=stages,
        limitations=limitations,
        recommended_actions=recommendations,
    )
