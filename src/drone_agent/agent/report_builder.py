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
            telemetry_records_valid=len(telemetry),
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
