"""Structured, evidence-backed report contract for security investigations.

This module defines the stable output shape consumed by the reviewer dashboard.
Report generation must populate fields from persisted analysis results; it must
not invent observations or infer wrongdoing from detections alone.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class EvidenceReference(BaseModel):
    """A directly traceable source observation supporting a report statement."""

    model_config = ConfigDict(extra="forbid")

    frame_id: str | None = None
    timestamp: datetime | None = None
    track_id: str | None = None
    telemetry_record_index: int | None = Field(default=None, ge=0)
    source: Literal["video", "telemetry", "video_and_telemetry"]


class InvestigationFinding(BaseModel):
    """A reportable observation with explicit evidence and confidence limits."""

    model_config = ConfigDict(extra="forbid")

    finding_id: str
    title: str
    category: Literal[
        "restricted_zone_entry",
        "loitering",
        "object_activity",
        "telemetry_threshold",
        "data_quality",
        "other_observation",
    ]
    severity: Literal["info", "low", "medium", "high", "critical"]
    status: Literal["observed", "needs_review", "unverified", "dismissed"] = "observed"
    description: str
    rationale: str
    evidence: list[EvidenceReference] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    recommended_follow_up: str | None = None


class InvestigationStage(BaseModel):
    """Execution state of one agent investigation stage."""

    model_config = ConfigDict(extra="forbid")

    name: str
    status: Literal["completed", "partial", "failed", "skipped"]
    summary: str
    items_processed: int | None = Field(default=None, ge=0)
    error: str | None = None


class InputAssessment(BaseModel):
    """What source material was actually supplied and successfully read."""

    model_config = ConfigDict(extra="forbid")

    video_provided: bool = False
    video_name: str | None = None
    video_duration_seconds: float | None = Field(default=None, ge=0)
    video_frames_processed: int = Field(default=0, ge=0)
    telemetry_provided: bool = False
    telemetry_name: str | None = None
    telemetry_records_received: int = Field(default=0, ge=0)
    telemetry_records_valid: int = Field(default=0, ge=0)
    timestamp_correlation_status: Literal[
        "not_applicable", "not_attempted", "completed", "partial", "failed"
    ] = "not_attempted"
    data_quality_notes: list[str] = Field(default_factory=list)


class InvestigationMetrics(BaseModel):
    """Quantitative metrics derived from actual run outputs."""

    model_config = ConfigDict(extra="forbid")

    unique_tracked_objects: int = Field(default=0, ge=0)
    tracked_observations: int = Field(default=0, ge=0)
    findings_total: int = Field(default=0, ge=0)
    findings_by_severity: dict[str, int] = Field(default_factory=dict)
    scene_analysis_calls: int = Field(default=0, ge=0)
    scene_analysis_failures: int = Field(default=0, ge=0)


class InvestigationReport(BaseModel):
    """Canonical agent report presented to the reviewer."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    report_id: str
    run_id: str
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: Literal["completed", "partial", "failed"]
    mission_objective: str
    executive_summary: str
    overall_assessment: Literal[
        "no_significant_findings",
        "findings_require_review",
        "insufficient_evidence",
        "analysis_incomplete",
    ]
    input_assessment: InputAssessment
    metrics: InvestigationMetrics = Field(default_factory=InvestigationMetrics)
    findings: list[InvestigationFinding] = Field(default_factory=list)
    stages: list[InvestigationStage] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)
    evidence_integrity_note: str = (
        "Findings describe observed data and do not establish intent or wrongdoing. "
        "Every incident finding should link to its supporting evidence."
    )
