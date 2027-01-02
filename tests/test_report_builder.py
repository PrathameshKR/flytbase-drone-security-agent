from datetime import datetime, timezone, timedelta

from src.drone_agent.agent.report_builder import build_investigation_report


def _frame(frame_id, second, bbox):
    return {
        "frame_id": frame_id,
        "timestamp": (datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=second)).isoformat(),
        "object_perception": {"detections": [{
            "track_id": "7", "category": "person", "confidence": 0.95,
            "bbox_normalized": bbox,
        }]},
    }


def test_confirmed_zone_entry_creates_evidence_linked_finding():
    analysis = {
        "frame_results": [
            _frame("f0", 0, [0.0, 0.0, 0.1, 0.1]),
            _frame("f1", 1, [0.4, 0.4, 0.6, 0.6]),
        ],
        "analytics": {"unique_object_count": 1, "observation_count": 2, "objects": []},
    }
    report = build_investigation_report(
        run_id="run-test", video_name="sample.mp4", video_analysis=analysis,
        confirmed_zones=[{
            "zone_id": "z1", "name": "Restricted area",
            "polygon": [[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]],
            "severity": "high",
        }],
    )
    finding = next(item for item in report.findings if item.category == "restricted_zone_entry")
    assert finding.severity == "high"
    assert finding.evidence[0].frame_id == "f1"
    assert finding.evidence[0].track_id == "7"
    assert next(stage for stage in report.stages if stage.name == "behaviour_analysis").status == "completed"


def test_no_confirmed_zone_means_behaviour_analysis_is_skipped():
    analysis = {"frame_results": [_frame("f0", 0, [0.1, 0.1, 0.2, 0.2])], "analytics": {}}
    report = build_investigation_report(run_id="run-test", video_name="sample.mp4", video_analysis=analysis)
    stage = next(item for item in report.stages if item.name == "behaviour_analysis")
    assert stage.status == "skipped"
    assert not any(item.category in {"restricted_zone_entry", "loitering"} for item in report.findings)


def test_invalid_telemetry_records_are_not_counted_as_valid():
    report = build_investigation_report(
        run_id="run-test", telemetry_records=[{"battery_percent": "18"}, "invalid"],
    )
    assert report.input_assessment.telemetry_records_received == 2
    assert report.input_assessment.telemetry_records_valid == 1
