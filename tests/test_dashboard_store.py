from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.drone_agent.dashboard.store import DashboardStore


class DashboardStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store = DashboardStore(Path(self.temp_dir.name) / "test.sqlite3")
        self.run_id = self.store.create_run(
            source_mode="preset",
            source_name="Midnight Loitering",
            model_name="gemini-3.5-flash-lite",
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_run_lifecycle_and_frame_query(self) -> None:
        self.store.add_frame(
            self.run_id,
            {
                "frame_id": "frame-001",
                "timestamp": "2027-01-01T00:10:00+00:00",
                "caption": "Person near garage",
                "zone": "garage",
                "entities": ["person"],
                "detections": [{"category": "person", "track_id": "7"}],
            },
        )
        self.store.complete_run(self.run_id, summary="Person observed near garage.")
        run = self.store.get_run(self.run_id)
        frames = self.store.query_frames(self.run_id, search="person", zone="garage")
        self.assertEqual(run["status"], "completed")
        self.assertEqual(run["summary"], "Person observed near garage.")
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0]["frame_id"], "frame-001")

    def test_alert_acknowledgement_preserves_alert(self) -> None:
        alert_id = self.store.add_alert(
            self.run_id,
            {
                "timestamp": "2027-01-01T00:12:00+00:00",
                "severity": "high",
                "zone": "garage",
                "reason": "Restricted-zone entry",
                "frame_id": "frame-002",
            },
        )
        self.store.acknowledge_alert(alert_id)
        alerts = self.store.list_alerts(self.run_id)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["acknowledged"], 1)
        self.assertEqual(alerts[0]["reason"], "Restricted-zone entry")

    def test_run_events_are_separate_from_alerts(self) -> None:
        self.store.add_event(
            self.run_id,
            "video_sampled",
            "Sampled frame-001",
            details={"frame_id": "frame-001"},
        )
        self.assertEqual(len(self.store.list_events(self.run_id)), 1)
        self.assertEqual(len(self.store.list_alerts(self.run_id)), 0)


if __name__ == "__main__":
    unittest.main()
