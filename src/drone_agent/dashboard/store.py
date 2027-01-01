"""SQLite persistence for reviewer-facing monitoring runs and evidence."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

DEFAULT_DB_PATH = Path("data/security_analyst.sqlite3")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(value: Any) -> str:
    return json.dumps(value, default=str, ensure_ascii=False)


class DashboardStore:
    """Small SQLite repository for runs, frame evidence, alerts and trace events."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize(self) -> None:
        with self._connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    source_mode TEXT NOT NULL,
                    source_name TEXT,
                    model_name TEXT,
                    status TEXT NOT NULL,
                    summary TEXT,
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS frame_index (
                    frame_id TEXT NOT NULL,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    timestamp TEXT NOT NULL,
                    caption TEXT,
                    zone TEXT,
                    altitude_m REAL,
                    severity TEXT,
                    entities_json TEXT NOT NULL DEFAULT '[]',
                    extraction_json TEXT NOT NULL DEFAULT '{}',
                    thumbnail_path TEXT,
                    PRIMARY KEY (run_id, frame_id)
                );
                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    timestamp TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    zone TEXT,
                    reason TEXT NOT NULL,
                    frame_id TEXT,
                    acknowledged INTEGER NOT NULL DEFAULT 0,
                    dedupe_key TEXT
                );
                CREATE TABLE IF NOT EXISTS activity_logs (
                    log_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    timestamp TEXT NOT NULL,
                    entity_key TEXT,
                    zone TEXT,
                    message TEXT NOT NULL,
                    frame_id TEXT
                );
                CREATE TABLE IF NOT EXISTS entity_ledger (
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    entity_key TEXT NOT NULL,
                    category TEXT NOT NULL,
                    visits INTEGER NOT NULL DEFAULT 1,
                    first_seen TEXT NOT NULL,
                    last_seen TEXT NOT NULL,
                    last_zone TEXT,
                    PRIMARY KEY (run_id, entity_key)
                );
                CREATE TABLE IF NOT EXISTS run_events (
                    event_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    severity TEXT,
                    message TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS scenario_results (
                    result_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    scenario_name TEXT NOT NULL,
                    check_name TEXT NOT NULL,
                    passed INTEGER NOT NULL,
                    details TEXT,
                    checked_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_frames_run_time
                    ON frame_index(run_id, timestamp);
                CREATE INDEX IF NOT EXISTS idx_alerts_run_time
                    ON alerts(run_id, timestamp);
                CREATE INDEX IF NOT EXISTS idx_events_run_time
                    ON run_events(run_id, timestamp);
                """
            )

    def create_run(
        self,
        *,
        source_mode: str,
        source_name: str | None,
        model_name: str | None,
        metadata: dict[str, Any] | None = None,
        run_id: str | None = None,
    ) -> str:
        run_id = run_id or f"RUN-{uuid4().hex[:10].upper()}"
        with self._connect() as db:
            db.execute(
                """INSERT INTO runs
                   (run_id, source_mode, source_name, model_name, status,
                    started_at, metadata_json)
                   VALUES (?, ?, ?, ?, 'running', ?, ?)""",
                (run_id, source_mode, source_name, model_name, _now(), _json(metadata or {})),
            )
        return run_id

    def complete_run(
        self, run_id: str, *, summary: str, metadata: dict[str, Any] | None = None
    ) -> None:
        with self._connect() as db:
            db.execute(
                """UPDATE runs SET status='completed', summary=?, completed_at=?,
                   metadata_json=? WHERE run_id=?""",
                (summary, _now(), _json(metadata or {}), run_id),
            )

    def fail_run(self, run_id: str, error: str) -> None:
        with self._connect() as db:
            db.execute(
                """UPDATE runs SET status='failed', summary=?, completed_at=?
                   WHERE run_id=?""",
                (error, _now(), run_id),
            )

    def add_frame(self, run_id: str, record: dict[str, Any]) -> None:
        frame_id = str(record["frame_id"])
        with self._connect() as db:
            db.execute(
                """INSERT OR REPLACE INTO frame_index
                   (frame_id, run_id, timestamp, caption, zone, altitude_m,
                    severity, entities_json, extraction_json, thumbnail_path)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    frame_id, run_id, str(record.get("timestamp", _now())),
                    record.get("caption"), record.get("zone"), record.get("altitude_m"),
                    record.get("severity"), _json(record.get("entities", [])),
                    _json(record), record.get("thumbnail_path"),
                ),
            )

    def add_alert(self, run_id: str, alert: dict[str, Any]) -> str:
        alert_id = str(alert.get("alert_id") or f"ALT-{uuid4().hex[:10].upper()}")
        with self._connect() as db:
            db.execute(
                """INSERT INTO alerts
                   (alert_id, run_id, timestamp, severity, zone, reason, frame_id, dedupe_key)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    alert_id, run_id, str(alert.get("timestamp", _now())),
                    str(alert.get("severity", "low")).lower(), alert.get("zone"),
                    str(alert.get("reason", "Rule finding")), alert.get("frame_id"),
                    alert.get("dedupe_key"),
                ),
            )
        return alert_id

    def acknowledge_alert(self, alert_id: str) -> None:
        with self._connect() as db:
            db.execute("UPDATE alerts SET acknowledged=1 WHERE alert_id=?", (alert_id,))

    def add_event(
        self, run_id: str, event_type: str, message: str,
        *, severity: str | None = None, details: dict[str, Any] | None = None,
    ) -> str:
        event_id = f"EVT-{uuid4().hex[:10].upper()}"
        with self._connect() as db:
            db.execute(
                """INSERT INTO run_events
                   (event_id, run_id, timestamp, event_type, severity, message, details_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (event_id, run_id, _now(), event_type, severity, message, _json(details or {})),
            )
        return event_id

    def list_runs(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM runs ORDER BY started_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(row) for row in rows]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return dict(row) if row else None

    def query_frames(self, run_id: str, search: str = "", zone: str = "") -> list[dict[str, Any]]:
        sql = "SELECT * FROM frame_index WHERE run_id=?"
        params: list[Any] = [run_id]
        if search:
            sql += " AND (caption LIKE ? OR entities_json LIKE ? OR frame_id LIKE ?)"
            term = f"%{search}%"
            params.extend([term, term, term])
        if zone and zone != "All":
            sql += " AND zone=?"
            params.append(zone)
        sql += " ORDER BY timestamp"
        with self._connect() as db:
            rows = db.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def list_alerts(self, run_id: str) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM alerts WHERE run_id=? ORDER BY timestamp DESC", (run_id,)
            ).fetchall()
        return [dict(row) for row in rows]

    def list_events(self, run_id: str) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM run_events WHERE run_id=? ORDER BY timestamp DESC", (run_id,)
            ).fetchall()
        return [dict(row) for row in rows]
