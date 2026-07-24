from __future__ import annotations

from contextlib import closing
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from security_agents.models import AlertMessage, DetectionMessage, ReportRecord


@dataclass
class RunRecord:
    run_id: str
    started_at: str
    finished_at: str
    project_name: str
    stream_path: str
    source_type: str
    detector_backend: str
    model_path: str | None
    frames_processed: int
    detections_generated: int
    alerts_generated: int
    reports_generated: int
    output_root: str


class EventRepository:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def start_run(
        self,
        *,
        run_id: str,
        started_at: str,
        project_name: str,
        stream_path: str,
        source_type: str,
        detector_backend: str,
        model_path: str | None,
        output_root: str,
    ) -> None:
        with closing(self._connect()) as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO runs (
                    run_id, started_at, finished_at, project_name, stream_path,
                    source_type, detector_backend, model_path,
                    frames_processed, detections_generated, alerts_generated, reports_generated, output_root
                ) VALUES (?, ?, '', ?, ?, ?, ?, ?, 0, 0, 0, 0, ?)
                """,
                (
                    run_id,
                    started_at,
                    project_name,
                    stream_path,
                    source_type,
                    detector_backend,
                    model_path,
                    output_root,
                ),
            )
            connection.commit()

    def finish_run(self, record: RunRecord) -> None:
        with closing(self._connect()) as connection:
            connection.execute(
                """
                UPDATE runs
                SET finished_at = ?, frames_processed = ?, detections_generated = ?,
                    alerts_generated = ?, reports_generated = ?, detector_backend = ?, model_path = ?
                WHERE run_id = ?
                """,
                (
                    record.finished_at,
                    record.frames_processed,
                    record.detections_generated,
                    record.alerts_generated,
                    record.reports_generated,
                    record.detector_backend,
                    record.model_path,
                    record.run_id,
                ),
            )
            connection.commit()

    def insert_alert_record(
        self,
        *,
        run_id: str,
        alert: AlertMessage,
        detection_message: DetectionMessage,
        report: ReportRecord,
    ) -> None:
        bbox_json = json.dumps(alert.bbox or [], ensure_ascii=False)
        with closing(self._connect()) as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO alerts (
                    alert_id, run_id, trace_id, camera_id, scene, frame_id, timestamp, event_type,
                    severity, status, detection_score, summary, snapshot_path, alert_image_path,
                    detection_image_path, report_path, created_at, bbox_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alert.alert_id,
                    run_id,
                    alert.trace_id,
                    alert.camera_id,
                    alert.scene,
                    alert.frame_id,
                    alert.timestamp.isoformat(),
                    alert.event_type,
                    alert.severity,
                    alert.status,
                    alert.detection_score,
                    alert.summary,
                    report.snapshot_path,
                    report.alert_image_path,
                    report.metadata.get("detection_image_path", ""),
                    report.record_path,
                    report.created_at.isoformat(),
                    bbox_json,
                ),
            )
            connection.commit()

    def fetch_dashboard_snapshot(self, limit: int = 100) -> dict[str, Any]:
        with closing(self._connect()) as connection:
            totals_row = connection.execute(
                """
                SELECT
                    COUNT(*) AS alerts,
                    COUNT(DISTINCT run_id) AS runs,
                    COUNT(DISTINCT camera_id) AS cameras
                FROM alerts
                """
            ).fetchone()

            runs = connection.execute(
                """
                SELECT run_id, started_at, finished_at, stream_path, source_type, detector_backend,
                       frames_processed, detections_generated, alerts_generated, reports_generated
                FROM runs
                ORDER BY started_at DESC
                LIMIT 20
                """
            ).fetchall()

            alerts = connection.execute(
                """
                SELECT alert_id, run_id, camera_id, scene, timestamp, event_type, severity, status,
                       detection_score, summary, alert_image_path, detection_image_path, report_path, snapshot_path
                FROM alerts
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

            event_breakdown = connection.execute(
                """
                SELECT event_type, COUNT(*) AS count
                FROM alerts
                GROUP BY event_type
                ORDER BY count DESC, event_type ASC
                """
            ).fetchall()

        return {
            "totals": {
                "alerts": totals_row["alerts"] if totals_row else 0,
                "runs": totals_row["runs"] if totals_row else 0,
                "cameras": totals_row["cameras"] if totals_row else 0,
            },
            "runs": [dict(row) for row in runs],
            "alerts": [dict(row) for row in alerts],
            "event_breakdown": [dict(row) for row in event_breakdown],
        }

    def _init_schema(self) -> None:
        with closing(self._connect()) as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    finished_at TEXT NOT NULL DEFAULT '',
                    project_name TEXT NOT NULL,
                    stream_path TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    detector_backend TEXT NOT NULL,
                    model_path TEXT,
                    frames_processed INTEGER NOT NULL DEFAULT 0,
                    detections_generated INTEGER NOT NULL DEFAULT 0,
                    alerts_generated INTEGER NOT NULL DEFAULT 0,
                    reports_generated INTEGER NOT NULL DEFAULT 0,
                    output_root TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    trace_id TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    scene TEXT NOT NULL,
                    frame_id INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    status TEXT NOT NULL,
                    detection_score REAL NOT NULL,
                    summary TEXT NOT NULL,
                    snapshot_path TEXT NOT NULL,
                    alert_image_path TEXT NOT NULL,
                    detection_image_path TEXT NOT NULL,
                    report_path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    bbox_json TEXT NOT NULL,
                    FOREIGN KEY(run_id) REFERENCES runs(run_id)
                );

                CREATE INDEX IF NOT EXISTS idx_alerts_timestamp ON alerts(timestamp DESC);
                CREATE INDEX IF NOT EXISTS idx_alerts_event_type ON alerts(event_type);
                CREATE INDEX IF NOT EXISTS idx_alerts_camera_id ON alerts(camera_id);
                CREATE INDEX IF NOT EXISTS idx_alerts_run_id ON alerts(run_id);
                """
            )
            connection.commit()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection
