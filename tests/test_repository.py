from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from security_agents.models import AlertMessage, DetectionMessage, Detection, ReportRecord
from security_agents.repository import EventRepository, RunRecord


class RepositoryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="security-repo-"))
        self.db_path = self.temp_dir / "security_agent.db"
        self.repository = EventRepository(self.db_path)

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_repository_persists_run_and_alert(self) -> None:
        run_id = "run-test-001"
        now = datetime.now().astimezone()
        self.repository.start_run(
            run_id=run_id,
            started_at=now.isoformat(),
            project_name="test-project",
            stream_path="sample.json",
            source_type="json",
            detector_backend="metadata",
            model_path=None,
            output_root=str(self.temp_dir),
        )
        detection_message = DetectionMessage(
            trace_id="evt-001",
            camera_id="cam-01",
            scene="construction_site",
            timestamp=now,
            frame_id=1,
            detections=[Detection(class_name="person_without_helmet", bbox=[1, 2, 3, 4], score=0.95)],
            snapshot_path=str(self.temp_dir / "detection.jpg"),
        )
        alert = AlertMessage(
            alert_id="alert-001",
            trace_id="evt-001",
            camera_id="cam-01",
            scene="construction_site",
            frame_id=1,
            timestamp=now,
            event_type="person_without_helmet",
            severity="high",
            status="notified",
            notify_channels=["console"],
            summary="test alert",
            detection_score=0.95,
            snapshot_path=str(self.temp_dir / "snapshot.txt"),
            bbox=[1, 2, 3, 4],
        )
        report = ReportRecord(
            report_id="rpt-001",
            alert_id="alert-001",
            event_type="person_without_helmet",
            camera_id="cam-01",
            scene="construction_site",
            created_at=now,
            record_path=str(self.temp_dir / "report.json"),
            snapshot_path=str(self.temp_dir / "snapshot.txt"),
            daily_summary_key="daily-2026-07-20",
            alert_image_path=str(self.temp_dir / "alert.jpg"),
            metadata={"detection_image_path": str(self.temp_dir / "detection.jpg")},
        )

        self.repository.insert_alert_record(
            run_id=run_id,
            alert=alert,
            detection_message=detection_message,
            report=report,
        )
        self.repository.finish_run(
            RunRecord(
                run_id=run_id,
                started_at=now.isoformat(),
                finished_at=now.isoformat(),
                project_name="test-project",
                stream_path="sample.json",
                source_type="json",
                detector_backend="metadata",
                model_path=None,
                frames_processed=1,
                detections_generated=1,
                alerts_generated=1,
                reports_generated=1,
                output_root=str(self.temp_dir),
            )
        )

        snapshot = self.repository.fetch_dashboard_snapshot()
        self.assertEqual(snapshot["totals"]["alerts"], 1)
        self.assertEqual(snapshot["totals"]["runs"], 1)
        self.assertEqual(snapshot["alerts"][0]["camera_id"], "cam-01")
        self.assertEqual(snapshot["event_breakdown"][0]["event_type"], "person_without_helmet")
