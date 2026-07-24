from __future__ import annotations

import json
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

from security_agents.dashboard_data import collect_dashboard_data
from security_agents.models import AlertMessage, Detection, DetectionMessage, ReportRecord
from security_agents.repository import EventRepository, RunRecord


class DashboardDataTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="dashboard-data-"))
        self.output_dir = self.temp_dir / "output"
        (self.output_dir / "daily").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "reports" / "2026-07-20").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "detections").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "alerts").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "snapshots").mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_collect_dashboard_data_reads_reports_and_images(self) -> None:
        daily_path = self.output_dir / "daily" / "daily-2026-07-20.json"
        daily_path.write_text(
            json.dumps(
                {
                    "daily_summary_key": "daily-2026-07-20",
                    "alerts": 1,
                    "by_event_type": {"person_without_helmet": 1},
                    "cameras": ["cam-01"],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        detection_image = self.output_dir / "detections" / "cam-01_000001.jpg"
        detection_image.write_bytes(b"fake-jpg")
        alert_image = self.output_dir / "alerts" / "alert-20260720-0001.jpg"
        alert_image.write_bytes(b"fake-jpg")
        snapshot_file = self.output_dir / "snapshots" / "alert-20260720-0001.txt"
        snapshot_file.write_text("snapshot", encoding="utf-8")

        report_path = self.output_dir / "reports" / "2026-07-20" / "alert-20260720-0001.json"
        report_path.write_text(
            json.dumps(
                {
                    "alert": {
                        "alert_id": "alert-20260720-0001",
                        "event_type": "person_without_helmet",
                        "camera_id": "cam-01",
                        "scene": "construction_site",
                        "severity": "high",
                        "status": "notified",
                        "timestamp": "2026-07-20T09:00:00+08:00",
                        "summary": "test summary",
                        "detection_score": 0.72,
                    },
                    "report": {
                        "alert_image_path": str(alert_image),
                        "snapshot_path": str(snapshot_file),
                        "metadata": {
                            "detection_image_path": str(detection_image),
                        },
                    },
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        payload = collect_dashboard_data(self.output_dir)

        self.assertEqual(payload["totals"]["alerts"], 1)
        self.assertEqual(len(payload["daily_summaries"]), 1)
        self.assertEqual(len(payload["alerts"]), 1)
        self.assertEqual(payload["alerts"][0]["alert_image_path"], "/output/alerts/alert-20260720-0001.jpg")
        self.assertEqual(payload["alerts"][0]["detection_image_path"], "/output/detections/cam-01_000001.jpg")

    def test_collect_dashboard_data_reads_repository_snapshot(self) -> None:
        repository = EventRepository(self.output_dir / "security_agent.db")
        now = datetime.now().astimezone()
        run_id = "run-dashboard-001"

        repository.start_run(
            run_id=run_id,
            started_at=now.isoformat(),
            project_name="dashboard-project",
            stream_path="sample_media/real_demo/tiles",
            source_type="image_dir",
            detector_backend="ultralytics",
            model_path="models/iam-tsr-yolov8n-helmet-detection/best.pt",
            output_root=str(self.output_dir),
        )

        detection_message = DetectionMessage(
            trace_id="trace-001",
            camera_id="tiles",
            scene="construction_site",
            timestamp=now,
            frame_id=1,
            detections=[Detection(class_name="person_without_helmet", bbox=[8, 16, 64, 96], score=0.81)],
            snapshot_path=str(self.output_dir / "detections" / "tiles_000001.jpg"),
        )
        alert = AlertMessage(
            alert_id="alert-dashboard-001",
            trace_id="trace-001",
            camera_id="tiles",
            scene="construction_site",
            frame_id=1,
            timestamp=now,
            event_type="person_without_helmet",
            severity="high",
            status="notified",
            notify_channels=["console"],
            summary="worker missing helmet",
            detection_score=0.81,
            snapshot_path=str(self.output_dir / "snapshots" / "alert-dashboard-001.txt"),
            bbox=[8, 16, 64, 96],
        )
        report = ReportRecord(
            report_id="report-dashboard-001",
            alert_id="alert-dashboard-001",
            event_type="person_without_helmet",
            camera_id="tiles",
            scene="construction_site",
            created_at=now,
            record_path=str(self.output_dir / "reports" / "2026-07-20" / "alert-dashboard-001.json"),
            snapshot_path=str(self.output_dir / "snapshots" / "alert-dashboard-001.txt"),
            daily_summary_key="daily-2026-07-20",
            alert_image_path=str(self.output_dir / "alerts" / "alert-dashboard-001.jpg"),
            metadata={"detection_image_path": str(self.output_dir / "detections" / "tiles_000001.jpg")},
        )

        repository.insert_alert_record(
            run_id=run_id,
            alert=alert,
            detection_message=detection_message,
            report=report,
        )
        repository.finish_run(
            RunRecord(
                run_id=run_id,
                started_at=now.isoformat(),
                finished_at=now.isoformat(),
                project_name="dashboard-project",
                stream_path="sample_media/real_demo/tiles",
                source_type="image_dir",
                detector_backend="ultralytics",
                model_path="models/iam-tsr-yolov8n-helmet-detection/best.pt",
                frames_processed=16,
                detections_generated=3,
                alerts_generated=1,
                reports_generated=1,
                output_root=str(self.output_dir),
            )
        )

        payload = collect_dashboard_data(self.output_dir)

        self.assertEqual(payload["totals"]["runs"], 1)
        self.assertEqual(payload["totals"]["cameras"], 1)
        self.assertEqual(payload["runs"][0]["run_id"], run_id)
        self.assertEqual(payload["event_breakdown"][0]["event_type"], "person_without_helmet")
        self.assertEqual(payload["alerts"][0]["record_path"], "/output/reports/2026-07-20/alert-dashboard-001.json")


if __name__ == "__main__":
    unittest.main()
