from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from security_agents.models import AlertMessage, DetectionMessage, ReportRecord
from security_agents.visualization import VisualizationService


class ReportAgent:
    def __init__(self, output_root: str | Path) -> None:
        self.output_root = Path(output_root)
        self.report_dir = self.output_root / "reports"
        self.daily_dir = self.output_root / "daily"
        self.snapshot_dir = self.output_root / "snapshots"
        self.report_dir.mkdir(parents=True, exist_ok=True)
        self.daily_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.visualizer = VisualizationService(output_root)
        self._daily_stats: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"alerts": 0, "by_event_type": defaultdict(int), "cameras": set()}
        )

    def close(self) -> None:
        self.visualizer.close()

    def render_detection_snapshot(self, detection_message: DetectionMessage) -> str:
        return self.visualizer.render_detection(detection_message)

    def archive(self, alert: AlertMessage, detection_message: DetectionMessage) -> ReportRecord:
        day_key = alert.timestamp.strftime("daily-%Y-%m-%d")
        day_folder = self.report_dir / alert.timestamp.strftime("%Y-%m-%d")
        day_folder.mkdir(parents=True, exist_ok=True)

        alert_image_path = self.visualizer.render_alert(alert, detection_message)
        snapshot_path = self.snapshot_dir / f"{alert.alert_id}.txt"
        snapshot_path.write_text(
            "\n".join(
                [
                    "Security agent alert snapshot",
                    f"alert_id={alert.alert_id}",
                    f"camera_id={alert.camera_id}",
                    f"event_type={alert.event_type}",
                    f"frame_id={alert.frame_id}",
                    f"score={alert.detection_score}",
                    f"detection_image={detection_message.snapshot_path}",
                    f"alert_image={alert_image_path}",
                ]
            ),
            encoding="utf-8",
        )

        record_path = day_folder / f"{alert.alert_id}.json"
        record = ReportRecord(
            report_id=f"rpt-{alert.alert_id}",
            alert_id=alert.alert_id,
            event_type=alert.event_type,
            camera_id=alert.camera_id,
            scene=alert.scene,
            created_at=datetime.now().astimezone(),
            record_path=str(record_path),
            snapshot_path=str(snapshot_path),
            alert_image_path=str(alert_image_path),
            daily_summary_key=day_key,
            metadata={
                "trace_id": alert.trace_id,
                "severity": alert.severity,
                "status": alert.status,
                "summary": alert.summary,
                "detection_image_path": detection_message.snapshot_path,
            },
        )
        record_path.write_text(
            json.dumps(
                {
                    "alert": alert.to_dict(),
                    "report": record.to_dict(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        stats = self._daily_stats[day_key]
        stats["alerts"] += 1
        stats["by_event_type"][alert.event_type] += 1
        stats["cameras"].add(alert.camera_id)

        self._flush_daily_summary(day_key)
        return record

    def _flush_daily_summary(self, day_key: str) -> None:
        stats = self._daily_stats[day_key]
        summary_path = self.daily_dir / f"{day_key}.json"
        payload = {
            "daily_summary_key": day_key,
            "alerts": stats["alerts"],
            "by_event_type": dict(stats["by_event_type"]),
            "cameras": sorted(stats["cameras"]),
        }
        summary_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
