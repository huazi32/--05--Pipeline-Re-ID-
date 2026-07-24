from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from security_agents.agents.alert_agent import AlertAgent
from security_agents.agents.detection_agent import DetectionAgent
from security_agents.agents.report_agent import ReportAgent
from security_agents.agents.video_capture_agent import VideoCaptureAgent
from security_agents.config import AppConfig
from security_agents.models import AlertMessage, DetectionMessage, ReportRecord
from security_agents.repository import EventRepository, RunRecord


@dataclass
class PipelineResult:
    run_id: str = ""
    frames_processed: int = 0
    detections_generated: int = 0
    alerts_generated: int = 0
    reports_generated: int = 0
    repository_path: str = ""
    alerts: list[AlertMessage] = field(default_factory=list)
    reports: list[ReportRecord] = field(default_factory=list)
    detection_messages: list[DetectionMessage] = field(default_factory=list)


class SecurityPipeline:
    def __init__(
        self,
        config: AppConfig,
        stream_path: str | Path,
        output_root: str | Path,
        source_type: str = "auto",
        metadata_path: str | Path | None = None,
        frame_stride: int = 1,
    ) -> None:
        self.config = config
        self.stream_path = str(stream_path)
        self.source_type = source_type
        self.output_root = Path(output_root)
        self.video_agent = VideoCaptureAgent(
            stream_path=stream_path,
            source_type=source_type,
            metadata_path=metadata_path,
            frame_stride=frame_stride,
        )
        self.detection_agent = DetectionAgent(config)
        self.alert_agent = AlertAgent(config)
        self.report_agent = ReportAgent(output_root)
        self.repository = EventRepository(self.output_root / "security_agent.db")

    def run(self) -> PipelineResult:
        run_id = f"run-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:8]}"
        started_at = datetime.now().astimezone().isoformat()
        self.repository.start_run(
            run_id=run_id,
            started_at=started_at,
            project_name=self.config.project_name,
            stream_path=self.stream_path,
            source_type=self.source_type,
            detector_backend=self.config.detector.backend,
            model_path=self.config.detector.model_path,
            output_root=str(self.output_root),
        )

        result = PipelineResult(run_id=run_id, repository_path=str(self.output_root / "security_agent.db"))
        try:
            for frame in self.video_agent.collect():
                result.frames_processed += 1
                detection_message = self.detection_agent.detect(frame)
                detection_message.snapshot_path = self.report_agent.render_detection_snapshot(detection_message)
                result.detection_messages.append(detection_message)
                result.detections_generated += len(detection_message.detections)

                alerts = self.alert_agent.evaluate(detection_message)
                result.alerts_generated += len(alerts)
                result.alerts.extend(alerts)

                for alert in alerts:
                    report = self.report_agent.archive(alert, detection_message)
                    self.repository.insert_alert_record(
                        run_id=run_id,
                        alert=alert,
                        detection_message=detection_message,
                        report=report,
                    )
                    result.reports_generated += 1
                    result.reports.append(report)
        finally:
            finished_at = datetime.now().astimezone().isoformat()
            self.repository.finish_run(
                RunRecord(
                    run_id=run_id,
                    started_at=started_at,
                    finished_at=finished_at,
                    project_name=self.config.project_name,
                    stream_path=self.stream_path,
                    source_type=self.source_type,
                    detector_backend=self.config.detector.backend,
                    model_path=self.config.detector.model_path,
                    frames_processed=result.frames_processed,
                    detections_generated=result.detections_generated,
                    alerts_generated=result.alerts_generated,
                    reports_generated=result.reports_generated,
                    output_root=str(self.output_root),
                )
            )
            self.detection_agent.close()
            self.report_agent.close()
        return result
