from __future__ import annotations

from datetime import datetime

from security_agents.config import AppConfig
from security_agents.models import AlertMessage, DetectionMessage


class AlertAgent:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._last_triggered_at: dict[tuple[str, str], datetime] = {}
        self._alert_counter = 0

    def evaluate(self, detection_message: DetectionMessage) -> list[AlertMessage]:
        alerts: list[AlertMessage] = []
        for detection in detection_message.detections:
            rule = self.config.get_rule(detection.class_name)
            if rule is None or not rule.enabled:
                continue
            if detection_message.scene != rule.scene:
                continue
            if detection_message.scene not in self.config.supported_scenes:
                continue
            if detection.score < rule.min_score:
                continue

            dedupe_key = (detection_message.camera_id, detection.class_name)
            last_triggered_at = self._last_triggered_at.get(dedupe_key)
            if last_triggered_at is not None:
                delta = (detection_message.timestamp - last_triggered_at).total_seconds()
                if delta < self.config.suppression_window_seconds:
                    continue

            self._alert_counter += 1
            alert = AlertMessage(
                alert_id=f"alert-{detection_message.timestamp:%Y%m%d}-{self._alert_counter:04d}",
                trace_id=detection_message.trace_id,
                camera_id=detection_message.camera_id,
                scene=detection_message.scene,
                frame_id=detection_message.frame_id,
                timestamp=detection_message.timestamp,
                event_type=detection.class_name,
                severity=rule.severity,
                status="notified",
                notify_channels=["console"],
                summary=f"{detection_message.camera_id} detected {detection.class_name}, frame={detection_message.frame_id}",
                detection_score=detection.score,
                snapshot_path=detection_message.snapshot_path,
                bbox=detection.bbox,
            )
            self._last_triggered_at[dedupe_key] = detection_message.timestamp
            alerts.append(alert)
        return alerts
