from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class ROI:
    name: str
    points: list[list[int]]


@dataclass
class Detection:
    class_name: str
    bbox: list[int]
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "class": self.class_name,
            "bbox": self.bbox,
            "score": self.score,
        }


@dataclass
class FrameMessage:
    trace_id: str
    camera_id: str
    scene: str
    timestamp: datetime
    frame_id: int
    roi: list[ROI]
    observations: list[dict[str, Any]]
    frame_path: str
    source_type: str = "json"
    source_path: str | None = None
    source_frame_index: int | None = None


@dataclass
class DetectionMessage:
    trace_id: str
    camera_id: str
    scene: str
    timestamp: datetime
    frame_id: int
    detections: list[Detection]
    snapshot_path: str
    source_type: str = "json"
    source_path: str | None = None
    source_frame_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "camera_id": self.camera_id,
            "scene": self.scene,
            "timestamp": self.timestamp.isoformat(),
            "frame_id": self.frame_id,
            "detections": [item.to_dict() for item in self.detections],
            "snapshot_path": self.snapshot_path,
        }


@dataclass
class AlertMessage:
    alert_id: str
    trace_id: str
    camera_id: str
    scene: str
    frame_id: int
    timestamp: datetime
    event_type: str
    severity: str
    status: str
    notify_channels: list[str]
    summary: str
    detection_score: float
    snapshot_path: str
    bbox: list[int] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["timestamp"] = self.timestamp.isoformat()
        return payload


@dataclass
class ReportRecord:
    report_id: str
    alert_id: str
    event_type: str
    camera_id: str
    scene: str
    created_at: datetime
    record_path: str
    snapshot_path: str
    daily_summary_key: str
    alert_image_path: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["created_at"] = self.created_at.isoformat()
        return payload
