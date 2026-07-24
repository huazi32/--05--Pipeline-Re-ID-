from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from security_agents.models import AlertMessage, DetectionMessage


class VisualizationService:
    def __init__(self, output_root: str | Path) -> None:
        self.output_root = Path(output_root)
        self.detection_dir = self.output_root / "detections"
        self.alert_dir = self.output_root / "alerts"
        self.detection_dir.mkdir(parents=True, exist_ok=True)
        self.alert_dir.mkdir(parents=True, exist_ok=True)
        self._video_captures: dict[str, cv2.VideoCapture] = {}

    def close(self) -> None:
        for capture in self._video_captures.values():
            capture.release()
        self._video_captures.clear()

    def render_detection(self, detection_message: DetectionMessage) -> str:
        image = self._load_source_image(detection_message)
        if image is None:
            image = self._build_fallback_canvas(detection_message)
        canvas = image.copy()

        for detection in detection_message.detections:
            color = self._color_for_class(detection.class_name)
            x1, y1, x2, y2 = detection.bbox
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            label = f"{detection.class_name} {detection.score:.2f}"
            self._draw_label(canvas, label, x1, y1, color)

        self._draw_footer(
            canvas,
            [
                f"camera={detection_message.camera_id}",
                f"scene={detection_message.scene}",
                f"frame={detection_message.frame_id}",
                f"detections={len(detection_message.detections)}",
            ],
        )
        output_path = self.detection_dir / f"{detection_message.camera_id}_{detection_message.frame_id:06d}.jpg"
        cv2.imwrite(str(output_path), canvas)
        return str(output_path)

    def render_alert(self, alert: AlertMessage, detection_message: DetectionMessage) -> str:
        base_image = cv2.imread(detection_message.snapshot_path)
        if base_image is None:
            base_image = self._load_source_image(detection_message)
        if base_image is None:
            base_image = self._build_fallback_canvas(detection_message)
        canvas = base_image.copy()

        if alert.bbox:
            x1, y1, x2, y2 = alert.bbox
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), 3)
            self._draw_label(canvas, f"ALERT {alert.event_type} {alert.detection_score:.2f}", x1, y1, (0, 0, 255))

        self._draw_footer(
            canvas,
            [
                f"alert_id={alert.alert_id}",
                f"event={alert.event_type}",
                f"camera={alert.camera_id}",
                f"severity={alert.severity}",
            ],
            background=(245, 245, 255),
        )
        output_path = self.alert_dir / f"{alert.alert_id}.jpg"
        cv2.imwrite(str(output_path), canvas)
        return str(output_path)

    def _load_source_image(self, detection_message: DetectionMessage):
        source_type = detection_message.source_type
        source_path = detection_message.source_path
        if not source_path:
            return None
        if source_type == "image" and Path(source_path).exists():
            return cv2.imread(source_path)
        if source_type == "video" and detection_message.source_frame_index is not None:
            capture = self._get_video_capture(source_path)
            capture.set(cv2.CAP_PROP_POS_FRAMES, detection_message.source_frame_index - 1)
            ok, image = capture.read()
            if ok:
                return image
            return None
        if Path(source_path).exists():
            return cv2.imread(source_path)
        return None

    def _get_video_capture(self, source_path: str) -> cv2.VideoCapture:
        capture = self._video_captures.get(source_path)
        if capture is None or not capture.isOpened():
            capture = cv2.VideoCapture(source_path)
            self._video_captures[source_path] = capture
        return capture

    def _build_fallback_canvas(self, detection_message: DetectionMessage):
        canvas = np.full((720, 1280, 3), 245, dtype=np.uint8)
        title_lines = [
            "Security Agent Detection Snapshot",
            f"camera_id={detection_message.camera_id}",
            f"scene={detection_message.scene}",
            f"frame_id={detection_message.frame_id}",
            f"timestamp={detection_message.timestamp.isoformat()}",
        ]
        y = 70
        for line in title_lines:
            cv2.putText(canvas, line, (60, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (50, 50, 50), 2, cv2.LINE_AA)
            y += 52
        return canvas

    def _draw_label(self, image, label: str, x: int, y: int, color: tuple[int, int, int]) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.6
        thickness = 2
        (text_w, text_h), baseline = cv2.getTextSize(label, font, scale, thickness)
        box_y1 = max(0, y - text_h - baseline - 10)
        box_y2 = max(text_h + baseline + 10, y)
        cv2.rectangle(image, (x, box_y1), (x + text_w + 14, box_y2), color, -1)
        cv2.putText(image, label, (x + 7, box_y2 - 7), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

    def _draw_footer(
        self,
        image,
        lines: list[str],
        background: tuple[int, int, int] = (250, 250, 250),
    ) -> None:
        height = 34 * len(lines) + 24
        y1 = image.shape[0] - height
        cv2.rectangle(image, (0, y1), (image.shape[1], image.shape[0]), background, -1)
        y = y1 + 30
        for line in lines:
            cv2.putText(image, line, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 2, cv2.LINE_AA)
            y += 30

    def _color_for_class(self, class_name: str) -> tuple[int, int, int]:
        palette = {
            "person_without_helmet": (40, 40, 220),
            "helmet": (30, 170, 70),
            "person": (220, 140, 20),
        }
        return palette.get(class_name, (90, 90, 90))
