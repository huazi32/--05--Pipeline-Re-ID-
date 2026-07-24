from __future__ import annotations

import importlib
import os
from pathlib import Path
from typing import Any

import cv2

from security_agents.config import AppConfig
from security_agents.models import Detection, DetectionMessage, FrameMessage


class DetectionAgent:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.detector = config.detector
        self._model: Any = None
        self._video_captures: dict[str, cv2.VideoCapture] = {}
        self._model_report: dict[str, Any] | None = None

        if self.detector.backend == "ultralytics" and not self.detector.model_path:
            raise ValueError("Ultralytics backend requires detector.model_path.")

    def detect(self, frame: FrameMessage) -> DetectionMessage:
        detections = self._detect_raw(frame)
        snapshot_path = f"snapshots/{frame.camera_id}_{frame.frame_id}.txt"
        return DetectionMessage(
            trace_id=frame.trace_id,
            camera_id=frame.camera_id,
            scene=frame.scene,
            timestamp=frame.timestamp,
            frame_id=frame.frame_id,
            detections=detections,
            snapshot_path=snapshot_path,
            source_type=frame.source_type,
            source_path=frame.source_path,
            source_frame_index=frame.source_frame_index,
        )

    def close(self) -> None:
        for capture in self._video_captures.values():
            capture.release()
        self._video_captures.clear()

    def inspect_model_compatibility(self) -> dict[str, Any]:
        if not self._use_ultralytics():
            return {
                "backend": self.detector.backend,
                "compatible": True,
                "reason": "metadata backend does not require model compatibility checks",
            }

        if self._model_report is not None:
            return self._model_report

        model = self._get_model()
        names = getattr(model.model, "names", None) or getattr(model, "names", None) or {}
        normalized_names = [str(name).strip().lower().replace(" ", "_") for name in names.values()]

        normalized_person = self._normalized_labels(self.detector.person_labels or [])
        normalized_helmet = self._normalized_labels(self.detector.helmet_labels or [])
        normalized_no_helmet = self._normalized_labels(self.detector.no_helmet_labels or [])

        has_person = any(label in normalized_names for label in normalized_person)
        has_helmet = any(label in normalized_names for label in normalized_helmet)
        has_no_helmet = any(label in normalized_names for label in normalized_no_helmet)
        can_infer = has_person and has_helmet
        compatible = has_no_helmet or can_infer

        if has_no_helmet:
            reason = "model directly provides no-helmet class"
        elif can_infer:
            reason = "model provides both person and helmet classes, so no-helmet can be inferred"
        elif has_person:
            reason = "model only provides person-related labels and cannot determine helmet status"
        else:
            reason = "model does not expose the labels needed for helmet detection"

        self._model_report = {
            "backend": self.detector.backend,
            "model_path": self.detector.model_path,
            "compatible": compatible,
            "has_person": has_person,
            "has_helmet": has_helmet,
            "has_no_helmet": has_no_helmet,
            "can_infer_no_helmet": can_infer,
            "labels": normalized_names,
            "reason": reason,
        }
        return self._model_report

    def _detect_raw(self, frame: FrameMessage) -> list[Detection]:
        if self._use_ultralytics():
            return self._detect_with_ultralytics(frame)
        return self._detect_from_metadata(frame)

    def _use_ultralytics(self) -> bool:
        if self.detector.backend == "metadata":
            return False
        if self.detector.backend == "ultralytics":
            return True
        return bool(self.detector.model_path)

    def _detect_from_metadata(self, frame: FrameMessage) -> list[Detection]:
        return [
            Detection(
                class_name=item["class"],
                bbox=item["bbox"],
                score=float(item["score"]),
            )
            for item in frame.observations
        ]

    def _detect_with_ultralytics(self, frame: FrameMessage) -> list[Detection]:
        image = self._load_frame_image(frame)
        if image is None:
            raise ValueError(f"Unable to load frame image for detection: {frame.frame_path}")

        report = self.inspect_model_compatibility()
        if not report["compatible"] and not self.detector.allow_incompatible_model:
            raise ValueError(
                "Incompatible model for helmet detection. "
                f"Reason: {report['reason']}. "
                "Please provide a model with `helmet` and `person` labels, or a direct `no_helmet` label."
            )

        model = self._get_model()
        results = model.predict(
            source=image,
            conf=self.detector.confidence,
            device=self.detector.device,
            verbose=False,
        )
        if not results:
            return []
        raw_detections = self._convert_ultralytics_result(results[0])
        return self._derive_no_helmet_events(raw_detections, report)

    def _get_model(self):
        if self._model is not None:
            return self._model

        config_dir = Path.cwd() / ".ultralytics"
        config_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))

        ultralytics_module = importlib.import_module("ultralytics")
        yolo_cls = getattr(ultralytics_module, "YOLO")
        self._model = yolo_cls(self.detector.model_path)
        return self._model

    def _convert_ultralytics_result(self, result: Any) -> list[Detection]:
        names = result.names
        detections: list[Detection] = []
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            raw_label = str(names[class_id]).strip().lower().replace(" ", "_")
            normalized = self._normalize_label(raw_label)
            if normalized is None:
                continue
            bbox = [int(value) for value in box.xyxy[0].tolist()]
            score = float(box.conf[0].item())
            detections.append(
                Detection(
                    class_name=normalized,
                    bbox=bbox,
                    score=score,
                )
            )
        return detections

    def _normalize_label(self, raw_label: str) -> str | None:
        if raw_label in self._normalized_labels(self.detector.no_helmet_labels or []):
            return "person_without_helmet"
        if raw_label in self._normalized_labels(self.detector.person_labels or []):
            return "person"
        if raw_label in self._normalized_labels(self.detector.helmet_labels or []):
            return "helmet"
        return None

    def _derive_no_helmet_events(self, detections: list[Detection], report: dict[str, Any]) -> list[Detection]:
        if any(item.class_name == "person_without_helmet" for item in detections):
            return detections
        if not report.get("can_infer_no_helmet", False):
            return detections

        persons = [item for item in detections if item.class_name == "person"]
        helmets = [item for item in detections if item.class_name == "helmet"]
        derived = list(detections)
        for person in persons:
            if not self._person_has_matching_helmet(person, helmets):
                derived.append(
                    Detection(
                        class_name="person_without_helmet",
                        bbox=person.bbox,
                        score=person.score,
                    )
                )
        return derived

    def _person_has_matching_helmet(self, person: Detection, helmets: list[Detection]) -> bool:
        px1, py1, px2, py2 = person.bbox
        width = max(1, px2 - px1)
        height = max(1, py2 - py1)
        head_bottom = py1 + int(height * 0.4)
        left_bound = px1 - int(width * 0.1)
        right_bound = px2 + int(width * 0.1)

        for helmet in helmets:
            hx1, hy1, hx2, hy2 = helmet.bbox
            cx = (hx1 + hx2) / 2
            cy = (hy1 + hy2) / 2
            if left_bound <= cx <= right_bound and py1 <= cy <= head_bottom:
                return True
        return False

    def _load_frame_image(self, frame: FrameMessage):
        if frame.source_type == "image" and frame.source_path:
            return cv2.imread(frame.source_path)
        if frame.source_type == "video" and frame.source_path and frame.source_frame_index is not None:
            capture = self._get_video_capture(frame.source_path)
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame.source_frame_index - 1)
            ok, image = capture.read()
            if ok:
                return image
            return None
        if frame.source_path and Path(frame.source_path).exists():
            return cv2.imread(frame.source_path)
        return None

    def _get_video_capture(self, source_path: str) -> cv2.VideoCapture:
        capture = self._video_captures.get(source_path)
        if capture is None or not capture.isOpened():
            capture = cv2.VideoCapture(source_path)
            self._video_captures[source_path] = capture
        return capture

    def _normalized_labels(self, labels: list[str]) -> set[str]:
        return {label.strip().lower().replace(" ", "_") for label in labels}
