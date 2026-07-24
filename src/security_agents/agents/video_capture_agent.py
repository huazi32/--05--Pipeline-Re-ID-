from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import cv2

from security_agents.models import FrameMessage, ROI


class VideoCaptureAgent:
    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
    VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
    DEFAULT_START_TIME = datetime.fromisoformat("2026-07-20T09:00:00+08:00")

    def __init__(
        self,
        stream_path: str | Path,
        source_type: str = "auto",
        metadata_path: str | Path | None = None,
        frame_stride: int = 1,
    ) -> None:
        self.stream_path = Path(stream_path)
        self.source_type = source_type
        self.metadata_path = Path(metadata_path) if metadata_path else None
        self.frame_stride = max(1, int(frame_stride))

    def collect(self) -> list[FrameMessage]:
        source_type = self._resolve_source_type()
        if source_type == "json":
            return self._collect_from_json()
        if source_type == "image_dir":
            return self._collect_from_image_dir()
        if source_type == "video":
            return self._collect_from_video()
        raise ValueError(f"Unsupported source type: {source_type}")

    def _resolve_source_type(self) -> str:
        if self.source_type != "auto":
            return self.source_type
        if self.stream_path.is_dir():
            return "image_dir"
        if self.stream_path.suffix.lower() == ".json":
            return "json"
        if self.stream_path.suffix.lower() in self.VIDEO_EXTENSIONS:
            return "video"
        raise ValueError(f"Cannot infer source type for {self.stream_path}")

    def _collect_from_json(self) -> list[FrameMessage]:
        stream = json.loads(self.stream_path.read_text(encoding="utf-8"))
        messages: list[FrameMessage] = []
        for index, item in enumerate(stream, start=1):
            messages.append(
                self._build_message(
                    index=index,
                    camera_id=item["camera_id"],
                    scene=item["scene"],
                    timestamp=self._parse_timestamp(item.get("timestamp"), index),
                    frame_id=int(item["frame_id"]),
                    roi=item.get("roi", []),
                    observations=item.get("observations", []),
                    frame_path=f"frames/{item['camera_id']}/{item['frame_id']}.jpg",
                )
            )
        return messages

    def _collect_from_image_dir(self) -> list[FrameMessage]:
        metadata = self._load_metadata()
        default_camera_id = metadata.get("camera_id", self.stream_path.name)
        default_scene = metadata.get("scene", "construction_site")
        default_roi = metadata.get("roi", [])
        files_metadata = metadata.get("files", {})

        image_paths = sorted(
            path
            for path in self.stream_path.iterdir()
            if path.is_file() and path.suffix.lower() in self.IMAGE_EXTENSIONS
        )
        messages: list[FrameMessage] = []
        for index, path in enumerate(image_paths, start=1):
            item_meta = files_metadata.get(path.name, {})
            messages.append(
                self._build_message(
                    index=index,
                    camera_id=item_meta.get("camera_id", default_camera_id),
                    scene=item_meta.get("scene", default_scene),
                    timestamp=self._parse_timestamp(item_meta.get("timestamp"), index),
                    frame_id=int(item_meta.get("frame_id", index)),
                    roi=item_meta.get("roi", default_roi),
                    observations=item_meta.get("observations", []),
                    frame_path=str(path),
                )
            )
        return messages

    def _collect_from_video(self) -> list[FrameMessage]:
        metadata = self._load_metadata()
        default_camera_id = metadata.get("camera_id", self.stream_path.stem)
        default_scene = metadata.get("scene", "construction_site")
        default_roi = metadata.get("roi", [])
        frames_metadata = metadata.get("frames", {})

        capture = cv2.VideoCapture(str(self.stream_path))
        if not capture.isOpened():
            raise ValueError(f"Unable to open video file: {self.stream_path}")

        messages: list[FrameMessage] = []
        raw_index = 0
        collected_index = 0
        fps = capture.get(cv2.CAP_PROP_FPS) or 1.0
        if fps <= 0:
            fps = 1.0

        try:
            while True:
                ok, _frame = capture.read()
                if not ok:
                    break
                raw_index += 1
                if (raw_index - 1) % self.frame_stride != 0:
                    continue

                collected_index += 1
                item_meta = frames_metadata.get(str(raw_index), {})
                timestamp_value = item_meta.get("timestamp")
                if timestamp_value is None:
                    timestamp = self.DEFAULT_START_TIME + timedelta(seconds=(raw_index - 1) / fps)
                else:
                    timestamp = self._parse_timestamp(timestamp_value, collected_index)

                messages.append(
                    self._build_message(
                        index=collected_index,
                        camera_id=item_meta.get("camera_id", default_camera_id),
                        scene=item_meta.get("scene", default_scene),
                        timestamp=timestamp,
                        frame_id=int(item_meta.get("frame_id", raw_index)),
                        roi=item_meta.get("roi", default_roi),
                        observations=item_meta.get("observations", []),
                        frame_path=f"{self.stream_path}#frame={raw_index}",
                    )
                )
        finally:
            capture.release()
        return messages

    def _load_metadata(self) -> dict[str, Any]:
        path = self._resolve_metadata_path()
        if path is None or not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def _resolve_metadata_path(self) -> Path | None:
        if self.metadata_path is not None:
            return self.metadata_path
        if self.stream_path.is_dir():
            candidate = self.stream_path / "annotations.json"
            return candidate if candidate.exists() else None

        candidate = self.stream_path.with_suffix(".annotations.json")
        if candidate.exists():
            return candidate
        candidate = Path(f"{self.stream_path}.annotations.json")
        if candidate.exists():
            return candidate
        return None

    def _build_message(
        self,
        *,
        index: int,
        camera_id: str,
        scene: str,
        timestamp: datetime,
        frame_id: int,
        roi: list[dict[str, Any]],
        observations: list[dict[str, Any]],
        frame_path: str,
    ) -> FrameMessage:
        trace_id = f"evt-{camera_id}-{frame_id}-{index:04d}"
        rois = [ROI(name=item["name"], points=item["points"]) for item in roi]
        return FrameMessage(
            trace_id=trace_id,
            camera_id=camera_id,
            scene=scene,
            timestamp=timestamp,
            frame_id=frame_id,
            roi=rois,
            observations=observations,
            frame_path=frame_path,
            source_type=self._resolve_source_type_for_frame_path(frame_path),
            source_path=self._resolve_source_path(frame_path),
            source_frame_index=self._resolve_source_frame_index(frame_path),
        )

    def _parse_timestamp(self, value: str | None, index: int) -> datetime:
        if value:
            return datetime.fromisoformat(value)
        return self.DEFAULT_START_TIME + timedelta(seconds=index - 1)

    def _resolve_source_type_for_frame_path(self, frame_path: str) -> str:
        source_type = self._resolve_source_type()
        if source_type == "image_dir":
            return "image"
        return source_type

    def _resolve_source_path(self, frame_path: str) -> str:
        source_type = self._resolve_source_type()
        if source_type == "image_dir":
            return frame_path
        if source_type == "video":
            return str(self.stream_path)
        return str(self.stream_path)

    def _resolve_source_frame_index(self, frame_path: str) -> int | None:
        if self._resolve_source_type() != "video":
            return None
        marker = "#frame="
        if marker not in frame_path:
            return None
        return int(frame_path.rsplit(marker, 1)[1])
