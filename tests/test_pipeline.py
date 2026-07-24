from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from security_agents.config import AppConfig
from security_agents.agents.detection_agent import DetectionAgent
from security_agents.pipeline import SecurityPipeline


class SecurityPipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="security-agents-"))

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_mvp_pipeline_generates_deduped_alerts(self) -> None:
        config = self._load_metadata_config()
        pipeline = SecurityPipeline(
            config=config,
            stream_path=ROOT / "sample_data" / "stream.json",
            output_root=self.temp_dir,
        )

        result = pipeline.run()

        self.assertEqual(result.frames_processed, 5)
        self.assertEqual(result.alerts_generated, 2)
        self.assertEqual(result.reports_generated, 2)
        self.assertEqual(result.alerts[0].event_type, "person_without_helmet")
        self.assertEqual(result.alerts[1].event_type, "person_without_helmet")

        summary_path = self.temp_dir / "daily" / "daily-2026-07-20.json"
        self.assertTrue(summary_path.exists())
        report_dir = self.temp_dir / "reports" / "2026-07-20"
        self.assertEqual(len(list(report_dir.glob("*.json"))), 2)
        detection_dir = self.temp_dir / "detections"
        self.assertGreaterEqual(len(list(detection_dir.glob("*.jpg"))), 1)
        alert_dir = self.temp_dir / "alerts"
        self.assertEqual(len(list(alert_dir.glob("*.jpg"))), 2)

    def test_image_directory_source_generates_alert(self) -> None:
        media_dir = self.temp_dir / "images"
        media_dir.mkdir(parents=True, exist_ok=True)
        self._write_image(media_dir / "frame_0001.png", (40, 120, 180))
        self._write_image(media_dir / "frame_0002.png", (180, 90, 40))
        annotations = {
            "camera_id": "cam-dir-01",
            "scene": "construction_site",
            "files": {
                "frame_0001.png": {
                    "timestamp": "2026-07-20T10:00:00+08:00",
                    "observations": [],
                },
                "frame_0002.png": {
                    "timestamp": "2026-07-20T10:01:10+08:00",
                    "observations": [
                        {
                            "class": "person_without_helmet",
                            "bbox": [100, 120, 240, 300],
                            "score": 0.96,
                        }
                    ],
                },
            },
        }
        (media_dir / "annotations.json").write_text(json.dumps(annotations, ensure_ascii=False, indent=2), encoding="utf-8")

        config = self._load_metadata_config()
        pipeline = SecurityPipeline(
            config=config,
            stream_path=media_dir,
            output_root=self.temp_dir / "image_output",
            source_type="image_dir",
        )
        result = pipeline.run()

        self.assertEqual(result.frames_processed, 2)
        self.assertEqual(result.alerts_generated, 1)
        self.assertEqual(result.alerts[0].camera_id, "cam-dir-01")
        self.assertTrue((self.temp_dir / "image_output" / "alerts" / f"{result.alerts[0].alert_id}.jpg").exists())

    def test_video_source_generates_alert(self) -> None:
        video_path = self.temp_dir / "demo.avi"
        self._write_video(
            video_path,
            colors=[(20, 20, 20), (30, 140, 210), (100, 180, 50)],
        )
        annotations = {
            "camera_id": "cam-video-01",
            "scene": "construction_site",
            "frames": {
                "1": {
                    "timestamp": "2026-07-20T11:00:00+08:00",
                    "observations": [],
                },
                "2": {
                    "timestamp": "2026-07-20T11:01:30+08:00",
                    "observations": [
                        {
                            "class": "person_without_helmet",
                            "bbox": [90, 90, 220, 280],
                            "score": 0.94,
                        }
                    ],
                },
                "3": {
                    "timestamp": "2026-07-20T11:01:50+08:00",
                    "observations": [
                        {
                            "class": "person_without_helmet",
                            "bbox": [110, 90, 250, 300],
                            "score": 0.93,
                        }
                    ],
                },
            },
        }
        metadata_path = self.temp_dir / "demo.annotations.json"
        metadata_path.write_text(json.dumps(annotations, ensure_ascii=False, indent=2), encoding="utf-8")

        config = self._load_metadata_config()
        pipeline = SecurityPipeline(
            config=config,
            stream_path=video_path,
            output_root=self.temp_dir / "video_output",
            source_type="video",
            metadata_path=metadata_path,
        )
        result = pipeline.run()

        self.assertEqual(result.frames_processed, 3)
        self.assertEqual(result.alerts_generated, 1)
        self.assertEqual(result.reports_generated, 1)
        self.assertEqual(result.alerts[0].camera_id, "cam-video-01")
        self.assertTrue((self.temp_dir / "video_output" / "detections").exists())

    def test_model_compatibility_report_blocks_person_only_model(self) -> None:
        config = AppConfig.load(ROOT / "config" / "mvp_config.json")
        config.detector.backend = "ultralytics"
        config.detector.model_path = r"D:\yolov8n.pt"

        agent = DetectionAgent(config)
        try:
            report = agent.inspect_model_compatibility()
        finally:
            agent.close()

        self.assertFalse(report["compatible"])
        self.assertTrue(report["has_person"])
        self.assertFalse(report["has_helmet"])
        self.assertFalse(report["has_no_helmet"])

    def _load_metadata_config(self) -> AppConfig:
        config = AppConfig.load(ROOT / "config" / "mvp_config.json")
        config.detector.backend = "metadata"
        config.detector.model_path = None
        return config

    def _write_image(self, path: Path, color: tuple[int, int, int]) -> None:
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        image[:, :] = color
        self.assertTrue(cv2.imwrite(str(path), image))

    def _write_video(self, path: Path, colors: list[tuple[int, int, int]]) -> None:
        writer = None
        for codec in ("MJPG", "XVID"):
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(str(path), fourcc, 1.0, (320, 240))
            if writer.isOpened():
                break
            writer.release()
            writer = None
        self.assertIsNotNone(writer, "No available video codec for test video generation")
        assert writer is not None
        try:
            for color in colors:
                frame = np.zeros((240, 320, 3), dtype=np.uint8)
                frame[:, :] = color
                writer.write(frame)
        finally:
            writer.release()


if __name__ == "__main__":
    unittest.main()
