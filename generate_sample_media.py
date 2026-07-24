from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
MEDIA_ROOT = ROOT / "sample_media"
IMAGES_DIR = MEDIA_ROOT / "images"
VIDEO_PATH = MEDIA_ROOT / "demo.avi"
VIDEO_METADATA_PATH = MEDIA_ROOT / "demo.annotations.json"

def main() -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    _generate_image_samples()
    _generate_video_sample()
    print(f"Generated media samples under: {MEDIA_ROOT}")

def _generate_image_samples() -> None:
    colors = [(64, 128, 192), (192, 96, 64), (90, 170, 90)]
    labels = ["safe", "no_helmet", "no_helmet_late"]
    file_names = []
    for index, (color, label) in enumerate(zip(colors, labels, strict=True), start=1):
        image = Image.new("RGB", (640, 360), color)
        draw = ImageDraw.Draw(image)
        draw.rectangle((160, 80, 480, 320), outline=(255, 255, 255), width=4)
        draw.text((24, 24), f"sample image {index}: {label}", fill=(255, 255, 255))
        file_name = f"frame_{index:04d}.png"
        image.save(IMAGES_DIR / file_name)
        file_names.append(file_name)

    annotations = {
        "camera_id": "cam-image-01",
        "scene": "construction_site",
        "roi": [
            {"name": "work_area", "points": [[120, 80], [520, 80], [520, 320], [120, 320]]}
        ],
        "files": {
            file_names[0]: {
                "timestamp": "2026-07-20T09:00:00+08:00",
                "observations": [],
            },
            file_names[1]: {
                "timestamp": "2026-07-20T09:00:20+08:00",
                "observations": [
                    {
                        "class": "person_without_helmet",
                        "bbox": [190, 90, 430, 320],
                        "score": 0.96,
                    }
                ],
            },
            file_names[2]: {
                "timestamp": "2026-07-20T09:02:00+08:00",
                "observations": [
                    {
                        "class": "person_without_helmet",
                        "bbox": [200, 92, 440, 322],
                        "score": 0.97,
                    }
                ],
            },
        },
    }
    (IMAGES_DIR / "annotations.json").write_text(
        json.dumps(annotations, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

def _generate_video_sample() -> None:
    MEDIA_ROOT.mkdir(parents=True, exist_ok=True)
    writer = None
    for codec in ("MJPG", "XVID"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(VIDEO_PATH), fourcc, 1.0, (640, 360))
        if writer.isOpened():
            break
        writer.release()
        writer = None
    if writer is None:
        raise RuntimeError("Unable to open a video writer for sample generation.")

    try:
        for index, color in enumerate(((30, 30, 30), (30, 110, 190), (70, 160, 70)), start=1):
            frame = np.zeros((360, 640, 3), dtype=np.uint8)
            frame[:, :] = color
            cv2.rectangle(frame, (180, 80), (470, 330), (255, 255, 255), 4)
            cv2.putText(
                frame,
                f"demo frame {index}",
                (24, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                2, 
                cv2.LINE_AA,
            )
            writer.write(frame)
    finally:
        writer.release()

    annotations = {
        "camera_id": "cam-video-01",
        "scene": "construction_site",
        "roi": [
            {"name": "work_area", "points": [[120, 80], [520, 80], [520, 320], [120, 320]]}
        ],
        "frames": {
            "1": {
                "timestamp": "2026-07-20T09:00:00+08:00",
                "observations": [],
            },
            "2": {
                "timestamp": "2026-07-20T09:00:20+08:00",
                "observations": [
                    {
                        "class": "person_without_helmet",
                        "bbox": [190, 90, 430, 320],
                        "score": 0.95,
                    }
                ],
            },
            "3": {
                "timestamp": "2026-07-20T09:02:00+08:00",
                "observations": [
                    {
                        "class": "person_without_helmet",
                        "bbox": [205, 92, 438, 322],
                        "score": 0.97,
                    }
                ],
            },
        },
    }
    VIDEO_METADATA_PATH.write_text(
        json.dumps(annotations, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    
    VIDEO_METADATA_PATH.write_text(
        json.dumps(annotations, ensure_ascii=False, indent=2),
        
    )

if __name__ == "__main__":
    main()
