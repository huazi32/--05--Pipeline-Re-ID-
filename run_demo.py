from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from security_agents.config import AppConfig
from security_agents.pipeline import SecurityPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the security agent MVP demo.")
    parser.add_argument(
        "--config",
        default=str(ROOT / "config" / "mvp_config.json"),
        help="Path to the MVP config JSON.",
    )
    parser.add_argument(
        "--stream",
        default=str(ROOT / "sample_data" / "stream.json"),
        help="Path to a JSON stream, image directory, or video file.",
    )
    parser.add_argument(
        "--source-type",
        default="auto",
        choices=["auto", "json", "image_dir", "video"],
        help="Input source type. Default is auto detection.",
    )
    parser.add_argument(
        "--metadata",
        default=None,
        help="Optional metadata JSON for image directory or video input.",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=1,
        help="For video input, only collect every Nth frame.",
    )
    parser.add_argument(
        "--detector-backend",
        default=None,
        choices=["metadata", "ultralytics", "auto"],
        help="Override detector backend from config.",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Path to a YOLO .pt or .onnx model for ultralytics backend.",
    )
    parser.add_argument(
        "--allow-incompatible-model",
        action="store_true",
        help="Allow running an incompatible generic model for debugging the inference chain only.",
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "output"),
        help="Directory for generated reports and summaries.",
    )
    parser.add_argument(
        "--clean-output",
        action="store_true",
        help="Remove old output before running the demo.",
    )
    return parser


def should_force_metadata(stream: str, source_type: str, detector_backend: str | None, model_path: str | None) -> bool:
    if detector_backend is not None or model_path is not None:
        return False
    path = Path(stream)
    if source_type == "json":
        return True
    if source_type == "auto" and path.suffix.lower() == ".json":
        return True
    return False


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    output_dir = Path(args.output)
    if args.clean_output and output_dir.exists():
        shutil.rmtree(output_dir)

    config = AppConfig.load(args.config)

    # Default command should run out of the box against sample JSON data.
    if should_force_metadata(args.stream, args.source_type, args.detector_backend, args.model_path):
        config.detector.backend = "metadata"
        config.detector.model_path = None

    if args.detector_backend:
        config.detector.backend = args.detector_backend
    if args.model_path:
        config.detector.model_path = args.model_path
    if args.allow_incompatible_model:
        config.detector.allow_incompatible_model = True

    pipeline = SecurityPipeline(
        config=config,
        stream_path=args.stream,
        output_root=output_dir,
        source_type=args.source_type,
        metadata_path=args.metadata,
        frame_stride=args.frame_stride,
    )
    result = pipeline.run()

    print(f"Project: {config.project_name}")
    print(f"Input stream: {args.stream}")
    print(f"Source type: {args.source_type}")
    print(f"Detector backend: {config.detector.backend}")
    print(f"Model path: {config.detector.model_path or 'None'}")
    print(f"Allow incompatible model: {config.detector.allow_incompatible_model}")
    print(f"Run ID: {result.run_id}")
    print(f"Event database: {result.repository_path}")
    print(f"Frames processed: {result.frames_processed}")
    print(f"Detections generated: {result.detections_generated}")
    print(f"Alerts generated: {result.alerts_generated}")
    print(f"Reports generated: {result.reports_generated}")
    print(f"Output directory: {output_dir}")

    for alert in result.alerts:
        print(
            "ALERT",
            alert.alert_id,
            alert.camera_id,
            alert.event_type,
            f"score={alert.detection_score:.2f}",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
