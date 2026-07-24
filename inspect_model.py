from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from security_agents.config import AppConfig
from security_agents.agents.detection_agent import DetectionAgent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect a local model for helmet-detection compatibility.")
    parser.add_argument(
        "--config",
        default=str(ROOT / "config" / "mvp_config.json"),
        help="Path to project config JSON.",
    )
    parser.add_argument(
        "--model-path",
        required=True,
        help="Path to the local .pt or .onnx model.",
    )
    parser.add_argument(
        "--backend",
        default="ultralytics",
        choices=["ultralytics"],
        help="Model backend to inspect.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = AppConfig.load(args.config)
    config.detector.backend = args.backend
    config.detector.model_path = args.model_path
    agent = DetectionAgent(config)
    try:
        report = agent.inspect_model_compatibility()
    finally:
        agent.close()

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report.get("compatible") else 2


if __name__ == "__main__":
    raise SystemExit(main())
