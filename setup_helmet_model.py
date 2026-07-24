from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from security_agents.agents.detection_agent import DetectionAgent
from security_agents.config import AppConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Bind a local helmet model and verify compatibility.")
    parser.add_argument(
        "--config",
        default=str(ROOT / "config" / "mvp_config.json"),
        help="Path to project config JSON.",
    )
    parser.add_argument(
        "--model-path",
        required=True,
        help="Path to local helmet detection model.",
    )
    parser.add_argument(
        "--write-config",
        action="store_true",
        help="Persist the verified model path and ultralytics backend into config.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config_path = Path(args.config)
    config = AppConfig.load(config_path)
    config.detector.backend = "ultralytics"
    config.detector.model_path = args.model_path

    agent = DetectionAgent(config)
    try:
        report = agent.inspect_model_compatibility()
    finally:
        agent.close()

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report.get("compatible"):
        return 2

    if args.write_config:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        raw.setdefault("detector", {})
        raw["detector"]["backend"] = "ultralytics"
        raw["detector"]["model_path"] = args.model_path
        if report.get("has_no_helmet"):
            raw.setdefault("event_rules", {})
            raw["event_rules"].setdefault("person_without_helmet", {})
            current_score = raw["event_rules"]["person_without_helmet"].get("min_score", 0.9)
            raw["event_rules"]["person_without_helmet"]["min_score"] = min(current_score, 0.4)
        config_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Updated config: {config_path}")

    print("Model is ready. Suggested command:")
    print(
        "python .\\run_demo.py --stream .\\sample_media\\images --source-type image_dir "
        f"--detector-backend ultralytics --model-path \"{args.model_path}\" --clean-output"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
