from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "datasets" / "helmet_resume_dataset" / "data.yaml"
DEFAULT_BASE_MODEL = ROOT / "models" / "iam-tsr-yolov8n-helmet-detection" / "best.pt"
DEFAULT_RUN_ROOT = ROOT / "training_runs"
DEFAULT_RUN_NAME = "helmet_resume_finetune"
DEFAULT_PREDICT_SOURCE = ROOT / "datasets" / "helmet_resume_dataset" / "images" / "test"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fine-tune a local helmet detector on the generated YOLO dataset.")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="Path to YOLO data.yaml.")
    parser.add_argument("--base-model", default=str(DEFAULT_BASE_MODEL), help="Base model used for fine-tuning.")
    parser.add_argument("--project", default=str(DEFAULT_RUN_ROOT), help="Directory used for training runs.")
    parser.add_argument("--name", default=DEFAULT_RUN_NAME, help="Run name under the project directory.")
    parser.add_argument("--epochs", type=int, default=8, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=4, help="Batch size.")
    parser.add_argument("--device", default="cpu", help="Training device, for example cpu or 0.")
    parser.add_argument("--workers", type=int, default=0, help="Number of dataloader workers.")
    parser.add_argument("--clean", action="store_true", help="Delete an existing run directory before training.")
    parser.add_argument("--predict", action="store_true", help="Run prediction on the test set after training.")
    parser.add_argument("--predict-source", default=str(DEFAULT_PREDICT_SOURCE), help="Directory or file used for post-train prediction.")
    parser.add_argument("--export-best", default="", help="Optional path to copy the best weights to.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    data_path = Path(args.data)
    base_model_path = Path(args.base_model)
    project_dir = Path(args.project)
    run_dir = project_dir / args.name

    if not data_path.exists():
        raise SystemExit(f"Dataset yaml not found: {data_path}")
    if not base_model_path.exists():
        raise SystemExit(f"Base model not found: {base_model_path}")
    if args.clean and run_dir.exists():
        shutil.rmtree(run_dir)

    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT.resolve()))

    from ultralytics import YOLO

    model = YOLO(str(base_model_path))
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(project_dir),
        name=args.name,
        exist_ok=True,
        workers=args.workers,
        verbose=False,
        plots=True,
    )

    best_path = run_dir / "weights" / "best.pt"
    if not best_path.exists():
        raise SystemExit(f"Training finished but best weights were not found: {best_path}")

    best_model = YOLO(str(best_path))
    val_metrics = best_model.val(
        data=str(data_path),
        split="test",
        imgsz=args.imgsz,
        batch=1,
        device=args.device,
        project=str(run_dir),
        name="test_eval",
        exist_ok=True,
        workers=0,
        plots=True,
        verbose=False,
    )

    predict_dir = ""
    if args.predict:
        best_model.predict(
            source=args.predict_source,
            imgsz=args.imgsz,
            conf=0.25,
            device=args.device,
            project=str(run_dir),
            name="predictions",
            exist_ok=True,
            save=True,
            verbose=False,
        )
        predict_dir = str(run_dir / "predictions")

    exported_path = ""
    if args.export_best:
        export_path = Path(args.export_best)
        export_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_path, export_path)
        exported_path = str(export_path)

    summary = {
        "run_dir": str(run_dir),
        "best_weights": str(best_path),
        "exported_weights": exported_path,
        "test_metrics": normalize_metrics(getattr(val_metrics, "results_dict", {})),
        "prediction_dir": predict_dir,
    }
    (run_dir / "training_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def normalize_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    normalized: dict[str, float] = {}
    for key, value in metrics.items():
        try:
            normalized[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return normalized


if __name__ == "__main__":
    raise SystemExit(main())
