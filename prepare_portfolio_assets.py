from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "portfolio_assets"
DEFAULT_TRAINING_RUN = ROOT / "training_runs" / "sh17_pseudo_500_resume"
DEFAULT_DATASET_DIR = ROOT / "datasets" / "sh17_pseudo_helmet_500"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect the best local assets for resume and GitHub showcase.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Directory used to store curated assets.")
    parser.add_argument("--training-run", default=str(DEFAULT_TRAINING_RUN), help="Training run directory to collect from.")
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR), help="Dataset directory to collect from.")
    parser.add_argument("--clean", action="store_true", help="Delete the existing output directory before exporting.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    output_dir = Path(args.output)
    training_run = Path(args.training_run)
    dataset_dir = Path(args.dataset_dir)

    if args.clean and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_summary = read_json(training_run / "training_summary.json")
    dataset_manifest = read_json(dataset_dir / "metadata" / "manifest.json")
    copied = []
    copied.extend(copy_if_exists(ROOT / "architecture_diagram.png", output_dir / "architecture_diagram.png"))
    copied.extend(copy_if_exists(ROOT / "sequence_diagram.png", output_dir / "sequence_diagram.png"))
    copied.extend(copy_first_match(ROOT / "output_real" / "alerts", "alert-*.jpg", output_dir / "alert_sample.jpg"))
    copied.extend(copy_first_match(ROOT / "output_real" / "detections", "tiles_*.jpg", output_dir / "detection_sample.jpg"))
    copied.extend(copy_if_exists(dataset_dir / "preview_mosaic.jpg", output_dir / "dataset_preview.jpg"))
    copied.extend(copy_if_exists(dataset_dir / "metadata" / "manifest.json", output_dir / "dataset_manifest.json"))
    copied.extend(copy_if_exists(training_run / "results.png", output_dir / "training_results.png"))
    copied.extend(copy_if_exists(training_run / "confusion_matrix.png", output_dir / "confusion_matrix.png"))
    copied.extend(copy_if_exists(training_run / "confusion_matrix_normalized.png", output_dir / "confusion_matrix_normalized.png"))
    copied.extend(copy_if_exists(training_run / "training_summary.json", output_dir / "training_summary.json"))
    copied.extend(copy_prediction_examples(training_run, output_dir))

    write_showcase_readme(output_dir, copied, training_summary, dataset_manifest)
    write_resume_bullets(output_dir, training_summary, dataset_manifest)
    write_project_facts(output_dir, training_summary, dataset_manifest, dataset_dir, training_run)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "dataset_dir": str(dataset_dir),
                "training_run": str(training_run),
                "files": copied,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def copy_if_exists(source: Path, target: Path) -> list[str]:
    if not source.exists():
        return []
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return [target.name]


def copy_first_match(source_dir: Path, pattern: str, target: Path) -> list[str]:
    if not source_dir.exists():
        return []
    matches = sorted(source_dir.glob(pattern))
    if not matches:
        return []
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(matches[0], target)
    return [target.name]


def copy_prediction_examples(training_run: Path, output_dir: Path) -> list[str]:
    prediction_dir = training_run / "predictions"
    if not prediction_dir.exists():
        return []

    copied = []
    for index, image_path in enumerate(sorted(prediction_dir.glob("*.*"))[:3], start=1):
        target = output_dir / f"prediction_example_{index}{image_path.suffix.lower()}"
        shutil.copy2(image_path, target)
        copied.append(target.name)
    return copied


def read_json(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def metric_value(training_summary: dict[str, object], key: str) -> str:
    metrics = training_summary.get("test_metrics", {})
    value = metrics.get(key)
    if value is None:
        return "N/A"
    return f"{float(value):.3f}"


def dataset_value(dataset_manifest: dict[str, object], field: str) -> str:
    summary = dataset_manifest.get("summary", {})
    value = summary.get(field)
    if value is None:
        return "N/A"
    return str(value)


def write_showcase_readme(
    output_dir: Path,
    files: list[str],
    training_summary: dict[str, object],
    dataset_manifest: dict[str, object],
) -> None:
    splits = dataset_manifest.get("summary", {}).get("splits", {})
    content = "\n".join(
        [
            "# Portfolio Assets",
            "",
            "This folder collects the best local assets for resume, GitHub, and interview showcase.",
            "",
            "## Snapshot",
            "",
            "- Date: 2026-07-21",
            f"- Dataset images: {dataset_value(dataset_manifest, 'images_total')}",
            f"- Dataset split: train {splits.get('train', 'N/A')} / val {splits.get('val', 'N/A')} / test {splits.get('test', 'N/A')}",
            f"- Precision: {metric_value(training_summary, 'metrics/precision(B)')}",
            f"- Recall: {metric_value(training_summary, 'metrics/recall(B)')}",
            f"- mAP50: {metric_value(training_summary, 'metrics/mAP50(B)')}",
            f"- mAP50-95: {metric_value(training_summary, 'metrics/mAP50-95(B)')}",
            "",
            "## Recommended Order",
            "",
            "1. `architecture_diagram.png`",
            "2. `alert_sample.jpg`",
            "3. `detection_sample.jpg`",
            "4. `dataset_preview.jpg`",
            "5. `training_results.png`",
            "6. `prediction_example_1.jpg`",
            "",
            "## Included Files",
            "",
            *[f"- `{name}`" for name in files],
            "",
            "## Interview Story",
            "",
            "- I designed a multi-agent security pipeline for construction-site helmet monitoring.",
            "- I built a 500-image YOLO-format pseudo-labeled dataset from public SH17 image URLs.",
            "- I fine-tuned a helmet detector and exposed the full workflow through a local dashboard, SQLite persistence, and export tools.",
            "",
        ]
    )
    (output_dir / "README.md").write_text(content, encoding="utf-8")


def write_resume_bullets(
    output_dir: Path,
    training_summary: dict[str, object],
    dataset_manifest: dict[str, object],
) -> None:
    splits = dataset_manifest.get("summary", {}).get("splits", {})
    content = "\n".join(
        [
            "# Resume Bullets",
            "",
            "## 中文版",
            "",
            "- 搭建施工现场安全帽检测多智能体系统，覆盖输入采集、目标检测、告警判定、结果归档和 Dashboard 展示全链路。",
            f"- 基于公开图像源构建 {dataset_value(dataset_manifest, 'images_total')} 张 YOLO 伪标注数据集，切分为 train {splits.get('train', 'N/A')} / val {splits.get('val', 'N/A')} / test {splits.get('test', 'N/A')}。",
            f"- 完成本地头盔检测模型微调与测试评估，达到 Precision {metric_value(training_summary, 'metrics/precision(B)')}、Recall {metric_value(training_summary, 'metrics/recall(B)')}、mAP50 {metric_value(training_summary, 'metrics/mAP50(B)')}。",
            "",
            "## English Version",
            "",
            "- Built a multi-agent construction-site safety analysis system covering frame ingestion, detection, alerting, archival, and dashboard presentation.",
            f"- Created a {dataset_value(dataset_manifest, 'images_total')}-image YOLO-format pseudo-labeled helmet dataset with train {splits.get('train', 'N/A')} / val {splits.get('val', 'N/A')} / test {splits.get('test', 'N/A')} splits.",
            f"- Fine-tuned and evaluated a local helmet detector, reaching Precision {metric_value(training_summary, 'metrics/precision(B)')}, Recall {metric_value(training_summary, 'metrics/recall(B)')}, and mAP50 {metric_value(training_summary, 'metrics/mAP50(B)')}.",
            "",
        ]
    )
    (output_dir / "RESUME_BULLETS.md").write_text(content, encoding="utf-8")


def write_project_facts(
    output_dir: Path,
    training_summary: dict[str, object],
    dataset_manifest: dict[str, object],
    dataset_dir: Path,
    training_run: Path,
) -> None:
    summary = dataset_manifest.get("summary", {})
    splits = summary.get("splits", {})
    class_instances = summary.get("class_instances", {})
    content = "\n".join(
        [
            "# Project Facts",
            "",
            "- Date: 2026-07-21",
            f"- Dataset dir: {dataset_dir}",
            f"- Training run: {training_run}",
            f"- Images total: {summary.get('images_total', 'N/A')}",
            f"- Split: train {splits.get('train', 'N/A')} / val {splits.get('val', 'N/A')} / test {splits.get('test', 'N/A')}",
            f"- Class instances: with_helmet {class_instances.get('with_helmet', 'N/A')}, without_helmet {class_instances.get('without_helmet', 'N/A')}",
            f"- Precision: {metric_value(training_summary, 'metrics/precision(B)')}",
            f"- Recall: {metric_value(training_summary, 'metrics/recall(B)')}",
            f"- mAP50: {metric_value(training_summary, 'metrics/mAP50(B)')}",
            f"- mAP50-95: {metric_value(training_summary, 'metrics/mAP50-95(B)')}",
            "",
        ]
    )
    (output_dir / "PROJECT_FACTS.md").write_text(content, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
