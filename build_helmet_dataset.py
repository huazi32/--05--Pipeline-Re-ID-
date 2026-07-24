from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "datasets" / "helmet_resume_dataset"
REAL_TILES_DIR = ROOT / "sample_media" / "real_demo" / "tiles"
SYNTHETIC_IMAGES_DIR = ROOT / "sample_media" / "images"
SYNTHETIC_ANNOTATIONS = SYNTHETIC_IMAGES_DIR / "annotations.json"
DEFAULT_MODEL = ROOT / "models" / "iam-tsr-yolov8n-helmet-detection" / "best.pt"
CLASS_NAMES = ["with_helmet", "without_helmet"]
CLASS_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}


@dataclass
class DetectionRecord:
    class_id: int
    class_name: str
    bbox_xyxy: tuple[float, float, float, float]
    score: float


@dataclass
class ImageRecord:
    image_path: Path
    source_group: str
    detections: list[DetectionRecord]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a small YOLO-format helmet dataset for demo and resume use.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output dataset directory.")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL), help="Helmet detection model used for auto-labeling.")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold for auto-labeling real tiles.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Train split ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio.")
    parser.add_argument("--seed-note", default="deterministic-sort", help="Note written into metadata for reproducibility.")
    parser.add_argument("--clean", action="store_true", help="Delete an existing output directory before rebuilding.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    output_dir = Path(args.output)
    if args.clean and output_dir.exists():
        shutil.rmtree(output_dir)

    image_records = []
    image_records.extend(load_real_tile_records(Path(args.model_path), args.conf, args.imgsz))
    image_records.extend(load_synthetic_records())

    if not image_records:
        raise SystemExit("No source images were collected for dataset generation.")

    split_map = assign_splits(image_records, train_ratio=args.train_ratio, val_ratio=args.val_ratio)
    result = write_dataset(
        records=image_records,
        split_map=split_map,
        output_dir=output_dir,
        seed_note=args.seed_note,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def load_real_tile_records(model_path: Path, conf: float, imgsz: int) -> list[ImageRecord]:
    if not model_path.exists():
        raise SystemExit(f"Model not found: {model_path}")
    if not REAL_TILES_DIR.exists():
        raise SystemExit(f"Real demo tile directory not found: {REAL_TILES_DIR}")

    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT.resolve()))
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    records: list[ImageRecord] = []
    for image_path in sorted(REAL_TILES_DIR.glob("*.jpg")):
        result = model.predict(str(image_path), conf=conf, imgsz=imgsz, verbose=False)[0]
        detections: list[DetectionRecord] = []
        names = result.names
        for box in result.boxes:
            class_id = int(box.cls.item())
            class_name = normalize_class_name(str(names[class_id]))
            if class_name not in CLASS_TO_ID:
                continue
            x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
            detections.append(
                DetectionRecord(
                    class_id=CLASS_TO_ID[class_name],
                    class_name=class_name,
                    bbox_xyxy=(x1, y1, x2, y2),
                    score=float(box.conf.item()),
                )
            )
        records.append(ImageRecord(image_path=image_path, source_group="real_demo_tiles", detections=detections))
    return records


def load_synthetic_records() -> list[ImageRecord]:
    if not SYNTHETIC_ANNOTATIONS.exists():
        return []

    payload = json.loads(SYNTHETIC_ANNOTATIONS.read_text(encoding="utf-8"))
    files = payload.get("files", {})
    records: list[ImageRecord] = []
    for file_name in sorted(files):
        image_path = SYNTHETIC_IMAGES_DIR / file_name
        file_meta = files[file_name]
        detections: list[DetectionRecord] = []
        for observation in file_meta.get("observations", []):
            normalized = normalize_class_name(str(observation.get("class", "")))
            mapped_name = map_project_event_to_dataset_class(normalized)
            if mapped_name not in CLASS_TO_ID:
                continue
            bbox = observation.get("bbox", [])
            if len(bbox) != 4:
                continue
            detections.append(
                DetectionRecord(
                    class_id=CLASS_TO_ID[mapped_name],
                    class_name=mapped_name,
                    bbox_xyxy=tuple(float(value) for value in bbox),
                    score=float(observation.get("score", 1.0)),
                )
            )
        records.append(ImageRecord(image_path=image_path, source_group="synthetic_samples", detections=detections))
    return records


def normalize_class_name(value: str) -> str:
    return value.strip().lower().replace(" ", "_")


def map_project_event_to_dataset_class(value: str) -> str:
    if value == "person_without_helmet":
        return "without_helmet"
    if value in {"with_helmet", "without_helmet"}:
        return value
    return value


def assign_splits(records: list[ImageRecord], train_ratio: float, val_ratio: float) -> dict[str, str]:
    ordered = sorted(records, key=lambda item: (item.source_group, item.image_path.name))
    train_count, val_count, test_count = calculate_group_split_counts(
        len(ordered),
        train_ratio=train_ratio,
        val_ratio=val_ratio,
    )
    capacities = {"train": train_count, "val": val_count, "test": test_count}
    assigned_counts = {"train": 0, "val": 0, "test": 0}
    split_map: dict[str, str] = {}

    positive_records = [record for record in ordered if record.detections]
    background_records = [record for record in ordered if not record.detections]

    # Seed each split with at least one positive sample when the dataset allows it.
    seeded_splits = [split for split, capacity in capacities.items() if capacity > 0]
    for record, split in zip(positive_records[: len(seeded_splits)], seeded_splits, strict=False):
        split_map[str(record.image_path.resolve())] = split
        assigned_counts[split] += 1

    remaining_positive = [record for record in positive_records if str(record.image_path.resolve()) not in split_map]
    for record in remaining_positive:
        split = choose_split_for_record(capacities, assigned_counts, prefer=("train", "val", "test"))
        split_map[str(record.image_path.resolve())] = split
        assigned_counts[split] += 1

    for record in background_records:
        split = choose_split_for_record(capacities, assigned_counts, prefer=("train", "val", "test"))
        split_map[str(record.image_path.resolve())] = split
        assigned_counts[split] += 1

    return split_map


def calculate_group_split_counts(total: int, train_ratio: float, val_ratio: float) -> tuple[int, int, int]:
    if total <= 0:
        return 0, 0, 0
    if total == 1:
        return 1, 0, 0
    if total == 2:
        return 1, 0, 1
    if total == 3:
        return 1, 1, 1

    train_count = max(1, int(round(total * train_ratio)))
    val_count = max(1, int(round(total * val_ratio)))
    if train_count + val_count >= total:
        overflow = train_count + val_count - (total - 1)
        if train_count >= val_count:
            train_count = max(1, train_count - overflow)
        else:
            val_count = max(1, val_count - overflow)
    test_count = total - train_count - val_count
    if test_count <= 0:
        test_count = 1
        if train_count > val_count:
            train_count -= 1
        else:
            val_count -= 1
    return train_count, val_count, test_count


def choose_split_for_record(
    capacities: dict[str, int],
    assigned_counts: dict[str, int],
    *,
    prefer: tuple[str, str, str],
) -> str:
    remaining = {
        split: capacities[split] - assigned_counts[split]
        for split in capacities
    }
    valid = [split for split in prefer if remaining[split] > 0]
    if not valid:
        return prefer[0]
    valid.sort(key=lambda split: (remaining[split], -prefer.index(split)), reverse=True)
    return valid[0]


def write_dataset(
    *,
    records: list[ImageRecord],
    split_map: dict[str, str],
    output_dir: Path,
    seed_note: str,
) -> dict[str, object]:
    for split in ("train", "val", "test"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    (output_dir / "metadata").mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, object]] = []
    split_counter = Counter()
    class_counter = Counter()
    source_counter = Counter()

    for record in sorted(records, key=lambda item: (item.source_group, item.image_path.name)):
        split = split_map[str(record.image_path.resolve())]
        source_counter[record.source_group] += 1
        image = cv2.imread(str(record.image_path))
        if image is None:
            raise SystemExit(f"Unable to read image: {record.image_path}")
        height, width = image.shape[:2]

        variants = build_variants(record, image, width, split)
        for variant_name, variant_image, variant_detections in variants:
            stem = f"{record.image_path.stem}_{variant_name}" if variant_name != "orig" else record.image_path.stem
            image_file = output_dir / "images" / split / f"{stem}.jpg"
            label_file = output_dir / "labels" / split / f"{stem}.txt"
            cv2.imwrite(str(image_file), variant_image)
            label_file.write_text(render_yolo_label_text(variant_detections, width=variant_image.shape[1], height=variant_image.shape[0]), encoding="utf-8")

            split_counter[split] += 1
            for detection in variant_detections:
                class_counter[detection.class_name] += 1

            manifest_rows.append(
                {
                    "file_name": image_file.name,
                    "split": split,
                    "variant": variant_name,
                    "source_group": record.source_group,
                    "source_image": str(record.image_path.relative_to(ROOT).as_posix()),
                    "width": int(variant_image.shape[1]),
                    "height": int(variant_image.shape[0]),
                    "objects": len(variant_detections),
                    "classes": ",".join(d.class_name for d in variant_detections) if variant_detections else "",
                }
            )

    write_data_yaml(output_dir)
    write_manifest_files(output_dir, manifest_rows, split_counter, class_counter, source_counter, seed_note)
    write_dataset_card(output_dir, split_counter, class_counter, source_counter, seed_note)
    write_preview_mosaic(output_dir)

    return {
        "dataset_dir": str(output_dir),
        "splits": dict(split_counter),
        "classes": CLASS_NAMES,
        "class_instances": dict(class_counter),
        "source_groups": dict(source_counter),
        "files_written": len(manifest_rows),
    }


def build_variants(record: ImageRecord, image, width: int, split: str) -> list[tuple[str, object, list[DetectionRecord]]]:
    variants: list[tuple[str, object, list[DetectionRecord]]] = [("orig", image, record.detections)]
    if split != "train":
        return variants

    flipped = cv2.flip(image, 1)
    flipped_detections = [
        DetectionRecord(
            class_id=d.class_id,
            class_name=d.class_name,
            bbox_xyxy=(width - d.bbox_xyxy[2], d.bbox_xyxy[1], width - d.bbox_xyxy[0], d.bbox_xyxy[3]),
            score=d.score,
        )
        for d in record.detections
    ]
    variants.append(("flip", flipped, flipped_detections))

    brighter = cv2.convertScaleAbs(image, alpha=1.08, beta=12)
    variants.append(("bright", brighter, record.detections))
    return variants


def render_yolo_label_text(detections: list[DetectionRecord], *, width: int, height: int) -> str:
    lines = []
    for detection in detections:
        x1, y1, x2, y2 = detection.bbox_xyxy
        bbox_w = max(0.0, x2 - x1)
        bbox_h = max(0.0, y2 - y1)
        center_x = x1 + bbox_w / 2
        center_y = y1 + bbox_h / 2
        lines.append(
            " ".join(
                [
                    str(detection.class_id),
                    format_float(center_x / width),
                    format_float(center_y / height),
                    format_float(bbox_w / width),
                    format_float(bbox_h / height),
                ]
            )
        )
    return "\n".join(lines)


def format_float(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".")


def write_data_yaml(output_dir: Path) -> None:
    lines = [
        f"path: {output_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        f"names: {CLASS_NAMES}",
        "",
    ]
    (output_dir / "data.yaml").write_text("\n".join(lines), encoding="utf-8")


def write_manifest_files(
    output_dir: Path,
    rows: list[dict[str, object]],
    split_counter: Counter,
    class_counter: Counter,
    source_counter: Counter,
    seed_note: str,
) -> None:
    json_payload = {
        "seed_note": seed_note,
        "classes": CLASS_NAMES,
        "summary": {
            "splits": dict(split_counter),
            "class_instances": dict(class_counter),
            "source_groups": dict(source_counter),
            "images_total": len(rows),
        },
        "items": rows,
    }
    (output_dir / "metadata" / "manifest.json").write_text(
        json.dumps(json_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    csv_path = output_dir / "metadata" / "manifest.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["file_name", "split", "variant", "source_group", "source_image", "width", "height", "objects", "classes"],
        )
        writer.writeheader()
        writer.writerows(rows)


def write_dataset_card(
    output_dir: Path,
    split_counter: Counter,
    class_counter: Counter,
    source_counter: Counter,
    seed_note: str,
) -> None:
    content = "\n".join(
        [
            "# Helmet Resume Dataset",
            "",
            "A small YOLO-format helmet dataset generated for local demo, portfolio, and fine-tuning experiments.",
            "",
            "## Classes",
            "",
            "- `with_helmet`",
            "- `without_helmet`",
            "",
            "## Sources",
            "",
            "- `sample_media/real_demo/tiles`: auto-labeled with the local helmet model",
            "- `sample_media/images`: synthetic samples with project metadata labels",
            "",
            "## Summary",
            "",
            f"- Seed note: `{seed_note}`",
            f"- Split counts: `{dict(split_counter)}`",
            f"- Class instances: `{dict(class_counter)}`",
            f"- Source groups: `{dict(source_counter)}`",
            "",
            "## Structure",
            "",
            "```text",
            "helmet_resume_dataset/",
            "├─ images/{train,val,test}",
            "├─ labels/{train,val,test}",
            "├─ metadata/manifest.json",
            "├─ metadata/manifest.csv",
            "├─ preview_mosaic.jpg",
            "└─ data.yaml",
            "```",
            "",
            "## Rebuild",
            "",
            "```powershell",
            "python .\\build_helmet_dataset.py --clean",
            "```",
            "",
            "## Notes",
            "",
            "- This is a demo dataset, not a production benchmark.",
            "- Real tile labels are auto-generated by the local `iam-tsr-yolov8n-helmet-detection` model.",
            "- Synthetic samples are useful for explaining the pipeline and showing data engineering work in a resume project.",
            "",
        ]
    )
    (output_dir / "README.md").write_text(content, encoding="utf-8")


def write_preview_mosaic(output_dir: Path) -> None:
    train_dir = output_dir / "images" / "train"
    image_paths = sorted(train_dir.glob("*.jpg"))[:9]
    if not image_paths:
        return

    thumbs = []
    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        thumb = cv2.resize(image, (280, 180))
        cv2.putText(
            thumb,
            image_path.stem,
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        thumbs.append(thumb)

    if not thumbs:
        return

    rows = []
    for index in range(0, len(thumbs), 3):
        row = thumbs[index:index + 3]
        while len(row) < 3:
            row.append(255 * row[0] * 0)
        rows.append(cv2.hconcat(row))
    mosaic = cv2.vconcat(rows)
    cv2.imwrite(str(output_dir / "preview_mosaic.jpg"), mosaic)


if __name__ == "__main__":
    raise SystemExit(main())
