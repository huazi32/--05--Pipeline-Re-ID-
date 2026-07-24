from __future__ import annotations

import argparse
import json
import math
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from typing import Iterable
from xml.etree import ElementTree as ET

import cv2
import requests


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "datasets" / "shwd_helmet_yolo"
DEFAULT_SOURCE_DIR = ROOT / "datasets" / "shwd_source"
DEFAULT_ARCHIVE = ROOT / ".cache" / "downloads" / "VOC2028.zip"
GOOGLE_DRIVE_FILE_ID = "1qWm7rrwvjAWs1slymbrLaCf7Q-wnGLEX"
CLASS_MAP = {
    "hat": 0,
    "person": 1,
}
CLASS_NAMES = ["with_helmet", "without_helmet"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download the public SHWD safety-helmet dataset and convert it to YOLO format.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="YOLO dataset output directory.")
    parser.add_argument("--source-dir", default=str(DEFAULT_SOURCE_DIR), help="Directory used to extract the original VOC dataset.")
    parser.add_argument("--archive", default=str(DEFAULT_ARCHIVE), help="Local path for the downloaded zip archive.")
    parser.add_argument("--clean", action="store_true", help="Delete previous output and source directories before rebuilding.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    output_dir = Path(args.output)
    source_dir = Path(args.source_dir)
    archive_path = Path(args.archive)

    if args.clean:
        for path in (output_dir, source_dir):
            if path.exists():
                shutil.rmtree(path)

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    source_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    download_google_drive_file(GOOGLE_DRIVE_FILE_ID, archive_path)
    extract_archive(archive_path, source_dir)

    voc_root = locate_voc_root(source_dir)
    result = convert_voc_to_yolo(voc_root, output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def download_google_drive_file(file_id: str, destination: Path) -> None:
    if destination.exists() and destination.stat().st_size > 0:
        return

    session = requests.Session()
    params = {"id": file_id, "export": "download"}
    response = session.get("https://drive.google.com/uc", params=params, stream=True, timeout=60)
    response.raise_for_status()

    token = extract_confirm_token(response)
    if token:
        params["confirm"] = token
        response = session.get("https://drive.google.com/uc", params=params, stream=True, timeout=60)
        response.raise_for_status()

    with destination.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                handle.write(chunk)


def extract_confirm_token(response: requests.Response) -> str:
    for key, value in response.cookies.items():
        if key.startswith("download_warning"):
            return value
    text = response.text
    marker = "confirm="
    if marker in text:
        start = text.find(marker) + len(marker)
        end = text.find("&", start)
        if end == -1:
            end = text.find("\"", start)
        return text[start:end]
    return ""


def extract_archive(archive_path: Path, source_dir: Path) -> None:
    if any(source_dir.iterdir()):
        return
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(source_dir)


def locate_voc_root(source_dir: Path) -> Path:
    candidates = [
        source_dir / "VOC2028",
        source_dir / "VOCdevkit" / "VOC2028",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    for candidate in source_dir.rglob("VOC2028"):
        if candidate.is_dir():
            return candidate
    raise SystemExit(f"Unable to locate VOC2028 in extracted files under {source_dir}")


def convert_voc_to_yolo(voc_root: Path, output_dir: Path) -> dict[str, object]:
    for split in ("train", "val", "test"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    (output_dir / "metadata").mkdir(parents=True, exist_ok=True)

    image_sets_dir = voc_root / "ImageSets" / "Main"
    trainval_ids = read_ids(image_sets_dir / "trainval.txt")
    test_ids = read_ids(image_sets_dir / "test.txt")

    val_count = max(1, math.ceil(len(trainval_ids) * 0.1))
    val_ids = set(trainval_ids[-val_count:])
    train_ids = set(trainval_ids[:-val_count])

    stats = {
        "source_dataset": "SHWD / Safety-Helmet-Wearing-Dataset",
        "archive": str(voc_root),
        "classes": CLASS_NAMES,
        "splits": {"train": 0, "val": 0, "test": 0},
        "class_instances": Counter(),
        "images_total": 0,
    }
    manifest: list[dict[str, object]] = []

    for image_id in trainval_ids:
        split = "val" if image_id in val_ids else "train"
        export_example(voc_root, image_id, split, output_dir, stats, manifest)
    for image_id in test_ids:
        export_example(voc_root, image_id, "test", output_dir, stats, manifest)

    write_data_yaml(output_dir)
    write_metadata(output_dir, stats, manifest)
    write_preview(output_dir)
    return {
        "dataset_dir": str(output_dir),
        "splits": stats["splits"],
        "class_instances": dict(stats["class_instances"]),
        "images_total": stats["images_total"],
    }


def read_ids(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def export_example(
    voc_root: Path,
    image_id: str,
    split: str,
    output_dir: Path,
    stats: dict[str, object],
    manifest: list[dict[str, object]],
) -> None:
    annotation_path = voc_root / "Annotations" / f"{image_id}.xml"
    image_path = find_image(voc_root / "JPEGImages", image_id)
    if not annotation_path.exists() or image_path is None:
        return

    tree = ET.parse(annotation_path)
    root = tree.getroot()
    size = root.find("size")
    width = int(size.findtext("width", default="1")) if size is not None else 1
    height = int(size.findtext("height", default="1")) if size is not None else 1

    lines: list[str] = []
    classes_in_image: list[str] = []
    for obj in root.findall("object"):
        class_name = obj.findtext("name", default="").strip().lower()
        if class_name not in CLASS_MAP:
            continue
        bbox = obj.find("bndbox")
        if bbox is None:
            continue
        xmin = max(0.0, float(bbox.findtext("xmin", default="0")))
        ymin = max(0.0, float(bbox.findtext("ymin", default="0")))
        xmax = min(float(width), float(bbox.findtext("xmax", default=str(width))))
        ymax = min(float(height), float(bbox.findtext("ymax", default=str(height))))
        box_w = max(0.0, xmax - xmin)
        box_h = max(0.0, ymax - ymin)
        if box_w <= 0 or box_h <= 0:
            continue
        x_center = xmin + box_w / 2.0
        y_center = ymin + box_h / 2.0
        class_id = CLASS_MAP[class_name]
        lines.append(
            " ".join(
                [
                    str(class_id),
                    format_float(x_center / width),
                    format_float(y_center / height),
                    format_float(box_w / width),
                    format_float(box_h / height),
                ]
            )
        )
        mapped_name = CLASS_NAMES[class_id]
        stats["class_instances"][mapped_name] += 1
        classes_in_image.append(mapped_name)

    target_image = output_dir / "images" / split / image_path.name
    target_label = output_dir / "labels" / split / f"{image_id}.txt"
    shutil.copy2(image_path, target_image)
    target_label.write_text("\n".join(lines), encoding="utf-8")

    stats["splits"][split] += 1
    stats["images_total"] += 1
    manifest.append(
        {
            "image_id": image_id,
            "split": split,
            "file_name": target_image.name,
            "objects": len(lines),
            "classes": ",".join(classes_in_image),
        }
    )


def find_image(images_dir: Path, image_id: str) -> Path | None:
    for suffix in (".jpg", ".jpeg", ".png", ".bmp"):
        candidate = images_dir / f"{image_id}{suffix}"
        if candidate.exists():
            return candidate
    matches = list(images_dir.glob(f"{image_id}.*"))
    return matches[0] if matches else None


def format_float(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".")


def write_data_yaml(output_dir: Path) -> None:
    content = "\n".join(
        [
            f"path: {output_dir.resolve().as_posix()}",
            "train: images/train",
            "val: images/val",
            "test: images/test",
            "",
            "names:",
            "  0: with_helmet",
            "  1: without_helmet",
            "",
        ]
    )
    (output_dir / "data.yaml").write_text(content, encoding="utf-8")


def write_metadata(output_dir: Path, stats: dict[str, object], manifest: list[dict[str, object]]) -> None:
    (output_dir / "metadata" / "manifest.json").write_text(
        json.dumps(
            {
                "source_dataset": stats["source_dataset"],
                "classes": CLASS_NAMES,
                "summary": {
                    "splits": stats["splits"],
                    "class_instances": dict(stats["class_instances"]),
                    "images_total": stats["images_total"],
                },
                "items": manifest,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    readme = "\n".join(
        [
            "# SHWD Helmet Dataset",
            "",
            "Public safety-helmet dataset converted from Pascal VOC to YOLO format.",
            "",
            "## Source",
            "",
            "- GitHub: njvisionpower/Safety-Helmet-Wearing-Dataset",
            "- Archive: VOC2028.zip",
            "",
            "## Classes",
            "",
            "- `with_helmet`",
            "- `without_helmet`",
            "",
            "## Train",
            "",
            "```powershell",
            "python .\\train_helmet_model.py --data .\\datasets\\shwd_helmet_yolo\\data.yaml --clean --predict",
            "```",
            "",
        ]
    )
    (output_dir / "README.md").write_text(readme, encoding="utf-8")


def write_preview(output_dir: Path) -> None:
    train_images = list(sorted((output_dir / "images" / "train").glob("*.*")))[:9]
    if not train_images:
        return
    thumbs = []
    for image_path in train_images:
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        thumb = cv2.resize(image, (240, 160))
        cv2.putText(thumb, image_path.stem, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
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
