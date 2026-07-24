from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from collections import Counter
from hashlib import md5
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
import requests


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "datasets" / "sh17_pseudo_helmet"
DEFAULT_DOWNLOAD_DIR = ROOT / ".cache" / "sh17_images"
DEFAULT_URL_CSV = ROOT.parent / "tmp_sh17dataset" / "data" / "list_of_all_urls.csv"
DEFAULT_MODEL = ROOT / "models" / "iam-tsr-yolov8n-helmet-detection" / "best.pt"
CLASS_NAMES = ["with_helmet", "without_helmet"]
CLASS_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a pseudo-labeled helmet dataset from SH17 public image URLs.")
    parser.add_argument("--url-csv", default=str(DEFAULT_URL_CSV), help="CSV file containing source image URLs.")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL), help="Local helmet detection model used for pseudo-labeling.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="YOLO dataset output directory.")
    parser.add_argument("--download-dir", default=str(DEFAULT_DOWNLOAD_DIR), help="Cache directory for downloaded source images.")
    parser.add_argument("--target-images", type=int, default=500, help="Number of images to keep in the final dataset.")
    parser.add_argument("--max-downloads", type=int, default=2000, help="Maximum number of URLs to try downloading.")
    parser.add_argument("--conf", type=float, default=0.2, help="Detection confidence threshold.")
    parser.add_argument("--background-cap", type=int, default=100, help="Maximum number of empty-label background images to keep.")
    parser.add_argument("--max-side", type=int, default=1600, help="Resize images if the longest side exceeds this value.")
    parser.add_argument("--timeout", type=int, default=20, help="HTTP timeout in seconds for each source image.")
    parser.add_argument("--clean", action="store_true", help="Delete previous output and cached downloads before rebuilding.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    output_dir = Path(args.output)
    download_dir = Path(args.download_dir)
    if args.clean:
        for path in (output_dir, download_dir):
            if path.exists():
                shutil.rmtree(path)

    if not Path(args.url_csv).exists():
        raise SystemExit(f"URL list not found: {args.url_csv}")
    if not Path(args.model_path).exists():
        raise SystemExit(f"Model not found: {args.model_path}")

    download_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    (output_dir / "metadata").mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT.resolve()))
    from ultralytics import YOLO

    model = YOLO(str(args.model_path))
    urls = read_urls(Path(args.url_csv))

    kept_records = []
    background_count = 0
    positive_count = 0
    download_attempts = 0
    for index, url in enumerate(urls):
        if download_attempts >= args.max_downloads or len(kept_records) >= args.target_images:
            break
        download_attempts += 1

        cache_path = download_dir / build_cache_name(index, url)
        image_bytes = download_image_bytes(url, args.timeout, cache_path)
        if image_bytes is None:
            if download_attempts % 10 == 0:
                print_progress(download_attempts, len(kept_records), positive_count, background_count)
            continue
        image = decode_image(image_bytes)
        if image is None:
            if download_attempts % 10 == 0:
                print_progress(download_attempts, len(kept_records), positive_count, background_count)
            continue

        image = resize_if_needed(image, args.max_side)
        detections = detect_with_model(model, image, args.conf)
        if not detections and background_count >= args.background_cap:
            if download_attempts % 10 == 0:
                print_progress(download_attempts, len(kept_records), positive_count, background_count)
            continue

        if not detections:
            background_count += 1
        else:
            positive_count += 1

        file_name = build_file_name(index, url)
        kept_records.append(
            {
                "file_name": file_name,
                "url": url,
                "image": image,
                "detections": detections,
            }
        )
        if len(kept_records) % 5 == 0:
            print(f"kept {len(kept_records)} images after {download_attempts} downloads")
        elif download_attempts % 10 == 0:
            print_progress(download_attempts, len(kept_records), positive_count, background_count)

    if not kept_records:
        raise SystemExit("No images were collected. Try raising --max-downloads or lowering --conf.")

    stats = write_dataset(output_dir, kept_records)
    stats["download_attempts"] = download_attempts
    stats["kept_images"] = len(kept_records)
    stats["background_images"] = background_count
    stats["positive_images"] = positive_count
    stats["source"] = "SH17 public Pexels URL list with pseudo-labels"
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


def read_urls(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        return [row[0].strip() for row in reader if row and row[0].strip()]


def download_image_bytes(url: str, timeout: int, cache_path: Path) -> bytes | None:
    if cache_path.exists():
        return cache_path.read_bytes()
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        cache_path.write_bytes(response.content)
        return response.content
    except requests.RequestException:
        return None


def decode_image(raw: bytes) -> np.ndarray | None:
    array = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    return image


def resize_if_needed(image: np.ndarray, max_side: int) -> np.ndarray:
    height, width = image.shape[:2]
    long_side = max(height, width)
    if long_side <= max_side:
        return image
    scale = max_side / long_side
    resized = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    return resized


def detect_with_model(model, image: np.ndarray, conf: float) -> list[dict[str, object]]:
    result = model.predict(image, conf=conf, verbose=False)[0]
    detections: list[dict[str, object]] = []
    names = result.names
    for box in result.boxes:
        class_id = int(box.cls.item())
        raw_name = str(names[class_id]).strip().lower().replace(" ", "_")
        mapped_name = map_class_name(raw_name)
        if mapped_name not in CLASS_TO_ID:
            continue
        x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
        detections.append(
            {
                "class_name": mapped_name,
                "class_id": CLASS_TO_ID[mapped_name],
                "bbox": [x1, y1, x2, y2],
                "score": float(box.conf.item()),
            }
        )
    return detections


def map_class_name(raw_name: str) -> str:
    if raw_name in {"with_helmet", "helmet"}:
        return "with_helmet"
    if raw_name in {"without_helmet", "no_helmet", "person_without_helmet"}:
        return "without_helmet"
    return raw_name


def build_file_name(index: int, url: str) -> str:
    suffix = Path(urlparse(url).path).suffix.lower() or ".jpg"
    if suffix not in {".jpg", ".jpeg", ".png"}:
        suffix = ".jpg"
    return f"sh17_{index:05d}{suffix}"


def build_cache_name(index: int, url: str) -> str:
    suffix = Path(urlparse(url).path).suffix.lower() or ".jpg"
    if suffix not in {".jpg", ".jpeg", ".png"}:
        suffix = ".jpg"
    digest = md5(url.encode("utf-8")).hexdigest()[:10]
    return f"src_{index:05d}_{digest}{suffix}"


def write_dataset(output_dir: Path, records: list[dict[str, object]]) -> dict[str, object]:
    split_buckets = build_split_buckets(records)
    split_counts = {split: len(items) for split, items in split_buckets.items()}

    class_counter = Counter()
    manifest = []
    for split in ("train", "val", "test"):
        for record in split_buckets[split]:
            image = record["image"]
            detections = record["detections"]
            image_path = output_dir / "images" / split / record["file_name"]
            stem = Path(record["file_name"]).stem
            label_path = output_dir / "labels" / split / f"{stem}.txt"

            cv2.imwrite(str(image_path), image)
            label_path.write_text(render_yolo_labels(detections, image.shape[1], image.shape[0]), encoding="utf-8")

            for detection in detections:
                class_counter[detection["class_name"]] += 1
            manifest.append(
                {
                    "file_name": record["file_name"],
                    "split": split,
                    "url": record["url"],
                    "objects": len(detections),
                    "classes": ",".join(d["class_name"] for d in detections),
                }
            )

    write_support_files(output_dir, manifest, class_counter, split_counts, len(records))
    return {
        "dataset_dir": str(output_dir),
        "splits": split_counts,
        "class_instances": dict(class_counter),
    }


def sort_records_for_split(records: list[dict[str, object]]) -> list[dict[str, object]]:
    positives = [record for record in records if record["detections"]]
    backgrounds = [record for record in records if not record["detections"]]
    positives.sort(key=lambda item: (-len(item["detections"]), item["file_name"]))
    backgrounds.sort(key=lambda item: item["file_name"])
    return positives + backgrounds


def build_split_buckets(records: list[dict[str, object]]) -> dict[str, list[dict[str, object]]]:
    ordered_records = sort_records_for_split(records)
    positives = [record for record in ordered_records if record["detections"]]
    backgrounds = [record for record in ordered_records if not record["detections"]]

    positive_counts = compute_split_counts(len(positives))
    background_counts = compute_split_counts(len(backgrounds))
    split_buckets = {"train": [], "val": [], "test": []}

    positive_slices = slice_records_for_counts(positives, positive_counts)
    background_slices = slice_records_for_counts(backgrounds, background_counts)
    for split in ("train", "val", "test"):
        split_buckets[split].extend(positive_slices[split])
        split_buckets[split].extend(background_slices[split])
        split_buckets[split].sort(key=lambda item: item["file_name"])

    return split_buckets


def compute_split_counts(total: int) -> dict[str, int]:
    if total <= 0:
        return {"train": 0, "val": 0, "test": 0}
    if total == 1:
        return {"train": 1, "val": 0, "test": 0}
    if total == 2:
        return {"train": 1, "val": 0, "test": 1}

    train_count = int(total * 0.7)
    val_count = int(total * 0.15)
    test_count = total - train_count - val_count

    if val_count == 0:
        val_count = 1
        train_count = max(1, train_count - 1)
    if test_count == 0:
        test_count = 1
        train_count = max(1, train_count - 1)

    assigned = train_count + val_count + test_count
    if assigned < total:
        train_count += total - assigned
    elif assigned > total:
        overflow = assigned - total
        for split in ("train", "test", "val"):
            if overflow == 0:
                break
            available = {"train": train_count, "val": val_count, "test": test_count}[split]
            floor = 1 if split in {"train", "test"} else 0
            removable = max(0, available - floor)
            delta = min(removable, overflow)
            if split == "train":
                train_count -= delta
            elif split == "val":
                val_count -= delta
            else:
                test_count -= delta
            overflow -= delta

    return {"train": train_count, "val": val_count, "test": test_count}


def slice_records_for_counts(
    records: list[dict[str, object]],
    split_counts: dict[str, int],
) -> dict[str, list[dict[str, object]]]:
    split_slices = {"train": [], "val": [], "test": []}
    start = 0
    for split in ("train", "val", "test"):
        count = split_counts[split]
        split_slices[split] = records[start:start + count]
        start += count
    return split_slices


def render_yolo_labels(detections: list[dict[str, object]], width: int, height: int) -> str:
    lines = []
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]
        box_w = max(0.0, x2 - x1)
        box_h = max(0.0, y2 - y1)
        x_center = x1 + box_w / 2.0
        y_center = y1 + box_h / 2.0
        lines.append(
            " ".join(
                [
                    str(detection["class_id"]),
                    format_float(x_center / width),
                    format_float(y_center / height),
                    format_float(box_w / width),
                    format_float(box_h / height),
                ]
            )
        )
    return "\n".join(lines)


def format_float(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".")


def write_support_files(
    output_dir: Path,
    manifest: list[dict[str, object]],
    class_counter: Counter,
    split_counts: dict[str, int],
    total_images: int,
) -> None:
    data_yaml = "\n".join(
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
    (output_dir / "data.yaml").write_text(data_yaml, encoding="utf-8")

    (output_dir / "metadata" / "manifest.json").write_text(
        json.dumps(
            {
                "classes": CLASS_NAMES,
                "summary": {
                    "splits": split_counts,
                    "class_instances": dict(class_counter),
                    "images_total": total_images,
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
            "# SH17 Pseudo Helmet Dataset",
            "",
            "This dataset was built from the public SH17 Pexels URL list and pseudo-labeled with the local helmet detection model.",
            "",
            "## Classes",
            "",
            "- `with_helmet`",
            "- `without_helmet`",
            "",
            "## Notes",
            "",
            "- Images come from the SH17 public source URL list.",
            "- Labels are model-generated pseudo labels, not official SH17 ground truth.",
            "- This is suitable for project demo training and iterative fine-tuning.",
            "",
            "## Train",
            "",
            "```powershell",
            f"python .\\train_helmet_model.py --data .\\datasets\\{output_dir.name}\\data.yaml --clean --predict",
            "```",
            "",
        ]
    )
    (output_dir / "README.md").write_text(readme, encoding="utf-8")

    train_images = sorted((output_dir / "images" / "train").glob("*.*"))[:9]
    if train_images:
        thumbs = []
        for image_path in train_images:
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            thumb = cv2.resize(image, (240, 160))
            cv2.putText(thumb, image_path.stem, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
            thumbs.append(thumb)
        if thumbs:
            rows = []
            for idx in range(0, len(thumbs), 3):
                row = thumbs[idx:idx + 3]
                while len(row) < 3:
                    row.append(255 * row[0] * 0)
                rows.append(cv2.hconcat(row))
            mosaic = cv2.vconcat(rows)
            cv2.imwrite(str(output_dir / "preview_mosaic.jpg"), mosaic)


def print_progress(download_attempts: int, kept_images: int, positive_images: int, background_images: int) -> None:
    print(
        f"attempted {download_attempts} downloads | kept={kept_images} | "
        f"positive={positive_images} | background={background_images}"
    )


if __name__ == "__main__":
    raise SystemExit(main())
