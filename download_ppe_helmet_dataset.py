from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import cv2


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "datasets" / "hf_ppe_helmet"
HF_DATASET_ID = "keremberke/protective-equipment-detection"
CLASSES = ["helmet", "no_helmet"]
CLASS_TO_ID = {name: index for index, name in enumerate(CLASSES)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download a public PPE helmet dataset and convert it to YOLO format.")
    parser.add_argument("--config", choices=["mini", "full"], default="mini", help="HF dataset config to load.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output dataset directory.")
    parser.add_argument("--max-per-split", type=int, default=0, help="Optional cap per split after filtering.")
    parser.add_argument("--clean", action="store_true", help="Delete existing output before rebuilding.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    output_dir = Path(args.output)
    if args.clean and output_dir.exists():
        shutil.rmtree(output_dir)

    _set_local_cache()

    from datasets import load_dataset

    ds = load_dataset(HF_DATASET_ID, name=args.config)
    split_alias = {
        "train": "train",
        "validation": "val",
        "test": "test",
    }

    for split in split_alias.values():
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    (output_dir / "metadata").mkdir(parents=True, exist_ok=True)

    stats = {
        "source_dataset": HF_DATASET_ID,
        "config": args.config,
        "classes": CLASSES,
        "splits": {},
        "class_instances": Counter(),
        "images": 0,
    }
    manifest_rows: list[dict[str, Any]] = []

    for source_split, target_split in split_alias.items():
        if source_split not in ds:
            continue
        written = 0
        source_records = ds[source_split]
        for index, example in enumerate(source_records):
            if args.max_per_split and written >= args.max_per_split:
                break

            image = example["image"].convert("RGB")
            width = int(example["width"])
            height = int(example["height"])
            label_lines = []
            objects = example.get("objects", [])
            kept_classes = []
            for obj in objects:
                label_name = _resolve_class_name(obj.get("category"))
                if label_name not in CLASS_TO_ID:
                    continue
                x, y, w, h = [float(value) for value in obj["bbox"]]
                x_center = x + w / 2.0
                y_center = y + h / 2.0
                label_lines.append(
                    " ".join(
                        [
                            str(CLASS_TO_ID[label_name]),
                            _format_float(x_center / width),
                            _format_float(y_center / height),
                            _format_float(w / width),
                            _format_float(h / height),
                        ]
                    )
                )
                stats["class_instances"][label_name] += 1
                kept_classes.append(label_name)

            stem = f"{target_split}_{index:06d}"
            image_path = output_dir / "images" / target_split / f"{stem}.jpg"
            label_path = output_dir / "labels" / target_split / f"{stem}.txt"
            image.save(image_path, quality=95)
            label_path.write_text("\n".join(label_lines), encoding="utf-8")

            manifest_rows.append(
                {
                    "split": target_split,
                    "source_index": index,
                    "file_name": image_path.name,
                    "objects": len(label_lines),
                    "classes": ",".join(kept_classes),
                }
            )
            written += 1
            stats["images"] += 1

        stats["splits"][target_split] = written

    _write_support_files(output_dir, stats, manifest_rows)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


def _set_local_cache() -> None:
    cache_root = ROOT / ".cache" / "huggingface"
    datasets_cache = ROOT / ".cache" / "datasets"
    cache_root.mkdir(parents=True, exist_ok=True)
    datasets_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache_root))
    os.environ.setdefault("HF_HUB_CACHE", str(cache_root / "hub"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(datasets_cache))
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT.resolve()))


def _resolve_class_name(category: Any) -> str:
    if isinstance(category, str):
        return category.strip().lower().replace(" ", "_")
    if isinstance(category, int):
        return _category_names()[category]
    return str(category).strip().lower().replace(" ", "_")


def _category_names() -> list[str]:
    return [
        "glove",
        "goggles",
        "helmet",
        "mask",
        "no_glove",
        "no_goggles",
        "no_helmet",
        "no_mask",
        "no_shoes",
        "shoes",
    ]


def _format_float(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _write_support_files(output_dir: Path, stats: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    data_yaml = "\n".join(
        [
            f"path: {output_dir.resolve().as_posix()}",
            "train: images/train",
            "val: images/val",
            "test: images/test",
            "",
            "names:",
            "  0: helmet",
            "  1: no_helmet",
            "",
        ]
    )
    (output_dir / "data.yaml").write_text(data_yaml, encoding="utf-8")

    (output_dir / "metadata" / "manifest.json").write_text(
        json.dumps(
            {
                "source_dataset": HF_DATASET_ID,
                "config": stats["config"],
                "classes": CLASSES,
                "summary": {
                    "splits": stats["splits"],
                    "class_instances": dict(stats["class_instances"]),
                    "images": stats["images"],
                },
                "items": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    readme = "\n".join(
        [
            "# HF PPE Helmet Dataset",
            "",
            "This dataset was downloaded from Hugging Face and converted into YOLO format for direct training.",
            "",
            "## Source",
            "",
            f"- Dataset: `{HF_DATASET_ID}`",
            f"- Config: `{stats['config']}`",
            f"- License: CC BY 4.0",
            "",
            "## Classes",
            "",
            "- `helmet`",
            "- `no_helmet`",
            "",
            "## Summary",
            "",
            f"- Splits: `{stats['splits']}`",
            f"- Class instances: `{dict(stats['class_instances'])}`",
            f"- Images exported: `{stats['images']}`",
            "",
            "## Train",
            "",
            "```powershell",
            "python .\\train_helmet_model.py --data .\\datasets\\hf_ppe_helmet\\data.yaml --clean --predict",
            "```",
            "",
            "## Notes",
            "",
            "- This is a practical training subset prepared for the local project.",
            "- If you want the larger source version, run `--config full`.",
            "",
        ]
    )
    (output_dir / "README.md").write_text(readme, encoding="utf-8")

    preview_dir = output_dir / "images" / "train"
    image_paths = sorted(preview_dir.glob("*.jpg"))[:9]
    if image_paths:
        thumbs = []
        for image_path in image_paths:
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            thumb = cv2.resize(image, (240, 160))
            cv2.putText(thumb, image_path.stem, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
            thumbs.append(thumb)
        if thumbs:
            rows_img = []
            for start in range(0, len(thumbs), 3):
                row = thumbs[start:start + 3]
                while len(row) < 3:
                    row.append(255 * row[0] * 0)
                rows_img.append(cv2.hconcat(row))
            mosaic = cv2.vconcat(rows_img)
            cv2.imwrite(str(output_dir / "preview_mosaic.jpg"), mosaic)


if __name__ == "__main__":
    raise SystemExit(main())
