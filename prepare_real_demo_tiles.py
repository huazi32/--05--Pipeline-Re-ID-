from __future__ import annotations

import argparse
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "sample_media" / "real_demo" / "assests" / "thumbnail.jpg"
DEFAULT_OUTPUT = ROOT / "sample_media" / "real_demo" / "tiles"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Split the real demo montage into single-tile images.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="Path to the montage image.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Directory for generated tiles.")
    parser.add_argument("--rows", type=int, default=4, help="Number of grid rows.")
    parser.add_argument("--cols", type=int, default=4, help="Number of grid columns.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(input_path))
    if image is None:
        raise SystemExit(f"Unable to read montage image: {input_path}")

    height, width = image.shape[:2]
    tile_h = height // args.rows
    tile_w = width // args.cols

    count = 0
    for row in range(args.rows):
        for col in range(args.cols):
            y1 = row * tile_h
            y2 = (row + 1) * tile_h if row < args.rows - 1 else height
            x1 = col * tile_w
            x2 = (col + 1) * tile_w if col < args.cols - 1 else width
            tile = image[y1:y2, x1:x2]
            count += 1
            output_path = output_dir / f"tile_{count:02d}.jpg"
            cv2.imwrite(str(output_path), tile)

    print(f"Generated {count} tiles in {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
