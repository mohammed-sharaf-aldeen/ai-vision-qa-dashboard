"""Inspect one image or a folder of images from the command line."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from vision_qa.defects import detect_defects, read_image
from vision_qa.yolo_detector import count_by_class, detect_objects


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def inspect(path: Path, method: str, threshold: int, min_area: float, confidence: float) -> dict[str, Any]:
    image = read_image(path)
    if method == "opencv":
        detections, _ = detect_defects(image, threshold=threshold, min_area=min_area)
        return {
            "filename": str(path),
            "method": method,
            "verdict": "DEFECT" if detections else "PASS",
            "detection_count": len(detections),
            "detections": detections,
        }
    detections, _ = detect_objects(image, confidence=confidence)
    return {
        "filename": str(path),
        "method": method,
        "verdict": "OBJECTS_FOUND" if detections else "NO_OBJECTS",
        "detection_count": len(detections),
        "counts_by_class": count_by_class(detections),
        "detections": detections,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--method", choices=("opencv", "yolo"), default="opencv")
    parser.add_argument("--threshold", type=int, default=12)
    parser.add_argument("--min-area", type=float, default=25)
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()
    if args.input.is_dir():
        paths = sorted(path for path in args.input.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    else:
        paths = [args.input]
    if not paths:
        parser.error(f"No supported images found in {args.input}")

    results = []
    failed = False
    for path in paths:
        try:
            results.append(inspect(path, args.method, args.threshold, args.min_area, args.confidence))
        except (OSError, ValueError) as error:
            failed = True
            print(f"{path}: {error}", file=sys.stderr)
    print(json.dumps(results, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
