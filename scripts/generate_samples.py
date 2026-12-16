"""Generate deterministic synthetic inspection images and YOLO demo scenes."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def make_surface(
    rng: np.random.Generator,
    defect_type: str | None,
    width: int = 256,
    height: int = 256,
    subtle: bool = False,
) -> np.ndarray:
    x_gradient = np.linspace(-12, 12, width, dtype=np.float32)[None, :]
    y_gradient = np.linspace(-7, 7, height, dtype=np.float32)[:, None]
    noise = rng.normal(0, 5.5, (height, width)).astype(np.float32)
    surface = np.clip(128 + x_gradient + y_gradient + noise, 0, 255).astype(np.uint8)
    image = cv2.cvtColor(surface, cv2.COLOR_GRAY2BGR)
    dark_value = 118 if subtle else 45

    if defect_type == "scratch":
        start = (int(rng.integers(20, width - 35)), int(rng.integers(20, height - 35)))
        end = (
            int(np.clip(start[0] + rng.integers(35, 100), 0, width - 1)),
            int(np.clip(start[1] + rng.integers(-20, 25), 0, height - 1)),
        )
        cv2.line(image, start, end, (dark_value,) * 3, int(rng.integers(2, 4)), cv2.LINE_AA)
    elif defect_type == "spot":
        center = (int(rng.integers(25, width - 25)), int(rng.integers(25, height - 25)))
        radius = int(rng.integers(4, 9))
        cv2.ellipse(image, center, (radius + 2, radius), 0, 0, 360, (dark_value + 5,) * 3, -1)
        secondary_value = 120 if subtle else 72
        cv2.ellipse(image, (center[0] + 2, center[1] - 2), (radius, radius - 1), 0, 0, 360, (secondary_value,) * 3, -1)
    elif defect_type == "crack":
        x = int(rng.integers(25, width - 80))
        y = int(rng.integers(25, height - 80))
        points = np.array(
            [[x, y], [x + 20, y + 10], [x + 38, y - 2], [x + 55, y + 16], [x + 75, y + 8]],
            dtype=np.int32,
        )
        cv2.polylines(image, [points], False, (dark_value - 10,) * 3, 3, cv2.LINE_AA)
    return image


def _draw_bottle(image: np.ndarray, center_x: int, color: tuple[int, int, int]) -> None:
    cv2.rectangle(image, (center_x - 17, 112), (center_x + 17, 208), color, -1)
    cv2.ellipse(image, (center_x, 112), (17, 9), 0, 180, 360, color, -1)
    cv2.rectangle(image, (center_x - 9, 86), (center_x + 9, 116), color, -1)
    cv2.rectangle(image, (center_x - 10, 78), (center_x + 10, 88), (35, 35, 35), -1)
    cv2.rectangle(image, (center_x - 12, 142), (center_x + 12, 164), (235, 230, 215), -1)


def make_demo_scenes(samples_dir: Path) -> None:
    samples_dir.mkdir(parents=True, exist_ok=True)
    line = np.full((280, 480, 3), (105, 105, 105), dtype=np.uint8)
    cv2.rectangle(line, (0, 214), (479, 279), (55, 55, 55), -1)
    for center, color in zip((100, 240, 380), ((30, 50, 220), (30, 180, 40), (210, 80, 25))):
        _draw_bottle(line, center, color)
    cv2.imwrite(str(samples_dir / "sample_packing_line.png"), line)

    boxes = np.full((280, 480, 3), (185, 198, 208), dtype=np.uint8)
    for x, y, size in ((60, 110, 110), (185, 145, 90), (305, 95, 125)):
        cv2.rectangle(boxes, (x, y), (x + size, y + size), (120, 150, 178), -1)
        cv2.line(boxes, (x, y), (x + size // 2, y - 28), (90, 120, 150), 3)
        cv2.line(boxes, (x + size, y), (x + size // 2, y - 28), (90, 120, 150), 3)
        cv2.line(boxes, (x + size // 2, y - 28), (x + size // 2, y + size // 2), (90, 120, 150), 2)
    cv2.imwrite(str(samples_dir / "sample_boxes.png"), boxes)

    apples = np.full((280, 480, 3), (215, 225, 232), dtype=np.uint8)
    for center_x, color in zip((100, 240, 380), ((25, 30, 205), (20, 155, 35), (25, 30, 205))):
        center = (center_x, 140)
        cv2.ellipse(apples, center, (45, 48), 0, 0, 360, color, -1)
        cv2.ellipse(apples, (center[0] - 14, center[1] - 17), (8, 14), -20, 0, 360, (75, 110, 230), -1)
        cv2.line(apples, (center[0], center[1] - 45), (center[0] + 3, center[1] - 62), (45, 80, 35), 5)
        cv2.ellipse(apples, (center[0] + 14, center[1] - 56), (13, 6), -25, 0, 360, (35, 135, 45), -1)
    cv2.imwrite(str(samples_dir / "sample_apples.png"), apples)

    surface = make_surface(np.random.default_rng(42), "scratch", 480, 280)
    cv2.imwrite(str(samples_dir / "sample_metal_surface.png"), surface)


def generate_samples(
    output_dir: Path, samples_dir: Path, count: int = 200, seed: int = 42
) -> list[dict[str, str | int]]:
    if count < 2:
        raise ValueError("count must be at least 2.")
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    defect_types = ["scratch", "spot", "crack"]
    defect_count = count // 2
    records: list[dict[str, str | int]] = []
    for index in range(count):
        defect_type = None
        if index < defect_count:
            defect_type = defect_types[int(rng.integers(0, len(defect_types)))]
        subtle = defect_type is not None and rng.random() < 0.12
        image = make_surface(rng, defect_type, subtle=subtle)
        filename = f"surface_{index:04d}.png"
        if not cv2.imwrite(str(output_dir / filename), image):
            raise OSError(f"Could not write generated image: {output_dir / filename}")
        records.append(
            {
                "filename": filename,
                "has_defect": int(defect_type is not None),
                "defect_type": defect_type or "none",
            }
        )
    rng.shuffle(records)
    with (output_dir / "labels.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["filename", "has_defect", "defect_type"])
        writer.writeheader()
        writer.writerows(records)
    make_demo_scenes(samples_dir)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "synthetic")
    parser.add_argument("--samples-dir", type=Path, default=ROOT / "data" / "samples")
    args = parser.parse_args()
    records = generate_samples(args.output_dir, args.samples_dir, args.count, args.seed)
    defects = sum(int(row["has_defect"]) for row in records)
    print(f"Generated {len(records)} images ({defects} labelled with defects).")
    print(f"Labels: {args.output_dir / 'labels.csv'}")
    print(f"YOLO demo scenes: {args.samples_dir}")


if __name__ == "__main__":
    main()
