"""Tune detector settings on a training split and report held-out test metrics."""

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from vision_qa.defects import detect_defects, read_image
from vision_qa.evaluate import calculate_metrics, load_labels, predict_labels, stratified_split


ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = (8, 12, 16, 20, 24, 28)
MIN_AREAS = (4, 8, 12, 18, 25)


def select_parameters(
    image_dir: Path, tune_labels: pd.DataFrame
) -> tuple[int, int, dict[str, Any]]:
    best: tuple[float, float, int, int, dict[str, Any]] | None = None
    for threshold in THRESHOLDS:
        for min_area in MIN_AREAS:
            predictions, _ = predict_labels(image_dir, tune_labels, threshold, min_area)
            metrics = calculate_metrics(tune_labels["has_defect"].tolist(), predictions)
            candidate = (
                metrics["f1"],
                metrics["precision"],
                threshold,
                min_area,
                metrics,
            )
            if best is None or candidate[:4] > best[:4]:
                best = candidate
    assert best is not None
    return best[2], best[3], best[4]


def write_confusion_matrix(matrix: list[list[int]], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(5, 4))
    axis.imshow(matrix, cmap="Blues")
    axis.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Pass", "Defect"],
        yticklabels=["Pass", "Defect"],
        xlabel="Predicted label",
        ylabel="Actual label",
        title="Held-out test confusion matrix",
    )
    for row in range(2):
        for column in range(2):
            axis.text(column, row, str(matrix[row][column]), ha="center", va="center")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def write_before_after(image_dir: Path, filename: str, threshold: int, min_area: int, path: Path) -> None:
    image = read_image(image_dir / filename)
    defects, annotated = detect_defects(image, threshold=threshold, min_area=min_area)
    height, width = image.shape[:2]
    canvas = cv2.hconcat((image, annotated))
    cv2.putText(canvas, "Original", (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(canvas, f"Detected regions: {len(defects)}", (width + 12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), canvas)


def run_evaluation(
    image_dir: Path, labels_path: Path, reports_dir: Path, seed: int = 42
) -> dict[str, Any]:
    labels = load_labels(labels_path)
    tune_labels, test_labels = stratified_split(labels, test_fraction=0.30, seed=seed)
    threshold, min_area, tune_metrics = select_parameters(image_dir, tune_labels)
    predictions, errors = predict_labels(image_dir, test_labels, threshold, min_area)
    metrics = calculate_metrics(test_labels["has_defect"].tolist(), predictions)
    metrics["misclassified"] = errors
    report: dict[str, Any] = {
        "dataset": {
            "images": len(labels),
            "defect_images": int(labels["has_defect"].sum()),
            "clean_images": int((~labels["has_defect"]).sum()),
            "tune_images": len(tune_labels),
            "test_images": len(test_labels),
            "seed": seed,
            "split": "Stratified 70/30; parameters selected using the tune split only.",
        },
        "parameters": {"threshold": threshold, "min_area": min_area},
        "tune_metrics": {key: value for key, value in tune_metrics.items() if key != "misclassified"},
        "test_metrics": metrics,
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    write_confusion_matrix(metrics["confusion_matrix"], reports_dir / "figures" / "confusion_matrix.png")
    defect_candidates = test_labels.loc[test_labels["has_defect"].astype(bool), "filename"]
    if not defect_candidates.empty:
        write_before_after(
            image_dir,
            str(defect_candidates.iloc[0]),
            threshold,
            min_area,
            reports_dir / "figures" / "synthetic_before_after.png",
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, default=ROOT / "data" / "synthetic")
    parser.add_argument("--labels", type=Path, default=ROOT / "data" / "synthetic" / "labels.csv")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = run_evaluation(args.image_dir, args.labels, args.reports_dir, args.seed)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
