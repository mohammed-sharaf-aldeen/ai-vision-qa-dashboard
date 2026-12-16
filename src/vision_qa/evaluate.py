"""Metrics and dataset evaluation helpers."""

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from vision_qa.defects import detect_defects, read_image


def calculate_metrics(
    y_true: Iterable[bool | int], y_pred: Iterable[bool | int]
) -> dict[str, Any]:
    """Calculate binary metrics and a [[TN, FP], [FN, TP]] confusion matrix."""
    truth = [bool(value) for value in y_true]
    predictions = [bool(value) for value in y_pred]
    if len(truth) != len(predictions):
        raise ValueError("y_true and y_pred must have the same number of values.")
    if not truth:
        raise ValueError("At least one labelled example is required.")

    tn = sum(not actual and not predicted for actual, predicted in zip(truth, predictions))
    fp = sum(not actual and predicted for actual, predicted in zip(truth, predictions))
    fn = sum(actual and not predicted for actual, predicted in zip(truth, predictions))
    tp = sum(actual and predicted for actual, predicted in zip(truth, predictions))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(truth)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "support": len(truth),
    }


def stratified_split(
    labels: pd.DataFrame, test_fraction: float = 0.30, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split labels by class so tuning and test sets retain class balance."""
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 and 1.")
    rng = np.random.default_rng(seed)
    tune_rows: list[int] = []
    test_rows: list[int] = []
    for _, group in labels.groupby("has_defect", sort=True):
        indices = group.index.to_numpy().copy()
        rng.shuffle(indices)
        test_count = max(1, round(len(indices) * test_fraction))
        test_rows.extend(indices[:test_count].tolist())
        tune_rows.extend(indices[test_count:].tolist())
    return (
        labels.loc[sorted(tune_rows)].reset_index(drop=True),
        labels.loc[sorted(test_rows)].reset_index(drop=True),
    )


def predict_labels(
    image_dir: str | Path,
    labels: pd.DataFrame,
    threshold: int,
    min_area: float,
) -> tuple[list[bool], list[dict[str, Any]]]:
    """Predict an image-level defect flag for each row and retain errors."""
    predictions: list[bool] = []
    rows: list[dict[str, Any]] = []
    for row in labels.itertuples(index=False):
        path = Path(image_dir) / row.filename
        detections, _ = detect_defects(
            read_image(path), threshold=threshold, min_area=min_area
        )
        predicted = bool(detections)
        actual = bool(row.has_defect)
        predictions.append(predicted)
        if actual != predicted:
            rows.append(
                {
                    "filename": row.filename,
                    "actual": actual,
                    "predicted": predicted,
                    "detections": len(detections),
                    "defect_type": row.defect_type,
                }
            )
    return predictions, rows


def evaluate_labeled_folder(
    image_dir: str | Path,
    labels: pd.DataFrame,
    threshold: int,
    min_area: float,
) -> dict[str, Any]:
    predictions, errors = predict_labels(image_dir, labels, threshold, min_area)
    metrics = calculate_metrics(labels["has_defect"].tolist(), predictions)
    metrics["misclassified"] = errors
    return metrics


def load_labels(csv_path: str | Path) -> pd.DataFrame:
    labels = pd.read_csv(csv_path)
    required = {"filename", "has_defect", "defect_type"}
    missing = required.difference(labels.columns)
    if missing:
        raise ValueError(f"Labels CSV is missing columns: {', '.join(sorted(missing))}")
    if labels.empty:
        raise ValueError("Labels CSV contains no examples.")
    labels["has_defect"] = labels["has_defect"].astype(bool)
    return labels
