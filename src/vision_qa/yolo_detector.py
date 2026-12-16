"""Lazy Ultralytics wrapper for general-purpose object detection."""

from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vision_qa.defects import _as_bgr


@lru_cache(maxsize=2)
def load_model(model_path: str = "yolov8n.pt") -> Any:
    """Load a model once per path; Ultralytics downloads missing weights."""
    from ultralytics import YOLO

    return YOLO(model_path)


def detect_objects(
    image: np.ndarray,
    confidence: float = 0.25,
    model_path: str | Path = "yolov8n.pt",
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Run general object detection and return boxes and an annotated image."""
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("Confidence must be between 0 and 1.")
    bgr = _as_bgr(image)
    model = load_model(str(model_path))
    results = model.predict(source=bgr, conf=confidence, verbose=False)
    detections: list[dict[str, Any]] = []
    annotated = bgr.copy()
    if not results:
        return detections, annotated

    result = results[0]
    names = result.names
    boxes = result.boxes
    if boxes is None:
        return detections, annotated
    for box in boxes:
        coords = box.xyxy[0].detach().cpu().numpy().astype(int).tolist()
        class_id = int(box.cls[0].detach().cpu().item())
        score = float(box.conf[0].detach().cpu().item())
        class_name = str(names[class_id])
        detections.append(
            {
                "bbox": coords,
                "class_id": class_id,
                "class_name": class_name,
                "confidence": round(score, 4),
            }
        )
        x1, y1, x2, y2 = coords
        label = f"{class_name} {score:.2f}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 180, 0), 2)
        cv2.putText(
            annotated,
            label,
            (x1, max(14, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 180, 0),
            1,
            cv2.LINE_AA,
        )
    return detections, annotated


def count_by_class(detections: list[dict[str, Any]]) -> dict[str, int]:
    """Count object detections by their model-provided class name."""
    counts: dict[str, int] = {}
    for detection in detections:
        name = str(detection["class_name"])
        counts[name] = counts.get(name, 0) + 1
    return counts
