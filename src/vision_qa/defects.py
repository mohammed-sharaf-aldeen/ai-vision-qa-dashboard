"""Classical OpenCV surface-defect detection."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vision_qa import config


def _as_bgr(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Image is empty or invalid.")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError("Image must be grayscale, BGR, or BGRA.")
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image.copy()


def read_image(path: str | Path) -> np.ndarray:
    """Read an image from disk or raise a clear error if it cannot be decoded."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Unable to read image: {path}")
    return _as_bgr(image)


def preprocess_image(
    image: np.ndarray, background_sigma: float = config.BACKGROUND_SIGMA
) -> tuple[np.ndarray, np.ndarray]:
    """Return grayscale image and absolute local contrast from its background."""
    bgr = _as_bgr(image)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(
        gray, (config.BLUR_KERNEL_SIZE, config.BLUR_KERNEL_SIZE), 0
    )
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=background_sigma)
    residual = cv2.absdiff(blurred, background)
    return gray, residual


def detect_defects(
    image: np.ndarray,
    threshold: int = config.THRESHOLD_VALUE,
    min_area: float = config.MIN_CONTOUR_AREA,
    background_sigma: float = config.BACKGROUND_SIGMA,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Find high-contrast surface regions and return detections and annotation."""
    bgr = _as_bgr(image)
    _, residual = preprocess_image(bgr, background_sigma=background_sigma)
    _, binary = cv2.threshold(residual, threshold, 255, cv2.THRESH_BINARY)
    kernel_size = config.MORPHOLOGY_KERNEL_SIZE
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(
        cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    defects: list[dict[str, Any]] = []
    annotated = bgr.copy()
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        aspect_ratio = max(width, height) / max(1, min(width, height))
        defect_type = "scratch" if aspect_ratio >= config.SCRATCH_ASPECT_RATIO else "spot"
        defects.append(
            {
                "bbox": [int(x), int(y), int(width), int(height)],
                "area": round(area, 2),
                "type": defect_type,
            }
        )
        cv2.rectangle(annotated, (x, y), (x + width, y + height), (0, 0, 255), 2)
        cv2.putText(
            annotated,
            defect_type,
            (x, max(14, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )

    defects.sort(key=lambda item: (item["bbox"][1], item["bbox"][0]))
    return defects, annotated


def inspect_image(
    image: np.ndarray,
    threshold: int = config.THRESHOLD_VALUE,
    min_area: float = config.MIN_CONTOUR_AREA,
) -> dict[str, Any]:
    """Convenience result including the human-readable pass/fail verdict."""
    detections, annotated = detect_defects(image, threshold, min_area)
    return {
        "verdict": "DEFECT" if detections else "PASS",
        "defects": detections,
        "annotated": annotated,
    }
