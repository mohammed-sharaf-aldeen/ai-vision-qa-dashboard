import time

import cv2
import numpy as np
import pytest

from vision_qa.defects import detect_defects, inspect_image, read_image


def clean_surface(size: int = 256) -> np.ndarray:
    rng = np.random.default_rng(9)
    image = np.full((size, size), 128, dtype=np.uint8)
    noise = rng.normal(0, 1.0, image.shape).astype(np.int16)
    return np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def test_clean_surface_passes() -> None:
    result = inspect_image(clean_surface())
    assert result["verdict"] == "PASS"
    assert result["defects"] == []


def test_drawn_scratch_is_detected() -> None:
    image = clean_surface()
    cv2.line(image, (35, 80), (210, 90), 35, 3)
    detections, _ = detect_defects(image, threshold=14, min_area=10)
    assert detections


def test_tiny_speck_below_minimum_area_is_ignored() -> None:
    image = clean_surface()
    cv2.circle(image, (128, 128), 1, 25, -1)
    detections, _ = detect_defects(image, threshold=12, min_area=20)
    assert detections == []


def test_very_noisy_surface_is_processed() -> None:
    rng = np.random.default_rng(10)
    noisy = rng.integers(0, 256, (256, 256), dtype=np.uint8)
    detections, annotated = detect_defects(noisy, threshold=32, min_area=25)
    assert isinstance(detections, list)
    assert annotated.shape == (256, 256, 3)


@pytest.mark.parametrize(
    "image",
    [np.array([], dtype=np.uint8), np.zeros((12, 12, 2), dtype=np.uint8)],
)
def test_invalid_image_is_rejected(image: np.ndarray) -> None:
    with pytest.raises(ValueError, match="Image"):
        detect_defects(image)


def test_unreadable_file_raises_clear_value_error(tmp_path) -> None:
    image_path = tmp_path / "empty.png"
    image_path.write_bytes(b"")
    with pytest.raises(ValueError, match="Unable to read image"):
        read_image(image_path)


def test_grayscale_and_alpha_images_are_supported() -> None:
    gray = clean_surface()
    rgba = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGRA)
    for image in (gray, rgba):
        detections, annotated = detect_defects(image)
        assert detections == []
        assert annotated.shape == (256, 256, 3)


def test_large_image_finishes_within_five_seconds() -> None:
    image = clean_surface(2048)
    start = time.perf_counter()
    detect_defects(image)
    assert time.perf_counter() - start < 5
