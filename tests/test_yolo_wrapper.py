from unittest.mock import patch

import numpy as np

from vision_qa.yolo_detector import count_by_class, detect_objects


class FakeValue:
    def __init__(self, values):
        self.values = values

    def __getitem__(self, index):
        return FakeValue(self.values[index])

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self.values)

    def item(self):
        return self.values


class FakeBox:
    xyxy = FakeValue([[10, 12, 40, 50]])
    cls = FakeValue([1])
    conf = FakeValue([0.87])


class FakeModel:
    names = {1: "bicycle"}

    def __init__(self):
        self.call = None

    def predict(self, **kwargs):
        self.call = kwargs
        return [type("Result", (), {"names": self.names, "boxes": [FakeBox()]})()]


def test_yolo_wrapper_parses_mocked_model_without_download() -> None:
    model = FakeModel()
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    with patch("vision_qa.yolo_detector.load_model", return_value=model):
        detections, annotated = detect_objects(image, confidence=0.6)
    assert detections == [
        {
            "bbox": [10, 12, 40, 50],
            "class_id": 1,
            "class_name": "bicycle",
            "confidence": 0.87,
        }
    ]
    assert model.call["conf"] == 0.6
    assert model.call["source"].shape == image.shape
    assert annotated.shape == image.shape
    assert count_by_class(detections) == {"bicycle": 1}
