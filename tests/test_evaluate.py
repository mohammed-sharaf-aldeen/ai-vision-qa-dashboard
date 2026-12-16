import pytest

from vision_qa.evaluate import calculate_metrics


def test_metrics_on_known_binary_values() -> None:
    metrics = calculate_metrics([0, 0, 1, 1], [0, 1, 1, 0])
    assert metrics["confusion_matrix"] == [[1, 1], [1, 1]]
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5
    assert metrics["accuracy"] == 0.5


def test_metric_inputs_must_have_equal_nonzero_lengths() -> None:
    with pytest.raises(ValueError, match="same number"):
        calculate_metrics([1], [])
    with pytest.raises(ValueError, match="At least one"):
        calculate_metrics([], [])
