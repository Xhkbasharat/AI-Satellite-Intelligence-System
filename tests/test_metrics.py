
import numpy as np
import pytest

from training.metrics import calculate_metrics


def test_perfect_predictions():
    targets = [
        np.array([[0, 1], [2, 3]])
    ]

    predictions = [
        np.array([[0, 1], [2, 3]])
    ]

    result = calculate_metrics(
        predictions,
        targets,
        num_classes=4,
    )

    assert result["accuracy"] == 1.0
    assert result["mean_iou"] == 1.0
    assert result["mean_dice"] == 1.0


def test_completely_incorrect_predictions():
    targets = [
        np.array([[0, 0], [0, 0]])
    ]

    predictions = [
        np.array([[1, 1], [1, 1]])
    ]

    result = calculate_metrics(
        predictions,
        targets,
        num_classes=2,
    )

    assert result["accuracy"] == 0.0
    assert result["mean_iou"] == 0.0


def test_ignore_index_is_excluded():
    targets = [
        np.array([[0, 1], [255, 255]])
    ]

    predictions = [
        np.array([[0, 1], [0, 1]])
    ]

    result = calculate_metrics(
        predictions,
        targets,
        num_classes=2,
        ignore_index=255,
    )

    assert result["accuracy"] == 1.0
    assert result["mean_iou"] == 1.0


def test_class_scores_are_returned():
    targets = [
        np.array([[0, 1], [2, 3]])
    ]

    predictions = [
        np.array([[0, 1], [2, 3]])
    ]

    result = calculate_metrics(
        predictions,
        targets,
        num_classes=4,
    )

    assert len(result["class_iou"]) == 4
    assert len(result["class_dice"]) == 4


def test_mismatched_list_lengths():
    with pytest.raises(ValueError):
        calculate_metrics(
            [np.zeros((2, 2))],
            [],
            num_classes=2,
        )


def test_mismatched_array_shapes():
    predictions = [np.zeros((2, 2))]
    targets = [np.zeros((3, 3))]

    with pytest.raises(ValueError):
        calculate_metrics(
            predictions,
            targets,
            num_classes=2,
        )


def test_invalid_class_ids():
    predictions = [np.array([[0, 1]])]
    targets = [np.array([[0, 8]])]

    with pytest.raises(ValueError):
        calculate_metrics(
            predictions,
            targets,
            num_classes=2,
        )


def test_empty_inputs():
    with pytest.raises(ValueError):
        calculate_metrics(
            [],
            [],
            num_classes=2,
        )


def test_all_pixels_ignored():
    predictions = [np.array([[0, 1], [1, 0]])]
    targets = [np.full((2, 2), 255)]

    result = calculate_metrics(
        predictions,
        targets,
        num_classes=2,
    )

    assert result["accuracy"] == 0.0
    assert result["mean_iou"] == 0.0
    assert result["mean_dice"] == 0.0


def test_invalid_num_classes():
    with pytest.raises(ValueError):
        calculate_metrics(
            [np.zeros((2, 2))],
            [np.zeros((2, 2))],
            num_classes=1,
        )
