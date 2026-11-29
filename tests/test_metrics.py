
import numpy as np

from training.metrics import (
    calculate_confusion_matrix,
    calculate_iou,
    calculate_dice,
    calculate_pixel_accuracy,
    calculate_segmentation_metrics,
)


def test_confusion_matrix_shape():
    targets = np.array([0, 1, 2, 1])
    predictions = np.array([0, 1, 1, 1])

    result = calculate_confusion_matrix(
        predictions,
        targets,
        num_classes=3,
    )

    assert result.shape == (3, 3)


def test_pixel_accuracy():
    confusion = np.array([
        [3, 0],
        [1, 2],
    ])

    accuracy = calculate_pixel_accuracy(confusion)

    assert accuracy == 5 / 6


def test_iou_values():
    confusion = np.array([
        [3, 1],
        [1, 3],
    ])

    result = calculate_iou(confusion)

    assert np.allclose(result, [0.6, 0.6])


def test_dice_values():
    confusion = np.array([
        [3, 1],
        [1, 3],
    ])

    result = calculate_dice(confusion)

    assert np.allclose(result, [0.75, 0.75])


def test_combined_segmentation_metrics():
    targets = np.array([0, 1, 2, 1])
    predictions = np.array([0, 1, 1, 1])

    result = calculate_segmentation_metrics(
        predictions,
        targets,
        num_classes=3,
    )

    assert "pixel_accuracy" in result
    assert "mean_iou" in result
    assert "mean_dice" in result
    assert "confusion_matrix" in result
