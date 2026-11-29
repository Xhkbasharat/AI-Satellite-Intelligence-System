
import numpy as np
from sklearn.metrics import confusion_matrix


def calculate_confusion_matrix(
    predictions,
    targets,
    num_classes=5,
):
    """Calculate a confusion matrix for segmentation predictions."""

    predictions = np.asarray(predictions).reshape(-1)
    targets = np.asarray(targets).reshape(-1)

    if predictions.shape != targets.shape:
        raise ValueError("Predictions and targets must have matching shapes.")

    labels = list(range(num_classes))

    return confusion_matrix(
        targets,
        predictions,
        labels=labels,
    )


def calculate_iou(confusion):
    """Calculate Intersection over Union for each class."""

    confusion = np.asarray(confusion, dtype=np.float64)

    true_positive = np.diag(confusion)
    false_positive = confusion.sum(axis=0) - true_positive
    false_negative = confusion.sum(axis=1) - true_positive

    denominator = (
        true_positive + false_positive + false_negative
    )

    return np.divide(
        true_positive,
        denominator,
        out=np.full_like(true_positive, np.nan),
        where=denominator != 0,
    )


def calculate_dice(confusion):
    """Calculate the Dice coefficient for each class."""

    confusion = np.asarray(confusion, dtype=np.float64)

    true_positive = np.diag(confusion)
    total = confusion.sum(axis=0) + confusion.sum(axis=1)

    return np.divide(
        2 * true_positive,
        total,
        out=np.full_like(true_positive, np.nan),
        where=total != 0,
    )


def calculate_pixel_accuracy(confusion):
    """Calculate overall pixel classification accuracy."""

    confusion = np.asarray(confusion, dtype=np.float64)

    total_pixels = confusion.sum()

    if total_pixels == 0:
        return 0.0

    return float(np.trace(confusion) / total_pixels)


def calculate_segmentation_metrics(
    predictions,
    targets,
    num_classes=5,
):
    """Calculate overall and per-class segmentation metrics."""

    confusion = calculate_confusion_matrix(
        predictions,
        targets,
        num_classes,
    )

    iou = calculate_iou(confusion)
    dice = calculate_dice(confusion)

    return {
        "confusion_matrix": confusion,
        "pixel_accuracy": calculate_pixel_accuracy(confusion),
        "per_class_iou": iou,
        "mean_iou": float(np.nanmean(iou)) if np.any(np.isfinite(iou)) else 0.0,
        "per_class_dice": dice,
        "mean_dice": float(np.nanmean(dice)) if np.any(np.isfinite(dice)) else 0.0,
    }
