
import numpy as np
from sklearn.metrics import confusion_matrix


def calculate_metrics(
    predictions,
    targets,
    num_classes,
    ignore_index=255,
):
    """Calculate segmentation accuracy, IoU and Dice scores."""

    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")

    if len(predictions) != len(targets):
        raise ValueError(
            "Predictions and targets must have equal lengths."
        )

    if len(predictions) == 0:
        raise ValueError("Predictions and targets cannot be empty.")

    all_predictions = []
    all_targets = []

    for prediction, target in zip(predictions, targets):
        prediction = np.asarray(prediction)
        target = np.asarray(target)

        if prediction.shape != target.shape:
            raise ValueError(
                "Each prediction and target pair must have matching shapes."
            )

        if prediction.ndim != 2:
            raise ValueError("Segmentation arrays must be 2D.")

        prediction = prediction.reshape(-1)
        target = target.reshape(-1)

        valid = target != ignore_index

        prediction = prediction[valid]
        target = target[valid]

        if np.any(target < 0) or np.any(target >= num_classes):
            raise ValueError("Target contains invalid class IDs.")

        if np.any(prediction < 0) or np.any(prediction >= num_classes):
            raise ValueError("Prediction contains invalid class IDs.")

        all_predictions.extend(prediction.tolist())
        all_targets.extend(target.tolist())

    if not all_targets:
        return {
            "accuracy": 0.0,
            "mean_iou": 0.0,
            "mean_dice": 0.0,
            "class_iou": [0.0] * num_classes,
            "class_dice": [0.0] * num_classes,
        }

    matrix = confusion_matrix(
        all_targets,
        all_predictions,
        labels=list(range(num_classes)),
    )

    true_positive = np.diag(matrix).astype(np.float64)
    ground_truth_count = matrix.sum(axis=1).astype(np.float64)
    prediction_count = matrix.sum(axis=0).astype(np.float64)

    union = ground_truth_count + prediction_count - true_positive
    denominator = ground_truth_count + prediction_count

    class_iou = np.divide(
        true_positive,
        union,
        out=np.zeros(num_classes, dtype=np.float64),
        where=union != 0,
    )

    class_dice = np.divide(
        2.0 * true_positive,
        denominator,
        out=np.zeros(num_classes, dtype=np.float64),
        where=denominator != 0,
    )

    accuracy = float(true_positive.sum() / matrix.sum())

    return {
        "accuracy": accuracy,
        "mean_iou": float(class_iou.mean()),
        "mean_dice": float(class_dice.mean()),
        "class_iou": class_iou.tolist(),
        "class_dice": class_dice.tolist(),
    }
