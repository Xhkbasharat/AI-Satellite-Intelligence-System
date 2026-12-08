
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.constants import CLASS_NAMES


def generate_prediction_report(
    prediction,
    image_path,
    output_path,
):
    """Generate and save a JSON segmentation prediction report."""

    prediction = np.asarray(prediction)

    if prediction.ndim != 2:
        raise ValueError("Prediction must be a two-dimensional mask.")

    if prediction.size == 0:
        raise ValueError("Prediction mask cannot be empty.")

    if not np.issubdtype(prediction.dtype, np.integer):
        raise TypeError("Prediction mask must contain integer class IDs.")

    class_ids = set(np.unique(prediction).tolist())

    invalid_ids = class_ids - set(CLASS_NAMES.keys())

    if invalid_ids:
        raise ValueError(
            f"Prediction contains unknown class IDs: {sorted(invalid_ids)}"
        )

    total_pixels = int(prediction.size)
    class_statistics = {}

    for class_id, class_name in CLASS_NAMES.items():
        pixel_count = int(np.count_nonzero(prediction == class_id))

        class_statistics[str(class_id)] = {
            "class_name": class_name,
            "pixel_count": pixel_count,
            "percentage": round(
                (pixel_count / total_pixels) * 100,
                4,
            ),
        }

    report = {
        "image_path": str(image_path),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "image_dimensions": {
            "height": int(prediction.shape[0]),
            "width": int(prediction.shape[1]),
        },
        "total_pixels": total_pixels,
        "classes": class_statistics,
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    return report
