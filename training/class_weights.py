
from pathlib import Path

import numpy as np
from PIL import Image

from src.constants import NUM_CLASSES, convert_loveda_mask, IGNORE_INDEX


def calculate_class_weights(
    mask_paths,
    num_classes=NUM_CLASSES,
    ignore_index=IGNORE_INDEX,
):
    """Calculate median-frequency class weights from segmentation masks."""

    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")

    if not mask_paths:
        raise ValueError("No mask paths were provided.")

    pixel_counts = np.zeros(num_classes, dtype=np.int64)

    for mask_path in mask_paths:
        mask_path = Path(mask_path)

        if not mask_path.is_file():
            raise FileNotFoundError(mask_path)

        with Image.open(mask_path) as image:
            original_mask = np.asarray(
                image.convert("L"),
                dtype=np.uint8,
            )

        converted_mask = convert_loveda_mask(original_mask)

        valid_pixels = converted_mask[
            converted_mask != ignore_index
        ]

        if valid_pixels.size:
            pixel_counts += np.bincount(
                valid_pixels,
                minlength=num_classes,
            )[:num_classes]

    frequencies = pixel_counts.astype(np.float64)

    total_pixels = frequencies.sum()

    if total_pixels == 0:
        raise ValueError("No valid class pixels were found.")

    frequencies /= total_pixels

    present_classes = frequencies > 0

    median_frequency = np.median(
        frequencies[present_classes]
    )

    weights = np.zeros(num_classes, dtype=np.float32)

    weights[present_classes] = (
        median_frequency / frequencies[present_classes]
    )

    return weights


def save_class_weights(weights, output_path):
    """Save calculated class weights as a NumPy file."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.save(output_path, np.asarray(weights, dtype=np.float32))

    return output_path


def load_class_weights(weights_path):
    """Load previously saved class weights."""

    weights_path = Path(weights_path)

    if not weights_path.is_file():
        raise FileNotFoundError(weights_path)

    weights = np.load(weights_path)

    if weights.ndim != 1:
        raise ValueError("Class weights must be a one-dimensional array.")

    if not np.isfinite(weights).all():
        raise ValueError("Class weights contain invalid values.")

    return weights.astype(np.float32)
