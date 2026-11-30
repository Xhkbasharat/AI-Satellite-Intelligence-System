
import cv2
import numpy as np


def validate_images(image1, image2):
    """Validate that two satellite images have matching dimensions."""

    if not isinstance(image1, np.ndarray) or not isinstance(image2, np.ndarray):
        raise TypeError("Both inputs must be NumPy arrays.")

    if image1.shape != image2.shape:
        raise ValueError(
            "Images must have identical dimensions. "
            "Align and resize them before comparison."
        )

    if image1.size == 0 or image2.size == 0:
        raise ValueError("Images cannot be empty.")

    if not np.isfinite(image1).all() or not np.isfinite(image2).all():
        raise ValueError("Images must contain only finite values.")

    if image1.ndim not in (2, 3):
        raise ValueError("Images must be grayscale or color arrays.")

    return True


def _to_uint8(image):
    """Convert an image to uint8 while supporting normalized float images."""

    image = np.asarray(image)

    if np.issubdtype(image.dtype, np.floating):
        minimum = float(image.min())
        maximum = float(image.max())

        if minimum >= 0.0 and maximum <= 1.0:
            image = image * 255.0
        else:
            image = np.clip(image, 0, 255)

    elif image.dtype != np.uint8:
        image = np.clip(image, 0, 255)

    return image.astype(np.uint8)


def detect_changes(image1, image2, threshold=30):
    """Detect pixel-level changes between two aligned images."""

    validate_images(image1, image2)

    if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 255:
        raise ValueError("Threshold must be between 0 and 255.")

    first = _to_uint8(image1)
    second = _to_uint8(image2)

    if first.ndim == 3:
        first = cv2.cvtColor(first, cv2.COLOR_RGB2GRAY)

    if second.ndim == 3:
        second = cv2.cvtColor(second, cv2.COLOR_RGB2GRAY)

    difference = cv2.absdiff(first, second)
    _, change_mask = cv2.threshold(
        difference,
        threshold,
        255,
        cv2.THRESH_BINARY,
    )

    changed_pixels = int(np.count_nonzero(change_mask))
    total_pixels = int(change_mask.size)

    change_percentage = (
        (changed_pixels / total_pixels) * 100.0
        if total_pixels
        else 0.0
    )

    return {
        "change_mask": change_mask,
        "difference": difference,
        "changed_pixels": changed_pixels,
        "total_pixels": total_pixels,
        "change_percentage": change_percentage,
    }


def compare_satellite_images(image1, image2, threshold=30):
    """Compare two images and return their change-analysis results."""

    return detect_changes(image1, image2, threshold=threshold)
