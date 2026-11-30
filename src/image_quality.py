
import numpy as np


def assess_image_quality(image):
    """
    Calculate basic image-quality indicators.

    Args:
        image: Image array shaped (H, W, C) or (H, W).

    Returns:
        Dictionary containing image-quality measurements.
    """

    image = np.asarray(image)

    if image.size == 0:
        raise ValueError("Image cannot be empty.")

    if image.ndim not in (2, 3):
        raise ValueError("Image must be grayscale or multi-channel.")

    if not np.issubdtype(image.dtype, np.number):
        raise ValueError("Image must contain numeric values.")

    if not np.all(np.isfinite(image)):
        raise ValueError("Image contains NaN or infinite values.")

    image_float = image.astype(np.float64)

    minimum = float(np.min(image_float))
    maximum = float(np.max(image_float))
    mean = float(np.mean(image_float))
    standard_deviation = float(np.std(image_float))

    if image.ndim == 3:
        grayscale = np.mean(image_float, axis=2)
    else:
        grayscale = image_float

    if min(grayscale.shape) < 3:
        sharpness = 0.0
    else:
        padded = np.pad(grayscale, 1, mode="edge")

        laplacian = (
            padded[:-2, 1:-1]
            + padded[2:, 1:-1]
            + padded[1:-1, :-2]
            + padded[1:-1, 2:]
            - 4 * grayscale
        )

        sharpness = float(np.var(laplacian))

    return {
        "height": int(image.shape[0]),
        "width": int(image.shape[1]),
        "channels": 1 if image.ndim == 2 else int(image.shape[2]),
        "minimum": minimum,
        "maximum": maximum,
        "mean": mean,
        "standard_deviation": standard_deviation,
        "sharpness": sharpness,
    }
