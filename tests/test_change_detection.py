
import numpy as np
import pytest

from src.change_detection import (
    validate_images,
    detect_changes,
    compare_satellite_images,
)


def test_validate_matching_images():
    image1 = np.zeros((64, 64, 3), dtype=np.uint8)
    image2 = np.ones((64, 64, 3), dtype=np.uint8)

    assert validate_images(image1, image2) is True


def test_validate_different_shapes():
    image1 = np.zeros((64, 64, 3), dtype=np.uint8)
    image2 = np.zeros((32, 32, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        validate_images(image1, image2)


def test_detect_no_changes():
    image = np.zeros((32, 32, 3), dtype=np.uint8)

    result = detect_changes(image, image)

    assert result["change_percentage"] == 0.0
    assert result["changed_pixels"] == 0
    assert np.count_nonzero(result["change_mask"]) == 0


def test_detect_changes():
    image1 = np.zeros((32, 32, 3), dtype=np.uint8)
    image2 = image1.copy()
    image2[0:16, 0:16] = 255

    result = detect_changes(image1, image2, threshold=30)

    assert result["changed_pixels"] > 0
    assert result["change_percentage"] > 0
    assert result["change_mask"].shape == (32, 32)


def test_normalized_float_images():
    image1 = np.zeros((20, 20, 3), dtype=np.float32)
    image2 = image1.copy()
    image2[:, :, :] = 1.0

    result = detect_changes(image1, image2, threshold=30)

    assert result["change_percentage"] == 100.0


def test_grayscale_images():
    image1 = np.zeros((20, 20), dtype=np.uint8)
    image2 = np.full((20, 20), 255, dtype=np.uint8)

    result = detect_changes(image1, image2)

    assert result["change_percentage"] == 100.0


def test_invalid_threshold():
    image = np.zeros((20, 20), dtype=np.uint8)

    with pytest.raises(ValueError):
        detect_changes(image, image, threshold=300)


def test_invalid_image_type():
    with pytest.raises(TypeError):
        validate_images("not an image", np.zeros((10, 10)))


def test_non_finite_image_values():
    image1 = np.zeros((10, 10), dtype=np.float32)
    image2 = image1.copy()
    image2[0, 0] = np.nan

    with pytest.raises(ValueError):
        detect_changes(image1, image2)


def test_compare_satellite_images():
    image1 = np.zeros((16, 16, 3), dtype=np.uint8)
    image2 = np.full((16, 16, 3), 255, dtype=np.uint8)

    result = compare_satellite_images(image1, image2)

    assert "change_mask" in result
    assert "difference" in result
    assert "change_percentage" in result
