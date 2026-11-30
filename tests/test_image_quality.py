
import numpy as np
import pytest

from src.image_quality import assess_image_quality


def test_assess_rgb_image():
    image = np.random.randint(
        0, 256, (64, 64, 3), dtype=np.uint8
    )

    result = assess_image_quality(image)

    assert result["height"] == 64
    assert result["width"] == 64
    assert result["channels"] == 3
    assert result["maximum"] <= 255


def test_assess_grayscale_image():
    image = np.zeros((32, 32), dtype=np.uint8)

    result = assess_image_quality(image)

    assert result["height"] == 32
    assert result["width"] == 32
    assert result["channels"] == 1


def test_assess_image_rejects_empty_input():
    image = np.array([])

    with pytest.raises(ValueError):
        assess_image_quality(image)


def test_assess_image_rejects_invalid_dimensions():
    image = np.zeros((10, 10, 10, 3))

    with pytest.raises(ValueError):
        assess_image_quality(image)


def test_assess_image_rejects_non_finite_values():
    image = np.zeros((10, 10), dtype=np.float32)
    image[0, 0] = np.nan

    with pytest.raises(ValueError):
        assess_image_quality(image)


def test_uniform_image_has_zero_sharpness():
    image = np.full((32, 32), 100, dtype=np.uint8)

    result = assess_image_quality(image)

    assert result["sharpness"] == 0.0
