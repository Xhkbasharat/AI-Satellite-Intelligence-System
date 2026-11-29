
import numpy as np
import pytest

from training.augmentation import augment_pair


def test_augmentation_preserves_image_and_mask_shapes():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)

    augmented_image, augmented_mask = augment_pair(
        image,
        mask,
    )

    assert augmented_image.shape == image.shape
    assert augmented_mask.shape == mask.shape


def test_augmentation_preserves_image_mask_alignment():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)

    image[10:20, 15:25, :] = 255
    mask[10:20, 15:25] = 1

    augmented_image, augmented_mask = augment_pair(
        image,
        mask,
    )

    image_region = augmented_image[:, :, 0] > 0
    mask_region = augmented_mask == 1

    assert np.array_equal(image_region, mask_region)


def test_augmentation_rejects_invalid_image():
    image = np.zeros((64, 64), dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)

    with pytest.raises(ValueError):
        augment_pair(image, mask)


def test_augmentation_rejects_mismatched_dimensions():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    mask = np.zeros((32, 32), dtype=np.uint8)

    with pytest.raises(ValueError):
        augment_pair(image, mask)
