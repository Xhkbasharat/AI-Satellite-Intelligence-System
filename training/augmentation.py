
import cv2
import numpy as np


def augment_pair(image, mask, horizontal_flip=True, vertical_flip=True,
                 rotations=True):
    """
    Apply identical geometric transformations to an image and its mask.

    Args:
        image: Satellite image with shape (H, W, C).
        mask: Segmentation mask with shape (H, W).
        horizontal_flip: Enable horizontal flipping.
        vertical_flip: Enable vertical flipping.
        rotations: Enable 90-degree rotations.

    Returns:
        Augmented image and segmentation mask.
    """

    image = np.asarray(image).copy()
    mask = np.asarray(mask).copy()

    if image.ndim != 3:
        raise ValueError("Image must have shape (H, W, C).")

    if mask.ndim != 2:
        raise ValueError("Mask must be a single-channel array.")

    if image.shape[:2] != mask.shape:
        raise ValueError("Image and mask dimensions must match.")

    if horizontal_flip and np.random.random() < 0.5:
        image = cv2.flip(image, 1)
        mask = cv2.flip(mask, 1)

    if vertical_flip and np.random.random() < 0.5:
        image = cv2.flip(image, 0)
        mask = cv2.flip(mask, 0)

    if rotations:
        k = np.random.randint(0, 4)
        image = np.rot90(image, k).copy()
        mask = np.rot90(mask, k).copy()

    return image, mask
