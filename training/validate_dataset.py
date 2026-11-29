
from pathlib import Path

import numpy as np
from PIL import Image

from config import Config


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
MASK_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def find_files(directory, extensions):
    """Return supported files from a directory."""
    path = Path(directory)

    if not path.exists():
        raise FileNotFoundError(f"Directory not found: {path}")

    return sorted(
        file for file in path.iterdir()
        if file.is_file() and file.suffix.lower() in extensions
    )


def validate_dataset(
    image_dir="data/raw/images",
    mask_dir="data/raw/masks",
):
    """Validate image-mask pairs and segmentation class IDs."""

    images = find_files(image_dir, IMAGE_EXTENSIONS)
    masks = find_files(mask_dir, MASK_EXTENSIONS)

    image_map = {file.stem: file for file in images}
    mask_map = {file.stem: file for file in masks}

    missing_masks = sorted(set(image_map) - set(mask_map))
    missing_images = sorted(set(mask_map) - set(image_map))

    valid_pairs = 0
    errors = []

    for stem in sorted(set(image_map) & set(mask_map)):
        image_path = image_map[stem]
        mask_path = mask_map[stem]

        try:
            with Image.open(image_path) as image:
                image_size = image.size

            with Image.open(mask_path) as mask:
                mask_array = np.asarray(mask)

            if image_size != (mask_array.shape[1], mask_array.shape[0]):
                errors.append(
                    f"{stem}: image and mask dimensions do not match"
                )
                continue

            if mask_array.ndim != 2:
                errors.append(
                    f"{stem}: mask must be a single-channel image"
                )
                continue

            valid_classes = set(range(Config.NUM_CLASSES))
            actual_classes = set(np.unique(mask_array).tolist())

            invalid_classes = actual_classes - valid_classes

            if invalid_classes:
                errors.append(
                    f"{stem}: invalid class IDs {sorted(invalid_classes)}"
                )
                continue

            valid_pairs += 1

        except Exception as error:
            errors.append(f"{stem}: could not read files: {error}")

    report = {
        "image_count": len(images),
        "mask_count": len(masks),
        "valid_pairs": valid_pairs,
        "missing_masks": missing_masks,
        "missing_images": missing_images,
        "errors": errors,
        "is_valid": (
            len(images) > 0
            and len(images) == len(masks)
            and valid_pairs == len(images)
            and not missing_masks
            and not missing_images
            and not errors
        ),
    }

    return report


if __name__ == "__main__":
    try:
        result = validate_dataset()

        print("\nSATELLITE DATASET VALIDATION")
        print("-" * 35)
        print(f"Images found: {result['image_count']}")
        print(f"Masks found: {result['mask_count']}")
        print(f"Valid pairs: {result['valid_pairs']}")
        print(f"Dataset valid: {result['is_valid']}")

        for item in result["missing_masks"]:
            print(f"Missing mask: {item}")

        for item in result["missing_images"]:
            print(f"Missing image: {item}")

        for error in result["errors"]:
            print(f"Error: {error}")

    except Exception as error:
        print(f"Dataset validation failed: {error}")
