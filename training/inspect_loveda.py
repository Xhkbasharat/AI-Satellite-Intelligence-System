
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from config import Config
from src.constants import CLASS_NAMES, IGNORE_INDEX, convert_loveda_mask


def inspect_split(root_dir, split):
    """Inspect image-mask pairs and count original label values."""

    root_dir = Path(root_dir)
    split_dir = root_dir / split

    if not split_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset split not found: {split_dir}"
        )

    label_counts = Counter()
    image_count = 0
    mask_count = 0
    missing_masks = []
    invalid_masks = []

    image_dirs = sorted(split_dir.glob("*/images_png"))

    for image_dir in image_dirs:
        mask_dir = image_dir.parent / "masks_png"

        for image_path in sorted(image_dir.iterdir()):
            if image_path.suffix.lower() not in {
                ".png", ".jpg", ".jpeg", ".tif", ".tiff"
            }:
                continue

            image_count += 1
            mask_path = mask_dir / f"{image_path.stem}.png"

            if not mask_path.is_file():
                missing_masks.append(str(image_path))
                continue

            mask_count += 1

            try:
                with Image.open(mask_path) as image:
                    original_mask = np.asarray(
                        image.convert("L"),
                        dtype=np.uint8,
                    )

                converted_mask = convert_loveda_mask(original_mask)

                values, counts = np.unique(
                    original_mask,
                    return_counts=True,
                )

                for value, count in zip(values, counts):
                    label_counts[int(value)] += int(count)

                if converted_mask.size == 0:
                    invalid_masks.append(str(mask_path))

            except (OSError, ValueError) as error:
                invalid_masks.append(
                    f"{mask_path}: {error}"
                )

    print(f"\nLoveDA {split} dataset inspection")
    print("=" * 40)
    print(f"Images found: {image_count}")
    print(f"Masks found: {mask_count}")
    print(f"Missing masks: {len(missing_masks)}")
    print(f"Invalid masks: {len(invalid_masks)}")

    print("\nOriginal label pixel counts:")

    for class_id in sorted(label_counts):
        if class_id == 0:
            name = "No-data"
        else:
            name = CLASS_NAMES[class_id - 1]

        print(
            f"Label {class_id} ({name}): "
            f"{label_counts[class_id]:,}"
        )

    print(f"\nModel ignore index: {IGNORE_INDEX}")

    if missing_masks:
        print("\nExamples of missing masks:")
        for path in missing_masks[:5]:
            print(path)

    if invalid_masks:
        print("\nExamples of invalid masks:")
        for path in invalid_masks[:5]:
            print(path)

    return {
        "images": image_count,
        "masks": mask_count,
        "missing_masks": len(missing_masks),
        "invalid_masks": len(invalid_masks),
        "label_counts": dict(label_counts),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Inspect the LoveDA satellite dataset."
    )

    parser.add_argument(
        "--root",
        default=str(Config.LOVEDA_DIR),
        help="LoveDA dataset root directory.",
    )

    parser.add_argument(
        "--split",
        choices=["Train", "Val"],
        default="Train",
    )

    args = parser.parse_args()

    inspect_split(args.root, args.split)


if __name__ == "__main__":
    main()
