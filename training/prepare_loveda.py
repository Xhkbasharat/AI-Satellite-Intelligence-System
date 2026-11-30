
import argparse
import csv
from pathlib import Path

from config import Config


IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
}


def discover_pairs(root_dir, split):
    """Find valid image-mask pairs in the requested dataset split."""

    root_dir = Path(root_dir)
    split_dir = root_dir / split

    if not split_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset split not found: {split_dir}"
        )

    pairs = []

    for image_dir in sorted(split_dir.glob("*/images_png")):
        region = image_dir.parent.name
        mask_dir = image_dir.parent / "masks_png"

        if not mask_dir.is_dir():
            continue

        for image_path in sorted(image_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            mask_path = mask_dir / f"{image_path.stem}.png"

            if mask_path.is_file():
                pairs.append({
                    "split": split,
                    "region": region,
                    "image": str(image_path.resolve()),
                    "mask": str(mask_path.resolve()),
                })

    return pairs


def save_manifest(pairs, output_path):
    """Write image-mask pairs to a CSV manifest."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "split",
        "region",
        "image",
        "mask",
    ]

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(pairs)

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Prepare LoveDA training manifests."
    )

    parser.add_argument(
        "--root",
        default=str(Config.LOVEDA_DIR),
    )

    parser.add_argument(
        "--split",
        choices=["Train", "Val", "both"],
        default="both",
    )

    parser.add_argument(
        "--output",
        default=str(Config.PROCESSED_DATA_DIR / "loveda"),
    )

    args = parser.parse_args()

    splits = (
        ["Train", "Val"]
        if args.split == "both"
        else [args.split]
    )

    for split in splits:
        pairs = discover_pairs(args.root, split)

        output_path = (
            Path(args.output) / f"{split.lower()}_manifest.csv"
        )

        save_manifest(pairs, output_path)

        print(f"\n{split} dataset")
        print(f"Image-mask pairs: {len(pairs)}")
        print(f"Manifest saved: {output_path}")

        if not pairs:
            raise RuntimeError(
                f"No valid image-mask pairs found for {split}."
            )


if __name__ == "__main__":
    main()
