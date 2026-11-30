
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from config import Config
from src.constants import convert_loveda_mask, validate_class_mask


class LoveDAManifestDataset(Dataset):
    """Load LoveDA image-mask pairs from a CSV manifest."""

    def __init__(self, manifest_path, image_size=None):
        self.manifest_path = Path(manifest_path)
        self.image_size = image_size or Config.IMAGE_SIZE

        if not self.manifest_path.is_file():
            raise FileNotFoundError(
                f"Manifest not found: {self.manifest_path}"
            )

        with self.manifest_path.open(
            "r",
            newline="",
            encoding="utf-8",
        ) as file:
            reader = csv.DictReader(file)

            required_columns = {
                "split",
                "region",
                "image",
                "mask",
            }

            if not required_columns.issubset(reader.fieldnames or []):
                raise ValueError(
                    "Manifest must contain split, region, image and mask."
                )

            self.samples = list(reader)

        if not self.samples:
            raise ValueError("Manifest contains no samples.")

        for sample in self.samples:
            if not Path(sample["image"]).is_file():
                raise FileNotFoundError(sample["image"])

            if not Path(sample["mask"]).is_file():
                raise FileNotFoundError(sample["mask"])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]

        with Image.open(sample["image"]) as image:
            image = image.convert("RGB")
            image = image.resize(
                (self.image_size, self.image_size),
                Image.Resampling.BILINEAR,
            )

            image_array = (
                np.asarray(image, dtype=np.float32) / 255.0
            )

        with Image.open(sample["mask"]) as mask:
            mask = mask.convert("L")
            mask = mask.resize(
                (self.image_size, self.image_size),
                Image.Resampling.NEAREST,
            )

            original_mask = np.asarray(
                mask,
                dtype=np.uint8,
            )

        converted_mask = convert_loveda_mask(original_mask)
        validate_class_mask(converted_mask)

        image_tensor = torch.from_numpy(
            image_array.transpose(2, 0, 1).copy()
        )

        mask_tensor = torch.from_numpy(
            converted_mask.astype(np.int64, copy=True)
        )

        return image_tensor, mask_tensor
