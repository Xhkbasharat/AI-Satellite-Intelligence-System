
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from config import Config
from src.constants import NUM_CLASSES, IGNORE_INDEX


class LoveDADataset(Dataset):
    """Load paired LoveDA satellite images and segmentation masks."""

    def __init__(self, root_dir, split="Train", image_size=None):
        self.root_dir = Path(root_dir)
        self.split = split
        self.image_size = image_size or Config.IMAGE_SIZE

        if not self.root_dir.is_dir():
            raise FileNotFoundError(
                f"LoveDA directory not found: {self.root_dir}"
            )

        if split not in {"Train", "Val"}:
            raise ValueError(
                "Only Train and Val splits with masks are supported."
            )

        self.samples = self._discover_samples()

        if not self.samples:
            raise ValueError(
                f"No matching image-mask pairs found in {self.root_dir}"
            )

    def _discover_samples(self):
        """Find matching images and masks in Urban and Rural folders."""

        samples = []

        for image_path in sorted(
            self.root_dir.glob(
                f"{self.split}/**/images_png/*"
            )
        ):
            if image_path.suffix.lower() not in {
                ".png", ".jpg", ".jpeg", ".tif", ".tiff"
            }:
                continue

            mask_dir = image_path.parent.parent / "masks_png"
            mask_path = mask_dir / f"{image_path.stem}.png"

            if mask_path.is_file():
                samples.append((image_path, mask_path))

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, mask_path = self.samples[index]

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = image.resize(
                (self.image_size, self.image_size),
                Image.Resampling.BILINEAR,
            )
            image_array = np.asarray(image, dtype=np.float32) / 255.0

        with Image.open(mask_path) as mask:
            mask = mask.convert("L")
            mask = mask.resize(
                (self.image_size, self.image_size),
                Image.Resampling.NEAREST,
            )
            mask_array = np.asarray(mask, dtype=np.int64)

        valid_ids = set(range(NUM_CLASSES)) | {IGNORE_INDEX}
        found_ids = set(np.unique(mask_array).tolist())
        invalid_ids = found_ids - valid_ids

        if invalid_ids:
            raise ValueError(
                f"Invalid class IDs in {mask_path}: "
                f"{sorted(invalid_ids)}"
            )

        image_tensor = torch.from_numpy(
            image_array.transpose(2, 0, 1).copy()
        )

        mask_tensor = torch.from_numpy(mask_array.copy()).long()

        return image_tensor, mask_tensor
