
import csv

import numpy as np
import pytest
import torch
from PIL import Image

from training.manifest_dataset import LoveDAManifestDataset


def create_manifest_dataset(tmp_path):
    image_path = tmp_path / "image.png"
    mask_path = tmp_path / "mask.png"
    manifest_path = tmp_path / "manifest.csv"

    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[:, :, 1] = 120

    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[:32, :] = 1
    mask[32:, :] = 7

    Image.fromarray(image).save(image_path)
    Image.fromarray(mask).save(mask_path)

    with manifest_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["split", "region", "image", "mask"],
        )

        writer.writeheader()
        writer.writerow({
            "split": "Train",
            "region": "Urban",
            "image": str(image_path),
            "mask": str(mask_path),
        })

    return manifest_path


def test_manifest_dataset_loads_sample(tmp_path):
    manifest_path = create_manifest_dataset(tmp_path)

    dataset = LoveDAManifestDataset(
        manifest_path,
        image_size=32,
    )

    image, mask = dataset[0]

    assert len(dataset) == 1
    assert image.shape == (3, 32, 32)
    assert mask.shape == (32, 32)
    assert image.dtype == torch.float32
    assert mask.dtype == torch.long


def test_manifest_dataset_converts_labels(tmp_path):
    manifest_path = create_manifest_dataset(tmp_path)

    dataset = LoveDAManifestDataset(
        manifest_path,
        image_size=64,
    )

    _, mask = dataset[0]

    assert set(torch.unique(mask).tolist()) == {0, 6}


def test_manifest_missing_file(tmp_path):
    manifest_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        LoveDAManifestDataset(manifest_path)


def test_empty_manifest(tmp_path):
    manifest_path = tmp_path / "empty.csv"

    with manifest_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["split", "region", "image", "mask"],
        )
        writer.writeheader()

    with pytest.raises(ValueError, match="no samples"):
        LoveDAManifestDataset(manifest_path)


def test_invalid_manifest_columns(tmp_path):
    manifest_path = tmp_path / "invalid.csv"

    manifest_path.write_text(
        "filename,label\nimage.png,1\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="must contain"):
        LoveDAManifestDataset(manifest_path)
