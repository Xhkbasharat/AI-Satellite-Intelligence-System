
import numpy as np
import pytest
import torch
from PIL import Image

from training.loveda_dataset import LoveDADataset


def create_sample_dataset(root):
    image_dir = root / "Train" / "Urban" / "images_png"
    mask_dir = root / "Train" / "Urban" / "masks_png"

    image_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)

    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[:, :, 1] = 150

    # Original LoveDA labels: 0 = no-data, 1–7 = classes.
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[0:16, :] = 1
    mask[16:32, :] = 2
    mask[32:48, :] = 7

    Image.fromarray(image).save(image_dir / "sample.png")
    Image.fromarray(mask).save(mask_dir / "sample.png")


def test_loveda_dataset_loads_sample(tmp_path):
    create_sample_dataset(tmp_path)

    dataset = LoveDADataset(
        root_dir=tmp_path,
        split="Train",
        image_size=32,
    )

    image, mask = dataset[0]

    assert len(dataset) == 1
    assert image.shape == (3, 32, 32)
    assert mask.shape == (32, 32)
    assert image.dtype == torch.float32
    assert mask.dtype == torch.long


def test_loveda_labels_are_converted(tmp_path):
    create_sample_dataset(tmp_path)

    dataset = LoveDADataset(
        root_dir=tmp_path,
        image_size=64,
    )

    _, mask = dataset[0]

    unique_labels = set(torch.unique(mask).tolist())

    assert unique_labels == {0, 1, 6, 255}


def test_loveda_nodata_is_ignored(tmp_path):
    create_sample_dataset(tmp_path)

    dataset = LoveDADataset(
        root_dir=tmp_path,
        image_size=64,
    )

    _, mask = dataset[0]

    assert torch.all(mask[48:64, :] == 255)


def test_missing_dataset_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        LoveDADataset(root_dir=tmp_path / "missing")


def test_unsupported_split(tmp_path):
    create_sample_dataset(tmp_path)

    with pytest.raises(ValueError):
        LoveDADataset(root_dir=tmp_path, split="Test")


def test_empty_dataset(tmp_path):
    (tmp_path / "Train").mkdir()

    with pytest.raises(ValueError, match="No matching"):
        LoveDADataset(root_dir=tmp_path)


def test_invalid_mask_label(tmp_path):
    create_sample_dataset(tmp_path)

    mask_path = (
        tmp_path / "Train" / "Urban" / "masks_png" / "sample.png"
    )

    invalid_mask = np.full((64, 64), 200, dtype=np.uint8)
    Image.fromarray(invalid_mask).save(mask_path)

    dataset = LoveDADataset(
        root_dir=tmp_path,
        image_size=32,
    )

    with pytest.raises(ValueError, match="Unsupported original LoveDA"):
        dataset[0]
