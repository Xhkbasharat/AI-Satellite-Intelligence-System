
import numpy as np
from PIL import Image

from training.validate_dataset import validate_dataset


def test_validate_dataset_accepts_valid_pairs(tmp_path):
    image_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"

    image_dir.mkdir()
    mask_dir.mkdir()

    image = np.zeros((64, 64, 3), dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)

    mask[10:30, 10:30] = 1

    Image.fromarray(image).save(image_dir / "tile_001.png")
    Image.fromarray(mask).save(mask_dir / "tile_001.png")

    result = validate_dataset(image_dir, mask_dir)

    assert result["image_count"] == 1
    assert result["mask_count"] == 1
    assert result["valid_pairs"] == 1
    assert result["is_valid"] is True


def test_validate_dataset_detects_missing_mask(tmp_path):
    image_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"

    image_dir.mkdir()
    mask_dir.mkdir()

    image = np.zeros((64, 64, 3), dtype=np.uint8)

    Image.fromarray(image).save(image_dir / "tile_001.png")

    result = validate_dataset(image_dir, mask_dir)

    assert "tile_001" in result["missing_masks"]
    assert result["is_valid"] is False


def test_validate_dataset_detects_invalid_class_id(tmp_path):
    image_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"

    image_dir.mkdir()
    mask_dir.mkdir()

    image = np.zeros((64, 64, 3), dtype=np.uint8)
    mask = np.full((64, 64), 255, dtype=np.uint8)

    Image.fromarray(image).save(image_dir / "tile_001.png")
    Image.fromarray(mask).save(mask_dir / "tile_001.png")

    result = validate_dataset(image_dir, mask_dir)

    assert result["is_valid"] is False
    assert len(result["errors"]) > 0
