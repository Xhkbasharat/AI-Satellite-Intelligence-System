
import numpy as np
import pytest
from PIL import Image

from training.class_weights import (
    calculate_class_weights,
    save_class_weights,
    load_class_weights,
)


def create_mask(path):
    """Create a sample LoveDA mask with three classes."""

    mask = np.zeros((20, 20), dtype=np.uint8)

    # Original LoveDA labels: 0 = no-data, 1–7 = classes.
    mask[:10, :] = 1
    mask[10:18, :] = 2
    mask[18:, :] = 7

    Image.fromarray(mask).save(path)


def test_calculate_class_weights(tmp_path):
    mask_path = tmp_path / "mask.png"
    create_mask(mask_path)

    weights = calculate_class_weights([mask_path])

    assert weights.shape == (7,)
    assert weights.dtype == np.float32
    assert np.isfinite(weights).all()
    assert weights[0] > 0
    assert weights[1] > 0
    assert weights[6] > 0


def test_missing_mask(tmp_path):
    with pytest.raises(FileNotFoundError):
        calculate_class_weights(
            [tmp_path / "missing.png"]
        )


def test_empty_mask_list():
    with pytest.raises(ValueError):
        calculate_class_weights([])


def test_save_and_load_weights(tmp_path):
    weights = np.array(
        [1.0, 1.5, 2.0, 0.5, 1.2, 1.8, 2.2],
        dtype=np.float32,
    )

    output_path = tmp_path / "weights" / "class_weights.npy"

    save_class_weights(weights, output_path)

    loaded = load_class_weights(output_path)

    assert np.allclose(weights, loaded)


def test_load_missing_weights(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_class_weights(tmp_path / "missing.npy")


def test_invalid_weight_shape(tmp_path):
    path = tmp_path / "invalid.npy"
    np.save(path, np.zeros((2, 2), dtype=np.float32))

    with pytest.raises(ValueError):
        load_class_weights(path)


def test_invalid_num_classes(tmp_path):
    mask_path = tmp_path / "mask.png"
    create_mask(mask_path)

    with pytest.raises(ValueError):
        calculate_class_weights(
            [mask_path],
            num_classes=1,
        )
