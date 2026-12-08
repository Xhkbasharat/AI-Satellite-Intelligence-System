
import numpy as np
import pytest
import torch
from PIL import Image

from src.segmentation import UNet
from training.checkpoints import save_checkpoint
from training.inference_engine import InferenceEngine


@pytest.fixture
def inference_setup(tmp_path):
    checkpoint_path = tmp_path / "model.pth"

    model = UNet(num_classes=7)

    save_checkpoint(
        model=model,
        optimizer=None,
        epoch=1,
        validation_loss=0.5,
        path=checkpoint_path,
    )

    image_path = tmp_path / "satellite.png"

    image = Image.new("RGB", (128, 128), color=(80, 120, 60))
    image.save(image_path)

    return checkpoint_path, image_path


def test_engine_loads_checkpoint(inference_setup):
    checkpoint_path, _ = inference_setup

    engine = InferenceEngine(checkpoint_path)

    assert engine.model is not None
    assert engine.num_classes == 7


def test_preprocess_image(inference_setup):
    checkpoint_path, image_path = inference_setup

    engine = InferenceEngine(checkpoint_path)

    tensor = engine.preprocess(image_path)

    assert tensor.shape == (1, 3, 256, 256)
    assert tensor.dtype == torch.float32


def test_predict_returns_valid_mask(inference_setup):
    checkpoint_path, image_path = inference_setup

    engine = InferenceEngine(checkpoint_path)

    prediction = engine.predict(image_path)

    assert prediction.shape == (256, 256)
    assert prediction.dtype == np.uint8
    assert prediction.min() >= 0
    assert prediction.max() < 7


def test_predict_probabilities(inference_setup):
    checkpoint_path, image_path = inference_setup

    engine = InferenceEngine(checkpoint_path)

    probabilities = engine.predict_probabilities(image_path)

    assert probabilities.shape == (7, 256, 256)
    assert np.allclose(probabilities.sum(axis=0), 1.0, atol=1e-5)


def test_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        InferenceEngine(tmp_path / "missing.pth")


def test_missing_image(inference_setup, tmp_path):
    checkpoint_path, _ = inference_setup

    engine = InferenceEngine(checkpoint_path)

    with pytest.raises(FileNotFoundError):
        engine.predict(tmp_path / "missing.png")
