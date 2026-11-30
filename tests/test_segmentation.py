
import numpy as np
import pytest
import torch

from src.segmentation import (
    UNet,
    predict_segmentation,
)


def test_unet_output_shape():
    model = UNet(in_channels=3, num_classes=7)
    images = torch.randn(2, 3, 64, 64)

    outputs = model(images)

    assert outputs.shape == (2, 7, 64, 64)


def test_unet_single_image():
    model = UNet(in_channels=3, num_classes=7)
    images = torch.randn(1, 3, 64, 64)

    outputs = model(images)

    assert outputs.shape == (1, 7, 64, 64)


def test_predict_segmentation():
    model = UNet(in_channels=3, num_classes=7)
    image = torch.randn(3, 64, 64)

    prediction = predict_segmentation(
        model,
        image,
        device=torch.device("cpu"),
    )

    assert isinstance(prediction, np.ndarray)
    assert prediction.shape == (64, 64)
    assert prediction.min() >= 0
    assert prediction.max() < 7


def test_predict_invalid_input_type():
    model = UNet(in_channels=3, num_classes=7)

    with pytest.raises(TypeError):
        predict_segmentation(model, np.zeros((3, 64, 64)))


def test_predict_invalid_dimensions():
    model = UNet(in_channels=3, num_classes=7)
    image = torch.randn(64, 64)

    with pytest.raises(ValueError):
        predict_segmentation(model, image)


def test_predict_invalid_channels():
    model = UNet(in_channels=3, num_classes=7)
    image = torch.randn(1, 64, 64)

    with pytest.raises(ValueError):
        predict_segmentation(model, image)
