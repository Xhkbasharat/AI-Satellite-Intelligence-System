
import numpy as np
import pytest
import torch

from training.inference import SatelliteInference


def test_inference_rejects_invalid_input_dimensions(tmp_path):
    inference = SatelliteInference(
        model_path=tmp_path / "missing_model.pth",
        device="cpu",
    )

    invalid_input = torch.zeros(64, 64)

    with pytest.raises(ValueError):
        inference.predict(invalid_input)


def test_inference_rejects_wrong_channel_count(tmp_path):
    inference = SatelliteInference(
        model_path=tmp_path / "missing_model.pth",
        device="cpu",
    )

    invalid_input = torch.zeros(1, 1, 64, 64)

    with pytest.raises(ValueError):
        inference.predict(invalid_input)


def test_inference_raises_for_missing_checkpoint(tmp_path):
    inference = SatelliteInference(
        model_path=tmp_path / "missing_model.pth",
        device="cpu",
    )

    with pytest.raises(FileNotFoundError):
        inference.load_model()


def test_inference_selects_cpu_device(tmp_path):
    inference = SatelliteInference(
        model_path=tmp_path / "model.pth",
        device="cpu",
    )

    assert inference.device.type == "cpu"
