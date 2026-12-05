
import torch

from training.device import get_device, get_device_info


def test_get_device_returns_torch_device():
    device = get_device()

    assert isinstance(device, torch.device)


def test_device_type_is_supported():
    device = get_device()

    assert device.type in {"cuda", "mps", "cpu"}


def test_get_device_info_returns_dictionary():
    info = get_device_info()

    assert isinstance(info, dict)
    assert "device" in info
    assert "type" in info
    assert "cuda_available" in info
    assert "mps_available" in info


def test_device_info_matches_selected_device():
    device = get_device()
    info = get_device_info()

    assert info["device"] == str(device)
    assert info["type"] == device.type


def test_cuda_device_has_gpu_name():
    info = get_device_info()

    if info["type"] == "cuda":
        assert info["gpu_name"]
