
import torch


def get_device():
    """Select the best available PyTorch device."""

    if torch.cuda.is_available():
        return torch.device("cuda")

    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        return torch.device("mps")

    return torch.device("cpu")


def get_device_info():
    """Return information about the selected computing device."""

    device = get_device()

    info = {
        "device": str(device),
        "type": device.type,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ),
    }

    if device.type == "cuda":
        info["gpu_name"] = torch.cuda.get_device_name(device)

    return info
