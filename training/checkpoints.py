
from pathlib import Path

import torch


def save_checkpoint(
    model,
    optimizer,
    epoch,
    validation_loss,
    output_path,
    num_classes,
):
    """Save model weights and training metadata."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": int(epoch),
        "validation_loss": float(validation_loss),
        "num_classes": int(num_classes),
    }

    torch.save(checkpoint, output_path)

    return output_path


def load_checkpoint(
    checkpoint_path,
    model,
    optimizer=None,
    device="cpu",
):
    """Load model weights and optionally restore optimizer state."""

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    if not isinstance(checkpoint, dict):
        raise ValueError("Invalid checkpoint format.")

    if "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint does not contain model weights.")

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None:
        if "optimizer_state_dict" not in checkpoint:
            raise ValueError("Checkpoint does not contain optimizer state.")

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

    return {
        "epoch": checkpoint.get("epoch", 0),
        "validation_loss": checkpoint.get("validation_loss"),
        "num_classes": checkpoint.get("num_classes"),
    }
