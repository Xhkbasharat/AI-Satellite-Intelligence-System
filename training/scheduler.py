
import torch


def create_scheduler(
    optimizer,
    mode="min",
    factor=0.5,
    patience=3,
    min_lr=1e-6,
):
    """Create a ReduceLROnPlateau learning-rate scheduler."""

    if mode not in {"min", "max"}:
        raise ValueError("Mode must be either 'min' or 'max'.")

    if not 0.0 < factor < 1.0:
        raise ValueError("Factor must be between 0 and 1.")

    if not isinstance(patience, int) or patience < 0:
        raise ValueError("Patience must be a non-negative integer.")

    if min_lr < 0:
        raise ValueError("Minimum learning rate cannot be negative.")

    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=mode,
        factor=factor,
        patience=patience,
        min_lr=min_lr,
    )


def get_learning_rate(optimizer):
    """Return the learning rate of the first optimizer parameter group."""

    if not optimizer.param_groups:
        raise ValueError("Optimizer has no parameter groups.")

    return optimizer.param_groups[0]["lr"]
