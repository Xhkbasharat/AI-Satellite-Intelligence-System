
import pytest
import torch

from training.scheduler import create_scheduler, get_learning_rate


def create_test_optimizer():
    model = torch.nn.Linear(4, 2)
    return torch.optim.Adam(model.parameters(), lr=0.01)


def test_create_scheduler():
    optimizer = create_test_optimizer()

    scheduler = create_scheduler(optimizer)

    assert isinstance(
        scheduler,
        torch.optim.lr_scheduler.ReduceLROnPlateau,
    )


def test_scheduler_reduces_learning_rate():
    optimizer = create_test_optimizer()

    scheduler = create_scheduler(
        optimizer,
        patience=0,
        factor=0.5,
    )

    initial_lr = get_learning_rate(optimizer)

    scheduler.step(1.0)
    scheduler.step(2.0)

    assert get_learning_rate(optimizer) < initial_lr


def test_get_learning_rate():
    optimizer = create_test_optimizer()

    assert get_learning_rate(optimizer) == pytest.approx(0.01)


def test_invalid_mode():
    optimizer = create_test_optimizer()

    with pytest.raises(ValueError):
        create_scheduler(optimizer, mode="invalid")


def test_invalid_factor():
    optimizer = create_test_optimizer()

    with pytest.raises(ValueError):
        create_scheduler(optimizer, factor=1.0)


def test_invalid_patience():
    optimizer = create_test_optimizer()

    with pytest.raises(ValueError):
        create_scheduler(optimizer, patience=-1)


def test_invalid_minimum_learning_rate():
    optimizer = create_test_optimizer()

    with pytest.raises(ValueError):
        create_scheduler(optimizer, min_lr=-0.1)


def test_empty_optimizer_parameter_groups():
    optimizer = create_test_optimizer()
    optimizer.param_groups.clear()

    with pytest.raises(ValueError):
        get_learning_rate(optimizer)
