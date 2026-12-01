
import pytest
import torch

from training.checkpoints import (
    save_checkpoint,
    load_checkpoint,
)


def create_model():
    return torch.nn.Sequential(
        torch.nn.Linear(4, 8),
        torch.nn.ReLU(),
        torch.nn.Linear(8, 3),
    )


def test_save_checkpoint(tmp_path):
    model = create_model()
    optimizer = torch.optim.Adam(model.parameters())

    output_path = tmp_path / "checkpoints" / "model.pth"

    saved_path = save_checkpoint(
        model=model,
        optimizer=optimizer,
        epoch=5,
        validation_loss=0.25,
        output_path=output_path,
        num_classes=7,
    )

    assert saved_path.exists()


def test_load_checkpoint(tmp_path):
    model = create_model()
    optimizer = torch.optim.Adam(model.parameters())

    output_path = tmp_path / "model.pth"

    save_checkpoint(
        model,
        optimizer,
        epoch=8,
        validation_loss=0.15,
        output_path=output_path,
        num_classes=7,
    )

    new_model = create_model()
    new_optimizer = torch.optim.Adam(new_model.parameters())

    metadata = load_checkpoint(
        output_path,
        new_model,
        new_optimizer,
        device="cpu",
    )

    assert metadata["epoch"] == 8
    assert metadata["validation_loss"] == pytest.approx(0.15)
    assert metadata["num_classes"] == 7


def test_missing_checkpoint(tmp_path):
    model = create_model()

    with pytest.raises(FileNotFoundError):
        load_checkpoint(
            tmp_path / "missing.pth",
            model,
        )


def test_invalid_checkpoint_format(tmp_path):
    checkpoint_path = tmp_path / "invalid.pth"
    torch.save({"wrong_key": {}}, checkpoint_path)

    model = create_model()

    with pytest.raises(ValueError, match="model weights"):
        load_checkpoint(
            checkpoint_path,
            model,
        )


def test_saved_weights_match_loaded_weights(tmp_path):
    model = create_model()
    optimizer = torch.optim.Adam(model.parameters())

    checkpoint_path = tmp_path / "model.pth"

    save_checkpoint(
        model,
        optimizer,
        epoch=1,
        validation_loss=0.5,
        output_path=checkpoint_path,
        num_classes=7,
    )

    restored_model = create_model()

    load_checkpoint(
        checkpoint_path,
        restored_model,
    )

    for original, restored in zip(
        model.parameters(),
        restored_model.parameters(),
    ):
        assert torch.equal(original, restored)
