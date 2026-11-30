
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import training.evaluate as evaluation


class DummySegmentationModel(torch.nn.Module):
    """Small model for testing evaluation without trained weights."""

    def forward(self, images):
        batch_size, _, height, width = images.shape

        outputs = torch.zeros(
            batch_size,
            2,
            height,
            width,
            device=images.device,
        )

        outputs[:, 1, :, :] = 1.0
        return outputs


def test_evaluate_model(monkeypatch):
    images = torch.randn(2, 3, 8, 8)
    masks = torch.ones(2, 8, 8, dtype=torch.long)

    dataset = TensorDataset(images, masks)
    dataloader = DataLoader(dataset, batch_size=2)

    captured = {}

    def fake_calculate_metrics(predictions, targets, num_classes):
        captured["predictions"] = predictions
        captured["targets"] = targets
        captured["num_classes"] = num_classes
        return {"accuracy": 1.0, "mean_iou": 1.0}

    monkeypatch.setattr(
        evaluation,
        "calculate_metrics",
        fake_calculate_metrics,
    )

    model = DummySegmentationModel()

    result = evaluation.evaluate_model(
        model,
        dataloader,
        torch.device("cpu"),
    )

    assert result["accuracy"] == 1.0
    assert len(captured["predictions"]) == 2
    assert len(captured["targets"]) == 2
    assert captured["num_classes"] == evaluation.Config.NUM_CLASSES


def test_evaluate_model_empty_dataset():
    dataset = TensorDataset(
        torch.empty((0, 3, 8, 8)),
        torch.empty((0, 8, 8), dtype=torch.long),
    )

    dataloader = DataLoader(dataset, batch_size=2)

    model = DummySegmentationModel()

    with pytest.raises(ValueError, match="empty"):
        evaluation.evaluate_model(
            model,
            dataloader,
            torch.device("cpu"),
        )


def test_evaluate_model_sets_eval_mode(monkeypatch):
    images = torch.randn(1, 3, 8, 8)
    masks = torch.ones(1, 8, 8, dtype=torch.long)

    dataloader = DataLoader(
        TensorDataset(images, masks),
        batch_size=1,
    )

    monkeypatch.setattr(
        evaluation,
        "calculate_metrics",
        lambda predictions, targets, num_classes: {"accuracy": 1.0},
    )

    model = DummySegmentationModel()
    model.train()

    evaluation.evaluate_model(
        model,
        dataloader,
        torch.device("cpu"),
    )

    assert model.training is False
