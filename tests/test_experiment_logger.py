
import json
import pytest

from training.experiment_logger import ExperimentLogger


def test_logger_creates_log_directory(tmp_path):
    logger = ExperimentLogger("baseline", tmp_path / "logs")

    assert logger.log_dir.exists()
    assert logger.load() == []


def test_logger_saves_epoch_metrics(tmp_path):
    logger = ExperimentLogger("baseline", tmp_path / "logs")

    logger.log(
        1,
        {
            "train_loss": 0.45,
            "validation_loss": 0.38,
            "accuracy": 0.82,
        },
    )

    history = logger.load()

    assert len(history) == 1
    assert history[0]["epoch"] == 1
    assert history[0]["metrics"]["train_loss"] == 0.45
    assert "timestamp" in history[0]


def test_logger_appends_multiple_epochs(tmp_path):
    logger = ExperimentLogger("baseline", tmp_path / "logs")

    logger.log(1, {"loss": 0.5})
    logger.log(2, {"loss": 0.3})

    history = logger.load()

    assert len(history) == 2
    assert history[1]["epoch"] == 2


def test_logger_rejects_duplicate_epoch(tmp_path):
    logger = ExperimentLogger("baseline", tmp_path / "logs")

    logger.log(1, {"loss": 0.5})

    with pytest.raises(ValueError):
        logger.log(1, {"loss": 0.4})


def test_logger_rejects_invalid_epoch(tmp_path):
    logger = ExperimentLogger("baseline", tmp_path / "logs")

    with pytest.raises(ValueError):
        logger.log(0, {"loss": 0.5})


def test_logger_rejects_invalid_metrics(tmp_path):
    logger = ExperimentLogger("baseline", tmp_path / "logs")

    with pytest.raises(TypeError):
        logger.log(1, ["invalid"])


def test_logger_rejects_empty_name(tmp_path):
    with pytest.raises(ValueError):
        ExperimentLogger("", tmp_path / "logs")


def test_logger_writes_valid_json(tmp_path):
    logger = ExperimentLogger("baseline", tmp_path / "logs")
    logger.log(1, {"loss": 0.25})

    with logger.log_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    assert isinstance(data, list)
    assert data[0]["metrics"]["loss"] == 0.25
