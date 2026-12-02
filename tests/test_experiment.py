
import pytest

from training.experiment import (
    create_experiment,
    save_experiment,
    load_experiment,
    update_experiment_results,
)


def test_create_experiment():
    experiment = create_experiment("baseline")

    assert experiment["name"] == "baseline"
    assert experiment["dataset"] == "LoveDA"
    assert experiment["model"] == "U-Net"
    assert experiment["num_classes"] == 7
    assert "created_at" in experiment


def test_create_experiment_with_custom_settings():
    experiment = create_experiment(
        "custom-run",
        settings={
            "epochs": 10,
            "batch_size": 4,
        },
    )

    assert experiment["epochs"] == 10
    assert experiment["batch_size"] == 4


def test_empty_experiment_name():
    with pytest.raises(ValueError):
        create_experiment("")


def test_save_and_load_experiment(tmp_path):
    experiment = create_experiment("test-run")

    output_path = tmp_path / "experiments" / "run.json"

    save_experiment(experiment, output_path)

    loaded = load_experiment(output_path)

    assert loaded["name"] == "test-run"
    assert loaded["dataset"] == "LoveDA"


def test_load_missing_experiment(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_experiment(tmp_path / "missing.json")


def test_update_experiment_results():
    experiment = create_experiment("training-run")

    updated = update_experiment_results(
        experiment,
        best_validation_loss=0.25,
        checkpoint_path="models/best_model.pth",
    )

    assert updated["results"]["best_validation_loss"] == 0.25
    assert updated["results"]["checkpoint_path"] == (
        "models/best_model.pth"
    )


def test_negative_validation_loss():
    experiment = create_experiment("invalid-run")

    with pytest.raises(ValueError):
        update_experiment_results(
            experiment,
            best_validation_loss=-0.1,
            checkpoint_path="model.pth",
        )


def test_invalid_experiment_type(tmp_path):
    with pytest.raises(TypeError):
        save_experiment(
            "not a dictionary",
            tmp_path / "invalid.json",
        )
