
import json
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_EXPERIMENT = {
    "project": "AI Satellite Intelligence System",
    "dataset": "LoveDA",
    "model": "U-Net",
    "num_classes": 7,
    "image_size": 256,
    "batch_size": 8,
    "learning_rate": 0.001,
    "epochs": 30,
    "random_seed": 42,
}


def create_experiment(name, settings=None):
    """Create an experiment record."""

    if not isinstance(name, str) or not name.strip():
        raise ValueError("Experiment name cannot be empty.")

    experiment = DEFAULT_EXPERIMENT.copy()

    if settings:
        experiment.update(settings)

    experiment["name"] = name.strip()
    experiment["created_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    return experiment


def save_experiment(experiment, output_path):
    """Save experiment configuration as JSON."""

    if not isinstance(experiment, dict):
        raise TypeError("Experiment must be a dictionary.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            experiment,
            file,
            indent=4,
            ensure_ascii=False,
        )

    return output_path


def load_experiment(input_path):
    """Load an experiment configuration."""

    input_path = Path(input_path)

    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    with input_path.open("r", encoding="utf-8") as file:
        experiment = json.load(file)

    if not isinstance(experiment, dict):
        raise ValueError("Invalid experiment configuration.")

    return experiment


def update_experiment_results(
    experiment,
    best_validation_loss,
    checkpoint_path,
):
    """Add training results to an experiment record."""

    if best_validation_loss is not None and best_validation_loss < 0:
        raise ValueError("Validation loss cannot be negative.")

    experiment["results"] = {
        "best_validation_loss": best_validation_loss,
        "checkpoint_path": str(checkpoint_path),
        "completed_at": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    return experiment
