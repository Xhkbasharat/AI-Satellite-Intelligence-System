
import json
import logging
from datetime import datetime, timezone
from pathlib import Path


class ExperimentLogger:
    """Save training progress and experiment metrics to a JSON log."""

    def __init__(self, experiment_name, log_dir="experiments"):
        if not isinstance(experiment_name, str) or not experiment_name.strip():
            raise ValueError("Experiment name must be a non-empty string.")

        self.experiment_name = experiment_name.strip()
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        safe_name = "".join(
            character if character.isalnum() or character in "-_" else "_"
            for character in self.experiment_name
        )

        self.log_path = self.log_dir / f"{safe_name}.json"

        self.logger = logging.getLogger(
            f"experiment.{safe_name}"
        )

    def log(self, epoch, metrics):
        """Append metrics for one training epoch."""
        if not isinstance(epoch, int) or epoch < 1:
            raise ValueError("Epoch must be a positive integer.")

        if not isinstance(metrics, dict):
            raise TypeError("Metrics must be provided as a dictionary.")

        record = {
            "epoch": epoch,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "metrics": metrics,
        }

        history = self.load()

        if history and epoch <= history[-1]["epoch"]:
            raise ValueError("Epoch must be greater than the previous epoch.")

        history.append(record)

        with self.log_path.open("w", encoding="utf-8") as file:
            json.dump(history, file, indent=4, default=str)

        self.logger.info("Saved metrics for epoch %s", epoch)

    def load(self):
        """Load existing experiment history."""
        if not self.log_path.exists():
            return []

        with self.log_path.open("r", encoding="utf-8") as file:
            history = json.load(file)

        if not isinstance(history, list):
            raise ValueError("Experiment log must contain a JSON list.")

        return history
