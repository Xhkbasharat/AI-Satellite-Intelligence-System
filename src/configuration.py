
"""Shared configuration values for satellite image processing."""

from pathlib import Path

from config import Config


IMAGE_SIZE = Config.IMAGE_SIZE
IMAGE_CHANNELS = Config.IMAGE_CHANNELS
NUM_CLASSES = Config.NUM_CLASSES

CLASS_NAMES = {
    0: "Background",
    1: "Water",
    2: "Vegetation",
    3: "Buildings",
    4: "Bare Land",
}

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_IMAGE_DIR = DATA_DIR / "raw" / "images"
RAW_MASK_DIR = DATA_DIR / "raw" / "masks"
PROCESSED_DIR = DATA_DIR / "processed"

MODEL_DIR = PROJECT_ROOT / "models"
CHECKPOINT_DIR = MODEL_DIR / "checkpoints"
TRAINED_MODEL_DIR = MODEL_DIR / "trained"

RESULTS_DIR = PROJECT_ROOT / "static" / "results"
UPLOADS_DIR = PROJECT_ROOT / "static" / "uploads"


def validate_configuration():
    """Check that the configured class labels match the model."""

    if len(CLASS_NAMES) != NUM_CLASSES:
        raise ValueError(
            "CLASS_NAMES must contain exactly NUM_CLASSES entries."
        )

    expected_ids = set(range(NUM_CLASSES))

    if set(CLASS_NAMES.keys()) != expected_ids:
        raise ValueError(
            "Class IDs must be consecutive integers starting from zero."
        )

    if IMAGE_SIZE <= 0:
        raise ValueError("IMAGE_SIZE must be positive.")

    if IMAGE_CHANNELS <= 0:
        raise ValueError("IMAGE_CHANNELS must be positive.")

    return True
