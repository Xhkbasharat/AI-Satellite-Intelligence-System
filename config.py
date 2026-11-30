
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


class Config:
    """Central configuration for the satellite intelligence system."""

    SECRET_KEY = os.getenv(
        "SECRET_KEY",
        "development-key-change-before-deployment",
    )

    DEBUG = os.getenv("FLASK_DEBUG", "false").lower() == "true"

    # Image and model settings
    IMAGE_SIZE = 256
    IMAGE_CHANNELS = 3
    NUM_CLASSES = 7

    # Training settings
    BATCH_SIZE = 8
    LEARNING_RATE = 0.001
    EPOCHS = 30
    RANDOM_SEED = 42

    # Dataset settings
    DATASET_NAME = "LoveDA"
    IGNORE_INDEX = 255

    # Upload settings
    MAX_CONTENT_LENGTH = 50 * 1024 * 1024

    ALLOWED_EXTENSIONS = {
        "tif",
        "tiff",
        "png",
        "jpg",
        "jpeg",
    }

    # Project directories
    DATA_DIR = PROJECT_ROOT / "data"

    RAW_IMAGE_DIR = DATA_DIR / "raw" / "images"
    RAW_MASK_DIR = DATA_DIR / "raw" / "masks"

    PROCESSED_DATA_DIR = DATA_DIR / "processed"
    SAMPLE_DATA_DIR = DATA_DIR / "sample"

    # LoveDA dataset directories
    LOVEDA_DIR = DATA_DIR / "LoveDA"
    LOVEDA_TRAIN_DIR = LOVEDA_DIR / "Train"
    LOVEDA_VAL_DIR = LOVEDA_DIR / "Val"
    LOVEDA_TEST_DIR = LOVEDA_DIR / "Test"

    # Model directories
    MODEL_DIR = PROJECT_ROOT / "models"
    CHECKPOINT_DIR = MODEL_DIR / "checkpoints"
    TRAINED_MODEL_DIR = MODEL_DIR / "trained"

    # Application directories
    UPLOAD_FOLDER = PROJECT_ROOT / "static" / "uploads"
    RESULTS_FOLDER = PROJECT_ROOT / "static" / "results"

    @classmethod
    def create_directories(cls):
        """Create required project directories."""

        directories = [
            cls.RAW_IMAGE_DIR,
            cls.RAW_MASK_DIR,
            cls.PROCESSED_DATA_DIR,
            cls.SAMPLE_DATA_DIR,
            cls.CHECKPOINT_DIR,
            cls.TRAINED_MODEL_DIR,
            cls.UPLOAD_FOLDER,
            cls.RESULTS_FOLDER,
        ]

        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)


Config.create_directories()

# Backward-compatible module-level settings
IMAGE_SIZE = Config.IMAGE_SIZE
IMAGE_CHANNELS = Config.IMAGE_CHANNELS
NUM_CLASSES = Config.NUM_CLASSES
BATCH_SIZE = Config.BATCH_SIZE
LEARNING_RATE = Config.LEARNING_RATE
EPOCHS = Config.EPOCHS
