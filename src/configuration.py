
from config import Config


def get_config():
    """Return the central project configuration."""
    return Config


def get_setting(name, default=None):
    """Retrieve a configuration setting by name."""

    if not isinstance(name, str):
        raise TypeError("Setting name must be a string.")

    return getattr(Config, name, default)


def validate_config():
    """Check that essential configuration values are valid."""

    if Config.IMAGE_SIZE <= 0:
        raise ValueError("IMAGE_SIZE must be positive.")

    if Config.IMAGE_CHANNELS <= 0:
        raise ValueError("IMAGE_CHANNELS must be positive.")

    if Config.NUM_CLASSES < 2:
        raise ValueError("NUM_CLASSES must be at least 2.")

    if Config.BATCH_SIZE <= 0:
        raise ValueError("BATCH_SIZE must be positive.")

    if Config.LEARNING_RATE <= 0:
        raise ValueError("LEARNING_RATE must be positive.")

    if Config.EPOCHS <= 0:
        raise ValueError("EPOCHS must be positive.")

    if Config.MAX_CONTENT_LENGTH <= 0:
        raise ValueError("MAX_CONTENT_LENGTH must be positive.")

    return True
