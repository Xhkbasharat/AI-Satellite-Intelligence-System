
import pytest

from src.configuration import (
    get_config,
    get_setting,
    validate_config,
)


def test_get_config():
    config = get_config()

    assert config.IMAGE_SIZE == 256
    assert config.IMAGE_CHANNELS == 3
    assert config.NUM_CLASSES == 5


def test_get_setting():
    assert get_setting("IMAGE_SIZE") == 256
    assert get_setting("UNKNOWN_SETTING", "default") == "default"


def test_get_setting_invalid_name():
    with pytest.raises(TypeError):
        get_setting(123)


def test_validate_config():
    assert validate_config() is True


def test_invalid_image_size(monkeypatch):
    config = get_config()
    monkeypatch.setattr(config, "IMAGE_SIZE", 0)

    with pytest.raises(ValueError):
        validate_config()


def test_invalid_num_classes(monkeypatch):
    config = get_config()
    monkeypatch.setattr(config, "NUM_CLASSES", 1)

    with pytest.raises(ValueError):
        validate_config()


def test_invalid_batch_size(monkeypatch):
    config = get_config()
    monkeypatch.setattr(config, "BATCH_SIZE", 0)

    with pytest.raises(ValueError):
        validate_config()
