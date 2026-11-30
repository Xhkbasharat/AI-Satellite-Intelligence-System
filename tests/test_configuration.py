
import pytest

from src.configuration import (
    IMAGE_SIZE,
    IMAGE_CHANNELS,
    NUM_CLASSES,
    CLASS_NAMES,
    validate_configuration,
)


def test_image_configuration():
    assert IMAGE_SIZE > 0
    assert IMAGE_CHANNELS > 0


def test_class_configuration():
    assert NUM_CLASSES == 5
    assert len(CLASS_NAMES) == NUM_CLASSES


def test_class_ids_are_consecutive():
    assert set(CLASS_NAMES.keys()) == set(range(NUM_CLASSES))


def test_configuration_validation():
    assert validate_configuration() is True


def test_class_names_are_readable():
    for class_name in CLASS_NAMES.values():
        assert isinstance(class_name, str)
        assert class_name.strip() != ""
