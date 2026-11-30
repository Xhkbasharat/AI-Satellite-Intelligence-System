
from src.constants import (
    NUM_CLASSES,
    CLASS_NAMES,
    CLASS_COLORS,
    get_class_name,
    get_class_color,
)


def test_number_of_classes():
    assert NUM_CLASSES == 5
    assert len(CLASS_NAMES) == NUM_CLASSES


def test_all_class_names_exist():
    expected_classes = {
        0: "Background",
        1: "Water",
        2: "Vegetation",
        3: "Buildings",
        4: "Bare Land",
    }

    assert CLASS_NAMES == expected_classes


def test_all_class_colors_are_valid():
    assert len(CLASS_COLORS) == NUM_CLASSES

    for color in CLASS_COLORS.values():
        assert len(color) == 3
        assert all(0 <= channel <= 255 for channel in color)


def test_get_class_name():
    assert get_class_name(1) == "Water"
    assert get_class_name(3) == "Buildings"
    assert get_class_name(99) == "Unknown"


def test_get_class_color():
    assert get_class_color(1) == CLASS_COLORS[1]
    assert get_class_color(99) == (255, 255, 255)
