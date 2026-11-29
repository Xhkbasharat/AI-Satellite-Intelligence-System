
"""Shared constants for satellite image analysis."""

NUM_CLASSES = 5

CLASS_NAMES = {
    0: "Background",
    1: "Water",
    2: "Vegetation",
    3: "Buildings",
    4: "Bare Land",
}

# RGB colors for segmentation visualization.
CLASS_COLORS = {
    0: (45, 45, 55),
    1: (30, 120, 255),
    2: (35, 180, 90),
    3: (240, 75, 85),
    4: (245, 195, 65),
}


def get_class_name(class_id):
    """Return a readable class name."""
    return CLASS_NAMES.get(class_id, "Unknown")


def get_class_color(class_id):
    """Return an RGB color for a segmentation class."""
    return CLASS_COLORS.get(class_id, (255, 255, 255))
