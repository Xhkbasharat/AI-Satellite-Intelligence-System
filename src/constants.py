
"""Shared class definitions for LoveDA land-cover segmentation."""

CLASS_NAMES = {
    0: "Background",
    1: "Building",
    2: "Road",
    3: "Water",
    4: "Barren Land",
    5: "Forest",
    6: "Agriculture",
}

NUM_CLASSES = len(CLASS_NAMES)

CLASS_COLORS = {
    0: (0, 0, 0),
    1: (220, 50, 50),
    2: (255, 165, 0),
    3: (40, 120, 230),
    4: (190, 160, 110),
    5: (40, 160, 70),
    6: (220, 210, 50),
}

IGNORE_INDEX = 255


def get_class_name(class_id):
    """Return a land-cover class name for a class ID."""
    return CLASS_NAMES.get(class_id, "Unknown")


def validate_class_mask(mask):
    """Check that a segmentation mask contains supported class IDs."""
    import numpy as np

    mask = np.asarray(mask)

    if mask.ndim != 2:
        raise ValueError("A segmentation mask must be a 2D array.")

    valid_ids = set(CLASS_NAMES) | {IGNORE_INDEX}
    found_ids = set(np.unique(mask).tolist())
    invalid_ids = found_ids - valid_ids

    if invalid_ids:
        raise ValueError(
            f"Mask contains unsupported class IDs: {sorted(invalid_ids)}"
        )

    return True
