
import random

import numpy as np
import torch


def set_seed(seed=42):
    """Set random seeds for reproducible experiments."""

    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("Seed must be an integer.")

    if seed < 0:
        raise ValueError("Seed cannot be negative.")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
