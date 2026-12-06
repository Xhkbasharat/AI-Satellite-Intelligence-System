
import random

import numpy as np
import pytest
import torch

from training.seed import set_seed


def test_set_seed_reproduces_python_random():
    set_seed(42)
    first = random.random()

    set_seed(42)
    second = random.random()

    assert first == second


def test_set_seed_reproduces_numpy_random():
    set_seed(42)
    first = np.random.rand()

    set_seed(42)
    second = np.random.rand()

    assert first == second


def test_set_seed_reproduces_torch_random():
    set_seed(42)
    first = torch.rand(1)

    set_seed(42)
    second = torch.rand(1)

    assert torch.equal(first, second)


def test_negative_seed_is_rejected():
    with pytest.raises(ValueError):
        set_seed(-1)


def test_non_integer_seed_is_rejected():
    with pytest.raises(TypeError):
        set_seed(3.14)


def test_boolean_seed_is_rejected():
    with pytest.raises(TypeError):
        set_seed(True)
