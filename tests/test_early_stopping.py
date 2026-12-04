
import pytest

from training.early_stopping import EarlyStopping


def test_stops_after_patience_is_reached():
    stopper = EarlyStopping(patience=3)

    assert stopper(0.5) is False
    assert stopper(0.6) is False
    assert stopper(0.7) is False
    assert stopper(0.8) is True


def test_improvement_resets_counter():
    stopper = EarlyStopping(patience=2)

    stopper(0.5)
    stopper(0.6)

    assert stopper.counter == 1

    stopper(0.4)

    assert stopper.counter == 0
    assert stopper.best_score == 0.4


def test_max_mode():
    stopper = EarlyStopping(patience=2, mode="max")

    assert stopper(0.7) is False
    assert stopper(0.8) is False
    assert stopper(0.6) is False
    assert stopper(0.5) is True


def test_min_delta():
    stopper = EarlyStopping(patience=2, min_delta=0.05)

    stopper(0.5)
    stopper(0.48)

    assert stopper.counter == 1


def test_reset():
    stopper = EarlyStopping(patience=2)

    stopper(0.5)
    stopper(0.6)
    stopper.reset()

    assert stopper.best_score is None
    assert stopper.counter == 0
    assert stopper.should_stop is False


def test_invalid_patience():
    with pytest.raises(ValueError):
        EarlyStopping(patience=0)


def test_invalid_mode():
    with pytest.raises(ValueError):
        EarlyStopping(mode="invalid")


def test_negative_min_delta():
    with pytest.raises(ValueError):
        EarlyStopping(min_delta=-0.1)


def test_non_numeric_score():
    stopper = EarlyStopping()

    with pytest.raises(TypeError):
        stopper("invalid")


def test_infinite_score():
    stopper = EarlyStopping()

    with pytest.raises(ValueError):
        stopper(float("inf"))
