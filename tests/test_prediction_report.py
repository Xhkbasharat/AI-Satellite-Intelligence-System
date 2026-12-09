
import json

import numpy as np
import pytest

from training.prediction_report import generate_prediction_report


def test_generate_prediction_report(tmp_path):
    prediction = np.array(
        [
            [0, 0, 1, 1],
            [2, 2, 3, 3],
            [4, 4, 5, 5],
            [6, 6, 0, 1],
        ],
        dtype=np.uint8,
    )

    output_path = tmp_path / "reports" / "prediction.json"

    report = generate_prediction_report(
        prediction,
        "satellite.png",
        output_path,
    )

    assert report["total_pixels"] == 16
    assert report["image_dimensions"] == {
        "height": 4,
        "width": 4,
    }
    assert output_path.exists()


def test_report_contains_all_classes(tmp_path):
    prediction = np.zeros((4, 4), dtype=np.uint8)

    report = generate_prediction_report(
        prediction,
        "satellite.png",
        tmp_path / "report.json",
    )

    assert len(report["classes"]) == 7


def test_class_percentages_sum_to_100(tmp_path):
    prediction = np.array(
        [
            [0, 1],
            [2, 3],
        ],
        dtype=np.uint8,
    )

    report = generate_prediction_report(
        prediction,
        "satellite.png",
        tmp_path / "report.json",
    )

    total = sum(
        item["percentage"]
        for item in report["classes"].values()
    )

    assert total == pytest.approx(100.0)


def test_report_is_valid_json(tmp_path):
    prediction = np.zeros((3, 3), dtype=np.uint8)
    output_path = tmp_path / "report.json"

    generate_prediction_report(
        prediction,
        "satellite.png",
        output_path,
    )

    with output_path.open("r", encoding="utf-8") as file:
        loaded = json.load(file)

    assert loaded["total_pixels"] == 9


def test_rejects_wrong_dimensions(tmp_path):
    prediction = np.zeros((2, 2, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        generate_prediction_report(
            prediction,
            "satellite.png",
            tmp_path / "report.json",
        )


def test_rejects_empty_prediction(tmp_path):
    prediction = np.array([], dtype=np.uint8).reshape(0, 0)

    with pytest.raises(ValueError):
        generate_prediction_report(
            prediction,
            "satellite.png",
            tmp_path / "report.json",
        )


def test_rejects_non_integer_prediction(tmp_path):
    prediction = np.zeros((2, 2), dtype=np.float32)

    with pytest.raises(TypeError):
        generate_prediction_report(
            prediction,
            "satellite.png",
            tmp_path / "report.json",
        )


def test_rejects_unknown_class_ids(tmp_path):
    prediction = np.array([[0, 7]], dtype=np.uint8)

    with pytest.raises(ValueError):
        generate_prediction_report(
            prediction,
            "satellite.png",
            tmp_path / "report.json",
        )
