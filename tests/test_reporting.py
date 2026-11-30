
import json

import pytest

from src.reporting import (
    generate_analysis_report,
    save_analysis_report,
    load_analysis_report,
)


def test_generate_analysis_report():
    report = generate_analysis_report(
        image_name="satellite_image.tif",
        segmentation_summary={"vegetation": 45.5},
        change_summary={"change_percentage": 12.0},
        geospatial_summary={"area_km2": 2.5},
    )

    assert report["image_name"] == "satellite_image.tif"
    assert report["segmentation"]["vegetation"] == 45.5
    assert report["change_detection"]["change_percentage"] == 12.0
    assert report["geospatial"]["area_km2"] == 2.5
    assert "generated_at" in report


def test_save_and_load_analysis_report(tmp_path):
    report = generate_analysis_report(
        image_name="test_image.tif",
        segmentation_summary={"water": 20.0},
    )

    output_path = tmp_path / "reports" / "report.json"

    saved_path = save_analysis_report(report, output_path)

    assert saved_path.exists()

    loaded_report = load_analysis_report(saved_path)

    assert loaded_report["image_name"] == "test_image.tif"
    assert loaded_report["segmentation"]["water"] == 20.0


def test_load_missing_report(tmp_path):
    missing_path = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError):
        load_analysis_report(missing_path)


def test_saved_report_is_valid_json(tmp_path):
    report = generate_analysis_report("image.tif")
    output_path = tmp_path / "report.json"

    save_analysis_report(report, output_path)

    with output_path.open("r", encoding="utf-8") as file:
        loaded = json.load(file)

    assert loaded["project"] == "AI Satellite Intelligence System"
