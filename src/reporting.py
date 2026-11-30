
import json
from datetime import datetime, timezone
from pathlib import Path


def generate_analysis_report(
    image_name,
    segmentation_summary=None,
    change_summary=None,
    geospatial_summary=None,
):
    """Create a structured satellite analysis report."""

    report = {
        "project": "AI Satellite Intelligence System",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "image_name": str(image_name),
        "segmentation": segmentation_summary or {},
        "change_detection": change_summary or {},
        "geospatial": geospatial_summary or {},
    }

    return report


def save_analysis_report(report, output_path):
    """Save an analysis report as a JSON file."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    return output_path


def load_analysis_report(report_path):
    """Load an existing JSON analysis report."""

    report_path = Path(report_path)

    if not report_path.is_file():
        raise FileNotFoundError(
            f"Report not found: {report_path}"
        )

    with report_path.open("r", encoding="utf-8") as file:
        return json.load(file)
