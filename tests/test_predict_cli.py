
import json

import numpy as np
from PIL import Image

from training import predict_cli


def test_prediction_cli_creates_outputs(tmp_path, monkeypatch):
    image_path = tmp_path / "satellite.png"
    output_dir = tmp_path / "outputs"

    Image.new("RGB", (64, 64), color=(80, 120, 60)).save(image_path)

    class FakeEngine:
        def __init__(self, checkpoint_path):
            self.checkpoint_path = checkpoint_path

        def predict(self, input_path):
            return np.zeros((256, 256), dtype=np.uint8)

    monkeypatch.setattr(
        predict_cli,
        "InferenceEngine",
        FakeEngine,
    )

    monkeypatch.setattr(
        predict_cli,
        "generate_prediction_report",
        lambda prediction, image_path, output_path: (
            output_path.write_text(
                json.dumps({"total_pixels": int(prediction.size)}),
                encoding="utf-8",
            )
        ),
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "predict_cli",
            "--image",
            str(image_path),
            "--checkpoint",
            "fake-checkpoint.pth",
            "--output-dir",
            str(output_dir),
        ],
    )

    predict_cli.main()

    mask_path = output_dir / "satellite_prediction.png"
    report_path = output_dir / "satellite_report.json"

    assert mask_path.exists()
    assert report_path.exists()

    with report_path.open("r", encoding="utf-8") as file:
        report = json.load(file)

    assert report["total_pixels"] == 256 * 256


def test_prediction_cli_rejects_missing_image(tmp_path, monkeypatch):
    missing_image = tmp_path / "missing.png"

    monkeypatch.setattr(
        "sys.argv",
        [
            "predict_cli",
            "--image",
            str(missing_image),
        ],
    )

    try:
        predict_cli.main()
    except SystemExit as error:
        assert error.code == 2
    else:
        raise AssertionError("Expected CLI argument error.")
