
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from training.inference_engine import InferenceEngine
from training.prediction_report import generate_prediction_report


def main():
    parser = argparse.ArgumentParser(
        description="Run satellite image land-cover prediction."
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to the input satellite image.",
    )

    parser.add_argument(
        "--checkpoint",
        default="models/checkpoints/best_model.pth",
        help="Path to the trained model checkpoint.",
    )

    parser.add_argument(
        "--output-dir",
        default="outputs/predictions",
        help="Directory for prediction outputs.",
    )

    args = parser.parse_args()

    image_path = Path(args.image)
    output_dir = Path(args.output_dir)

    if not image_path.is_file():
        parser.error(f"Input image does not exist: {image_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    engine = InferenceEngine(args.checkpoint)

    prediction = engine.predict(image_path)

    mask_path = output_dir / f"{image_path.stem}_prediction.png"
    report_path = output_dir / f"{image_path.stem}_report.json"

    Image.fromarray(
        prediction.astype(np.uint8),
        mode="L",
    ).save(mask_path)

    generate_prediction_report(
        prediction=prediction,
        image_path=image_path,
        output_path=report_path,
    )

    print("Prediction completed successfully.")
    print(f"Prediction mask: {mask_path}")
    print(f"Prediction report: {report_path}")


if __name__ == "__main__":
    main()
