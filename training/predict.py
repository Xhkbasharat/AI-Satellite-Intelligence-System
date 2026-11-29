
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from config import Config
from src.preprocessing import (
    load_satellite_image,
    resize_image,
    normalize_image,
    prepare_model_input,
)
from training.inference import SatelliteInference


def predict_image(image_path, model_path, output_path):
    """Generate and save a satellite image segmentation mask."""

    image_path = Path(image_path)
    output_path = Path(output_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Input image not found: {image_path}"
        )

    image = load_satellite_image(str(image_path))
    image = resize_image(image, Config.IMAGE_SIZE)
    image = normalize_image(image)

    input_tensor = prepare_model_input(image)

    inference = SatelliteInference(model_path=model_path)
    prediction = inference.predict(input_tensor)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    mask = Image.fromarray(
        prediction.astype(np.uint8),
        mode="L",
    )
    mask.save(output_path)

    print(f"Prediction saved to: {output_path}")

    return prediction


def main():
    parser = argparse.ArgumentParser(
        description="Satellite image segmentation prediction"
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to the satellite image",
    )

    parser.add_argument(
        "--model",
        default="models/trained/best_model.pth",
        help="Path to trained model checkpoint",
    )

    parser.add_argument(
        "--output",
        default="static/results/prediction.png",
        help="Path to save the predicted mask",
    )

    args = parser.parse_args()

    predict_image(
        image_path=args.image,
        model_path=args.model,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
