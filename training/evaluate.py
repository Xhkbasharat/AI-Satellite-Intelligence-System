
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import Config
from training.dataset import SatelliteDataset
from training.metrics import calculate_metrics
from src.segmentation import UNet


def evaluate_model(model, dataloader, device):
    """Evaluate a segmentation model using accuracy, IoU and Dice."""

    model.eval()

    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for images, masks in dataloader:
            images = images.to(device)
            outputs = model(images)

            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )
            all_targets.extend(
                masks.numpy()
            )

    if not all_targets:
        raise ValueError("Evaluation dataset is empty.")

    return calculate_metrics(
        all_predictions,
        all_targets,
        num_classes=Config.NUM_CLASSES,
    )


def load_model(checkpoint_path, device):
    """Load trained model weights."""

    model = UNet(
        in_channels=Config.IMAGE_CHANNELS,
        num_classes=Config.NUM_CLASSES,
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    model.load_state_dict(checkpoint)
    return model


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the satellite segmentation model."
    )

    parser.add_argument(
        "--images",
        required=True,
        help="Directory containing evaluation images.",
    )

    parser.add_argument(
        "--masks",
        required=True,
        help="Directory containing evaluation masks.",
    )

    parser.add_argument(
        "--checkpoint",
        default=str(Config.TRAINED_MODEL_DIR / "best_model.pth"),
        help="Path to trained model checkpoint.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=Config.BATCH_SIZE,
    )

    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch-size must be positive.")

    checkpoint_path = Path(args.checkpoint)

    if not checkpoint_path.is_file():
        parser.error(
            f"Checkpoint not found: {checkpoint_path}"
        )

    dataset = SatelliteDataset(
        image_dir=args.images,
        mask_dir=args.masks,
    )

    if len(dataset) == 0:
        parser.error("Evaluation dataset contains no samples.")

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = load_model(checkpoint_path, device)

    metrics = evaluate_model(
        model,
        dataloader,
        device,
    )

    print("\nSatellite Model Evaluation")
    print("-" * 35)

    for name, value in metrics.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
