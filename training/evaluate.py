
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import Config
from training.manifest_dataset import LoveDAManifestDataset
from training.metrics import calculate_metrics
from src.segmentation import UNet


def evaluate_model(model, dataloader, device):
    """Evaluate segmentation predictions using standard metrics."""

    model.eval()

    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for images, masks in dataloader:
            images = images.to(device)
            outputs = model(images)

            predictions = torch.argmax(outputs, dim=1)

            for prediction, target in zip(
                predictions.cpu().numpy(),
                masks.numpy(),
            ):
                all_predictions.append(prediction)
                all_targets.append(target)

    if not all_targets:
        raise ValueError("Evaluation dataset is empty.")

    return calculate_metrics(
        all_predictions,
        all_targets,
        num_classes=Config.NUM_CLASSES,
        ignore_index=Config.IGNORE_INDEX,
    )


def load_model(checkpoint_path, device):
    """Load a trained LoveDA segmentation checkpoint."""

    model = UNet(
        in_channels=Config.IMAGE_CHANNELS,
        num_classes=Config.NUM_CLASSES,
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    if "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    model.load_state_dict(checkpoint)
    return model


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the trained LoveDA segmentation model."
    )

    parser.add_argument(
        "--manifest",
        default=str(
            Config.PROCESSED_DATA_DIR / "loveda" / "val_manifest.csv"
        ),
    )

    parser.add_argument(
        "--checkpoint",
        default=str(
            Config.CHECKPOINT_DIR / "best_loveda_model.pth"
        ),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=Config.BATCH_SIZE,
    )

    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("Batch size must be positive.")

    checkpoint_path = Path(args.checkpoint)

    if not checkpoint_path.is_file():
        parser.error(f"Checkpoint not found: {checkpoint_path}")

    dataset = LoveDAManifestDataset(args.manifest)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = load_model(checkpoint_path, device)

    metrics = evaluate_model(model, loader, device)

    print("\nLoveDA Model Evaluation")
    print("=" * 35)

    for name, value in metrics.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
