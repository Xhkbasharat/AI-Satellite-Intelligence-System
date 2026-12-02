
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import Config
from training.manifest_dataset import LoveDAManifestDataset
from training.checkpoints import save_checkpoint
from training.class_weights import (
    calculate_class_weights,
    save_class_weights,
)
from src.segmentation import UNet


def set_seed(seed):
    """Set random seeds for reproducible experiments."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Run one training epoch."""

    model.train()
    running_loss = 0.0
    sample_count = 0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, masks)

        if not torch.isfinite(loss):
            raise RuntimeError("Training loss is not finite.")

        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        sample_count += batch_size

    return running_loss / max(sample_count, 1)


def validate(model, loader, criterion, device):
    """Calculate validation loss."""

    model.eval()
    running_loss = 0.0
    sample_count = 0

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            loss = criterion(outputs, masks)

            if not torch.isfinite(loss):
                raise RuntimeError("Validation loss is not finite.")

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size
            sample_count += batch_size

    return running_loss / max(sample_count, 1)


def main():
    parser = argparse.ArgumentParser(
        description="Train a U-Net model using LoveDA."
    )

    parser.add_argument(
        "--train-manifest",
        default=str(
            Config.PROCESSED_DATA_DIR
            / "loveda"
            / "train_manifest.csv"
        ),
    )

    parser.add_argument(
        "--val-manifest",
        default=str(
            Config.PROCESSED_DATA_DIR
            / "loveda"
            / "val_manifest.csv"
        ),
    )

    parser.add_argument("--epochs", type=int, default=Config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=Config.BATCH_SIZE)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=Config.LEARNING_RATE,
    )

    parser.add_argument(
        "--use-class-weights",
        action="store_true",
        help="Use calculated LoveDA class weights.",
    )

    args = parser.parse_args()

    if args.epochs <= 0 or args.batch_size <= 0:
        parser.error("Epochs and batch size must be positive.")

    if args.learning_rate <= 0:
        parser.error("Learning rate must be positive.")

    set_seed(Config.RANDOM_SEED)

    train_dataset = LoveDAManifestDataset(args.train_manifest)
    val_dataset = LoveDAManifestDataset(args.val_manifest)

    if len(train_dataset) == 0 or len(val_dataset) == 0:
        parser.error("Training and validation datasets must not be empty.")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = UNet(
        in_channels=Config.IMAGE_CHANNELS,
        num_classes=Config.NUM_CLASSES,
    ).to(device)

    class_weights = None

    if args.use_class_weights:
        mask_paths = [
            sample["mask"]
            for sample in train_dataset.samples
        ]

        weights = calculate_class_weights(
            mask_paths,
            num_classes=Config.NUM_CLASSES,
            ignore_index=Config.IGNORE_INDEX,
        )

        weights_path = (
            Config.PROCESSED_DATA_DIR
            / "loveda"
            / "class_weights.npy"
        )

        save_class_weights(weights, weights_path)

        class_weights = torch.tensor(
            weights,
            dtype=torch.float32,
            device=device,
        )

        print(f"Class weights saved: {weights_path}")

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        ignore_index=Config.IGNORE_INDEX,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
    )

    checkpoint_dir = Path(Config.CHECKPOINT_DIR)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    best_checkpoint = checkpoint_dir / "best_loveda_model.pth"

    print(f"Device: {device}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Class weighting enabled: {args.use_class_weights}")

    for epoch in range(args.epochs):
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        val_loss = validate(
            model,
            val_loader,
            criterion,
            device,
        )

        print(
            f"Epoch [{epoch + 1}/{args.epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Validation Loss: {val_loss:.4f}"
        )

        if np.isfinite(val_loss) and val_loss < best_val_loss:
            best_val_loss = val_loss

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch + 1,
                validation_loss=val_loss,
                output_path=best_checkpoint,
                num_classes=Config.NUM_CLASSES,
            )

            print(f"Best checkpoint saved: {best_checkpoint}")

    print("\nTraining finished.")
    print(f"Best validation loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
