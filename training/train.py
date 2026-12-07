
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import (
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    NUM_CLASSES,
)
from src.segmentation import UNet
from training.class_weights import calculate_class_weights
from training.checkpoints import save_checkpoint
from training.device import get_device, get_device_info
from training.early_stopping import EarlyStopping
from training.experiment import create_experiment, save_experiment
from training.experiment_logger import ExperimentLogger
from training.loveda_dataset import LoveDADataset
from training.scheduler import create_scheduler, get_learning_rate
from training.seed import set_seed


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    batches = 0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)
        loss = criterion(outputs, masks)

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss detected.")

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        batches += 1

    return total_loss / max(batches, 1)


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    batches = 0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)
        loss = criterion(outputs, masks)

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite validation loss detected.")

        total_loss += loss.item()
        batches += 1

    return total_loss / max(batches, 1)


def main():
    parser = argparse.ArgumentParser(
        description="Train the LoveDA satellite segmentation model."
    )

    parser.add_argument("--train-dir", type=str, default="data/LoveDA/Train")
    parser.add_argument("--val-dir", type=str, default="data/LoveDA/Val")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--experiment-name", type=str, default="loveda-unet")
    parser.add_argument("--use-class-weights", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive.")

    if args.learning_rate <= 0 or args.num_workers < 0:
        parser.error("Learning rate must be positive and workers non-negative.")

    set_seed(args.seed)

    device = get_device()
    print("Device information:", get_device_info())

    train_dataset = LoveDADataset(args.train_dir)
    val_dataset = LoveDADataset(args.val_dir)

    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise RuntimeError("Training and validation datasets must not be empty.")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = UNet(num_classes=NUM_CLASSES).to(device)

    class_weights = None

    if args.use_class_weights:
        class_weights = calculate_class_weights(train_dataset)
        class_weights = torch.as_tensor(
            class_weights,
            dtype=torch.float32,
            device=device,
        )

    criterion = torch.nn.CrossEntropyLoss(
        weight=class_weights,
        ignore_index=255,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
    )

    scheduler = create_scheduler(optimizer)
    early_stopping = EarlyStopping(patience=args.patience)

    checkpoint_dir = Path("models/checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "best_model.pth"

    experiment = create_experiment(
        args.experiment_name,
        settings={
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "num_classes": NUM_CLASSES,
        },
    )

    experiment_logger = ExperimentLogger(args.experiment_name)

    best_validation_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
        )

        validation_loss = validate(
            model,
            val_loader,
            criterion,
            device,
        )

        scheduler.step(validation_loss)

        current_lr = get_learning_rate(optimizer)

        experiment_logger.log(
            epoch,
            {
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "learning_rate": current_lr,
            },
        )

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Validation Loss: {validation_loss:.4f} | "
            f"Learning Rate: {current_lr:.7f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                validation_loss=validation_loss,
                path=checkpoint_path,
            )

            experiment["results"] = {
                "best_validation_loss": best_validation_loss,
                "checkpoint_path": str(checkpoint_path),
            }

            save_experiment(
                experiment,
                Path("experiments") / f"{args.experiment_name}.json",
            )

        if early_stopping(validation_loss):
            print("Early stopping triggered.")
            break

    print("Training finished.")
    print(f"Best validation loss: {best_validation_loss:.4f}")
    print(f"Best checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
