
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.segmentation import UNet


class InferenceEngine:
    """Run land-cover segmentation using a trained U-Net model."""

    def __init__(
        self,
        checkpoint_path,
        num_classes=7,
        image_size=256,
        device=None,
    ):
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.image_size = image_size
        self.num_classes = num_classes

        self.model = UNet(num_classes=num_classes).to(self.device)

        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint

        self.model.load_state_dict(state_dict)
        self.model.eval()

    def preprocess(self, image_path):
        """Load and preprocess a satellite image."""
        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        image = Image.open(image_path).convert("RGB")

        image = image.resize(
            (self.image_size, self.image_size),
            Image.Resampling.BILINEAR,
        )

        array = np.asarray(image, dtype=np.float32) / 255.0

        tensor = torch.from_numpy(array)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)

        return tensor.to(self.device)

    @torch.no_grad()
    def predict(self, image_path):
        """Predict a segmentation mask for one satellite image."""
        tensor = self.preprocess(image_path)

        outputs = self.model(tensor)

        prediction = torch.argmax(
            outputs,
            dim=1,
        )

        return prediction.squeeze(0).cpu().numpy().astype(np.uint8)

    def predict_probabilities(self, image_path):
        """Return per-class prediction probabilities."""
        tensor = self.preprocess(image_path)

        outputs = self.model(tensor)

        probabilities = torch.softmax(outputs, dim=1)

        return probabilities.squeeze(0).cpu().numpy()

