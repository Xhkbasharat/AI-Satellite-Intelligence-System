
from pathlib import Path

import torch

from config import Config
from src.segmentation import UNet


class SatelliteInference:
    """Load a trained segmentation model and predict land-cover classes."""

    def __init__(
        self,
        model_path="models/trained/best_model.pth",
        device=None,
    ):
        self.model_path = Path(model_path)

        self.device = torch.device(
            device if device else (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )

        self.model = None

    def load_model(self):
        """Load model weights from a compatible checkpoint."""

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found: {self.model_path}"
            )

        self.model = UNet(
            in_channels=Config.IMAGE_CHANNELS,
            num_classes=Config.NUM_CLASSES,
        )

        checkpoint = torch.load(
            self.model_path,
            map_location=self.device,
            weights_only=True,
        )

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            checkpoint = checkpoint["model_state_dict"]

        self.model.load_state_dict(checkpoint)
        self.model.to(self.device)
        self.model.eval()

        return self.model

    @torch.inference_mode()
    def predict(self, image_tensor):
        """
        Generate a segmentation mask.

        Args:
            image_tensor: Image tensor shaped (C, H, W) or (1, C, H, W).

        Returns:
            Predicted mask shaped (H, W).
        """

        if self.model is None:
            self.load_model()

        if image_tensor.ndim == 3:
            image_tensor = image_tensor.unsqueeze(0)

        if image_tensor.ndim != 4:
            raise ValueError(
                "Input must have shape (C,H,W) or (B,C,H,W)."
            )

        if image_tensor.shape[1] != Config.IMAGE_CHANNELS:
            raise ValueError("Unexpected number of input channels.")

        image_tensor = image_tensor.to(
            device=self.device,
            dtype=torch.float32,
        )

        output = self.model(image_tensor)

        return torch.argmax(output, dim=1)[0].cpu().numpy()
