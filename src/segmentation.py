
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


class DoubleConv(nn.Module):
    """Two convolution layers with batch normalization and ReLU."""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class UNet(nn.Module):
    """U-Net architecture for satellite image segmentation."""

    def __init__(self, in_channels=3, num_classes=7):
        super().__init__()

        self.encoder1 = DoubleConv(in_channels, 64)
        self.encoder2 = DoubleConv(64, 128)
        self.encoder3 = DoubleConv(128, 256)
        self.encoder4 = DoubleConv(256, 512)

        self.bottleneck = DoubleConv(512, 1024)

        self.pool = nn.MaxPool2d(kernel_size=2)

        self.upconv4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.decoder4 = DoubleConv(1024, 512)

        self.upconv3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.decoder3 = DoubleConv(512, 256)

        self.upconv2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.decoder2 = DoubleConv(256, 128)

        self.upconv1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.decoder1 = DoubleConv(128, 64)

        self.output = nn.Conv2d(
            64,
            num_classes,
            kernel_size=1,
        )

    def forward(self, x):
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool(enc1))
        enc3 = self.encoder3(self.pool(enc2))
        enc4 = self.encoder4(self.pool(enc3))

        bottleneck = self.bottleneck(self.pool(enc4))

        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.decoder4(dec4)

        dec3 = self.upconv3(dec4)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)

        dec2 = self.upconv2(dec3)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)

        dec1 = self.upconv1(dec2)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)

        return self.output(dec1)


def load_segmentation_model(
    model_path,
    device=None,
    num_classes=None,
):
    """Load a trained segmentation checkpoint."""

    device = device or torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    num_classes = num_classes or Config.NUM_CLASSES

    model = UNet(
        in_channels=Config.IMAGE_CHANNELS,
        num_classes=num_classes,
    ).to(device)

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True,
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    model.load_state_dict(checkpoint)
    model.eval()

    return model


def predict_segmentation(model, image_tensor, device=None):
    """Predict segmentation labels for a CHW image tensor."""

    if not isinstance(image_tensor, torch.Tensor):
        raise TypeError("image_tensor must be a PyTorch tensor.")

    if image_tensor.ndim != 3:
        raise ValueError("Input tensor must have shape (C, H, W).")

    if image_tensor.shape[0] != Config.IMAGE_CHANNELS:
        raise ValueError(
            f"Expected {Config.IMAGE_CHANNELS} image channels."
        )

    device = device or next(model.parameters()).device

    model.eval()

    with torch.no_grad():
        image_tensor = image_tensor.unsqueeze(0).to(device)
        logits = model(image_tensor)
        prediction = torch.argmax(logits, dim=1)

    return prediction.squeeze(0).cpu().numpy()
