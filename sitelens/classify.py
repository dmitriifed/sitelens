"""Score building crops with the published damage classifier (MobileNetV2, one logit)."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import mobilenet_v2

from sitelens.device import resolve_device

# The release asset `mobilenetv2_noto.pt` of github.com/dmitriifed/sitelens, tag weights-v1.
WEIGHTS_URL = "https://github.com/dmitriifed/sitelens/releases/download/weights-v1/mobilenetv2_noto.pt"
WEIGHTS_SHA256 = "a2b787ca219baddfb2d1ef3a57790f9441e4ba497eb4fbef5acd50331b5935ba"
# The contrast pivot of the mosaic these weights were trained on. Every mosaic
# is adjusted with it, so that its crops are adjusted as the training crops were.
TRAINING_PIVOT = 86

# As model/train.py prepared the crops for the network.
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
THRESHOLD = 0.5  # destroyed when the probability is at least this
PRECISION = "ieee"  # cuDNN convolutions in full fp32: TF32 moved GPU scores by up to 0.0020

_PREPARE = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)


def build_model() -> nn.Module:
    """MobileNetV2 with a one-logit head, as model/train.py built it, without pretrained weights."""
    model = mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    return model


def load_weights(path: Path | str, sha256: str = WEIGHTS_SHA256) -> nn.Module:
    """The model with the weights at `path`, on the CPU, after checking their sha256.

    The model carries the checked sha256 as `weights_sha256`, so that a record
    can name the weights it was scored with; a model built any other way has none.
    """
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise ValueError(f"weights at {path} have sha256 {digest}, expected {sha256}")
    model = build_model()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.weights_sha256 = digest
    return model.eval()


@torch.no_grad()
def classify(
    images: np.ndarray, model: nn.Module, device: str | torch.device | None = None, batch_size: int = 64
) -> np.ndarray:
    """Probability that each building is destroyed, for N x H x W x 3 uint8 crops."""
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[3] != 3:
        raise ValueError("expected N x H x W x 3 uint8 crops")
    device = resolve_device(device)
    model = model.to(device).eval()

    previous = torch.backends.cudnn.conv.fp32_precision
    torch.backends.cudnn.conv.fp32_precision = PRECISION
    try:
        probabilities = []
        for start in range(0, len(images), batch_size):
            batch = torch.stack([_PREPARE(Image.fromarray(i)) for i in images[start : start + batch_size]])
            logits = model(batch.to(device)).squeeze(1)
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
    finally:
        torch.backends.cudnn.conv.fp32_precision = previous
    return np.concatenate(probabilities) if probabilities else np.zeros(0, dtype=np.float32)
