"""The image adjustment the published weights were trained on."""

import numpy as np

BRIGHTNESS = 1 + 30 / 255
CONTRAST = 1.5
GAMMA = 0.7


def contrast_pivot(rgb: np.ndarray) -> int:
    """The grey level the contrast step pivots on: the mean luma of the
    brightened image, rounded as PIL's ImageEnhance.Contrast rounds it."""
    bright = _brighten(rgb).astype(np.uint32)
    luma = (bright[..., 0] * 19595 + bright[..., 1] * 38470 + bright[..., 2] * 7471 + 0x8000) >> 16
    return int(luma.mean() + 0.5)


def adjust_image(rgb: np.ndarray, pivot: int | None = None) -> tuple[np.ndarray, int]:
    """Brighten, raise contrast around `pivot`, apply gamma. Returns (image, pivot).

    With pivot=None the pivot is taken from this image, which is what the
    legacy script did for the whole mosaic. Pass the pivot of the training
    mosaic to adjust any other image the way the training crops were adjusted.
    """
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("expected an H x W x 3 uint8 array")
    if pivot is None:
        pivot = contrast_pivot(rgb)
    x = _brighten(rgb).astype(np.float32)
    x = np.clip(np.trunc(np.float32(pivot) + np.float32(CONTRAST) * (x - np.float32(pivot))), 0, 255)
    x = np.clip((x / np.float32(255.0)) ** np.float32(GAMMA), 0, 1)
    return (x * 255).astype(np.uint8), pivot


def _brighten(rgb: np.ndarray) -> np.ndarray:
    x = np.trunc(rgb.astype(np.float32) * np.float32(BRIGHTNESS))
    return np.clip(x, 0, 255).astype(np.uint8)
