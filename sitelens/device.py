"""Where the model runs: the one place that chooses between CPU and GPU."""

import torch

SUPPORTED = ("cpu", "cuda")


def resolve_device(requested: str | torch.device | None = None) -> torch.device:
    """Return the torch device to run on.

    None picks the GPU when CUDA is available and the CPU otherwise. A device
    that is asked for by name is used as given; asking for CUDA on a machine
    without it raises instead of silently falling back to the CPU, so that a
    run never reports CPU numbers as GPU numbers.
    """
    if requested is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type not in SUPPORTED:
        raise ValueError(f"unsupported device {device.type!r}; use one of {SUPPORTED}")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False")
    return device
