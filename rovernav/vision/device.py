"""Pick the compute device: NVIDIA GPU (CUDA), Apple GPU (MPS) or CPU."""

from __future__ import annotations

import os


def pick_device(requested: str | None = None) -> str:
    import torch

    requested = requested or os.getenv("ROVERNAV_DEVICE", "auto")
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
