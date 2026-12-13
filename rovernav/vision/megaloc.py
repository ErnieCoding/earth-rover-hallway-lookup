"""MegaLoc place descriptors: one 8448-number, L2-normalised vector per image.

MegaLoc is a DINOv2 ViT-B/14 backbone fine-tuned for place recognition with a SALAD aggregation
head (Berton and Masone, 2025). Frames keep their 16:9 shape (322x574 = 23x41 patches of 14 px).
Weights come from torch.hub (github.com/gmberton/MegaLoc, weights on Hugging Face) on first use.
"""

from __future__ import annotations

import cv2
import numpy as np

from .device import pick_device

SIZE = (322, 574)  # height, width; multiples of 14
DIM = 8448


class MegaLoc:
    def __init__(self, device: str | None = None) -> None:
        import torch

        self.torch = torch
        self.device = pick_device(device)
        self.model = torch.hub.load("gmberton/MegaLoc", "get_trained_model", trust_repo=True).eval().to(self.device)
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def __call__(self, images: list[np.ndarray], batch: int = 16) -> np.ndarray:
        """BGR uint8 images -> (N, 8448) float32 descriptors."""
        torch = self.torch
        import torch.nn.functional as F

        out = []
        with torch.inference_mode():
            for start in range(0, len(images), batch):
                chunk = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in images[start : start + batch]]
                if len({im.shape for im in chunk}) > 1:
                    chunk = [cv2.resize(im, (1024, 576), interpolation=cv2.INTER_AREA) for im in chunk]
                x = torch.from_numpy(np.stack(chunk)).permute(0, 3, 1, 2).float().div(255)
                x = F.interpolate(x, size=SIZE, mode="bilinear", antialias=True, align_corners=False)
                x = ((x - self.mean) / self.std).to(self.device)
                with torch.autocast(self.device if self.device != "mps" else "cpu", dtype=torch.float16,
                                    enabled=self.device == "cuda"):
                    d = self.model(x)
                out.append(F.normalize(d.float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, DIM), np.float32)
