"""MegaLoc global descriptors (shortlist) and ALIKED + LightGlue local matching (verification)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from lightglue import ALIKED, LightGlue
from lightglue.utils import rbd

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
# 1024x576 frames keep their aspect ratio: 23 x 41 DINOv2 patches of 14 px
MEGALOC_SIZE = (322, 574)


def bgr_to_tensor(images: list[np.ndarray]) -> torch.Tensor:
    """BGR uint8 frames -> RGB float tensor in [0, 1], shape (B, 3, H, W)."""
    array = np.stack([cv2.cvtColor(image, cv2.COLOR_BGR2RGB) for image in images])
    return torch.from_numpy(array).permute(0, 3, 1, 2).float().div(255)


class MegaLocDescriptor:
    """One 8448-number, L2-normalised place descriptor per image (DINOv2 ViT-B/14 + SALAD)."""

    def __init__(self) -> None:
        self.model = torch.hub.load("gmberton/MegaLoc", "get_trained_model", trust_repo=True).eval().to(DEVICE)

    @torch.inference_mode()
    def __call__(self, images: list[np.ndarray]) -> np.ndarray:
        x = bgr_to_tensor(images)
        x = F.interpolate(x, size=MEGALOC_SIZE, mode="bilinear", antialias=True, align_corners=False)
        x = ((x - IMAGENET_MEAN) / IMAGENET_STD).to(DEVICE)
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
            descriptors = self.model(x)
        return F.normalize(descriptors.float(), dim=-1).cpu().numpy()


@dataclass
class Verification:
    """LightGlue result for one target-frame pair."""

    matches: int  # LightGlue matches above its confidence filter
    inliers: int  # matches consistent with one epipolar geometry (MAGSAC++ fundamental matrix)
    target_points: np.ndarray  # (inliers, 2) pixel coordinates in the target
    frame_points: np.ndarray  # (inliers, 2) pixel coordinates in the frame
    median_dx: float  # median horizontal shift of inliers, frame - target (px); a heading cue


class LightGlueVerifier:
    """ALIKED keypoints (up to 2048 per image) matched by LightGlue, then a MAGSAC++ check."""

    def __init__(self, max_keypoints: int = 2048, ransac_px: float = 2.0) -> None:
        self.extractor = ALIKED(max_num_keypoints=max_keypoints).eval().to(DEVICE)
        self.matcher = LightGlue(features="aliked").eval().to(DEVICE)
        self.ransac_px = ransac_px
        self.target_features: dict | None = None

    @torch.inference_mode()
    def features(self, image: np.ndarray) -> dict:
        return self.extractor.extract(bgr_to_tensor([image])[0].to(DEVICE))

    def set_target(self, image: np.ndarray) -> None:
        self.target_features = self.features(image)

    @torch.inference_mode()
    def verify(self, image: np.ndarray, features: dict | None = None) -> Verification:
        assert self.target_features is not None, "call set_target first"
        frame_features = features if features is not None else self.features(image)
        result = self.matcher({"image0": self.target_features, "image1": frame_features})
        target, frame, result = [rbd(x) for x in (self.target_features, frame_features, result)]
        pairs = result["matches"].cpu().numpy()
        p0 = target["keypoints"][pairs[:, 0]].cpu().numpy() if len(pairs) else np.zeros((0, 2))
        p1 = frame["keypoints"][pairs[:, 1]].cpu().numpy() if len(pairs) else np.zeros((0, 2))
        keep = np.zeros(len(pairs), dtype=bool)
        if len(pairs) >= 8:
            _, mask = cv2.findFundamentalMat(p0, p1, cv2.USAC_MAGSAC, self.ransac_px, 0.999, 10000)
            if mask is not None:
                keep = mask.ravel().astype(bool)
        dx = float(np.median(p1[keep, 0] - p0[keep, 0])) if keep.any() else float("nan")
        return Verification(len(pairs), int(keep.sum()), p0[keep], p1[keep], dx)
