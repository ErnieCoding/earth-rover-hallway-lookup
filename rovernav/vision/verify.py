"""Check that two images show the same place: learned keypoints + LightGlue + a geometric fit.

Default: ALIKED keypoints (SuperPoint on Apple GPUs, where ALIKED's deformable convolution is not
supported), LightGlue matching, and a fundamental matrix fitted with MAGSAC++ (the right model for a
3D scene seen from two positions). geometry="homography" plus min_ratio reproduces the stricter
plane-based check used in an earlier version of this lookup.

The median horizontal shift of the inliers gives the heading difference between the two views:
heading_deg = shift_px / focal_px (equidistant lens model, accurate near the image centre).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .device import pick_device

# Front camera focal length in pixels for 1024-wide frames, equidistant model (about 110 degrees
# across). Measured on 19 recorded turns: summed feature shift between consecutive frames divided
# by the gyro angle; in-place left turns give 500-585 px, median 535.
FOCAL_PX = 535.0


@dataclass
class Match:
    matches: int  # LightGlue matches above its confidence filter
    inliers: int  # matches consistent with one geometric model
    points0: np.ndarray  # (inliers, 2) pixels in image 0
    points1: np.ndarray  # (inliers, 2) pixels in image 1
    median_dx: float  # median horizontal shift of inliers, image1 - image0 (px)

    @property
    def ratio(self) -> float:
        return self.inliers / self.matches if self.matches else 0.0

    def heading_deg(self, focal_px: float = FOCAL_PX) -> float:
        """How far image 1 is rotated relative to image 0, in degrees (positive = image 1 was taken
        facing further left, i.e. counter-clockwise). When the camera turns left, features move right
        in the picture. Uses inliers near the image centre, where the lens bends least.
        """
        if len(self.points0) == 0:
            return float("nan")
        central = np.abs(self.points0[:, 0] - 512) < 300
        pts0, pts1 = (self.points0[central], self.points1[central]) if central.sum() >= 5 else (self.points0, self.points1)
        return float(np.degrees(np.median(pts1[:, 0] - pts0[:, 0]) / focal_px))


class Verifier:
    def __init__(self, features: str = "aliked", device: str | None = None, max_keypoints: int = 2048,
                 geometry: str = "fundamental", ransac_px: float = 2.0) -> None:
        import torch
        from lightglue import ALIKED, LightGlue, SuperPoint

        self.torch = torch
        self.device = pick_device(device)
        if self.device == "mps" and features == "aliked":
            features = "superpoint"
        extractor = {"aliked": ALIKED, "superpoint": SuperPoint}[features]
        self.extractor = extractor(max_num_keypoints=max_keypoints).eval().to(self.device)
        self.matcher = LightGlue(features=features).eval().to(self.device)
        self.features_name = features
        self.geometry = geometry
        self.ransac_px = ransac_px

    def features(self, image: np.ndarray, mask: np.ndarray | None = None) -> dict:
        """Keypoints of a BGR image; keypoints where mask == 0 (e.g. a cone) are dropped."""
        torch = self.torch
        with torch.inference_mode():
            x = torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div(255)
            feats = self.extractor.extract(x.to(self.device))
        if mask is not None:
            kp = feats["keypoints"][0].round().long().cpu().numpy()
            h, w = mask.shape[:2]
            keep = mask[np.clip(kp[:, 1], 0, h - 1), np.clip(kp[:, 0], 0, w - 1)] > 0
            keep_t = torch.from_numpy(keep).to(feats["keypoints"].device)
            for key in ("keypoints", "keypoint_scores", "descriptors"):
                if key in feats:
                    feats[key] = feats[key][:, keep_t]
        return feats

    def match(self, feats0: dict, feats1: dict) -> Match:
        from lightglue.utils import rbd

        torch = self.torch
        if min(feats0["keypoints"].shape[1], feats1["keypoints"].shape[1]) < 8:
            return Match(0, 0, np.zeros((0, 2)), np.zeros((0, 2)), float("nan"))
        with torch.inference_mode():
            result = self.matcher({"image0": feats0, "image1": feats1})
        f0, f1, result = rbd(feats0), rbd(feats1), rbd(result)
        pairs = result["matches"].cpu().numpy()
        p0 = f0["keypoints"][pairs[:, 0]].cpu().numpy() if len(pairs) else np.zeros((0, 2))
        p1 = f1["keypoints"][pairs[:, 1]].cpu().numpy() if len(pairs) else np.zeros((0, 2))
        keep = np.zeros(len(pairs), bool)
        if self.geometry == "homography" and len(pairs) >= 4:
            _, mask = cv2.findHomography(p0, p1, cv2.RANSAC, 4.0)
            keep = mask.ravel().astype(bool) if mask is not None else keep
        elif len(pairs) >= 8:
            _, mask = cv2.findFundamentalMat(p0, p1, cv2.USAC_MAGSAC, self.ransac_px, 0.999, 10000)
            keep = mask.ravel().astype(bool) if mask is not None else keep
        dx = float(np.median(p1[keep, 0] - p0[keep, 0])) if keep.any() else float("nan")
        return Match(len(pairs), int(keep.sum()), p0[keep], p1[keep], dx)

    def __call__(self, image0: np.ndarray, image1: np.ndarray, mask0=None, mask1=None) -> Match:
        return self.match(self.features(image0, mask0), self.features(image1, mask1))
