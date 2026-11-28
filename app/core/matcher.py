"""M3 — Feature matching: SuperPoint (or SIFT) + LightGlue, and MAGSAC++ homography fitting.

Adapted from the FYP Test feasibility code (vloc/matcher.py). SIFT + LightGlue is offered for the
ablation study in the project plan (Settings -> Matcher).
"""
import threading
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from lightglue import SIFT, LightGlue, SuperPoint
from lightglue.utils import rbd


@dataclass
class View:
    """Features of one image plus the 3x3 transform from its pixels to a reference frame."""
    feats: dict
    T: np.ndarray
    size: tuple  # (w, h)

    @property
    def n(self):
        return self.feats["keypoints"].shape[1]


class Matcher:
    def __init__(self, features="superpoint", max_kpts=2048, device=None):
        self.device = device or torch.device("cpu")
        self.features = features
        if features == "sift":
            self.extractor = SIFT(max_num_keypoints=max_kpts).eval().to(self.device)
        else:
            self.extractor = SuperPoint(max_num_keypoints=max_kpts).eval().to(self.device)
        self.matcher = LightGlue(features=features).eval().to(self.device)
        self.lock = threading.Lock()  # one image pair at a time per model

    @torch.inference_mode()
    def extract(self, bgr, T=None, mask=None):
        """Detect keypoints. `mask` (uint8, 0 = invalid) drops keypoints on or near invalid pixels."""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        img = torch.from_numpy(gray).float().div(255.0)[None].to(self.device)
        with self.lock:
            feats = self.extractor.extract(img, resize=None)
        if mask is not None:
            mask = cv2.erode(mask, np.ones((17, 17), np.uint8))
            kp = feats["keypoints"][0].round().long().cpu().numpy()
            x = np.clip(kp[:, 0], 0, mask.shape[1] - 1)
            y = np.clip(kp[:, 1], 0, mask.shape[0] - 1)
            keep = torch.from_numpy(mask[y, x] > 0).to(self.device)
            n = feats["keypoints"].shape[1]
            for key, value in list(feats.items()):  # every per-keypoint tensor (SIFT also has scales/oris)
                if key == "image_size":
                    continue
                if torch.is_tensor(value) and value.dim() >= 2 and value.shape[0] == 1 and value.shape[1] == n:
                    feats[key] = value[:, keep]
        h, w = gray.shape
        return View(feats, np.eye(3) if T is None else T, (w, h))

    @torch.inference_mode()
    def match(self, v0, v1):
        """Matched keypoints (N x 2 each) in the pixel coordinates of each view."""
        if v0.n < 8 or v1.n < 8:
            return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
        with self.lock:
            out = rbd(self.matcher({"image0": v0.feats, "image1": v1.feats}))
        m = out["matches"]
        p0 = v0.feats["keypoints"][0][m[:, 0]].cpu().numpy()
        p1 = v1.feats["keypoints"][0][m[:, 1]].cpu().numpy()
        return p0, p1


def fit_homography(p0, p1, thresh=3.0):
    """MAGSAC++ homography p0 -> p1. Returns (H or None, inlier count, boolean inlier mask)."""
    if len(p0) < 8:
        return None, 0, np.zeros(len(p0), bool)
    H, mask = cv2.findHomography(p0, p1, cv2.USAC_MAGSAC, thresh, maxIters=5000, confidence=0.999)
    if H is None or mask is None:
        return None, 0, np.zeros(len(p0), bool)
    mask = mask.ravel().astype(bool)
    return H, int(mask.sum()), mask
