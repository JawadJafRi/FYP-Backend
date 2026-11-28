"""M4 — Visual odometry: frame-to-frame motion as a homography.

Fast path: Lucas-Kanade optical flow on a downscaled grey frame (a few tens of ms on a CPU),
with a forward-backward consistency check and a MAGSAC++ homography.
The pipeline falls back to SuperPoint + LightGlue when optical flow fails (fast rotation, blur).
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .matcher import fit_homography

WORK_LONG = 640


@dataclass
class VoResult:
    H: np.ndarray      # current frame px -> previous frame px
    inliers: int
    tracked: int
    method: str


def prepare(frame):
    """Grey working image + its scale factor (working px per frame px)."""
    h, w = frame.shape[:2]
    k = min(1.0, WORK_LONG / max(h, w))
    small = cv2.resize(frame, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else frame
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    return cv2.equalizeHist(gray), k


def optical_flow(prev, curr, min_inliers=40):
    """prev/curr: outputs of prepare(). Returns VoResult (H in original frame px) or None."""
    (g0, k), (g1, _) = prev, curr
    p0 = cv2.goodFeaturesToTrack(g0, maxCorners=900, qualityLevel=0.01, minDistance=8, blockSize=7)
    if p0 is None or len(p0) < min_inliers:
        return None
    lk = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, **lk)
    if p1 is None:
        return None
    p0r, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **lk)  # backward check
    fb = np.linalg.norm((p0 - p0r).reshape(-1, 2), axis=1)
    good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0)
    a, b = p1.reshape(-1, 2)[good], p0.reshape(-1, 2)[good]  # current -> previous
    if len(a) < min_inliers:
        return None
    H, inl, _ = fit_homography(a, b, 2.0)
    if H is None or inl < min_inliers:
        return None
    S = np.diag([k, k, 1.0])
    Ho = np.linalg.inv(S) @ H @ S  # back to original frame pixels
    return VoResult(Ho / Ho[2, 2], inl, len(a), "optical flow")
