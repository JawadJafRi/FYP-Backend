"""M3 — Fine localization of a video frame on the map.

All poses are 3x3 homographies H mapping (processed) video-frame pixels to map pixels.
Adapted from the FYP Test feasibility code (vloc/localizer.py), split into:

* map_fix()  — match the frame against a map crop aligned to a predicted pose (tracking).
* search()   — match rotated/scaled frame views against candidate map areas (first fix and
               re-localization); the candidates come from M2 retrieval.
"""
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .matcher import View, fit_homography


@dataclass
class Config:
    max_work: int = 768          # long side of the working frame, px
    min_work: int = 320
    upsample: float = 1.5        # how far the map may be upsampled to meet the frame's resolution
    margin: float = 1.5          # map crop size relative to the frame footprint
    max_margin: float = 3.0
    min_inliers: int = 30        # Settings -> Minimum inliers
    min_spread: float = 0.08     # inlier convex hull / frame area
    ransac_px: float = 3.0
    tile_px: int = 1024          # largest search crop during the first fix / re-localization


@dataclass
class Reg:
    H: np.ndarray        # reference of view a -> reference of view b
    inliers: int
    matches: int
    pts: np.ndarray      # inlier keypoints in view a's reference frame
    spread: float
    pa: np.ndarray = None  # matched keypoints in view a / view b pixels (for drawing)
    pb: np.ndarray = None
    mask: np.ndarray = None


@dataclass
class Attempt:
    """Result of one map-fix attempt, accepted or not (the processing screen draws it)."""
    accepted: bool
    inliers: int = 0
    matches: int = 0
    H: np.ndarray = None
    pts: np.ndarray = None
    kind: str = "track"            # "track" (aligned crop) or "search"
    frame_img: np.ndarray = None   # the working frame view
    tile_img: np.ndarray = None    # the map crop it was matched against
    lines: list = field(default_factory=list)  # [x1, y1, x2, y2, inlier] in 0..1 of each image
    reason: str = ""


def apply_h(H, pts):
    pts = np.asarray(pts, float).reshape(-1, 2)
    q = (H @ np.c_[pts, np.ones(len(pts))].T).T
    return q[:, :2] / q[:, 2:3]


def pose_params(H, w0, h0):
    """Centre (map px), heading (rad clockwise from north), scale (map px per frame px)."""
    m = apply_h(H, [[w0 / 2, h0 / 2], [w0, h0 / 2], [0, h0 / 2], [w0 / 2, 0], [w0 / 2, h0]])
    right, up = m[1] - m[2], m[3] - m[4]
    s = (np.linalg.norm(right) / w0 + np.linalg.norm(up) / h0) / 2
    return m[0], math.atan2(up[0], -up[1]), s


def quad(H, w0, h0):
    return apply_h(H, [[0, 0], [w0, 0], [w0, h0], [0, h0]])


def pose_sane(H, w0, h0, s_expected=None, tol=1.8):
    """Reject homographies that mirror, fold or wildly distort the frame."""
    if H is None or not np.all(np.isfinite(H)):
        return False
    q = quad(H, w0, h0)
    if not np.all(np.isfinite(q)):
        return False
    e = np.roll(q, -1, axis=0) - q
    cross = e[:, 0] * np.roll(e, -1, axis=0)[:, 1] - e[:, 1] * np.roll(e, -1, axis=0)[:, 0]
    if np.any(cross <= 0):
        return False
    top, right, bottom, left = np.linalg.norm(e, axis=1)
    if min(top, right, bottom, left) <= 1e-6:
        return False
    if max(top / bottom, bottom / top, left / right, right / left) > 2.5:
        return False
    aspect = ((top + bottom) / (left + right)) / (w0 / h0)
    if not 0.5 < aspect < 2.0:
        return False
    if s_expected is not None:
        s = pose_params(H, w0, h0)[2]
        if not 1 / tol < s / s_expected < tol:
            return False
    return True


def crop_transform(c, theta, g, size):
    """View px -> map px for a view centred at c, rotated by heading theta, g map px per view px."""
    w, h = size
    cs, sn = g * math.cos(theta), g * math.sin(theta)
    return np.array([[cs, -sn, c[0] - (cs * w / 2 - sn * h / 2)],
                     [sn, cs, c[1] - (sn * w / 2 + cs * h / 2)],
                     [0, 0, 1]])


def translate(H, dx, dy):
    """Shift a pose by (dx, dy) map pixels."""
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1.0]]) @ H


def _lines(reg, size_a, size_b, max_lines=60, seed=0):
    """Match lines for drawing: up to ~85 % inliers and ~15 % rejected matches, normalised 0..1."""
    if reg is None or reg.pa is None or len(reg.pa) == 0:
        return []
    rng = np.random.default_rng(seed)
    inl = np.flatnonzero(reg.mask)
    out = np.flatnonzero(~reg.mask)
    n_out = min(len(out), max(3, max_lines // 7))
    n_in = min(len(inl), max_lines - n_out)
    pick = list(rng.choice(inl, n_in, replace=False)) if n_in else []
    pick_out = list(rng.choice(out, n_out, replace=False)) if n_out else []
    lines = []
    for i in pick + pick_out:
        a, b = reg.pa[i], reg.pb[i]
        lines.append([round(float(a[0] / size_a[0]), 4), round(float(a[1] / size_a[1]), 4),
                      round(float(b[0] / size_b[0]), 4), round(float(b[1] / size_b[1]), 4), bool(reg.mask[i])])
    return lines


class Localizer:
    def __init__(self, gmap, matcher, cfg=None):
        self.map, self.m, self.cfg = gmap, matcher, cfg or Config()

    # -- views ---------------------------------------------------------------
    def work_size(self, s, w0, h0):
        return int(np.clip(s * max(w0, h0) * self.cfg.upsample, self.cfg.min_work, self.cfg.max_work))

    def frame_view(self, frame, L, theta=0.0):
        """Features of the frame resized to long side L and rotated so heading theta points up.

        Returns (View, image) — the image is kept for drawing matches.
        """
        h0, w0 = frame.shape[:2]
        k = L / max(w0, h0)
        small = cv2.resize(frame, (max(1, round(w0 * k)), max(1, round(h0 * k))), interpolation=cv2.INTER_AREA)
        h, w = small.shape[:2]
        S = np.diag([w / w0, h / h0, 1.0])
        if abs(theta) < 1e-9:
            return self.m.extract(small, T=np.linalg.inv(S)), small
        c, s = math.cos(theta), math.sin(theta)
        W, Hh = math.ceil(abs(w * c) + abs(h * s)), math.ceil(abs(w * s) + abs(h * c))
        A = np.array([[c, -s, W / 2 - (c * w / 2 - s * h / 2)],
                      [s, c, Hh / 2 - (s * w / 2 + c * h / 2)],
                      [0, 0, 1]])
        img = cv2.warpAffine(small, A[:2], (W, Hh), flags=cv2.INTER_LINEAR)
        mask = cv2.warpAffine(np.full((h, w), 255, np.uint8), A[:2], (W, Hh), flags=cv2.INTER_NEAREST)
        return self.m.extract(img, T=np.linalg.inv(A @ S), mask=mask), img

    def register(self, va, vb):
        pa, pb = self.m.match(va, vb)
        Hv, inl, mask = fit_homography(pa, pb, self.cfg.ransac_px)
        if Hv is None:
            return None
        H = vb.T @ Hv @ np.linalg.inv(va.T)
        pin = pa[mask]
        spread = cv2.contourArea(cv2.convexHull(pin.astype(np.float32))) / (va.size[0] * va.size[1]) if inl >= 3 else 0
        return Reg(H / H[2, 2], inl, len(pa), apply_h(va.T, pin), spread, pa, pb, mask)

    # -- tracking map fix (aligned crop) ------------------------------------
    def map_fix(self, frame, H_pred, margin=None, min_inliers=None, tol=1.8, fv=None, fv_img=None):
        """Match the (unrotated) frame against a map crop aligned to the predicted pose."""
        h0, w0 = frame.shape[:2]
        c, th, s = pose_params(H_pred, w0, h0)
        if fv is None:
            fv, fv_img = self.frame_view(frame, self.work_size(s, w0, h0))
        margin = margin or self.cfg.margin
        g = s * math.hypot(fv.T[0, 0], fv.T[1, 0])  # map px per view px
        size = (round(margin * fv.size[0]), round(margin * fv.size[1]))
        T = crop_transform(c, th, g, size)
        img, mask = self.map.crop(T, size)
        reg = self.register(fv, self.m.extract(img, T=T, mask=mask))
        need = self.cfg.min_inliers if min_inliers is None else min_inliers
        att = Attempt(False, kind="track", frame_img=fv_img, tile_img=img)
        if reg is None:
            att.reason = "no homography"
            return att
        att.inliers, att.matches = reg.inliers, reg.matches
        att.lines = _lines(reg, fv.size, size)
        if reg.inliers < need:
            att.reason = f"{reg.inliers} inliers < {need}"
        elif reg.spread < self.cfg.min_spread:
            att.reason = "inliers bunched in one corner"
        elif not pose_sane(reg.H, w0, h0, s, tol):
            att.reason = "implausible shape"
        else:
            att.accepted, att.H, att.pts = True, reg.H, reg.pts
        return att

    # -- search over candidate areas (first fix / re-localization) ----------
    def search(self, frame, centers_px, headings_deg, footprints_m, min_inliers=None, cancelled=None, log=None,
               progress=None):
        """Try every footprint x candidate area x heading; refine the first good candidate.

        centers_px: candidate area centres (map px), best first (from M2 retrieval).
        progress(tried, total, best_inliers) is called after every match (for the processing screen).
        Returns (Attempt of the accepted fix or the best failed attempt, number of matches tried).
        """
        cfg, gsd = self.cfg, self.map.gsd
        h0, w0 = frame.shape[:2]
        need = cfg.min_inliers if min_inliers is None else min_inliers
        best = Attempt(False, kind="search", reason="no candidate matched")
        tried = 0
        total = max(1, len(footprints_m) * len(centers_px) * len(headings_deg))
        if progress:
            progress(0, total, 0)
        for fp in footprints_m:
            fp_px = fp / gsd
            L = int(np.clip(fp_px * cfg.upsample, cfg.min_work, cfg.max_work))
            g = fp_px / L  # map px per working px
            tp = int(min(cfg.tile_px, math.ceil((fp_px + 512) / g)))
            views = {}
            for c in centers_px:
                if cancelled and cancelled():
                    raise InterruptedError("cancelled")
                T = crop_transform(np.asarray(c, float), 0.0, g, (tp, tp))
                img, mask = self.map.crop(T, (tp, tp))
                tv = self.m.extract(img, T=T, mask=mask)
                if tv.n < 50:
                    tried += len(headings_deg)  # nothing to match in this area (counts as done)
                    if progress:
                        progress(tried, total, best.inliers)
                    continue
                for hd in headings_deg:
                    if cancelled and cancelled():
                        raise InterruptedError("cancelled")
                    key = round(hd % 360, 3)
                    if key not in views:
                        views[key] = self.frame_view(frame, L, math.radians(hd))
                    fv, fv_img = views[key]
                    reg = self.register(fv, tv)
                    tried += 1
                    if progress:
                        progress(tried, total, max(best.inliers, reg.inliers if reg else 0))
                    if not reg:
                        continue
                    if reg.inliers > best.inliers:
                        best = Attempt(False, reg.inliers, reg.matches, kind="search", frame_img=fv_img, tile_img=img,
                                       lines=_lines(reg, fv.size, (tp, tp)), reason=f"best {reg.inliers} inliers")
                    # A candidate only counts if it survives a second match against an aligned crop.
                    if (reg.inliers >= need and reg.spread >= cfg.min_spread
                            and pose_sane(reg.H, w0, h0, fp_px / max(w0, h0), 2.2)):
                        s = pose_params(reg.H, w0, h0)[2]
                        fv2, fv2_img = self.frame_view(frame, self.work_size(s, w0, h0))
                        att = self.map_fix(frame, reg.H, cfg.margin, need, 1.8, fv2, fv2_img)
                        if att.accepted:
                            att.kind = "search"
                            if log:
                                log(f"fix: footprint ~{fp:.0f} m, heading {hd:.0f} deg -> {att.inliers} inliers")
                            return att, tried
            if log:
                log(f"search: footprint {fp:.0f} m, {len(centers_px)} areas x {len(headings_deg)} headings, "
                    f"best {best.inliers} inliers")
        return best, tried
