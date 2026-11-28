"""M2 — Coarse retrieval: DINOv2 + GeM global descriptors and a FAISS index of map tiles.

Offline (map preparation): one descriptor per 512 px map tile -> descriptors.npy (+ FAISS index).
Online (processing): the video frame is rendered north-up at the tiles' ground resolution and its
descriptor is compared with the tiles, either over the whole map or only near the current estimate.

The DINOv2 ViT-S/14 weights are loaded through timm (safetensors from the Hugging Face hub,
downloaded once and cached). If the model cannot be loaded, maps are still usable: candidate
tiles are then simply ordered by distance from the current estimate.
"""
import logging
import math
import threading

import cv2
import numpy as np
import torch

from .models import pick_device

log = logging.getLogger(__name__)

MODEL_NAME = "vit_small_patch14_dinov2.lvd142m"
MODEL_LABEL = "DINOv2 ViT-S/14 + GeM"
INPUT = 224          # network input side (16 x 16 patches of 14 px)
GEM_P = 3.0
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

try:  # FAISS is optional: numpy gives the same result for a few thousand tiles
    import faiss  # noqa: F401
    HAVE_FAISS = True
except Exception:  # pragma: no cover - depends on the platform
    HAVE_FAISS = False

_model = None
_model_error = None
_lock = threading.Lock()


def load_model():
    """The DINOv2 backbone (loaded once). Raises RuntimeError when it is not available."""
    global _model, _model_error
    with _lock:
        if _model is not None:
            return _model
        if _model_error is not None:
            raise RuntimeError(_model_error)
        try:
            import timm
            m = timm.create_model(MODEL_NAME, pretrained=True, img_size=INPUT, num_classes=0)
            _model = m.eval().to(pick_device())
            return _model
        except Exception as exc:  # network down on first use, missing package, ...
            _model_error = f"DINOv2 could not be loaded: {exc}"
            log.warning(_model_error)
            raise RuntimeError(_model_error) from exc


def available():
    try:
        load_model()
        return True
    except RuntimeError:
        return False


@torch.inference_mode()
def describe(images, masks=None):
    """GeM-pooled DINOv2 patch features, L2-normalised. images: list of BGR uint8 (any size).

    masks (optional): list of uint8 masks (0 = invalid) of the same sizes; only patches that are
    mostly valid take part in the pooling, so a rotated frame is not polluted by its black corners.
    """
    model = load_model()
    device = next(model.parameters()).device
    batch, weights = [], []
    for i, img in enumerate(images):
        rgb = cv2.cvtColor(cv2.resize(img, (INPUT, INPUT), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        batch.append(((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1))
        grid = INPUT // 14
        if masks is not None and masks[i] is not None:
            m = cv2.resize((masks[i] > 0).astype(np.float32), (grid, grid), interpolation=cv2.INTER_AREA)
            w = (m.reshape(-1) > 0.6).astype(np.float32)
            if w.sum() < 4:  # almost nothing valid: fall back to every patch
                w[:] = 1
        else:
            w = np.ones(grid * grid, np.float32)
        weights.append(w)
    x = torch.from_numpy(np.stack(batch)).to(device)
    tokens = model.forward_features(x)[:, model.num_prefix_tokens:, :]  # B x N x C
    w = torch.from_numpy(np.stack(weights)).to(device)[:, :, None]
    gem = ((tokens.clamp(min=1e-6) ** GEM_P) * w).sum(1) / w.sum(1)
    gem = gem ** (1.0 / GEM_P)
    gem = torch.nn.functional.normalize(gem, dim=1)
    return gem.cpu().numpy().astype(np.float32)


class TileIndex:
    """Descriptors of one map's tiles, with global (FAISS) and local (numpy) search."""

    def __init__(self, descriptors, centers_px):
        self.d = np.ascontiguousarray(descriptors, np.float32)
        self.centers = np.asarray(centers_px, np.float64)  # N x 2 map px
        self.faiss = None
        if HAVE_FAISS and len(self.d):
            import faiss
            self.faiss = faiss.IndexFlatIP(self.d.shape[1])
            self.faiss.add(self.d)

    def search(self, query, k, center_px=None, radius_px=None):
        """Top-k tile indices and cosine similarities. query: D or R x D (best over the R rows)."""
        q = np.atleast_2d(np.asarray(query, np.float32))
        if center_px is not None and radius_px is not None:
            dist = np.linalg.norm(self.centers - np.asarray(center_px, float), axis=1)
            idx = np.flatnonzero(dist <= radius_px)
            if len(idx) == 0:
                idx = np.argsort(dist)[:k]
            sims = (self.d[idx] @ q.T).max(1)
            order = np.argsort(-sims)[:k]
            return idx[order], sims[order]
        if self.faiss is not None:
            sims, ids = self.faiss.search(q, min(k * 4, len(self.d)))
            best = {}
            for row_s, row_i in zip(sims, ids):  # best similarity per tile over the query rows
                for s, i in zip(row_s, row_i):
                    if i >= 0 and s > best.get(int(i), -2):
                        best[int(i)] = float(s)
            ranked = sorted(best.items(), key=lambda kv: -kv[1])[:k]
            return np.array([i for i, _ in ranked], int), np.array([s for _, s in ranked], np.float32)
        sims = (self.d @ q.T).max(1)
        order = np.argsort(-sims)[:k]
        return order, sims[order]


def north_up_view(frame, H, map_gsd, tile_px, out=INPUT):
    """Render a frame north-up at the tile scale: `out` px covering `tile_px` map pixels.

    H maps frame px -> map px (a pose, or a guessed pose for the initial search).
    Returns (view bgr, valid mask).
    """
    from .localizer import apply_h, crop_transform, pose_params
    h0, w0 = frame.shape[:2]
    c = apply_h(H, [[w0 / 2, h0 / 2]])[0]
    # Shrink the frame first (anti-aliasing) so that one frame pixel is about one view pixel.
    s = pose_params(H, w0, h0)[2]               # map px per frame px
    k = (tile_px / out) / max(s, 1e-9)          # frame px per view px
    if k > 1.5:
        f = 1.0 / k
        frame = cv2.resize(frame, (max(8, round(w0 * f)), max(8, round(h0 * f))), interpolation=cv2.INTER_AREA)
        S = np.diag([frame.shape[1] / w0, frame.shape[0] / h0, 1.0])
        H = H @ np.linalg.inv(S)
    T = crop_transform(c, 0.0, tile_px / out, (out, out))  # view px -> map px
    M = np.linalg.inv(H) @ T                               # view px -> frame px
    view = cv2.warpPerspective(frame, M, (out, out), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    mask = cv2.warpPerspective(np.full(frame.shape[:2], 255, np.uint8), M, (out, out),
                               flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    return view, mask


def guessed_pose(frame_shape, heading_rad, map_px_per_frame_px):
    """A pose centred at the map origin with a given heading and scale (for describing a frame
    before its position is known)."""
    from .localizer import crop_transform
    h0, w0 = frame_shape[:2]
    return crop_transform(np.zeros(2), heading_rad, map_px_per_frame_px, (w0, h0))


def frame_descriptors(frame, poses, map_gsd, tile_px):
    """Descriptors of a frame for each pose in `poses` (one row per pose)."""
    views, masks = [], []
    for H in poses:
        v, m = north_up_view(frame, H, map_gsd, tile_px)
        views.append(v)
        masks.append(m)
    return describe(views, masks)


def rotation_candidates():
    """Headings (radians) tried when the frame orientation is unknown: 0, 90, 180, 270 degrees."""
    return [math.radians(a) for a in (0, 90, 180, 270)]
