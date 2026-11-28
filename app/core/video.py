"""Video reading with OpenCV: metadata, sampled frames for processing, single frames for previews."""
import cv2
import numpy as np


class VideoError(ValueError):
    pass


def probe(path):
    """Duration, resolution and frame rate of a video file (raises VideoError if unreadable)."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoError("This video cannot be opened. Use an MP4 or MOV file (H.264 or H.265).")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        codec = "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4)).strip("\x00 ") or None
        ok, frame = cap.read()
        if not ok or frame is None:
            raise VideoError("No frame could be decoded from this video (unsupported codec or damaged file).")
        if w <= 0 or h <= 0:
            h, w = frame.shape[:2]
        if fps <= 0 or fps > 1000:
            fps = 30.0
        duration = count / fps if count > 0 else None
        return {"fps": round(fps, 3), "frameCount": count, "durationSeconds": round(duration, 3) if duration else None,
                "width": w, "height": h, "codec": codec}
    finally:
        cap.release()


def view_check(frame):
    """Cheap test before the expensive first-fix search: can this frame be matched to a top-down map?

    Returns (usable, reason). The frame is split into a 4 x 4 grid; a cell is "flat" when it has almost
    no texture. Bright flat cells in the top half mean sky / the horizon is in view (camera not pointing
    down, e.g. an opening skyline shot); mostly flat frames are blur, fog or water.
    """
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    small = cv2.resize(grey, (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32)
    gx = np.abs(np.diff(small, axis=1))[:-1, :]
    gy = np.abs(np.diff(small, axis=0))[:, :-1]
    tex = gx + gy
    rows, cols = 4, 4
    ch, cw = tex.shape[0] // rows, tex.shape[1] // cols
    flat = np.zeros((rows, cols), bool)
    bright = np.zeros((rows, cols), bool)
    for r in range(rows):
        for c in range(cols):
            cell = tex[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw]
            flat[r, c] = cell.mean() < 2.0
            bright[r, c] = small[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw].mean() > 120
    if (flat[:2] & bright[:2]).sum() >= 3:
        return False, "sky or horizon in view (camera not pointing down)"
    if flat.mean() > 0.6:
        return False, "almost no texture (blur, fog, water or a uniform surface)"
    return True, ""


def sample_times(duration, step_s):
    n = int(duration / step_s + 1e-9) + 1
    return [round(i * step_s, 6) for i in range(n)]


def frames(path, step_s, max_side=1280, start_s=0.0):
    """Yield (frame index, time s, BGR frame) every `step_s` seconds of video, downscaled to max_side."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError("This video cannot be opened.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 0 or fps > 1000:
        fps = 30.0
    next_t, idx = start_s, -1
    try:
        while cap.grab():
            idx += 1
            t = idx / fps
            if t + 1e-6 < next_t:
                continue
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                break
            next_t += step_s
            while next_t <= t:  # very low frame rate video: skip sample times already passed
                next_t += step_s
            k = max_side / max(frame.shape[:2])
            if k < 1:
                frame = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            yield idx, t, frame
    finally:
        cap.release()


def grab_frame(path, t, width=640):
    """One frame near time t (seconds), resized to `width`; None if it cannot be decoded."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(t)) * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
            if not ok or frame is None:
                return None
        k = width / frame.shape[1]
        return cv2.resize(frame, (width, max(1, round(frame.shape[0] * k))), interpolation=cv2.INTER_AREA)
    finally:
        cap.release()
