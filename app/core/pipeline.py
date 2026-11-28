"""Processing of one simulation — the per-frame workflow of the project plan (Figure 2).

For every analysed frame (Settings -> frames per second):
  M4  visual odometry (optical flow, LightGlue fallback) -> Kalman predict
  every N-th frame (Settings -> map fix every):
      M2  retrieve the top-k map tiles near the current estimate (DINOv2 + GeM)
      M3  SuperPoint/SIFT + LightGlue + MAGSAC++ against the map
          inliers >= minimum -> Kalman update, otherwise LOW CONFIDENCE (keep the prediction)
  M5  route monitor and decision (cue, checkpoints, off-route)
Before the first fix the frame is searched for around the route's start point (M2 + M3),
and after a long gap without fixes a wider re-localization search runs.

The job object supplies: stage(key), progress(pct), cancelled(), live(**fields), attempt(...), log(msg).
"""
import csv
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from ..config import FRAME_THUMB_WIDTH, PROCESS_MAX_SIDE, TILE_SIZE
from . import gpslog, kalman, mapprep, odometry, report, retrieval, video
from .geo import GeoMap
from .localizer import Config, Localizer, pose_params, pose_sane, translate
from .models import get_matcher
from .route import RouteConfig, RouteMonitor, label_points

STAGES = [
    ("prepare", "Prepare frames", "Open the video, load the map and the models"),
    ("find", "Find map area", "DINOv2 retrieval · first map fix"),
    ("localize", "Localize frames", "Odometry + Kalman · LightGlue map fixes · cues"),
    ("fuse", "Track and fuse", "Fused trajectory · accuracy against GPS"),
    ("decide", "Route decisions", "Checkpoints, deviations, validation report"),
]
SPAN = {"prepare": (0.0, 2.0), "find": (2.0, 8.0), "localize": (8.0, 94.0), "fuse": (94.0, 97.0), "decide": (97.0, 100.0)}

VO_MIN_INLIERS = 40
GATE_M2 = 40.0          # Mahalanobis² above which a tracking fix is treated as an outlier
RELOC_AFTER_S = 10.0    # no map fix for this long -> wide re-localization search
RELOC_RETRY_S = 10.0    # ... repeated at most this often (each search costs many matches)
CANDIDATE_RETRY_S = 8.0  # retrieved-tile search after repeated failures, at most this often
INIT_TRIES = 6
INIT_GAPS = (2.0, 3.0, 5.0, 10.0, 20.0)


class ProcessingError(RuntimeError):
    pass


def footprint_from_camera(altitude_m, fov_deg, w, h):
    """Ground width of the frame. The FOV is the diagonal field of view of the camera (as in drone specs)."""
    diag = 2.0 * altitude_m * math.tan(math.radians(fov_deg) / 2.0)
    return diag * w / math.hypot(w, h)


def headings_around(center_deg, step=30, full=True, span=(-30, 30)):
    if full:
        offs = sorted(range(0, 360, step), key=lambda a: min(a, 360 - a))
        return [(center_deg + (a if a <= 180 else a - 360)) % 360 for a in offs]
    return [(center_deg + a) % 360 for a in (0, span[0], span[1])]


class Processor:
    def __init__(self, sim, map_rec, map_dir, video_path, gps_points, out_dir, job):
        self.sim, self.map_rec, self.map_dir = sim, map_rec, Path(map_dir)
        self.video_path, self.gps_points = video_path, gps_points
        self.out = Path(out_dir)
        self.job = job
        self.s = sim["settings"]

    # ================================================================ setup
    def prepare(self):
        job, s = self.job, self.s
        job.stage("prepare")
        self.meta = video.probe(self.video_path)
        if not self.meta["durationSeconds"]:
            raise ProcessingError("The video length could not be read.")
        self.step_s = 1.0 / float(s["framesPerSecond"])
        self.times = video.sample_times(self.meta["durationSeconds"], self.step_s)
        self.total = len(self.times)
        job.live(totalFrames=self.total, videoSeconds=self.meta["durationSeconds"], videoFps=self.meta["fps"])
        job.progress(0.5)

        self.gmap = GeoMap(self.map_dir / "map.tif")
        self.tiles = mapprep.load_tiles(self.map_dir)
        if self.tiles is None:
            raise ProcessingError("The map has no tiles. Prepare the map again.")
        self.index = mapprep.load_index(self.map_dir, self.tiles)
        if self.index is not None:
            try:
                retrieval.load_model()
            except RuntimeError:
                self.index = None
        self.tile_centers = np.array([[t["cx"], t["cy"]] for t in self.tiles["tiles"]])
        job.progress(1.0)

        features = "sift" if s["matcher"] == "SIFT" else "superpoint"
        kpts = int(s["keypointsPerFrame"])
        self.matcher = get_matcher(features, kpts)
        self.loc = Localizer(self.gmap, self.matcher, Config(min_inliers=int(s["minimumInliers"])))
        # Searches (first fix, re-localization) match one frame against hundreds of rotated/scaled map
        # crops. On a CPU they use at most 1024 keypoints (about 3x faster per match); tracking keeps the
        # configured number. On a GPU the configured number is used everywhere.
        search_kpts = kpts if self.matcher.device.type == "cuda" else min(kpts, 1024)
        self.search_loc = self.loc if search_kpts == kpts else Localizer(
            self.gmap, get_matcher(features, search_kpts), Config(min_inliers=int(s["minimumInliers"])))
        self.search_kpts = search_kpts
        utm = self.gmap.utm
        self.utm = utm
        pts = label_points(self.sim["points"])
        for p in pts:
            p["x"], p["y"] = utm.to_xy(p["lng"], p["lat"])
        self.route = RouteMonitor(pts, RouteConfig.from_settings(s))
        self.start_px = np.array(self.gmap.lonlat_to_px(pts[0]["lng"], pts[0]["lat"]))
        self.kf = kalman.PositionKF()
        self.gps = gpslog.GpsTrack(self.gps_points, utm) if self.gps_points else None
        (self.out / "frames").mkdir(parents=True, exist_ok=True)
        (self.out / "live").mkdir(parents=True, exist_ok=True)
        job.progress(SPAN["prepare"][1])

    # ================================================================ helpers
    def pct(self, stage, frac):
        a, b = SPAN[stage]
        return a + (b - a) * max(0.0, min(1.0, frac))

    def center_utm(self, H, shape):
        c = pose_params(H, shape[1], shape[0])[0]
        return np.array(self.gmap.px_to_utm(c[0], c[1]), float)

    def tile_label(self, px):
        d = np.linalg.norm(self.tile_centers - np.asarray(px, float), axis=1)
        t = self.tiles["tiles"][int(np.argmin(d))]
        return f"r{t['row']:02d} c{t['col']:02d}"

    def retrieve(self, frame, poses, center_px, radius_px, k):
        """M2: top-k tile centres (and similarities) for a frame, best first."""
        if self.index is None:
            d = np.linalg.norm(self.tile_centers - center_px, axis=1)
            order = np.argsort(d)[:k]
            return [self.tile_centers[i] for i in order], [None] * len(order), None
        q = retrieval.frame_descriptors(frame, poses, self.gmap.gsd, TILE_SIZE)
        if center_px is None:
            idx, sims = self.index.search(q, k)
        else:
            idx, sims = self.index.search(q, k, center_px=center_px, radius_px=radius_px)
        rot = None
        if len(idx) and len(poses) > 1:  # which guessed rotation fits the best tiles
            rot = int(np.bincount((self.index.d[idx] @ q.T).argmax(1), minlength=len(poses)).argmax())
        return [self.tile_centers[i] for i in idx], [float(v) for v in sims], rot

    def save_attempt(self, k, t, att, extra=None):
        """Images and match lines of the latest map-fix attempt, for the processing screen."""
        if att.frame_img is not None and att.tile_img is not None:
            fi, ti = att.frame_img, att.tile_img
            kf = 420 / max(fi.shape[:2])
            kt = 420 / max(ti.shape[:2])
            cv2.imwrite(str(self.out / "live" / "frame.jpg"), cv2.resize(fi, None, fx=kf, fy=kf, interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 80])
            cv2.imwrite(str(self.out / "live" / "tile.jpg"), cv2.resize(ti, None, fx=kt, fy=kt, interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 80])
        info = dict(frame=k, t=round(t, 2), accepted=att.accepted, inliers=att.inliers, matches=att.matches,
                    kept=sum(1 for ln in att.lines if ln[4]), rejected=sum(1 for ln in att.lines if not ln[4]),
                    lines=att.lines, kind=att.kind, reason=att.reason)
        if extra:
            info.update(extra)
        self.job.attempt(info)

    # ================================================================ M2 + M3 searches
    def search_progress(self, scope, t, attempt_no=None):
        """Callback for Localizer.search: live numbers for the processing screen (and the progress bar)."""
        def report(tried, total, best):
            self.job.live(search=dict(scope=scope, attempt=attempt_no, of=INIT_TRIES if attempt_no else None,
                                      t=round(t, 1), tried=tried, total=total, best=best))
            if attempt_no:
                self.job.progress(self.pct("find", ((attempt_no - 1) + tried / max(total, 1)) / INIT_TRIES))
        return report

    def initial_search(self, frame, attempt_no, t):
        s, gsd = self.s, self.gmap.gsd
        h0, w0 = frame.shape[:2]
        fp0 = footprint_from_camera(float(self.sim["altitude"]), float(self.sim["fov"]), w0, h0)
        footprints = [fp0, fp0 / 1.4, fp0 * 1.4]
        s0 = fp0 / gsd / w0
        poses = [retrieval.guessed_pose(frame.shape, th, s0) for th in retrieval.rotation_candidates()]
        k = int(s["mapTilesCompared"])
        radius_px = float(s["searchRadius"]) / gsd
        centers, sims, rot = self.retrieve(frame, poses, self.start_px, radius_px, k)
        if self.index is None:
            centers = [self.start_px] + centers[:max(0, k - 1)]
        hint = 0 if rot is None else rot * 90
        headings = headings_around(hint)
        self.job.log(f"first-fix search {attempt_no} at {t:.1f} s: {len(centers)} areas near the start, "
                     f"rotation hint {hint}°, {self.search_kpts} keypoints")
        att, tried = self.search_loc.search(frame, centers, headings, footprints, cancelled=self.job.cancelled,
                                            log=self.job.log, progress=self.search_progress("near the start", t, attempt_no))
        if not att.accepted and attempt_no in (1, 3) and self.index is not None:
            gcenters, _, grot = self.retrieve(frame, poses, None, None, k)
            near = np.linalg.norm(np.array(gcenters) - self.start_px, axis=1) > radius_px if gcenters else []
            gcenters = [c for c, far in zip(gcenters, near) if far]
            if gcenters:
                self.job.log(f"first-fix search {attempt_no}: {len(gcenters)} best areas over the whole map")
                att2, tried2 = self.search_loc.search(frame, gcenters, headings_around(0 if grot is None else grot * 90),
                                                      footprints, cancelled=self.job.cancelled, log=self.job.log,
                                                      progress=self.search_progress("whole map", t, attempt_no))
                tried += tried2
                if att2.accepted or att2.inliers > att.inliers:
                    att = att2
        return att

    def candidate_search(self, frame, H_pred, radius_m, full_headings, t=0.0):
        """M2 near the estimate + M3 against each retrieved tile (when the aligned crop failed)."""
        h0, w0 = frame.shape[:2]
        c, th, sc = pose_params(H_pred, w0, h0)
        fp = sc * w0 * self.gmap.gsd
        hd = math.degrees(th) % 360
        poses = [H_pred] if not full_headings else \
            [retrieval.guessed_pose(frame.shape, a, sc) @ np.eye(3) for a in retrieval.rotation_candidates()]
        center = np.clip(np.asarray(self.gmap.utm_to_px(*self.kf.pos)), 0, [self.gmap.w - 1, self.gmap.h - 1])
        centers, _, rot = self.retrieve(frame, poses, center, radius_m / self.gmap.gsd, int(self.s["mapTilesCompared"]))
        if full_headings:
            headings = headings_around(hd if rot is None else rot * 90)
            footprints = [fp, fp / 1.4, fp * 1.4]
        else:
            headings = headings_around(hd, full=False)
            footprints = [fp]
        scope = "re-localization" if full_headings else "nearby tiles"
        att, _ = self.search_loc.search(frame, centers, headings, footprints, cancelled=self.job.cancelled,
                                        progress=self.search_progress(scope, t))
        self.job.live(search=None)
        return att

    def lightglue_vo(self, prev_frame, frame, s):
        h0, w0 = frame.shape[:2]
        L = self.loc.work_size(s, w0, h0)
        fa, _ = self.loc.frame_view(frame, L)
        fb, _ = self.loc.frame_view(prev_frame, L)
        reg = self.loc.register(fa, fb)
        if reg is None or reg.inliers < VO_MIN_INLIERS:
            return None
        return odometry.VoResult(reg.H, reg.inliers, reg.matches, "LightGlue")

    # ================================================================ main loop
    def run(self):
        job, s = self.job, self.s
        t_start = time.perf_counter()
        self.prepare()
        job.stage("find")
        job.progress(SPAN["find"][0])

        N = int(s["mapFixEvery"])
        gsd = self.gmap.gsd
        lost_after = max(10.0, 3.0 * N * self.step_s)
        frames_out, attempts = [], []
        phase, H = "INIT", None
        init_tries, next_init_t = 0, 0.0
        skipped_views, last_skip_reason = 0, None
        track_clock = None              # (time, frame index) when tracking started
        prev = None                     # (gray, frame, t)
        since_attempt, fail_streak, gate_rejects = 0, 0, 0
        last_fix_t, last_reloc_t, last_cand_t = None, -1e9, -1e9
        first_fix_t, vo_streak = None, False
        fix_times = []
        loop_start = time.perf_counter()
        k = -1
        t = 0.0

        for k, (fidx, t, frame) in enumerate(video.frames(self.video_path, self.step_s, PROCESS_MAX_SIDE)):
            if job.cancelled():
                raise InterruptedError("cancelled")
            f0 = time.perf_counter()
            h0, w0 = frame.shape[:2]
            gray = odometry.prepare(frame)
            rec = dict(k=k, t=round(t, 3), st="INIT")
            status, att = None, None

            if phase == "INIT":
                usable, why = (True, "")
                if init_tries < INIT_TRIES and t + 1e-6 >= next_init_t:
                    usable, why = video.view_check(frame)
                    if not usable:
                        # do not spend a search on it (and do not count it as a try): look at the next frame
                        skipped_views += 1
                        rec["skip"] = why
                        job.live(search=dict(scope="skipped", t=round(t, 1), reason=why))
                        if why != last_skip_reason:
                            job.log(f"frame at {t:.1f} s skipped: {why}")
                            last_skip_reason = why
                if init_tries < INIT_TRIES and t + 1e-6 >= next_init_t and usable:
                    init_tries += 1
                    att = self.initial_search(frame, init_tries, t)
                    job.live(search=None)
                    attempts.append(dict(t=round(t, 2), k=k, accepted=att.accepted, inliers=att.inliers, kind="search",
                                         reason=att.reason))
                    self.save_attempt(k, t, att, dict(tile=None))
                    if att.accepted:
                        H = att.H
                        sig = kalman.fix_sigma(att.inliers, gsd)
                        self.kf.init(self.center_utm(H, frame.shape), sig)
                        phase, status = "TRACK", "MAP"
                        last_fix_t = first_fix_t = t
                        fix_times.append(t)
                        vo_streak = True
                        job.stage("localize")
                        job.log(f"first fix at {t:.1f} s with {att.inliers} inliers")
                    else:
                        next_init_t = t + INIT_GAPS[min(init_tries - 1, len(INIT_GAPS) - 1)]
                        job.log(f"no first fix at {t:.1f} s ({att.reason})")
            else:
                dt = t - prev[2]
                sc = pose_params(H, w0, h0)[2]
                # ---------- M4 visual odometry -> Kalman predict
                vo = odometry.optical_flow(prev[0], gray, VO_MIN_INLIERS)
                if vo is None:
                    vo = self.lightglue_vo(prev[1], frame, sc)
                vo_ok = False
                if vo is not None:
                    H_pred = H @ vo.H
                    H_pred = H_pred / H_pred[2, 2]
                    vo_ok = pose_sane(H_pred, w0, h0, sc, 1.5)
                if vo_ok:
                    delta = self.center_utm(H_pred, frame.shape) - self.center_utm(H, frame.shape)
                    self.kf.predict(dt, delta, kalman.vo_sigma(delta, sc * w0 * gsd))
                    rec["vo"] = vo.inliers
                else:
                    self.kf.predict(dt)
                    target = np.asarray(self.gmap.utm_to_px(*self.kf.pos))
                    c_now = pose_params(H, w0, h0)[0]
                    H_pred = translate(H, *(target - c_now))
                vo_streak = vo_streak and vo_ok

                # ---------- map-fix frame? (every N frames; one immediate retry after a failed attempt)
                since_attempt += 1
                if since_attempt >= N or fail_streak == 1:
                    since_attempt = 0
                    # M2: tiles near the current estimate, ranked by DINOv2 similarity
                    c_pred = pose_params(H_pred, w0, h0)[0]
                    cands, sims, _ = self.retrieve(frame, [H_pred], c_pred, float(s["searchRadius"]) / gsd,
                                                   int(s["mapTilesCompared"]))
                    # M3: aligned crop at the predicted pose
                    margin = min(self.loc.cfg.margin * (1 + 0.25 * fail_streak), self.loc.cfg.max_margin)
                    att = self.loc.map_fix(frame, H_pred, margin)
                    if (not att.accepted and fail_streak >= 2 and cands and t - last_cand_t >= CANDIDATE_RETRY_S):
                        last_cand_t = t
                        att2 = self.candidate_search(frame, H_pred, float(s["searchRadius"]), False, t)
                        if att2.accepted or att2.inliers > att.inliers:
                            att = att2
                    rank = None
                    if att.accepted:
                        c_fix = pose_params(att.H, w0, h0)[0]
                        d = [np.linalg.norm(np.asarray(c) - c_fix) for c in cands]
                        if d and min(d) < TILE_SIZE / 2:
                            rank = int(np.argmin(d)) + 1
                        z = self.center_utm(att.H, frame.shape)
                        sig = kalman.fix_sigma(att.inliers, gsd)
                        _, m2 = self.kf.innovation(z, sig)
                        if att.kind == "track" and m2 > GATE_M2 and gate_rejects < 2:
                            gate_rejects += 1
                            att.accepted, att.reason = False, "inconsistent with odometry"
                        else:
                            gate_rejects = 0
                            if m2 > GATE_M2:
                                self.kf.init(z, sig, vel=self.kf.vel)
                            else:
                                self.kf.update(z, sig)
                            H, status = att.H, "MAP"
                            last_fix_t = t
                            fix_times.append(t)
                            vo_streak = True
                    fail_streak = 0 if att.accepted else fail_streak + 1
                    attempts.append(dict(t=round(t, 2), k=k, accepted=att.accepted, inliers=att.inliers, kind=att.kind,
                                         reason=att.reason, rank=rank))
                    self.save_attempt(k, t, att, dict(tile=self.tile_label(pose_params(att.H if att.accepted else H_pred, w0, h0)[0])))
                if status != "MAP":
                    H = H_pred
                    status = "VO" if vo_ok else "LOST"

                # ---------- re-localization after a long gap
                if status != "MAP" and t - last_fix_t > RELOC_AFTER_S and t - last_reloc_t >= RELOC_RETRY_S:
                    last_reloc_t = t
                    lost_for = t - last_fix_t
                    radius = float(np.clip(float(s["searchRadius"]) + 15 * lost_for, float(s["searchRadius"]),
                                           3 * float(s["searchRadius"])))
                    job.log(f"no map fix for {lost_for:.0f} s at {t:.1f} s: searching {radius:.0f} m around the estimate")
                    att = self.candidate_search(frame, H, radius, full_headings=not vo_streak, t=t)
                    attempts.append(dict(t=round(t, 2), k=k, accepted=att.accepted, inliers=att.inliers, kind="search",
                                         reason=att.reason, rank=None))
                    self.save_attempt(k, t, att, dict(tile=None))
                    if att.accepted:
                        z = self.center_utm(att.H, frame.shape)
                        self.kf.init(z, kalman.fix_sigma(att.inliers, gsd), vel=self.kf.vel)
                        H, status = att.H, "MAP"
                        last_fix_t = t
                        fix_times.append(t)
                        fail_streak, vo_streak = 0, True
                        job.log(f"re-localized at {t:.1f} s with {att.inliers} inliers")

            # ---------- outputs of this frame (M5 decision on the fused position)
            if phase == "TRACK":
                pos, vel = self.kf.pos, self.kf.vel
                lon, lat = self.utm.to_lonlat(*pos)
                c, th, sc = pose_params(H, w0, h0)
                cam_true = math.degrees(th) % 360
                speed = float(np.linalg.norm(vel))
                course_grid = math.degrees(math.atan2(vel[0], vel[1])) % 360
                heading_grid = course_grid if speed >= 1.0 else (cam_true + self.utm.convergence) % 360
                no_fix_for = t - last_fix_t
                conf = "high" if status == "MAP" or (fail_streak < 2 and no_fix_for <= lost_after) else \
                       "lost" if no_fix_for > lost_after else "low"
                dec = self.route.step(t, pos[0], pos[1], heading_grid)
                rec.update(st=status, lat=round(float(lat), 7), lng=round(float(lon), 7), sig=round(self.kf.sigma, 1),
                           inl=att.inliers if att is not None else None, hdg=round(cam_true, 1),
                           crs=round((course_grid - self.utm.convergence) % 360, 1), spd=round(speed, 2),
                           fp=round(sc * w0 * gsd, 1), conf=conf, cue=dec["cue"], th=dec["theta"], xte=dec["crossTrack"],
                           off=dec["offRoute"], nx=dec["next"], dn=dec["distNext"], rem=dec["remaining"])
                if dec["replanned"]:
                    rec["rp"] = [list(self.utm.to_lonlat(*p))[::-1] for p in dec["replanned"]]
                if dec["events"]:
                    rec["ev"] = dec["events"]
                if self.gps is not None:
                    g = self.gps.at(t)
                    if g is not None:
                        rec["gerr"] = round(float(math.hypot(pos[0] - g[0], pos[1] - g[1])), 2)
            if att is not None:
                rec["att"] = bool(att.accepted)

            thumb = cv2.resize(frame, (FRAME_THUMB_WIDTH, max(1, round(h0 * FRAME_THUMB_WIDTH / w0))),
                               interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(self.out / "frames" / f"{k:05d}.jpg"), thumb, [cv2.IMWRITE_JPEG_QUALITY, 72])
            rec["ps"] = round(time.perf_counter() - f0, 3)
            frames_out.append(rec)
            prev = (gray, frame, t)

            # Speed of tracking, measured from the first fix (the first-fix search is not frame work)
            fps = None
            if phase == "TRACK":
                now = time.perf_counter()
                if track_clock is None:
                    track_clock = (now, k)  # frames after this one are pure tracking work
                elif now > track_clock[0]:
                    fps = (k - track_clock[1]) / (now - track_clock[0])
            job.live(frames=k + 1, fps=fps, elapsed=time.perf_counter() - t_start,
                     remaining=(self.total - k - 1) / fps if fps else None, lastFrame=rec,
                     point=[rec["lat"], rec["lng"], rec["st"]] if "lat" in rec else None)
            job.progress(self.pct("localize", (k + 1) / self.total) if phase == "TRACK"
                         else self.pct("find", (k + 1) / self.total))

        if k < 0:
            raise ProcessingError("No frame could be read from the video.")
        loop_seconds = time.perf_counter() - loop_start
        t_end = float(self.meta["durationSeconds"])

        # ================================================================ fuse
        job.stage("fuse")
        job.progress(SPAN["fuse"][0])
        lost_intervals = []
        if first_fix_t is not None:
            marks = fix_times + [t_end]
            for a, b in zip(marks, marks[1:]):
                if b - a > lost_after:
                    inside = [f for f in frames_out if a < f["t"] < b]
                    vo_share = sum(1 for f in inside if f["st"] == "VO") / len(inside) if inside else 0.0
                    max_sigma = max((f.get("sig") or 0 for f in inside), default=0.0)
                    # "odometry": no map fix, but visual odometry kept tracking the whole time
                    kind = "odometry" if vo_share >= 0.8 and max_sigma <= 25 else "lost"
                    lost_intervals.append(dict(start=round(a, 2), end=round(b, 2), open=b == t_end, kind=kind,
                                               voShare=round(vo_share, 2), maxSigma=round(max_sigma, 1)))
        located = [f for f in frames_out if "lat" in f]
        gps_stats = None
        if self.gps is not None:
            errs = [f["gerr"] for f in located if f.get("gerr") is not None]
            if errs:
                by = lambda st: [f["gerr"] for f in located if f.get("gerr") is not None and f["st"] == st]  # noqa: E731
                gps_stats = dict(median=round(report.pct(errs, 50), 2), p95=round(report.pct(errs, 95), 2),
                                 max=round(max(errs), 2), n=len(errs),
                                 mapMedian=report.pct(by("MAP"), 50), voMedian=report.pct(by("VO"), 50))
        job.progress(SPAN["fuse"][1])

        # ================================================================ decide
        job.stage("decide")
        end_events = self.route.finish(t_end)
        if end_events and frames_out:
            frames_out[-1].setdefault("ev", []).extend(end_events)
        route_summary = self.route.summary()
        tracked = [f for f in frames_out if f["st"] != "INIT"]
        n_att = sum(1 for a in attempts)
        n_ok = sum(1 for a in attempts if a["accepted"])
        ranks = [a.get("rank") for a in attempts if a["accepted"] and a.get("kind") == "track"]
        metrics = dict(
            framesAnalysed=len(frames_out), framesTracked=len(tracked), videoSeconds=t_end,
            framesSkippedNotTopDown=skipped_views, searchKeypoints=self.search_kpts,
            analysedFps=float(s["framesPerSecond"]), mapFixEvery=N,
            mapFixAttempts=n_att, mapFixesAccepted=n_ok, mapFixRate=(n_ok / n_att) if n_att else None,
            framesWithFix=sum(1 for f in frames_out if f["st"] == "MAP"),
            voOnlyRate=(sum(1 for f in tracked if f["st"] == "VO") / len(tracked)) if tracked else None,
            lostRate=(sum(1 for f in tracked if f["st"] == "LOST") / len(tracked)) if tracked else None,
            medianInliers=report.pct([a["inliers"] for a in attempts if a["accepted"]], 50),
            firstFixTime=first_fix_t, processingFps=len(frames_out) / loop_seconds if loop_seconds > 0 else None,
            processingSeconds=round(time.perf_counter() - t_start, 1),
            retrievalTop1=(sum(1 for r in ranks if r == 1) / len(ranks)) if ranks else None,
            retrievalTopK=(sum(1 for r in ranks if r is not None) / len(ranks)) if ranks else None,
            device=str(self.matcher.device), matcher=s["matcher"], retrieval=self.index is not None,
            mapResolution=round(gsd, 3),
        )
        rep = report.build(route=route_summary, lost_intervals=lost_intervals, gps_stats=gps_stats, attempts=attempts,
                           frames=frames_out, metrics=metrics, settings=s, first_fix=first_fix_t)
        rep["paths"] = self.paths(frames_out, route_summary, rep)
        self.write_outputs(frames_out, attempts, rep)
        job.progress(100.0)
        return rep

    # ================================================================ outputs
    def paths(self, frames_out, route_summary, rep):
        flown = [[f["lat"], f["lng"], f["st"]] for f in frames_out if "lat" in f]
        replanned, seen = [], set()
        for f in frames_out:
            if f.get("rp") and any(e["kind"] == "off_route" for e in f.get("ev", [])):
                key = tuple(map(tuple, f["rp"]))
                if key not in seen:
                    seen.add(key)
                    replanned.append(f["rp"])
        lost_at = None
        if rep["lostIntervals"]:
            # the "lost" interval if there is one, otherwise the first odometry-only one
            li = next((x for x in rep["lostIntervals"] if x.get("kind") == "lost"), rep["lostIntervals"][0])
            near = [f for f in frames_out if "lat" in f and f["t"] >= li["start"]]
            if near:
                what = "Localization lost" if li.get("kind") == "lost" else "No map fix"
                lost_at = dict(lat=near[0]["lat"], lng=near[0]["lng"], t=li["start"], kind=li.get("kind"),
                               label=f"{what} · {report.mmss(li['start'])}")
        return dict(planned=[[p["lat"], p["lng"]] for p in route_summary["points"]], flown=flown,
                    gps=self.gps.latlng_path() if self.gps is not None else None,
                    replanned=replanned, lostAt=lost_at)

    def write_outputs(self, frames_out, attempts, rep):
        out = self.out
        (out / "track.json").write_text(json.dumps({"step": self.step_s, "frames": frames_out, "attempts": attempts}))
        (out / "report.json").write_text(json.dumps(rep))
        fields = ["k", "t", "st", "lat", "lng", "sig", "inl", "hdg", "crs", "spd", "fp", "conf", "cue", "th", "xte",
                  "off", "nx", "dn", "rem", "gerr", "ps"]
        names = ["frame", "t", "status", "lat", "lon", "sigma_m", "inliers", "camera_heading_deg", "course_deg",
                 "speed_mps", "footprint_m", "confidence", "cue", "heading_error_deg", "cross_track_m", "off_route",
                 "next_point", "dist_next_m", "remaining_m", "gps_error_m", "proc_s"]
        with open(out / "track.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(names)
            for f in frames_out:
                w.writerow([f.get(k, "") if f.get(k) is not None else "" for k in fields])
        located = [f for f in frames_out if "lat" in f]
        coords = " ".join(f"{f['lng']:.7f},{f['lat']:.7f},0" for f in located)
        plan = " ".join(f"{p[1]:.7f},{p[0]:.7f},0" for p in rep["paths"]["planned"])
        (out / "track.kml").write_text(
            '<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
            '<Style id="t"><LineStyle><color>ff3c3ce6</color><width>4</width></LineStyle></Style>'
            '<Style id="p"><LineStyle><color>ffffffff</color><width>3</width></LineStyle></Style>'
            f'<Placemark><name>planned route</name><styleUrl>#p</styleUrl><LineString><coordinates>{plan}'
            '</coordinates></LineString></Placemark>'
            f'<Placemark><name>estimated track</name><styleUrl>#t</styleUrl><LineString><coordinates>{coords}'
            '</coordinates></LineString></Placemark></Document></kml>\n')
