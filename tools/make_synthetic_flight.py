"""Render a simulated downward-camera drone flight along a route, with known ground truth.

Used to test the whole pipeline (M2-M5) where the right answer is known:
  flight.mp4   the video (1280 x 720)
  flight.SRT   a DJI-style GPS log (ground truth, for the accuracy check)
  truth.csv    frame, t, lat, lon, heading_deg, footprint_m
  route.json   the planned route for the API (start, checkpoints, destination)

The drone flies through the waypoints with a limited turn rate. `--detour LEG:METRES` makes the
flown path leave the planned route halfway along a leg (to test the off-route alert), and
`--skip N` makes it fly past checkpoint N at a distance (to test a missed checkpoint).

  .venv/Scripts/python.exe tools/make_synthetic_flight.py --map "D:/FYP Test/data/maps/isb.tif" \
      --waypoints 33.7171,73.0516 33.7200,73.0545 33.7215,73.0590 --out storage/synth/easy
"""
import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.core.geo import GeoMap  # noqa: E402
from app.core.localizer import crop_transform  # noqa: E402


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def srt_time(t):
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True, help="GeoTIFF to render from (any CRS GeoMap can read)")
    ap.add_argument("--waypoints", nargs="+", required=True, help="lat,lon ... (first = start, last = destination)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--speed", type=float, default=12.0, help="m/s")
    ap.add_argument("--altitude", type=float, default=120.0)
    ap.add_argument("--fov", type=float, default=84.0, help="diagonal field of view, degrees")
    ap.add_argument("--turn-rate", type=float, default=30.0, help="deg/s")
    ap.add_argument("--yaw-wobble", type=float, default=12.0, help="camera yaw oscillation, deg")
    ap.add_argument("--tilt", type=float, default=1e-4)
    ap.add_argument("--start-error", type=float, default=40.0, help="error of the planned start point, m")
    ap.add_argument("--detour", default=None, help="LEG:METRES — fly a sideways detour on leg LEG (1-based)")
    ap.add_argument("--skip", type=int, default=None, help="pass checkpoint N at about 60 m instead of over it")
    ap.add_argument("--hover", type=float, default=3.0, help="seconds hovering at the destination")
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    gm = GeoMap(args.map, levels=1)
    W, H = 1280, 720
    plan = [tuple(map(float, w.split(","))) for w in args.waypoints]
    to_xy = lambda lat, lon: np.array(gm.utm.to_xy(lon, lat))  # noqa: E731
    plan_xy = [to_xy(*p) for p in plan]

    # flown waypoints (UTM): the plan, plus an optional detour / skipped checkpoint
    flown = [p.copy() for p in plan_xy]
    if args.skip:
        i = args.skip
        a, b, c = plan_xy[i - 1], plan_xy[i], plan_xy[i + 1]
        n = (a - b) / np.linalg.norm(a - b) + (c - b) / np.linalg.norm(c - b)
        n = n / (np.linalg.norm(n) or 1)
        flown[i] = b + n * 60.0
    if args.detour:
        leg, metres = args.detour.split(":")
        leg, metres = int(leg), float(metres)
        a, b = flown[leg - 1], flown[leg]
        d = (b - a) / np.linalg.norm(b - a)
        side = np.array([d[1], -d[0]])
        flown.insert(leg, a + (b - a) * 0.5 + side * metres)

    diag = 2 * args.altitude * math.tan(math.radians(args.fov) / 2)
    fp = diag * W / math.hypot(W, H)  # ground width of the frame
    gsd = gm.gsd
    C = np.array([[1, 0, W / 2], [0, 1, H / 2], [0, 0, 1.0]])
    ph = rng.uniform(0, 2 * math.pi, 6)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    video = cv2.VideoWriter(str(out / "flight.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
    pos = flown[0].copy()
    d0 = flown[1] - flown[0]
    phi = math.atan2(d0[0], d0[1])  # heading, clockwise from grid north
    target, rows, t, hover_left = 1, [], 0.0, args.hover
    dt = 1.0 / args.fps
    srt = []
    while True:
        # --- move
        if target < len(flown):
            to = flown[target] - pos
            dist = np.linalg.norm(to)
            if dist < max(8.0, args.speed * dt * 1.5):
                target += 1
                continue
            want = math.atan2(to[0], to[1])
            turn = float(np.clip(wrap(want - phi), -math.radians(args.turn_rate) * dt, math.radians(args.turn_rate) * dt))
            phi += turn
            pos = pos + args.speed * dt * np.array([math.sin(phi), math.cos(phi)])
        else:
            hover_left -= dt
            if hover_left < 0:
                break
        # --- render
        yaw = phi + math.radians(args.yaw_wobble) * math.sin(2 * math.pi * t / 17 + ph[0])
        lon, lat = gm.utm.to_lonlat(*pos)
        cx, cy = gm.lonlat_to_px(lon, lat)
        yaw_map = yaw - math.radians(gm.utm.convergence)  # grid -> true north (the map is north-up)
        f = fp * (1 + 0.05 * math.sin(2 * math.pi * t / 23 + ph[1]))
        p = args.tilt * np.array([math.sin(2 * math.pi * t / 11 + ph[2]), math.cos(2 * math.pi * t / 13 + ph[3])])
        P = C @ np.array([[1, 0, 0], [0, 1, 0], [p[0], p[1], 1.0]]) @ np.linalg.inv(C)
        Ht = crop_transform((cx, cy), yaw_map, f / gsd / W, (W, H)) @ P
        frame = cv2.warpPerspective(gm.img, Ht, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        if not args.clean:
            g = (frame.astype(np.float32) / 255) ** 0.9
            g = (g - 0.5) * 1.1 + 0.5 + 0.03 * math.sin(2 * math.pi * t / 19)
            g *= np.array([1.04, 1.0, 0.95], np.float32)
            g = cv2.GaussianBlur(g, (0, 0), 1.0)
            g += rng.normal(0, 0.012, g.shape).astype(np.float32)
            frame = (np.clip(g, 0, 1) * 255).astype(np.uint8)
        video.write(frame)
        i = len(rows)
        rows.append([i, f"{t:.3f}", f"{lat:.7f}", f"{lon:.7f}", f"{math.degrees(yaw_map) % 360:.2f}", f"{f:.1f}"])
        srt.append(f"{i + 1}\n{srt_time(t)} --> {srt_time(t + dt)}\n<font size=\"28\">FrameCnt: {i + 1}, "
                   f"DiffTime: {int(dt * 1000)}ms\n[iso: 100] [shutter: 1/1000.0] [fnum: 2.8] [ev: 0] "
                   f"[latitude: {lat:.6f}] [longitude: {lon:.6f}] [rel_alt: {args.altitude:.3f} abs_alt: 650.000] </font>\n")
        t += dt
        if t > 900:
            raise SystemExit("flight longer than 15 minutes: check the waypoints")
    video.release()
    # Browsers cannot play OpenCV's MPEG-4 Part 2; re-encode to H.264 when ffmpeg is installed.
    if shutil.which("ffmpeg"):
        raw, h264 = out / "flight.mp4", out / "flight_h264.mp4"
        ok = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-preset", "fast",
                             "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(h264)]).returncode == 0
        if ok and h264.exists():
            h264.replace(raw)

    with open(out / "truth.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "t", "lat", "lon", "heading_deg", "footprint_m"])
        w.writerows(rows)
    (out / "flight.SRT").write_text("\n".join(srt))

    a = rng.uniform(0, 2 * math.pi)
    s_lat = plan[0][0] + args.start_error * math.cos(a) / 111320
    s_lon = plan[0][1] + args.start_error * math.sin(a) / (111320 * math.cos(math.radians(plan[0][0])))
    points = [{"id": "start", "type": "start", "lat": s_lat, "lng": s_lon}]
    for j, (la, lo) in enumerate(plan[1:-1], 1):
        points.append({"id": f"cp{j}", "type": "checkpoint", "lat": la, "lng": lo})
    points.append({"id": "destination", "type": "destination", "lat": plan[-1][0], "lng": plan[-1][1]})
    (out / "route.json").write_text(json.dumps({"points": points, "altitude": args.altitude, "fov": args.fov,
                                                 "frames": len(rows), "seconds": round(t, 2)}, indent=2))
    print(f"wrote {out / 'flight.mp4'}: {len(rows)} frames, {t:.1f} s, footprint {fp:.0f} m")


if __name__ == "__main__":
    main()
