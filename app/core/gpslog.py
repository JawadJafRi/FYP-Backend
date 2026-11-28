"""GPS logs (ground truth only — never used to navigate).

Reads DJI .SRT subtitle logs (all common firmware styles) and simple CSV files, and measures the
position error of an estimated track against the log.

SRT styles handled:
  [latitude: 33.721568] [longitude: 73.048925] [rel_alt: 120.0 ...]     (Mini / Air / Mavic 3)
  [latitude : 33.72] [longtitude : 73.05]                                (firmware typo)
  GPS(73.048925,33.721568,19) BAROMETER:120.2                           (Phantom 4 / Mavic Pro)
  GPS (73.048925, 33.721568, 19)                                        (older Mavic)
CSV: a header row with t|time|seconds and lat|latitude and lon|lng|longitude columns
(the FYP Test truth.csv works as is).
"""
import csv
import io
import math
import re

import numpy as np

TIME_RE = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->")
LAT_RE = re.compile(r"\[\s*latitude\s*:\s*(-?\d+(?:\.\d+)?)", re.I)
LON_RE = re.compile(r"\[\s*long?t?itude\s*:\s*(-?\d+(?:\.\d+)?)", re.I)
ALT_RE = re.compile(r"(?:rel_alt|altitude)\s*:\s*(-?\d+(?:\.\d+)?)", re.I)
GPS_RE = re.compile(r"GPS\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)", re.I)
BARO_RE = re.compile(r"(?:BAROMETER|\bH)\s*[:\s]\s*(-?\d+(?:\.\d+)?)", re.I)


class GpsLogError(ValueError):
    pass


def _valid(lat, lon):
    return -90 <= lat <= 90 and -180 <= lon <= 180 and not (lat == 0 and lon == 0)


def parse_srt(text):
    """[(t seconds, lat, lon, alt or None), ...] sorted by time."""
    points = []
    for block in re.split(r"\r?\n\s*\r?\n", text):
        m = TIME_RE.search(block)
        if not m:
            continue
        h, mi, s, ms = m.groups()
        t = int(h) * 3600 + int(mi) * 60 + int(s) + int(ms) / (10 ** len(ms))
        lat = lon = None
        a, b = LAT_RE.search(block), LON_RE.search(block)
        if a and b:
            lat, lon = float(a.group(1)), float(b.group(1))
        else:
            g = GPS_RE.search(block)
            if g:  # GPS(lon, lat, ...)
                lon, lat = float(g.group(1)), float(g.group(2))
        if lat is None or not _valid(lat, lon):
            continue
        alt_m = ALT_RE.search(block) or BARO_RE.search(block)
        points.append((t, lat, lon, float(alt_m.group(1)) if alt_m else None))
    points.sort(key=lambda p: p[0])
    return points


def parse_csv(text):
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        return []
    keys = {k.lower().strip(): k for k in rows[0].keys() if k}

    def col(*names):
        for n in names:
            if n in keys:
                return keys[n]
        return None

    kt, klat, klon = col("t", "time", "seconds", "time_s"), col("lat", "latitude"), col("lon", "lng", "longitude")
    kalt = col("alt", "altitude", "rel_alt")
    if not (kt and klat and klon):
        raise GpsLogError("The CSV needs columns for time (t), latitude (lat) and longitude (lon).")
    points = []
    for r in rows:
        try:
            t, lat, lon = float(r[kt]), float(r[klat]), float(r[klon])
        except (TypeError, ValueError):
            continue
        if _valid(lat, lon):
            alt = None
            if kalt:
                try:
                    alt = float(r[kalt])
                except (TypeError, ValueError):
                    alt = None
            points.append((t, lat, lon, alt))
    points.sort(key=lambda p: p[0])
    return points


def parse(text, ext):
    points = parse_csv(text) if ext == ".csv" else parse_srt(text)
    if len(points) < 2:
        raise GpsLogError("This file has no GPS samples." if ext != ".csv" else "The CSV has fewer than two valid GPS rows.")
    return points


def describe(points):
    t = np.array([p[0] for p in points])
    span = float(t[-1] - t[0])
    return {"points": len(points), "durationSeconds": round(span, 2),
            "rateHz": round(len(points) / span) if span > 0 else None,
            "start": {"lat": points[0][1], "lng": points[0][2]}}


class GpsTrack:
    """Linear interpolation of a GPS log in UTM metres."""

    def __init__(self, points, utm):
        self.t = np.array([p[0] for p in points], float)
        xy = [utm.to_xy(p[2], p[1]) for p in points]
        self.x = np.array([v[0] for v in xy])
        self.y = np.array([v[1] for v in xy])
        self.lat = np.array([p[1] for p in points])
        self.lon = np.array([p[2] for p in points])

    def at(self, t):
        """(x, y) at video time t, or None outside the log."""
        if t < self.t[0] - 0.5 or t > self.t[-1] + 0.5:
            return None
        return float(np.interp(t, self.t, self.x)), float(np.interp(t, self.t, self.y))

    def latlng_path(self, max_points=1500):
        step = max(1, math.ceil(len(self.t) / max_points))
        return [[round(float(a), 7), round(float(b), 7)] for a, b in zip(self.lat[::step], self.lon[::step])]
