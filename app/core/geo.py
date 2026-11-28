"""Geodesy and georeferenced imagery (module M1 helpers).

* Web-Mercator (EPSG:3857) maths: every stored map is normalised to EPSG:3857, north-up,
  so the front-end can place lat/lon on the preview image exactly.
* UTM helpers: distances, bearings and the Kalman filter work in UTM metres.
* Esri World Imagery tile download (cached on disk) for "select area on map".
* GeoMap: a map held in memory with an image pyramid, pixel <-> lat/lon <-> UTM conversion
  and rotated/scaled crops (adapted from the FYP Test feasibility code).
"""
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rasterio
import requests
from pyproj import Transformer
from rasterio.transform import from_origin

from ..config import ESRI_TILE_URL, TILE_CACHE, USER_AGENT

ORIGIN = 20037508.342789244  # half the Web-Mercator world width, metres
MAX_LAT = 85.05112878


# ---------------------------------------------------------------- Web Mercator
def merc_from_lonlat(lon, lat):
    lat = float(np.clip(lat, -MAX_LAT, MAX_LAT))
    x = lon * ORIGIN / 180.0
    y = math.log(math.tan((90 + lat) * math.pi / 360.0)) * ORIGIN / math.pi
    return x, y


def lonlat_from_merc(x, y):
    lon = x / ORIGIN * 180.0
    lat = math.degrees(2 * math.atan(math.exp(y / ORIGIN * math.pi)) - math.pi / 2)
    return lon, lat


def tile_res(z):
    """Web-Mercator metres per pixel at zoom z (256 px tiles)."""
    return 2 * ORIGIN / (256 * 2 ** z)


def ground_res(z, lat):
    """True ground metres per pixel of an Esri tile at zoom z and latitude lat."""
    return tile_res(z) * math.cos(math.radians(lat))


def choose_zoom(resolution_m, lat, min_zoom=12, max_zoom=19):
    """Coarsest zoom whose ground resolution is at least as fine as the requested one."""
    for z in range(min_zoom, max_zoom + 1):
        if ground_res(z, lat) <= resolution_m * 1.05:
            return z
    return max_zoom


def tile_range(west, south, east, north, z):
    """Inclusive tile index range (x0, y0, x1, y1) covering a lat/lon box."""
    span = 2 * ORIGIN / 2 ** z
    mx0, my0 = merc_from_lonlat(west, north)
    mx1, my1 = merc_from_lonlat(east, south)
    x0 = int((mx0 + ORIGIN) // span)
    x1 = int((mx1 + ORIGIN) // span)
    y0 = int((ORIGIN - my0) // span)
    y1 = int((ORIGIN - my1) // span)
    n = 2 ** z - 1
    return max(0, x0), max(0, y0), min(n, x1), min(n, y1)


# ---------------------------------------------------------------- UTM
def utm_epsg(lon, lat):
    return (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1


class Utm:
    """lat/lon <-> UTM metres for one zone, plus the grid convergence near a point."""

    def __init__(self, lon, lat):
        self.epsg = utm_epsg(lon, lat)
        self._fwd = Transformer.from_crs(4326, self.epsg, always_xy=True)
        self._inv = Transformer.from_crs(self.epsg, 4326, always_xy=True)
        # Grid bearing of true north (degrees): bearing_grid = bearing_true + convergence
        x0, y0 = self._fwd.transform(lon, lat)
        x1, y1 = self._fwd.transform(lon, lat + 0.001)
        self.convergence = math.degrees(math.atan2(x1 - x0, y1 - y0))

    def to_xy(self, lon, lat):
        return self._fwd.transform(lon, lat)

    def to_lonlat(self, x, y):
        return self._inv.transform(x, y)


def bearing_deg(ax, ay, bx, by):
    """Grid bearing from a to b in degrees clockwise from north (0..360)."""
    return math.degrees(math.atan2(bx - ax, by - ay)) % 360


def wrap180(angle):
    return (angle + 180.0) % 360.0 - 180.0


def utm_zone_label(epsg):
    if 32601 <= epsg <= 32660:
        return f"UTM zone {epsg - 32600}N · EPSG:{epsg}"
    if 32701 <= epsg <= 32760:
        return f"UTM zone {epsg - 32700}S · EPSG:{epsg}"
    return f"EPSG:{epsg}"


# ---------------------------------------------------------------- Esri tiles
_local = threading.local()


def _session():
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
        _local.session.headers["User-Agent"] = USER_AGENT
    return _local.session


def tile_cache_path(z, x, y):
    return TILE_CACHE / "esri" / str(z) / str(x) / f"{y}.jpg"


def fetch_tile(z, x, y, retries=3, timeout=20):
    """JPEG bytes of one Esri World Imagery tile (from the disk cache when possible), or None."""
    path = tile_cache_path(z, x, y)
    if path.exists() and path.stat().st_size > 0:
        return path.read_bytes()
    url = ESRI_TILE_URL.format(z=z, x=x, y=y)
    for attempt in range(retries):
        try:
            r = _session().get(url, timeout=timeout)
            if r.status_code == 200 and r.content and r.headers.get("content-type", "").startswith("image"):
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".part")
                tmp.write_bytes(r.content)
                tmp.replace(path)
                return r.content
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(1.0 * (attempt + 1))
    return None


def download_area(west, south, east, north, z, progress=None, cancelled=None, workers=6):
    """Download and stitch the tiles covering a box.

    Returns (bgr mosaic, mosaic origin x, mosaic origin y in EPSG:3857 metres, missing, total).
    """
    x0, y0, x1, y1 = tile_range(west, south, east, north, z)
    nx, ny = x1 - x0 + 1, y1 - y0 + 1
    mosaic = np.zeros((ny * 256, nx * 256, 3), np.uint8)
    jobs = [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
    missing, done = 0, 0

    def job(xy):
        if cancelled and cancelled():
            return xy, None
        return xy, fetch_tile(z, *xy)

    with ThreadPoolExecutor(workers) as pool:
        for (x, y), data in pool.map(job, jobs):
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
            if img is None or img.shape[:2] != (256, 256):
                missing += 1
            else:
                mosaic[(y - y0) * 256:(y - y0 + 1) * 256, (x - x0) * 256:(x - x0 + 1) * 256] = img
            done += 1
            if progress:
                progress(done, len(jobs))
            if cancelled and cancelled():
                raise InterruptedError("cancelled")
    span = 2 * ORIGIN / 2 ** z
    return mosaic, -ORIGIN + x0 * span, ORIGIN - y0 * span, missing, len(jobs)


def resample_box(mosaic, mosaic_x0, mosaic_y0, z, west, south, east, north, resolution_m):
    """Cut the exact lat/lon box out of a tile mosaic at `resolution_m` ground metres per pixel.

    Returns (bgr image, rasterio transform in EPSG:3857).
    """
    lat_c = (north + south) / 2
    p = resolution_m / math.cos(math.radians(lat_c))  # Web-Mercator metres per output pixel
    mx_w, my_n = merc_from_lonlat(west, north)
    mx_e, my_s = merc_from_lonlat(east, south)
    W = max(1, round((mx_e - mx_w) / p))
    H = max(1, round((my_n - my_s) / p))
    tr = tile_res(z)
    a = p / tr  # mosaic px per output px
    src = mosaic
    if a > 1.15:  # anti-alias before shrinking
        sigma = 0.5 * math.sqrt(a * a - 1)
        src = cv2.GaussianBlur(mosaic, (0, 0), sigma)
    M = np.array([[a, 0, (mx_w - mosaic_x0) / tr + 0.5 * a - 0.5],
                  [0, a, (mosaic_y0 - my_n) / tr + 0.5 * a - 0.5]], np.float64)
    out = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_CONSTANT)
    return out, from_origin(mx_w, my_n, p, p)


# ---------------------------------------------------------------- GeoTIFF I/O
def write_geotiff(path, bgr, transform, crs="EPSG:3857"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    tmp = path.with_suffix(".part.tif")
    with rasterio.open(tmp, "w", driver="GTiff", height=rgb.shape[0], width=rgb.shape[1], count=3,
                       dtype="uint8", crs=crs, transform=transform, compress="deflate",
                       tiled=True, photometric="RGB", BIGTIFF="IF_SAFER") as ds:
        ds.write(rgb.transpose(2, 0, 1))
    tmp.replace(path)


def image_geo_bounds(transform, width, height):
    """lat/lon of the outer edges of an EPSG:3857 north-up image."""
    west, north = lonlat_from_merc(*(transform @ (0, 0)))
    east, south = lonlat_from_merc(*(transform @ (width, height)))
    return {"north": north, "south": south, "west": west, "east": east}


class GeoMap:
    """A north-up georeferenced image held in memory, with an image pyramid for clean downsampling."""

    def __init__(self, path, levels=4):
        with rasterio.open(path) as ds:
            if ds.transform.b != 0 or ds.transform.d != 0:
                raise ValueError("map must be north-up (no rotation in its geotransform)")
            self.img = cv2.cvtColor(ds.read([1, 2, 3]).transpose(1, 2, 0), cv2.COLOR_RGB2BGR)
            self.transform, self.crs = ds.transform, ds.crs
        self.h, self.w = self.img.shape[:2]
        self._to_map = Transformer.from_crs(4326, self.crs, always_xy=True)
        self._to_ll = Transformer.from_crs(self.crs, 4326, always_xy=True)
        lon, lat = self.px_to_lonlat(self.w / 2, self.h / 2)
        self.utm = Utm(float(lon), float(lat))
        a = np.array(self.px_to_utm(self.w / 2, self.h / 2))
        b = np.array(self.px_to_utm(self.w / 2 + 100, self.h / 2))
        self.gsd = float(np.linalg.norm(b - a) / 100)  # ground metres per map pixel
        self.pyramid = [self.img]
        for _ in range(levels - 1):
            self.pyramid.append(cv2.resize(self.pyramid[-1], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))

    # -- coordinates (pixel centres: integer pixel x covers [x - 0.5, x + 0.5]) --
    def lonlat_to_px(self, lon, lat):
        mx, my = self._to_map.transform(lon, lat)
        col, row = ~self.transform @ (mx, my)
        return col - 0.5, row - 0.5

    def px_to_lonlat(self, x, y):
        mx, my = self.transform @ (np.asarray(x) + 0.5, np.asarray(y) + 0.5)
        return self._to_ll.transform(mx, my)

    def px_to_utm(self, x, y):
        lon, lat = self.px_to_lonlat(x, y)
        return self.utm.to_xy(lon, lat)

    def utm_to_px(self, ux, uy):
        lon, lat = self.utm.to_lonlat(ux, uy)
        return self.lonlat_to_px(lon, lat)

    def contains_px(self, x, y, margin=0):
        return margin <= x < self.w - margin and margin <= y < self.h - margin

    def crop(self, T, size):
        """Sample a (w, h) view whose pixels map to map pixels through the 3x3 affine T.

        Returns (bgr, mask); mask is None when the view lies fully inside the map.
        """
        w, h = size
        s = math.hypot(T[0, 0], T[1, 0])  # map px per view px
        lvl = int(np.clip(math.floor(math.log2(max(s, 1e-6))), 0, len(self.pyramid) - 1))
        f = 2 ** lvl
        D_inv = np.array([[1 / f, 0, -(f - 1) / (2 * f)], [0, 1 / f, -(f - 1) / (2 * f)], [0, 0, 1]])
        M = (D_inv @ T)[:2]
        src = self.pyramid[lvl]
        view = cv2.warpAffine(src, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        corners = (T @ np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], float).T)[:2]
        inside = corners[0].min() >= 0 and corners[1].min() >= 0 and \
            corners[0].max() <= self.w - 1 and corners[1].max() <= self.h - 1
        if inside:
            return view, None
        mask = cv2.warpAffine(np.full(src.shape[:2], 255, np.uint8), M, (w, h),
                              flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        return view, mask
