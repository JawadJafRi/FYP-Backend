"""M1 — Offline map preparation (and the offline half of M2).

  inspect_upload()  quick check of an uploaded GeoTIFF (georeference, size, projection)
  normalize()       convert any georeferenced raster to an RGB, north-up EPSG:3857 GeoTIFF
  download_map()    build that GeoTIFF from Esri World Imagery for a selected box
  make_previews()   preview.jpg / thumb.jpg for the front-end + their lat/lon bounds
  cut_tiles()       512 x 512 px tiles with 50 % overlap, each with its geotransform
  build_index()     one DINOv2 + GeM descriptor per tile -> descriptors.npy + index.faiss
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.enums import ColorInterp, Resampling
from rasterio.warp import calculate_default_transform, reproject, transform_bounds

from ..config import MAX_MAP_PIXELS, PREVIEW_MAX_SIDE, THUMB_MAX_SIDE, TILE_SIZE, TILE_STRIDE
from . import geo, retrieval


class MapError(ValueError):
    pass


def projection_label(crs):
    if crs is None:
        return "Unknown projection"
    epsg = crs.to_epsg()
    if epsg is None:
        return crs.to_string()[:60]
    if epsg == 3857:
        return "Web Mercator · EPSG:3857"
    if epsg == 4326:
        return "WGS 84 (lat/lon) · EPSG:4326"
    return geo.utm_zone_label(epsg)


def inspect_upload(path):
    """Validate an uploaded file. Returns facts about it or raises MapError with a readable reason."""
    try:
        ds = rasterio.open(path)
    except Exception as exc:
        raise MapError("This file is not a TIFF image that can be read.") from exc
    with ds:
        if ds.crs is None or ds.transform.is_identity:
            raise MapError("No georeference in file. Export the map as a georeferenced GeoTIFF.")
        if ds.width * ds.height > MAX_MAP_PIXELS:
            raise MapError(f"The map is too large ({ds.width} × {ds.height} px). Split it into maps of at most "
                           f"{MAX_MAP_PIXELS // 1_000_000} megapixels.")
        if ds.width < 256 or ds.height < 256:
            raise MapError("The map is too small (at least 256 × 256 px is needed).")
        try:
            west, south, east, north = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds)
        except Exception as exc:
            raise MapError("The map's projection could not be converted to latitude/longitude.") from exc
        if not (-85 < south < north < 85 and -180 <= west < east <= 180):
            raise MapError("The map's coordinates are outside the supported range.")
        lat_c, lon_c = (north + south) / 2, (east + west) / 2
        utm = geo.Utm(lon_c, lat_c)
        x0, y0 = utm.to_xy(west, lat_c)
        x1, y1 = utm.to_xy(east, lat_c)
        width_m = math.hypot(x1 - x0, y1 - y0)
        res = width_m / ds.width
        return {
            "width": ds.width, "height": ds.height, "bands": ds.count, "dtype": ds.dtypes[0],
            "projection": projection_label(ds.crs), "resolution": res,
            "areaKm2": width_m * res * ds.height / 1e6,
            "geo": {"north": north, "south": south, "west": west, "east": east},
        }


def _stretch(band, valid):
    v = band[valid] if valid is not None and valid.any() else band.reshape(-1)
    lo, hi = np.percentile(v, (1, 99)) if v.size else (0, 1)
    if hi <= lo:
        hi = lo + 1
    return np.clip((band.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)


def _read_rgb(ds):
    """RGB uint8 array (3, H, W) and a validity mask (H, W) from any common GeoTIFF layout."""
    arr = ds.read()
    ci = ds.colorinterp
    valid = None
    if ds.nodata is not None:
        valid = ~np.all(arr == ds.nodata, axis=0)
    if ci and ci[0] == ColorInterp.palette:
        cmap = ds.colormap(1)
        lut = np.zeros((256, 3), np.uint8)
        for k, rgba in cmap.items():
            if 0 <= k < 256:
                lut[k] = rgba[:3]
        rgb = lut[np.clip(arr[0], 0, 255).astype(np.uint8)].transpose(2, 0, 1)
        return rgb, valid
    alpha = None
    if arr.shape[0] >= 4 and ColorInterp.alpha in ci:
        alpha = arr[list(ci).index(ColorInterp.alpha)]
    elif arr.shape[0] == 2:
        alpha = arr[1]
    if alpha is not None:
        valid = (alpha > 0) if valid is None else (valid & (alpha > 0))
    bands = arr[:3] if arr.shape[0] >= 3 else np.repeat(arr[:1], 3, axis=0)
    if bands.dtype != np.uint8:
        bands = np.stack([_stretch(b, valid) for b in bands])
    if valid is not None:
        bands = bands * valid[None].astype(np.uint8)
    return bands, valid


def normalize(src_path, dst_path):
    """Write an RGB uint8, north-up EPSG:3857 GeoTIFF. Returns (width, height)."""
    with rasterio.open(src_path) as ds:
        rgb, _ = _read_rgb(ds)
        rotated = ds.transform.b != 0 or ds.transform.d != 0
        if ds.crs.to_epsg() == 3857 and not rotated:
            bgr = cv2.cvtColor(rgb.transpose(1, 2, 0), cv2.COLOR_RGB2BGR)
            geo.write_geotiff(dst_path, bgr, ds.transform)
            return bgr.shape[1], bgr.shape[0]
        dst_transform, W, H = calculate_default_transform(ds.crs, "EPSG:3857", ds.width, ds.height, *ds.bounds)
        if W * H > MAX_MAP_PIXELS:
            raise MapError("The map is too large after conversion to Web Mercator.")
        out = np.zeros((3, H, W), np.uint8)
        for b in range(3):
            reproject(source=rgb[b], destination=out[b], src_transform=ds.transform, src_crs=ds.crs,
                      dst_transform=dst_transform, dst_crs="EPSG:3857", resampling=Resampling.bilinear,
                      src_nodata=0, dst_nodata=0)
    bgr = cv2.cvtColor(out.transpose(1, 2, 0), cv2.COLOR_RGB2BGR)
    geo.write_geotiff(dst_path, bgr, dst_transform)
    return W, H


def download_map(dst_path, west, south, east, north, resolution, progress=None, cancelled=None):
    """Download Esri World Imagery for a box and save it as an EPSG:3857 GeoTIFF at `resolution` m/px.

    Returns dict(zoom, tiles, missing, width, height).
    """
    lat_c = (north + south) / 2
    z = geo.choose_zoom(resolution, lat_c)
    mosaic, mx0, my0, missing, total = geo.download_area(
        west, south, east, north, z, progress=progress, cancelled=cancelled)
    if total == 0 or missing == total:
        raise MapError("No imagery could be downloaded. Check the internet connection and try again.")
    from ..config import MAX_DOWNLOAD_MISSING
    if missing / total > MAX_DOWNLOAD_MISSING:
        raise MapError(f"{missing} of {total} imagery tiles could not be downloaded. "
                       "Check the internet connection and try again.")
    img, transform = geo.resample_box(mosaic, mx0, my0, z, west, south, east, north, resolution)
    geo.write_geotiff(dst_path, img, transform)
    return {"zoom": z, "imageryTiles": total, "missing": missing, "width": img.shape[1], "height": img.shape[0]}


def make_previews(gmap, out_dir):
    """preview.jpg (long side <= 2048 px) and thumb.jpg of the whole map, same extent as the map."""
    out_dir = Path(out_dir)
    k = min(1.0, PREVIEW_MAX_SIDE / max(gmap.w, gmap.h))
    pw, ph = max(1, round(gmap.w * k)), max(1, round(gmap.h * k))
    preview = cv2.resize(gmap.img, (pw, ph), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_dir / "preview.jpg"), preview, [cv2.IMWRITE_JPEG_QUALITY, 85])
    kt = min(1.0, THUMB_MAX_SIDE / max(pw, ph))
    thumb = cv2.resize(preview, (max(1, round(pw * kt)), max(1, round(ph * kt))), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_dir / "thumb.jpg"), thumb, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return {"previewWidth": pw, "previewHeight": ph, "geo": geo.image_geo_bounds(gmap.transform, gmap.w, gmap.h)}


def tile_positions(size):
    """Start offsets of 512 px tiles with 256 px stride that cover `size` pixels completely."""
    if size <= TILE_SIZE:
        return [0]
    pos = list(range(0, size - TILE_SIZE + 1, TILE_STRIDE))
    if pos[-1] + TILE_SIZE < size:
        pos.append(size - TILE_SIZE)
    return pos


def cut_tiles(gmap, tiles_dir, progress=None, cancelled=None):
    """Save every tile as JPEG and return the tile list (also written to tiles.json)."""
    tiles_dir = Path(tiles_dir)
    tiles_dir.mkdir(parents=True, exist_ok=True)
    xs, ys = tile_positions(gmap.w), tile_positions(gmap.h)
    tiles, total = [], len(xs) * len(ys)
    for r, y in enumerate(ys):
        for c, x in enumerate(xs):
            if cancelled and cancelled():
                raise InterruptedError("cancelled")
            w, h = min(TILE_SIZE, gmap.w - x), min(TILE_SIZE, gmap.h - y)
            cv2.imwrite(str(tiles_dir / f"r{r:03d}_c{c:03d}.jpg"), gmap.img[y:y + h, x:x + w],
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
            cx, cy = x + w / 2 - 0.5, y + h / 2 - 0.5
            lon, lat = gmap.px_to_lonlat(cx, cy)
            t = gmap.transform @ rasterio.Affine.translation(x, y)
            tiles.append({"row": r, "col": c, "x": x, "y": y, "w": w, "h": h, "cx": cx, "cy": cy,
                          "lat": round(float(lat), 7), "lng": round(float(lon), 7),
                          "geotransform": [t.a, t.b, t.c, t.d, t.e, t.f]})
            if progress:
                progress(len(tiles) / total)
    meta = {"tileSize": TILE_SIZE, "stride": TILE_STRIDE, "rows": len(ys), "cols": len(xs),
            "xs": xs, "ys": ys, "mapWidth": gmap.w, "mapHeight": gmap.h, "crs": "EPSG:3857", "tiles": tiles}
    (tiles_dir / "tiles.json").write_text(json.dumps(meta))
    return meta


def build_index(gmap, tiles_meta, index_dir, progress=None, cancelled=None, batch=16):
    """DINOv2 + GeM descriptor of every tile. Returns index facts (raises RuntimeError without DINOv2)."""
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    retrieval.load_model()
    tiles = tiles_meta["tiles"]
    out = []
    for i in range(0, len(tiles), batch):
        if cancelled and cancelled():
            raise InterruptedError("cancelled")
        imgs = [gmap.img[t["y"]:t["y"] + t["h"], t["x"]:t["x"] + t["w"]] for t in tiles[i:i + batch]]
        out.append(retrieval.describe(imgs))
        if progress:
            progress(min(1.0, (i + batch) / len(tiles)))
    d = np.concatenate(out) if out else np.zeros((0, 384), np.float32)
    np.save(index_dir / "descriptors.npy", d)
    backend = "numpy"
    if retrieval.HAVE_FAISS and len(d):
        import faiss
        idx = faiss.IndexFlatIP(d.shape[1])
        idx.add(d)
        faiss.write_index(idx, str(index_dir / "index.faiss"))
        backend = "faiss"
    return {"model": retrieval.MODEL_LABEL, "vectors": int(len(d)), "dim": int(d.shape[1]) if len(d) else 0,
            "backend": backend}


def load_tiles(map_dir):
    p = Path(map_dir) / "tiles" / "tiles.json"
    return json.loads(p.read_text()) if p.exists() else None


def load_index(map_dir, tiles_meta):
    """TileIndex of a prepared map, or None when no descriptors were built."""
    p = Path(map_dir) / "index" / "descriptors.npy"
    if not p.exists() or tiles_meta is None:
        return None
    d = np.load(p)
    if len(d) != len(tiles_meta["tiles"]):
        return None
    centers = [[t["cx"], t["cy"]] for t in tiles_meta["tiles"]]
    return retrieval.TileIndex(d, centers)


def ground_area_km2(gmap):
    return gmap.w * gmap.h * gmap.gsd ** 2 / 1e6


def polygon_area_km2(points_latlng):
    """Area of a lat/lon polygon in km² (computed in UTM)."""
    from shapely.geometry import Polygon
    lat_c = sum(p[0] for p in points_latlng) / len(points_latlng)
    lon_c = sum(p[1] for p in points_latlng) / len(points_latlng)
    utm = geo.Utm(lon_c, lat_c)
    return Polygon([utm.to_xy(lon, lat) for lat, lon in points_latlng]).area / 1e6


def bounds_text(g):
    return f"{g['north']:.4f}, {g['west']:.4f} → {g['south']:.4f}, {g['east']:.4f}"
