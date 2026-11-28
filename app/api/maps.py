"""Offline maps: upload a GeoTIFF, download an area of satellite imagery, list, rename, delete,
previews and tiles (module M1 + the offline index of M2)."""
import json
import math
import shutil
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from .. import db, jobs
from ..config import (DOWNLOAD_RESOLUTIONS, MAP_EXTENSIONS, MAPS_DIR, MAX_AREA_KM2, MAX_MAP_BYTES, MIN_AREA_KM2,
                      TILE_SIZE, TILE_STRIDE)
from ..core import geo, mapprep
from .common import check_name, fail, make_id, move, not_found, safe_filename, save_stream, today

router = APIRouter(prefix="/api/maps", tags=["maps"])

STAGE_LABELS = {"queued": "Waiting to start", "downloading": "Downloading imagery", "reading": "Reading the GeoTIFF",
                "tiling": "Cutting tiles", "indexing": "Building search index"}


class LatLng(BaseModel):
    lat: float = Field(ge=-85, le=85)
    lng: float = Field(ge=-180, le=180)


class Box(BaseModel):
    north: float = Field(ge=-85, le=85)
    south: float = Field(ge=-85, le=85)
    west: float = Field(ge=-180, le=180)
    east: float = Field(ge=-180, le=180)


class DownloadIn(BaseModel):
    name: str
    resolution: float
    bounds: Optional[Box] = None
    polygon: Optional[List[LatLng]] = None


class RenameIn(BaseModel):
    name: str


# ------------------------------------------------------------------ helpers
def present(rec):
    rec = dict(rec)
    rec.pop("runId", None)
    if rec.get("status") == "preparing":
        job = jobs.maps_worker.get(rec["id"]) if jobs.maps_worker else None
        if job is not None:
            snap = job.snapshot()
            rec["progress"] = round(snap["progress"], 1)
            rec["stage"] = snap["stage"]
            if snap["stage"] == "queued":
                rec["queuePosition"] = jobs.maps_worker.queue_position(rec["id"])
        rec["stageLabel"] = STAGE_LABELS.get(rec.get("stage") or "queued", "Preparing")
        rec.setdefault("progress", 0)
    sims = [s for s in db.list_all("simulations") if s.get("mapId") == rec["id"]]
    rec["usedBy"] = len(sims)
    return rec


def get_map(map_id):
    rec = db.get("maps", map_id)
    if rec is None:
        not_found("Map")
    return rec


def ensure_unique(name, except_id=None):
    for m in db.list_all("maps"):
        if m["id"] != except_id and m["name"].strip().lower() == name.lower():
            fail(409, "A map with this name already exists.")


def box_area_km2(b):
    lat_c, lon_c = (b["north"] + b["south"]) / 2, (b["east"] + b["west"]) / 2
    utm = geo.Utm(lon_c, lat_c)
    x0, _ = utm.to_xy(b["west"], lat_c)
    x1, _ = utm.to_xy(b["east"], lat_c)
    _, y0 = utm.to_xy(lon_c, b["south"])
    _, y1 = utm.to_xy(lon_c, b["north"])
    return abs(x1 - x0) / 1000, abs(y1 - y0) / 1000


def estimate(box, resolution, polygon=None):
    """Numbers shown before a download: area, size, imagery tiles, map tiles."""
    wkm, hkm = box_area_km2(box)
    area = mapprep.polygon_area_km2([(p["lat"], p["lng"]) for p in polygon]) if polygon else wkm * hkm
    lat_c = (box["north"] + box["south"]) / 2
    z = geo.choose_zoom(resolution, lat_c)
    x0, y0, x1, y1 = geo.tile_range(box["west"], box["south"], box["east"], box["north"], z)
    W, H = max(1, round(wkm * 1000 / resolution)), max(1, round(hkm * 1000 / resolution))
    tiles = len(mapprep.tile_positions(W)) * len(mapprep.tile_positions(H))
    return {"areaKm2": round(area, 4), "widthKm": round(wkm, 3), "heightKm": round(hkm, 3), "zoom": z,
            "imageryResolution": round(geo.ground_res(z, lat_c), 3), "imageryTiles": (x1 - x0 + 1) * (y1 - y0 + 1),
            "mapTiles": tiles, "widthPx": W, "heightPx": H, "sizeMb": round(W * H * 3 * 0.09 / 1e6, 1)}


def _validate_area(body: DownloadIn):
    if body.resolution not in DOWNLOAD_RESOLUTIONS:
        fail(422, "Choose a resolution of 0.3, 0.5 or 1 m/px.")
    polygon = [p.model_dump() for p in body.polygon] if body.polygon else None
    if polygon is not None:
        if len(polygon) < 3:
            fail(422, "A polygon needs at least 3 points.")
        box = {"north": max(p["lat"] for p in polygon), "south": min(p["lat"] for p in polygon),
               "west": min(p["lng"] for p in polygon), "east": max(p["lng"] for p in polygon)}
    elif body.bounds is not None:
        box = body.bounds.model_dump()
    else:
        fail(422, "Select an area (bounds or polygon).")
    if not (box["north"] > box["south"] and box["east"] > box["west"]):
        fail(422, "The selected area is empty.")
    est = estimate(box, body.resolution, polygon)
    if est["areaKm2"] < MIN_AREA_KM2:
        fail(422, f"The area is too small (minimum {MIN_AREA_KM2} km²).")
    if est["areaKm2"] > MAX_AREA_KM2:
        fail(422, f"The area is too large (maximum {MAX_AREA_KM2:g} km²). Split it into smaller maps.")
    return box, polygon, est


def _queue(rec):
    run_id = jobs.new_run_id()
    rec.update(status="preparing", progress=0, stage="queued", runId=run_id, note=None)
    db.put("maps", rec["id"], rec)
    jobs.maps_worker.submit(rec["id"], run_id)
    return present(db.get("maps", rec["id"]))


# ------------------------------------------------------------------ list / read
@router.get("")
def list_maps():
    return [present(m) for m in db.list_all("maps")]


@router.get("/{map_id}")
def read_map(map_id: str):
    return present(get_map(map_id))


# ------------------------------------------------------------------ create
async def _receive_geotiff(request, filename):
    filename = safe_filename(filename)
    if Path(filename).suffix.lower() not in MAP_EXTENSIONS:
        fail(422, "Choose a GeoTIFF file (.tif or .tiff).")
    tmp, size = await save_stream(request, MAX_MAP_BYTES, ".tif")
    try:
        info = mapprep.inspect_upload(tmp)
    except mapprep.MapError as exc:
        tmp.unlink(missing_ok=True)
        fail(422, str(exc))
    return filename, tmp, size, info


@router.post("/upload", status_code=201)
async def upload_map(request: Request, filename: str, name: str):
    name = check_name(name, "Map name")
    ensure_unique(name)
    filename, tmp, size, info = await _receive_geotiff(request, filename)
    map_id = make_id(name)
    move(tmp, MAPS_DIR / map_id / "source.tif")
    rec = dict(id=map_id, name=name, source="Uploaded GeoTIFF", fileName=filename, sizeBytes=size, imported=today(),
               createdAt=db.now_iso(), projection=info["projection"], area=round(info["areaKm2"], 3),
               resolution=round(info["resolution"], 3), geo=info["geo"], bounds=mapprep.bounds_text(info["geo"]),
               width=info["width"], height=info["height"], image=None, thumb=None, tiles=None,
               request={"kind": "upload"})
    return _queue(rec)


@router.post("/{map_id}/upload")
async def upload_again(map_id: str, request: Request, filename: str):
    rec = get_map(map_id)
    if rec["status"] != "failed":
        fail(409, "Only a map whose preparation failed can be uploaded again.")
    filename, tmp, size, info = await _receive_geotiff(request, filename)
    for name in ("map.tif", "preview.jpg", "thumb.jpg"):
        (MAPS_DIR / map_id / name).unlink(missing_ok=True)
    shutil.rmtree(MAPS_DIR / map_id / "tiles", ignore_errors=True)
    shutil.rmtree(MAPS_DIR / map_id / "index", ignore_errors=True)
    move(tmp, MAPS_DIR / map_id / "source.tif")
    rec.update(source="Uploaded GeoTIFF", fileName=filename, sizeBytes=size, imported=today(),
               projection=info["projection"], area=round(info["areaKm2"], 3), resolution=round(info["resolution"], 3),
               geo=info["geo"], bounds=mapprep.bounds_text(info["geo"]), width=info["width"], height=info["height"],
               image=None, thumb=None, tiles=None, tileGrid=None, index=None, hasPreview=False,
               request={"kind": "upload"})
    return _queue(rec)


@router.post("/estimate")
def estimate_area(body: DownloadIn):
    if body.resolution not in DOWNLOAD_RESOLUTIONS:
        fail(422, "Choose a resolution of 0.3, 0.5 or 1 m/px.")
    polygon = [p.model_dump() for p in body.polygon] if body.polygon else None
    if polygon and len(polygon) >= 3:
        box = {"north": max(p["lat"] for p in polygon), "south": min(p["lat"] for p in polygon),
               "west": min(p["lng"] for p in polygon), "east": max(p["lng"] for p in polygon)}
    elif body.bounds is not None:
        box = body.bounds.model_dump()
    else:
        fail(422, "Select an area (bounds or polygon).")
    if not (box["north"] > box["south"] and box["east"] > box["west"]):
        fail(422, "The selected area is empty.")
    return estimate(box, body.resolution, polygon)


@router.post("/download", status_code=201)
def download_map(body: DownloadIn):
    name = check_name(body.name, "Map name")
    ensure_unique(name)
    box, polygon, est = _validate_area(body)
    map_id = make_id(name)
    rec = dict(id=map_id, name=name, source="Selected on map", fileName=f"{map_id}.tif", imported=today(),
               createdAt=db.now_iso(), projection="Web Mercator · EPSG:3857", area=est["areaKm2"],
               resolution=body.resolution, geo=box, bounds=mapprep.bounds_text(box), polygon=polygon,
               polygonArea=est["areaKm2"] if polygon else None, image=None, thumb=None, tiles=None,
               estimate=est, request={"kind": "download", "bounds": box, "resolution": body.resolution})
    return _queue(rec)


@router.post("/{map_id}/retry")
def retry_map(map_id: str):
    rec = get_map(map_id)
    if rec["status"] != "failed":
        fail(409, "Only a map whose preparation failed can be retried.")
    kind = (rec.get("request") or {}).get("kind")
    if kind == "upload" and not (MAPS_DIR / map_id / "source.tif").exists():
        fail(409, "The original file is no longer on the workstation. Upload the GeoTIFF again.")
    if kind not in ("upload", "download"):
        fail(409, "This map cannot be prepared again. Upload the GeoTIFF again.")
    return _queue(rec)


# ------------------------------------------------------------------ change
@router.patch("/{map_id}")
def rename_map(map_id: str, body: RenameIn):
    get_map(map_id)
    name = check_name(body.name, "Map name")
    ensure_unique(name, map_id)
    return present(db.update("maps", map_id, name=name))


@router.delete("/{map_id}", status_code=204)
def delete_map(map_id: str):
    rec = get_map(map_id)
    busy = [s["name"] for s in db.list_all("simulations") if s.get("mapId") == map_id and s.get("status") == "processing"]
    if busy:
        fail(409, f"“{busy[0]}” is processing on this map. Cancel it first.")
    if jobs.maps_worker:
        jobs.maps_worker.cancel(map_id)
    db.delete("maps", map_id)
    shutil.rmtree(MAPS_DIR / map_id, ignore_errors=True)
    return Response(status_code=204)


# ------------------------------------------------------------------ files
def _file(map_id, name, media_type="image/jpeg", download_name=None):
    get_map(map_id)
    path = MAPS_DIR / map_id / name
    if not path.exists():
        not_found("File")
    headers = {"Cache-Control": "public, max-age=31536000, immutable"} if media_type.startswith("image") else None
    return FileResponse(path, media_type=media_type, filename=download_name, headers=headers)


@router.get("/{map_id}/preview.jpg")
def preview(map_id: str):
    return _file(map_id, "preview.jpg")


@router.get("/{map_id}/thumb.jpg")
def thumb(map_id: str):
    return _file(map_id, "thumb.jpg")


@router.get("/{map_id}/file")
def map_file(map_id: str):
    rec = get_map(map_id)
    name = Path(rec.get("fileName") or f"{map_id}.tif").stem + "_epsg3857.tif"
    return _file(map_id, "map.tif", "image/tiff", name)


@router.get("/{map_id}/tiles")
def tiles(map_id: str):
    get_map(map_id)
    meta = mapprep.load_tiles(MAPS_DIR / map_id)
    if meta is None:
        not_found("Tiles")
    meta = dict(meta)
    meta["tiles"] = [{k: t[k] for k in ("row", "col", "x", "y", "w", "h", "lat", "lng", "geotransform")}
                     for t in meta["tiles"]]
    return meta


@router.get("/{map_id}/tiles/{row}/{col}.jpg")
def tile_image(map_id: str, row: int, col: int):
    return _file(map_id, f"tiles/r{row:03d}_c{col:03d}.jpg")
