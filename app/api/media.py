"""Drone videos and GPS logs stored on the workstation."""
import json
from functools import lru_cache
from pathlib import Path

import cv2
from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, Response

from .. import db
from ..config import GPS_DIR, GPS_EXTENSIONS, MAX_GPS_BYTES, MAX_VIDEO_BYTES, VIDEO_EXTENSIONS, VIDEOS_DIR
from ..core import gpslog, video
from .common import fail, make_id, move, not_found, safe_filename, save_stream

router = APIRouter(prefix="/api", tags=["media"])

MEDIA_TYPES = {".mp4": "video/mp4", ".mov": "video/quicktime"}


def _users(field, item_id):
    return [s for s in db.list_all("simulations") if (s.get(field) or {}).get("id") == item_id]


def present_video(rec):
    rec = dict(rec)
    rec["usedBy"] = len(_users("video", rec["id"]))
    return rec


# ================================================================ videos
@router.get("/videos")
def list_videos():
    return [present_video(v) for v in db.list_all("videos")]


@router.post("/videos/upload", status_code=201)
async def upload_video(request: Request, filename: str):
    filename = safe_filename(filename)
    ext = Path(filename).suffix.lower()
    if ext not in VIDEO_EXTENSIONS:
        fail(422, "Choose an MP4 or MOV video.")
    tmp, size = await save_stream(request, MAX_VIDEO_BYTES, ext)
    try:
        meta = video.probe(tmp)
    except video.VideoError as exc:
        tmp.unlink(missing_ok=True)
        fail(422, str(exc))
    if not meta["durationSeconds"] or meta["durationSeconds"] < 1:
        tmp.unlink(missing_ok=True)
        fail(422, "The video is shorter than one second or its length cannot be read.")
    vid = make_id(Path(filename).stem)
    stored = f"{vid}{ext}"
    move(tmp, VIDEOS_DIR / stored)
    rec = dict(id=vid, fileName=filename, storedName=stored, sizeBytes=size, uploadedAt=db.now_iso(),
               url=f"/api/videos/{vid}/stream", poster=f"/api/videos/{vid}/frame.jpg?t=1", **meta)
    db.put("videos", vid, rec)
    return present_video(rec)


def get_video(video_id):
    rec = db.get("videos", video_id)
    if rec is None:
        not_found("Video")
    return rec


@router.get("/videos/{video_id}")
def read_video(video_id: str):
    return present_video(get_video(video_id))


@router.get("/videos/{video_id}/stream")
def stream_video(video_id: str):
    rec = get_video(video_id)
    path = VIDEOS_DIR / rec["storedName"]
    if not path.exists():
        not_found("Video file")
    return FileResponse(path, media_type=MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream"))


@lru_cache(maxsize=256)
def _frame_jpeg(path, t, width):
    img = video.grab_frame(path, t, width)
    if img is None:
        return None
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes() if ok else None


@router.get("/videos/{video_id}/frame.jpg")
def video_frame(video_id: str, t: float = 0.0, w: int = 640):
    rec = get_video(video_id)
    w = int(min(max(w, 64), 1920))
    t = round(max(0.0, min(float(t), float(rec.get("durationSeconds") or 0))), 1)
    data = _frame_jpeg(str(VIDEOS_DIR / rec["storedName"]), t, w)
    if data is None:
        not_found("Frame")
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


@router.delete("/videos/{video_id}", status_code=204)
def delete_video(video_id: str):
    rec = get_video(video_id)
    users = _users("video", video_id)
    if users:
        fail(409, f"This video is used by “{users[0]['name']}”. Delete that simulation first.")
    (VIDEOS_DIR / rec["storedName"]).unlink(missing_ok=True)
    db.delete("videos", video_id)
    return Response(status_code=204)


# ================================================================ GPS logs
def _decode(raw):
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8-sig", errors="replace")


@router.post("/gpslogs/upload", status_code=201)
async def upload_gps(request: Request, filename: str):
    filename = safe_filename(filename)
    ext = Path(filename).suffix.lower()
    if ext not in GPS_EXTENSIONS:
        fail(422, "Choose the .SRT file that the drone saved next to the video (or a CSV with t, lat, lon).")
    tmp, size = await save_stream(request, MAX_GPS_BYTES, ext)
    try:
        points = gpslog.parse(_decode(tmp.read_bytes()), ext)
    except gpslog.GpsLogError as exc:
        tmp.unlink(missing_ok=True)
        fail(422, str(exc))
    gid = make_id(Path(filename).stem)
    move(tmp, GPS_DIR / f"{gid}{ext}")
    (GPS_DIR / f"{gid}.json").write_text(json.dumps(points))
    rec = dict(id=gid, fileName=filename, sizeBytes=size, uploadedAt=db.now_iso(), **gpslog.describe(points))
    db.put("gpslogs", gid, rec)
    return rec


def get_gps(gps_id):
    rec = db.get("gpslogs", gps_id)
    if rec is None:
        not_found("GPS log")
    return rec


@router.get("/gpslogs")
def list_gps():
    return db.list_all("gpslogs")


@router.get("/gpslogs/{gps_id}")
def read_gps(gps_id: str):
    return get_gps(gps_id)


@router.get("/gpslogs/{gps_id}/track")
def gps_track(gps_id: str, max_points: int = 1500):
    get_gps(gps_id)
    points = json.loads((GPS_DIR / f"{gps_id}.json").read_text())
    step = max(1, -(-len(points) // max(10, max_points)))
    return {"path": [[p[1], p[2]] for p in points[::step]], "times": [p[0] for p in points[::step]]}


@router.delete("/gpslogs/{gps_id}", status_code=204)
def delete_gps(gps_id: str):
    rec = get_gps(gps_id)
    users = _users("gpsLog", gps_id)
    if users:
        fail(409, f"This GPS log is used by “{users[0]['name']}”. Delete that simulation first.")
    for p in GPS_DIR.glob(f"{rec['id']}.*"):
        p.unlink(missing_ok=True)
    db.delete("gpslogs", gps_id)
    return Response(status_code=204)
