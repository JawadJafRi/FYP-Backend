"""Settings, health, the satellite basemap (tile proxy with disk cache) and place search."""
import threading
import time

import requests
from fastapi import APIRouter
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

from .. import db, jobs, settings_store
from ..config import IMAGERY_CREDIT, NOMINATIM_URL, STORAGE, USER_AGENT, VERSION
from ..core import geo, retrieval
from ..core.models import device_info
from .common import fail

router = APIRouter(prefix="/api", tags=["system"])


# ================================================================ settings
@router.get("/settings")
def get_settings():
    return settings_store.load()


@router.get("/settings/defaults")
def get_default_settings():
    return dict(settings_store.DEFAULTS)


class SettingsIn(BaseModel):
    model_config = {"extra": "allow"}


@router.put("/settings")
def put_settings(body: SettingsIn):
    values, errors = settings_store.save(body.model_dump())
    if errors:
        return JSONResponse(status_code=422, content={"detail": {"message": "Some values are not valid.", "errors": errors}})
    return values


# ================================================================ health
@router.get("/health")
def health():
    w = jobs.sims_worker
    m = jobs.maps_worker
    return dict(
        status="ok", version=VERSION, storage=str(STORAGE), **device_info(),
        retrievalModel=retrieval.MODEL_LABEL, retrievalLoaded=retrieval._model is not None,
        faiss=retrieval.HAVE_FAISS,
        jobs=dict(simulation=w.current.id if w and w.current else None, simulationsQueued=w.q.qsize() if w else 0,
                  map=m.current.id if m and m.current else None, mapsQueued=m.q.qsize() if m else 0),
        counts={t: len(db.list_all(t)) for t in ("maps", "videos", "gpslogs", "simulations")},
        imagery=IMAGERY_CREDIT,
    )


# ================================================================ basemap
@router.get("/basemap/{z}/{x}/{y}.jpg")
def basemap_tile(z: int, x: int, y: int):
    """Esri World Imagery tile for the area-selection map (cached on disk, so it works offline later)."""
    if not 0 <= z <= 19 or not (0 <= x < 2 ** z and 0 <= y < 2 ** z):
        fail(404, "No such tile.")
    data = geo.fetch_tile(z, x, y, retries=2, timeout=12)
    if data is None:
        fail(502, "The imagery tile could not be downloaded (no internet connection?).")
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=604800"})


# ================================================================ place search
_geo_lock = threading.Lock()
_geo_last = [0.0]
_geo_cache = {}


@router.get("/geocode")
def geocode(q: str, limit: int = 5):
    """Place search through OpenStreetMap Nominatim (at most one request per second, cached)."""
    q = q.strip()
    if len(q) < 2:
        fail(422, "Type at least two characters.")
    key = (q.lower(), limit)
    if key in _geo_cache:
        return _geo_cache[key]
    with _geo_lock:
        wait = 1.05 - (time.time() - _geo_last[0])
        if wait > 0:
            time.sleep(wait)
        try:
            r = requests.get(NOMINATIM_URL, params={"q": q, "format": "jsonv2", "limit": max(1, min(limit, 10))},
                             headers={"User-Agent": USER_AGENT, "Accept-Language": "en"}, timeout=15)
            _geo_last[0] = time.time()
            r.raise_for_status()
            items = r.json()
        except (requests.RequestException, ValueError):
            fail(502, "Place search is not available (no internet connection?).")
    out = []
    for it in items:
        try:
            s, n, w, e = (float(v) for v in it.get("boundingbox", []))
            bbox = {"south": s, "north": n, "west": w, "east": e}
        except (TypeError, ValueError):
            bbox = None
        out.append({"label": it.get("display_name"), "lat": float(it["lat"]), "lng": float(it["lon"]), "bbox": bbox})
    _geo_cache[key] = out
    return out
