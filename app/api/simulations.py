"""Simulations: inputs (video, map, route), processing (run / cancel / live progress) and results."""
import json
import math
import shutil
import time
from typing import List, Literal, Optional

from fastapi import APIRouter
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from .. import db, jobs, settings_store
from ..config import SIMS_DIR
from ..core.pipeline import SPAN, STAGES
from ..core.route import label_points
from .common import check_name, fail, make_id, not_found, today

router = APIRouter(prefix="/api/simulations", tags=["simulations"])

MAX_CHECKPOINTS = 8


class Point(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    type: Literal["start", "checkpoint", "destination"]
    lat: float = Field(ge=-85, le=85)
    lng: float = Field(ge=-180, le=180)


class SimulationIn(BaseModel):
    name: str
    mapId: str
    videoId: str
    gpsLogId: Optional[str] = None
    altitude: float
    fov: float
    points: List[Point]
    start: bool = False


class RenameIn(BaseModel):
    name: str


# ------------------------------------------------------------------ helpers
def _haversine(a, b):
    R = 6371000.0
    p1, p2 = math.radians(a["lat"]), math.radians(b["lat"])
    dp, dl = p2 - p1, math.radians(b["lng"] - a["lng"])
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))


def route_length(points):
    return sum(_haversine(points[i - 1], points[i]) for i in range(1, len(points)))


def present(sim, live=False):
    sim = dict(sim)
    sim.pop("runId", None)
    if sim.get("status") == "processing" and jobs.sims_worker:
        job = jobs.sims_worker.get(sim["id"])
        if job is not None:
            snap = job.snapshot(track_from=10 ** 9)
            sim["progress"] = round(snap["progress"], 1)
            sim["stage"] = snap["stage"]
            sim["queuePosition"] = jobs.sims_worker.queue_position(sim["id"]) if snap["stage"] == "queued" else 0
        sim.setdefault("progress", 0)
    return sim


def get_sim(sim_id):
    sim = db.get("simulations", sim_id)
    if sim is None:
        not_found("Simulation")
    return sim


def validate_inputs(body: SimulationIn, for_run: bool):
    """Returns the stored inputs; raises 422/409 with a readable message."""
    name = check_name(body.name, "Simulation name")
    if not 20 <= body.altitude <= 500:
        fail(422, "Altitude: use a value from 20 to 500 m.")
    if not 30 <= body.fov <= 150:
        fail(422, "Camera FOV: use a value from 30 to 150°.")
    vid = db.get("videos", body.videoId)
    if vid is None:
        fail(422, "Add a drone video in step 1.")
    gps = None
    if body.gpsLogId:
        g = db.get("gpslogs", body.gpsLogId)
        if g is None:
            fail(422, "The GPS log was not found. Add it again.")
        gps = {k: g.get(k) for k in ("id", "fileName", "points", "rateHz", "durationSeconds")}
    m = db.get("maps", body.mapId)
    if m is None:
        fail(422, "Choose a map.")
    pts = [p.model_dump() for p in body.points]
    if len(pts) < 2 or pts[0]["type"] != "start" or pts[-1]["type"] != "destination" or \
            any(p["type"] != "checkpoint" for p in pts[1:-1]):
        fail(422, "The route must be: start, checkpoints, destination.")
    if len(pts) - 2 > MAX_CHECKPOINTS:
        fail(422, f"A route can have at most {MAX_CHECKPOINTS} checkpoints.")
    if len({p["id"] for p in pts}) != len(pts):
        fail(422, "Route points must have different ids.")
    if for_run:
        if m.get("status") != "ready":
            fail(409, "Choose a map that is ready.")
        g = m.get("geo")
        if g:
            for p in label_points(pts):
                if not (g["south"] <= p["lat"] <= g["north"] and g["west"] <= p["lng"] <= g["east"]):
                    fail(422, f"{p['label']} is outside the map “{m['name']}”.")
        if route_length(pts) < 50:
            fail(422, "The route is too short — move the destination further from the start.")
    video = {k: vid.get(k) for k in ("id", "fileName", "durationSeconds", "width", "height", "fps", "sizeBytes",
                                     "codec", "url", "poster")}
    return dict(name=name, mapId=body.mapId, video=video, gpsLog=gps, altitude=body.altitude, fov=body.fov,
                points=pts)


def _start(sim_id):
    sim = get_sim(sim_id)
    if sim.get("status") == "processing":
        fail(409, "This simulation is already processing.")
    body = SimulationIn(name=sim["name"], mapId=sim["mapId"], videoId=sim["video"]["id"],
                        gpsLogId=(sim.get("gpsLog") or {}).get("id"), altitude=sim["altitude"], fov=sim["fov"],
                        points=sim["points"])
    validate_inputs(body, for_run=True)
    run_id = jobs.new_run_id()
    db.update("simulations", sim_id, status="processing", progress=0, stage="queued", runId=run_id, note=None,
              hasResults=False, checkpoints=None, medianError=None, summary=None, settings=settings_store.load(),
              queuedAt=db.now_iso(), date=today())
    jobs.sims_worker.submit(sim_id, run_id)
    return present(get_sim(sim_id))


# ------------------------------------------------------------------ CRUD
@router.get("")
def list_simulations():
    return [present(s) for s in db.list_all("simulations")]


@router.get("/{sim_id}")
def read_simulation(sim_id: str):
    return present(get_sim(sim_id))


@router.post("", status_code=201)
def create_simulation(body: SimulationIn):
    inputs = validate_inputs(body, for_run=body.start)
    sim_id = make_id(inputs["name"])
    rec = dict(id=sim_id, date=today(), createdAt=db.now_iso(), status="draft", progress=None, checkpoints=None,
               medianError=None, hasResults=False, note=None, settings=None, **inputs)
    db.put("simulations", sim_id, rec)
    if body.start:
        return _start(sim_id)
    return present(rec)


@router.put("/{sim_id}")
def update_simulation(sim_id: str, body: SimulationIn):
    sim = get_sim(sim_id)
    if sim.get("status") == "processing":
        fail(409, "This simulation is processing. Its inputs can be changed after it finishes.")
    inputs = validate_inputs(body, for_run=body.start)
    db.update("simulations", sim_id, updatedAt=db.now_iso(), **inputs)
    if body.start:
        return _start(sim_id)
    return present(get_sim(sim_id))


@router.patch("/{sim_id}")
def rename_simulation(sim_id: str, body: RenameIn):
    get_sim(sim_id)
    return present(db.update("simulations", sim_id, name=check_name(body.name, "Simulation name")))


@router.delete("/{sim_id}", status_code=204)
def delete_simulation(sim_id: str):
    get_sim(sim_id)
    if jobs.sims_worker:
        jobs.sims_worker.cancel(sim_id)
    db.delete("simulations", sim_id)
    shutil.rmtree(SIMS_DIR / sim_id, ignore_errors=True)
    return Response(status_code=204)


# ------------------------------------------------------------------ processing
@router.post("/{sim_id}/run")
def run_simulation(sim_id: str):
    return _start(sim_id)


@router.post("/{sim_id}/cancel")
def cancel_simulation(sim_id: str):
    sim = get_sim(sim_id)
    if sim.get("status") != "processing":
        fail(409, "This simulation is not processing.")
    if jobs.sims_worker:
        jobs.sims_worker.cancel(sim_id)
    jobs.clear_results(SIMS_DIR / sim_id)
    db.update("simulations", sim_id, status="draft", progress=None, stage=None, runId=None, hasResults=False,
              note="Processing was cancelled.")
    return present(get_sim(sim_id))


def _stages(current, finished, stage_times):
    keys = [k for k, _, _ in STAGES]
    cur = keys.index(current) if current in keys else -1
    out = []
    for i, (key, title, detail) in enumerate(STAGES):
        if finished or i < cur:
            state = "done"
        elif i == cur:
            state = "running"
        else:
            state = "waiting"
        t = stage_times.get(key) or {}
        secs = None
        if "start" in t:
            secs = (t.get("end") or time.time()) - t["start"]
        out.append(dict(key=key, title=title, detail=detail, state=state, seconds=secs, **{"from": SPAN[key][0], "to": SPAN[key][1]}))
    return out


@router.get("/{sim_id}/progress")
def progress(sim_id: str, since: int = 0):
    """Live state of a processing simulation (polled by the processing screen)."""
    sim = get_sim(sim_id)
    status = sim.get("status")
    job = jobs.sims_worker.get(sim_id) if jobs.sims_worker and status == "processing" else None
    if job is None:
        finished = status in ("validated", "failed", "lost")
        return dict(status=status, finished=finished, progress=100 if finished else 0, stage=None,
                    stages=_stages(None, finished, sim.get("stageTimes") or {}), note=sim.get("note"),
                    summary=sim.get("summary"))
    snap = job.snapshot(track_from=max(0, since))
    snap["stages"] = _stages(snap["stage"], False, snap["stageTimes"])
    snap["status"] = status
    snap["finished"] = False
    snap["queuePosition"] = jobs.sims_worker.queue_position(sim_id) if snap["stage"] == "queued" else 0
    snap.pop("stageTimes", None)
    return snap


def _result_file(sim_id, name):
    sim = get_sim(sim_id)
    path = SIMS_DIR / sim_id / name
    if not path.exists():
        not_found("Result")
    return sim, path


@router.get("/{sim_id}/live/{name}.jpg")
def live_image(sim_id: str, name: Literal["frame", "tile"]):
    _, path = _result_file(sim_id, f"live/{name}.jpg")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.get("/{sim_id}/frames/{k}.jpg")
def frame_image(sim_id: str, k: int):
    _, path = _result_file(sim_id, f"frames/{k:05d}.jpg")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=3600"})


@router.get("/{sim_id}/report")
def report(sim_id: str):
    sim, path = _result_file(sim_id, "report.json")
    if not sim.get("hasResults"):
        not_found("Report")
    return JSONResponse(json.loads(path.read_text()))


@router.get("/{sim_id}/track")
def track(sim_id: str):
    sim, path = _result_file(sim_id, "track.json")
    if not sim.get("hasResults"):
        not_found("Track")
    return JSONResponse(json.loads(path.read_text()))


@router.get("/{sim_id}/track.csv")
def track_csv(sim_id: str):
    sim, path = _result_file(sim_id, "track.csv")
    return FileResponse(path, media_type="text/csv", filename=f"{sim_id}-track.csv")


@router.get("/{sim_id}/track.kml")
def track_kml(sim_id: str):
    sim, path = _result_file(sim_id, "track.kml")
    return FileResponse(path, media_type="application/vnd.google-earth.kml+xml", filename=f"{sim_id}-track.kml")


@router.get("/{sim_id}/export")
def export(sim_id: str):
    sim, path = _result_file(sim_id, "report.json")
    rep = json.loads(path.read_text())
    m = db.get("maps", sim["mapId"])
    data = dict(
        exportedAt=db.now_iso(), application="AERONAV workstation",
        simulation={k: sim.get(k) for k in ("id", "name", "status", "date", "altitude", "fov", "settings")}
        | {"map": m["name"] if m else "Deleted map", "video": sim["video"]["fileName"],
           "gpsLog": (sim.get("gpsLog") or {}).get("fileName")},
        route=[{k: p[k] for k in ("type", "lat", "lng")} for p in sim["points"]],
        report={k: rep[k] for k in ("result", "title", "message", "stats", "checks", "checksSummary", "checkpoints",
                                    "deviations", "lostIntervals", "metrics", "gps")},
    )
    return JSONResponse(data, headers={"Content-Disposition": f'attachment; filename="{sim_id}-report.json"'})
