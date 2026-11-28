"""Background work: one worker thread for map preparation, one for simulation processing.

Each queued or running item has a Job holding its live state (stage, progress, frames, the latest
map-fix attempt, ...). The API overlays this live state on the stored records; the job writes the final
result to the database. Every run has a `runId`: a job only writes to a record whose runId is still its
own, so a cancelled run that is still unwinding can never overwrite a newer run.
"""
import json
import logging
import queue
import shutil
import threading
import time
import traceback
import uuid
from collections import deque
from datetime import date

from . import db, settings_store
from .config import GPS_DIR, MAPS_DIR, SIMS_DIR, VIDEOS_DIR

log = logging.getLogger("aeronav.jobs")


def new_run_id():
    return uuid.uuid4().hex[:12]


class Job:
    def __init__(self, kind, item_id, run_id):
        self.kind, self.id, self.run_id = kind, item_id, run_id
        self._cancel = threading.Event()
        self._lock = threading.Lock()
        self.started = None
        self.state = dict(stage="queued", progress=0.0, logs=deque(maxlen=60), track=[], stageTimes={},
                          attempt=None, attemptNo=0)

    # -- used by the processing code -----------------------------------
    def stage(self, key):
        with self._lock:
            now = time.time()
            times = self.state["stageTimes"]
            cur = self.state["stage"]
            if cur in times and "end" not in times[cur]:
                times[cur]["end"] = now
            times[key] = {"start": now}
            self.state["stage"] = key

    def progress(self, pct):
        with self._lock:
            self.state["progress"] = 100.0 if pct >= 100 else max(self.state["progress"], float(pct))

    def cancelled(self):
        return self._cancel.is_set()

    def cancel(self):
        self._cancel.set()

    def live(self, point=None, **fields):
        with self._lock:
            self.state.update(fields)
            if point is not None:
                self.state["track"].append(point)

    def attempt(self, info):
        with self._lock:
            self.state["attemptNo"] += 1
            info["n"] = self.state["attemptNo"]
            self.state["attempt"] = info

    def log(self, msg):
        log.info("%s %s: %s", self.kind, self.id, msg)
        with self._lock:
            self.state["logs"].append([round(time.time(), 1), msg])

    def snapshot(self, track_from=0):
        with self._lock:
            s = dict(self.state)
            s["logs"] = list(self.state["logs"])[-20:]
            s["track"] = self.state["track"][track_from:]
            s["trackLength"] = len(self.state["track"])
            s["stageTimes"] = {k: dict(v) for k, v in self.state["stageTimes"].items()}
            return s

    # -- guarded database writes ----------------------------------------
    def update(self, table, **changes):
        return db.update_if(table, self.id, "runId", self.run_id, **changes)

    def is_current(self, table):
        rec = db.get(table, self.id)
        return rec is not None and rec.get("runId") == self.run_id


class Worker:
    def __init__(self, name, handler):
        self.name, self.handler = name, handler
        self.q = queue.Queue()
        self.jobs = {}      # id -> latest Job (queued or running)
        self.current = None
        self.thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self.thread.start()

    def submit(self, item_id, run_id):
        old = self.jobs.get(item_id)
        if old is not None:
            old.cancel()
        job = Job(self.name, item_id, run_id)
        self.jobs[item_id] = job
        self.q.put(job)
        return job

    def get(self, item_id):
        return self.jobs.get(item_id)

    def cancel(self, item_id):
        job = self.jobs.get(item_id)
        if job:
            job.cancel()
        return job

    def queue_position(self, item_id):
        pending = [j for j in list(self.q.queue) if not j.cancelled()]
        for i, j in enumerate(pending):
            if j.id == item_id:
                return i + 1
        return 0

    def idle(self):
        return self.current is None and self.q.empty()

    def _loop(self):
        while True:
            job = self.q.get()
            try:
                if not job.cancelled():
                    self.current = job
                    job.started = time.time()
                    self.handler(job)
            except Exception:  # the handlers catch their own errors; this is a last resort
                log.error("worker %s crashed on %s:\n%s", self.name, job.id, traceback.format_exc())
            finally:
                self.current = None
                if self.jobs.get(job.id) is job:
                    del self.jobs[job.id]


# =========================================================================== maps
def _map_handler(job):
    from .core import mapprep
    from .core.geo import GeoMap
    rec = db.get("maps", job.id)
    if rec is None or rec.get("runId") != job.run_id:
        return
    map_dir = MAPS_DIR / job.id
    req = rec.get("request") or {}
    try:
        if req.get("kind") == "download":
            job.stage("downloading")
            b = req["bounds"]
            info = mapprep.download_map(map_dir / "map.tif", b["west"], b["south"], b["east"], b["north"],
                                        float(req["resolution"]), cancelled=job.cancelled,
                                        progress=lambda done, total: job.progress(45.0 * done / total))
            note = f"{info['missing']} imagery tiles were missing and left black." if info["missing"] else None
            job.update("maps", download=info, note=note)
            span_tiles, span_index = (45.0, 60.0), (60.0, 100.0)
        else:
            job.stage("reading")
            src = map_dir / "source.tif"
            if not src.exists():
                raise mapprep.MapError("The uploaded file is missing. Upload the GeoTIFF again.")
            mapprep.normalize(src, map_dir / "map.tif")
            job.progress(10.0)
            span_tiles, span_index = (10.0, 30.0), (30.0, 100.0)
        if job.cancelled():
            raise InterruptedError("cancelled")

        gmap = GeoMap(map_dir / "map.tif")
        prev = mapprep.make_previews(gmap, map_dir)
        area = rec.get("polygonArea") or mapprep.ground_area_km2(gmap)
        v = int(time.time())
        job.update("maps", width=gmap.w, height=gmap.h, resolution=round(gmap.gsd, 3), area=round(area, 3),
                   geo=prev["geo"], previewWidth=prev["previewWidth"], previewHeight=prev["previewHeight"],
                   bounds=mapprep.bounds_text(prev["geo"]), storedProjection="Web Mercator · EPSG:3857",
                   image=f"/api/maps/{job.id}/preview.jpg?v={v}", thumb=f"/api/maps/{job.id}/thumb.jpg?v={v}",
                   hasPreview=True)

        job.stage("tiling")
        a, b = span_tiles
        meta = mapprep.cut_tiles(gmap, map_dir / "tiles", cancelled=job.cancelled,
                                 progress=lambda f: job.progress(a + (b - a) * f))
        job.update("maps", tiles=len(meta["tiles"]),
                   tileGrid={k: meta[k] for k in ("tileSize", "stride", "rows", "cols", "xs", "ys", "mapWidth", "mapHeight")})

        job.stage("indexing")
        a, b = span_index
        index = None
        note = (db.get("maps", job.id) or {}).get("note")
        try:
            index = mapprep.build_index(gmap, meta, map_dir / "index", cancelled=job.cancelled,
                                        progress=lambda f: job.progress(a + (b - a) * f))
        except RuntimeError as exc:
            note = "Search index not built: the DINOv2 model is unavailable (retrieval falls back to nearby tiles)."
            job.log(str(exc))
        if not job.is_current("maps"):
            raise InterruptedError("superseded")
        (map_dir / "source.tif").unlink(missing_ok=True)
        job.update("maps", status="ready", progress=None, stage=None, index=index, note=note, readyAt=db.now_iso())
        job.log("map ready")
    except InterruptedError:
        if db.get("maps", job.id) is None:
            shutil.rmtree(map_dir, ignore_errors=True)
    except mapprep.MapError as exc:
        job.update("maps", status="failed", progress=None, stage=None, note=str(exc))
    except Exception as exc:
        if db.get("maps", job.id) is None:  # deleted while it was being prepared
            shutil.rmtree(map_dir, ignore_errors=True)
            return
        log.error("map %s failed:\n%s", job.id, traceback.format_exc())
        job.update("maps", status="failed", progress=None, stage=None, note=f"Preparation failed: {exc}")


# =========================================================================== simulations
def clear_results(out_dir):
    for name in ("frames", "live"):
        shutil.rmtree(out_dir / name, ignore_errors=True)
    for name in ("track.json", "report.json", "track.csv", "track.kml"):
        (out_dir / name).unlink(missing_ok=True)


def _sim_handler(job):
    from .core import gpslog
    from .core.pipeline import ProcessingError, Processor
    from .core.video import VideoError
    sim = db.get("simulations", job.id)
    if sim is None or sim.get("runId") != job.run_id or sim.get("status") != "processing":
        return
    out_dir = SIMS_DIR / job.id
    out_dir.mkdir(parents=True, exist_ok=True)
    clear_results(out_dir)
    job.update("simulations", startedAt=db.now_iso())
    try:
        map_rec = db.get("maps", sim["mapId"])
        if map_rec is None or map_rec.get("status") != "ready":
            raise ProcessingError("the map is not ready (it was deleted or is still being prepared).")
        vid = db.get("videos", sim["video"]["id"])
        if vid is None:
            raise ProcessingError("the video was deleted from the workstation.")
        gps_points = None
        if sim.get("gpsLog"):
            p = GPS_DIR / f"{sim['gpsLog']['id']}.json"
            if p.exists():
                gps_points = json.loads(p.read_text())
        proc = Processor(sim, map_rec, MAPS_DIR / sim["mapId"], VIDEOS_DIR / vid["storedName"], gps_points, out_dir, job)
        rep = proc.run()
        if not job.is_current("simulations"):
            return
        cps = next((s for s in rep["stats"] if s["label"] == "Checkpoints"), None)
        median = rep["gps"]["median"] if rep.get("gps") else None
        stage_times = job.snapshot()["stageTimes"]
        for v in stage_times.values():
            v.setdefault("end", time.time())
        job.update("simulations", status=rep["result"], progress=None, stage=None, stageTimes=stage_times,
                   checkpoints=f"{cps['value']} {cps['unit']}" if cps else None, medianError=median,
                   finishedAt=db.now_iso(), date=date.today().isoformat(), note=None, hasResults=True,
                   summary=dict(title=rep["title"], message=rep["message"], checksSummary=rep["checksSummary"],
                                mapFixRate=rep["metrics"]["mapFixRate"],
                                processingFps=rep["metrics"]["processingFps"],
                                processingSeconds=rep["metrics"]["processingSeconds"]))
        job.log(f"finished: {rep['result']}")
    except InterruptedError:
        if job.is_current("simulations"):
            clear_results(out_dir)
            job.update("simulations", status="draft", progress=None, stage=None, hasResults=False,
                       note="Processing was cancelled.")
        elif db.get("simulations", job.id) is None:
            shutil.rmtree(out_dir, ignore_errors=True)
    except (ProcessingError, VideoError, gpslog.GpsLogError) as exc:
        if job.is_current("simulations"):
            clear_results(out_dir)
            job.update("simulations", status="draft", progress=None, stage=None, hasResults=False,
                       note=f"Processing stopped: {exc}")
    except Exception as exc:
        log.error("simulation %s failed:\n%s", job.id, traceback.format_exc())
        if job.is_current("simulations"):
            clear_results(out_dir)
            job.update("simulations", status="draft", progress=None, stage=None, hasResults=False,
                       note=f"Processing error: {exc}")


maps_worker = None
sims_worker = None


def start():
    """Start the workers and recover work that was interrupted by a restart."""
    global maps_worker, sims_worker
    if maps_worker is None:
        maps_worker = Worker("map", _map_handler)
        sims_worker = Worker("simulation", _sim_handler)
    for m in db.list_all("maps"):
        if m.get("status") == "preparing" and maps_worker.get(m["id"]) is None:
            run_id = new_run_id()
            db.update("maps", m["id"], runId=run_id, stage="queued")
            maps_worker.submit(m["id"], run_id)
    for s in db.list_all("simulations"):
        if s.get("status") == "processing" and sims_worker.get(s["id"]) is None:
            db.update("simulations", s["id"], status="draft", progress=None, stage=None, runId=None,
                      note="Processing stopped because the workstation service restarted. Start it again.")
    settings_store.load()
