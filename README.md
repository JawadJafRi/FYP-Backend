# AERONAV workstation service (backend)

Backend of the FYP *GPS-Denied Vision-Based Map-Following Drone*: offline maps (M1), DINOv2 retrieval (M2),
SuperPoint/SIFT + LightGlue + MAGSAC++ localization (M3), visual odometry + Kalman filter (M4) and the route
monitor / decision maker (M5), served as a REST API to the React front-end in `../Web Frontend`.

Full documentation: [`docs/knowledge-base/`](docs/knowledge-base/00-README.md) (architecture, pipeline, API,
front-end integration, testing, operations, decisions). Notes for Claude Code: [`CLAUDE.md`](CLAUDE.md).

Repository: https://github.com/JawadJafRi/FYP-Backend (backend only; the React front-end is kept separately).

## Setup (once)
```powershell
.\setup.ps1          # Python 3.12 venv + PyTorch CPU + requirements + model weights   (.\setup.ps1 -Cuda for a GPU)
```

## Run
```powershell
.\run.ps1            # http://127.0.0.1:8000  (interactive API docs: /docs)
```
Data is stored in `storage/` (or `$env:AERONAV_STORAGE`). The front-end (`npm run dev` in `../Web Frontend`)
forwards `/api` to this service. `..\start-aeronav.ps1` starts both.

## Test
```powershell
.\.venv\Scripts\python.exe -m pytest                       # unit + API + one end-to-end run (needs D:\FYP Test\data\maps\isb.tif)
.\.venv\Scripts\python.exe tools\seed_demo.py              # demo map + processed demo flight in the running service
.\.venv\Scripts\python.exe tools\make_synthetic_flight.py --help
.\.venv\Scripts\python.exe tools\run_scenario.py --help
```

## Layout
```
app/main.py, config.py, db.py, jobs.py, settings_store.py
app/api/      maps.py, media.py (videos, GPS logs), simulations.py, system.py (settings, health, basemap, geocode)
app/core/     geo.py, mapprep.py (M1), retrieval.py (M2), matcher.py + localizer.py (M3),
              odometry.py + kalman.py (M4), route.py (M5), pipeline.py, report.py, gpslog.py, video.py
tools/        make_synthetic_flight.py, run_scenario.py, seed_demo.py
tests/        test_route.py, test_core.py, test_api.py
```

Imagery for *Select area*: Esri World Imagery (Esri, Maxar, Earthstar Geographics) — small-area academic use,
credit it in the report. Place search: OpenStreetMap Nominatim. SuperPoint weights: academic / non-commercial use.
