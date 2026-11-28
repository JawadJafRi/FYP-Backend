# AERONAV backend — GPS-denied vision-based map-following drone (Final Year Project)

This repository is the **backend** (FastAPI) of the AERONAV FYP. On the developer's machine it lives at
`D:\FYP\backend`; the React front-end is the sibling folder `D:\FYP\Web Frontend` (not in this repo) and the
earlier feasibility study is `D:\FYP Test` (reference only).
Read the knowledge base first: `docs/knowledge-base/00-README.md`.
The user writes in Roman Urdu / English mix; answer in the same style.

## What the system does
Pre-recorded downward drone video + offline satellite map + planned route (start, checkpoints, destination)
→ per-frame position **without GPS** → route monitoring (FORWARD / LEFT / RIGHT / STOP, checkpoints,
off-route) → validation report. GPS (DJI .SRT) is used **only** to measure accuracy.

| Module (plan §5) | What | Code |
|---|---|---|
| M1 map setup | GeoTIFF import / Esri download → EPSG:3857, 512 px tiles, 50 % overlap | `app/core/mapprep.py`, `geo.py` |
| M2 retrieval | DINOv2 ViT-S/14 (timm) + GeM, FAISS | `app/core/retrieval.py` |
| M3 fine localization | SuperPoint/SIFT + LightGlue + MAGSAC++ | `app/core/matcher.py`, `localizer.py` |
| M4 tracking | optical-flow VO (+LightGlue fallback) + Kalman [x,y,vx,vy] | `odometry.py`, `kalman.py` |
| M5 decisions | cues, checkpoints, off-route, hysteresis | `route.py` |
| orchestration | per-frame workflow (plan Fig. 2), report | `pipeline.py`, `report.py` |
| API / jobs | REST endpoints, worker threads, SQLite JSON store | `app/api/*`, `app/jobs.py`, `app/db.py` |
| M6 YOLO | optional — **not implemented** | — |
| M7 split screen | React web app (separate folder) | `../Web Frontend` |

## Run (Windows PowerShell)
```powershell
.\setup.ps1                                        # once: Python 3.12 venv, torch, requirements, model weights
.\run.ps1                                          # http://127.0.0.1:8000  (API docs: /docs)
.\.venv\Scripts\python.exe -m pytest               # tests (end-to-end test needs D:\FYP Test\data\maps\isb.tif)
.\.venv\Scripts\python.exe tools\seed_demo.py      # demo map + processed demo simulations
```
Data goes to `storage/` (git-ignored) or `$env:AERONAV_STORAGE`. The front-end proxies `/api` to port 8000.

## Conventions and gotchas (learned the hard way)
- Every stored map is normalised to **EPSG:3857 north-up**; the front-end places lat/lon on the preview with
  Mercator maths. Never assume lat is linear in pixels.
- All poses are 3×3 homographies frame px → map px. Headings: degrees clockwise from north.
  `Utm.convergence` = grid bearing of true north: `bearing_grid = bearing_true + convergence`.
- Decisions (M5) run in **UTM grid** metres; displayed course/heading is **true** north.
- DINOv2 is loaded with `timm` (`vit_small_patch14_dinov2.lvd142m`), NOT `torch.hub`.
- Background jobs use a `runId`; a job only writes to a record whose `runId` is still its own (`db.update_if`).
- JSON stored/returned must not contain NaN (`db.clean`). Affine maths: `transform @ (x, y)`.
- First-fix search skips sky/horizon/flat frames (`video.view_check`) and uses ≤ 1024 keypoints on a CPU.
- Windows: `python` is the Store stub — always use `.venv\Scripts\python.exe`.
- CPU-only dev laptop (4 threads): ~2 fps analysed with map fix every 5 frames.

## Knowledge base
`docs/knowledge-base/` is a copy of `D:\FYP\docs\knowledge-base` (architecture, pipeline, API reference,
front-end, testing, operations, decisions + change log). Keep both in step when you change things; record every
change in `08-decisions-and-history.md`.
