# 07 — Operations: setup, running, data, troubleshooting

## First-time setup (Windows, PowerShell)
```powershell
cd D:\FYP\backend
.\setup.ps1            # creates .venv (Python 3.12), installs torch CPU + requirements, downloads model weights
.\setup.ps1 -Cuda      # same with the CUDA build of PyTorch (NVIDIA GPU, ≥ 6 GB VRAM recommended)
cd "D:\FYP\Web Frontend"; npm install
```
Model weights are downloaded once and cached: SuperPoint + LightGlue (`%USERPROFILE%\.cache\torch\hub\checkpoints`,
from the LightGlue GitHub releases), DINOv2 ViT-S/14 (Hugging Face cache, via timm). After that everything runs
offline except *Select area* (imagery tiles, place search).

## Running
```powershell
D:\FYP\start-aeronav.ps1          # both, each in its own window; open http://localhost:5173
cd D:\FYP\backend; .\run.ps1      # backend only (http://127.0.0.1:8000, docs at /docs)
cd "D:\FYP\Web Frontend"; npm run dev
```
Production-style single port: `npm run build` in the front-end, then the backend serves `Web Frontend/dist`
at http://127.0.0.1:8000.
Environment variables: `AERONAV_STORAGE` (data folder), `AERONAV_DEVICE` (`cpu` / `cuda`),
`AERONAV_API` (front-end proxy target), `AERONAV_TEST_MAP`, `AERONAV_NETWORK_TESTS=1`.

## Demo data
```powershell
cd D:\FYP\backend; .\.venv\Scripts\python.exe tools\seed_demo.py              # map + one processed flight
.\.venv\Scripts\python.exe tools\seed_demo.py --crossdate                     # + the slower 2022-imagery flight
```

## Using real drone footage
1. Get a GeoTIFF of the area (QGIS "Convert map to raster" at 0.3–0.6 m/px, or *Select area* in the app).
2. New simulation → upload the video (MP4/MOV, H.264 or H.265) and, if available, the DJI `.SRT` log.
3. Altitude = height above ground; Camera FOV = **diagonal** FOV from the drone spec (e.g. 84° for many DJI).
4. Put the **start** where the video begins (the first fix is searched within *search radius* of it), then the
   checkpoints and destination. Start processing.
5. CPU tips: Settings → keypoints 1024, frames analysed 1–2 per second, map fix every 5. GPU: 2048 keypoints,
   5+ frames per second.

## Troubleshooting
| Symptom | Cause / fix |
|---|---|
| Sidebar badge "Workstation offline" | backend not running on :8000 (start `run.ps1`); the app reconnects by itself |
| "No georeference in file" | the TIFF has no CRS/geotransform — export a GeoTIFF from QGIS |
| Map stuck "Waiting to start" | another map is being prepared (one at a time) |
| Simulation "queued" | another simulation is processing (one at a time) |
| "No map fix was found near the start point" | start point too far from where the video begins (> search radius), wrong map, or wrong altitude/FOV |
| Stuck at ~2 % "Finding the map area" for minutes | the first-fix search (up to 180 rotated/scaled matches) is running; the line under the progress bar shows `n / total matches`. It is fastest when **altitude and FOV are right** (only the middle footprint is tried first) and the start point is where the video begins. Opening skyline/oblique frames are skipped automatically. |
| First fix found with footprint ×1.4 / ÷1.4 in the logs | either the altitude/FOV entered is off by ~40 %, or the frame is still tilted (oblique views cover more ground). Check `fp` in the track: if it stays near the expected footprint during tracking, the altitude was right (as for "Video Project 3": first fix at ×1.4 on a tilted frame, then ~190 m = 120 m altitude) |
| Many failed fixes on old imagery | seasonal/construction change; lower *minimum inliers* (e.g. 25), raise keypoints, map fix every frame |
| Video does not play in the browser | codec (e.g. MPEG-4 Part 2/HEVC) — processing still works; replay uses the analysed frames |
| Select area shows grey tiles | no internet; cached tiles still show |
| After a backend restart a run is "draft" with a note | processing does not resume automatically; press Start processing |
| Port 8000 busy | `.\run.ps1 -Port 8001` and `$env:AERONAV_API='http://127.0.0.1:8001'` before `npm run dev` |

## Disk use
Per map ≈ size of the GeoTIFF + ~30 % (tiles, previews, index). Per simulation: thumbnails ≈ 20 KB per analysed
frame (a 9-minute video at 2 fps ≈ 25 MB). Deleting a map/simulation in the app removes its folder.
