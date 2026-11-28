# 06 — Testing

## Automated tests (`D:\FYP\backend\tests`)
```powershell
cd D:\FYP\backend
.\.venv\Scripts\python.exe -m pytest                                   # ~1.5–5 min on the CPU laptop
$env:AERONAV_NETWORK_TESTS = '1'; .\.venv\Scripts\python.exe -m pytest tests\test_api.py -k esri   # + imagery download
```
Each session uses a fresh temporary storage folder (conftest sets `AERONAV_STORAGE`).
| File | Covers |
|---|---|
| `test_route.py` | M5: cue rules, hysteresis, off-route timing and recovery, missed checkpoint, video ending early |
| `test_core.py` | Kalman (drift growth, update, gate), fix σ, DJI SRT (new, typo, old), CSV, GPS interpolation, Mercator / zoom choice, UTM convergence, exact box resampling, settings validation, report wording (validated / failed / lost / odometry-only) |
| `test_api.py` | health + settings; map upload rejects (not TIFF, no georeference, junk); upload → ready (36 tiles, DINOv2 index, previews, tiles, file); UTM upload re-projected; download validation + estimate; (network) Esri download; video upload / Range stream / frame; GPS upload; simulation validation, run, 409 conflicts, cancel, delete; **end-to-end**: synthetic flight → validated, 4/4 checks, GPS median < 3 m, fix rate > 80 %, exports |
Result on 2026-11-25: **35 passed** (34 + the network test when enabled), incl. `view_check` (sky/flat frames).

## Scenario tools (`backend/tools`)
- `make_synthetic_flight.py` — renders a downward flight along waypoints from any GeoTIFF; writes `flight.mp4`
  (H.264 if ffmpeg exists), `flight.SRT` (DJI format), `truth.csv`, `route.json`. Options: `--detour LEG:METRES`,
  `--skip N` (pass checkpoint N at ~60 m), `--start-error`, `--speed`, `--altitude`, `--fov`.
- `run_scenario.py` — uploads a flight, creates + runs a simulation through the API, prints the report.
- `seed_demo.py` — puts the FYP Test map and a processed demo simulation into a running workstation.

## Measured results (CPU laptop, 4 threads, 1024 keypoints, map fix every 5 frames, 2 frames/s)
Map: FYP Test `isb.tif` (central Islamabad, 6400 × 6144 px, 0.497 m/px, 552 tiles, index ~35 s).
Route: start → CP1 (33.7140, 73.0495) → CP2 (33.7160, 73.0480) → destination (33.7170, 73.0510), 0.87 km, 14 m/s.
| Scenario | Result | GPS error median / p95 | Fix rate | Speed |
|---|---|---|---|---|
| Same imagery as map | validated, 2/2, destination 6.0 m | 0.13 m / 0.18 m | 27/27 (100 %) | 2.1 fps |
| CP 1 skipped (passes at 60 m) | failed, "CP 1 missed by 61 m" | 0.13 m | 100 % | 1.6 fps |
| 2022 imagery + 70 m detour | validated, detour detected (max 70 m) and recovered | 3.8 m / 6.9 m | 47 % (trees/season change on the detour leg; odometry bridged 35 s) | 0.5 fps |
With the plan's default **2048 keypoints** (the demo simulations seeded into `backend/storage`, start placed 15 m off):
| Demo | Result | GPS error median / p95 | Fix rate | Speed |
|---|---|---|---|---|
| Demo · F-7 checkpoint route | validated, destination 6.0 m, 641 median inliers | 0.13 m / 0.19 m | 27/27 (100 %) | 1.9 fps |
| Demo · 2022 imagery with a 70 m detour | validated, max off route 70 m, replanned twice, "No map fix · 00:33" gap bridged by odometry | 3.7 m / 6.2 m | 23/32 (72 %) | 0.7 fps |
Notes: the cross-date run is slow because failed fixes trigger searches; error stays small thanks to VO + Kalman.
The detour run shows 3 off-route episodes: the planned start was placed 40 m off (first leg), the detour itself,
and the wide turn after it — all real deviations of the rendered path.

## Manual UI checks done in the browser (2026-11-25)
Dashboard stats; maps list/detail with tile grid; GeoTIFF upload via the panel (drop) → ready; select area →
place search → rectangle → too-small validation → download → ready; new simulation: video upload with progress
+ GPS CSV; route step on the real map; run again → live processing with real match lines → report → replay
(video sync, cue panel, timeline). No console errors.
