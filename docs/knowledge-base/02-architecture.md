# 02 — Architecture

```
 Browser (React, :5173)  ──/api──►  Vite proxy  ──►  FastAPI (:8000)  ──►  SQLite + files (backend/storage)
                                                        │
                                                        ├── map worker thread        (M1 + offline M2)
                                                        └── simulation worker thread (M2–M5 pipeline)
```
One machine ("the workstation"), one user. No authentication (local service, binds 127.0.0.1).
`npm run build` output (`Web Frontend/dist`) is also served by FastAPI on :8000 when it exists.

## Backend layout (`D:\FYP\backend`)
```
app/
  main.py            FastAPI app, CORS for :5173/:4173, validation-error format, SPA fallback for dist/
  config.py          paths (STORAGE, AERONAV_STORAGE env), limits, tile size, URLs, user agent
  db.py              JSON document store on SQLite (tables maps, videos, gpslogs, simulations, settings)
  settings_store.py  defaults + validation of the Settings page values
  jobs.py            Worker threads, Job live state, runId guarding, crash recovery on start
  api/
    common.py        ids, streamed raw-body uploads, error helpers
    maps.py          /api/maps…  (upload, download, estimate, retry, rename, delete, previews, tiles, file)
    media.py         /api/videos…, /api/gpslogs…
    simulations.py   /api/simulations…  (CRUD, run, cancel, progress, results, exports)
    system.py        /api/settings, /api/health, /api/basemap tiles, /api/geocode
  core/              the vision / navigation code (no web code)
    geo.py           Mercator + UTM maths, Esri tile fetch/cache, GeoTIFF write, GeoMap (from FYP Test)
    mapprep.py       M1: inspect, normalise → EPSG:3857, download box, previews, tiles; M2 offline index
    retrieval.py     M2: DINOv2 (timm) + masked GeM, TileIndex (FAISS / numpy), north-up frame views
    matcher.py       M3: SuperPoint / SIFT + LightGlue, MAGSAC++ (from FYP Test)
    localizer.py     M3: pose helpers, aligned-crop map fix, search over candidate areas (from FYP Test)
    odometry.py      M4: Lucas–Kanade optical-flow homography
    kalman.py        M4: PositionKF, fix / VO noise models
    route.py         M5: RouteMonitor (cues, checkpoints, off-route episodes)
    gpslog.py        DJI SRT / CSV parsing, GPS interpolation (ground truth only)
    video.py         probe, sampled frames, single frame grab (OpenCV)
    pipeline.py      Processor: the per-frame workflow, outputs (track.json, report.json, csv, kml)
    report.py        validation checks, result, stats, chart data
    models.py        device choice, shared Matcher instances
tools/               make_synthetic_flight.py, run_scenario.py, seed_demo.py
tests/               test_route.py, test_core.py, test_api.py (incl. end-to-end)
```

## Storage layout (`backend/storage`, or `$AERONAV_STORAGE`)
```
aeronav.db                         SQLite (one JSON document per row)
maps/<id>/source.tif               uploaded file (deleted after a successful preparation)
maps/<id>/map.tif                  normalised RGB EPSG:3857 GeoTIFF (deflate, tiled)
maps/<id>/preview.jpg, thumb.jpg   whole map, ≤2048 px / ≤480 px (same extent as map.tif)
maps/<id>/tiles/rRRR_cCCC.jpg      512 px tiles, stride 256; tiles/tiles.json (positions, centres, geotransforms)
maps/<id>/index/descriptors.npy    DINOv2+GeM descriptors (N × 384, L2-normalised) + index.faiss
videos/<id>.mp4|mov                uploaded videos
gpslogs/<id>.srt|csv + <id>.json   raw log + parsed points [t, lat, lon, alt]
simulations/<id>/track.json        per analysed frame + all map-fix attempts
simulations/<id>/report.json       validation report (see 03-pipeline.md)
simulations/<id>/track.csv|kml     exports
simulations/<id>/frames/00000.jpg  480 px thumbnail of every analysed frame (replay fallback)
simulations/<id>/live/frame.jpg, tile.jpg   latest map-fix attempt (processing screen)
tilecache/esri/z/x/y.jpg           cached Esri imagery tiles (basemap + downloads)
tmp/                               upload staging
```

## Records (shapes returned by the API)
- **map**: `id, name, source ('Uploaded GeoTIFF'|'Selected on map'), status ('preparing'|'ready'|'failed'),
  progress, stage ('queued'|'reading'|'downloading'|'tiling'|'indexing'), stageLabel, note, fileName, imported,
  projection, storedProjection, area (km²), resolution (m/px), width, height, geo {north,south,west,east},
  bounds (text), image, thumb (URLs), previewWidth/Height, tiles, tileGrid {tileSize, stride, rows, cols, xs, ys,
  mapWidth, mapHeight}, index {model, vectors, dim, backend}, request {kind, bounds, resolution}, usedBy`.
- **video**: `id, fileName, storedName, sizeBytes, durationSeconds, width, height, fps, frameCount, codec, url, poster, usedBy`.
- **gps log**: `id, fileName, points, rateHz, durationSeconds, start`.
- **simulation**: `id, name, mapId, date, createdAt, status ('draft'|'processing'|'validated'|'failed'|'lost'),
  progress, stage, queuePosition, video {…}, gpsLog {…}|null, altitude, fov, points [{id,type,lat,lng}],
  settings (snapshot used by the run), checkpoints ("2 / 2"), medianError, hasResults, note, summary, stageTimes`.

## Background jobs (`app/jobs.py`)
- Two daemon threads: maps and simulations, each a FIFO queue (simulations run one at a time; others show
  `stage: queued` with `queuePosition`).
- Each run gets a `runId` stored on the record. A job writes through `db.update_if(..., 'runId', job.run_id)`,
  so a cancelled run that is still unwinding cannot overwrite a newer run or a cancelled state.
- Cancel (`POST /simulations/{id}/cancel`): sets the job's cancel flag, clears results, marks the record
  `draft` with note "Processing was cancelled." immediately. Delete does the same and removes the folder.
- Live state (stage, progress, frames, fps, elapsed, remaining, last frame, last attempt + match lines, track so
  far, logs) lives in memory in the Job and is served by `GET /simulations/{id}/progress?since=n`.
- On start-up: maps still `preparing` are queued again; simulations still `processing` become `draft` with a
  note ("…the workstation service restarted. Start it again.").

## Front-end ↔ backend
- `src/api/client.js` (`api.get/post/put/patch/del`, `uploadFile` with XHR progress, `apiUrl`).
- `src/context/DataContext.jsx` loads maps / simulations / videos / settings / health and polls every 2 s while
  something is preparing or processing (10 s otherwise; also detects offline/online).
- `src/context/SimulationContext.jsx` holds the open simulation + draft inputs (kept in sessionStorage so a
  reload keeps it); `startProcessing` = POST/PUT `/simulations` with `start: true`.
- `src/api/useResults.js` loads `report` / `track` of a finished run (cached per run).
See 05-frontend.md for every page.
