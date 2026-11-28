# 04 — API reference (base `http://127.0.0.1:8000/api`)

Interactive docs while the backend runs: `http://127.0.0.1:8000/docs`.
Errors: `{"detail": "message"}` or `{"detail": {"message": "...", "errors": {...}}}`; 404 unknown id,
409 conflict (busy / in use / duplicate name), 413 too large, 422 invalid input, 502 online service down.
Uploads send the **raw file as the request body** (`Content-Type: application/octet-stream`) with the file name
in the query string — this streams multi-GB videos without multipart overhead.

## System
| Method | Path | Notes |
|---|---|---|
| GET | `/health` | status, version, device (cpu/cuda), torch, retrieval model, faiss, job state, counts |
| GET | `/settings` | current defaults for new simulations |
| PUT | `/settings` | body: any subset of the fields; 422 with `errors: {field: msg}` |
| GET | `/settings/defaults` | factory defaults |
| GET | `/basemap/{z}/{x}/{y}.jpg` | Esri World Imagery tile (disk-cached) for the area selection map |
| GET | `/geocode?q=…&limit=5` | OpenStreetMap Nominatim search (≤ 1 request/s, cached): `[{label, lat, lng, bbox}]` |

Settings fields: `checkpointRadius, offRouteDistance, forwardTolerance, destinationRadius, cueHoldTime,
offRouteTime, mapFixEvery (1|5|10), minimumInliers, searchRadius, mapTilesCompared, keypointsPerFrame,
matcher ('SuperPoint'|'SIFT'), framesPerSecond, coordinates ('Decimal'|'UTM 43N')`.

## Maps
| Method | Path | Notes |
|---|---|---|
| GET | `/maps` | list (newest first) with live `progress`, `stage`, `stageLabel`, `usedBy` |
| GET | `/maps/{id}` | one map |
| POST | `/maps/upload?name=&filename=` | raw GeoTIFF body → 201 map (`preparing`); 422 not a TIFF / no georeference / too large; 409 duplicate name |
| POST | `/maps/{id}/upload?filename=` | upload again (only `failed` maps) |
| POST | `/maps/download` | `{name, resolution: 0.3|0.5|1, bounds:{north,south,west,east}}` or `{…, polygon:[{lat,lng}…]}` → 201 |
| POST | `/maps/estimate` | same body → `{areaKm2, widthKm, heightKm, zoom, imageryResolution, imageryTiles, mapTiles, widthPx, heightPx, sizeMb}` |
| POST | `/maps/{id}/retry` | prepare a failed map again (downloads, or uploads whose file is still there) |
| PATCH | `/maps/{id}` | `{name}` |
| DELETE | `/maps/{id}` | 409 while a simulation processes on it |
| GET | `/maps/{id}/preview.jpg`, `/thumb.jpg` | images (URLs in the record carry `?v=` for caching) |
| GET | `/maps/{id}/tiles` | tile grid + every tile (row, col, x, y, w, h, lat, lng, geotransform) |
| GET | `/maps/{id}/tiles/{row}/{col}.jpg` | one tile |
| GET | `/maps/{id}/file` | the stored EPSG:3857 GeoTIFF (download) |

## Videos and GPS logs
| Method | Path | Notes |
|---|---|---|
| GET | `/videos` | videos on the workstation (`usedBy`) |
| POST | `/videos/upload?filename=` | raw MP4/MOV (≤ 8 GB) → probe with OpenCV; 422 unreadable |
| GET | `/videos/{id}` | record |
| GET | `/videos/{id}/stream` | file with HTTP Range (seeking in `<video>`) |
| GET | `/videos/{id}/frame.jpg?t=&w=` | one frame (poster / fallback preview) |
| DELETE | `/videos/{id}` | 409 if a simulation uses it |
| POST | `/gpslogs/upload?filename=` | `.srt` (DJI, all formats) or `.csv` (t, lat, lon) → `{id, points, rateHz, durationSeconds, start}` |
| GET | `/gpslogs`, `/gpslogs/{id}`, `/gpslogs/{id}/track` | list, record, `{path:[[lat,lng]…], times}` |
| DELETE | `/gpslogs/{id}` | 409 if used |

## Simulations
Body `SimulationIn`: `{name, mapId, videoId, gpsLogId|null, altitude (20–500), fov (30–150), points:[{id, type:
'start'|'checkpoint'|'destination', lat, lng}], start: bool}`. Route = start, ≤ 8 checkpoints, destination.
With `start: true` the map must be ready, every point inside the map and the route ≥ 50 m.
| Method | Path | Notes |
|---|---|---|
| GET | `/simulations` | list with live `progress`, `stage`, `queuePosition` |
| GET | `/simulations/{id}` | record |
| POST | `/simulations` | create (draft, or start processing with `start: true`) → 201 |
| PUT | `/simulations/{id}` | change inputs (409 while processing); `start: true` re-runs |
| PATCH | `/simulations/{id}` | `{name}` |
| DELETE | `/simulations/{id}` | cancels processing, removes results |
| POST | `/simulations/{id}/run` | start/re-run with the stored inputs and the **current settings** (snapshot) |
| POST | `/simulations/{id}/cancel` | back to draft immediately |
| GET | `/simulations/{id}/progress?since=n` | live: `stage, progress, stages[{key,title,detail,state,seconds,from,to}], frames, totalFrames, fps, elapsed, remaining, lastFrame, attempt{n, frame, t, accepted, inliers, matches, lines[[x1,y1,x2,y2,inlier]], kind, reason, tile}, track (points after index n), trackLength, logs, queuePosition`; finished runs: `{finished: true, stages, summary}` |
| GET | `/simulations/{id}/live/frame.jpg`, `/live/tile.jpg` | images of the latest attempt |
| GET | `/simulations/{id}/report` | report JSON (03-pipeline.md) |
| GET | `/simulations/{id}/track` | `{step, frames[…], attempts[…]}` |
| GET | `/simulations/{id}/frames/{k}.jpg` | analysed frame thumbnail |
| GET | `/simulations/{id}/track.csv`, `/track.kml` | downloads |
| GET | `/simulations/{id}/export` | report + inputs + settings as a JSON attachment |

## Example (PowerShell, curl.exe)
```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/videos/upload?filename=DJI_0412.MP4" --data-binary "@D:\videos\DJI_0412.MP4" -H "Content-Type: application/octet-stream"
```
A whole scenario from the command line: `backend/tools/run_scenario.py` (06-testing.md).
