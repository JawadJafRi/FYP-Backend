# 05 — Front-end (`D:\FYP\Web Frontend`)

React 18 + Vite 5 + React Router 6 + lucide-react, plain CSS with theme variables (dark/light).
Designed from the slides in `AERONAV_Presentation_1.pptx`; `AUDIT.md` lists the original UI audit (written
when the app still ran in demo mode — the backend replaced every simulated part listed there).
Run: `npm install` once, `npm run dev` (port 5173; `/api` proxied to `AERONAV_API` or `http://127.0.0.1:8000`).

## Data flow
| File | Role |
|---|---|
| `src/api/client.js` | `api.get/post/put/patch/del`, `uploadFile(path, file, onProgress)` (XHR, raw body), `apiUrl` |
| `src/api/useResults.js` | `useSimulationResults(sim, {withTrack})` → `{report, track}` of a finished run (cached per run) |
| `src/context/DataContext.jsx` | maps, simulations, videos, settings (as strings for forms), backend health; polling 2 s / 10 s; actions `uploadMap, downloadMap, renameMap, deleteMap, retryMap, uploadVideo, uploadGpsLog, renameSimulation, deleteSimulation, saveSettings`; toasts when work finishes |
| `src/context/SimulationContext.jsx` | open simulation (`activeId`) + `draft` {name, video, altitude, fov, gpsLog, mapId, points}; kept in sessionStorage; `startNew, open, updateDraft, startProcessing (POST/PUT start:true), cancelProcessing` |
| `src/data/defaults.js` | fallback settings, limits (altitude 20–500, FOV 30–150, 8 checkpoints), placeholder frame |

## Map maths (`src/utils/geo.js`)
`mapImage(map)` → `{src, width, height, bounds}` of the preview. `toImagePoint / toLatLng` use **Mercator** for
latitude (exact because previews are EPSG:3857). `fitView(image, points)` → `{focus, zoom}` that shows a route.
`defaultRoutePoints(map)`, `distanceInMeters`, `routeLength`, `bearing`, `latLngToUtm`, `formatCoordinates`,
`estimateMap` (same tile formula as the backend), `worldPixel / worldToLatLng` (slippy-map tiles),
`polygonAreaKm2`.

## Components
- `components/map/MapView.jsx` — preview image as SVG with zoom (buttons + wheel), drag-to-pan, click vs drag
  detection (`onMapMouseDown` returning `true` = the page handles the drag, e.g. moving a route point).
- `components/map/RouteOverlay.jsx` — planned route, flown path, replanned segments, GPS path, markers
  (`pointStatus` reached/missed), drone position with heading, "localization lost" label. All inputs in lat/lng.
- `components/map/SatelliteMap.jsx` — slippy map of `/api/basemap` tiles for *Select area* (Move / Rectangle /
  Polygon modes, wheel zoom, overlay callback with `project(latlng)`).
- `components/ui/MapThumb.jsx` — map thumbnail or placeholder; `preparationText(map)`.
- `components/ui/LineChart.jsx` — accepts `xs` (time positions) and several `shades`.
- `components/layout/DemoBadge.jsx` — now the **workstation status** badge (online CPU/GPU, offline, connecting).

## Pages
| Route | Uses |
|---|---|
| `/` Dashboard | stats from simulations/maps, continue card (route preview on the real map), recent runs |
| `/maps` | cards with thumbnails, live preparation stage/progress, filters |
| Upload GeoTIFF panel | header read in the browser (instant check), XHR upload with progress, live stages, preview when ready |
| `/maps/select` | live satellite map, place search (`/api/geocode`), rectangle/polygon, saved areas layer, `/maps/estimate`, `/maps/download` |
| `/maps/:id` | preview + real tile grid (hover shows the real tile image), details, index info, retry / upload again |
| `/simulation/video` (1) | upload video (progress), videos on the workstation, flight details, GPS log upload |
| `/simulation/route` (2) | ready maps, route editing on the map preview (click add, drag move, pan), start / run again |
| `/simulation/processing` (3) | polls `/progress` every second: stages, frames, fps, time left, current frame vs map with real match lines, minimap track, cancel |
| `/simulation/navigation` (4) | replay: video (or analysed-frame thumbnails when the codec cannot play) synced to the track, live cue, next maneuvers, off-route/next/left stats, event timeline |
| `/simulation/report` (5) | report title/message/stats/checks, chart, map with all paths, export |
| `/projects`, `/projects/:id` | list, detail with checkpoint times, inputs + settings used, exports (JSON/CSV/KML), rename, delete |
| `/settings` | saved on the backend (theme stays in the browser) |

Step locking: `SimulationLayout.furthestStep` (video → route → processing → navigation/report when finished);
it waits for the first data load before redirecting.
