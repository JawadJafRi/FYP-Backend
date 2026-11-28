# 03 — Processing pipeline (M1–M5) in detail

## M1 — map preparation (`core/mapprep.py`, run by the map worker)
1. **Upload**: `inspect_upload` rejects files without CRS/geotransform ("No georeference in file…"),
   > 400 MP, < 256 px, or outside ±85° lat. Then `normalize`: any band layout (RGB, RGBA, grey, palette,
   uint16 → percentile stretch) → RGB uint8; if CRS ≠ EPSG:3857 or the geotransform is rotated it is warped
   to EPSG:3857 (`calculate_default_transform`, bilinear). Result `map.tif`.
   **Download**: zoom = coarsest Esri zoom with ground resolution ≤ requested × 1.05 (0.5 m/px → z18 at
   Islamabad, 0.3 → z19, 1 → z17); tiles fetched with 6 threads (cache `tilecache/`), stitched, then the
   exact lat/lon box is resampled to exactly the requested m/px (`geo.resample_box`, anti-aliased).
   Fails when > 5 % of tiles are missing. Area limits 0.1–25 km². Polygon selections are downloaded as
   their bounding box (the polygon area is reported).
2. `GeoMap` (in memory + 4-level pyramid) → `make_previews` (preview ≤ 2048 px, thumb ≤ 480 px, both the whole
   extent so lat/lon ↔ preview pixels is exact Mercator maths).
3. `cut_tiles`: 512 px tiles, stride 256 (50 % overlap), last row/column flush with the edge; each tile has
   row, col, x, y, centre lat/lng and its own geotransform (`tiles.json`).
4. `build_index`: DINOv2 + GeM descriptor per tile (batches of 16, ~56 ms/tile on the CPU) → `descriptors.npy`
   and `index.faiss`. If DINOv2 cannot load, the map is still ready with a note and retrieval falls back to
   "nearest tiles".
Progress split: upload 0–10 read, 10–30 tiles, 30–100 index; download 0–45 imagery, 45–60 tiles, 60–100 index.

## M2 — retrieval (`core/retrieval.py`)
- Model: timm `vit_small_patch14_dinov2.lvd142m`, input 224 px → 16×16 patch tokens (384-d).
- Descriptor: GeM (p = 3) over patch tokens, L2-normalised. Optional **mask**: only patches ≥ 60 % valid are
  pooled (used for rotated frames so black corners do not count).
- Frame query: the frame is rendered **north-up at tile scale** (`north_up_view`: 224 px covering 512 map px,
  using the current pose, or guessed poses at 0/90/180/270° and the altitude/FOV scale before the first fix).
- `TileIndex.search(q, k, center_px, radius_px)`: restricted search near an estimate (numpy) or global (FAISS);
  several query rows (rotations) → best similarity per tile; the winning rotation is used as a heading hint.

## M3 — fine localization (`core/localizer.py`, `core/matcher.py`)
- Features: SuperPoint (default) or SIFT, `keypointsPerFrame` max; matcher LightGlue; MAGSAC++ homography
  (3 px). Working frame long side 320–768 px chosen so map and frame resolutions match.
- **Aligned-crop map fix** (`map_fix`): crop the map around the predicted pose with the same rotation and
  scale as the frame (margin 1.5 × footprint, grows 25 % per consecutive failure up to 3 ×), match, accept when
  inliers ≥ `minimumInliers`, inlier hull ≥ 8 % of the frame and the pose is sane (no fold/mirror, aspect,
  scale within 1.8× of the prediction).
- **Search** (`search`): for each footprint × candidate area (retrieval order) × heading, match a rotated frame
  view against a map crop of (footprint + 512 px); the first candidate with enough inliers is **refined** by an
  aligned-crop fix before it is accepted.
- Every attempt returns an `Attempt` with images and up to 60 match lines (≈85 % inliers, 15 % rejected) for
  the processing screen.

## M4 — tracking (`core/odometry.py`, `core/kalman.py`)
- VO: Shi–Tomasi corners + pyramidal Lucas–Kanade (forward–backward check < 1 px) on a 640 px grey frame →
  MAGSAC++ homography current → previous (≥ 40 inliers). If that fails, SuperPoint+LightGlue between the
  two frames. Pose prediction `H_pred = H @ H_vo` (rejected if not sane).
- Kalman state [x, y, vx, vy] in UTM metres:
  - predict with VO: position += Δ (VO displacement), velocity = Δ/dt, noise σ = 0.2 + 3 % |Δ| + 0.4 % footprint;
  - predict without VO: constant velocity, white-acceleration noise (σa = 2 m/s²), and the pose is shifted to
    the predicted position so the next crop is centred correctly;
  - update with a map fix: σ_fix = max(2 m, gsd × 6 × √(30/inliers)), Joseph form;
  - gate: a tracking fix with Mahalanobis² > 40 is rejected as an outlier (at most twice in a row); search fixes
    after a long gap re-initialise the filter.

## The per-frame loop (`core/pipeline.py`, plan Figure 2)
Frames are sampled every `1 / framesPerSecond` s of video and downscaled to ≤ 1280 px.
```
INIT (no position yet): every frame first passes video.view_check() — a 4×4 texture/brightness grid; frames
    with bright flat cells in the top half (sky / horizon: camera not pointing down) or > 60 % flat cells
    (blur, fog, water) are SKIPPED without a search and without using up a try.
    first-fix search on the first usable frame, then after 2, 3, 5, 10, 20 s more (max 6 tries):
    searches use at most 1024 keypoints on a CPU (configured number on a GPU) — tracking keeps the setting;
    progress inside the search is reported (search {attempt, tried, total, best}) and moves the bar in 2–8 %.
    candidates = top-k tiles near the route START within searchRadius (DINOv2, 4 rotations),
    headings in 30° steps ordered from the rotation hint, footprints = f0, f0/1.4, f0×1.4
    where f0 = 2·altitude·tan(FOV/2) · w/√(w²+h²)   (FOV is the DIAGONAL field of view);
    tries 1 and 3 also search the best tiles of the WHOLE map.
TRACK:
    VO → Kalman predict
    map-fix frame?  every mapFixEvery frames, plus one immediate retry after a failure:
        M2: rank tiles near the prediction (searchRadius); M3: aligned crop at the predicted pose;
        after ≥ 2 failures (at most every 8 s): match the retrieved tiles with headings ±30°.
        accepted → Kalman update (status MAP) ; else LOW CONFIDENCE, keep the prediction (status VO / LOST)
    no fix for > 10 s → re-localization search (radius searchRadius + 15 m/s × gap, ≤ 3×; all headings
    if VO also broke), at most every 10 s.
    M5 route monitor on the fused position, heading = course over ground (≥ 1 m/s) else camera heading.
    confidence: high (fix now / recently) · low (≥ 2 failed attempts) · lost (no fix for > max(10 s, 3N frames)).
```
Per-frame record (`track.json` → `frames`): `k, t, st (INIT|MAP|VO|LOST), lat, lng, sig (1σ m), inl, vo,
hdg (camera, true °), crs (course, true °), spd, fp (footprint m), conf, cue, th (heading error),
xte (cross-track m), off, nx (next point index), dn (m to next), rem (m left), rp (replanned segment),
ev (events), gerr (m vs GPS), att, ps (s)`. `attempts`: `t, k, accepted, inliers, kind, reason, rank`.

Stages reported to the UI: prepare 0–2 %, find 2–8 %, localize 8–94 % (per frame), fuse 94–97 %, decide 97–100 %.

## M5 — route monitor (`core/route.py`)
Points: start, checkpoints (≤ 8), destination; all in UTM grid metres.
1. Within `destinationRadius` of the destination → **STOP** (pending checkpoints become *missed*).
2. Within `checkpointRadius` of the next checkpoint → *reached* (offset = closest approach while inside);
   reaching a later checkpoint first marks the skipped ones *missed*.
3. Cross-track d = distance to the active leg (and the previous leg just after a point).
   d > `offRouteDistance` for ≥ `offRouteTime` s → OFF-ROUTE alert, a straight "replanned" path to the next point.
   The episode ends when d is back under the limit or the next point is reached (recovered), or at the end
   of the video (not recovered).
4. θ = wrap180(bearing to next point − heading): |θ| ≤ `forwardTolerance` FORWARD, θ > 0 RIGHT, θ < 0 LEFT.
5. Hysteresis: a new cue replaces the old one only after `cueHoldTime` s.
At the end: unreached points → missed (with closest approach), open episode → not recovered.

## Report (`core/report.py`)
Checks: destination reached (≤ radius) · all checkpoints reached in order · recovered from every deviation ·
position accuracy (median GPS error ≤ 25 m; *not measured* without a GPS log).
Gaps without map fixes longer than max(10 s, 3N frames) are intervals of kind **odometry** (≥ 80 % VO frames and
σ ≤ 25 m — tracking continued) or **lost**.
Result: **lost** if no first fix, or the run ends inside a *lost* interval without reaching the destination;
**validated** if every measured check passes; otherwise **failed**.
Stats: checkpoints, destination error, lost localization / max off route / odometry only, median position error,
map fix rate (accepted / attempted) + processing fps. Charts: GPS error over time (validated with GPS) or
inliers per attempt with the minimum line (otherwise), shaded deviations (orange), odometry gaps (blue),
lost intervals (red). Paths: planned, flown [lat,lng,status], GPS, replanned segments, lostAt.
