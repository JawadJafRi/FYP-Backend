# 01 — Project overview

Source: *FYP_Project_Plan22.docx* — "GPS-Denied Vision-Based Map-Following Drone, Project Plan and Technical
Design", prepared by Abu Rehan, September 2026. Domain: computer vision, UAV navigation, geospatial localization.

## Problem
Drones depend on GPS, which can be weak, blocked or jammed. Question: can a drone know where it is and whether it
is on the right route using only its camera and an offline map?

## Solution (software only, on pre-recorded video — supervisor's guidance)
Inputs: pre-recorded downward drone video, an offline georeferenced satellite map, ordered checkpoints + destination.
Outputs: position on the map, on/off-route status, cue (LEFT / RIGHT / FORWARD / STOP), checkpoint events,
split-screen display, validation report. Recorded GPS is ground truth only — never an input.

Core idea: fast relative tracking every frame (visual odometry) corrected by an absolute map fix every N frames
(SuperPoint + LightGlue against map tiles), fused by a Kalman filter.

## Modules (plan §5) and where they live
| | Plan says | Implemented as |
|---|---|---|
| **M1** Offline map & route | GeoTIFF from QGIS at 0.3–0.6 m/px; tiles 512×512 px, 50 % overlap, each with its geotransform; checkpoints.json | Upload any georeferenced GeoTIFF **or** select an area on a live satellite map (Esri World Imagery, downloaded by the backend). Stored as EPSG:3857; tiles + `tiles.json` with geotransforms. Route is edited in the web app. |
| **M2** Coarse retrieval | DINOv2 + GeM per tile, FAISS, top-5; after first fix restrict to ~300 m | timm DINOv2 ViT-S/14, masked GeM, FAISS `IndexFlatIP` for global search, numpy for radius-restricted search. Frames are rendered north-up at tile scale before describing. |
| **M3** Fine localization | Scale frame by altitude/FOV, rotate north-up (or test 0/90/180/270), match, MAGSAC++, accept if inliers ≥ 30 | SuperPoint (or SIFT) + LightGlue, MAGSAC++, sanity checks; aligned-crop fix while tracking, rotation/scale search for first fix and re-localization. |
| **M4** Tracking | Frame-to-frame homography, Kalman [x,y,vx,vy]: predict with VO every frame, update with fix every 5–10 frames | Lucas–Kanade optical-flow homography (LightGlue fallback), Kalman with VO displacement as control input, map fix as measurement, outlier gate. |
| **M5** Route monitor | d (cross-track), θ (heading error); CP reached < 20 m; FORWARD ±15°; RIGHT/LEFT; STOP < 20 m of destination; OFF-ROUTE d > 30 m for 3 s; 1 s hysteresis; low confidence | Exactly these rules, all thresholds from Settings; plus missed-checkpoint detection, replanned straight path after off-route, episodes for the report. |
| **M6** YOLO obstacles | Optional advisory | Not implemented (optional in the plan). |
| **M7** Split screen | PySide6 window: video + map + status bar | Implemented as the web app's Navigation (replay) screen and Processing screen. |

## Evaluation targets (plan §8)
| Metric | Target | Where it is measured |
|---|---|---|
| Localization error | median < 25 m vs GPS | report `gps.median` ("Position accuracy" check) |
| Localization rate | > 70 % accepted fixes | report `metrics.mapFixRate` (accepted / attempted) |
| Drift reduction | with vs without fixes | ablation: Settings → map fix every 1 / 5 / 10 |
| Checkpoint accuracy | > 90 % | report checkpoints (reached / missed) |
| Speed | ≥ 5 FPS on GPU | `metrics.processingFps` (≈2 fps on the CPU laptop) |
Ablations in the plan: SuperPoint vs SIFT (+LightGlue) → Settings → Matcher; with/without retrieval; N = 1, 5, 10.

## Default thresholds (Settings page, stored by the backend)
checkpoint radius 20 m · off-route distance 30 m · forward tolerance 15° · destination radius 20 m ·
cue hold 1 s · off-route time 3 s · map fix every 5 frames · minimum inliers 30 · search radius 300 m ·
tiles compared 5 · keypoints 2048 · matcher SuperPoint · frames analysed 2 per second of video.

## Coordinate conventions (plan §4.6)
UTM zone 43N (EPSG:32643) for Islamabad/Rawalpindi; distances and bearings in UTM metres; headings in
degrees clockwise from north.
