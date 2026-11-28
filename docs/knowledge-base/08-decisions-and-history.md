# 08 — Decisions, history, known limits, next steps

## Key decisions (and why)
| Decision | Why |
|---|---|
| Python **FastAPI** backend, SQLite JSON documents, two worker threads | The vision stack is Python; one local user; no extra services to install. |
| Every map normalised to **EPSG:3857 north-up** | One CRS for tiles, crops and the browser (Mercator maths is exact); handles UTM / lat-lon / rotated uploads. |
| DINOv2 via **timm** (safetensors) instead of `torch.hub` | `torch.hub.load(..., trust_repo=True)` executes remote repo code and was blocked; timm gives the same ViT-S/14 LVD-142M weights. |
| **Masked GeM** and north-up frame views at tile scale | Retrieval compares like with like (scale and rotation), black corners excluded. |
| Tracking fix = **aligned map crop** at the predicted pose (from FYP Test), retrieval ranks tiles each fix and drives the fallback search | Far more accurate and faster than matching fixed tiles; keeps the plan's M2 → M3 structure. |
| VO with **Lucas–Kanade** optical flow, LightGlue only as fallback | ~20 ms per frame on CPU instead of ~1 s. |
| Kalman with VO displacement as **control input** | Matches the plan text ("predict with odometry, update with fix"); uncertainty grows with drift. |
| Decisions use **course over ground**; FOV treated as **diagonal** | Plan: heading error w.r.t. direction of travel; DJI specs quote diagonal FOV. |
| Map fix retry: one immediate retry, then every N frames; candidate search ≤ every 8 s; re-localization ≤ every 10 s | Retrying every frame made cross-date runs 2.5× slower without better results. |
| Gaps without fixes classified **odometry** vs **lost** | "Localization lost" was misleading when VO kept the error < 8 m. |
| Raw-body uploads | Streams 8 GB videos; XHR gives upload progress. |
| `runId` on records | Prevents a cancelled job from overwriting a newer state. |
| Wizard state in sessionStorage | A reload on step 4/5 keeps the open simulation. |

## Change log
**2026-11-25 — backend built and front-end connected (this knowledge base written).**
- New `backend/` (all of M1–M5, REST API, jobs, tests, tools). Reused/adapted from `D:\FYP Test\vloc`:
  `GeoMap`, crop maths, `Matcher`, localizer geometry and search.
- Front-end: demo data (`mockData.js`, `utils/flight.js`) removed; every page now uses the API; new
  `SatelliteMap`, `MapThumb`, `api/client.js`, `api/useResults.js`; MapView got per-map images, pan and wheel
  zoom; settings saved on the backend (+ "frames analysed per second"); workstation status badge.
- Bugs found and fixed while testing: UTM convergence sign; affine `*` deprecation; side-column cards shrinking
  (project/map detail); overlapping timeline labels; preview blur on real images; browser GeoTIFF resolution for
  EPSG:3857 (now ground metres); map-fix retries every frame (2.5× slower cross-date runs); misleading
  "Localization lost" for odometry-only gaps; finished processing screen now shows stage durations; leftover map
  folder when a map is deleted during preparation.
- Demo data seeded into `backend/storage` with `tools/seed_demo.py --crossdate` (map "Islamabad F-7 / F-8",
  "Demo · F-7 checkpoint route", "Demo · 2022 imagery with a 70 m detour").
**2026-11-25 (later) — first real video from the user ("Video Project 3", Dalian, 1920×1080, 30 fps, 47 s)
was stuck at 2 % for many minutes.** Causes: (1) its first frame is a skyline shot, and the first-fix search ran
on it (180 matches at 2048 keypoints ≈ 5–7 min per try, up to 6 tries ≈ 30 min); (2) the progress bar did not
move during searches; (3) the first downward frames are still tilted, so only the ×1.4 footprint guess matched
(the altitude, 120 m, was right: tracking measured a ~190 m footprint).
Fixes: `video.view_check` skips sky/flat frames before searching; searches use ≤ 1024 keypoints on a CPU;
live search progress (`search` in `/progress`, line under the bar); cancel is checked after every match;
tracking fps is measured from the first fix (the search no longer distorts "Speed" / "Remaining").
Result on the same video: skyline frame skipped, first fix at 0.5 s after ~2 min (61 inliers), whole run 3 min 12 s,
19/19 map fixes accepted (median 92 inliers, σ ≈ 2 m). The report said "failed" only because the destination was
placed ~53 m beyond where the flight ends (the drone turns west at 39 s) — the route, not the localization.
- Not changed on purpose: `Web Frontend/public/images/maps/*.jpg` and `map-base.jpg` (old demo pictures) are no
  longer used by the code; delete them if you want a cleaner folder (`drone-frame.jpg` is still used).

**2026-11-28 — backend published** to https://github.com/JawadJafRi/FYP-Backend (private): the `backend/` folder as the repo root, with a copy of this knowledge base in `docs/knowledge-base/` and a repo-level `CLAUDE.md`. `storage/` and `.venv/` are not in git (data and environment are recreated with `setup.ps1` / `tools/seed_demo.py`).

## Known limits
- M6 (YOLO obstacle advisories) not implemented (optional in the plan).
- Processing does not resume after a backend restart (the run becomes a draft with a note).
- One simulation and one map preparation at a time (by design for one GPU/CPU).
- Only tested on synthetic flights rendered from satellite imagery (same date and 2022 imagery); real footage
  adds lens distortion, oblique views and lower altitude. Tilted frames are not rectified (no gimbal data).
- `FOV` is taken as diagonal; if a camera spec gives horizontal FOV, enter the matching diagonal value.
- No authentication: keep the backend bound to 127.0.0.1.

## Next steps (suggested)
1. Run on the supervisor's real drone video + SRT and tune `minimumInliers`, keypoints, frames per second.
2. Ablation runs for the report: SuperPoint vs SIFT, N = 1/5/10, with/without retrieval (compare
   `metrics` in exported reports).
3. Optional M6: YOLOv8n advisories on the replay screen.
4. Optional: resume interrupted runs; GPU timing for the ≥ 5 FPS target.
