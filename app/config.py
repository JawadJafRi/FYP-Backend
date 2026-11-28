"""Paths, limits and constants shared by the whole backend.

Everything that is stored on disk lives under STORAGE (default: backend/storage).
Set the AERONAV_STORAGE environment variable to use another folder (the tests do this).
"""
import os
from pathlib import Path

APP_NAME = "AERONAV workstation"
VERSION = "1.0.0"

ROOT = Path(__file__).resolve().parents[1]  # D:/FYP/backend
STORAGE = Path(os.environ.get("AERONAV_STORAGE", ROOT / "storage")).resolve()

DB_PATH = STORAGE / "aeronav.db"
MAPS_DIR = STORAGE / "maps"            # maps/<id>/map.tif, preview.jpg, thumb.jpg, tiles/, index/
VIDEOS_DIR = STORAGE / "videos"        # videos/<id>.<ext>
GPS_DIR = STORAGE / "gpslogs"          # gpslogs/<id>.<ext> + <id>.json (parsed points)
SIMS_DIR = STORAGE / "simulations"     # simulations/<id>/track.json, report.json, frames/, live/
TILE_CACHE = STORAGE / "tilecache"     # cached Esri imagery tiles (basemap + map downloads)
UPLOAD_TMP = STORAGE / "tmp"

for _d in (MAPS_DIR, VIDEOS_DIR, GPS_DIR, SIMS_DIR, TILE_CACHE, UPLOAD_TMP):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- M1 map database
TILE_SIZE = 512                # px, as in the project plan (5.1)
TILE_STRIDE = 256              # 50 % overlap
PREVIEW_MAX_SIDE = 2048        # preview image shown by the front-end
THUMB_MAX_SIDE = 480
MAX_MAP_PIXELS = 400_000_000   # bigger maps do not fit comfortably in memory
MIN_AREA_KM2 = 0.1             # limits for an area selected on the satellite map
MAX_AREA_KM2 = 25.0
DOWNLOAD_RESOLUTIONS = (0.3, 0.5, 1.0)  # m/px offered by the front-end
MAX_DOWNLOAD_MISSING = 0.05    # fail a download when more than 5 % of imagery tiles are missing

# ---------------------------------------------------------------- uploads
MAX_VIDEO_BYTES = 8_000_000_000
MAX_MAP_BYTES = 4_000_000_000
MAX_GPS_BYTES = 200_000_000
VIDEO_EXTENSIONS = {".mp4", ".mov"}
MAP_EXTENSIONS = {".tif", ".tiff"}
GPS_EXTENSIONS = {".srt", ".csv"}

# ---------------------------------------------------------------- online services
ESRI_TILE_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
# A generic client name: no personal details are ever sent to outside services.
USER_AGENT = "aeronav-workstation/1.0 (academic final-year project)"
IMAGERY_CREDIT = "Esri, Maxar, Earthstar Geographics, and the GIS User Community"

# ---------------------------------------------------------------- processing
DEVICE = os.environ.get("AERONAV_DEVICE")  # e.g. "cuda" or "cpu"; default: cuda when available
PROCESS_MAX_SIDE = 1280        # frames are downscaled to this long side before processing
FRAME_THUMB_WIDTH = 480        # analysed-frame thumbnails kept for the replay screen
