"""Fill a running workstation with demo data through the API:

  1. the Islamabad map from the FYP Test folder (uploaded and prepared like any GeoTIFF)
  2. a synthetic drone flight along a 3-checkpoint route (video + DJI-style GPS log)
  3. a simulation of that flight, processed end to end
  (--crossdate) 4. a harder flight rendered from 2022 imagery with a 70 m detour

  .venv/Scripts/python.exe tools/seed_demo.py                      (backend on http://127.0.0.1:8000)
  .venv/Scripts/python.exe tools/seed_demo.py --crossdate --map "D:/FYP Test/data/maps/isb.tif"
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from make_synthetic_flight import main as make_flight  # noqa: E402
from run_scenario import main as run_scenario  # noqa: E402

WAYPOINTS = ["33.7120,73.0470", "33.7140,73.0495", "33.7160,73.0480", "33.7170,73.0510"]
MAP_NAME = "Islamabad F-7 / F-8"


def get(api, path):
    with urllib.request.urlopen(api + path, timeout=60) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8000/api")
    ap.add_argument("--map", default="D:/FYP Test/data/maps/isb.tif")
    ap.add_argument("--map-2022", default="D:/FYP Test/data/maps/isb_2022.tif")
    ap.add_argument("--crossdate", action="store_true", help="also run the harder cross-date flight (slow on a CPU)")
    args = ap.parse_args()
    try:
        info = get(args.api, "/health")
    except (urllib.error.URLError, OSError):
        raise SystemExit(f"The backend is not running at {args.api}. Start it first (backend/run.ps1).")
    work = Path(info["storage"]) / "demo"
    work.mkdir(parents=True, exist_ok=True)

    # 1. the map
    maps = {m["name"]: m for m in get(args.api, "/maps")}
    if MAP_NAME not in maps:
        print(f"uploading {args.map} ...")
        req = urllib.request.Request(f"{args.api}/maps/upload?name={urllib.parse.quote(MAP_NAME)}&filename=isb.tif",
                                     data=Path(args.map).read_bytes(), method="POST",
                                     headers={"Content-Type": "application/octet-stream"})
        with urllib.request.urlopen(req, timeout=600) as r:
            m = json.loads(r.read())
    else:
        m = maps[MAP_NAME]
    while m["status"] == "preparing":
        print(f"  preparing map: {m.get('stage')} {m.get('progress', 0):.0f}%")
        time.sleep(5)
        m = get(args.api, f"/maps/{m['id']}")
    if m["status"] != "ready":
        raise SystemExit(f"map preparation failed: {m.get('note')}")
    print(f"map ready: {m['tiles']} tiles, {m['resolution']} m/px")

    # 2-3. the easy flight
    easy = work / "f7_route"
    if not (easy / "route.json").exists():
        make_flight(["--map", args.map, "--waypoints", *WAYPOINTS, "--speed", "14", "--start-error", "15",
                     "--out", str(easy)])
    run_scenario(["--api", args.api, "--flight", str(easy), "--map-id", m["id"], "--name", "Demo · F-7 checkpoint route"])

    # 4. the hard one
    if args.crossdate:
        hard = work / "crossdate_detour"
        if not (hard / "route.json").exists():
            make_flight(["--map", args.map_2022, "--waypoints", *WAYPOINTS, "--speed", "14", "--start-error", "15",
                         "--detour", "2:70", "--seed", "1", "--out", str(hard)])
        run_scenario(["--api", args.api, "--flight", str(hard), "--map-id", m["id"],
                      "--name", "Demo · 2022 imagery with a 70 m detour"])


if __name__ == "__main__":
    main()
