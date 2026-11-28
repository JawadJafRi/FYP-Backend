"""Drive one end-to-end scenario through the running API and print the report.

Uploads a flight made by make_synthetic_flight.py (video + SRT GPS log + route.json), creates a
simulation on an existing map, runs it, waits and prints the result.

  .venv/Scripts/python.exe tools/run_scenario.py --flight storage/synth/easy --map-id <map id>
  .venv/Scripts/python.exe tools/run_scenario.py --flight ... --map-id ... --settings "{\"matcher\": \"SIFT\"}"
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def call(api, method, path, body=None, raw=None):
    data, headers = None, {}
    if body is not None:
        data, headers = json.dumps(body).encode(), {"Content-Type": "application/json"}
    if raw is not None:
        data, headers = raw, {"Content-Type": "application/octet-stream"}
    req = urllib.request.Request(api + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            text = r.read()
            return json.loads(text) if text else None
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{method} {path} -> {e.code}: {e.read().decode()[:400]}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8000/api")
    ap.add_argument("--flight", required=True)
    ap.add_argument("--map-id", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--settings", default=None, help="JSON with settings to change before the run")
    ap.add_argument("--no-gps", action="store_true")
    ap.add_argument("--no-wait", action="store_true")
    args = ap.parse_args(argv)
    f = Path(args.flight)
    route = json.loads((f / "route.json").read_text())
    if args.settings:
        call(args.api, "PUT", "/settings", {**call(args.api, "GET", "/settings"), **json.loads(args.settings)})
    v = call(args.api, "POST", "/videos/upload?filename=flight.mp4", raw=(f / "flight.mp4").read_bytes())
    g = None if args.no_gps else call(args.api, "POST", "/gpslogs/upload?filename=flight.SRT",
                                      raw=(f / "flight.SRT").read_bytes())
    sim = call(args.api, "POST", "/simulations", dict(
        name=args.name or f.name, mapId=args.map_id, videoId=v["id"], gpsLogId=g["id"] if g else None,
        altitude=route["altitude"], fov=route["fov"], points=route["points"], start=True))
    print("started", sim["id"], sim["status"], sim.get("stage"))
    if args.no_wait:
        return sim["id"]
    last = None
    while True:
        p = call(args.api, "GET", f"/simulations/{sim['id']}/progress")
        if p.get("finished") or p.get("status") != "processing":
            break
        line = f"{p.get('stage')} {p.get('progress', 0):.0f}% frames {p.get('frames')}/{p.get('totalFrames')}"
        if line != last:
            print(line, flush=True)
            last = line
        time.sleep(5)
    s = call(args.api, "GET", f"/simulations/{sim['id']}")
    print("status:", s["status"], "| note:", s.get("note"))
    if s.get("hasResults"):
        r = call(args.api, "GET", f"/simulations/{sim['id']}/report")
        print(r["title"], "-", r["message"])
        for st in r["stats"]:
            print(f"  {st['label']}: {st['value']} {st['unit']}  ({st.get('note')})")
        for c in r["checks"]:
            print(f"  [{'x' if c['passed'] else ' ' if c['passed'] is False else '-'}] {c['title']}: {c['detail']}")
        m = r["metrics"]
        print(f"  fixes {m['mapFixesAccepted']}/{m['mapFixAttempts']}, median inliers {m['medianInliers']}, "
              f"{m['processingFps']:.2f} fps, gps {r['gps']}")
    return sim["id"]


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
