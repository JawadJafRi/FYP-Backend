"""API integration tests: maps, videos, GPS logs, settings, simulations — and one full end-to-end run.

The end-to-end test renders a synthetic flight from a crop of the FYP Test map
(D:/FYP Test/data/maps/isb.tif, or AERONAV_TEST_MAP) and is skipped when that file is missing.
Set AERONAV_NETWORK_TESTS=1 to also download a small area of satellite imagery.
"""
import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, calculate_default_transform, reproject

from conftest import FYP_TEST_MAP

HAVE_MAP = FYP_TEST_MAP.exists()
CENTER = (33.7140, 73.0490)  # lat, lon inside the FYP Test map


def wait_for(client, path, done, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        doc = client.get(path).json()
        if done(doc):
            return doc
        time.sleep(1.0)
    raise AssertionError(f"timeout waiting for {path}: {doc}")


@pytest.fixture(scope="session")
def map_crop(storage):
    """A 1600 x 1600 px EPSG:3857 crop of the FYP Test map around CENTER (or a textured synthetic map)."""
    path = storage / "fixtures" / "crop.tif"
    path.parent.mkdir(parents=True, exist_ok=True)
    if HAVE_MAP:
        from app.core.geo import GeoMap
        g = GeoMap(FYP_TEST_MAP, levels=1)
        cx, cy = g.lonlat_to_px(CENTER[1], CENTER[0])
        x0, y0 = int(cx) - 800, int(cy) - 800
        img = cv2.cvtColor(g.img[y0:y0 + 1600, x0:x0 + 1600], cv2.COLOR_BGR2RGB)
        t = g.transform @ rasterio.Affine.translation(x0, y0)
    else:
        rng = np.random.default_rng(1)
        img = cv2.resize(rng.integers(0, 255, (200, 200, 3), np.uint8), (1600, 1600), interpolation=cv2.INTER_CUBIC)
        from app.core.geo import merc_from_lonlat
        mx, my = merc_from_lonlat(CENTER[1], CENTER[0])
        t = from_origin(mx - 480, my + 480, 0.6, 0.6)
    with rasterio.open(path, "w", driver="GTiff", width=1600, height=1600, count=3, dtype="uint8",
                       crs="EPSG:3857", transform=t) as ds:
        ds.write(img.transpose(2, 0, 1))
    return path


def upload(client, path, url):
    return client.post(url, content=Path(path).read_bytes(), headers={"Content-Type": "application/octet-stream"})


# ================================================================ basics
def test_health_and_settings(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["device"] in ("cpu", "cuda")
    s = client.get("/api/settings").json()
    assert s["checkpointRadius"] == 20 and s["matcher"] == "SuperPoint"
    r = client.put("/api/settings", json={**s, "checkpointRadius": 999})
    assert r.status_code == 422 and "checkpointRadius" in r.json()["detail"]["errors"]
    r = client.put("/api/settings", json={**s, "checkpointRadius": "25", "keypointsPerFrame": 1024})
    assert r.status_code == 200 and r.json()["checkpointRadius"] == 25.0
    assert client.get("/api/settings").json()["keypointsPerFrame"] == 1024


# ================================================================ maps
def test_map_upload_rejects_bad_files(client, storage, map_crop):
    r = client.post("/api/maps/upload?name=x&filename=a.png", content=b"abc")
    assert r.status_code == 422 and "GeoTIFF" in r.json()["detail"]
    plain = storage / "fixtures" / "plain.tif"
    cv2.imwrite(str(plain), np.zeros((300, 300, 3), np.uint8))
    r = upload(client, plain, "/api/maps/upload?name=Plain&filename=plain.tif")
    assert r.status_code == 422 and "georeference" in r.json()["detail"].lower()
    junk = storage / "fixtures" / "junk.tif"
    junk.write_bytes(b"not a tiff at all" * 100)
    r = upload(client, junk, "/api/maps/upload?name=Junk&filename=junk.tif")
    assert r.status_code == 422
    assert client.get("/api/maps").json() == []


def test_map_upload_prepare_rename_files(client, map_crop):
    r = upload(client, map_crop, "/api/maps/upload?name=Test%20crop&filename=crop.tif")
    assert r.status_code == 201, r.text
    m = r.json()
    assert m["status"] == "preparing" and m["projection"].startswith("Web Mercator")
    m = wait_for(client, f"/api/maps/{m['id']}", lambda d: d["status"] != "preparing")
    assert m["status"] == "ready", m.get("note")
    assert m["tiles"] == 36 and m["tileGrid"]["rows"] == 6          # 1600 px -> 0, 256, ..., 1024, 1088
    assert m["index"]["vectors"] == 36 and m["index"]["model"].startswith("DINOv2")
    assert abs(m["geo"]["north"] - m["geo"]["south"]) > 0.005
    for name in ("preview.jpg", "thumb.jpg", "tiles/0/0.jpg", "tiles/5/5.jpg"):
        r = client.get(f"/api/maps/{m['id']}/{name}")
        assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    tiles = client.get(f"/api/maps/{m['id']}/tiles").json()
    assert len(tiles["tiles"]) == 36 and len(tiles["tiles"][0]["geotransform"]) == 6
    f = client.get(f"/api/maps/{m['id']}/file")
    assert f.status_code == 200 and f.content[:2] in (b"II", b"MM")
    # names are unique
    r = upload(client, map_crop, "/api/maps/upload?name=test%20CROP&filename=crop.tif")
    assert r.status_code == 409
    assert client.patch(f"/api/maps/{m['id']}", json={"name": "  "}).status_code == 422
    assert client.patch(f"/api/maps/{m['id']}", json={"name": "Islamabad crop"}).json()["name"] == "Islamabad crop"


def test_map_upload_in_utm_is_reprojected(client, storage, map_crop):
    """A GeoTIFF in UTM 43N is stored as Web Mercator, at about the same ground resolution."""
    utm_path = storage / "fixtures" / "utm.tif"
    with rasterio.open(map_crop) as src:
        tr, w, h = calculate_default_transform(src.crs, "EPSG:32643", src.width, src.height, *src.bounds)
        with rasterio.open(utm_path, "w", driver="GTiff", width=w, height=h, count=3, dtype="uint8",
                           crs="EPSG:32643", transform=tr) as dst:
            for b in range(1, 4):
                reproject(rasterio.band(src, b), rasterio.band(dst, b), resampling=Resampling.bilinear)
    m = upload(client, utm_path, "/api/maps/upload?name=UTM%20crop&filename=utm.tif").json()
    assert "UTM zone 43N" in m["projection"]
    m = wait_for(client, f"/api/maps/{m['id']}", lambda d: d["status"] != "preparing")
    assert m["status"] == "ready" and m["storedProjection"].startswith("Web Mercator")
    assert 0.45 < m["resolution"] < 0.65
    assert client.delete(f"/api/maps/{m['id']}").status_code == 204
    assert client.get(f"/api/maps/{m['id']}").status_code == 404


def test_map_download_validation_and_estimate(client):
    box = {"north": 33.7160, "south": 33.7150, "west": 73.0480, "east": 73.0490}  # ~0.01 km²
    r = client.post("/api/maps/download", json={"name": "Tiny", "resolution": 0.5, "bounds": box})
    assert r.status_code == 422 and "too small" in r.json()["detail"]
    big = {"north": 33.80, "south": 33.70, "west": 73.00, "east": 73.10}
    r = client.post("/api/maps/download", json={"name": "Huge", "resolution": 0.5, "bounds": big})
    assert r.status_code == 422 and "too large" in r.json()["detail"]
    r = client.post("/api/maps/download", json={"name": "Res", "resolution": 0.7, "bounds": box})
    assert r.status_code == 422
    r = client.post("/api/maps/download", json={"name": "Poly", "resolution": 0.5,
                                                 "polygon": [{"lat": 33.71, "lng": 73.04}, {"lat": 33.72, "lng": 73.05}]})
    assert r.status_code == 422 and "3 points" in r.json()["detail"]
    est = client.post("/api/maps/estimate", json={"name": "x", "resolution": 0.5,
                                                  "bounds": {"north": 33.72, "south": 33.71, "west": 73.04, "east": 73.05}}).json()
    assert 0.9 < est["areaKm2"] < 1.2 and est["zoom"] == 18 and est["mapTiles"] > 30


@pytest.mark.skipif(os.environ.get("AERONAV_NETWORK_TESTS") != "1", reason="downloads imagery (set AERONAV_NETWORK_TESTS=1)")
def test_map_download_from_esri(client):
    box = {"north": 33.7298, "south": 33.7268, "west": 73.0360, "east": 73.0400}
    m = client.post("/api/maps/download", json={"name": "Downloaded", "resolution": 0.5, "bounds": box}).json()
    m = wait_for(client, f"/api/maps/{m['id']}", lambda d: d["status"] != "preparing")
    assert m["status"] == "ready", m.get("note")
    assert abs(m["resolution"] - 0.5) < 0.02 and m["tiles"] >= 1


# ================================================================ videos and GPS logs
@pytest.fixture(scope="session")
def small_video(storage):
    path = storage / "fixtures" / "clip.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5, (320, 180))
    rng = np.random.default_rng(0)
    for _ in range(15):
        vw.write(rng.integers(0, 255, (180, 320, 3), np.uint8))
    vw.release()
    return path


def test_video_upload_stream_and_frames(client, storage, small_video):
    assert client.post("/api/videos/upload?filename=a.avi", content=b"x").status_code == 422
    junk = storage / "fixtures" / "junk.mp4"
    junk.write_bytes(b"\x00" * 5000)
    assert upload(client, junk, "/api/videos/upload?filename=junk.mp4").status_code == 422
    v = upload(client, small_video, "/api/videos/upload?filename=clip.mp4").json()
    assert v["width"] == 320 and v["height"] == 180 and v["fps"] == 5 and abs(v["durationSeconds"] - 3) < 0.01
    r = client.get(v["url"], headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and len(r.content) == 100
    r = client.get(f"/api/videos/{v['id']}/frame.jpg?t=1&w=160")
    assert r.status_code == 200 and cv2.imdecode(np.frombuffer(r.content, np.uint8), 1).shape[1] == 160
    assert any(x["id"] == v["id"] for x in client.get("/api/videos").json())
    assert client.delete(f"/api/videos/{v['id']}").status_code == 204


def test_gps_upload(client, storage):
    srt = storage / "fixtures" / "log.SRT"
    srt.write_text("1\n00:00:00,000 --> 00:00:00,100\n[latitude: 33.7] [longitude: 73.0]\n\n"
                   "2\n00:00:00,100 --> 00:00:00,200\n[latitude: 33.70001] [longitude: 73.00001]\n")
    g = upload(client, srt, "/api/gpslogs/upload?filename=log.SRT").json()
    assert g["points"] == 2 and g["rateHz"] == 20
    assert len(client.get(f"/api/gpslogs/{g['id']}/track").json()["path"]) == 2
    empty = storage / "fixtures" / "empty.srt"
    empty.write_text("nothing")
    r = upload(client, empty, "/api/gpslogs/upload?filename=empty.srt")
    assert r.status_code == 422 and "no GPS" in r.json()["detail"]


# ================================================================ simulations
def ready_map(client):
    return next(m for m in client.get("/api/maps").json() if m["status"] == "ready")


def test_simulation_validation_and_lifecycle(client, small_video):
    m = ready_map(client)
    v = upload(client, small_video, "/api/videos/upload?filename=clip.mp4").json()
    g = m["geo"]
    lat, lng = (g["north"] + g["south"]) / 2, (g["east"] + g["west"]) / 2
    pts = [{"id": "s", "type": "start", "lat": lat, "lng": lng},
           {"id": "d", "type": "destination", "lat": lat + 0.002, "lng": lng}]
    body = dict(name="Lifecycle", mapId=m["id"], videoId=v["id"], altitude=120, fov=84, points=pts)
    assert client.post("/api/simulations", json={**body, "altitude": 5}).status_code == 422
    assert client.post("/api/simulations", json={**body, "points": pts[::-1]}).status_code == 422
    assert client.post("/api/simulations", json={**body, "videoId": "nope"}).status_code == 422
    far = [pts[0], {"id": "d", "type": "destination", "lat": lat + 1, "lng": lng}]
    r = client.post("/api/simulations", json={**body, "points": far, "start": True})
    assert r.status_code == 422 and "outside the map" in r.json()["detail"]
    short = [pts[0], {"id": "d", "type": "destination", "lat": lat + 0.0001, "lng": lng}]
    assert "too short" in client.post("/api/simulations", json={**body, "points": short, "start": True}).json()["detail"]

    s = client.post("/api/simulations", json=body).json()          # a draft
    assert s["status"] == "draft" and s["settings"] is None
    s = client.patch(f"/api/simulations/{s['id']}", json={"name": "Renamed"}).json()
    assert s["name"] == "Renamed"
    s = client.post(f"/api/simulations/{s['id']}/run").json()
    assert s["status"] == "processing" and s["settings"]["checkpointRadius"] == 25.0
    assert client.post(f"/api/simulations/{s['id']}/run").status_code == 409
    assert client.put(f"/api/simulations/{s['id']}", json=body).status_code == 409
    assert client.delete(f"/api/maps/{m['id']}").status_code == 409   # a simulation is processing on it
    assert client.delete(f"/api/videos/{v['id']}").status_code == 409  # the video is used
    s = client.post(f"/api/simulations/{s['id']}/cancel").json()
    assert s["status"] == "draft" and "cancelled" in s["note"]
    p = client.get(f"/api/simulations/{s['id']}/progress").json()
    assert p["finished"] is False and len(p["stages"]) == 5
    assert client.get(f"/api/simulations/{s['id']}/report").status_code == 404
    assert client.delete(f"/api/simulations/{s['id']}").status_code == 204
    assert client.get(f"/api/simulations/{s['id']}").status_code == 404


@pytest.mark.skipif(not HAVE_MAP, reason="needs the FYP Test map for a realistic flight")
def test_end_to_end_synthetic_flight(client, storage, map_crop):
    """Render a flight over the map crop, run the whole pipeline, check the report against the truth."""
    from tools.make_synthetic_flight import main as make_flight
    m = ready_map(client)
    out = storage / "fixtures" / "flight"
    lat, lon = CENTER
    make_flight(["--map", str(map_crop), "--out", str(out), "--speed", "14", "--start-error", "10",
                 "--waypoints", f"{lat - 0.0012},{lon - 0.0010}", f"{lat},{lon}", f"{lat + 0.0010},{lon + 0.0012}"])
    route = json.loads((out / "route.json").read_text())
    v = upload(client, out / "flight.mp4", "/api/videos/upload?filename=flight.mp4").json()
    g = upload(client, out / "flight.SRT", "/api/gpslogs/upload?filename=flight.SRT").json()
    s = client.post("/api/simulations", json=dict(name="E2E", mapId=m["id"], videoId=v["id"], gpsLogId=g["id"],
                                                  altitude=route["altitude"], fov=route["fov"], points=route["points"],
                                                  start=True)).json()
    live = wait_for(client, f"/api/simulations/{s['id']}/progress", lambda d: d.get("frames", 0) >= 3 or d.get("finished"))
    assert live.get("finished") or live["stage"] in ("localize", "fuse", "decide")
    s = wait_for(client, f"/api/simulations/{s['id']}", lambda d: d["status"] != "processing", timeout=900)
    assert s["status"] == "validated", s.get("note")
    rep = client.get(f"/api/simulations/{s['id']}/report").json()
    assert rep["checksSummary"] == "4 of 4 passed"
    assert rep["gps"]["median"] < 3.0                       # same imagery as the map: sub-metre to few metres
    assert rep["metrics"]["mapFixRate"] > 0.8
    assert [p["status"] for p in rep["checkpoints"]] == ["start", "reached", "reached"]
    track = client.get(f"/api/simulations/{s['id']}/track").json()
    located = [f for f in track["frames"] if "lat" in f]
    assert len(located) == len(track["frames"]) and located[-1]["cue"] == "STOP"
    assert client.get(f"/api/simulations/{s['id']}/frames/0.jpg").status_code == 200
    assert client.get(f"/api/simulations/{s['id']}/live/frame.jpg").status_code == 200
    csv_text = client.get(f"/api/simulations/{s['id']}/track.csv").text
    assert csv_text.startswith("frame,t,status,lat,lon")
    assert "<kml" in client.get(f"/api/simulations/{s['id']}/track.kml").text
    exp = client.get(f"/api/simulations/{s['id']}/export")
    assert "attachment" in exp.headers["content-disposition"] and exp.json()["report"]["result"] == "validated"
    done = client.get(f"/api/simulations/{s['id']}/progress").json()
    assert done["finished"] and all(st["state"] == "done" for st in done["stages"])
