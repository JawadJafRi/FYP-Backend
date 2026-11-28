"""Kalman filter, GPS log parsing, Web-Mercator maths, settings validation, report wording."""
import math

import numpy as np
import pytest

from app import settings_store
from app.core import geo, gpslog, kalman, report


# ------------------------------------------------------------------ Kalman filter (M4)
def test_kalman_vo_drift_and_fix():
    kf = kalman.PositionKF()
    kf.init((0.0, 0.0), 2.0)
    for _ in range(20):
        kf.predict(0.5, (5.0, 0.0), 1.0)
    assert kf.pos == pytest.approx([100.0, 0.0])
    assert kf.vel == pytest.approx([10.0, 0.0])
    drift_sigma = kf.sigma
    assert drift_sigma > 4.0  # uncertainty grew with every odometry step
    kf.update((106.0, 3.0), 2.0)
    assert kf.sigma < drift_sigma
    assert 100.0 < kf.pos[0] < 106.0 and 0.0 < kf.pos[1] < 3.0


def test_kalman_constant_velocity_and_gate():
    kf = kalman.PositionKF()
    kf.init((0.0, 0.0), 2.0, vel=(4.0, 0.0), vel_sigma=0.5)
    kf.predict(1.0)
    assert kf.pos == pytest.approx([4.0, 0.0])
    _, m2_near = kf.innovation((4.5, 0.0), 2.0)
    _, m2_far = kf.innovation((300.0, 0.0), 2.0)
    assert m2_near < 1 < 40 < m2_far


def test_fix_sigma_trusts_more_inliers():
    assert kalman.fix_sigma(400, 0.5) < kalman.fix_sigma(30, 0.5)
    assert kalman.fix_sigma(5000, 0.5) == 2.0


# ------------------------------------------------------------------ GPS logs
SRT_NEW = """1
00:00:00,000 --> 00:00:00,033
<font size="28">FrameCnt: 1, DiffTime: 33ms
2023-01-01 12:00:00.000
[iso: 100] [latitude: 33.721568] [longitude: 73.048925] [rel_alt: 120.000 abs_alt: 650.000] </font>

2
00:00:00,100 --> 00:00:00,133
[latitude : 33.721600] [longtitude : 73.048950] [rel_alt: 121.000 abs_alt: 651.000]

3
00:00:00,200 --> 00:00:00,233
[latitude: 0.000000] [longitude: 0.000000]
"""

SRT_OLD = """1
00:00:01,000 --> 00:00:02,000
HOME(73.0400,33.7100) 2018.01.01 12:00:00
GPS(73.048925,33.721568,19) BAROMETER:120.2
ISO:100 Shutter:60 EV:0 Fnum:F2.2

2
00:00:02,000 --> 00:00:03,000
GPS(73.049925,33.722568,19) BAROMETER:121.0
"""


def test_parse_dji_srt_new_and_typo():
    pts = gpslog.parse(SRT_NEW, ".srt")
    assert len(pts) == 2  # the 0,0 sample (no GPS lock) is dropped
    assert pts[0] == pytest.approx((0.0, 33.721568, 73.048925, 120.0))
    assert pts[1][2] == pytest.approx(73.04895)


def test_parse_dji_srt_old():
    pts = gpslog.parse(SRT_OLD, ".srt")
    assert [p[0] for p in pts] == [1.0, 2.0]
    assert pts[0][1] == pytest.approx(33.721568) and pts[0][2] == pytest.approx(73.048925)
    assert pts[0][3] == pytest.approx(120.2)
    info = gpslog.describe(pts)
    assert info["points"] == 2 and info["rateHz"] == 2


def test_parse_csv_and_errors():
    pts = gpslog.parse("frame,t,lat,lon\n0,0.0,33.7,73.0\n1,0.2,33.7001,73.0001\n", ".csv")
    assert len(pts) == 2 and pts[1][0] == pytest.approx(0.2)
    with pytest.raises(gpslog.GpsLogError):
        gpslog.parse("a,b\n1,2\n", ".csv")
    with pytest.raises(gpslog.GpsLogError):
        gpslog.parse("no subtitles here", ".srt")


def test_gps_track_interpolates():
    utm = geo.Utm(73.05, 33.72)
    tr = gpslog.GpsTrack([(0.0, 33.72, 73.05, None), (10.0, 33.72, 73.0510, None)], utm)
    a, b = tr.at(0.0), tr.at(10.0)
    mid = tr.at(5.0)
    assert mid[0] == pytest.approx((a[0] + b[0]) / 2)
    assert tr.at(20.0) is None


# ------------------------------------------------------------------ geodesy
def test_mercator_roundtrip_and_zoom():
    for lon, lat in [(73.05, 33.72), (-122.4, 37.8), (151.2, -33.9)]:
        x, y = geo.merc_from_lonlat(lon, lat)
        lo, la = geo.lonlat_from_merc(x, y)
        assert lo == pytest.approx(lon) and la == pytest.approx(lat)
    assert geo.choose_zoom(0.5, 33.7) == 18
    assert geo.choose_zoom(1.0, 33.7) == 17
    assert geo.choose_zoom(0.3, 33.7) == 19
    assert geo.ground_res(18, 33.7) == pytest.approx(0.4967, abs=1e-3)


def test_utm_bearing_and_convergence():
    utm = geo.Utm(73.05, 33.72)
    assert utm.epsg == 32643
    assert 0.0 < utm.convergence < 2.0  # west of the central meridian (75 E) true north points grid-east
    assert geo.bearing_deg(0, 0, 10, 0) == pytest.approx(90)
    assert geo.wrap180(350 - 10) == pytest.approx(-20)


def test_resample_box_exact_bounds():
    z = 18
    w, s, e, n = 73.050, 33.715, 73.055, 33.719
    x0, y0, x1, y1 = geo.tile_range(w, s, e, n, z)
    span = 2 * geo.ORIGIN / 2 ** z
    mosaic = np.random.default_rng(0).integers(0, 255, ((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256, 3), np.uint8)
    img, T = geo.resample_box(mosaic, -geo.ORIGIN + x0 * span, geo.ORIGIN - y0 * span, z, w, s, e, n, 0.5)
    b = geo.image_geo_bounds(T, img.shape[1], img.shape[0])
    assert b["west"] == pytest.approx(w, abs=1e-5) and b["north"] == pytest.approx(n, abs=1e-5)
    assert b["east"] == pytest.approx(e, abs=2e-5) and b["south"] == pytest.approx(s, abs=2e-5)
    width_m = (e - w) * 111320 * math.cos(math.radians(33.717))
    assert img.shape[1] == pytest.approx(width_m / 0.5, rel=0.01)


# ------------------------------------------------------------------ settings
def test_settings_validation():
    ok, errors = settings_store.validate({"checkpointRadius": "25", "mapFixEvery": "10", "matcher": "SIFT"})
    assert not errors and ok["checkpointRadius"] == 25.0 and ok["mapFixEvery"] == 10 and ok["matcher"] == "SIFT"
    _, errors = settings_store.validate({"minimumInliers": 30.5, "searchRadius": 1, "matcher": "ORB", "mapFixEvery": 3})
    assert set(errors) == {"minimumInliers", "searchRadius", "matcher", "mapFixEvery"}


# ------------------------------------------------------------------ report wording
def _route(dest=True, cps=("reached", "reached"), episodes=()):
    pts = [dict(id="s", type="start", label="Start", marker="S", status="start", offset=None)]
    for i, st in enumerate(cps, 1):
        pts.append(dict(id=f"c{i}", type="checkpoint", label=f"Checkpoint {i}", marker=str(i), status=st,
                        offset=5.0 if st == "reached" else 61.0))
    pts.append(dict(id="d", type="destination", label="Destination", marker="D",
                    status="reached" if dest else "missed", offset=6.1 if dest else 184.0))
    return dict(checkpointsTotal=len(cps), checkpointsReached=sum(c == "reached" for c in cps),
                destinationReached=dest, destinationError=6.1 if dest else 184.0, episodes=list(episodes), points=pts)


SETTINGS = dict(settings_store.DEFAULTS)
METRICS = dict(mapFixRate=0.78, processingFps=5.8, videoSeconds=300)


def test_report_validated_with_recovered_deviation():
    ep = [dict(start=150.0, end=205.0, duration=55.0, maxDistance=68.0, maxAt=172.0, recovered=True)]
    rep = report.build(route=_route(episodes=ep), lost_intervals=[], gps_stats=dict(median=13.6, p95=20, max=30, n=10),
                       attempts=[], frames=[], metrics=METRICS, settings=SETTINGS, first_fix=0.0)
    assert rep["result"] == "validated" and rep["checksSummary"] == "4 of 4 passed"
    assert "both checkpoints" in rep["message"] and "One deviation" in rep["message"]
    assert rep["checks"][2]["detail"] == "Off route 55 s · max 68 m · replanned once"


def test_report_failed_and_lost():
    li = [dict(start=192.0, end=283.0, open=False)]
    rep = report.build(route=_route(dest=False, cps=("reached", "missed")), lost_intervals=li,
                       gps_stats=dict(median=31.8, p95=50, max=90, n=10), attempts=[], frames=[], metrics=METRICS,
                       settings=SETTINGS, first_fix=0.0)
    assert rep["result"] == "failed" and rep["checksSummary"] == "1 of 4 passed"
    assert "03:12" in rep["message"] and "checkpoint 2 and the destination" in rep["message"]
    assert rep["stats"][2]["label"] == "Lost localization" and rep["stats"][2]["value"] == "91"
    rep2 = report.build(route=_route(dest=False, cps=("missed", "missed")), lost_intervals=[], gps_stats=None,
                        attempts=[], frames=[], metrics=METRICS, settings=SETTINGS, first_fix=None)
    assert rep2["result"] == "lost" and rep2["checks"][3]["passed"] is None


def test_report_odometry_only_gap_is_not_lost():
    """A gap without map fixes that odometry bridged is reported as 'Odometry only', not as lost localization."""
    li = [dict(start=28.0, end=63.0, open=False, kind="odometry")]
    rep = report.build(route=_route(), lost_intervals=li, gps_stats=dict(median=3.8, p95=6, max=8, n=10),
                       attempts=[], frames=[], metrics=METRICS, settings=SETTINGS, first_fix=0.0)
    assert rep["result"] == "validated"
    assert rep["stats"][2]["label"] == "Odometry only" and rep["stats"][2]["value"] == "35"
    assert rep["charts"]["shades"][0]["kind"] == "odometry"
    li_open = [dict(start=28.0, end=63.0, open=True, kind="lost")]
    rep2 = report.build(route=_route(dest=False), lost_intervals=li_open, gps_stats=None, attempts=[], frames=[],
                        metrics=METRICS, settings=SETTINGS, first_fix=0.0)
    assert rep2["result"] == "lost" and rep2["title"] == "Localization lost"


def test_view_check_skips_sky_and_flat_frames():
    """Frames showing the horizon / sky or no texture are not used for the expensive first-fix search."""
    import cv2
    from app.core.video import view_check
    rng = np.random.default_rng(0)
    texture = cv2.resize(rng.integers(0, 255, (90, 160, 3), np.uint8), (1280, 720), interpolation=cv2.INTER_LINEAR)
    assert view_check(texture)[0]
    skyline = texture.copy()
    skyline[:360] = (235, 200, 170)          # bright, smooth sky over the top half
    ok, why = view_check(skyline)
    assert not ok and "sky" in why
    fog = np.full((720, 1280, 3), 90, np.uint8)
    ok, why = view_check(fog)
    assert not ok and "texture" in why
