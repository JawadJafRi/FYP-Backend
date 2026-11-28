"""M5 — route monitor and decision rules (pure geometry, no images)."""
import math

import pytest

from app.core.route import RouteConfig, RouteMonitor, label_points, seg_distance


def make(points_xy, **cfg):
    pts = label_points([{"id": f"p{i}", "type": t, "lat": 0.0, "lng": 0.0} for i, (t, _, _) in enumerate(points_xy)])
    for p, (_, x, y) in zip(pts, points_xy):
        p["x"], p["y"] = x, y
    return RouteMonitor(pts, RouteConfig(**cfg))


def fly(monitor, path, speed=10.0, dt=0.5):
    """Fly straight segments between the given (x, y) points; returns all decisions."""
    out, t = [], 0.0
    for (ax, ay), (bx, by) in zip(path, path[1:]):
        n = max(1, int(math.hypot(bx - ax, by - ay) / (speed * dt)))
        heading = math.degrees(math.atan2(bx - ax, by - ay)) % 360
        for i in range(n):
            x, y = ax + (bx - ax) * i / n, ay + (by - ay) * i / n
            out.append((t, monitor.step(t, x, y, heading)))
            t += dt
    x, y = path[-1]
    out.append((t, monitor.step(t, x, y, 0.0)))
    return out, t


ROUTE = [("start", 0, 0), ("checkpoint", 0, 300), ("checkpoint", 300, 300), ("destination", 300, 600)]


def test_seg_distance():
    assert seg_distance(5, 5, 0, 0, 10, 0) == pytest.approx(5)
    assert seg_distance(-3, 4, 0, 0, 10, 0) == pytest.approx(5)


def test_labels():
    pts = label_points([{"type": "start"}, {"type": "checkpoint"}, {"type": "checkpoint"}, {"type": "destination"}])
    assert [p["marker"] for p in pts] == ["S", "1", "2", "D"]
    assert pts[2]["label"] == "Checkpoint 2"


def test_perfect_flight_reaches_everything():
    m = make(ROUTE)
    decisions, t_end = fly(m, [(0, 0), (0, 300), (300, 300), (300, 600)])
    m.finish(t_end)
    s = m.summary()
    assert s["checkpointsReached"] == 2 and s["allCheckpoints"]
    assert s["destinationReached"] and s["destinationError"] < 20
    assert s["episodes"] == []
    assert decisions[-1][1]["cue"] == "STOP"
    cues = {d["cue"] for _, d in decisions[:-5]}
    assert "FORWARD" in cues


def test_turn_cues_follow_heading_error():
    m = make(ROUTE)
    # heading north, target to the east -> RIGHT ; heading east, target to the west -> LEFT
    d = m.step(0.0, 0, 0, 90.0)  # bearing to CP1 is 0 (north); heading 90 -> theta = -90 -> LEFT
    assert d["rawCue"] == "LEFT" and d["theta"] == pytest.approx(-90)
    m2 = make(ROUTE)
    d = m2.step(0.0, 0, 0, 270.0)
    assert d["rawCue"] == "RIGHT"
    m3 = make(ROUTE)
    d = m3.step(0.0, 0, 0, 10.0)
    assert d["rawCue"] == "FORWARD"


def test_hysteresis_holds_cue():
    m = make(ROUTE, cue_hold_time=1.0)
    assert m.step(0.0, 0, 0, 0.0)["cue"] == "FORWARD"
    assert m.step(0.5, 0, 5, 90.0)["cue"] == "FORWARD"     # LEFT wanted but held
    assert m.step(1.1, 0, 10, 90.0)["cue"] == "LEFT"       # after 1 s it may change


def test_off_route_alert_needs_time_and_recovers():
    m = make(ROUTE, off_route_distance=30, off_route_time=3)
    # fly north but 50 m east of the route for 2.5 s: no alert yet
    for i in range(6):
        d = m.step(i * 0.5, 50, 50 + i * 5, 0.0)
    assert not d["offRoute"]
    for i in range(6, 12):
        d = m.step(i * 0.5, 50, 50 + i * 5, 0.0)
    assert d["offRoute"] and d["replanned"] is not None
    # come back to the route
    d = m.step(6.5, 5, 120, 0.0)
    assert not d["offRoute"]
    m.finish(10)
    ep = m.summary()["episodes"]
    assert len(ep) == 1 and ep[0]["recovered"] and ep[0]["maxDistance"] == pytest.approx(50, abs=0.5)


def test_missed_checkpoint_when_later_point_reached():
    m = make(ROUTE)
    # skip CP1: cut the corner straight towards CP2
    decisions, t_end = fly(m, [(0, 0), (150, 150), (300, 300), (300, 600)])
    m.finish(t_end)
    s = m.summary()
    pts = s["points"]
    assert pts[1]["status"] == "missed" and pts[1]["offset"] > 20
    assert pts[2]["status"] == "reached" and s["destinationReached"]
    assert s["checkpointsReached"] == 1 and not s["allCheckpoints"]


def test_video_ends_before_destination():
    m = make(ROUTE)
    decisions, t_end = fly(m, [(0, 0), (0, 300), (150, 300)])
    m.finish(t_end)
    s = m.summary()
    assert not s["destinationReached"]
    assert s["points"][2]["status"] == "missed" and s["points"][3]["status"] == "missed"
    assert s["destinationError"] == pytest.approx(math.hypot(150, 300), rel=0.02)


def test_unrecovered_deviation():
    m = make(ROUTE, off_route_time=1)
    for i in range(10):
        m.step(i * 0.5, 100, 10 + i * 5, 0.0)
    m.finish(5.0)
    ep = m.summary()["episodes"]
    assert len(ep) == 1 and not ep[0]["recovered"]


def test_route_needs_start_and_destination():
    with pytest.raises(ValueError):
        make([("start", 0, 0)])
