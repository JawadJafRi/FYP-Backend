"""M5 — Route monitor and decision maker.

Compares the fused position with the planned route (start, ordered checkpoints, destination)
and produces, for every processed frame, the navigation cue and the route status. The rules follow
the project plan (5.5) and its decision flowchart; every threshold comes from Settings:

  STOP               within `destination_radius` of the destination
  checkpoint reached within `checkpoint_radius` of the next checkpoint -> mark reached, advance
  OFF-ROUTE          cross-track error d > `off_route_distance` for at least `off_route_time` s;
                     a new straight path to the next checkpoint is planned ("replanned")
  FORWARD            heading error |theta| <= `forward_tolerance`
  RIGHT / LEFT       theta > +tolerance / theta < -tolerance
  hysteresis         a cue is held for at least `cue_hold_time` s before it may change

A checkpoint is "missed" when a later route point is reached first, or when the video ends.
Everything is causal: a decision at time t only uses positions up to t.
All geometry is in UTM metres (grid north); headings are degrees clockwise from north.
"""
import math
from dataclasses import dataclass

from .geo import bearing_deg, wrap180


@dataclass
class RouteConfig:
    checkpoint_radius: float = 20.0
    off_route_distance: float = 30.0
    forward_tolerance: float = 15.0
    destination_radius: float = 20.0
    cue_hold_time: float = 1.0
    off_route_time: float = 3.0

    @classmethod
    def from_settings(cls, s):
        return cls(float(s["checkpointRadius"]), float(s["offRouteDistance"]), float(s["forwardTolerance"]),
                   float(s["destinationRadius"]), float(s["cueHoldTime"]), float(s["offRouteTime"]))


def seg_distance(px, py, ax, ay, bx, by):
    """Distance from point p to segment a-b (metres)."""
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def label_points(points):
    """Adds label ('Checkpoint 2') and marker ('2', 'S', 'D') to route points."""
    out, n = [], 0
    for p in points:
        q = dict(p)
        if p["type"] == "start":
            q["label"], q["marker"] = "Start", "S"
        elif p["type"] == "destination":
            q["label"], q["marker"] = "Destination", "D"
        else:
            n += 1
            q["label"], q["marker"] = f"Checkpoint {n}", str(n)
        out.append(q)
    return out


class RouteMonitor:
    def __init__(self, points_xy, cfg=None):
        """points_xy: route points (dicts with id, type, label, marker) that also carry UTM x, y."""
        if len(points_xy) < 2 or points_xy[0]["type"] != "start" or points_xy[-1]["type"] != "destination":
            raise ValueError("a route needs a start, optional checkpoints and a destination")
        self.cfg = cfg or RouteConfig()
        self.p = [dict(p, status="start" if i == 0 else "pending", reachedAt=None, offset=None,
                       closest=math.inf, closestAt=None) for i, p in enumerate(points_xy)]
        self.dest = len(self.p) - 1
        self.next = 1
        self.legs = [math.hypot(self.p[i + 1]["x"] - self.p[i]["x"], self.p[i + 1]["y"] - self.p[i]["y"])
                     for i in range(len(self.p) - 1)]
        self.cue, self.cue_since = None, -math.inf
        self.off_since, self.off_route = None, False
        self.episode, self.episodes = None, []
        self.replanned, self.replans = None, 0
        self.inside = None  # index of the point just reached, while the drone is still inside its radius
        self.events = []

    # ------------------------------------------------------------------ helpers
    def _dist(self, i, x, y):
        return math.hypot(self.p[i]["x"] - x, self.p[i]["y"] - y)

    def _event(self, t, kind, text, **extra):
        e = dict(t=round(float(t), 2), kind=kind, text=text, **extra)
        self.events.append(e)
        return e

    def _reach(self, i, t, d, new):
        p = self.p[i]
        p.update(status="reached", reachedAt=round(float(t), 2), offset=round(float(d), 1))
        self.inside = i
        new.append(self._event(t, "destination" if i == self.dest else "checkpoint",
                               f"{p['label']} reached · {d:.1f} m", index=i, offset=round(float(d), 1)))

    def _miss(self, i, t, new):
        p = self.p[i]
        if p["status"] != "pending":
            return
        p["status"] = "missed"
        closest = None if math.isinf(p["closest"]) else round(float(p["closest"]), 1)
        p["offset"] = closest
        new.append(self._event(t, "missed", f"{p['label']} missed" + (f" by {closest:.0f} m" if closest is not None else ""),
                               index=i, closest=closest))

    def _end_episode(self, t, recovered, how, new):
        ep = self.episode
        ep.update(end=round(float(t), 2), recovered=recovered, how=how,
                  duration=round(float(t - ep["start"]), 2))
        self.episodes.append(ep)
        self.episode, self.off_route, self.replanned = None, False, None
        if recovered:
            new.append(self._event(t, "recovered", f"Back on route · {how}"))

    def cross_track(self, x, y):
        """Distance to the active leg (and the previous one, just after reaching a point)."""
        i = min(self.next, self.dest)
        d = seg_distance(x, y, self.p[i - 1]["x"], self.p[i - 1]["y"], self.p[i]["x"], self.p[i]["y"])
        if i >= 2:
            d = min(d, seg_distance(x, y, self.p[i - 2]["x"], self.p[i - 2]["y"], self.p[i - 1]["x"], self.p[i - 1]["y"]))
        return d

    def remaining(self, x, y):
        i = min(self.next, self.dest)
        return self._dist(i, x, y) + sum(self.legs[i:])

    # ------------------------------------------------------------------ one frame
    def step(self, t, x, y, heading):
        """heading: direction of travel (grid degrees). Returns the decision for this frame."""
        cfg, new = self.cfg, []
        for i in range(1, len(self.p)):
            if self.p[i]["status"] == "pending":
                d = self._dist(i, x, y)
                if d < self.p[i]["closest"]:
                    self.p[i]["closest"], self.p[i]["closestAt"] = d, round(float(t), 2)
        # still inside the radius of the point just reached: keep its closest approach as the offset
        if self.inside is not None:
            d = self._dist(self.inside, x, y)
            r = cfg.destination_radius if self.inside == self.dest else cfg.checkpoint_radius
            if d < r:
                self.p[self.inside]["offset"] = round(float(min(d, self.p[self.inside]["offset"])), 1)
            else:
                self.inside = None

        d_dest = self._dist(self.dest, x, y)
        if d_dest < cfg.destination_radius:
            # 1. destination: STOP (checkpoints not reached on the way are missed)
            if self.p[self.dest]["status"] != "reached":
                for i in range(self.next, self.dest):
                    self._miss(i, t, new)
                if self.off_route:
                    self._end_episode(t, True, "reached the destination", new)
                self._reach(self.dest, t, d_dest, new)
                self.next = self.dest
            raw = "STOP"
        else:
            # 2. next checkpoint reached? (a later checkpoint reached first means the earlier ones were missed)
            for j in range(self.next, self.dest):
                if self.p[j]["status"] == "pending" and self._dist(j, x, y) < cfg.checkpoint_radius:
                    for m in range(self.next, j):
                        self._miss(m, t, new)
                    self._reach(j, t, self._dist(j, x, y), new)
                    self.next = j + 1
                    if self.off_route:
                        self._end_episode(t, True, f"reached {self.p[j]['label']}", new)
                    self.off_since = None
                    break
            raw = None

        # 3. cross-track error and the off-route alert
        d = self.cross_track(x, y)
        tgt = min(self.next, self.dest)
        if d > cfg.off_route_distance and raw != "STOP":
            if self.off_since is None:
                self.off_since = t
            if not self.off_route and t - self.off_since >= cfg.off_route_time:
                self.off_route = True
                self.replans += 1
                self.replanned = [[x, y], [self.p[tgt]["x"], self.p[tgt]["y"]]]
                self.episode = dict(start=round(float(self.off_since), 2), alert=round(float(t), 2),
                                    maxDistance=round(float(d), 1), maxAt=round(float(t), 2), target=tgt)
                new.append(self._event(t, "off_route", f"Off route · {d:.0f} m · new path to {self.p[tgt]['label']}",
                                       distance=round(float(d), 1)))
            if self.off_route and d > self.episode["maxDistance"]:
                self.episode.update(maxDistance=round(float(d), 1), maxAt=round(float(t), 2))
        else:
            self.off_since = None
            if self.off_route:
                self._end_episode(t, True, "returned to the planned route", new)

        # 4. heading error -> FORWARD / LEFT / RIGHT
        brg = bearing_deg(x, y, self.p[tgt]["x"], self.p[tgt]["y"])
        theta = wrap180(brg - heading)
        if raw is None:
            if abs(theta) <= cfg.forward_tolerance:
                raw = "FORWARD"
            else:
                raw = "RIGHT" if theta > 0 else "LEFT"

        # 5. hysteresis
        if self.cue is None or (raw != self.cue and t - self.cue_since >= cfg.cue_hold_time):
            self.cue, self.cue_since = raw, t

        return dict(cue=self.cue, rawCue=raw, theta=round(float(theta), 1), bearing=round(float(brg), 1),
                    crossTrack=round(float(d), 1), offRoute=self.off_route, next=tgt,
                    distNext=round(float(self._dist(tgt, x, y)), 1), remaining=round(float(self.remaining(x, y)), 1),
                    replanned=self.replanned, events=new)

    def finish(self, t):
        """End of the video: unreached points are missed, an open deviation was not recovered."""
        new = []
        for i in range(1, len(self.p)):
            self._miss(i, t, new)
        if self.off_route:
            self._end_episode(t, False, "video ended off route", new)
        return new

    def summary(self):
        cps = self.p[1:self.dest]
        dest = self.p[self.dest]
        reached = sum(p["status"] == "reached" for p in cps)
        in_order = all(p["status"] == "reached" for p in cps)
        return dict(
            checkpointsReached=reached, checkpointsTotal=len(cps), allCheckpoints=in_order,
            destinationReached=dest["status"] == "reached",
            destinationError=dest["offset"] if dest["status"] == "reached" else
            (None if math.isinf(dest["closest"]) else round(float(dest["closest"]), 1)),
            replans=self.replans, episodes=self.episodes,
            points=[{k: p[k] for k in ("id", "type", "label", "marker", "lat", "lng", "status", "reachedAt", "offset")}
                    | {"closest": None if math.isinf(p["closest"]) else round(float(p["closest"]), 1)}
                    for p in self.p],
        )
