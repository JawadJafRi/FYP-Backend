"""Validation report of a finished simulation (what the Report and Project pages show)."""
import math

import numpy as np


def mmss(seconds):
    if seconds is None or not math.isfinite(seconds):
        return "—"
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def fmt(value, digits=1):
    return f"{value:.{digits}f}" if value is not None else "—"


def pct(values, q):
    v = [x for x in values if x is not None and math.isfinite(x)]
    return float(np.percentile(v, q)) if v else None


def _times(n):
    return "once" if n == 1 else "twice" if n == 2 else f"{n} times"


def build(*, route, lost_intervals, gps_stats, attempts, frames, metrics, settings, first_fix):
    """route: RouteMonitor.summary(); returns the report dict (result, title, message, stats, checks, ...)."""
    s = settings
    cps_total, cps_reached = route["checkpointsTotal"], route["checkpointsReached"]
    dest_ok, dest_err = route["destinationReached"], route["destinationError"]
    episodes = route["episodes"]
    pts = route["points"]

    # ---------------------------------------------------------------- checks
    checks = []
    if dest_ok:
        detail = f"{dest_err:.1f} m from target"
    elif dest_err is not None:
        detail = f"Missed by {dest_err:.0f} m"
    else:
        detail = "Not reached"
    checks.append(dict(passed=bool(dest_ok), title="Destination reached", detail=detail,
                       limit=f"limit {s['destinationRadius']:g} m"))

    missed = [p for p in pts[1:-1] if p["status"] != "reached"]
    if cps_total == 0:
        cp_detail = "No checkpoints on this route"
    elif not missed:
        cp_detail = f"{cps_reached} of {cps_total}, in order"
    else:
        names = ", ".join(f"CP {p['marker']}" + (f" missed by {p['offset']:.0f} m" if p["offset"] is not None else " missed")
                          for p in missed)
        cp_detail = f"{cps_reached} of {cps_total} · {names}"
    checks.append(dict(passed=not missed, title="All checkpoints reached", detail=cp_detail))

    if not episodes:
        if [li for li in lost_intervals if li.get("kind", "lost") == "lost"]:
            dev_detail = f"No deviation before {mmss(lost_intervals[0]['start'])}"
        else:
            dev_detail = "No deviation from the planned route"
        dev_ok = True
    else:
        total = sum(e["duration"] for e in episodes)
        worst = max(episodes, key=lambda e: e["maxDistance"])
        dev_ok = all(e["recovered"] for e in episodes)
        dev_detail = (f"Off route {total:.0f} s · max {worst['maxDistance']:.0f} m · replanned {_times(len(episodes))}"
                      if dev_ok else
                      f"Still off route when the video ended · max {worst['maxDistance']:.0f} m")
    checks.append(dict(passed=dev_ok, title="Recovered from deviation", detail=dev_detail))

    target = 25.0
    if gps_stats:
        acc_ok = gps_stats["median"] <= target
        checks.append(dict(passed=acc_ok, title="Position accuracy",
                           detail=f"Median {gps_stats['median']:.1f} m vs GPS", limit=f"target {target:g} m"))
    else:
        acc_ok = None
        checks.append(dict(passed=None, title="Position accuracy", detail="Not measured · no GPS log attached",
                           limit=f"target {target:g} m"))
    measured = [c for c in checks if c["passed"] is not None]
    passed = sum(1 for c in measured if c["passed"])

    # ---------------------------------------------------------------- result
    really_lost = [li for li in lost_intervals if li.get("kind", "lost") == "lost"]
    ended_lost = bool(really_lost) and really_lost[-1].get("open")
    if first_fix is None:
        result = "lost"
    elif ended_lost and not dest_ok:
        result = "lost"
    elif passed == len(measured):
        result = "validated"
    else:
        result = "failed"

    if result == "validated":
        title = "Route validated"
        msg = "The drone reached the destination" + (
            f" through {'both' if cps_total == 2 else 'all ' + str(cps_total)} checkpoint{'s' if cps_total != 1 else ''}."
            if cps_total else ".")
        if episodes:
            msg += (" One deviation was corrected by replanning." if len(episodes) == 1 else
                    f" {len(episodes)} deviations were corrected by replanning.")
    elif result == "lost" and first_fix is None:
        title = "Localization lost"
        skipped = metrics.get("framesSkippedNotTopDown") or 0
        if skipped and skipped >= (metrics.get("framesAnalysed") or 0):
            msg = ("No frame of the video shows the ground from above (sky or horizon in view, or no texture), "
                   "so it cannot be matched to a satellite map. Use footage from a downward-facing camera.")
        else:
            msg = ("No map fix was found near the start point, so the video could not be placed on this map. "
                   "Check that the map covers the flight, the start point and the altitude / field of view.")
            if skipped:
                msg += f" {skipped} frames were skipped because the camera was not pointing down."
    else:
        title = "Localization lost" if result == "lost" else "Route validation failed"
        reasons = []
        if really_lost:
            li = max(really_lost, key=lambda x: x["end"] - x["start"])
            reasons.append(f"Map fixes stopped at {mmss(li['start'])} for {li['end'] - li['start']:.0f} s and "
                           "odometry drifted.")
        elif lost_intervals:
            li = max(lost_intervals, key=lambda x: x["end"] - x["start"])
            reasons.append(f"Map fixes stopped at {mmss(li['start'])} for {li['end'] - li['start']:.0f} s "
                           "(visual odometry kept tracking).")
        missed_names = [f"checkpoint {p['marker']}" for p in missed]
        if not dest_ok:
            missed_names.append("the destination")
        if missed_names:
            joined = missed_names[0] if len(missed_names) == 1 else ", ".join(missed_names[:-1]) + " and " + missed_names[-1]
            reasons.append(f"The drone missed {joined}.")
        if not dev_ok:
            reasons.append("It was still off the planned route when the video ended.")
        if acc_ok is False:
            reasons.append(f"Median position error {gps_stats['median']:.1f} m is above the {target:g} m target.")
        msg = " ".join(reasons) or "Some validation checks did not pass."

    # ---------------------------------------------------------------- stats
    stats = []
    stats.append(dict(label="Checkpoints", value=str(cps_reached), unit=f"/ {cps_total}",
                      note="All reached" if not missed else
                      ", ".join(f"CP {p['marker']}" for p in missed) + " missed",
                      noteColor="green" if not missed else "orange"))
    stats.append(dict(label="Destination error", value=fmt(dest_err) if dest_err is not None else "—",
                      unit="m" if dest_err is not None else "", note=f"Limit {s['destinationRadius']:g} m",
                      noteColor=None if dest_ok else "orange"))
    if really_lost:
        li = max(really_lost, key=lambda x: x["end"] - x["start"])
        stats.append(dict(label="Lost localization", value=f"{li['end'] - li['start']:.0f}", unit="s",
                          note=f"{mmss(li['start'])} – {mmss(li['end'])}", noteColor="orange"))
    elif episodes:
        worst = max(episodes, key=lambda e: e["maxDistance"])
        stats.append(dict(label="Max off route", value=f"{worst['maxDistance']:.0f}", unit="m",
                          note=f"At {mmss(worst['maxAt'])} · {worst['duration']:.0f} s", noteColor="orange"))
    elif lost_intervals:
        li = max(lost_intervals, key=lambda x: x["end"] - x["start"])
        stats.append(dict(label="Odometry only", value=f"{li['end'] - li['start']:.0f}", unit="s",
                          note=f"No map fix {mmss(li['start'])} – {mmss(li['end'])}", noteColor="orange"))
    else:
        stats.append(dict(label="Max off route", value="0", unit="m", note="No deviation", noteColor="green"))
    if gps_stats:
        stats.append(dict(label="Median position error", value=f"{gps_stats['median']:.1f}", unit="m",
                          note=f"Target {target:g} m", noteColor="orange" if gps_stats["median"] > target else None))
    else:
        stats.append(dict(label="Median position error", value="—", unit="", note="No GPS log attached"))
    stats.append(dict(label="Map fix rate", value=f"{round(metrics['mapFixRate'] * 100)}" if metrics["mapFixRate"] is not None else "—",
                      unit="%" if metrics["mapFixRate"] is not None else "",
                      note=f"Speed {metrics['processingFps']:.1f} fps" if metrics.get("processingFps") else ""))

    # ---------------------------------------------------------------- charts
    duration = metrics.get("videoSeconds") or (frames[-1]["t"] if frames else 0)
    conf = dict(t=[a["t"] for a in attempts], v=[a["inliers"] for a in attempts],
                accepted=[a["accepted"] for a in attempts], min=s["minimumInliers"])
    err = None
    if gps_stats:
        err = dict(t=[f["t"] for f in frames if f.get("gerr") is not None],
                   v=[f["gerr"] for f in frames if f.get("gerr") is not None], target=target)
    shades = [dict(start=e["start"], end=e["end"], kind="deviation") for e in episodes] + \
             [dict(start=li["start"], end=li["end"], kind=li.get("kind", "lost")) for li in lost_intervals]

    return dict(result=result, title=title, message=msg, stats=stats, checks=checks,
                checksSummary=f"{passed} of {len(measured)} passed", passedAll=passed == len(measured),
                checkpoints=pts, deviations=episodes, lostIntervals=lost_intervals,
                charts=dict(confidence=conf, error=err, shades=shades, duration=duration),
                metrics=metrics, gps=gps_stats)
