"""Default values for new simulations (Settings page) with validation.

A simulation stores a copy of the settings it was run with, so later changes do not alter old reports.
"""
from . import db

DEFAULTS = {
    # Navigation rules (M5)
    "checkpointRadius": 20.0,
    "offRouteDistance": 30.0,
    "forwardTolerance": 15.0,
    "destinationRadius": 20.0,
    "cueHoldTime": 1.0,
    "offRouteTime": 3.0,
    # Localization (M2 - M4)
    "mapFixEvery": 5,           # frames; one of 1, 5, 10 (ablation in the project plan)
    "minimumInliers": 30,
    "searchRadius": 300.0,
    "mapTilesCompared": 5,
    "keypointsPerFrame": 2048,
    "matcher": "SuperPoint",    # or "SIFT"
    "framesPerSecond": 2.0,     # video frames analysed per second of video
    # Appearance
    "coordinates": "Decimal",   # or "UTM 43N"
}

# field: (min, max, whole numbers only)
LIMITS = {
    "checkpointRadius": (1, 200, False),
    "offRouteDistance": (1, 500, False),
    "forwardTolerance": (1, 90, False),
    "destinationRadius": (1, 200, False),
    "cueHoldTime": (0, 10, False),
    "offRouteTime": (0, 60, False),
    "minimumInliers": (4, 500, True),
    "searchRadius": (10, 5000, False),
    "mapTilesCompared": (1, 50, True),
    "keypointsPerFrame": (256, 8192, True),
    "framesPerSecond": (0.2, 30, False),
}
CHOICES = {
    "mapFixEvery": (1, 5, 10),
    "matcher": ("SuperPoint", "SIFT"),
    "coordinates": ("Decimal", "UTM 43N"),
}


def validate(values):
    """Returns (clean settings, {field: error}). Unknown fields are ignored; missing ones keep defaults."""
    out, errors = dict(DEFAULTS), {}
    for key, value in (values or {}).items():
        if key in LIMITS:
            lo, hi, integer = LIMITS[key]
            try:
                number = float(value)
            except (TypeError, ValueError):
                errors[key] = "Enter a number."
                continue
            if integer and not number.is_integer():
                errors[key] = "Enter a whole number."
            elif not lo <= number <= hi:
                errors[key] = f"Use a value from {lo} to {hi}."
            else:
                out[key] = int(number) if integer else number
        elif key in CHOICES:
            options = CHOICES[key]
            if key == "mapFixEvery":
                try:
                    value = int(float(value))
                except (TypeError, ValueError):
                    pass
            if value not in options:
                errors[key] = "Choose one of: " + ", ".join(str(o) for o in options)
            else:
                out[key] = value
    return out, errors


def load():
    saved = db.get("settings", "defaults")
    values, _ = validate(saved or {})
    return values


def save(values):
    clean, errors = validate(values)
    if errors:
        return None, errors
    db.put("settings", "defaults", clean)
    return clean, {}
