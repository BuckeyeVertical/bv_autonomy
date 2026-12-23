"""Distances between waypoints in meters, treating the ground as flat over a competition field."""

import math

from bv_autonomy.types import Waypoint

_EARTH_R = 6378137.0


def offset_m(a: Waypoint, b: Waypoint) -> tuple[float, float]:
    """Returns how far b is to the east and to the north of a."""
    east = _EARTH_R * math.radians(b.lon - a.lon) * math.cos(math.radians(a.lat))
    north = _EARTH_R * math.radians(b.lat - a.lat)
    return east, north


def distance_m(a: Waypoint, b: Waypoint) -> float:
    """Returns the distance along the ground between two waypoints, ignoring their altitudes."""
    return math.hypot(*offset_m(a, b))


def distance_3d_m(a: Waypoint, b: Waypoint) -> float:
    """Returns the straight line distance between two waypoints, including their altitudes."""
    return math.hypot(*offset_m(a, b), b.alt - a.alt)
