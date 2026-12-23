"""Back-and-forth (S-shaped) scan over a four-corner area, as in bv_core's scan_plan.py."""

import math

from bv_autonomy.components.path_planner.base import PathPlanner
from bv_autonomy.geo import distance_m
from bv_autonomy.types import Intrinsics, Waypoint, WaypointSequence


class SPathPlanner(PathPlanner):
    """Flies rows across the area, alternating direction, spaced so the camera's views overlap.

    Rows run along the area's longer side. Row spacing comes from how wide the camera sees on the ground at
    the scan altitude: width * altitude / fx, for a downward camera with the image width across the direction
    of flight.
    """

    def __init__(self, intrinsics: Intrinsics, altitude: float, overlap: float):
        """Sets up a planner for a camera flying at the given altitude, with rows spaced so neighboring views
        overlap.
        """
        if not 0.0 <= overlap < 1.0:
            raise ValueError("overlap must be in [0, 1)")
        self._footprint_m = intrinsics.width * altitude / intrinsics.fx
        self._overlap = overlap
        self._altitude = altitude

    def plan(self, boundary: WaypointSequence) -> WaypointSequence:
        """Returns the start and end of each row needed to cover the area inside four corners."""
        if len(boundary) != 4:
            raise ValueError("boundary must contain four ordered corners")
        a, b, c, d = boundary
        if distance_m(a, b) + distance_m(c, d) < distance_m(b, c) + distance_m(d, a):
            a, b, c, d = b, c, d, a

        route = WaypointSequence()
        for index, fraction in enumerate(self._rows_across((distance_m(a, d) + distance_m(b, c)) / 2.0)):
            row = [self._between(a, d, fraction), self._between(b, c, fraction)]
            route.extend(reversed(row) if index % 2 else row)
        return route

    def _rows_across(self, span_m: float) -> list[float]:
        """Returns where each row crosses an area this wide, from 0 at one side to 1 at the other."""
        if span_m <= self._footprint_m:
            return [0.5]
        center_span_m = span_m - self._footprint_m
        intervals = math.ceil(center_span_m / (self._footprint_m * (1.0 - self._overlap)))
        return [(self._footprint_m / 2.0 + i * center_span_m / intervals) / span_m for i in range(intervals + 1)]

    def _between(self, start: Waypoint, end: Waypoint, fraction: float) -> Waypoint:
        """Returns the point a fraction of the way from start to end, at the scan altitude."""
        return Waypoint(
            start.lat + (end.lat - start.lat) * fraction,
            start.lon + (end.lon - start.lon) * fraction,
            self._altitude,
        )
