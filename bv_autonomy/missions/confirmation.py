"""Confirming targets over several frames, as bv_core's filtering node did."""

import math
from collections import deque
from dataclasses import dataclass

from bv_autonomy.types import Waypoint

_EARTH_R = 6378137.0


@dataclass
class Sighting:
    label: str
    position: Waypoint


class ConfirmationWindow:
    """A target is confirmed once it's seen at one place in `hits` of the last `frames` frames, where one place
    means within `radius_m`.

    Sightings are grouped by place, so a false one elsewhere can't hide a real target, and several targets can
    be confirmed at once. Hits needn't be consecutive: requiring that threw away real targets on one missed frame.
    Pass only sightings still worth confirming; the window doesn't know which targets are handled.
    """

    def __init__(self, class_ids: dict[str, int], hits: int, frames: int, radius_m: float):
        """Sets up a window that confirms the given target labels."""
        if not 1 <= hits <= frames:
            raise ValueError("hits must be between 1 and frames")
        self._class_ids = dict(class_ids)
        self._hits = hits
        self._radius_m = radius_m
        self._frames: deque[list[Sighting]] = deque(maxlen=frames)

    def clear(self) -> None:
        self._frames.clear()

    def add(self, sightings: list[Sighting]) -> list[Sighting]:
        """Adds one frame's sightings and returns the targets now confirmed, each at the average of its hits."""
        self._frames.append(sightings)
        groups = [self._group_around(sighting) for frame in self._frames for sighting in frame
                  if sighting.label in self._class_ids]
        confirmed: list[Sighting] = []
        for group in sorted(groups, key=len, reverse=True):
            target = Sighting(group[0].label, _centroid([s.position for s in group]))
            if len(group) >= self._hits and not any(self._same_place(target, c) for c in confirmed):
                confirmed.append(target)
        return confirmed

    def forget(self, target: Sighting) -> None:
        """Drops the sightings of a target that's been handled, leaving the rest of the window as it was."""
        for i, frame in enumerate(self._frames):
            self._frames[i] = [s for s in frame if not self._same_place(s, target)]

    def _group_around(self, center: Sighting) -> list[Sighting]:
        """Returns the closest sighting to this one from each frame that saw the same target."""
        group = []
        for frame in self._frames:
            matches = [s for s in frame if self._same_place(s, center)]
            if matches:
                group.append(min(matches, key=lambda s: distance_m(s.position, center.position)))
        return group

    def _same_place(self, a: Sighting, b: Sighting) -> bool:
        """Returns whether two sightings could be of the same target."""
        return a.label == b.label and distance_m(a.position, b.position) <= self._radius_m

    def describe(self) -> str:
        """Returns one short line showing which of the recent frames saw each label, oldest first."""
        return "  ".join(f"{label} " + "".join("x" if any(s.label == label for s in frame) else "." for frame in self._frames)
                         for label in self._class_ids)

    def summary(self, found: set[str]) -> dict:
        """Returns the window's current state for the dashboard."""
        return {
            "required": self._hits,
            "window": self._frames.maxlen,
            "frames": len(self._frames),
            "classes": [
                {"class_id": class_id, "name": label, "confirmed": label in found,
                 "hits": [any(s.label == label for s in frame) for frame in self._frames]}
                for label, class_id in self._class_ids.items()
            ],
        }


def wanted(sighting: Sighting, targets: list[Sighting], rejected: list[Sighting], radius_m: float) -> bool:
    """Returns whether a sighting could still be a new target, meaning its label isn't found yet and it isn't
    near a rejected spot.
    """
    if any(t.label == sighting.label for t in targets):
        return False
    return not any(r.label == sighting.label and distance_m(r.position, sighting.position) <= radius_m
                   for r in rejected)


def distance_m(a: Waypoint, b: Waypoint) -> float:
    """Returns the distance along the ground between two points, in meters."""
    north = _EARTH_R * math.radians(b.lat - a.lat)
    east = _EARTH_R * math.radians(b.lon - a.lon) * math.cos(math.radians(a.lat))
    return math.hypot(north, east)


def _centroid(points: list[Waypoint]) -> Waypoint:
    return Waypoint(sum(p.lat for p in points) / len(points), sum(p.lon for p in points) / len(points), 0.0)
