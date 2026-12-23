"""Confirming targets over several frames, as bv_core's filtering node did."""

from collections import deque
from collections.abc import Collection
from dataclasses import dataclass

from bv_autonomy.geo import distance_m
from bv_autonomy.types import Detection, Waypoint


@dataclass
class Sighting:
    """Something seen at a place on the ground, with the detection it came from while that's still needed."""

    label: str
    position: Waypoint
    detection: Detection | None = None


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

    def add(self, sightings: list[Sighting]) -> list[tuple[Sighting, list[Sighting]]]:
        """Adds one frame's sightings and returns the targets now confirmed, each at the average position of its
        hits and followed by those hits, one from each frame that saw it.
        """
        self._frames.append(sightings)
        groups = [self._group_around(sighting) for frame in self._frames for sighting in frame
                  if sighting.label in self._class_ids]
        confirmed: list[tuple[Sighting, list[Sighting]]] = []
        for group in sorted(groups, key=len, reverse=True):
            target = Sighting(group[0].label, _centroid([s.position for s in group]))
            if len(group) >= self._hits and not any(self._same_place(target, other) for other, _ in confirmed):
                confirmed.append((target, group))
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
        return "  ".join(f"{label} " + "".join("x" if hit else "." for hit in self._hits_of(label))
                         for label in self._class_ids)

    def summary(self, found: Collection[str] = ()) -> dict:
        """Returns the window's current state for the dashboard, marking the labels already found."""
        return {
            "required": self._hits,
            "window": self._frames.maxlen,
            "frames": len(self._frames),
            "classes": [
                {"class_id": class_id, "name": label, "confirmed": label in found, "hits": self._hits_of(label)}
                for label, class_id in self._class_ids.items()
            ],
        }

    def _hits_of(self, label: str) -> list[bool]:
        """Returns whether each of the recent frames saw the label, oldest first."""
        return [any(s.label == label for s in frame) for frame in self._frames]


def _centroid(points: list[Waypoint]) -> Waypoint:
    return Waypoint(sum(p.lat for p in points) / len(points), sum(p.lon for p in points) / len(points), 0.0)
