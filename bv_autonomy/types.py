"""Data passed between components and missions."""

import uuid
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np


@dataclass
class Waypoint:
    lat: float
    lon: float
    alt: float


class WaypointSequence(list[Waypoint]):
    """Waypoints in the order they're flown. Build one from any list: WaypointSequence([a, b, c])."""

    @classmethod
    def at_alt(cls, alt: float, points: list[tuple[float, float]]) -> "WaypointSequence":
        """Creates waypoints at one altitude from latitude and longitude pairs."""
        return cls(Waypoint(lat, lon, alt) for lat, lon in points)


@dataclass
class Pose:
    position: Waypoint
    roll: float
    pitch: float
    yaw: float
    time: float


@dataclass
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    dist: np.ndarray


@dataclass
class Frame:
    image: np.ndarray
    time: float
    pose: Pose
    intrinsics: Intrinsics
    sequence: int


@dataclass
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]
    frame: Frame


@dataclass(frozen=True)
class Picture:
    """A picture as it was sent, still compressed as "jpeg" or as one picture of an "h265" video. Its time is the
    one the frame made from it has.
    """

    data: bytes
    encoding: str
    time: float


@dataclass(frozen=True)
class Received:
    """How much has come from a camera so far: how many frames, and how many bytes they were sent as, or None if
    the camera is plugged into this computer.
    """

    frames: int
    bytes: int | None = None


@dataclass(frozen=True)
class VideoSettings:
    """How the dashboard's video is sent: how wide, at what JPEG quality, and at most how many frames a second."""

    width: int = 1920
    quality: int = 80
    max_fps: float | None = None


@dataclass
class ApprovalRequest:
    """A target for the operator to approve. Its position and confidence are averaged over `hits` sightings, and its
    crop is the picture of one of them, in which it was `off_center` from the middle of the frame.
    """

    label: str
    position: Waypoint
    confidence: float
    crop: bytes
    hits: int = 1
    off_center: float = 0.0
    id: str = field(default_factory=lambda: uuid.uuid4().hex)


@dataclass(frozen=True)
class Screen:
    """Everything the operator's page shows: its state, and each picture on it by address."""

    state: dict
    pictures: dict[str, bytes]


class Answer(NamedTuple):
    """What the operator said about one target: whether they approve it, or None if they take back rejecting it."""

    request: ApprovalRequest
    approved: bool | None


@dataclass
class StitchProgress:
    """Where a stitcher is in the scan, saved so a resumed mission carries on the row it was on."""

    row: int
    heading: float | None
    last: Waypoint | None
