from abc import ABC, abstractmethod
from collections.abc import Coroutine

from bv_autonomy.types import Detection, Frame


class Recorder(ABC):
    """Keeps what a mission sees and does, to look at or play back later.

    Once started it follows the drone, the camera and the log by itself, and is told about the rest. Telling it
    something never waits and never raises, so recording can't hold up a flight or end one.
    """

    @abstractmethod
    async def start(self) -> None:
        """Starts a new recording. The drone has to be connected and the camera started."""

    @abstractmethod
    async def stop(self) -> None:
        """Finishes writing the recording."""

    @abstractmethod
    def record(self, topic: str, value) -> None:
        """Keeps a value as it is now, under a topic. It has to be valid JSON."""

    @abstractmethod
    def record_jpeg(self, topic: str, name: str, jpeg: bytes) -> None:
        """Keeps a named picture under a topic."""

    @abstractmethod
    def record_detections(self, frame: Frame, detections: list[Detection]) -> None:
        """Keeps a frame with what the detector found in it."""

    @abstractmethod
    def follow(self, source: Coroutine) -> None:
        """Runs something that keeps recording, until the recording stops."""
