from abc import ABC, abstractmethod

from bv_autonomy.types import Frame, Received


class Camera(ABC):
    @abstractmethod
    async def start(self) -> None: ...

    @abstractmethod
    async def stop(self) -> None: ...

    @abstractmethod
    async def latest(self, timeout: float | None = None) -> Frame | None:
        """Returns the newest frame not returned before, or None if no new frame arrives within the timeout."""

    @abstractmethod
    async def next(self, timeout: float | None = None) -> Frame | None:
        """Returns the next frame to arrive, or None if none arrives within the timeout.

        latest() still returns that frame, so this can watch the camera without taking frames from the mission.
        """

    @abstractmethod
    def received(self) -> Received:
        """Returns how much has come from the camera so far, for the dashboard to tell how fast it's coming."""
