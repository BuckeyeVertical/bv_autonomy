from abc import ABC, abstractmethod
from collections.abc import Callable

from bv_autonomy.types import Frame, Picture, Received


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

    def tap(self, receive: Callable[[Picture], None]) -> bool:
        """Hands over every picture from now on just as it was sent to this computer, from any thread.

        Returns False if this camera doesn't, because it isn't sent as video.
        """
        return False
