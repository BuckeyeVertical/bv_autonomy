import logging
from abc import ABC
from collections.abc import Awaitable, Callable

from bv_autonomy.components.camera import Camera
from bv_autonomy.components.drone import Drone
from bv_autonomy.components.payload import Payload
from bv_autonomy.types import Intrinsics, VideoSettings

log = logging.getLogger(__name__)

ONBOARD_ADDRESS = "serial:///dev/ttyTHS1:921600"
GROUND_ADDRESS = "udpin://0.0.0.0:14550"
ONBOARD_VIDEO = VideoSettings(width=960, quality=50, max_fps=10)


async def stop_all(*stops: Callable[[], Awaitable[None]]) -> None:
    """Runs each stop in order, carrying on past any that fail, then raises the first failure after logging each."""
    errors = []
    for stop in stops:
        try:
            await stop()
        except Exception as error:
            log.exception("%s failed while stopping", getattr(stop, "__qualname__", stop))
            errors.append(error)
    if errors:
        raise errors[0]


class Platform(ABC):
    """What a mission flies with: the parts that differ between the simulator and the aircraft.

    Implementations set these in their constructor. The dashboard's video is sharp by default, and has to be kept
    small when the computer is on board, where it shares the radio. sim_state is the address of the simulator's own
    record of where everything is, which an aircraft doesn't have. Flights are always recorded, except on a
    platform that turns always_record off, where a run is only recorded if it's asked for.
    """

    drone: Drone
    camera: Camera
    payload: Payload
    intrinsics: Intrinsics
    video: VideoSettings = VideoSettings()
    sim_state: tuple[str, int] | None = None
    always_record: bool = True

    async def start(self) -> None:
        """Connects the drone, then puts the payload at rest and starts the camera, which both need it."""
        await self.drone.connect()
        await self.payload.start()
        await self.camera.start()

    async def stop(self) -> None:
        """Stops the camera, leaves the payload at rest, then disconnects the drone."""
        await stop_all(self.camera.stop, self.payload.stop, self.drone.disconnect)
