import asyncio
import logging
from dataclasses import dataclass

from bv_autonomy import paths
from bv_autonomy.components.gcs import BvGcs
from bv_autonomy.components.platform import Platform, stop_all
from bv_autonomy.missions import base
from bv_autonomy.missions.base import Mission
from bv_autonomy.types import Waypoint, WaypointSequence

log = logging.getLogger(__name__)

MIN_BATTERY = 0.2

LAP_ALT = 48.768
LAP_SPEED = 10.0
LAP_COUNT = 2
LAP_TOLERANCE = 25.0


@dataclass(frozen=True)
class Site:
    """Where the mission flies: each version of the lap the judge can pick, by name."""

    laps: dict[str, WaypointSequence]


@dataclass
class MissionState(base.MissionState):
    """State of the mission at any time.

    Only whole laps are counted, so a resumed mission starts the lap it was on again. The rules require
    that after the safety pilot takes over.
    """

    path = paths.SUAS2027_STATE

    lap: WaypointSequence
    laps_left: int
    returning: bool = False

    @classmethod
    def new(cls, lap: WaypointSequence) -> "MissionState":
        """Creates the state for a new flight around the given lap."""
        return cls(lap=lap, laps_left=LAP_COUNT)

    @classmethod
    def from_dict(cls, data: dict) -> "MissionState":
        return cls(
            lap=WaypointSequence(Waypoint(**p) for p in data["lap"]),
            laps_left=data["laps_left"],
            returning=data["returning"],
        )


class Suas2027(Mission):
    """SUAS 2027: fly laps, then return home."""

    def __init__(self, state: MissionState, platform: Platform):
        self.state = state
        self.platform = platform
        self.drone = platform.drone
        self.gcs = BvGcs(drone=self.drone)

    async def run(self):
        async def fly():
            await self.takeoff(self.state.lap[0].alt)
            await self.laps(LAP_SPEED, LAP_TOLERANCE)

        if not self.state.returning:
            await self.until_called_home(fly())
        await self.return_home()

    async def until_called_home(self, flight):
        """Runs a flight, stopping it if the operator presses return home."""
        called_home = self.gcs.signal("return_home")
        called_home.clear()
        flying = asyncio.create_task(flight)
        pressed = asyncio.create_task(called_home.wait())
        try:
            done, _ = await asyncio.wait({flying, pressed}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            flying.cancel()
            pressed.cancel()
            await asyncio.wait({flying, pressed})
        if flying in done:
            flying.result()
        else:
            log.info("operator pressed return home")

    async def on_abort(self):
        """Holds the drone where it is so the mission can resume, unless the safety pilot is flying it."""
        self.gcs.report("mission_state", {"state": "aborted"})
        if self.drone.pilot_in_control():
            log.warning("leaving the drone to the safety pilot")
        elif self.drone.in_air():
            log.warning("holding where it is")
            await self.drone.hold()

    async def connect(self, resuming: bool = False):
        """Connects to the drone and starts the platform and GCS, and checks that it's safe to start."""
        log.info("%s with %d laps of %d points left", "resuming" if resuming else "starting a new mission",
                 self.state.laps_left, len(self.state.lap))
        await self.platform.start()
        home = self.drone.home()
        log.info("drone home at %.6f, %.6f, battery %.0f%%", home.lat, home.lon, self.drone.battery() * 100)
        await self.gcs.start()
        self.preflight_checks(resuming)
        log.info("preflight checks passed")

    async def disconnect(self):
        """Stops the GCS, then the platform."""
        await stop_all(self.gcs.stop, self.platform.stop)

    def preflight_checks(self, resuming: bool = False):
        """Raises if the drone isn't ready to start the mission."""
        if not resuming:
            if self.drone.in_air():
                raise RuntimeError("drone is already flying; not starting the mission")
            if self.drone.is_armed():
                raise RuntimeError("drone is already armed; disarm before starting")
        if self.drone.battery() < MIN_BATTERY:
            raise RuntimeError(f"battery at {self.drone.battery():.0%}; need at least {MIN_BATTERY:.0%}")

    async def takeoff(self, alt: float):
        """Arms and takes off to the given altitude."""
        if self.drone.in_air():
            return
        self.gcs.report("mission_state", {"state": "takeoff"})
        log.info("taking off to %.1f m", alt)
        await self.drone.arm()
        await self.drone.takeoff(alt)

    async def laps(self, speed: float, tolerance: float):
        """Flies the laps left, each from its first point back to it, stopping early if the operator ends laps."""
        lap, laps_left = self.state.lap, self.state.laps_left
        if not laps_left:
            return
        route = WaypointSequence(lap * laps_left + [lap[0]])
        self.gcs.report("mission_state", {"state": "lap"})
        log.info("flying %d laps", laps_left)
        end_laps = self.gcs.signal("end_laps")
        end_laps.clear()

        def record_progress(reached: int):
            if reached:
                log.debug("lap point %d of %d", reached, len(route))
            self.gcs.report_progress("lap", route, reached)
            left = laps_left - max(reached - 1, 0) // len(lap)
            if left != self.state.laps_left:
                log.info("lap done, %d left", left)
                self.state.laps_left = left
                self.state.save()

        flight = asyncio.create_task(self.drone.fly_mission(route, speed, tolerance, on_progress=record_progress))
        end_pushed = asyncio.create_task(end_laps.wait())
        try:
            done, _ = await asyncio.wait({flight, end_pushed}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            flight.cancel()
            end_pushed.cancel()
            await asyncio.wait({flight, end_pushed})
        if flight in done:
            flight.result()
            log.info("laps done")
        else:
            log.info("operator ended laps with %d left", self.state.laps_left)
            self.state.laps_left = 0
            self.state.save()
            await self.drone.hold()

    async def return_home(self):
        """Flies back to the home position and lands there."""
        self.state.returning = True
        self.state.save()
        self.gcs.report("mission_state", {"state": "return"})
        log.info("returning home")
        await self.drone.return_home()
        log.info("landed")
