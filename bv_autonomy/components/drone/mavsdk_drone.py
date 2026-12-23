"""Drone flown through MAVSDK (the native v4 binding), for PX4 in SITL or on the real aircraft."""

import asyncio
import contextlib
import logging
import math
import time
from collections.abc import Callable

from mavsdk import LogLevel, log_subscribe
from mavsdk.asyncio import ComponentType, Configuration, Mavsdk
from mavsdk.asyncio.plugins.action import ActionAsync, ActionError
from mavsdk.asyncio.plugins.mission import MissionAsync, MissionError, MissionItem, MissionPlan
from mavsdk.asyncio.plugins.telemetry import TelemetryAsync
from mavsdk.plugins.telemetry import FlightMode

from bv_autonomy.components.drone.base import Drone, PilotTookOver
from bv_autonomy.types import Pose, Waypoint, WaypointSequence

_EARTH_R = 6378137.0
_ACCEPT_TIMEOUT_S = 5.0
_RETRIES = 3
_STALL_S = 60.0
_CLOSER_M = 3.0
_MODE_GRACE_S = 2.0
_PILOT_MODES = {FlightMode.MANUAL, FlightMode.ALTCTL, FlightMode.POSCTL, FlightMode.ACRO, FlightMode.STABILIZED,
                FlightMode.RATTITUDE}

log = logging.getLogger(__name__)
_mavsdk_log = logging.getLogger("mavsdk")
_LOG_LEVELS = {LogLevel.DEBUG: logging.DEBUG, LogLevel.INFO: logging.INFO,
               LogLevel.WARN: logging.WARNING, LogLevel.ERROR: logging.ERROR}


class MavsdkDrone(Drone):
    """PX4 over MAVSDK. Altitudes are above home, which is above the ground on a flat field.

    goto flies a one-waypoint PX4 mission with relative altitude, as bv_core flew its routes.
    Every command is confirmed by telemetry, not by its acknowledgment alone, and is resent if
    PX4 doesn't show it took effect: acknowledgments get lost, which stalled bv_core's arming.

    Cancelling a command (e.g. cancelling run() mid-goto) does not stop the aircraft; PX4 keeps
    flying what it was told. Call hold(), land() or return_home() to stop it.

    If PX4 goes from flying itself to a mode flown with the sticks while armed, the pilot has taken over:
    whatever is running raises PilotTookOver and nothing more is sent, even if the pilot switches back.
    A new connection starts afresh, so resuming a mission can take control again.
    """

    def __init__(self, address: str = "udpin://0.0.0.0:14540"):
        """Sets up a drone that talks to PX4 through MAVSDK at the given connection address."""
        self._address = address
        self._mavsdk: Mavsdk | None = None
        self._action: ActionAsync | None = None
        self._mission: MissionAsync | None = None
        self._telemetry: TelemetryAsync | None = None
        self._tasks: list[asyncio.Task] = []

        self._position = None
        self._position_time = 0.0
        self._attitude = None
        self._home = None
        self._battery = None
        self._armed = False
        self._in_air = False
        self._flight_mode = FlightMode.UNKNOWN
        self._flying_itself = False
        self._pilot_took_over = False
        self._health = None
        self._mission_progress = None
        self._velocity = None

    async def connect(self, timeout: float = 30.0) -> None:
        """Connects to PX4 and waits until it has a position fix, a home position and telemetry."""
        log_subscribe(_forward_mavsdk_log)
        self._mavsdk = Mavsdk(Configuration.create_with_component_type(ComponentType.GROUND_STATION))
        await self._mavsdk.add_any_connection(self._address)
        system = await self._mavsdk.first_autopilot(timeout_s=timeout)
        if system is None:
            raise RuntimeError(f"no autopilot found at {self._address} within {timeout:.0f} s")
        self._action = ActionAsync(system)
        self._mission = MissionAsync(system)
        self._telemetry = TelemetryAsync(system)
        t = self._telemetry
        self._tasks = [
            asyncio.create_task(self._watch(t.subscribe_position(), self._on_position)),
            asyncio.create_task(self._watch(t.subscribe_attitude_euler(), self._set("_attitude"))),
            asyncio.create_task(self._watch(t.subscribe_velocity_ned(), self._set("_velocity"))),
            asyncio.create_task(self._watch(t.subscribe_home(), self._set("_home"))),
            asyncio.create_task(self._watch(t.subscribe_battery(), self._set("_battery"))),
            asyncio.create_task(self._watch(t.subscribe_armed(), self._set("_armed"))),
            asyncio.create_task(self._watch(t.subscribe_in_air(), self._set("_in_air"))),
            asyncio.create_task(self._watch(t.subscribe_flight_mode(), self._on_flight_mode)),
            asyncio.create_task(self._watch(t.subscribe_health(), self._set("_health"))),
            asyncio.create_task(self._watch(self._mission.subscribe_mission_progress(), self._set("_mission_progress"))),
        ]
        await self._wait(
            lambda: self._position is not None and self._attitude is not None and self._home is not None
            and self._battery is not None and self._velocity is not None and self._health is not None
            and self._health.is_global_position_ok and self._health.is_home_position_ok,
            timeout, "a position fix, home position and telemetry",
        )
        await self._mission.set_return_to_launch_after_mission(False)
        log.info("connected to PX4 at %s", self._address)

    async def disconnect(self) -> None:
        """Releases MAVSDK's plugins, then ends the telemetry tasks, then releases the connection."""
        for plugin in (self._action, self._mission, self._telemetry):
            if plugin is not None:
                plugin.destroy()
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []
        if self._mavsdk is not None:
            self._mavsdk.destroy()
        self._action = self._mission = self._telemetry = self._mavsdk = None

    async def arm(self) -> None:
        await self._command(self._action.arm, lambda: self._armed, "arm")

    async def disarm(self) -> None:
        await self._command(self._action.disarm, lambda: not self._armed, "disarm")

    async def takeoff(self, alt: float) -> None:
        await self._action.set_takeoff_altitude(alt)
        await self._command(
            self._action.takeoff, lambda: self._in_air or self._flight_mode == FlightMode.TAKEOFF, "take off"
        )
        await self._wait(lambda: self._position.relative_altitude_m >= alt - 0.5, alt / 0.5 + 30, f"reaching {alt} m")

    async def goto(self, point: Waypoint, speed: float | None = None, tolerance: float = 1.0) -> None:
        if _distance_m(self.position(), point) <= tolerance:
            return
        await self._start_mission([_mission_item(point, speed, tolerance, fly_through=False)], point, tolerance)
        await self._wait_for_progress(
            lambda: _distance_m(self.position(), point) <= tolerance,
            lambda: _distance_m(self.position(), point),
            {FlightMode.MISSION},
            f"flying to {point}",
        )

    async def fly_mission(
        self,
        route: WaypointSequence,
        speed: float | None = None,
        tolerance: float = 1.0,
        on_progress: Callable[[int], None] | None = None,
    ) -> None:
        if len(route) == 1 and _distance_m(self.position(), route[0]) <= tolerance:
            if on_progress:
                on_progress(0)
                on_progress(1)
            return
        items = [_mission_item(point, speed, tolerance, fly_through=True) for point in route]
        await self._start_mission(items, route[-1], tolerance)

        def finished():
            progress = self._mission_progress
            return progress is not None and progress.total == len(items) and progress.current >= progress.total

        def to_next_point():
            progress = self._mission_progress
            next_index = progress.current if progress is not None and progress.total == len(items) else 0
            return _distance_m(self.position(), route[min(next_index, len(route) - 1)])

        reporter = asyncio.create_task(self._report_progress(len(items), on_progress)) if on_progress else None
        try:
            await self._wait_for_progress(
                finished, to_next_point, {FlightMode.MISSION}, f"flying a {len(items)}-point mission"
            )
        finally:
            if reporter:
                reporter.cancel()
        if on_progress:
            on_progress(len(items))

    async def set_actuator(self, actuator_set: int, value: float) -> None:
        """Sets the outputs PX4 assigns to an actuator set to a value between minus one and one."""
        await self._action.set_actuator(actuator_set, value)

    async def hold(self) -> None:
        """Switches PX4 to hold and waits for the drone to come to a stop."""
        await self._command(self._action.hold, lambda: self._flight_mode == FlightMode.HOLD, "hold")
        await self._wait(lambda: self._ground_speed() < 0.3, 15, "the drone to stop")

    async def land(self) -> None:
        await self._command(
            self._action.land, lambda: self._flight_mode == FlightMode.LAND or not self._in_air, "land"
        )
        await self._wait(lambda: not self._in_air, self.position().alt / 0.5 + 30, "landing")

    async def return_home(self) -> None:
        await self._command(
            self._action.return_to_launch,
            lambda: self._flight_mode == FlightMode.RETURN_TO_LAUNCH or not self._in_air,
            "return home",
        )
        home = self.home()

        def left_to_go():
            p = self.position()
            return _distance_m(Waypoint(p.lat, p.lon, 0.0), home) + p.alt

        await self._wait_for_progress(
            lambda: not self._in_air, left_to_go, {FlightMode.RETURN_TO_LAUNCH}, "returning home and landing"
        )

    def pose(self) -> Pose:
        a = self._attitude
        return Pose(
            position=self.position(),
            roll=math.radians(a.roll_deg),
            pitch=math.radians(a.pitch_deg),
            yaw=math.radians(a.yaw_deg),
            time=self._position_time,
        )

    def position(self) -> Waypoint:
        p = self._position
        return Waypoint(p.latitude_deg, p.longitude_deg, p.relative_altitude_m)

    def heading(self) -> float:
        return self._attitude.yaw_deg % 360.0

    def home(self) -> Waypoint | None:
        if self._home is None:
            return None
        return Waypoint(self._home.latitude_deg, self._home.longitude_deg, 0.0)

    def battery(self) -> float:
        return self._battery.remaining_percent / 100.0

    def is_armed(self) -> bool:
        return self._armed

    def in_air(self) -> bool:
        return self._in_air

    def pilot_in_control(self) -> bool:
        return self._pilot_took_over or self._flight_mode in _PILOT_MODES

    def _check_pilot(self) -> None:
        """Raises if the pilot has taken over."""
        if self._pilot_took_over:
            raise PilotTookOver("the safety pilot took over")

    async def _command(self, send, accepted, name: str, always_send: bool = False) -> None:
        """Sends a command until telemetry shows it took effect, retrying when PX4 doesn't respond."""
        error = None
        for attempt in range(_RETRIES):
            self._check_pilot()
            if accepted() and not (always_send and attempt == 0):
                return
            try:
                await send()
            except (ActionError, MissionError) as exc:
                error = exc
            with contextlib.suppress(TimeoutError):
                await self._wait(accepted, _ACCEPT_TIMEOUT_S, name)
                return
        raise RuntimeError(f"PX4 didn't {name} after {_RETRIES} tries (last error: {error})")

    async def _start_mission(self, items: list[MissionItem], last: Waypoint, tolerance: float) -> None:
        async def start():
            await self._mission.upload_mission(MissionPlan(items))
            self._check_pilot()
            await self._mission.start_mission()

        def started():
            progress = self._mission_progress
            return self._flight_mode == FlightMode.MISSION and (
                (progress is not None and progress.current < progress.total)
                or _distance_m(self.position(), last) <= tolerance
            )

        await self._command(start, started, "start the mission", always_send=True)
        await self._set_speed(items[0].speed_m_s)

    async def _set_speed(self, speed: float) -> None:
        """Sets the speed of the mission PX4 is flying, or leaves PX4's own if it's NaN.

        PX4 applies a mission item's speed only once the drone reaches it, so the flight to the first point
        needs this. If PX4 never confirms it, that flight is only slower, so this warns instead of raising.
        """
        if math.isnan(speed):
            return
        for _ in range(_RETRIES):
            self._check_pilot()
            try:
                await self._action.set_current_speed(speed)
                return
            except ActionError as exc:
                error = exc
        log.warning("PX4 didn't confirm a speed of %g m/s (%s)", speed, error)

    async def _report_progress(self, total: int, on_progress: Callable[[int], None]) -> None:
        """Calls on_progress with the number of points reached each time the mission moves on to the next
        point.
        """
        reported = None
        while True:
            progress = self._mission_progress
            if progress is not None and progress.total == total and progress.current != reported:
                reported = progress.current
                on_progress(min(reported, total))
            await asyncio.sleep(0.1)

    async def _wait_for_progress(self, done, remaining, modes: set[FlightMode], what: str) -> None:
        """Waits for a flight to finish for as long as it keeps making progress. Raises if PX4 leaves the
        expected flight modes or the drone stops getting closer to its goal.
        """
        last_item = self._mission_progress.current if self._mission_progress else None
        closest = remaining()
        last_progress = time.monotonic()
        left_modes = None
        while not done():
            self._check_pilot()
            now = time.monotonic()
            if self._flight_mode not in modes:
                left_modes = left_modes or now
                if now - left_modes > _MODE_GRACE_S:
                    raise RuntimeError(f"PX4 switched to {self._flight_mode.name} while {what}")
            else:
                left_modes = None
            item = self._mission_progress.current if self._mission_progress else None
            left = remaining()
            if item != last_item:
                last_item, closest, last_progress = item, left, now
            elif left < closest - _CLOSER_M:
                closest, last_progress = left, now
            elif now - last_progress > _STALL_S:
                raise TimeoutError(f"no progress for {_STALL_S:.0f} s while {what}")
            await asyncio.sleep(0.1)

    async def _wait(self, condition, timeout: float, what: str) -> None:
        deadline = time.monotonic() + timeout
        while not condition():
            self._check_pilot()
            if time.monotonic() > deadline:
                raise TimeoutError(f"timed out after {timeout:.0f} s waiting for {what}")
            await asyncio.sleep(0.05)

    async def _watch(self, stream, handle) -> None:
        async for value in stream:
            handle(value)

    def _ground_speed(self) -> float:
        return math.hypot(self._velocity.north_m_s, self._velocity.east_m_s)

    def _set(self, name: str):
        return lambda value: setattr(self, name, value)

    def _on_flight_mode(self, mode: FlightMode) -> None:
        if mode != self._flight_mode:
            log.debug("PX4 flight mode %s", mode.name)
        self._flight_mode = mode
        if mode in _PILOT_MODES and self._flying_itself and self._armed and not self._pilot_took_over:
            log.warning("the safety pilot took over in %s", mode.name)
            self._pilot_took_over = True
        if mode != FlightMode.UNKNOWN:
            self._flying_itself = mode not in _PILOT_MODES

    def _on_position(self, position) -> None:
        self._position = position
        self._position_time = time.monotonic()


def _mission_item(point: Waypoint, speed: float | None, tolerance: float, fly_through: bool) -> MissionItem:
    return MissionItem(
        latitude_deg=point.lat,
        longitude_deg=point.lon,
        relative_altitude_m=point.alt,
        speed_m_s=float("nan") if speed is None else speed,
        is_fly_through=fly_through,
        gimbal_pitch_deg=float("nan"),
        gimbal_yaw_deg=float("nan"),
        camera_action=MissionItem.CameraAction.NONE,
        loiter_time_s=float("nan"),
        camera_photo_interval_s=float("nan"),
        acceptance_radius_m=tolerance,
        yaw_deg=float("nan"),
        camera_photo_distance_m=float("nan"),
        vehicle_action=MissionItem.VehicleAction.NONE,
    )


def _distance_m(a: Waypoint, b: Waypoint) -> float:
    dx = _EARTH_R * math.radians(b.lon - a.lon) * math.cos(math.radians(a.lat))
    dy = _EARTH_R * math.radians(b.lat - a.lat)
    return math.sqrt(dx * dx + dy * dy + (b.alt - a.alt) ** 2)


def _forward_mavsdk_log(level: LogLevel, message: str, file: str | None, line: int) -> bool:
    """Passes one of MAVSDK's own messages to Python's logging, so MAVSDK doesn't print it as well."""
    _mavsdk_log.log(_LOG_LEVELS.get(level, logging.INFO), message)
    return True
