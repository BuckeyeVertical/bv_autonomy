"""The aircraft's plate and clamp payload release, driven through PX4's actuator outputs, as in bv_core."""

import asyncio
import bisect
import itertools
import logging
import time
from dataclasses import dataclass

from mavsdk.asyncio.plugins.action import ActionError

from bv_autonomy.components.drone import MavsdkDrone
from bv_autonomy.components.payload.base import Payload

log = logging.getLogger(__name__)

_TICK_S = 0.02
_RETRY_S = 0.2
_SETTLE_TRIES = 10


@dataclass(frozen=True)
class Servo:
    """A servo on one of PX4's actuator sets, which maps commands onto the set's pulse range."""

    actuator_set: int
    min_us: float
    max_us: float

    def value(self, pulse_us: float) -> float:
        """Returns the actuator command that makes the servo emit this pulse width."""
        return 2.0 * (pulse_us - self.min_us) / (self.max_us - self.min_us) - 1.0


@dataclass(frozen=True)
class BrakePhase:
    """A stretch of the drop during which the clamp toggles at a steady rate."""

    duration_s: float
    toggle_s: float


@dataclass(frozen=True)
class Drop:
    """How one payload is dropped, with the plate position that releases it and how the clamp brakes it."""

    plate_us: float
    clamped_us: float
    phases: tuple[BrakePhase, ...]


@dataclass(frozen=True)
class PayloadConfig:
    """The plate and clamp servos, their resting positions, and how each payload is dropped."""

    plate: Servo
    clamp: Servo
    plate_hold_us: float
    unclamped_us: float
    pre_drop_s: float
    drops: dict[str, Drop]


AIRCRAFT_PAYLOAD = PayloadConfig(
    plate=Servo(actuator_set=2, min_us=800, max_us=2200),
    clamp=Servo(actuator_set=1, min_us=800, max_us=2200),
    plate_hold_us=1685,
    unclamped_us=1900,
    pre_drop_s=1.0,
    drops={
        "bottle": Drop(plate_us=2050, clamped_us=2020, phases=(BrakePhase(9.0, 0.15), BrakePhase(10.0, 0.1))),
        "beacon": Drop(plate_us=1360, clamped_us=2020, phases=(BrakePhase(8.0, 0.15), BrakePhase(20.0, 0.1))),
    },
)


class DropSequence:
    """Where the plate and clamp should be at each moment of one drop.

    The clamp brakes for pre_drop_s before the plate moves, then the plate stays at the drop position
    through the braking phases while the clamp toggles in one continuous rhythm.
    """

    def __init__(self, config: PayloadConfig, slot: str):
        self._config = config
        self._drop = config.drops[slot]
        before_drop = BrakePhase(config.pre_drop_s, self._drop.phases[0].toggle_s)
        self.phases = (before_drop, *self._drop.phases)
        *self._starts, self.total_s = itertools.accumulate((phase.duration_s for phase in self.phases), initial=0.0)
        self._flips = self._flip_times()

    def phase_at(self, elapsed_s: float) -> int:
        """Returns which phase this time into the drop falls in, where 0 is the one before the plate moves."""
        return bisect.bisect_right(self._starts, elapsed_s) - 1

    def positions_at(self, elapsed_s: float) -> tuple[float, float]:
        """Returns the plate and clamp pulse widths at this time into the drop."""
        plate = self._config.plate_hold_us if self.phase_at(elapsed_s) == 0 else self._drop.plate_us
        clamped = bisect.bisect_right(self._flips, elapsed_s) % 2 == 0
        return plate, self._drop.clamped_us if clamped else self._config.unclamped_us

    def _flip_times(self) -> list[float]:
        """Returns the times at which the clamp changes position, each one toggle after the last."""
        flips, t = [], 0.0
        while (t := t + self.phases[self.phase_at(t)].toggle_s) < self.total_s:
            flips.append(t)
        return flips


class WinchPayload(Payload):
    """The plate that holds both payloads and drops one at a time, with a clamp that brakes each fall.

    Every change commands both servos, so a lost command can't leave the plate where it was. Timing
    follows the clock, not PX4's replies, so a drop always takes the same time and a command PX4 doesn't
    confirm is sent again shortly after.
    """

    def __init__(self, drone: MavsdkDrone, config: PayloadConfig = AIRCRAFT_PAYLOAD):
        self._drone = drone
        self._config = config
        self._confirmed: tuple[float, float] | None = None
        self._retry_at = 0.0
        self._failing = False
        self._sent = 0
        self._unconfirmed = 0

    async def start(self) -> None:
        """Puts the plate at hold and opens the clamp, which PX4 keeps once the drone arms."""
        await self._settle(self._config.plate_hold_us, self._config.unclamped_us)

    async def stop(self) -> None:
        """Puts the plate at hold and opens the clamp, warning instead of raising if PX4 doesn't confirm it."""
        if not await self._set(self._config.plate_hold_us, self._config.unclamped_us):
            log.warning("payload rest position not confirmed while stopping")

    async def release(self, slot: str) -> None:
        """Drops the payload in the given slot and returns the plate and clamp to rest."""
        sequence = DropSequence(self._config, slot)
        self._sent = self._unconfirmed = 0
        current = None
        started = time.monotonic()
        try:
            while (elapsed := time.monotonic() - started) < sequence.total_s:
                if sequence.phase_at(elapsed) != current:
                    current = sequence.phase_at(elapsed)
                    phase = sequence.phases[current]
                    log.info("%s: plate %s, clamp toggling every %.0f ms for %g s", slot,
                             "open" if current else "still at hold", phase.toggle_s * 1000, phase.duration_s)
                await self._set(*sequence.positions_at(elapsed))
                await asyncio.sleep(_TICK_S)
        except BaseException:
            log.warning("%s: drop stopped, putting the plate back at hold", slot)
            await self._set(self._config.plate_hold_us, self._config.unclamped_us)
            raise
        await self._settle(self._config.plate_hold_us, self._config.unclamped_us)
        log.info("%s: dropped, plate back at hold and clamp open", slot)
        log.debug("%s drop sent %d servo commands, %d not confirmed", slot, self._sent, self._unconfirmed)

    async def pick_up(self) -> None:
        """Picks up a payload, which this mechanism can't do."""
        raise NotImplementedError("the plate and clamp can't pick up a payload")

    async def _settle(self, plate_us: float, clamp_us: float) -> None:
        """Commands these positions until PX4 confirms them, raising if it never does."""
        for _ in range(_SETTLE_TRIES):
            if await self._set(plate_us, clamp_us):
                return
            await asyncio.sleep(_RETRY_S)
        raise RuntimeError("PX4 didn't confirm the payload servo positions")

    async def _set(self, plate_us: float, clamp_us: float) -> bool:
        """Commands both servos unless PX4 already confirmed these positions, and returns whether it has."""
        wanted = (plate_us, clamp_us)
        if wanted == self._confirmed:
            return True
        if time.monotonic() < self._retry_at:
            return False
        self._sent += 1
        try:
            await self._drone.set_actuator(self._config.plate.actuator_set, self._config.plate.value(plate_us))
            await self._drone.set_actuator(self._config.clamp.actuator_set, self._config.clamp.value(clamp_us))
        except ActionError as error:
            self._unconfirmed += 1
            if not self._failing:
                log.warning("payload servo commands aren't being confirmed (%s); retrying", error)
                self._failing = True
            self._confirmed = None
            self._retry_at = time.monotonic() + _RETRY_S
            return False
        if self._failing:
            log.info("payload servo commands are confirmed again")
            self._failing = False
        self._confirmed = wanted
        return True
