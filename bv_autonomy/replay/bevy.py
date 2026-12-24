"""Shows bv_bevy where the drone was during a recorded flight, in place of Gazebo.

The messages are described in docs/sim_state_v1.md in bv_bevy.
"""

import asyncio
import json
import math
from collections.abc import Iterator

import numpy as np

from bv_autonomy.components.recorder.bag import Bag, BagMessage
from bv_autonomy.geo import offset_m
from bv_autonomy.types import Waypoint

SIM_STATE = "sim_state"
_STATES_PER_S = 30


class BevyServer:
    """Sends the state to every Bevy that connects."""

    def __init__(self, port: int):
        self._port = port
        self._server: asyncio.Server | None = None
        self._viewers: list[asyncio.StreamWriter] = []

    async def start(self) -> None:
        self._server = await asyncio.start_server(lambda _reader, writer: self._viewers.append(writer),
                                                  "127.0.0.1", self._port)

    async def stop(self) -> None:
        self._server.close()
        for viewer in self._viewers:
            viewer.close()

    def send(self, state: bytes) -> None:
        """Sends one state."""
        self._viewers = [viewer for viewer in self._viewers if not viewer.is_closing()]
        for viewer in self._viewers:
            viewer.write(state)


def bevy_states(bag: Bag, home: Waypoint, start: float) -> Iterator[BagMessage]:
    """Yields the states of a flight from a time on: the simulator's own if it was flown there, and otherwise ones
    made from the drone's telemetry, for a world centered on home.
    """
    recorded = bag.messages([SIM_STATE], start)
    first = next(recorded, None)
    if first is None:
        yield from _states_from_telemetry(bag, home, start)
    else:
        yield first
        yield from recorded


def _states_from_telemetry(bag: Bag, home: Waypoint, start: float) -> Iterator[BagMessage]:
    """Yields states filled in between the drone's poses, which come too slowly to look smooth."""
    times, poses = [], []
    for message in bag.messages(["telemetry"], start):
        pose = message.value()["pose"]
        east, north = offset_m(home, Waypoint(**pose["position"]))
        times.append(message.time)
        poses.append((east, north, pose["position"]["alt"], pose["roll"], pose["pitch"], pose["yaw"]))
    columns = np.array(poses).T
    columns[3:] = np.unwrap(columns[3:])
    for sequence, at in enumerate(np.arange(times[0], times[-1], 1 / _STATES_PER_S)):
        state = _state(sequence, at - times[0], *(float(np.interp(at, times, column)) for column in columns))
        yield BagMessage(SIM_STATE, at, json.dumps(state).encode() + b"\n")


def _state(sequence: int, seconds: float, east: float, north: float, up: float, roll: float, pitch: float,
           yaw: float) -> dict:
    """Returns one state, with the camera pointing straight down.

    Our yaw is clockwise from north and our pitch is up. Gazebo's yaw is counterclockwise from east and its pitch
    is down.
    """
    position, heading = [east, north, up], math.pi / 2 - yaw
    return {
        "schema": "bv.sim_state", "version": 1, "stream_id": "replay", "sequence": sequence,
        "sim_time_ns": int(seconds * 1e9), "frame_id": "gazebo_world",
        "entities": [
            {"id": "vehicle/x500", "kind": "vehicle", "position_m": position,
             "orientation_xyzw": _quaternion(roll, -pitch, heading)},
            {"id": "camera/drone", "kind": "camera", "position_m": position,
             "orientation_xyzw": _quaternion(0.0, math.pi / 2, heading)},
        ],
    }


def _quaternion(roll: float, pitch: float, yaw: float) -> list[float]:
    """Returns the x, y, z and w of a rotation by roll, then pitch, then yaw."""
    (sr, cr), (sp, cp), (sy, cy) = ((math.sin(angle / 2), math.cos(angle / 2)) for angle in (roll, pitch, yaw))
    return [sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy]
