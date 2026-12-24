"""Camera that reads the bv_bevy frame stream (docs/camera_frame_v1.md in bv_bevy)."""

import asyncio
import contextlib
import json
import time
from dataclasses import dataclass

import numpy as np

from bv_autonomy.components.camera.base import Camera
from bv_autonomy.components.camera.newest import Newest
from bv_autonomy.components.drone import Drone
from bv_autonomy.types import Frame, Intrinsics, Received

BEVY_INTRINSICS = Intrinsics(
    width=1920,
    height=1080,
    fx=1148.2004184838818,
    fy=1148.2004184838818,
    cx=960.0,
    cy=540.0,
    dist=np.zeros(5),
)

_RECONNECT_DELAY_S = 0.5


@dataclass
class BevyFrame(Frame):
    """A frame with the label and box of each of the world's targets in it."""

    targets: list[tuple[str, tuple[float, float, float, float]]]


class BevyCamera(Camera):
    """Connects to Bevy's TCP camera server, reconnecting whenever the stream drops.

    Frames are stamped with the drone's pose as they arrive. Only the newest one is
    kept, and it's decoded when asked for, so unread frames cost nothing.
    """

    def __init__(self, drone: Drone, host: str = "127.0.0.1", port: int = 7002):
        self._drone = drone
        self._host = host
        self._port = port
        self._task: asyncio.Task | None = None
        self._newest = Newest()
        self._bytes = 0

    async def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._receive_forever())

    async def stop(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task
        self._task = None
        self._newest.clear()

    async def latest(self, timeout: float | None = None) -> Frame | None:
        return await _decode(await self._newest.take(timeout))

    async def next(self, timeout: float | None = None) -> Frame | None:
        return await _decode(await self._newest.next(timeout))

    def received(self) -> Received:
        return Received(self._newest.count, self._bytes)

    async def _receive_forever(self) -> None:
        while True:
            with contextlib.suppress(OSError, asyncio.IncompleteReadError):
                await self._receive()
            await asyncio.sleep(_RECONNECT_DELAY_S)

    async def _receive(self) -> None:
        """Keeps the newest frame from one connection until it drops."""
        reader, writer = await asyncio.open_connection(self._host, self._port)
        try:
            while True:
                header = json.loads(await reader.readuntil())
                jpeg = await reader.readexactly(header["data_length"])
                self._bytes += len(jpeg)
                self._newest.put((jpeg, header, self._drone.pose(), time.monotonic()))
        finally:
            writer.close()


async def _decode(received: tuple | None) -> BevyFrame | None:
    """Turns what was received from Bevy into a frame, or returns None if nothing was."""
    if received is None:
        return None
    jpeg, header, pose, time_received = received
    return BevyFrame(
        image=await asyncio.to_thread(_decode_image, jpeg),
        time=time_received,
        pose=pose,
        intrinsics=_intrinsics(header),
        sequence=header["sequence"],
        targets=[(target["label"], tuple(target["box"])) for target in header["targets"]],
    )


def _decode_image(jpeg: bytes) -> np.ndarray:
    import cv2

    return cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)


def _intrinsics(header: dict) -> Intrinsics:
    return Intrinsics(
        width=header["width"], height=header["height"],
        fx=header["fx"], fy=header["fy"], cx=header["cx"], cy=header["cy"], dist=np.zeros(5),
    )
