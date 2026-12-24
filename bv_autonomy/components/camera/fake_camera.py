"""Camera that draws placed targets on a plain background, stamped with the drone's pose."""

import asyncio
import contextlib
import time

import numpy as np

from bv_autonomy.components.camera.base import Camera
from bv_autonomy.components.camera.bevy_camera import BEVY_INTRINSICS
from bv_autonomy.components.camera.newest import Newest
from bv_autonomy.components.drone import Drone
from bv_autonomy.components.platform.fake_world import Target, project
from bv_autonomy.types import Frame, Intrinsics, Received


class FakeCamera(Camera):
    """Makes frames at a fixed rate. Targets are drawn as filled squares where they'd be seen."""

    def __init__(self, drone: Drone, targets: list[Target] | None = None,
                 intrinsics: Intrinsics = BEVY_INTRINSICS, fps: float = 15.0):
        self._drone = drone
        self._targets = list(targets or [])
        self._intrinsics = intrinsics
        self._period = 1.0 / fps
        self._sequence = 0
        self._newest = Newest()
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._produce())

    async def stop(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task
        self._task = None
        self._newest.clear()

    async def latest(self, timeout: float | None = None) -> Frame | None:
        return await self._newest.take(timeout)

    async def next(self, timeout: float | None = None) -> Frame | None:
        return await self._newest.next(timeout)

    def received(self) -> Received:
        return Received(self._newest.count)

    async def _produce(self) -> None:
        while True:
            pose = self._drone.pose()
            image = np.full((self._intrinsics.height, self._intrinsics.width, 3), (60, 120, 80), dtype=np.uint8)
            for target in self._targets:
                box = project(target, pose, self._intrinsics, self._intrinsics.width, self._intrinsics.height)
                if box is not None:
                    x1, y1, x2, y2 = (int(round(v)) for v in box)
                    image[y1:y2, x1:x2] = target.color_bgr
            self._sequence += 1
            self._newest.put(Frame(image, time.monotonic(), pose, self._intrinsics, self._sequence))
            await asyncio.sleep(self._period)
