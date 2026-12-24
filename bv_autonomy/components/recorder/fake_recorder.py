"""Recorder that keeps what it's told in memory."""

import asyncio
import json
from collections.abc import Coroutine

from bv_autonomy.components.recorder.base import Recorder
from bv_autonomy.types import Detection, Frame


class FakeRecorder(Recorder):
    def __init__(self):
        self.recorded: list[tuple[str, object]] = []
        self.jpegs: list[tuple[str, str, bytes]] = []
        self.checked: list[tuple[Frame, list[Detection]]] = []
        self._tasks: list[asyncio.Task] = []

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()

    def record(self, topic: str, value) -> None:
        self.recorded.append((topic, json.loads(json.dumps(value))))

    def record_jpeg(self, topic: str, name: str, jpeg: bytes) -> None:
        self.jpegs.append((topic, name, jpeg))

    def record_detections(self, frame: Frame, detections: list[Detection]) -> None:
        self.checked.append((frame, detections))

    def follow(self, source: Coroutine) -> None:
        self._tasks.append(asyncio.create_task(source))
