"""Recorder for runs that aren't recorded: it keeps nothing."""

from collections.abc import Coroutine

from bv_autonomy.components.recorder.base import Recorder
from bv_autonomy.types import Detection, Frame


class NullRecorder(Recorder):
    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    def record(self, topic: str, value) -> None:
        pass

    def record_jpeg(self, topic: str, name: str, jpeg: bytes) -> None:
        pass

    def record_detections(self, frame: Frame, detections: list[Detection]) -> None:
        pass

    def follow(self, source: Coroutine) -> None:
        source.close()
