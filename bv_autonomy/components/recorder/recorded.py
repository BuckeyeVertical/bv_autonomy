"""Components that record what goes through them and pass it on to the real one."""

import asyncio
from collections.abc import Sequence
from dataclasses import asdict

from bv_autonomy.components.detector import Detector
from bv_autonomy.components.gcs import Gcs
from bv_autonomy.components.payload import Payload
from bv_autonomy.components.recorder.base import Recorder
from bv_autonomy.types import Answer, ApprovalRequest, Detection, Frame, Screen

_SCREEN_PERIOD_S = 0.2


class RecordedDetector(Detector):
    """Records every frame that's checked, and what was found in it."""

    def __init__(self, detector: Detector, recorder: Recorder):
        self._detector = detector
        self._recorder = recorder

    async def start(self) -> None:
        await self._detector.start()

    async def stop(self) -> None:
        await self._detector.stop()

    async def detect(self, frame: Frame) -> list[Detection]:
        detections = await self._detector.detect(frame)
        self._recorder.record_detections(frame, detections)
        return detections


class RecordedPayload(Payload):
    """Records each release and pick up as it starts."""

    def __init__(self, payload: Payload, recorder: Recorder):
        self._payload = payload
        self._recorder = recorder

    async def start(self) -> None:
        await self._payload.start()

    async def stop(self) -> None:
        await self._payload.stop()

    async def release(self, slot: str) -> None:
        self._recorder.record("payload/release", slot)
        await self._payload.release(slot)

    async def pick_up(self) -> None:
        self._recorder.record("payload/pick_up", True)
        await self._payload.pick_up()


class RecordedGcs(Gcs):
    """Records every report, every answer from the operator, and everything their page shows, which includes the
    targets they're asked about. Button presses are in the log, which the recorder keeps too.
    """

    def __init__(self, gcs: Gcs, recorder: Recorder):
        self._gcs = gcs
        self._recorder = recorder

    async def start(self) -> None:
        await self._gcs.start()
        self._recorder.follow(self._record_screen())

    async def stop(self) -> None:
        await self._gcs.stop()

    def report(self, name: str, value) -> None:
        self._recorder.record(f"report/{name}", value)
        self._gcs.report(name, value)

    async def ask(self, requests: Sequence[ApprovalRequest], timeout: float,
                  rejected: Sequence[ApprovalRequest] = ()) -> Answer | None:
        answer = await self._gcs.ask(requests, timeout, rejected)
        self._recorder.record("operator/answer", answer and {
            "target": _describe(answer.request), "approved": answer.approved})
        return answer

    def signal(self, name: str) -> asyncio.Event:
        return self._gcs.signal(name)

    def screen(self) -> Screen | None:
        return self._gcs.screen()

    async def _record_screen(self) -> None:
        """Records what the page shows as often as it's sent, and each picture on it once."""
        kept = set()
        while (screen := self._gcs.screen()) is not None:
            self._recorder.record("dashboard", screen.state)
            for address, jpeg in screen.pictures.items():
                if address not in kept:
                    self._recorder.record_jpeg("dashboard/pictures", address, jpeg)
            kept = set(screen.pictures)
            await asyncio.sleep(_SCREEN_PERIOD_S)


def _describe(request: ApprovalRequest) -> dict:
    """Returns a target without its picture, which is recorded on the dashboard."""
    return {"id": request.id, "label": request.label, "position": asdict(request.position),
            "confidence": request.confidence, "hits": request.hits}
