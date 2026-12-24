"""Server for the dashboard in the bv_gcs repo, which the operator opens in a browser.

    /ws               sends the page the whole state several times a second, and hears what the operator does
    /camera.jpg       the camera's next frame, shrunk
    /crop/<id>.jpg    the picture of a target being asked about, or of one that was rejected
    /                 the page, once it's built in bv_gcs/web

The page keeps nothing of its own. It's sent everything it shows each time, so it's right again as soon as it
reconnects, and a button only looks pressed once the mission has been told.
"""

import asyncio
import contextlib
import logging
import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from aiohttp import WSMsgType, web

from bv_autonomy import paths
from bv_autonomy.components.camera import Camera
from bv_autonomy.components.drone import Drone
from bv_autonomy.components.gcs.base import Gcs
from bv_autonomy.types import Answer, ApprovalRequest, Screen, VideoSettings

log = logging.getLogger(__name__)

_STATE_PERIOD_S = 0.2
_FRAME_TIMEOUT_S = 2.0
_SHUTDOWN_TIMEOUT_S = 0.5


@dataclass
class _Question:
    """The targets the operator is being asked about and the ones they can take back rejecting, until they answer
    about one of them.
    """

    requests: Sequence[ApprovalRequest]
    rejected: Sequence[ApprovalRequest]
    timeout: float
    answer: asyncio.Future
    asked: float = field(default_factory=time.monotonic)

    def unanswered(self, requests: Sequence[ApprovalRequest]) -> list[ApprovalRequest]:
        """Returns the targets in one of the lists that there's no answer about yet."""
        answered = self.answer.result().request if self.answer.done() else None
        return [request for request in requests if request is not answered]

    def seconds_left(self) -> int | None:
        """Returns how long the operator still has to answer, or None if they can take as long as they like."""
        return max(0, math.ceil(self.asked + self.timeout - time.monotonic())) if self.timeout else None


class BvGcs(Gcs):
    """Shows the operator the mission in their browser, and tells the mission what they do.

    It decides nothing: ask() returns None when nobody answers in time, a button only sets its signal, and what
    either means is up to the mission.

    The page asks for the video one picture at a time. A slow radio then lowers the frame rate instead of making
    the video late, and nothing is shrunk or sent while nobody is watching.
    """

    def __init__(
        self,
        drone: Drone,
        camera: Camera,
        video: VideoSettings = VideoSettings(),
        host: str = "0.0.0.0",
        port: int = 8765,
        web_dist: str | Path = paths.GCS_WEB_DIST,
    ):
        """Sets up the server for a drone and its camera, whose video it sends as the settings say."""
        self._drone = drone
        self._camera = camera
        self._host = host
        self._port = port
        self._dist = Path(web_dist)
        self._video = video
        self._video_due = 0.0

        self._runner: web.AppRunner | None = None
        self._reports: dict[str, object] = {}
        self._signals: dict[str, asyncio.Event] = {}
        self._question: _Question | None = None

    async def start(self) -> None:
        self._runner = web.AppRunner(self._build_app(), access_log=None, shutdown_timeout=_SHUTDOWN_TIMEOUT_S)
        await self._runner.setup()
        await web.TCPSite(self._runner, self._host, self._port).start()
        log.info("GCS dashboard on http://%s:%d", self._host, self._port)

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None

    def report(self, name: str, value) -> None:
        self._reports[name] = value

    async def ask(self, requests: Sequence[ApprovalRequest], timeout: float,
                  rejected: Sequence[ApprovalRequest] = ()) -> Answer | None:
        answer = asyncio.get_running_loop().create_future()
        self._question = _Question(requests, rejected, timeout, answer)
        try:
            await asyncio.wait({answer}, timeout=timeout or None)
            return answer.result() if answer.done() else None
        finally:
            self._question = None

    def signal(self, name: str) -> asyncio.Event:
        return self._signals.setdefault(name, asyncio.Event())

    def screen(self) -> Screen:
        """Returns everything the page shows: what the mission reported, the drone and when it was last heard from,
        how much has come from the camera, the targets waiting for an answer and the rejected ones with their
        pictures, and which buttons are pressed.
        """
        pose = self._drone.pose()
        state = {
            **self._reports,
            "now": time.monotonic(),
            "drone": {
                **asdict(pose.position),
                "heading": self._drone.heading(),
                "speed": self._drone.speed(),
                "battery": self._drone.battery(),
                "pilot_in_control": self._drone.pilot_in_control(),
                "last_heard": pose.time,
            },
            "home": asdict(self._drone.home()),
            "camera": asdict(self._camera.received()),
            "targets": [_describe(request) for request in self._waiting()],
            "rejected": [_describe(request) for request in self._rejected()],
            "seconds_to_answer": self._question.seconds_left() if self._question is not None else None,
            "pressed": [name for name, signal in self._signals.items() if signal.is_set()],
        }
        return Screen(state, {_address(request): request.crop for request in self._waiting() + self._rejected()})

    def _waiting(self) -> list[ApprovalRequest]:
        """Returns the targets the operator can answer about."""
        return self._question.unanswered(self._question.requests) if self._question is not None else []

    def _rejected(self) -> list[ApprovalRequest]:
        """Returns the targets the operator can take back rejecting."""
        return self._question.unanswered(self._question.rejected) if self._question is not None else []

    def _on_message(self, message: dict) -> None:
        """Sets the signal of the button the operator pressed, or passes on their answer."""
        if message["type"] == "press":
            log.debug("operator pressed %s", message["button"])
            self.signal(message["button"]).set()
        else:
            self._on_answer(message["target"], message["approved"])

    def _on_answer(self, target_id: str, approved: bool | None) -> None:
        """Passes on an answer about a target, unless the mission has stopped asking about it."""
        requests = self._rejected() if approved is None else self._waiting()
        request = next((request for request in requests if request.id == target_id), None)
        if request is None or self._question.answer.done():
            log.debug("ignoring an answer about a target that's no longer waiting for one")
            return
        log.debug("operator answered about the %s, approved: %s", request.label, approved)
        self._question.answer.set_result(Answer(request, approved))

    def _build_app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/ws", self._ws_handler)
        app.router.add_get("/camera.jpg", self._camera_handler)
        app.router.add_get("/crop/{id}.jpg", self._crop_handler)
        if (self._dist / "index.html").is_file():
            app.router.add_get("/", self._index_handler)
            app.router.add_static("/", self._dist)
        else:
            app.router.add_get("/", self._no_frontend_handler)
        return app

    async def _ws_handler(self, request: web.Request) -> web.WebSocketResponse:
        """Sends one page the state until it leaves, straight away after anything the operator does on it."""
        page = web.WebSocketResponse(heartbeat=20)
        await page.prepare(request)
        log.debug("dashboard opened on %s", request.remote)
        while not page.closed:
            await page.send_json(self.screen().state)
            with contextlib.suppress(asyncio.TimeoutError):
                message = await page.receive(timeout=_STATE_PERIOD_S)
                if message.type == WSMsgType.TEXT:
                    self._on_message(message.json())
        log.debug("dashboard closed on %s", request.remote)
        return page

    async def _camera_handler(self, _request: web.Request) -> web.Response:
        """Sends the camera's next frame, holding on first if the page is asking faster than the limit."""
        await asyncio.sleep(self._video_due - time.monotonic())
        self._video_due = time.monotonic() + (1 / self._video.max_fps if self._video.max_fps else 0)
        frame = await self._camera.next(timeout=_FRAME_TIMEOUT_S)
        if frame is None:
            raise web.HTTPServiceUnavailable(text="no picture from the camera")
        jpeg = await asyncio.to_thread(_shrink, frame.image, self._video.width, self._video.quality)
        return web.Response(body=jpeg, content_type="image/jpeg", headers={"Cache-Control": "no-store"})

    async def _crop_handler(self, request: web.Request) -> web.Response:
        for shown in self._waiting() + self._rejected():
            if shown.id == request.match_info["id"]:
                return web.Response(body=shown.crop, content_type="image/jpeg")
        raise web.HTTPNotFound(text="the mission is no longer asking about that target")

    async def _index_handler(self, _request: web.Request) -> web.FileResponse:
        return web.FileResponse(self._dist / "index.html", headers={"Cache-Control": "no-cache"})

    async def _no_frontend_handler(self, _request: web.Request) -> web.Response:
        return web.Response(text=f"bv_gcs frontend not found at {self._dist}; build it with npm run build in bv_gcs/web.\n")


def _describe(request: ApprovalRequest) -> dict:
    """Returns what the page shows about a target."""
    return {
        "id": request.id,
        "label": request.label,
        "position": asdict(request.position),
        "confidence": request.confidence,
        "hits": request.hits,
        "picture": _address(request),
    }


def _address(request: ApprovalRequest) -> str:
    """Returns the address of a target's picture. It changes whenever the picture does, so the page gets the new
    one.
    """
    return f"/crop/{request.id}.jpg?{hash(request.crop)}"


def _shrink(image: np.ndarray, width: int, quality: int) -> bytes:
    """Returns an image as a JPEG of the given quality, no wider than the given width."""
    scale = min(1.0, width / image.shape[1])
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    _, jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return jpeg.tobytes()
