"""Server for the dashboard in the bv_gcs repo, which the operator opens in a browser.

    /ws               sends the page the whole state several times a second, and hears what the operator does
    /camera.jpg       the camera's next frame, shrunk
    /crop/<id>.jpg    the picture of the target being asked about
    /                 the page, once it's built in bv_gcs/web

The page keeps nothing of its own. It's sent everything it shows each time, so it's right again as soon as it
reconnects, and a button only looks pressed once the mission has been told.
"""

import asyncio
import contextlib
import logging
import math
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from aiohttp import WSMsgType, web

from bv_autonomy import paths
from bv_autonomy.components.camera import Camera
from bv_autonomy.components.drone import Drone
from bv_autonomy.components.gcs.base import Gcs
from bv_autonomy.types import ApprovalRequest

log = logging.getLogger(__name__)

_STATE_PERIOD_S = 0.2
_FRAME_TIMEOUT_S = 2.0
_SHUTDOWN_TIMEOUT_S = 0.5


@dataclass
class _Question:
    """A target the operator is being asked about."""

    request: ApprovalRequest
    timeout: float
    answer: asyncio.Future
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    asked: float = field(default_factory=time.monotonic)

    def describe(self) -> dict:
        """Returns what the page shows about the target, except its picture, which the page fetches by id."""
        left = max(0, math.ceil(self.asked + self.timeout - time.monotonic())) if self.timeout else None
        return {
            "id": self.id,
            "label": self.request.label,
            "position": asdict(self.request.position),
            "confidence": self.request.confidence,
            "hits": self.request.hits,
            "timeout": self.timeout,
            "seconds_left": left,
        }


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
        max_video_fps: float | None = None,
        host: str = "0.0.0.0",
        port: int = 8765,
        web_dist: str | Path = paths.GCS_WEB_DIST,
        video_width: int = 960,
        video_quality: int = 50,
    ):
        """Sets up the server for a drone and its camera, with the most pictures a second to send, or None for no
        limit, and the width and JPEG quality to send them at.
        """
        self._drone = drone
        self._camera = camera
        self._host = host
        self._port = port
        self._dist = Path(web_dist)
        self._video_width = video_width
        self._video_quality = video_quality
        self._video_period = 1 / max_video_fps if max_video_fps else 0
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

    async def ask(self, request: ApprovalRequest, timeout: float) -> bool | None:
        answer = asyncio.get_running_loop().create_future()
        self._question = _Question(request, timeout, answer)
        try:
            await asyncio.wait({answer}, timeout=timeout or None)
            return answer.result() if answer.done() else None
        finally:
            self._question = None

    def signal(self, name: str) -> asyncio.Event:
        return self._signals.setdefault(name, asyncio.Event())

    def _state(self) -> dict:
        """Returns everything the page shows: what the mission reported, the drone, the question, and which
        buttons are pressed.
        """
        return {
            **self._reports,
            "drone": asdict(self._drone.position()),
            "question": self._question.describe() if self._question is not None else None,
            "pressed": [name for name, signal in self._signals.items() if signal.is_set()],
        }

    def _on_message(self, message: dict) -> None:
        """Sets the signal of the button the operator pressed, or passes on their answer."""
        if message["type"] == "press":
            log.debug("operator pressed %s", message["button"])
            self.signal(message["button"]).set()
        else:
            self._on_answer(message["question"], message["approved"])

    def _on_answer(self, question_id: str, approved: bool) -> None:
        """Answers the question being asked, unless the operator was answering an older one."""
        if self._question is None or self._question.id != question_id:
            log.debug("ignoring an answer to a question that's no longer being asked")
            return
        log.debug("operator %s the %s", "approved" if approved else "rejected", self._question.request.label)
        self._question.answer.set_result(approved)
        self._question = None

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
            await page.send_json(self._state())
            with contextlib.suppress(asyncio.TimeoutError):
                message = await page.receive(timeout=_STATE_PERIOD_S)
                if message.type == WSMsgType.TEXT:
                    self._on_message(message.json())
        log.debug("dashboard closed on %s", request.remote)
        return page

    async def _camera_handler(self, _request: web.Request) -> web.Response:
        """Sends the camera's next frame, holding on first if the page is asking faster than the limit."""
        await asyncio.sleep(self._video_due - time.monotonic())
        self._video_due = time.monotonic() + self._video_period
        frame = await self._camera.next(timeout=_FRAME_TIMEOUT_S)
        if frame is None:
            raise web.HTTPServiceUnavailable(text="no picture from the camera")
        jpeg = await asyncio.to_thread(_shrink, frame.image, self._video_width, self._video_quality)
        return web.Response(body=jpeg, content_type="image/jpeg", headers={"Cache-Control": "no-store"})

    async def _crop_handler(self, request: web.Request) -> web.Response:
        if self._question is None or self._question.id != request.match_info["id"]:
            raise web.HTTPNotFound(text="that question is no longer being asked")
        return web.Response(body=self._question.request.crop, content_type="image/jpeg")

    async def _index_handler(self, _request: web.Request) -> web.FileResponse:
        return web.FileResponse(self._dist / "index.html", headers={"Cache-Control": "no-cache"})

    async def _no_frontend_handler(self, _request: web.Request) -> web.Response:
        return web.Response(text=f"bv_gcs frontend not found at {self._dist}; build it with npm run build in bv_gcs/web.\n")


def _shrink(image: np.ndarray, width: int, quality: int) -> bytes:
    """Returns an image as a JPEG of the given quality, no wider than the given width."""
    scale = min(1.0, width / image.shape[1])
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    _, jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return jpeg.tobytes()
