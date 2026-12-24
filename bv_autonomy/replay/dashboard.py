"""The dashboard, showing a recorded flight instead of a live one."""

import base64

import cv2
import numpy as np
from aiohttp import web

from bv_autonomy.components.camera import Camera
from bv_autonomy.components.camera.newest import Newest
from bv_autonomy.components.gcs import BvGcs
from bv_autonomy.components.recorder.bag import Bag
from bv_autonomy.types import Frame, Intrinsics, Pose, Received, Screen, Waypoint

DASHBOARD_TOPICS = ["dashboard", "camera", "camera/frame"]


class ReplayedCamera(Camera):
    """Gives out the pictures of a recorded flight as they're played."""

    def __init__(self):
        self._newest = Newest()
        self._decoder = None
        self._about: dict | None = None

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def latest(self, timeout: float | None = None) -> Frame | None:
        return await self._newest.take(timeout)

    async def next(self, timeout: float | None = None) -> Frame | None:
        return await self._newest.next(timeout)

    def received(self) -> Received:
        return Received(self._newest.count)

    def describe(self, about: dict) -> None:
        """Sets the pose, lens and number of the frames that follow."""
        self._about = about

    def show(self, picture: dict, time: float) -> None:
        """Gives out a recorded picture, once what's known about its frame has been played."""
        image = self._decode(base64.b64decode(picture["data"]), picture["format"])
        if image is None or self._about is None:
            return
        pose, lens = self._about["pose"], self._about["intrinsics"]
        self._newest.put(Frame(
            image=image,
            time=time,
            pose=Pose(**{**pose, "position": Waypoint(**pose["position"])}),
            intrinsics=Intrinsics(**{**lens, "dist": np.array(lens["dist"])}),
            sequence=self._about["sequence"],
        ))

    def _decode(self, data: bytes, encoding: str) -> np.ndarray | None:
        """Returns a picture's image, or None for video that can't be decoded yet because it starts between key
        frames.
        """
        if encoding == "jpeg":
            return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        import av

        if self._decoder is None:
            self._decoder = av.CodecContext.create("hevc", "r")
            self._decoder.flags |= av.codec.context.Flags.low_delay
        try:
            frames = self._decoder.decode(av.Packet(data))
        except av.error.InvalidDataError:
            return None
        return frames[-1].to_ndarray(format="bgr24") if frames else None


class ReplayedDashboard(BvGcs):
    """Serves the page what it was sent during the flight. Its buttons do nothing."""

    def __init__(self, bag: Bag, camera: Camera, port: int):
        super().__init__(drone=None, camera=camera, port=port)
        self._pictures = {picture["frame_id"]: base64.b64decode(picture["data"])
                          for picture in (message.value() for message in bag.messages(["dashboard/pictures"]))}
        self._shown: dict = {}

    def show(self, state: dict) -> None:
        """Shows the page what it was sent at one moment."""
        self._shown = state

    def screen(self) -> Screen:
        return Screen(self._shown, self._pictures)

    async def _crop_handler(self, request: web.Request) -> web.Response:
        """Sends a picture by its recorded address, to which the page adds how many times it has tried."""
        address, _, _attempt = request.path_qs.partition("&")
        return web.Response(body=self._pictures[address], content_type="image/jpeg")
