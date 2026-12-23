"""Camera for a computer on the ground, reading the video the drone sends down with bv_link.

https://github.com/BuckeyeVertical/bv_link
"""

import asyncio
import logging
import math
import threading
import time

from bv_autonomy.components.camera.base import Camera
from bv_autonomy.types import Frame, Intrinsics, Pose, Waypoint

log = logging.getLogger(__name__)

_STAMP_WAIT_S = 0.05

LINK_SOURCE = "udpsrc port=5600 buffer-size=4194304 caps=video/mpegts,systemstream=true"
JETSON_DECODER = "nvv4l2decoder ! nvvidconv ! video/x-raw,format=BGRx"
SOFTWARE_DECODER = "avdec_h265 ! videoconvert ! video/x-raw,format=BGRx"


class LinkCamera(Camera):
    """Receives frames from bv_link, each stamped on the drone with its pose when the photo was taken.

    Waiting for a frame blocks, so it runs in a thread. Each frame is handed to the event loop, which keeps
    only the newest one. Frames stamped without a position or attitude are skipped, because the drone's
    current pose is late by however long the video took to arrive and would put targets in the wrong place.
    The stream doesn't carry the lens calibration, so it's given here.
    """

    def __init__(self, intrinsics: Intrinsics, source: str = LINK_SOURCE, decoder: str = JETSON_DECODER):
        """Sets up a camera with the given lens, reading bv_link from a GStreamer source and decoding its H.265."""
        self._intrinsics = intrinsics
        self._source = source
        self._decoder = decoder
        self._receiver = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stopping = threading.Event()
        self._skipping = False
        self._newest: Frame | None = None
        self._new_frame = asyncio.Event()

    async def start(self) -> None:
        if self._thread is not None:
            return
        self._receiver = _open(self._source, self._decoder)
        self._receiver.start()
        self._loop = asyncio.get_running_loop()
        self._stopping.clear()
        self._thread = threading.Thread(target=self._receive_forever, name="link-camera", daemon=True)
        self._thread.start()

    async def stop(self) -> None:
        if self._thread is None:
            return
        self._stopping.set()
        self._receiver.stop()
        await asyncio.to_thread(self._thread.join, 2.0)
        self._thread = None
        self._newest = None
        self._new_frame.clear()

    async def latest(self, timeout: float | None = None) -> Frame | None:
        if not self._new_frame.is_set():
            waiting = asyncio.ensure_future(self._new_frame.wait())
            try:
                await asyncio.wait({waiting}, timeout=timeout)
            finally:
                waiting.cancel()
            if not self._new_frame.is_set():
                return None
        self._new_frame.clear()
        height, width = self._newest.image.shape[:2]
        if (width, height) != (self._intrinsics.width, self._intrinsics.height):
            raise ValueError(f"the drone sends {width}x{height} images, but the lens calibration is for "
                             f"{self._intrinsics.width}x{self._intrinsics.height}")
        return self._newest

    def _receive_forever(self) -> None:
        for received in self._receiver.frames():
            if self._stopping.is_set():
                return
            self._loop.call_soon_threadsafe(self._on_frame, received)

    def _on_frame(self, received) -> None:
        if self._stopping.is_set():
            return
        pose = _pose(received.meta)
        if (pose is None) != self._skipping:
            self._skipping = pose is None
            log.warning("skipping frames stamped without the drone's position or attitude" if self._skipping
                        else "frames are stamped with the drone's position and attitude again")
        if pose is None:
            return
        self._newest = Frame(
            image=received.image,
            time=time.monotonic(),
            pose=pose,
            intrinsics=self._intrinsics,
            sequence=received.meta.frame_seq,
        )
        self._new_frame.set()


def _open(source: str, decoder: str):
    """Returns bv_link's receiver, which needs GStreamer and its Python bindings from the operating system."""
    from bv_link.ground.receiver import Receiver
    from gi.repository import Gst

    Gst.init(None)
    return Receiver(source, decoder, _STAMP_WAIT_S, drop_frames=True)


def _pose(meta) -> Pose | None:
    """Returns the drone's pose from a bv_link stamp, or None if the stamp is missing its position or attitude."""
    from bv_link.meta import NO_ATTITUDE, NO_POSITION

    if meta is None or meta.status & (NO_POSITION | NO_ATTITUDE):
        return None
    w, x, y, z = meta.q_vehicle
    return Pose(
        position=Waypoint(meta.lat_deg, meta.lon_deg, meta.alt_rel_m),
        roll=math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
        pitch=math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))),
        yaw=math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
        time=meta.t_exposure_us / 1e6,
    )
