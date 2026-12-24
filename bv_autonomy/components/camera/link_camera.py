"""Camera for a computer on the ground, reading the video the drone sends down with bv_link.

https://github.com/BuckeyeVertical/bv_link
"""

import asyncio
import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable

from bv_autonomy.components.camera.base import Camera
from bv_autonomy.components.camera.newest import Newest
from bv_autonomy.types import Frame, Intrinsics, Picture, Pose, Received, Waypoint

log = logging.getLogger(__name__)

_STAMP_WAIT_S = 0.05
_PTS_TOLERANCE_NS = 1_000_000

LINK_SOURCE = "udpsrc port=5600 buffer-size=4194304 caps=video/mpegts,systemstream=true"
JETSON_DECODER = "nvv4l2decoder ! nvvidconv ! video/x-raw,format=BGRx"
SOFTWARE_DECODER = "avdec_h265 ! videoconvert ! video/x-raw,format=BGRx"


class LinkCamera(Camera):
    """Receives frames from bv_link, each stamped on the drone with its pose when the photo was taken.

    Waiting for a frame blocks, so it runs in a thread. Each frame is handed to the event loop, which keeps
    only the newest one. Frames stamped without a position or attitude are skipped, because the drone's
    current pose is late by however long the video took to arrive and would put targets in the wrong place.
    The stream doesn't carry the lens calibration, so it's given here.

    A frame's time is when its picture arrived, before it was decoded, so a recording of the pictures matches it.
    """

    def __init__(self, intrinsics: Intrinsics, source: str = LINK_SOURCE, decoder: str = JETSON_DECODER):
        """Sets up a camera with the given lens, reading bv_link from a GStreamer source and decoding its H.265."""
        self._intrinsics = intrinsics
        self._source = source
        self._decoder = decoder
        self._receiver = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._skipping = False
        self._newest = Newest()
        self._arrivals: deque[tuple[int, float]] = deque()
        self._receive_picture: Callable[[Picture], None] = lambda picture: None

    async def start(self) -> None:
        if self._thread is not None:
            return
        self._receiver = _open(self._source, self._decoder, self._on_picture)
        self._arrivals.clear()
        self._receiver.start()
        self._loop = asyncio.get_running_loop()
        self._thread = threading.Thread(target=self._receive_forever, name="link-camera", daemon=True)
        self._thread.start()

    async def stop(self) -> None:
        if self._thread is None:
            return
        self._receiver.stop()
        await asyncio.to_thread(self._thread.join, 2.0)
        self._thread = None
        self._newest.clear()

    async def latest(self, timeout: float | None = None) -> Frame | None:
        frame = await self._newest.take(timeout)
        if frame is not None and frame.image.shape[:2] != (self._intrinsics.height, self._intrinsics.width):
            height, width = frame.image.shape[:2]
            raise ValueError(f"the drone sends {width}x{height} images, but the lens calibration is for "
                             f"{self._intrinsics.width}x{self._intrinsics.height}")
        return frame

    async def next(self, timeout: float | None = None) -> Frame | None:
        return await self._newest.next(timeout)

    def received(self) -> Received:
        return Received(self._newest.count, _bytes_received(self._receiver))

    def tap(self, receive: Callable[[Picture], None]) -> bool:
        self._receive_picture = receive
        return True

    def _on_picture(self, data: bytes, pts: int) -> None:
        """Notes when a picture arrived, and hands it over before it's decoded. Runs on GStreamer's thread."""
        arrived = time.monotonic()
        self._arrivals.append((pts, arrived))
        self._receive_picture(Picture(data, "h265", arrived))

    def _arrival(self, pts: int) -> float:
        """Returns when a decoded frame's picture arrived, forgetting the ones before it."""
        while len(self._arrivals) > 1 and self._arrivals[1][0] <= pts + _PTS_TOLERANCE_NS:
            self._arrivals.popleft()
        return self._arrivals[0][1]

    def _receive_forever(self) -> None:
        for received in self._receiver.frames():
            self._loop.call_soon_threadsafe(self._on_frame, received, self._arrival(received.pts_ns))

    def _on_frame(self, received, arrived: float) -> None:
        pose = _pose(received.meta)
        if (pose is None) != self._skipping:
            self._skipping = pose is None
            log.warning("skipping frames stamped without the drone's position or attitude" if self._skipping
                        else "frames are stamped with the drone's position and attitude again")
        if pose is None:
            return
        self._newest.put(Frame(
            image=received.image,
            time=arrived,
            pose=pose,
            intrinsics=self._intrinsics,
            sequence=received.meta.frame_seq,
        ))


def _open(source: str, decoder: str, on_picture: Callable[[bytes, int], None]):
    """Returns bv_link's receiver, which needs GStreamer and its Python bindings from the operating system.

    The source goes through an element that counts its bytes, because there are too many packets to count in Python.
    Each picture is passed on with its timestamp just before the decoder, in the form players and Foxglove take:
    whole, with the video's settings repeated at every key frame.
    """
    from bv_link.ground.receiver import Receiver
    from gi.repository import Gst

    def on_buffer(_element, buffer):
        on_picture(buffer.extract_dup(0, buffer.get_size()), buffer.pts)

    def on_element(_pipeline, _parent, element):
        if element.get_name() == "pictures":
            element.connect("handoff", on_buffer)

    Gst.init(None)
    receiver = Receiver(
        f"{source} ! identity name=counter",
        "h265parse config-interval=-1 ! video/x-h265,stream-format=byte-stream,alignment=au"
        f" ! identity name=pictures signal-handoffs=true ! {decoder}",
        _STAMP_WAIT_S, drop_frames=True)
    receiver.pipeline.connect("deep-element-added", on_element)
    return receiver


def _bytes_received(receiver) -> int:
    """Returns how many bytes of video have reached a receiver."""
    _, count = receiver.pipeline.get_by_name("counter").get_property("stats").get_uint64("num-bytes")
    return count


def _pose(meta) -> Pose | None:
    """Returns the drone's pose from a bv_link stamp, or None if the stamp is missing its position or attitude."""
    from bv_link.meta import NO_ATTITUDE, NO_POSITION

    if meta is None or meta.status & (NO_POSITION | NO_ATTITUDE):
        return None
    w, x, y, z = meta.q_vehicle
    return Pose(
        position=Waypoint(meta.lat_deg, meta.lon_deg, meta.alt_rel_m),
        roll=math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
        pitch=math.asin(2 * (w * y - z * x)),
        yaw=math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
        time=meta.t_exposure_us / 1e6,
    )
