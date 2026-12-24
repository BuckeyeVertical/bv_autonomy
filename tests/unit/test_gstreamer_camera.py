import asyncio
import queue

import numpy as np
import pytest

from bv_autonomy.components.camera import gstreamer_camera
from bv_autonomy.components.camera.gstreamer_camera import GstreamerCamera
from bv_autonomy.types import Received


class StandInCapture:
    """Stands in for OpenCV reading a GStreamer pipeline, which pip's OpenCV can't do."""

    def __init__(self):
        self._images = queue.Queue()

    def isOpened(self):
        return True

    def read(self):
        image = self._images.get()
        return image is not None, image

    def release(self):
        pass

    def send(self, image):
        self._images.put(image)


@pytest.fixture
def capture(monkeypatch):
    capture = StandInCapture()
    monkeypatch.setattr(gstreamer_camera.cv2, "VideoCapture", lambda pipeline, backend: capture)
    return capture


async def test_a_frame_has_the_pose_it_arrived_at_and_can_be_watched_without_taking_it_from_the_mission(drone, frame, capture):
    camera = GstreamerCamera(drone, "a pipeline", frame.intrinsics)
    await camera.start()
    try:
        watching = asyncio.create_task(camera.next(timeout=2))
        await asyncio.sleep(0.01)
        image = np.zeros((100, 100, 3), np.uint8)
        capture.send(image)
        watched = await watching
        assert watched.image is image
        assert watched.pose.position == drone.position()
        assert watched.intrinsics is frame.intrinsics
        assert await camera.latest(timeout=0) is watched
        assert await camera.latest(timeout=0.01) is None
        assert camera.received() == Received(1)
    finally:
        capture.send(None)
        await camera.stop()
