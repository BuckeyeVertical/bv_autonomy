"""Sony RX0 II over HDMI capture (V4L2), with bv_core's calibration."""

import numpy as np

from bv_autonomy.components.camera.gstreamer_camera import GstreamerCamera, capture_pipeline
from bv_autonomy.components.drone import Drone
from bv_autonomy.types import Intrinsics

RX0_INTRINSICS = Intrinsics(
    width=3840,
    height=2160,
    fx=2296.4008369677636,
    fy=2312.535785524523,
    cx=1939.13003396931,
    cy=1056.8106645680252,
    dist=np.array([0.04454957, -0.10911878, -0.00299501, 0.00620382, 0.16651256]),
)


class Rx0Camera(GstreamerCamera):
    def __init__(self, drone: Drone, device: str = "/dev/video0", fps: int = 30):
        super().__init__(drone, capture_pipeline(RX0_INTRINSICS, device, fps), RX0_INTRINSICS)
