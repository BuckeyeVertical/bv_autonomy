from bv_autonomy.components.camera import LinkCamera, SiyiA8Camera
from bv_autonomy.components.camera.siyi_a8_camera import SIYI_A8_INTRINSICS
from bv_autonomy.components.drone import MavsdkDrone
from bv_autonomy.components.payload import FakePayload
from bv_autonomy.components.platform.base import GROUND_ADDRESS, ONBOARD_ADDRESS, ONBOARD_VIDEO_FPS, Platform


class X650Platform(Platform):
    """The X650, with the SIYI A8 mini. It carries no payload."""

    def __init__(self, offboard: bool = False, address: str | None = None):
        """Sets up the aircraft for a computer on board, or for one on the ground if offboard."""
        if offboard:
            self.drone = MavsdkDrone(address or GROUND_ADDRESS)
            self.camera = LinkCamera(SIYI_A8_INTRINSICS)
        else:
            self.drone = MavsdkDrone(address or ONBOARD_ADDRESS)
            self.camera = SiyiA8Camera(self.drone)
            self.max_video_fps = ONBOARD_VIDEO_FPS
        self.payload = FakePayload()
        self.intrinsics = SIYI_A8_INTRINSICS
