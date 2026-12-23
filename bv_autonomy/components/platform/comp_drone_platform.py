from bv_autonomy.components.camera import LinkCamera, Rx0Camera
from bv_autonomy.components.camera.rx0_camera import RX0_INTRINSICS
from bv_autonomy.components.drone import MavsdkDrone
from bv_autonomy.components.payload import WinchPayload
from bv_autonomy.components.platform.base import GROUND_ADDRESS, ONBOARD_ADDRESS, ONBOARD_VIDEO_FPS, Platform


class CompDronePlatform(Platform):
    """The competition aircraft, with the RX0 and the plate and clamp payload."""

    def __init__(self, offboard: bool = False, address: str | None = None):
        """Sets up the aircraft for a computer on board, or for one on the ground if offboard."""
        if offboard:
            self.drone = MavsdkDrone(address or GROUND_ADDRESS)
            self.camera = LinkCamera(RX0_INTRINSICS)
        else:
            self.drone = MavsdkDrone(address or ONBOARD_ADDRESS)
            self.camera = Rx0Camera(self.drone)
            self.max_video_fps = ONBOARD_VIDEO_FPS
        self.payload = WinchPayload(self.drone)
        self.intrinsics = RX0_INTRINSICS
