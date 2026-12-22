from .base import Drone, PilotTookOver
from .fake_drone import FakeDrone

__all__ = ["Drone", "PilotTookOver", "FakeDrone", "MavsdkDrone"]


def __getattr__(name: str):
    if name == "MavsdkDrone":
        from .mavsdk_drone import MavsdkDrone

        return MavsdkDrone
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
