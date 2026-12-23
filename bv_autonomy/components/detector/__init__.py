from .base import Detector
from .bevy_detector import BevyDetector
from .fake_detector import FakeDetector

__all__ = ["BevyDetector", "Detector", "DfineDetector", "FakeDetector", "LtdetrDetector", "TensorrtDetector"]


def __getattr__(name: str):
    if name == "DfineDetector":
        from .dfine_detector import DfineDetector

        return DfineDetector
    if name == "LtdetrDetector":
        from .ltdetr_detector import LtdetrDetector

        return LtdetrDetector
    if name == "TensorrtDetector":
        from .tensorrt_detector import TensorrtDetector

        return TensorrtDetector
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
