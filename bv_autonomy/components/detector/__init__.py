from .base import Detector
from .fake_detector import FakeDetector

__all__ = ["Detector", "DfineDetector", "FakeDetector", "LtdetrDetector"]


def __getattr__(name: str):
    if name == "DfineDetector":
        from .dfine_detector import DfineDetector

        return DfineDetector
    if name == "LtdetrDetector":
        from .ltdetr_detector import LtdetrDetector

        return LtdetrDetector
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
