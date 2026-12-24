from .base import Recorder
from .fake_recorder import FakeRecorder
from .null_recorder import NullRecorder
from .recorded import RecordedDetector, RecordedGcs, RecordedPayload

__all__ = ["Recorder", "FakeRecorder", "NullRecorder", "McapRecorder", "RecordedDetector", "RecordedGcs",
           "RecordedPayload"]


def __getattr__(name: str):
    if name == "McapRecorder":
        from .mcap_recorder import McapRecorder

        return McapRecorder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
