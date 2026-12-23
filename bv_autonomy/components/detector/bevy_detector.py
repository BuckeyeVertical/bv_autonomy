"""Detector for bv_bevy's simulator that takes each target's box from Bevy, which knows where everything is."""

from collections.abc import Sequence

from bv_autonomy.components.detector.fake_detector import FakeDetector
from bv_autonomy.types import Frame


class BevyDetector(FakeDetector):
    """Finds the targets Bevy lists with each frame, so its boxes are on what the picture shows.

    It can miss some, report false ones and take as long as a real model, like FakeDetector. Frames have to
    come from BevyCamera.
    """

    def __init__(self, labels: Sequence[str] = ("person",), **options):
        """Sets up a detector for the given targets; options are FakeDetector's."""
        super().__init__([], **options)
        self._labels = set(labels)

    def _in_view(self, frame: Frame) -> list[tuple[str, tuple[float, float, float, float]]]:
        targets = getattr(frame, "targets", None)
        if targets is None:
            raise RuntimeError("frames have no target boxes, is bv_bevy up to date?")
        return [(label, box) for label, box in targets if label in self._labels]
