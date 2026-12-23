"""Detector that 'sees' placed targets by projecting them into the frame, with optional misses and noise."""

import asyncio
import random

from bv_autonomy.components.detector.base import Detector
from bv_autonomy.components.platform.fake_world import Target, project
from bv_autonomy.types import Detection, Frame


class FakeDetector(Detector):
    """Reports every target in view from the frame's pose, without looking at the pixels.

    miss_rate drops a detection at random, false_rate adds one of false_label somewhere in the frame, and
    box_noise_px jitters the box, so mission logic that confirms over several frames gets exercised.
    detect_s is how long each frame takes, like a real model. seed makes a run repeatable.
    """

    def __init__(self, targets: list[Target], confidence: float = 0.9, miss_rate: float = 0.0,
                 box_noise_px: float = 0.0, seed: int | None = None, false_rate: float = 0.0,
                 false_label: str = "person", detect_s: float = 0.0):
        self._targets = list(targets)
        self._confidence = confidence
        self._miss_rate = miss_rate
        self._noise = box_noise_px
        self._random = random.Random(seed)
        self._false_rate = false_rate
        self._false_label = false_label
        self._detect_s = detect_s
        self._started = False

    async def start(self) -> None:
        self._started = True

    async def stop(self) -> None:
        self._started = False

    async def detect(self, frame: Frame) -> list[Detection]:
        if not self._started:
            raise RuntimeError("FakeDetector.detect() called before start()")
        if self._detect_s:
            await asyncio.sleep(self._detect_s)
        height, width = frame.image.shape[:2]
        detections = []
        if self._random.random() < self._false_rate:
            x, y, size = self._random.uniform(0, width), self._random.uniform(0, height), min(width, height) * 0.03
            box = (max(0.0, x - size), max(0.0, y - size), min(width, x + size), min(height, y + size))
            detections.append(Detection(self._false_label, self._confidence, box, frame))
        for label, box in self._in_view(frame):
            if self._random.random() < self._miss_rate:
                continue
            if self._noise:
                box = tuple(v + self._random.gauss(0.0, self._noise) for v in box)
            detections.append(Detection(label, self._confidence, box, frame))
        return detections

    def _in_view(self, frame: Frame) -> list[tuple[str, tuple[float, float, float, float]]]:
        """Returns the label and box of each target in the frame."""
        height, width = frame.image.shape[:2]
        boxes = ((t.label, project(t, frame.pose, frame.intrinsics, width, height)) for t in self._targets)
        return [(label, box) for label, box in boxes if box is not None]
