"""Detector that runs a D-FINE or DEIMv2 TensorRT engine on overlapping slices of each frame."""

import asyncio
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from bv_autonomy import paths
from bv_autonomy.components.detector.base import Detector
from bv_autonomy.components.detector.gpu import free_gpu_memory
from bv_autonomy.types import Detection, Frame

SAME_OBJECT_IOU = 0.5


class TensorrtDetector(Detector):
    """Cuts each frame into slices so small objects keep their detail, runs them through the engine in batches of
    whatever size it takes, and merges the boxes found twice where slices overlap.

    A slice_size larger than the engine's input is faster but shrinks what's in each slice: 640 makes 32 slices
    of a 4K frame, 1280 makes 8. Engines don't name their classes, so labels does, in the order they were
    trained; any class after the last label is ignored.
    """

    def __init__(
        self,
        engine_path: str | Path = paths.DFINE_ENGINE,
        labels: Sequence[str] = ("person",),
        threshold: float = 0.5,
        slice_size: int = 640,
        overlap: float = 0.2,
    ):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be from 0 to 1, got {threshold}")
        if not 0.0 <= overlap < 1.0:
            raise ValueError(f"overlap must be at least 0 and less than 1, got {overlap}")
        self._engine_path = Path(engine_path).expanduser()
        self._labels = list(labels)
        self._threshold = threshold
        self._slice_size = slice_size
        self._overlap = overlap
        self._engine = None
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        if self._engine is not None:
            return
        if not self._engine_path.is_file():
            raise RuntimeError(f"TensorRT engine not found: {self._engine_path}")
        self._engine = await asyncio.to_thread(_load, self._engine_path)

    async def stop(self) -> None:
        async with self._lock:
            self._engine = None
            await asyncio.to_thread(free_gpu_memory)

    async def detect(self, frame: Frame) -> list[Detection]:
        async with self._lock:
            if self._engine is None:
                raise RuntimeError("TensorrtDetector.detect() called before start()")
            found = await asyncio.to_thread(
                _predict, self._engine, frame.image, self._threshold, self._slice_size, self._overlap)
        return [
            Detection(label=self._labels[class_id], confidence=score, box=tuple(box), frame=frame)
            for class_id, box, score in found if class_id < len(self._labels)
        ]


def slice_starts(length: int, slice_size: int, overlap: float) -> list[int]:
    """Returns where slices start along one side of a frame, evenly spaced from edge to edge.

    Neighbors share at least the given fraction of a slice.
    """
    if length <= slice_size:
        return [0]
    gaps = math.ceil((length - slice_size) / (slice_size * (1 - overlap)))
    return [round(i * (length - slice_size) / gaps) for i in range(gaps + 1)]


def _load(engine_path: Path):
    """Loads the engine and runs it once, since one that returns NaN would otherwise look like finding nothing."""
    import torch
    from bv_autonomy.components.detector.tensorrt_engine import TensorrtEngine

    engine = TensorrtEngine(engine_path)
    noise = torch.rand(engine.smallest_batch, 3, *engine.input_size, device=engine.device)
    _, boxes, scores = _run_in_batches(engine, noise, engine.input_size[::-1])
    if not (boxes.isfinite().all() and scores.isfinite().all()):
        raise RuntimeError(f"{engine_path} returns NaN, which can happen in FP16; build it in FP32")
    return engine


def _predict(
    engine, image_bgr: np.ndarray, threshold: float, slice_size: int, overlap: float
) -> list[tuple[int, list[float], float]]:
    """Returns the class, box in image pixels and score of each detection at or above the threshold."""
    import torch
    from torch.nn.functional import interpolate, pad
    from torchvision.ops import batched_nms

    height, width = image_bgr.shape[:2]
    columns, rows = (slice_starts(length, slice_size, overlap) for length in (width, height))
    corners = [(x, y) for y in rows for x in columns]
    with torch.inference_mode():
        image = torch.tensor(image_bgr, device=engine.device).permute(2, 0, 1).flip(0)
        image = pad(image, (0, max(0, slice_size - width), 0, max(0, slice_size - height)))
        slices = torch.stack([image[:, y:y + slice_size, x:x + slice_size] for x, y in corners]).float() / 255
        if slices.shape[2:] != engine.input_size:
            slices = interpolate(slices, engine.input_size, mode="bilinear", antialias=True)

        class_ids, boxes, scores = _run_in_batches(engine, slices, (slice_size, slice_size))
        boxes = boxes + boxes.new_tensor(corners).repeat(1, 2)[:, None]
        boxes = boxes.clamp(min=0).minimum(boxes.new_tensor([width, height, width, height]))
        keep = scores >= threshold
        class_ids, boxes, scores = class_ids[keep].cpu(), boxes[keep].cpu(), scores[keep].cpu()
        merged = batched_nms(boxes, scores, class_ids, SAME_OBJECT_IOU)
        return list(zip(class_ids[merged].tolist(), boxes[merged].tolist(), scores[merged].tolist()))


def _run_in_batches(engine, images, box_size: tuple[int, int]):
    """Returns the engine's labels, boxes and scores for any number of images, with boxes scaled to box_size.

    A last batch too small for the engine is filled with blank images, whose results are dropped.
    """
    import torch

    results = []
    for batch in images.split(engine.largest_batch):
        blanks = batch.new_zeros(max(0, engine.smallest_batch - len(batch)), *batch.shape[1:])
        filled = torch.cat([batch, blanks])
        sizes = torch.tensor([box_size] * len(filled), device=engine.device)
        results.append([output[:len(batch)] for output in engine.run(filled, sizes)])
    class_ids, boxes, scores = (torch.cat(parts) for parts in zip(*results))
    return class_ids, boxes.float(), scores.float()
