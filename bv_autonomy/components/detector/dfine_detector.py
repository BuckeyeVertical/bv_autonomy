"""Detector using a D-FINE L checkpoint trained with the D-FINE repo."""

import asyncio
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from bv_autonomy import paths
from bv_autonomy.components.detector.base import Detector
from bv_autonomy.components.detector.gpu import best_device, free_gpu_memory
from bv_autonomy.types import Detection, Frame

INPUT_SIZE = (640, 640)


class DfineDetector(Detector):
    """Runs D-FINE on whole frames, one at a time, and keeps detections at or above the threshold.

    Each frame is resized to the model's 640 x 640 input, so a small object in a large frame can become
    too small to find. D-FINE checkpoints don't name their classes, so labels does, in the order they were
    trained.
    """

    def __init__(
        self,
        model_path: str | Path = paths.DFINE_WEIGHTS,
        labels: Sequence[str] = ("person",),
        threshold: float = 0.5,
        device: str | None = None,
    ):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be from 0 to 1, got {threshold}")
        self._model_path = Path(model_path).expanduser()
        self._labels = list(labels)
        self._threshold = threshold
        self._device = device
        self._model = None
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        if self._model is not None:
            return
        if not self._model_path.is_file():
            raise RuntimeError(f"D-FINE weights not found: {self._model_path}")
        self._model = await asyncio.to_thread(_load, self._model_path, len(self._labels), self._device)

    async def stop(self) -> None:
        async with self._lock:
            self._model = None
            await asyncio.to_thread(free_gpu_memory)

    async def detect(self, frame: Frame) -> list[Detection]:
        async with self._lock:
            if self._model is None:
                raise RuntimeError("DfineDetector.detect() called before start()")
            found = await asyncio.to_thread(_predict, self._model, frame.image, self._threshold)
        return [
            Detection(label=self._labels[class_id], confidence=score, box=tuple(box), frame=frame)
            for class_id, box, score in found
        ]


def _load(model_path: Path, class_count: int, device: str | None):
    from bv_autonomy.components.detector.dfine_weights import load_dfine

    return load_dfine(model_path, class_count).to(device or best_device())


def _predict(model, image_bgr: np.ndarray, threshold: float) -> list[tuple[int, list[float], float]]:
    """Returns the class, box in image pixels and score of each detection at or above the threshold."""
    import torch
    from torch.nn.functional import interpolate

    height, width = image_bgr.shape[:2]
    with torch.inference_mode():
        image = torch.from_numpy(image_bgr[:, :, ::-1].copy()).to(model.device).permute(2, 0, 1)[None].float() / 255
        output = model(pixel_values=interpolate(image, INPUT_SIZE, mode="bilinear", antialias=True))
        scores, class_ids = output.logits[0].sigmoid().max(-1)
        center, size = output.pred_boxes[0].split(2, dim=-1)
        boxes = torch.cat([center - size / 2, center + size / 2], dim=-1)
        boxes = boxes.clamp(0, 1) * boxes.new_tensor([width, height, width, height])
        keep = scores >= threshold
        return list(zip(class_ids[keep].tolist(), boxes[keep].tolist(), scores[keep].tolist()))
