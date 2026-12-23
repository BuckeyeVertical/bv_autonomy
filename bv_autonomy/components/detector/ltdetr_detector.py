"""Detector using a LightlyTrain LT-DETR checkpoint, as in bv_core's MLDetector."""

import asyncio
from pathlib import Path

import numpy as np

from bv_autonomy import paths
from bv_autonomy.components.detector.base import Detector
from bv_autonomy.components.detector.gpu import free_gpu_memory
from bv_autonomy.types import Detection, Frame


class LtdetrDetector(Detector):
    """Runs LT-DETR on whole frames, one at a time, and keeps detections above their label's threshold.

    Labels come from the checkpoint itself (e.g. {0: "person", 1: "tent"}). Thresholds are
    per label, like bv_core's detection_thresholds; labels left out use default_threshold.
    """

    def __init__(
        self,
        model_path: str | Path = paths.LTDETR_WEIGHTS,
        thresholds: dict[str, float] | None = None,
        default_threshold: float = 0.5,
        device: str | None = None,
    ):
        self._model_path = Path(model_path).expanduser()
        self._thresholds = dict(thresholds or {})
        self._default_threshold = default_threshold
        self._device = device
        self._model = None

    async def start(self) -> None:
        if self._model is not None:
            return
        if not self._model_path.is_file():
            raise RuntimeError(f"LT-DETR weights not found: {self._model_path}")
        model = await asyncio.to_thread(_load, self._model_path, self._device)
        unknown = set(self._thresholds) - set(model.classes.values())
        if unknown:
            raise ValueError(f"thresholds given for labels the model doesn't have: {sorted(unknown)}")
        self._model = model

    async def stop(self) -> None:
        self._model = None
        await asyncio.to_thread(free_gpu_memory)

    async def detect(self, frame: Frame) -> list[Detection]:
        if self._model is None:
            raise RuntimeError("LtdetrDetector.detect() called before start()")
        lowest = min([self._default_threshold, *self._thresholds.values()])
        found = await asyncio.to_thread(_predict, self._model, frame.image, lowest)
        return [
            Detection(label=label, confidence=score, box=tuple(box), frame=frame)
            for label, box, score in found if score >= self._thresholds.get(label, self._default_threshold)
        ]


def _load(model_path: Path, device: str | None):
    import lightly_train

    return lightly_train.load_model(str(model_path), device=device)


def _predict(model, image_bgr: np.ndarray, threshold: float) -> list[tuple[str, list[float], float]]:
    """Returns the label, box in image pixels and score of each detection above the threshold."""
    from PIL import Image

    found = model.predict(Image.fromarray(image_bgr[:, :, ::-1]), threshold=threshold)
    labels = [model.classes[class_id] for class_id in found["labels"].tolist()]
    return list(zip(labels, found["bboxes"].tolist(), found["scores"].tolist()))
