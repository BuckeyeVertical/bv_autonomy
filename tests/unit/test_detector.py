from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from bv_autonomy.components.detector import ltdetr_detector as ltdetr


@pytest.fixture
def model_loader(tmp_path, monkeypatch):
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"test checkpoint")
    loader = Mock(return_value=SimpleNamespace(classes={0: "person", 1: "tent", 2: "marker"}))
    monkeypatch.setattr(ltdetr, "_load", loader)
    monkeypatch.setattr(ltdetr, "free_gpu_memory", lambda: None)
    return weights, loader


async def test_each_label_has_its_own_threshold_or_the_default(model_loader, frame, monkeypatch):
    weights, _ = model_loader
    detector = ltdetr.LtdetrDetector(weights, thresholds={"person": 0.75, "tent": 0.25}, default_threshold=0.5)
    predict = Mock(return_value=[
        ("person", [0.0, 1.0, 2.0, 3.0], 0.74), ("person", [4.0, 5.0, 6.0, 7.0], 0.75),
        ("tent", [8.0, 9.0, 10.0, 11.0], 0.24), ("tent", [12.0, 13.0, 14.0, 15.0], 0.25),
        ("marker", [16.0, 17.0, 18.0, 19.0], 0.49), ("marker", [20.0, 21.0, 22.0, 23.0], 0.5),
    ])
    monkeypatch.setattr(ltdetr, "_predict", predict)
    await detector.start()
    found = await detector.detect(frame)
    assert [(d.label, d.confidence, d.box) for d in found] == [
        ("person", 0.75, (4.0, 5.0, 6.0, 7.0)), ("tent", 0.25, (12.0, 13.0, 14.0, 15.0)),
        ("marker", 0.5, (20.0, 21.0, 22.0, 23.0)),
    ]
    assert all(d.frame is frame for d in found)
    assert predict.call_args.args[1] is frame.image
    assert predict.call_args.args[2] == 0.25


def test_predictions_are_named_by_the_checkpoints_own_classes():
    torch = pytest.importorskip("torch")
    pytest.importorskip("PIL")
    image = np.zeros((6, 8, 3), np.uint8)
    image[:, :, 0] = 255
    asked = []

    def predict(picture, threshold):
        asked.append((picture.size, picture.getpixel((0, 0)), threshold))
        return {"labels": torch.tensor([7, 3]), "bboxes": torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]),
                "scores": torch.tensor([0.75, 0.5])}

    model = SimpleNamespace(classes={3: "person", 7: "tent"}, predict=predict)
    assert ltdetr._predict(model, image, 0.25) == [
        ("tent", [1.0, 2.0, 3.0, 4.0], 0.75), ("person", [5.0, 6.0, 7.0, 8.0], 0.5),
    ]
    assert asked == [((8, 6), (0, 0, 255), 0.25)]


async def test_it_loads_once_and_again_after_a_stop(model_loader, frame):
    weights, loader = model_loader
    detector = ltdetr.LtdetrDetector(weights)
    await detector.start()
    await detector.start()
    loader.assert_called_once()
    await detector.stop()
    with pytest.raises(RuntimeError, match="before start"):
        await detector.detect(frame)
    await detector.start()
    assert loader.call_count == 2


async def test_a_threshold_for_a_label_the_model_does_not_have_is_refused(model_loader, frame):
    weights, _ = model_loader
    detector = ltdetr.LtdetrDetector(weights, thresholds={"typo": 0.8})
    with pytest.raises(ValueError, match="typo"):
        await detector.start()
    with pytest.raises(RuntimeError, match="before start"):
        await detector.detect(frame)
