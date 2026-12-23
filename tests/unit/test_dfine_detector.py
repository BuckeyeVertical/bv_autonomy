import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from bv_autonomy.components.detector import dfine_detector as dfine


@pytest.fixture
def model_loader(tmp_path, monkeypatch):
    weights = tmp_path / "best.pth"
    weights.write_bytes(b"test checkpoint")
    loader = Mock(return_value=object())
    monkeypatch.setattr(dfine, "_load", loader)
    monkeypatch.setattr(dfine, "free_gpu_memory", lambda: None)
    return weights, loader


async def test_detections_are_named_in_the_order_the_labels_were_given(model_loader, frame, monkeypatch):
    weights, loader = model_loader
    predict = Mock(return_value=[(1, [1.0, 2.0, 3.0, 4.0], 0.9), (0, [5.0, 6.0, 7.0, 8.0], 0.6)])
    monkeypatch.setattr(dfine, "_predict", predict)
    detector = dfine.DfineDetector(weights, labels=["person", "tent"], threshold=0.6, device="cpu")
    await detector.start()
    found = await detector.detect(frame)
    loader.assert_called_once_with(weights, 2, "cpu")
    assert predict.call_args.args == (loader.return_value, frame.image, 0.6)
    assert [(d.label, d.confidence, d.box) for d in found] == [
        ("tent", 0.9, (1.0, 2.0, 3.0, 4.0)), ("person", 0.6, (5.0, 6.0, 7.0, 8.0)),
    ]
    assert all(d.frame is frame for d in found)
    await detector.stop()


async def test_stop_waits_for_inference_and_restart_loads_again(model_loader, frame, monkeypatch):
    weights, loader = model_loader
    detector = dfine.DfineDetector(weights)
    entered, release, freed = threading.Event(), threading.Event(), threading.Event()

    def predict(*args):
        entered.set()
        assert release.wait(2), "test did not release inference"
        assert not freed.is_set()
        return []

    monkeypatch.setattr(dfine, "_predict", predict)
    monkeypatch.setattr(dfine, "free_gpu_memory", freed.set)
    await detector.start()
    await detector.start()
    loader.assert_called_once()
    inference = asyncio.create_task(detector.detect(frame))
    stopping = None
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        stopping = asyncio.create_task(detector.stop())
        await asyncio.sleep(0)
        assert not stopping.done()
    finally:
        release.set()
        await asyncio.wait_for(inference, 2)
        if stopping is not None:
            await asyncio.wait_for(stopping, 2)
    assert freed.is_set()
    with pytest.raises(RuntimeError, match="before start"):
        await detector.detect(frame)
    await detector.start()
    assert loader.call_count == 2
    await detector.stop()


async def test_missing_weights_and_a_threshold_out_of_range_are_refused(tmp_path):
    with pytest.raises(RuntimeError, match="missing.pth"):
        await dfine.DfineDetector(tmp_path / "missing.pth").start()
    with pytest.raises(ValueError, match="1.5"):
        dfine.DfineDetector(threshold=1.5)


def test_boxes_come_back_in_the_pixels_of_the_original_image():
    torch = pytest.importorskip("torch")
    seen = []

    class Model:
        device = torch.device("cpu")

        def __call__(self, pixel_values):
            seen.append(pixel_values)
            return SimpleNamespace(
                logits=torch.logit(torch.tensor([[[0.5, 0.1], [0.2, 0.75], [0.49, 0.4]]], dtype=torch.float64)),
                pred_boxes=torch.tensor([[[0.5, 0.5, 0.25, 0.5], [0.0, 1.0, 0.5, 0.5], [0.5, 0.5, 0.1, 0.1]]]),
            )

    image = np.zeros((100, 200, 3), np.uint8)
    image[..., 2] = 255
    found = dfine._predict(Model(), image, 0.5)
    assert seen[0].shape == (1, 3, 640, 640)
    assert [float(channel.mean()) for channel in seen[0][0]] == [1.0, 0.0, 0.0]
    assert [(class_id, box) for class_id, box, _ in found] == [(0, [75.0, 25.0, 125.0, 75.0]), (1, [0.0, 75.0, 50.0, 100.0])]
    assert [score for *_, score in found] == pytest.approx([0.5, 0.75])


def test_layers_are_renamed_and_attention_weights_are_split():
    torch = pytest.importorskip("torch")
    from bv_autonomy.components.detector.dfine_weights import to_transformers

    packed = torch.arange(12.0).reshape(6, 2)
    layer = torch.ones(1)
    renamed = to_transformers({
        "decoder.decoder.layers.3.self_attn.in_proj_weight": packed,
        "encoder.pan_blocks.1.cv3.1.conv.weight": layer,
        "backbone.stages.2.blocks.0.layers.1.conv2.bn.running_mean": layer,
        "decoder.dec_score_head.5.bias": layer,
        "decoder.decoder.up": layer,
        "decoder.up": layer,
        "decoder.anchors": layer,
    })
    assert set(renamed) == {
        "decoder.layers.3.self_attn.q_proj.weight",
        "decoder.layers.3.self_attn.k_proj.weight",
        "decoder.layers.3.self_attn.v_proj.weight",
        "encoder.pan_blocks.1.conv3.conv.weight",
        "backbone.model.encoder.stages.2.blocks.0.layers.1.conv2.normalization.running_mean",
        "decoder.class_embed.5.bias",
        "decoder.up",
    }
    assert torch.equal(renamed["decoder.layers.3.self_attn.k_proj.weight"], packed[2:4])
