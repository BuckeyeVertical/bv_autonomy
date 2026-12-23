import ctypes
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from bv_autonomy.components.detector import tensorrt_detector as detector_module
from bv_autonomy.components.detector.tensorrt_detector import TensorrtDetector, slice_starts
from bv_autonomy.types import Frame

BATCH_RANGES = [(1, 1), (5, 5), (32, 32), (33, 33), (1, 33), (4, 12)]


class BlobEngine:
    """Finds the white blob in each image, and in blank images finds something that should never come back."""

    def __init__(self, smallest_batch, largest_batch):
        self.device = "cpu"
        self.input_size = (640, 640)
        self.smallest_batch, self.largest_batch = smallest_batch, largest_batch
        self.batches = []

    def run(self, images, sizes):
        import torch

        assert images.shape[1:] == (3, 640, 640) and sizes.shape == (len(images), 2)
        self.batches.append(len(images))
        boxes, scores = torch.zeros(len(images), 2, 4), torch.zeros(len(images), 2)
        for i, image in enumerate(images[:, 0]):
            rows, columns = torch.where(image > 0.9)
            if len(rows):
                box = torch.stack([columns.min(), rows.min(), columns.max() + 1, rows.max() + 1])
                boxes[i, 0], scores[i, 0] = box * sizes[i].repeat(2) / 640, 0.8
            elif not image.any():
                boxes[i, 0], scores[i, 0] = torch.tensor([1.0, 1.0, 9.0, 9.0]), 0.99
        return torch.zeros(len(images), 2, dtype=torch.int64), boxes, scores


def picture(width, height, box):
    image = np.full((height, width, 3), 100, np.uint8)
    x1, y1, x2, y2 = box
    image[y1:y2, x1:x2] = 255
    return image


def test_slices_reach_both_edges_and_share_at_least_the_overlap():
    for length, size, count in [(3840, 640, 8), (2160, 640, 4), (3840, 1280, 4), (2160, 1280, 2)]:
        starts = slice_starts(length, size, overlap=0.2)
        assert len(starts) == count
        assert (starts[0], starts[-1]) == (0, length - size)
        assert max(b - a for a, b in zip(starts, starts[1:])) <= size * 0.8
    assert slice_starts(500, 640, overlap=0.2) == [0]
    assert slice_starts(640, 640, overlap=0.2) == [0]


@pytest.mark.parametrize("smallest, largest", BATCH_RANGES)
def test_any_batch_size_finds_an_object_in_overlapping_slices_once(smallest, largest):
    pytest.importorskip("torchvision")
    engine = BlobEngine(smallest, largest)
    box = (3250, 540, 3310, 600)
    found = detector_module._predict(engine, picture(3840, 2160, box), 0.5, slice_size=640, overlap=0.2)
    assert [(class_id, tuple(found_box)) for class_id, found_box, _ in found] == [(0, box)]
    assert all(smallest <= size <= largest for size in engine.batches)
    assert sum(engine.batches) >= 32


@pytest.mark.parametrize("width, height, slice_size, box", [
    (3840, 2160, 1280, (1200, 1000, 1280, 1060)),
    (500, 400, 640, (100, 200, 140, 260)),
])
def test_boxes_are_in_frame_pixels_for_resized_slices_and_small_frames(width, height, slice_size, box):
    pytest.importorskip("torchvision")
    found = detector_module._predict(BlobEngine(1, 33), picture(width, height, box), 0.5, slice_size, 0.2)
    assert len(found) == 1
    assert found[0][1] == pytest.approx(box, abs=4)


async def test_labels_are_applied_and_classes_after_the_last_are_ignored(tmp_path, frame, monkeypatch):
    path = tmp_path / "dfine.engine"
    path.write_bytes(b"test engine")
    monkeypatch.setattr(detector_module, "_load", Mock(return_value="engine"))
    monkeypatch.setattr(detector_module, "free_gpu_memory", lambda: None)
    predict = Mock(return_value=[(0, [1.0, 2.0, 3.0, 4.0], 0.9), (1, [5.0, 6.0, 7.0, 8.0], 0.8)])
    monkeypatch.setattr(detector_module, "_predict", predict)
    detector = TensorrtDetector(path, threshold=0.4, slice_size=1280, overlap=0.1)
    with pytest.raises(RuntimeError, match="before start"):
        await detector.detect(frame)
    await detector.start()
    found = await detector.detect(frame)
    assert predict.call_args.args == ("engine", frame.image, 0.4, 1280, 0.1)
    assert [(d.label, d.confidence, d.box, d.frame) for d in found] == [("person", 0.9, (1.0, 2.0, 3.0, 4.0), frame)]
    await detector.stop()
    with pytest.raises(RuntimeError, match="before start"):
        await detector.detect(frame)


async def test_bad_settings_and_a_missing_engine_are_refused(tmp_path):
    with pytest.raises(ValueError, match="threshold"):
        TensorrtDetector(threshold=-0.1)
    with pytest.raises(ValueError, match="overlap"):
        TensorrtDetector(overlap=1.0)
    with pytest.raises(RuntimeError, match="missing.engine"):
        await TensorrtDetector(tmp_path / "missing.engine").start()


class FakeTensorrt:
    """Stands in for the tensorrt module with one engine, whose execution writes to the addresses it was given."""

    DataType = SimpleNamespace(FLOAT="float", HALF="half", INT32="int32", INT64="int64")
    TYPES = {"images": "float", "orig_target_sizes": "int64", "labels": "int64", "boxes": "float", "scores": "float"}

    def __init__(self, batch, batch_range=None, score=0.7, loads=True, names=None):
        self.batch, self.batch_range, self.score, self.loads = batch, batch_range, score, loads
        self.names = names or list(self.TYPES)
        self.num_io_tensors = len(self.names)
        self.shapes, self.addresses, self.batches = {}, {}, []

    Logger = Mock()

    def Runtime(self, logger):
        return SimpleNamespace(deserialize_cuda_engine=lambda data: self if self.loads else None)

    def get_tensor_name(self, index):
        return self.names[index]

    def get_tensor_dtype(self, name):
        return self.TYPES[name]

    def get_tensor_profile_shape(self, name, profile_index):
        smallest, largest = self.batch_range
        return [(size, 3, 640, 640) for size in (smallest, largest, largest)]

    def create_execution_context(self):
        return SimpleNamespace(
            set_input_shape=self.set_input_shape, infer_shapes=lambda: [], get_tensor_shape=self.get_output_shape,
            set_tensor_address=lambda name, address: self.addresses.update({name: address}) is None,
            execute_async_v3=self.execute)

    def get_tensor_shape(self, name):
        return (self.batch, 3, 640, 640)

    def set_input_shape(self, name, shape):
        self.shapes[name] = shape
        return self.batch in (-1, shape[0])

    def get_output_shape(self, name):
        batch = self.shapes["images"][0]
        return (batch, 300, 4) if name == "boxes" else (batch, 300)

    def execute(self, stream):
        batch = self.shapes["images"][0]
        self.batches.append(batch)
        sizes = np.ctypeslib.as_array((ctypes.c_int64 * (batch * 2)).from_address(self.addresses["orig_target_sizes"]))
        boxes = np.tile([0, 0, sizes[0] / 2, sizes[1] / 2], batch * 300)
        for name, kind, value in [("labels", ctypes.c_int64, 0), ("scores", ctypes.c_float, self.score),
                                  ("boxes", ctypes.c_float, boxes)]:
            count = batch * (1200 if name == "boxes" else 300)
            np.ctypeslib.as_array((kind * count).from_address(self.addresses[name]))[:] = value
        return True


@pytest.fixture
def load_engine(tmp_path, monkeypatch):
    """Loads an engine through the fake tensorrt module, with the CPU in place of the GPU."""
    torch = pytest.importorskip("torch")
    from bv_autonomy.components.detector import tensorrt_engine

    path = tmp_path / "dfine.engine"
    path.write_bytes(b"test engine")
    monkeypatch.setattr(tensorrt_engine, "DEVICE", "cpu")
    monkeypatch.setattr(torch.cuda, "Stream", Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())

    def load(tensorrt):
        monkeypatch.setitem(sys.modules, "tensorrt", tensorrt)
        return detector_module._load(path)

    return load


@pytest.mark.parametrize("batch, batch_range, expected", [
    (32, None, (32, 32)),
    (-1, (1, 33), (1, 33)),
    (-1, (4, 12), (4, 12)),
])
def test_an_engine_reports_the_batches_it_takes_and_returns_its_outputs(load_engine, batch, batch_range, expected):
    pytest.importorskip("torchvision")
    tensorrt = FakeTensorrt(batch, batch_range)
    engine = load_engine(tensorrt)
    assert (engine.smallest_batch, engine.largest_batch) == expected
    found = detector_module._predict(engine, picture(640, 640, (0, 0, 1, 1)), 0.5, 640, 0.2)
    assert [(class_id, box) for class_id, box, _ in found] == [(0, [0.0, 0.0, 320.0, 320.0])]
    assert found[0][2] == pytest.approx(0.7)
    assert all(expected[0] <= size <= expected[1] for size in tensorrt.batches)


@pytest.mark.parametrize("tensorrt, problem", [
    (FakeTensorrt(1, score=float("nan")), "NaN"),
    (FakeTensorrt(1, loads=False), "can't load"),
    (FakeTensorrt(1, names=["images", "boxes"]), "isn't a D-FINE or DEIMv2 engine"),
])
def test_an_engine_that_would_find_nothing_is_refused(load_engine, tensorrt, problem):
    with pytest.raises(RuntimeError, match=problem):
        load_engine(tensorrt)
