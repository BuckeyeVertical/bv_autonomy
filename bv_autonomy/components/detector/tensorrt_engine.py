"""Runs a TensorRT engine built from a D-FINE or DEIMv2 ONNX export. The two take the same inputs and return the
same outputs. TensorRT comes with JetPack, not from pip.
"""

from pathlib import Path

DEVICE = "cuda"
INPUTS = ("images", "orig_target_sizes")
OUTPUTS = ("labels", "boxes", "scores")


class TensorrtEngine:
    """An engine loaded on the GPU, which takes any batch from smallest_batch to largest_batch images.

    The two are equal for an engine built for one batch size. For an engine with several optimization profiles,
    only the first is used.
    """

    def __init__(self, engine_path: Path):
        import tensorrt as trt
        import torch

        self.device = torch.device(DEVICE)
        self._stream = torch.cuda.Stream()
        self._engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(engine_path.read_bytes())
        if self._engine is None:
            raise RuntimeError(f"TensorRT can't load {engine_path}; an engine only runs on the kind of GPU and the "
                               "TensorRT version it was built with")
        names = {self._engine.get_tensor_name(i) for i in range(self._engine.num_io_tensors)}
        if names != {*INPUTS, *OUTPUTS}:
            raise RuntimeError(f"{engine_path} isn't a D-FINE or DEIMv2 engine; it has {sorted(names)}")
        self._context = self._engine.create_execution_context()
        torch_types = {
            trt.DataType.FLOAT: torch.float32,
            trt.DataType.HALF: torch.float16,
            trt.DataType.INT32: torch.int32,
            trt.DataType.INT64: torch.int64,
        }
        self._types = {name: torch_types[self._engine.get_tensor_dtype(name)] for name in names}

        batch, _, height, width = self._engine.get_tensor_shape("images")
        self.input_size = (height, width)
        self.smallest_batch = self.largest_batch = batch
        if batch == -1:
            smallest, _, largest = self._engine.get_tensor_profile_shape("images", 0)
            self.smallest_batch, self.largest_batch = smallest[0], largest[0]

    def run(self, images, sizes):
        """Returns the labels, boxes and scores for a batch of RGB images scaled from 0 to 1.

        Sizes is the width and height each image's boxes are scaled to.
        """
        import torch

        tensors = {}
        for name, value in zip(INPUTS, (images, sizes)):
            tensors[name] = value.to(self._types[name]).contiguous()
            self._check(self._context.set_input_shape(name, tuple(value.shape)), f"set the shape of {name}")
        self._context.infer_shapes()
        for name in OUTPUTS:
            shape = tuple(self._context.get_tensor_shape(name))
            tensors[name] = torch.empty(shape, dtype=self._types[name], device=self.device)
        for name, tensor in tensors.items():
            self._check(self._context.set_tensor_address(name, tensor.data_ptr()), f"set the address of {name}")

        self._stream.wait_stream(torch.cuda.current_stream())
        self._check(self._context.execute_async_v3(self._stream.cuda_stream), "run the engine")
        self._stream.synchronize()
        return tuple(tensors[name] for name in OUTPUTS)

    def _check(self, succeeded: bool, action: str) -> None:
        if not succeeded:
            raise RuntimeError(f"TensorRT couldn't {action}")
