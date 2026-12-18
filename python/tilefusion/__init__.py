"""TileFusion training on CPU and CUDA."""

from collections.abc import Sequence

from . import _tilefusion as _C
from . import autograd, cuda, nn, optim
from ._tilefusion import (
    DType, Tensor, checkpoint, device, float32, host, int32, matmul, permute, tensor, transpose,
)
from .compile import compile

__all__ = [
    "DType", "Tensor", "autograd", "checkpoint", "compile", "device", "float32", "host", "init",
    "int32", "cuda", "matmul", "nn", "ones", "optim", "permute", "tensor", "transpose", "zeros",
]


def init(enable_level1_calibration: bool = False, device: str | _C.device = "cpu"):
    """Return the device profile; run level-1 calibration only when requested."""
    return host.calibrate(device) if enable_level1_calibration else host.profile(device)


def zeros(shape: Sequence[int], device: str | _C.device = "cpu", requires_grad: bool = False) -> Tensor:
    return _C.full(shape, 0.0, device, requires_grad)


def ones(shape: Sequence[int], device: str | _C.device = "cpu", requires_grad: bool = False) -> Tensor:
    return _C.full(shape, 1.0, device, requires_grad)
