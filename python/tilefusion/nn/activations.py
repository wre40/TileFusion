from .._tilefusion import Tensor
from . import functional
from .module import Module

__all__ = ["GELU", "ReLU", "SiLU", "SwiGLU"]


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return functional.relu(x)


class GELU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return functional.gelu(x)


class SiLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return functional.silu(x)


class SwiGLU(Module):
    def forward(self, gate: Tensor, up: Tensor) -> Tensor:
        return functional.swiglu(gate, up)
