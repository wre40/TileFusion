from random import uniform

from .. import _tilefusion as _C
from .._tilefusion import Parameter, Tensor
from . import functional
from .module import Module

__all__ = ["Linear"]


class Linear(Module):
    """Affine projection with a [K, N] weight and optional [N] bias."""

    def __init__(
        self, in_features: int, out_features: int, bias: bool = True, device: str | _C.device = "cpu"
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("Linear requires positive feature counts")
        self.in_features = in_features
        self.out_features = out_features
        bound = in_features ** -0.5
        weights = [[uniform(-bound, bound) for _ in range(out_features)] for _ in range(in_features)]
        self.weight = Parameter(_C.tensor(weights, device=device))
        self.bias = Parameter(_C.full((out_features,), 0.0, device, False)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        return functional.linear(x, self.weight, self.bias)
