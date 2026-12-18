from .. import _tilefusion as _C
from .._tilefusion import Parameter, Tensor
from . import functional
from .module import Module

__all__ = ["GroupNorm", "LayerNorm", "RMSNorm"]


class RMSNorm(Module):
    def __init__(self, width: int, eps: float = 1e-5, device: str | _C.device = "cpu") -> None:
        super().__init__()
        if width <= 0:
            raise ValueError("RMSNorm requires a positive width")
        self.eps = eps
        self.weight = Parameter(_C.full((width,), 1.0, device, False))

    def forward(self, x: Tensor) -> Tensor:
        return functional.rms_norm(x, self.weight, self.eps)


class LayerNorm(Module):
    def __init__(self, width: int, eps: float = 1e-5, device: str | _C.device = "cpu") -> None:
        super().__init__()
        if width <= 0:
            raise ValueError("LayerNorm requires a positive width")
        self.eps = eps
        self.weight = Parameter(_C.full((width,), 1.0, device, False))
        self.bias = Parameter(_C.full((width,), 0.0, device, False))

    def forward(self, x: Tensor) -> Tensor:
        return functional.layer_norm(x, self.weight, self.bias, self.eps)


class GroupNorm(Module):
    def __init__(
        self, num_groups: int, num_channels: int, eps: float = 1e-5,
        device: str | _C.device = "cpu",
    ) -> None:
        super().__init__()
        if num_groups <= 0 or num_channels <= 0 or num_channels % num_groups != 0:
            raise ValueError("GroupNorm requires positive groups dividing channels")
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.weight = Parameter(_C.full((num_channels,), 1.0, device, False))
        self.bias = Parameter(_C.full((num_channels,), 0.0, device, False))

    def forward(self, x: Tensor) -> Tensor:
        return functional.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
