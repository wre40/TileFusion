from random import uniform

from .. import _tilefusion as _C
from .._tilefusion import Parameter, Tensor
from . import functional
from .module import Module

__all__ = ["AvgPool2d", "Conv2d", "GlobalAvgPool2d", "MaxPool2d"]


def _pair(value: int | tuple[int, int]) -> tuple[int, int]:
    return (value, value) if isinstance(value, int) else (value[0], value[1])


class Conv2d(Module):
    """Standard NCHW 2D convolution: input [B, Cin, H, W], weight [Cout, Cin/g, Kh, Kw]."""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int | tuple[int, int], *,
        stride: int = 1, padding: int = 0, groups: int = 1, bias: bool = False,
        device: str | _C.device = "cpu",
    ) -> None:
        super().__init__()
        kh, kw = _pair(kernel_size)
        if (in_channels <= 0 or out_channels <= 0 or kh <= 0 or kw <= 0 or
                groups <= 0 or in_channels % groups != 0 or out_channels % groups != 0):
            raise ValueError("Conv2d requires positive dimensions and groups dividing channels")
        cin_g = in_channels // groups
        fan_in = kh * kw * cin_g
        self.kh, self.kw = kh, kw
        self.stride, self.padding, self.groups = stride, padding, groups
        bound = fan_in ** -0.5
        flat = [uniform(-bound, bound) for _ in range(out_channels * cin_g * kh * kw)]
        self.weight = Parameter(_C.tensor(flat, device=device).view((out_channels, cin_g, kh, kw)))
        self.bias = Parameter(_C.full((out_channels,), 0.0, device, False)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        return functional.conv2d(
            x, self.weight, self.bias,
            stride=self.stride, padding=self.padding, groups=self.groups,
        )


class _Pool2d(Module):
    def __init__(
        self, kernel_size: int | tuple[int, int], *, stride: int | None = None, padding: int = 0,
    ) -> None:
        super().__init__()
        self.kh, self.kw = _pair(kernel_size)
        self.stride = self.kh if stride is None else stride
        self.padding = padding


class AvgPool2d(_Pool2d):
    def forward(self, x: Tensor) -> Tensor:
        return functional.avg_pool2d(x, (self.kh, self.kw), stride=self.stride, padding=self.padding)


class MaxPool2d(_Pool2d):
    def forward(self, x: Tensor) -> Tensor:
        return functional.max_pool2d(x, (self.kh, self.kw), stride=self.stride, padding=self.padding)


class GlobalAvgPool2d(Module):
    def forward(self, x: Tensor) -> Tensor:
        return functional.global_avg_pool2d(x)
