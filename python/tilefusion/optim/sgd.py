from .._tilefusion import Tensor
from .optimizer import _Optimizer, _groups

__all__ = ["SGD"]


class SGD(_Optimizer):
    def __init__(self, params, lr: float | Tensor = 1e-3):
        super().__init__(_groups(params, lr))
