from .. import _tilefusion as _C
from .._tilefusion import Tensor
from .optimizer import _Optimizer, _groups

__all__ = ["AdamW"]


class AdamW(_Optimizer):
    def __init__(
        self,
        params,
        lr: float | Tensor = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        beta1, beta2 = betas
        options = _C.AdamWOptions(beta1, beta2, eps, weight_decay)
        super().__init__(_groups(params, lr), options)
