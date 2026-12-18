from collections.abc import Iterable

from .. import _tilefusion as _C


def clip_grad_norm_(params: Iterable[_C.Tensor], max_norm: float):
    return _C.clip_grad_norm_(list(params), max_norm)
