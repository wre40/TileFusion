from .. import _tilefusion as _C
from .._tilefusion import Tensor

__all__ = ["_Optimizer", "_groups"]


def _group(params, lr: float | Tensor) -> _C.Group:
    params = list(params)
    if not params or not all(isinstance(p, Tensor) for p in params):
        raise ValueError("each optimizer group must contain one or more Tensors")
    if not isinstance(lr, Tensor):
        lr = _C.tensor([lr], device=params[0].device)
    return _C.Group(params, lr)


def _groups(params, lr: float | Tensor) -> list[_C.Group]:
    params = list(params)
    if not params or not isinstance(params[0], dict):
        return [_group(params, lr)]
    groups = []
    for group in params:
        if not isinstance(group, dict) or "params" not in group or group.keys() - {"params", "lr"}:
            raise ValueError("expected optimizer groups with params and an optional lr")
        groups.append(_group(group["params"], group.get("lr", lr)))
    return groups


class _Optimizer(_C.Optimizer):
    @property
    def param_groups(self) -> list[dict]:
        return [{"params": group.params, "lr": group.lr} for group in self.groups()]

    def zero_grad(self, set_to_none: bool = False) -> None:
        super().zero_grad()
