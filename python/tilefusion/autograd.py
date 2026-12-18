from collections.abc import Iterable

from ._tilefusion import Tensor, gradients

__all__ = ["grad"]


def grad(loss: Tensor, inputs: Tensor | Iterable[Tensor]) -> tuple[Tensor, ...]:
    """Return first-order gradients without accumulating into the inputs."""
    return tuple(gradients(loss, [inputs] if isinstance(inputs, Tensor) else list(inputs)))
