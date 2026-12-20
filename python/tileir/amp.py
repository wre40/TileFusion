"""Frontend-only Automatic Mixed Precision (AMP) policy via thread-local autocast."""

from contextlib import contextmanager
import threading
from typing import Optional

from .graph import Graph, Tensor
from .ir import DType

LOW_PRECISION_OPS = frozenset({
    "matmul", "bias_add", "relu", "silu", "elem", "mul", "transpose", "reshape",
})
FP32_PROMOTE_OPS = frozenset({
    "mse_loss", "cross_entropy", "rmsnorm", "softmax", "reduce", "adamw",
})

_TLS = threading.local()


def _stack() -> list[Optional[int]]:
    st = getattr(_TLS, "amp_stack", None)
    if st is None:
        st = []
        _TLS.amp_stack = st
    return st


def current_amp_dtype() -> Optional[int]:
    st = _stack()
    return st[-1] if st else None


@contextmanager
def autocast(dtype: int = DType.BF16, enabled: bool = True):
    """Enable frontend AMP graph construction (e.g., BF16 compute/activations + F32 Master Weights)."""
    st = _stack()
    st.append(int(dtype) if enabled else None)
    try:
        yield
    finally:
        st.pop()


def target_dtype_for_op(op_name: str, fallback: int = DType.F32) -> int:
    amp_dt = current_amp_dtype()
    if amp_dt is None:
        return fallback
    if op_name in FP32_PROMOTE_OPS:
        return DType.F32
    if op_name in LOW_PRECISION_OPS:
        return amp_dt
    return fallback


def cast_tensor(g: Graph, t: Tensor, target_dtype: int, name: str = "") -> Tensor:
    if t.dtype == int(target_dtype):
        return t
    return g.cast(t, int(target_dtype), name=name)
