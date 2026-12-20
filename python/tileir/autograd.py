"""Thin Python facade over C++ tileir::autograd::Tape."""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Union

from . import _core, amp
from .graph import Graph, Tensor

_REDUCE_ALL = -2147483648
_INVALID_VAR = 0xFFFFFFFF


def _sync_amp(tape: "Tape") -> None:
    dt = amp.current_amp_dtype()
    tape._impl.set_amp_dtype(-1 if dt is None else int(dt))


def _wrap_tensor(g: Graph, tid: int, name: str = "") -> Tensor:
    return Tensor(g, tid, tuple(g._impl.tensor_shape(tid)), name, int(g._impl.tensor_dtype(tid)))


class Tape:
    """Thin wrapper over C++ tileir::autograd::Tape."""

    def __init__(self, graph: Graph):
        self.graph = graph
        self._impl = _core.Tape(graph._impl)

    def _var(self, vid: int, name: str = "") -> "Var":
        return Var._from_id(self, vid, name)

    def backward(self, root: "Var", root_grad: Optional[Tensor] = None) -> None:
        rg = _INVALID_VAR if root_grad is None else root_grad.id
        self._impl.backward(root._vid, rg)


class Var:
    """Thin differentiable Tensor handle backed by C++ tileir::autograd::Tape."""

    def __init__(self, tensor: Tensor, tape: Tape, requires_grad: bool = False):
        self.tape = tape
        self._vid = tape._impl.make_var(tensor.id, bool(requires_grad))
        self._name = tensor.name

    @classmethod
    def _from_id(cls, tape: Tape, vid: int, name: str = "") -> "Var":
        obj = cls.__new__(cls)
        obj.tape = tape
        obj._vid = int(vid)
        obj._name = name
        return obj

    @property
    def tensor(self) -> Tensor:
        return _wrap_tensor(self.tape.graph, self.tape._impl.tensor(self._vid), self._name)

    @property
    def grad(self) -> Optional[Tensor]:
        gtid = self.tape._impl.grad(self._vid)
        if gtid is None:
            return None
        return _wrap_tensor(self.tape.graph, gtid, self._name + "_grad")

    @property
    def requires_grad(self) -> bool:
        return bool(self.tape._impl.requires_grad(self._vid))

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.tape.graph._impl.tensor_shape(self.tape._impl.tensor(self._vid)))

    @property
    def dtype(self) -> int:
        return int(self.tape.graph._impl.tensor_dtype(self.tape._impl.tensor(self._vid)))

    @property
    def name(self) -> str:
        return self._name

    def cast(self, target_dtype: int, name: str = "") -> "Var":
        return cast(self, target_dtype, name=name)

    def reshape(self, new_shape: Iterable[int], name: str = "") -> "Var":
        return reshape(self, new_shape, name=name)

    def transpose(self, perm: Iterable[int], name: str = "") -> "Var":
        return transpose(self, perm, name=name)

    def slice(self, axis: int, start: int, length: int, name: str = "") -> "Var":
        return slice_var(self, axis, start, length, name=name)

    def __matmul__(self, other: "Var") -> "Var":
        return matmul(self, other)

    def __add__(self, other: "Var") -> "Var":
        if len(other.shape) == 1 and len(self.shape) >= 2 and other.shape[0] == self.shape[-1]:
            return bias_add(self, other)
        return add(self, other)

    def __sub__(self, other: "Var") -> "Var":
        return sub(self, other)

    def __mul__(self, other: Union["Var", float, int]) -> "Var":
        if isinstance(other, (int, float)):
            return scale(self, float(other))
        return mul(self, other)

    def __rmul__(self, other: Union[float, int]) -> "Var":
        return scale(self, float(other))

    def __truediv__(self, other: Union["Var", float, int]) -> "Var":
        if isinstance(other, (int, float)):
            return scale(self, 1.0 / float(other))
        return div(self, other)

    def __neg__(self) -> "Var":
        return neg(self)

    def __abs__(self) -> "Var":
        return abs_var(self)

    def __pow__(self, exponent: Union[float, int]) -> "Var":
        return pow_var(self, float(exponent))

    def exp(self) -> "Var": return exp(self)
    def log(self) -> "Var": return log(self)
    def sqrt(self) -> "Var": return sqrt(self)
    def clamp(self, min_val: float, max_val: float) -> "Var": return clamp(self, min_val, max_val)
    def relu(self) -> "Var": return relu(self)
    def leaky_relu(self, negative_slope: float = 0.01) -> "Var": return leaky_relu(self, negative_slope)
    def sigmoid(self) -> "Var": return sigmoid(self)
    def tanh(self) -> "Var": return tanh(self)
    def silu(self) -> "Var": return silu(self)
    def gelu(self) -> "Var": return gelu(self)
    def softmax(self, axis: int = -1) -> "Var": return softmax(self, axis=axis)
    def log_softmax(self, axis: int = -1) -> "Var": return log_softmax(self, axis=axis)

    def sum(self, axis: Optional[int] = None, keepdim: bool = False) -> "Var":
        return sum_var(self, axis=axis, keepdim=keepdim)

    def mean(self, axis: Optional[int] = None, keepdim: bool = False) -> "Var":
        return mean(self, axis=axis, keepdim=keepdim)

    def max(self, axis: Optional[int] = None, keepdim: bool = False) -> "Var":
        return max_var(self, axis=axis, keepdim=keepdim)

    def backward(self, root_grad: Optional[Tensor] = None) -> None:
        self.tape.backward(self, root_grad=root_grad)


def cast(x: Var, target_dtype: int, name: str = "") -> Var:
    return x.tape._var(x.tape._impl.cast(x._vid, int(target_dtype), name), name)


def reshape(x: Var, new_shape: Iterable[int], name: str = "") -> Var:
    return x.tape._var(x.tape._impl.reshape(x._vid, [int(d) for d in new_shape], name), name)


def transpose(x: Var, perm: Iterable[int], name: str = "") -> Var:
    return x.tape._var(x.tape._impl.transpose(x._vid, [int(p) for p in perm], name), name)


def slice_var(x: Var, axis: int, start: int, length: int, name: str = "") -> Var:
    return x.tape._var(x.tape._impl.slice(x._vid, int(axis), int(start), int(length), name), name)


def concat(inputs: Sequence[Var], axis: int = 0, name: str = "") -> Var:
    t = inputs[0].tape
    return t._var(t._impl.concat([v._vid for v in inputs], int(axis), name), name)


def matmul(a: Var, b: Var, trans_a: bool = False, trans_b: bool = False, name: str = "") -> Var:
    _sync_amp(a.tape)
    return a.tape._var(a.tape._impl.matmul(a._vid, b._vid, bool(trans_a), bool(trans_b), name), name)


def bias_add(x: Var, bias: Var, name: str = "") -> Var:
    _sync_amp(x.tape)
    return x.tape._var(x.tape._impl.bias_add(x._vid, bias._vid, name), name)


def add(a: Var, b: Var, name: str = "") -> Var:
    _sync_amp(a.tape)
    return a.tape._var(a.tape._impl.add(a._vid, b._vid, name), name)


def sub(a: Var, b: Var, name: str = "") -> Var:
    _sync_amp(a.tape)
    return a.tape._var(a.tape._impl.sub(a._vid, b._vid, name), name)


def mul(a: Var, b: Var, name: str = "") -> Var:
    _sync_amp(a.tape)
    return a.tape._var(a.tape._impl.mul(a._vid, b._vid, name), name)


def div(a: Var, b: Var, name: str = "") -> Var:
    _sync_amp(a.tape)
    return a.tape._var(a.tape._impl.div(a._vid, b._vid, name), name)


def neg(x: Var, name: str = "") -> Var:
    return x.tape._var(x.tape._impl.neg(x._vid, name), name)


def abs_var(x: Var, name: str = "") -> Var:
    return x.tape._var(x.tape._impl.abs(x._vid, name), name)


def scale(x: Var, factor: float, name: str = "") -> Var:
    return x.tape._var(x.tape._impl.scale(x._vid, float(factor), name), name)


def exp(x: Var, name: str = "") -> Var:
    return x.tape._var(x.tape._impl.exp(x._vid, name), name)


def log(x: Var, name: str = "") -> Var:
    return x.tape._var(x.tape._impl.log(x._vid, name), name)


def sqrt(x: Var, name: str = "") -> Var:
    return x.tape._var(x.tape._impl.sqrt(x._vid, name), name)


def pow_var(x: Var, exponent: float, name: str = "") -> Var:
    return x.tape._var(x.tape._impl.pow(x._vid, float(exponent), name), name)


def clamp(x: Var, min_val: float, max_val: float, name: str = "") -> Var:
    return x.tape._var(x.tape._impl.clamp(x._vid, float(min_val), float(max_val), name), name)


def relu(x: Var, name: str = "") -> Var:
    _sync_amp(x.tape)
    return x.tape._var(x.tape._impl.relu(x._vid, name), name)


def leaky_relu(x: Var, negative_slope: float = 0.01, name: str = "") -> Var:
    _sync_amp(x.tape)
    return x.tape._var(x.tape._impl.leaky_relu(x._vid, float(negative_slope), name), name)


def sigmoid(x: Var, name: str = "") -> Var:
    _sync_amp(x.tape)
    return x.tape._var(x.tape._impl.sigmoid(x._vid, name), name)


def tanh(x: Var, name: str = "") -> Var:
    _sync_amp(x.tape)
    return x.tape._var(x.tape._impl.tanh(x._vid, name), name)


def silu(x: Var, name: str = "") -> Var:
    _sync_amp(x.tape)
    return x.tape._var(x.tape._impl.silu(x._vid, name), name)


def gelu(x: Var, name: str = "") -> Var:
    _sync_amp(x.tape)
    return x.tape._var(x.tape._impl.gelu(x._vid, name), name)


def sum_var(x: Var, axis: Optional[int] = None, keepdim: bool = False, name: str = "") -> Var:
    ax = _REDUCE_ALL if axis is None else int(axis)
    return x.tape._var(x.tape._impl.sum(x._vid, ax, bool(keepdim), name), name)


def mean(x: Var, axis: Optional[int] = None, keepdim: bool = False, name: str = "") -> Var:
    ax = _REDUCE_ALL if axis is None else int(axis)
    return x.tape._var(x.tape._impl.mean(x._vid, ax, bool(keepdim), name), name)


def max_var(x: Var, axis: Optional[int] = None, keepdim: bool = False, name: str = "") -> Var:
    ax = _REDUCE_ALL if axis is None else int(axis)
    return x.tape._var(x.tape._impl.max(x._vid, ax, bool(keepdim), name), name)


def embedding(table: Var, indices: Var, name: str = "") -> Var:
    _sync_amp(table.tape)
    return table.tape._var(table.tape._impl.embedding(table._vid, indices._vid, name), name)


def rmsnorm(x: Var, weight: Var, eps: float = 1e-5, name: str = "") -> Var:
    _sync_amp(x.tape)
    return x.tape._var(x.tape._impl.rmsnorm(x._vid, weight._vid, float(eps), name), name)


def layernorm(x: Var, weight: Optional[Var] = None, bias: Optional[Var] = None,
              eps: float = 1e-5, name: str = "") -> Var:
    _sync_amp(x.tape)
    wid = _INVALID_VAR if weight is None else weight._vid
    bid = _INVALID_VAR if bias is None else bias._vid
    return x.tape._var(x.tape._impl.layernorm(x._vid, wid, bid, float(eps), name), name)


def softmax(x: Var, axis: int = -1, name: str = "") -> Var:
    _sync_amp(x.tape)
    return x.tape._var(x.tape._impl.softmax(x._vid, int(axis), name), name)


def log_softmax(x: Var, axis: int = -1, name: str = "") -> Var:
    _sync_amp(x.tape)
    return x.tape._var(x.tape._impl.log_softmax(x._vid, int(axis), name), name)


def causal_softmax(scores: Var, scale_factor: float = 1.0, name: str = "") -> Var:
    _sync_amp(scores.tape)
    return scores.tape._var(scores.tape._impl.causal_softmax(scores._vid, float(scale_factor), name), name)


def cross_entropy_loss(logits: Var, targets: Var, loss_out: Tensor, name: str = "ce_loss") -> Var:
    _sync_amp(logits.tape)
    return logits.tape._var(logits.tape._impl.cross_entropy_loss(logits._vid, targets._vid, loss_out.id, name), name)


def mse_loss(pred: Var, target: Var, loss_out: Tensor, name: str = "mse_loss") -> Var:
    _sync_amp(pred.tape)
    return pred.tape._var(pred.tape._impl.mse_loss(pred._vid, target._vid, loss_out.id, name), name)


def bce_with_logits_loss(logits: Var, targets: Var, loss_out: Tensor, name: str = "bce_loss") -> Var:
    _sync_amp(logits.tape)
    return logits.tape._var(logits.tape._impl.bce_with_logits_loss(logits._vid, targets._vid, loss_out.id, name), name)


def rope(x: Var, cos_table: Tensor, sin_table: Tensor,
         pos_offset_uid: int = -1, t_sym_uid: int = -1, name: str = "") -> Var:
    _sync_amp(x.tape)
    return x.tape._var(x.tape._impl.rope(x._vid, cos_table.id, sin_table.id,
                                         int(pos_offset_uid), int(t_sym_uid), name), name)


def gather(x: Var, axis: int, index: Var, name: str = "") -> Var:
    _sync_amp(x.tape)
    return x.tape._var(x.tape._impl.gather(x._vid, int(axis), index._vid, name), name)


def scatter_add(src: Var, axis: int, index: Var, values: Var, name: str = "") -> Var:
    _sync_amp(src.tape)
    return src.tape._var(src.tape._impl.scatter_add(src._vid, int(axis), index._vid, values._vid, name), name)


def maxpool2d(x: Var, kernel_size: int | tuple[int, int],
              stride: Optional[int | tuple[int, int]] = None,
              padding: int | tuple[int, int] = 0, name: str = "") -> Var:
    _sync_amp(x.tape)
    kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
    if stride is None:
        sh, sw = kh, kw
    else:
        sh, sw = (stride, stride) if isinstance(stride, int) else stride
    ph, pw = (padding, padding) if isinstance(padding, int) else padding
    return x.tape._var(x.tape._impl.maxpool2d(x._vid, int(kh), int(kw), int(sh), int(sw),
                                              int(ph), int(pw), name), name)


_ATOMIC_OP_MAP = {"add": 0, "sum": 0, "max": 1, "amax": 1, "min": 2, "amin": 2, "exch": 3, "assign": 3}


def scatter_reduce(src: Var, axis: int, index: Var, values: Var, reduce: str = "add", name: str = "") -> Var:
    _sync_amp(src.tape)
    op_id = _ATOMIC_OP_MAP[reduce.lower()]
    return src.tape._var(src.tape._impl.scatter_reduce(src._vid, int(axis), index._vid, values._vid, op_id, name), name)


def avgpool2d(x: Var, kernel_size: int | tuple[int, int],
              stride: Optional[int | tuple[int, int]] = None,
              padding: int | tuple[int, int] = 0,
              count_include_pad: bool = True, name: str = "") -> Var:
    _sync_amp(x.tape)
    kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
    if stride is None:
        sh, sw = kh, kw
    else:
        sh, sw = (stride, stride) if isinstance(stride, int) else stride
    ph, pw = (padding, padding) if isinstance(padding, int) else padding
    return x.tape._var(x.tape._impl.avgpool2d(x._vid, int(kh), int(kw), int(sh), int(sw),
                                              int(ph), int(pw), bool(count_include_pad), name), name)
