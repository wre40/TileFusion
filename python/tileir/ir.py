"""Direct TileIR KernelIR builder, parser, pass runner, and multi-backend executor."""

from contextlib import contextmanager
from typing import Iterable, Optional
import numpy as np

from . import _core

K_INVALID_VAL = 0xFFFFFFFF


class DType:
    F32, I32, BF16, F16, I64, U16, U8, Index = 0, 1, 2, 3, 4, 5, 6, 7


class Scope:
    LOGICAL, DEVICE, BLOCK, WARP, LANE = 0, 1, 2, 3, 4


class Backend:
    CPU_UJIT = 0
    CPU_UJIT_SSE2 = 1
    REF_INTERP = 2
    CUDA_PTX = 3
    CUDA_PTX_OFFLINE = 4


class ElemOp:
    ADD, SUB, MUL, DIV, MAX, MIN, NEG, ABS, SQRT, FLOOR, CMP_GT, CMP_LT, CMP_EQ, SELECT = range(14)


class IntOp:
    ADD, SUB, MUL, DIV, MOD, SHL, SHR, AND, OR, XOR, MIN, MAX, CMP_LT, CMP_LE, CMP_GT, CMP_GE, CMP_EQ, SELECT = range(18)


class CastOp:
    F32_TO_I32, F32_TO_I32_ROUND, I32_TO_F32, BITCAST_F32_TO_I32, BITCAST_I32_TO_F32 = range(5)


class ReduceOp:
    SUM, MAX = 0, 1


class CompiledKernel:
    def __init__(self, impl: _core.CompiledKernel):
        self._impl = impl

    def run(self, buffers: list[np.ndarray], scalars: Optional[Iterable[float]] = None) -> None:
        sc = [float(x) for x in scalars] if scalars is not None else None
        self._impl.run(buffers, sc)


class Kernel:
    def __init__(self, name: str = "kernel", _impl: Optional[_core.Kernel] = None):
        self._impl = _impl if _impl is not None else _core.Kernel(name)

    @classmethod
    def parse(cls, text: str) -> "Kernel":
        return cls(_impl=_core.Kernel.parse(text))

    def dump(self) -> str:
        return self._impl.dump()

    def run_default_passes(self) -> "Kernel":
        self._impl.run_default_passes()
        return self

    def param(self, name: str, shape: Iterable[int], dtype: int = DType.F32, is_write: bool = False) -> int:
        return int(self._impl.add_param(name, [int(d) for d in shape], int(dtype), bool(is_write)))

    def scalar(self, name: str) -> int:
        return int(self._impl.add_scalar(name))

    @contextmanager
    def map(self, grid: Iterable[int], scope: int = Scope.LOGICAL, syms: Optional[Iterable[int]] = None):
        g = [int(x) for x in grid]
        s = [int(x) for x in syms] if syms is not None else None
        self._impl.begin_map(g, s, int(scope))
        try:
            yield
        finally:
            self._impl.end_map()

    @contextmanager
    def for_loop(self, lb: int, ub: int, step: int = 1, init_args: Iterable[int] = ()):
        inits = [int(x) for x in init_args]
        it_args, res_args = self._impl.begin_for(int(lb), int(ub), int(step), inits)
        try:
            yield (list(it_args), list(res_args))
        finally:
            self._impl.end_for()

    def yield_vals(self, vals: Iterable[int]) -> None:
        self._impl.yield_vals([int(x) for x in vals])

    def barrier(self, scope: int = Scope.BLOCK) -> None:
        self._impl.barrier(int(scope))

    def index(self, dim: int) -> int:
        return int(self._impl.index(int(dim)))

    def const_f32(self, v: float) -> int:
        return int(self._impl.const_f32(float(v)))

    def const_f32_tile(self, v: float, tm: int, tn: int) -> int:
        return int(self._impl.const_f32_tile(float(v), int(tm), int(tn)))

    def scalar_f32(self, sid: int) -> int:
        return int(self._impl.scalar_f32(int(sid)))

    def const_i32(self, v: int) -> int:
        return int(self._impl.const_i32(int(v)))

    def scalar_i32(self, sid: int) -> int:
        return int(self._impl.scalar_i32(int(sid)))

    def load(self, pid: int, strides: Optional[Iterable[int]] = None) -> int:
        st = [1] if strides is None else [int(x) for x in strides]
        return int(self._impl.load(int(pid), st))

    def load_at(self, pid: int, off: int) -> int:
        return int(self._impl.load_at(int(pid), int(off)))

    def load_tile(self, pid: int, off: int, tm: int, tn: int, sr: int, sc: int) -> int:
        return int(self._impl.load_tile(int(pid), int(off), int(tm), int(tn), int(sr), int(sc)))

    def load_tile_2d(self, pid: int, off: int, tm: int, tn: int, sr: int, sc: int,
                     cr: int, cc: int, br: int, bc: int, pad: int) -> int:
        return int(self._impl.load_tile_2d(int(pid), int(off), int(tm), int(tn), int(sr), int(sc),
                                           int(cr), int(cc), int(br), int(bc), int(pad)))

    def store(self, pid: int, val: int, strides: Optional[Iterable[int]] = None) -> None:
        st = [1] if strides is None else [int(x) for x in strides]
        self._impl.store(int(pid), int(val), st)

    def store_at(self, pid: int, off: int, val: int) -> None:
        self._impl.store_at(int(pid), int(off), int(val))

    def atomic_add(self, pid: int, off: int, val: int) -> None:
        self._impl.atomic_add(int(pid), int(off), int(val))

    def store_tile(self, pid: int, off: int, val: int, tm: int, tn: int, sr: int, sc: int) -> None:
        self._impl.store_tile(int(pid), int(off), int(val), int(tm), int(tn), int(sr), int(sc))

    def store_tile_2d(self, pid: int, off: int, val: int, tm: int, tn: int, sr: int, sc: int,
                      cr: int, cc: int, br: int, bc: int) -> None:
        self._impl.store_tile_2d(int(pid), int(off), int(val), int(tm), int(tn), int(sr), int(sc),
                                 int(cr), int(cc), int(br), int(bc))

    def elem(self, op: int, a: int, b: int = K_INVALID_VAL, c: int = K_INVALID_VAL) -> int:
        return int(self._impl.elem(int(op), int(a), int(b), int(c)))

    def int_elem(self, op: int, a: int, b: int = K_INVALID_VAL) -> int:
        return int(self._impl.int_elem(int(op), int(a), int(b)))

    def cast(self, op: int, a: int) -> int:
        return int(self._impl.cast(int(op), int(a)))

    def reduce(self, op: int, a: int, axis: int = -1) -> int:
        return int(self._impl.reduce(int(op), int(a), int(axis)))

    def dot(self, a: int, b: int, acc: int, trans_a: bool = False, trans_b: bool = False) -> int:
        return int(self._impl.dot(int(a), int(b), int(acc), bool(trans_a), bool(trans_b)))

    def exp_f32(self, x: int) -> int:
        return int(self._impl.exp_f32(int(x)))

    def log_f32(self, x: int) -> int:
        return int(self._impl.log_f32(int(x)))

    def sin_f32(self, x: int) -> int:
        return int(self._impl.sin_f32(int(x)))

    def cos_f32(self, x: int) -> int:
        return int(self._impl.cos_f32(int(x)))

    def compile(self, backend: int = Backend.CPU_UJIT) -> CompiledKernel:
        return CompiledKernel(self._impl.compile(int(backend)))
