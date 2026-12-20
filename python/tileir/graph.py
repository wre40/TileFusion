"""Generic backend-agnostic Graph and zero-allocation Runtime frontend (nanobind)."""

from typing import Iterable, Optional
import numpy as np

from . import _core
from .ir import Backend, DType, ElemOp, Kernel, ReduceOp


def _broadcast_shape(shapes: list[tuple[int, ...]]) -> tuple[int, ...]:
    ndim = max(len(s) for s in shapes)
    out: list[int] = []
    for i in range(ndim):
        dim = 1
        for s in shapes:
            idx = len(s) - ndim + i
            d = s[idx] if idx >= 0 else 1
            if d != 1:
                if dim != 1 and dim != d:
                    raise ValueError(f"Incompatible broadcast shapes: {shapes}")
                dim = d
        out.append(dim)
    return tuple(out)


class Tensor:
    def __init__(self, graph: "Graph", tid: int, shape: tuple[int, ...], name: str,
                 dtype: int = DType.F32):
        self.graph = graph
        self.id = tid
        self.shape = shape
        self.name = name
        self.dtype = dtype

    def __matmul__(self, other: "Tensor") -> "Tensor":
        return self.matmul(other)

    def __add__(self, other: "Tensor") -> "Tensor":
        return self.graph.elem(ElemOp.ADD, [self, other])

    def matmul(self, other: "Tensor", trans_a: bool = False, trans_b: bool = False,
               name: str = "") -> "Tensor":
        return self.graph.matmul(self, other, trans_a=trans_a, trans_b=trans_b, name=name)

    def reduce(self, op: int, axis: int = -1, out: Optional["Tensor"] = None,
               name: str = "") -> "Tensor":
        return self.graph.reduce(op, self, axis=axis, out=out, name=name)

    def cast(self, target_dtype: int, out: Optional["Tensor"] = None, name: str = "") -> "Tensor":
        return self.graph.cast(self, target_dtype, out=out, name=name)

    def reshape(self, new_shape: Iterable[int], syms: Optional[Iterable[int]] = None,
                name: str = "") -> "Tensor":
        return self.graph.reshape(self, new_shape, syms=syms, name=name)

    def slice(self, dim: int, start: int, length: int, len_sym_id: int = -1,
              name: str = "") -> "Tensor":
        return self.graph.slice(self, dim, start, length, len_sym_id=len_sym_id, name=name)

    def transpose(self, perm: Iterable[int], name: str = "") -> "Tensor":
        return self.graph.transpose(self, perm, name=name)


class Runtime:
    def __init__(self, impl: _core.Runtime,
                 input_meta: dict[str, tuple[tuple[int, ...], int]],
                 output_meta: dict[str, tuple[tuple[int, ...], int]],
                 state_shapes: dict[str, tuple[int, ...]],
                 uniform_names: list[str]):
        self._impl = impl
        self._in_meta = input_meta
        self._out_meta = output_meta
        self._st_shapes = state_shapes
        self._uniform_names = uniform_names

    def input_view(self, name: str, slot: int = 0) -> np.ndarray:
        sh, dt = self._in_meta[name]
        return self._impl.input_view(name, list(sh), int(dt), int(slot))

    def output_view(self, name: str, slot: int = 0) -> np.ndarray:
        sh, dt = self._out_meta[name]
        return self._impl.output_view(name, list(sh), int(dt), int(slot))

    def import_state(self, name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        self._impl.import_state(name, a)

    def export_state(self, name: str) -> np.ndarray:
        sh = self._st_shapes[name]
        out = np.empty(sh, dtype=np.float32)
        self._impl.export_state_into(name, out)
        return out

    def run(self, slot: int = 0, uniforms: Optional[dict[str, float] | Iterable[float]] = None) -> None:
        if uniforms is None:
            self._impl.run(int(slot), [])
            return
        if isinstance(uniforms, dict):
            vals = [float(uniforms.get(nm, 0.0)) for nm in self._uniform_names]
        else:
            vals = [float(x) for x in uniforms]
        self._impl.run(int(slot), vals)


class CompiledGraph:
    def __init__(self, impl: _core.CompiledGraph,
                 in_meta: dict[str, tuple[tuple[int, ...], int]],
                 out_meta: dict[str, tuple[tuple[int, ...], int]],
                 st_sh: dict[str, tuple[int, ...]],
                 uni_names: list[str]):
        self._impl = impl
        self._in_meta = in_meta
        self._out_meta = out_meta
        self._st_sh = st_sh
        self._uni_names = uni_names

    @property
    def temp_arena_bytes(self) -> int:
        return int(self._impl.temp_arena_bytes())

    @property
    def state_slab_bytes(self) -> int:
        return int(self._impl.state_slab_bytes())

    def dump(self, show_kernels: bool = False) -> str:
        return self._impl.dump(bool(show_kernels))

    def instantiate(self, backend: int = Backend.CPU_UJIT, io_slots: int = 2) -> Runtime:
        rt = self._impl.instantiate(int(backend), int(io_slots))
        return Runtime(rt, self._in_meta, self._out_meta, self._st_sh, self._uni_names)


class Graph:
    def __init__(self):
        self._impl = _core.Graph()
        self._in_meta: dict[str, tuple[tuple[int, ...], int]] = {}
        self._out_meta: dict[str, tuple[tuple[int, ...], int]] = {}
        self._st_sh: dict[str, tuple[int, ...]] = {}
        self._uni_names: list[str] = []
        self._counter = 0

    def _auto(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}_{self._counter}"

    def uniform(self, name: str) -> int:
        uid = int(self._impl.add_uniform(name))
        if uid == len(self._uni_names):
            self._uni_names.append(name)
        return uid

    def input(self, name: str, shape: Iterable[int], syms: Optional[Iterable[int]] = None,
              dtype: int = DType.F32) -> Tensor:
        sh = tuple(int(d) for d in shape)
        s = [int(x) for x in syms] if syms is not None else None
        tid = int(self._impl.add_input(name, list(sh), s, int(dtype)))
        self._in_meta[name] = (sh, int(dtype))
        return Tensor(self, tid, sh, name, int(dtype))

    def output(self, name: str, shape: Iterable[int], syms: Optional[Iterable[int]] = None,
               dtype: int = DType.F32) -> Tensor:
        sh = tuple(int(d) for d in shape)
        s = [int(x) for x in syms] if syms is not None else None
        tid = int(self._impl.add_output(name, list(sh), s, int(dtype)))
        self._out_meta[name] = (sh, int(dtype))
        return Tensor(self, tid, sh, name, int(dtype))

    def state(self, name: str, shape: Iterable[int], dtype: int = DType.F32) -> Tensor:
        sh = tuple(int(d) for d in shape)
        tid = int(self._impl.add_state(name, list(sh), int(dtype)))
        self._st_sh[name] = sh
        return Tensor(self, tid, sh, name, int(dtype))

    def temp(self, name: str, shape: Iterable[int], syms: Optional[Iterable[int]] = None,
             dtype: int = DType.F32) -> Tensor:
        sh = tuple(int(d) for d in shape)
        s = [int(x) for x in syms] if syms is not None else None
        tid = int(self._impl.add_temp(name, list(sh), s, int(dtype)))
        return Tensor(self, tid, sh, name, int(dtype))

    def reshape(self, x: Tensor, new_shape: Iterable[int], syms: Optional[Iterable[int]] = None,
                name: str = "") -> Tensor:
        raw = [int(d) for d in new_shape]
        numel = int(np.prod(x.shape))
        if -1 in raw:
            known = 1
            for d in raw:
                if d != -1:
                    known *= d
            raw = [numel // known if d == -1 else d for d in raw]
        sh = tuple(raw)
        s = [int(v) for v in syms] if syms is not None else None
        if sh == x.shape and s is None:
            return x
        nm = name or self._auto("view")
        tid = int(self._impl.reshape(nm, x.id, list(sh), s))
        return Tensor(self, tid, sh, nm, x.dtype)

    def slice(self, x: Tensor, dim: int, start: int, length: int, len_sym_id: int = -1,
              name: str = "") -> Tensor:
        nm = name or self._auto("slice")
        tid = int(self._impl.slice(nm, x.id, int(dim), int(start), int(length), int(len_sym_id)))
        sh = list(x.shape)
        sh[int(dim)] = int(length)
        return Tensor(self, tid, tuple(sh), nm, x.dtype)

    def transpose(self, x: Tensor, perm: Iterable[int], name: str = "") -> Tensor:
        p = [int(d) for d in perm]
        nm = name or self._auto("trans")
        tid = int(self._impl.transpose(nm, x.id, p))
        out_sh = tuple(x.shape[i] for i in p)
        dt = int(self._impl.tensor_dtype(tid))
        return Tensor(self, tid, out_sh, nm + "_out", dt)

    def matmul(self, a: Tensor, b: Tensor, trans_a: bool = False, trans_b: bool = False,
               name: str = "") -> Tensor:
        nm = name or self._auto("mm")
        tid = int(self._impl.matmul(nm, a.id, b.id, bool(trans_a), bool(trans_b)))
        m = a.shape[-1] if trans_a else a.shape[-2]
        n = b.shape[-2] if trans_b else b.shape[-1]
        batch = a.shape[:-2] if len(a.shape) >= len(b.shape) else b.shape[:-2]
        dt = int(self._impl.tensor_dtype(tid))
        return Tensor(self, tid, (*batch, m, n), nm + "_out", dt)

    def elem(self, op: int, inputs: list[Tensor], name: str = "") -> Tensor:
        nm = name or self._auto("elem")
        tid = int(self._impl.elem(nm, int(op), [t.id for t in inputs]))
        out_sh = _broadcast_shape([t.shape for t in inputs])
        dt = int(self._impl.tensor_dtype(tid))
        return Tensor(self, tid, out_sh, nm + "_out", dt)

    def reduce(self, op: int, x: Tensor, axis: int = -1, out: Optional[Tensor] = None,
               name: str = "") -> Tensor:
        nm = name or self._auto("red")
        oid = out.id if out is not None else 0xFFFFFFFF
        tid = int(self._impl.reduce(nm, int(op), x.id, int(axis), oid))
        if out is not None:
            return out
        sh = (1,) if axis < 0 else tuple(d for i, d in enumerate(x.shape) if i != axis) or (1,)
        dt = int(self._impl.tensor_dtype(tid))
        return Tensor(self, tid, sh, nm + "_out", dt)

    def cast(self, x: Tensor, target_dtype: int, out: Optional[Tensor] = None,
             name: str = "") -> Tensor:
        if out is None and x.dtype == int(target_dtype):
            return x
        nm = name or self._auto("cast")
        oid = out.id if out is not None else 0xFFFFFFFF
        tid = int(self._impl.cast(nm, x.id, int(target_dtype), oid))
        return out if out is not None else Tensor(self, tid, x.shape, nm + "_out", int(target_dtype))

    def op(self, name: str, kernel: Kernel, inputs: list[Tensor], outputs: list[Tensor],
           mutates: list[Tensor] = (), uniform_ids: Iterable[int] = ()) -> None:
        """Register a unified TileIR KernelIR node bound to Graph Tensors."""
        self._impl.custom(
            name,
            kernel._impl,
            [t.id for t in inputs],
            [t.id for t in outputs],
            [t.id for t in mutates],
            [int(u) for u in uniform_ids],
        )

    custom = op

    def compile(self, backend: int = Backend.CPU_UJIT) -> CompiledGraph:
        if backend == Backend.CPU_UJIT:
            cg = self._impl.compile()
        else:
            cg = self._impl.compile_for(int(backend))
        return CompiledGraph(cg, dict(self._in_meta), dict(self._out_meta),
                             dict(self._st_sh), list(self._uni_names))
