"""Low-level cross-platform ctypes bindings to the TileIR shared library."""

import ctypes as ct
import os
import sys
from pathlib import Path


def _lib_names() -> list[str]:
    if sys.platform == "win32":
        return ["tileir.dll", "libtileir.dll"]
    if sys.platform == "darwin":
        return ["libtileir.dylib"]
    return ["libtileir.so"]


def _load_lib() -> ct.CDLL:
    env_path = os.environ.get("TILEIR_LIB")
    candidates: list[Path] = [Path(env_path)] if env_path else []
    root = Path(__file__).resolve().parents[2]
    names = _lib_names()
    search_dirs = [
        root / "build",
        root / "build-cmake",
        root / "build-cmake" / "Release",
        Path("build"),
    ]
    # Also scan per-target build/<triple>/ directories (e.g. build/x86_64-unknown-linux-gnu/)
    build_root = root / "build"
    if build_root.is_dir():
        for sub in sorted(build_root.iterdir()):
            if sub.is_dir():
                search_dirs.append(sub)
    for d in search_dirs:
        for name in names:
            candidates.append(d / name)
    for p in candidates:
        if p.is_file():
            return ct.CDLL(str(p))
    raise RuntimeError(f"TileIR shared library not found (tried {[str(c) for c in candidates]})")


lib = _load_lib()

c_void_p = ct.c_void_p
c_char_p = ct.c_char_p
c_int32 = ct.c_int32
c_uint32 = ct.c_uint32
c_float = ct.c_float
c_int32_p = ct.POINTER(c_int32)
c_uint32_p = ct.POINTER(c_uint32)
c_float_p = ct.POINTER(c_float)

lib.tir_last_error.argtypes = []
lib.tir_last_error.restype = c_char_p
lib.tir_free_str.argtypes = [c_void_p]
lib.tir_free_str.restype = None


def check_ptr(ptr: int, ctx: str = "TileIR error") -> int:
    if not ptr:
        err = lib.tir_last_error()
        msg = err.decode("utf-8", errors="replace") if err else "unknown error"
        raise RuntimeError(f"{ctx}: {msg}")
    return ptr


def take_str(ptr: int) -> str:
    if not ptr:
        return ""
    s = ct.cast(ptr, c_char_p).value.decode("utf-8")
    lib.tir_free_str(ptr)
    return s


# Graph
lib.tir_graph_create.argtypes = []
lib.tir_graph_create.restype = c_void_p
lib.tir_graph_destroy.argtypes = [c_void_p]
lib.tir_graph_add_uniform.argtypes = [c_void_p, c_char_p]
lib.tir_graph_add_uniform.restype = c_int32
lib.tir_graph_input.argtypes = [c_void_p, c_char_p, c_int32_p, c_int32_p, c_int32]
lib.tir_graph_input.restype = c_uint32
lib.tir_graph_output.argtypes = [c_void_p, c_char_p, c_int32_p, c_int32_p, c_int32]
lib.tir_graph_output.restype = c_uint32
lib.tir_graph_state.argtypes = [c_void_p, c_char_p, c_int32_p, c_int32]
lib.tir_graph_state.restype = c_uint32
lib.tir_graph_temp.argtypes = [c_void_p, c_char_p, c_int32_p, c_int32_p, c_int32]
lib.tir_graph_temp.restype = c_uint32
lib.tir_graph_matmul.argtypes = [c_void_p, c_char_p, c_uint32, c_uint32, c_int32, c_int32]
lib.tir_graph_matmul.restype = c_uint32
lib.tir_graph_elem.argtypes = [c_void_p, c_char_p, c_int32, c_uint32_p, c_int32]
lib.tir_graph_elem.restype = c_uint32
lib.tir_graph_reduce.argtypes = [c_void_p, c_char_p, c_int32, c_uint32, c_int32, c_uint32]
lib.tir_graph_reduce.restype = c_uint32
lib.tir_graph_state_dtype.argtypes = [c_void_p, c_char_p, c_int32_p, c_int32, c_int32]
lib.tir_graph_state_dtype.restype = c_uint32
lib.tir_graph_cast.argtypes = [c_void_p, c_char_p, c_uint32, c_int32, c_uint32]
lib.tir_graph_cast.restype = c_uint32
lib.tir_graph_custom.argtypes = [
    c_void_p, c_char_p, c_void_p,
    c_uint32_p, c_int32, c_uint32_p, c_int32, c_uint32_p, c_int32, c_int32_p, c_int32,
]
lib.tir_graph_custom.restype = c_uint32
lib.tir_graph_compile.argtypes = [c_void_p]
lib.tir_graph_compile.restype = c_void_p
lib.tir_compiled_graph_destroy.argtypes = [c_void_p]
lib.tir_compiled_graph_dump.argtypes = [c_void_p, c_int32]
lib.tir_compiled_graph_dump.restype = c_void_p

# Runtime
lib.tir_runtime_create.argtypes = [c_void_p, c_int32, c_uint32]
lib.tir_runtime_create.restype = c_void_p
lib.tir_runtime_destroy.argtypes = [c_void_p]
lib.tir_runtime_input_ptr.argtypes = [c_void_p, c_char_p, c_uint32]
lib.tir_runtime_input_ptr.restype = c_float_p
lib.tir_runtime_output_ptr.argtypes = [c_void_p, c_char_p, c_uint32]
lib.tir_runtime_output_ptr.restype = c_float_p
lib.tir_runtime_import_state.argtypes = [c_void_p, c_char_p, c_float_p]
lib.tir_runtime_import_state.restype = c_int32
lib.tir_runtime_export_state.argtypes = [c_void_p, c_char_p, c_float_p]
lib.tir_runtime_export_state.restype = c_int32
lib.tir_runtime_run.argtypes = [c_void_p, c_uint32, c_float_p, c_int32]

# Direct KernelIR + Parser + Passes + Execution
lib.tir_kernel_create.argtypes = [c_char_p]
lib.tir_kernel_create.restype = c_void_p
lib.tir_kernel_destroy.argtypes = [c_void_p]
lib.tir_kernel_parse.argtypes = [c_char_p]
lib.tir_kernel_parse.restype = c_void_p
lib.tir_kernel_dump.argtypes = [c_void_p]
lib.tir_kernel_dump.restype = c_void_p
lib.tir_kernel_run_default_passes.argtypes = [c_void_p]
lib.tir_kernel_run_default_passes.restype = c_int32
lib.tir_kernel_add_param.argtypes = [c_void_p, c_char_p, c_int32_p, c_int32, c_int32, c_int32]
lib.tir_kernel_add_param.restype = c_uint32
lib.tir_kernel_add_scalar.argtypes = [c_void_p, c_char_p]
lib.tir_kernel_add_scalar.restype = c_int32
lib.tir_kernel_begin_map.argtypes = [c_void_p, c_int32_p, c_int32_p, c_int32, c_int32]
lib.tir_kernel_end_map.argtypes = [c_void_p]
lib.tir_kernel_begin_for.argtypes = [
    c_void_p, c_int32, c_int32, c_int32, c_uint32_p, c_int32, c_uint32_p, c_uint32_p,
]
lib.tir_kernel_yield.argtypes = [c_void_p, c_uint32_p, c_int32]
lib.tir_kernel_end_for.argtypes = [c_void_p]
lib.tir_kernel_barrier.argtypes = [c_void_p, c_int32]
lib.tir_kernel_index.argtypes = [c_void_p, c_int32]
lib.tir_kernel_index.restype = c_uint32
lib.tir_kernel_const_f32.argtypes = [c_void_p, c_float]
lib.tir_kernel_const_f32.restype = c_uint32
lib.tir_kernel_const_f32_tile.argtypes = [c_void_p, c_float, c_int32, c_int32]
lib.tir_kernel_const_f32_tile.restype = c_uint32
lib.tir_kernel_scalar_f32.argtypes = [c_void_p, c_int32]
lib.tir_kernel_scalar_f32.restype = c_uint32
lib.tir_kernel_const_i32.argtypes = [c_void_p, c_int32]
lib.tir_kernel_const_i32.restype = c_uint32
lib.tir_kernel_load.argtypes = [c_void_p, c_uint32, c_int32_p, c_int32]
lib.tir_kernel_load.restype = c_uint32
lib.tir_kernel_load_tile.argtypes = [c_void_p, c_uint32, c_uint32, c_int32, c_int32, c_int32, c_int32]
lib.tir_kernel_load_tile.restype = c_uint32
lib.tir_kernel_load_tile_2d.argtypes = [
    c_void_p, c_uint32, c_uint32, c_int32, c_int32, c_int32, c_int32,
    c_uint32, c_uint32, c_uint32, c_uint32, c_uint32,
]
lib.tir_kernel_load_tile_2d.restype = c_uint32
lib.tir_kernel_store.argtypes = [c_void_p, c_uint32, c_uint32, c_int32_p, c_int32]
lib.tir_kernel_store_tile.argtypes = [c_void_p, c_uint32, c_uint32, c_uint32, c_int32, c_int32, c_int32, c_int32]
lib.tir_kernel_store_tile_2d.argtypes = [
    c_void_p, c_uint32, c_uint32, c_uint32, c_int32, c_int32, c_int32, c_int32,
    c_uint32, c_uint32, c_uint32, c_uint32,
]
lib.tir_kernel_elem.argtypes = [c_void_p, c_int32, c_uint32, c_uint32, c_uint32]
lib.tir_kernel_elem.restype = c_uint32
lib.tir_kernel_int_elem.argtypes = [c_void_p, c_int32, c_uint32, c_uint32]
lib.tir_kernel_int_elem.restype = c_uint32
lib.tir_kernel_reduce.argtypes = [c_void_p, c_int32, c_uint32, c_int32]
lib.tir_kernel_reduce.restype = c_uint32
lib.tir_kernel_dot.argtypes = [c_void_p, c_uint32, c_uint32, c_uint32, c_int32, c_int32]
lib.tir_kernel_dot.restype = c_uint32
lib.tir_kernel_exp_f32.argtypes = [c_void_p, c_uint32]
lib.tir_kernel_exp_f32.restype = c_uint32
lib.tir_kernel_compile.argtypes = [c_void_p, c_int32]
lib.tir_kernel_compile.restype = c_void_p
lib.tir_compiled_kernel_destroy.argtypes = [c_void_p]
lib.tir_compiled_kernel_run.argtypes = [c_void_p, ct.POINTER(c_void_p), c_float_p]
