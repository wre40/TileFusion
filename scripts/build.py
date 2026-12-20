#!/usr/bin/env python3
"""Cross-platform build & xclang cross-compilation driver for TileIR (C++23 modules)."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASMJIT_REV = "c5e044a02494a0f01c2399940b7cd50e59880d67"
ASMJIT_URL = f"https://github.com/asmjit/asmjit/archive/{ASMJIT_REV}.tar.gz"


def run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    res = subprocess.run(cmd, env=env)
    if res.returncode != 0:
        raise SystemExit(res.returncode)


def capture(cmd: list[str]) -> str:
    return subprocess.check_output(cmd, text=True).strip()


def find_toolchain() -> tuple[Path, Path, Path | None]:
    exe = ".exe" if sys.platform == "win32" else ""
    candidates: list[Path] = []
    if xclang_env := os.environ.get("XCLANG_ROOT"):
        candidates.append(Path(xclang_env))
    if conda_prefix := os.environ.get("CONDA_PREFIX"):
        cp = Path(conda_prefix)
        candidates.extend([cp / "opt" / "xclang", cp / "Library" / "opt" / "xclang"])
    default_env = ROOT / ".pixi" / "envs" / "default"
    candidates.extend([default_env / "opt" / "xclang", default_env / "Library" / "opt" / "xclang"])
    if which_cxx := shutil.which("clang++"):
        p = Path(which_cxx).resolve()
        if p.parent.name == "bin" and p.parent.parent.name == "xclang":
            candidates.append(p.parent.parent)

    for xc in candidates:
        cxx = xc / "bin" / f"clang++{exe}"
        ar = xc / "bin" / f"llvm-ar{exe}"
        if cxx.is_file():
            return cxx, (ar if ar.is_file() else Path(shutil.which("llvm-ar") or "ar")), xc

    cxx_str = os.environ.get("CXX") or shutil.which("clang++") or "clang++-19"
    ar_str = os.environ.get("AR") or shutil.which("llvm-ar") or shutil.which("ar") or "ar"
    return Path(cxx_str), Path(ar_str), None


def find_std_cppm(xclang_root: Path | None, target: str) -> Path:
    if env_std := os.environ.get("STD_CPPM"):
        return Path(env_std)
    if xclang_root:
        for rel in (
            f"{target}/usr/share/libc++/v1/std.cppm",
            f"{target}/share/libc++/v1/std.cppm",
        ):
            p = xclang_root / rel
            if p.is_file():
                return p
    for fallback in ("/usr/lib/llvm-19/share/libc++/v1/std.cppm",):
        if Path(fallback).is_file():
            return Path(fallback)
    raise FileNotFoundError(f"std.cppm not found for target '{target}' (xclang_root={xclang_root})")


def ensure_asmjit() -> Path:
    if env_inc := os.environ.get("ASMJIT_INC"):
        p = Path(env_inc)
        if p.is_dir():
            return p
    local_tp = ROOT.parent / "third_party" / f"asmjit-{ASMJIT_REV}"
    if local_tp.is_dir():
        return local_tp
    deps_dir = ROOT / "build" / "_deps"
    cached = deps_dir / f"asmjit-{ASMJIT_REV}"
    if cached.is_dir():
        return cached
    deps_dir.mkdir(parents=True, exist_ok=True)
    tgz = deps_dir / f"asmjit-{ASMJIT_REV}.tar.gz"
    print(f"--- Fetching AsmJit ({ASMJIT_REV[:10]}) ---")
    urllib.request.urlretrieve(ASMJIT_URL, tgz)
    with tarfile.open(tgz, "r:gz") as tf:
        tf.extractall(deps_dir)
    tgz.unlink(missing_ok=True)
    return cached


def can_run_on_host(host_triple: str, target: str) -> bool:
    if target == host_triple:
        return True
    host_m = platform.machine().lower()
    host_is_x64 = host_m in ("x86_64", "amd64")
    host_is_arm64 = host_m in ("aarch64", "arm64")
    if sys.platform == "win32":
        if host_is_x64 and target in ("x86_64-w64-mingw32", "x86_64-pc-windows-msvc"):
            return True
        if host_is_arm64 and target in ("aarch64-w64-mingw32", "aarch64-pc-windows-msvc"):
            return True
    if sys.platform.startswith("linux") and host_is_x64 and target == "x86_64-unknown-linux-musl":
        return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Build TileIR with xclang + C++23 modules")
    ap.add_argument("--target", default="", help="Target triple for xclang compilation")
    ap.add_argument("--skip-tests", action="store_true", help="Build only; do not execute tests")
    ap.add_argument("--clean", action="store_true", help="Clean target build directory before building")
    ap.add_argument("-j", "--jobs", type=int, default=max(1, os.cpu_count() or 2))
    args = ap.parse_args()

    cxx, ar, xclang_root = find_toolchain()
    host_triple = capture([str(cxx), "-dumpmachine"])
    target = args.target or host_triple
    runnable = can_run_on_host(host_triple, target)

    is_windows = ("windows" in target) or ("mingw" in target)
    is_macos = ("apple" in target) or ("darwin" in target)
    is_musl = "musl" in target
    is_linux = "linux" in target
    is_x86_64 = target.startswith(("x86_64", "amd64"))

    std_cppm = find_std_cppm(xclang_root, target)
    build_dir = ROOT / "build" / target
    if args.clean and build_dir.exists():
        shutil.rmtree(build_dir)
    pcm_dir = build_dir / "pcm"
    obj_dir = build_dir / "obj"
    pcm_dir.mkdir(parents=True, exist_ok=True)
    obj_dir.mkdir(parents=True, exist_ok=True)

    target_flags = [f"--target={target}"] if args.target else []
    pic_flags = [] if is_windows else ["-fPIC"]
    win_flags = ["-D_CRT_SECURE_NO_WARNINGS"] if is_windows else []
    base_flags = [*target_flags, "-std=c++23", "-O2", *pic_flags, *win_flags, "-Wall", "-Wextra", "-Werror"]
    if xclang_root is None:
        base_flags.append("-stdlib=libc++")

    cxx_flags = [*base_flags, f"-fprebuilt-module-path={pcm_dir}"]
    if is_windows:
        ld_flags: list[str] = []
    elif is_linux and not is_musl:
        ld_flags = ["-lpthread", "-lrt"]
    else:
        ld_flags = ["-lpthread"]
    if xclang_root is None:
        ld_flags = ["-stdlib=libc++", "-lc++abi", *ld_flags]

    version_line = capture([str(cxx), "--version"]).splitlines()[0]
    print(f"=== Toolchain : {version_line} ===")
    print(f"=== Host      : {host_triple} ===")
    print(f"=== Target    : {target} ({'runnable' if runnable else 'cross'}, x86_64={is_x86_64}) ===")
    print(f"=== std.cppm  : {std_cppm} ===")

    # 0a. Build AsmJit static library for x86_64 targets
    asmjit_inc: Path | None = None
    asmjit_lib = build_dir / "libasmjit.a"
    if is_x86_64:
        asmjit_inc = ensure_asmjit()
        if not asmjit_lib.is_file():
            print(f"--- Building libasmjit.a for {target} ---")
            asm_obj = build_dir / "asmjit_obj"
            asm_obj.mkdir(parents=True, exist_ok=True)
            asm_srcs: list[Path] = []
            for sub in ("core", "x86", "ujit", "support", "axl"):
                d = asmjit_inc / "asmjit" / sub
                if d.is_dir():
                    asm_srcs.extend(sorted(p for p in d.rglob("*.cpp") if not p.name.endswith("_test.cpp")))

            def _compile_asm(src: Path) -> Path:
                rel = str(src.relative_to(asmjit_inc)).replace("/", "_").replace("\\", "_")
                out = asm_obj / f"{rel}.o"
                run([
                    str(cxx), *target_flags, "-std=c++20", "-O2", *pic_flags,
                    "-DASMJIT_STATIC", "-DASMJIT_NO_FOREIGN", f"-I{asmjit_inc}",
                    "-c", str(src), "-o", str(out),
                ])
                return out

            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                objs = list(pool.map(_compile_asm, asm_srcs))
            run([str(ar), "rcs", str(asmjit_lib), *(str(o) for o in objs)])

    # 0b. Precompile C++23 std module once per target
    std_pcm = pcm_dir / "std.pcm"
    std_obj = obj_dir / "std.o"
    if not std_pcm.is_file():
        run([
            str(cxx), *base_flags, "-isystem", str(std_cppm.parent),
            "-Wno-reserved-module-identifier", "--precompile", str(std_cppm), "-o", str(std_pcm),
        ])
        run([str(cxx), *base_flags, "-Wno-unused-command-line-argument", "-c", str(std_pcm), "-o", str(std_obj)])

    # Record clean -c compile commands (without -fprebuilt-module-path / linker flags) so clice & clangd
    # can scan all module units (including std.cppm) and build their own PCM cache reliably.
    compdb: list[dict[str, object]] = [{
        "directory": str(ROOT),
        "arguments": [
            str(cxx), *base_flags, "-isystem", str(std_cppm.parent),
            "-Wno-reserved-module-identifier", "-c", str(std_cppm), "-o", str(std_obj),
        ],
        "file": str(std_cppm),
        "output": str(std_obj),
    }]
    lib_objs: list[str] = [str(std_obj)]

    def compile_mod(mod_name: str, src: str, extra: list[str] | None = None, *, into_lib: bool = True) -> None:
        ex = extra or []
        pcm = pcm_dir / f"{mod_name}.pcm"
        obj = obj_dir / f"{mod_name}.o"
        src_abs = str(ROOT / src)
        compdb.append({
            "directory": str(ROOT),
            "arguments": [str(cxx), *base_flags, *ex, "-c", src_abs, "-o", str(obj)],
            "file": src_abs,
            "output": str(obj),
        })
        run([str(cxx), *cxx_flags, *ex, "--precompile", src_abs, "-o", str(pcm)])
        run([str(cxx), *cxx_flags, *ex, "-Wno-unused-command-line-argument", "-c", str(pcm), "-o", str(obj)])
        if into_lib:
            lib_objs.append(str(obj))

    def compile_tus(items: list[tuple[str, str, list[str]]], *, into_lib: bool = True) -> None:
        for name, src, ex in items:
            src_abs = str(ROOT / src)
            out_abs = str(obj_dir / f"{name}.o")
            compdb.append({
                "directory": str(ROOT),
                "arguments": [str(cxx), *base_flags, *ex, "-c", src_abs, "-o", out_abs],
                "file": src_abs,
                "output": out_abs,
            })
            if into_lib:
                lib_objs.append(out_abs)
        def _one(item: tuple[str, str, list[str]]) -> None:
            name, src, ex = item
            run([str(cxx), *cxx_flags, *ex, "-c", str(ROOT / src), "-o", str(obj_dir / f"{name}.o")])
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(_one, items))

    # Layer 1: core
    for m, s in [
        ("tileir.core.types", "core/types.cppm"),
        ("tileir.core.diagnostic", "core/diagnostic.cppm"),
        ("tileir.core.target", "core/target.cppm"),
        ("tileir.core", "core/core.cppm"),
    ]:
        compile_mod(m, s)

    # Layer 2: ir
    for m, s in [
        ("tileir.ir.op", "ir/op.cppm"),
        ("tileir.ir.kernel", "ir/kernel_ir.cppm"),
        ("tileir.ir.builder", "ir/builder.cppm"),
        ("tileir.ir.expr", "ir/expr.cppm"),
        ("tileir.ir.def_use", "ir/def_use.cppm"),
        ("tileir.ir.stride_analysis", "ir/stride_analysis.cppm"),
        ("tileir.ir.verifier", "ir/verifier.cppm"),
        ("tileir.ir.printer", "ir/printer.cppm"),
        ("tileir.ir.parser", "ir/parser.cppm"),
        ("tileir.ir", "ir/ir.cppm"),
    ]:
        compile_mod(m, s)
    compile_tus([
        ("ir_builder", "ir/builder.cpp", []),
        ("ir_def_use", "ir/def_use.cpp", []),
        ("ir_verifier", "ir/verifier.cpp", []),
        ("ir_printer", "ir/printer.cpp", []),
        ("ir_parser", "ir/parser.cpp", []),
    ])

    # Layer 2b: ops (math & pure TileIR kernels)
    for m, s in [
        ("tileir.ops.math", "ops/math.cppm"),
        ("tileir.ops.kernels", "ops/kernels.cppm"),
    ]:
        compile_mod(m, s)

    # Layer 3: pass
    compile_mod("tileir.pass.cost_model", "pass/cost_model.cppm")
    compile_mod("tileir.pass.cost_model_internal", "pass/cost_model_internal.cppm", into_lib=True)
    compile_mod("tileir.pass", "pass/pass.cppm")
    compile_tus([
        ("pass_mgr", "pass/pass.cpp", []),
        ("pass_dce", "pass/dce.cpp", []),
        ("pass_liveness", "pass/liveness.cpp", []),
        ("pass_simplify", "pass/simplify.cpp", []),
        ("pass_bounds_elim", "pass/bounds_elim.cpp", []),
        ("pass_lower_math", "pass/lower_math.cpp", []),
        ("pass_retile", "pass/retile.cpp", []),
        ("pass_flow_trace", "pass/flow_trace.cpp", []),
        ("pass_cost_model", "pass/cost_model.cpp", []),
        ("pass_cost_model_gpu", "pass/cost_model_gpu.cpp", []),
        ("pass_cost_model_cpu", "pass/cost_model_cpu.cpp", []),
    ])

    # Layer 4: graph
    for m, s in [
        ("tileir.graph.core", "graph/graph.cppm"),
        ("tileir.graph.fusion", "graph/fusion.cppm"),
        ("tileir.graph.fusion_internal", "graph/fusion_internal.cppm"),
        ("tileir.graph.scheduler", "graph/scheduler.cppm"),
        ("tileir.graph.memory_plan", "graph/memory_plan.cppm"),
        ("tileir.graph.lowering", "graph/lowering.cppm"),
        ("tileir.graph", "graph/graph_all.cppm"),
    ]:
        compile_mod(m, s)
    compile_tus([
        ("graph_core", "graph/graph.cpp", []),
        ("graph_fusion", "graph/fusion.cpp", []),
        ("graph_fusion_common", "graph/fusion_common.cpp", []),
        ("graph_fusion_clone", "graph/fusion_clone.cpp", []),
        ("graph_fusion_inline", "graph/fusion_inline.cpp", []),
        ("graph_fusion_grid", "graph/fusion_grid.cpp", []),
        ("graph_fusion_loop_fuse", "graph/fusion_loop_fuse.cpp", []),
        ("graph_fusion_online_reduce", "graph/fusion_online_reduce.cpp", []),
        ("graph_sched", "graph/scheduler.cpp", []),
        ("graph_memplan", "graph/memory_plan.cpp", []),
        ("graph_lowering", "graph/lowering.cpp", []),
    ])

    # Layer 4b: ops (graph-level NN ops & umbrella)
    compile_mod("tileir.ops.nn-helpers", "ops/nn_helpers.cppm")
    compile_mod("tileir.ops.nn", "ops/nn.cppm")
    compile_mod("tileir.ops", "ops/ops.cppm")
    compile_tus([
        ("ops_nn", "ops/nn.cpp", []),
        ("ops_nn_norm", "ops/nn_norm.cpp", []),
        ("ops_nn_transformer", "ops/nn_transformer.cpp", []),
        ("ops_nn_index", "ops/nn_index.cpp", []),
    ])

    # Layer 4c: autograd
    compile_mod("tileir.autograd", "autograd/autograd.cppm")
    compile_tus([
        ("autograd_tape", "autograd/tape.cpp", []),
        ("autograd_rules", "autograd/rules.cpp", []),
        ("autograd_rules_nn", "autograd/rules_nn.cpp", []),
    ])

    # Layer 5: runtime
    compile_mod("tileir.runtime.thread_pool", "runtime/thread_pool.cppm")
    compile_mod("tileir.runtime.backend", "runtime/backend.cppm")
    compile_mod("tileir.runtime", "runtime/runtime.cppm")
    compile_tus([
        ("runtime_pool", "runtime/thread_pool.cpp", []),
        ("runtime_backend", "runtime/backend.cpp", []),
        ("runtime_exec", "runtime/runtime.cpp", []),
    ])

    # Layer 6a: ref_interp backend
    compile_mod("tileir.backend.ref_interp", "backends/ref_interp/ref_interp.cppm")
    compile_tus([("be_ref_interp", "backends/ref_interp/ref_interp.cpp", [])])

    # Layer 6b: cpu_ujit backend (full x86_64 JIT or architecture-neutral stub)
    if is_x86_64:
        asm_flags = [f"-I{asmjit_inc}", "-DASMJIT_STATIC"]
        compile_mod("tileir.backend.cpu_ujit-internal", "backends/cpu_ujit/internal.cppm", asm_flags)
        compile_mod("tileir.backend.cpu_ujit-for_opt_internal", "backends/cpu_ujit/for_opt_internal.cppm", asm_flags)
        compile_mod("tileir.backend.cpu_ujit-tile_fuse_internal", "backends/cpu_ujit/tile_fuse_internal.cppm", asm_flags)
        compile_mod("tileir.backend.cpu_ujit", "backends/cpu_ujit/cpu_ujit.cppm", asm_flags)
        compile_tus([
            ("be_ujit_compiler", "backends/cpu_ujit/compiler.cpp", asm_flags),
            ("be_ujit_mem", "backends/cpu_ujit/mem.cpp", asm_flags),
            ("be_ujit_reg", "backends/cpu_ujit/reg_ops.cpp", asm_flags),
            ("be_ujit_region", "backends/cpu_ujit/region_emit.cpp", asm_flags),
            ("be_ujit_interchange", "backends/cpu_ujit/grid_interchange.cpp", asm_flags),
            ("be_ujit_map", "backends/cpu_ujit/map_loop.cpp", asm_flags),
            ("be_ujit_for_opt", "backends/cpu_ujit/for_opt.cpp", asm_flags),
            ("be_ujit_for_opt_outer", "backends/cpu_ujit/for_opt_outer.cpp", asm_flags),
            ("be_ujit_for_opt_striped", "backends/cpu_ujit/for_opt_striped.cpp", asm_flags),
            ("be_ujit_tile_fuse", "backends/cpu_ujit/tile_fuse.cpp", asm_flags),
            ("be_ujit_tile_fuse_plan", "backends/cpu_ujit/tile_fuse_plan.cpp", asm_flags),
            ("be_ujit_tile_fuse_mem", "backends/cpu_ujit/tile_fuse_mem.cpp", asm_flags),
            ("be_ujit_tile_mem", "backends/cpu_ujit/tile_mem.cpp", asm_flags),
            ("be_ujit_tile_elem", "backends/cpu_ujit/tile_elem.cpp", asm_flags),
            ("be_ujit_tile_pack", "backends/cpu_ujit/tile_pack.cpp", asm_flags),
            ("be_ujit_tile_dot", "backends/cpu_ujit/tile_dot.cpp", asm_flags),
            ("be_ujit_tile_reduce", "backends/cpu_ujit/tile_reduce.cpp", asm_flags),
        ])
    else:
        compile_mod("tileir.backend.cpu_ujit", "backends/cpu_ujit/cpu_ujit.cppm")
        compile_tus([("be_ujit_stub", "backends/cpu_ujit/stub.cpp", [])])

    # Layer 6c: cuda_ptx backend (dynamic driver loader, zero CUDA SDK dependency)
    compile_mod("tileir.backend.cuda_ptx.arch", "backends/cuda_ptx/gpu_arch.cppm")
    compile_mod("tileir.backend.cuda_ptx.driver", "backends/cuda_ptx/cuda_driver.cppm")
    compile_mod("tileir.backend.cuda_ptx.layout", "backends/cuda_ptx/gpu_layout.cppm")
    compile_mod("tileir.backend.cuda_ptx.ir", "backends/cuda_ptx/gpu_ir.cppm")
    compile_mod("tileir.backend.cuda_ptx.ptx", "backends/cuda_ptx/ptx_emitter.cppm")
    compile_mod("tileir.backend.cuda_ptx", "backends/cuda_ptx/cuda_ptx.cppm")
    compile_tus([
        ("be_cuda_driver", "backends/cuda_ptx/cuda_driver.cpp", []),
        ("be_cuda_gpu_ir", "backends/cuda_ptx/gpu_ir.cpp", []),
        ("be_cuda_clone", "backends/cuda_ptx/gpu_clone.cpp", []),
        ("be_cuda_lower", "backends/cuda_ptx/lower_to_gpu.cpp", []),
        ("be_cuda_layout_assign", "backends/cuda_ptx/layout_assign.cpp", []),
        ("be_cuda_sw_pipe", "backends/cuda_ptx/software_pipeline.cpp", []),
        ("be_cuda_loop_peel", "backends/cuda_ptx/loop_peel.cpp", []),
        ("be_cuda_loop_unroll", "backends/cuda_ptx/loop_unroll.cpp", []),
        ("be_cuda_smem_alloc", "backends/cuda_ptx/smem_alloc.cpp", []),
        ("be_cuda_simplify", "backends/cuda_ptx/gpu_simplify.cpp", []),
        ("be_cuda_vec", "backends/cuda_ptx/gpu_vectorize.cpp", []),
        ("be_cuda_ptx_emit", "backends/cuda_ptx/ptx_emitter.cpp", []),
        ("be_cuda_ptx_tile_io", "backends/cuda_ptx/ptx_tile_io.cpp", []),
        ("be_cuda_ptx_coop", "backends/cuda_ptx/ptx_coop.cpp", []),
        ("be_cuda_ptx_mem", "backends/cuda_ptx/ptx_mem.cpp", []),
        ("be_cuda_ptx_mma_frag", "backends/cuda_ptx/ptx_mma_frag.cpp", []),
        ("be_cuda_ptx_mma", "backends/cuda_ptx/ptx_mma.cpp", []),
        ("be_cuda_ptx_ops", "backends/cuda_ptx/ptx_ops.cpp", []),
        ("be_cuda_backend", "backends/cuda_ptx/gpu_backend.cpp", []),
    ])

    # Umbrella module
    compile_mod("tileir", "tileir.cppm")

    # Archive libtileir.a from exact built object list (unlink first to avoid stale members)
    tileir_a = build_dir / "libtileir.a"
    tileir_a.unlink(missing_ok=True)
    run([str(ar), "rcs", str(tileir_a), *lib_objs])

    link_deps = [str(tileir_a)]
    if is_x86_64:
        link_deps.append(str(asmjit_lib))

    # Shared library for Python / C ABI (skip on static-only musl targets)
    shared_lib: Path | None = None
    if not is_musl:
        compile_mod("tileir.c_api.internal", "c_api/c_api_internal.cppm", into_lib=False)
        compile_tus([
            ("c_api_graph", "c_api/c_api_graph.cpp", []),
            ("c_api_ir", "c_api/c_api_ir.cpp", []),
            ("c_api_autograd", "c_api/c_api_autograd.cpp", []),
        ], into_lib=False)
        c_api_objs = [str(obj_dir / n) for n in (
            "tileir.c_api.internal.o", "c_api_graph.o", "c_api_ir.o", "c_api_autograd.o"
        )]
        lib_name = "tileir.dll" if is_windows else ("libtileir.dylib" if is_macos else "libtileir.so")
        shared_lib = build_dir / lib_name
        run([
            str(cxx), *target_flags, "-shared", *pic_flags,
            *c_api_objs, *link_deps, *ld_flags, "-o", str(shared_lib),
        ])

    # Test executables
    exe_ext = ".exe" if is_windows else ""
    test_names = ["test_ir_core", "test_passes", "test_backends", "test_e2e", "test_cuda_ptx", "test_cuda_fuzz"]
    for t in test_names:
        out_bin = build_dir / f"{t}{exe_ext}"
        src_abs = str(ROOT / "tests" / f"{t}.cpp")
        test_obj = str(obj_dir / f"{t}.o")
        compdb.append({
            "directory": str(ROOT),
            "arguments": [str(cxx), *base_flags, "-c", src_abs, "-o", test_obj],
            "file": src_abs,
            "output": test_obj,
        })
        run([str(cxx), *cxx_flags, src_abs, *link_deps, *ld_flags, "-o", str(out_bin)])

    # Export compile_commands.json (target build dir + repo root for any runnable host target)
    compdb_path = build_dir / "compile_commands.json"
    compdb_json = json.dumps(compdb, indent=2) + "\n"
    compdb_path.write_text(compdb_json, encoding="utf-8")
    if runnable:
        (ROOT / "compile_commands.json").write_text(compdb_json, encoding="utf-8")

    print(f"=== BUILD OK ({target}) ===")
    print(f"  Static lib : {tileir_a}")
    if shared_lib:
        print(f"  Shared lib : {shared_lib}")
    print(f"  CompDB     : {compdb_path}")

    if not runnable or args.skip_tests:
        if not runnable:
            print(f"=== Cross-compiled for {target}; skipping host test execution ===")
        return

    for t in test_names:
        print(f"--- Running {t} ---")
        run([str(build_dir / f"{t}{exe_ext}")])

    if shared_lib and list((ROOT / "python" / "tileir").glob("_core*")):
        print("--- Running Python frontend test suite ---")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "python")
        env["TILEIR_LIB"] = str(shared_lib)
        run([sys.executable, str(ROOT / "tests" / "test_python.py")], env=env)


if __name__ == "__main__":
    main()
