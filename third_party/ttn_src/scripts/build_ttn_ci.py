#!/usr/bin/env python3
"""Cross-platform builder for minimal LLVM/MLIR + ttn (Triton 3.9.0 TTIR -> NVPTX).

Clones llvm-project@b010a18d and triton@v3.9.0, applies the patches in
third_party/ttn_src/patches, builds the minimal 140-lib LLVM/MLIR closure,
and builds/installs ttn (ttn.dll / libttn.so, ttn.h, libdevice.10.bc).
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path

LLVM_COMMIT = "b010a18d2b648cab83c83967ff26b8fde11acdc6"
TRITON_TAG = "v3.9.0"

LLVM_LIBS = [
    "LLVMAggressiveInstCombine", "LLVMAnalysis", "LLVMAsmParser", "LLVMAsmPrinter",
    "LLVMBinaryFormat", "LLVMBitReader", "LLVMBitWriter", "LLVMBitstreamReader",
    "LLVMCGData", "LLVMCodeGen", "LLVMCodeGenTypes", "LLVMCore",
    "LLVMDebugInfoBTF", "LLVMDebugInfoCodeView", "LLVMDebugInfoDWARF", "LLVMDebugInfoDWARFLowLevel",
    "LLVMDebugInfoGSYM", "LLVMDebugInfoMSF", "LLVMDebugInfoPDB", "LLVMDemangle",
    "LLVMFrontendAtomic", "LLVMFrontendDirective", "LLVMFrontendHLSL", "LLVMFrontendOffloading",
    "LLVMFrontendOpenMP", "LLVMIRReader", "LLVMInstCombine", "LLVMInstrumentation",
    "LLVMLinker", "LLVMMC", "LLVMMCParser", "LLVMNVPTXCodeGen", "LLVMNVPTXDesc",
    "LLVMNVPTXInfo", "LLVMObjCARCOpts", "LLVMObject", "LLVMObjectYAML", "LLVMProfileData",
    "LLVMRemarks", "LLVMSandboxIR", "LLVMScalarOpts", "LLVMSelectionDAG", "LLVMSupport",
    "LLVMSymbolize", "LLVMTarget", "LLVMTargetParser", "LLVMTextAPI", "LLVMTransformUtils",
    "LLVMVectorize", "LLVMipo",
]

MLIR_LIBS = [
    "MLIRAffineAnalysis", "MLIRAffineDialect", "MLIRAnalysis", "MLIRArithAttrToLLVMConversion",
    "MLIRArithDialect", "MLIRArithToLLVM", "MLIRArithTransforms", "MLIRArithUtils",
    "MLIRAsmParser", "MLIRBufferizationDialect", "MLIRBufferizationTransforms",
    "MLIRBuiltinToLLVMIRTranslation", "MLIRBytecodeReader", "MLIRCallInterfaces",
    "MLIRCastInterfaces", "MLIRComplexDialect", "MLIRControlFlowDialect",
    "MLIRControlFlowInterfaces", "MLIRControlFlowToLLVM", "MLIRDLTIDialect",
    "MLIRDataLayoutInterfaces", "MLIRDestinationStyleOpInterface", "MLIRDialect",
    "MLIRDialectUtils", "MLIRFuncDialect", "MLIRFuncToLLVM", "MLIRFuncTransforms",
    "MLIRFunctionInterfaces", "MLIRGPUDialect", "MLIRGPUToGPURuntimeTransforms",
    "MLIRGPUToNVVMTransforms", "MLIRIR", "MLIRIndexDialect", "MLIRIndexToLLVM",
    "MLIRIndexingMapOpInterface", "MLIRInferIntDivisibilityOpInterface",
    "MLIRInferIntRangeCommon", "MLIRInferIntRangeInterface",
    "MLIRInferStridedMetadataInterface", "MLIRInferTypeOpInterface",
    "MLIRLLVMCommonConversion", "MLIRLLVMDialect", "MLIRLLVMIRTransforms",
    "MLIRLLVMToLLVMIRTranslation", "MLIRLoopLikeInterface", "MLIRMaskableOpInterface",
    "MLIRMaskingOpInterface", "MLIRMathDialect", "MLIRMathToLLVM", "MLIRMathToNVVM",
    "MLIRMemOpInterfaces", "MLIRMemRefDialect", "MLIRMemRefUtils",
    "MLIRMemorySlotInterfaces", "MLIRMemorySlotUtils", "MLIRNVGPUDialect",
    "MLIRNVVMDialect", "MLIRNVVMToLLVM", "MLIRNVVMToLLVMIRTranslation",
    "MLIROpenACCMPCommon", "MLIROpenMPDialect", "MLIRParallelCombiningOpInterface",
    "MLIRParser", "MLIRPass", "MLIRPresburger", "MLIRPtrMemorySpaceInterfaces",
    "MLIRReconcileUnrealizedCasts", "MLIRRewrite", "MLIRRuntimeVerifiableOpInterface",
    "MLIRSCFDialect", "MLIRSCFToControlFlow", "MLIRSCFTransforms", "MLIRSCFUtils",
    "MLIRShapedOpInterfaces", "MLIRShardDialect", "MLIRShardingInterface",
    "MLIRSideEffectInterfaces", "MLIRSparseTensorDialect", "MLIRSubsetOpInterface",
    "MLIRSupport", "MLIRTargetLLVMIRExport", "MLIRTensorDialect", "MLIRTransformUtils",
    "MLIRTransforms", "MLIRTranslateLib", "MLIRUBDialect", "MLIRUBToLLVM",
    "MLIRValueBoundsOpInterface", "MLIRVectorDialect", "MLIRVectorInterfaces",
    "MLIRVectorUtils", "MLIRViewLikeInterface",
]


def run(cmd: list[str], *, cwd: Path | None = None) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def clone_and_patch_llvm(src_dir: Path, patch_file: Path) -> None:
    if (src_dir / ".git").exists():
        return
    src_dir.mkdir(parents=True, exist_ok=True)
    run(["git", "init"], cwd=src_dir)
    run(["git", "remote", "add", "origin", "https://github.com/llvm/llvm-project.git"], cwd=src_dir)
    run(["git", "fetch", "--depth", "1", "origin", LLVM_COMMIT], cwd=src_dir)
    run(["git", "checkout", "FETCH_HEAD"], cwd=src_dir)
    run(["git", "apply", "--whitespace=nowarn", str(patch_file)], cwd=src_dir)


def clone_and_patch_triton(src_dir: Path, patch_file: Path) -> None:
    if (src_dir / ".git").exists():
        return
    src_dir.parent.mkdir(parents=True, exist_ok=True)
    run(["git", "clone", "--depth", "1", "--branch", TRITON_TAG,
         "https://github.com/triton-lang/triton.git", str(src_dir)])
    run(["git", "apply", "--whitespace=nowarn", str(patch_file)], cwd=src_dir)


def patch_llvm_exports(llvm_install: Path) -> None:
    for rel in (
        "lib/cmake/llvm/LLVMExports.cmake",
        "lib/cmake/mlir/MLIRTargets.cmake",
    ):
        cmake_file = llvm_install / rel
        if not cmake_file.exists():
            continue
        text = cmake_file.read_text(encoding="utf-8")
        needle = "foreach(_cmake_target IN LISTS _cmake_import_check_targets)"
        if needle in text:
            rep = 'set(_cmake_import_check_targets "")\n' + needle
            cmake_file.write_text(text.replace(needle, rep), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path, help="Scratch directory for sources & build trees")
    parser.add_argument("--install-dir", required=True, type=Path, help="Destination for ttn install (e.g. third_party/ttn)")
    parser.add_argument("--xclang-root", type=Path, default=None, help="Path to xclang root (defaults to .pixi/envs/default/opt/xclang)")
    parser.add_argument("--python", type=Path, default=Path(sys.executable), help="Python3 executable for LLVM/Triton CMake")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 4, help="Parallel build jobs")
    args = parser.parse_args()

    ttn_src_dir = Path(__file__).resolve().parent.parent
    repo_root = ttn_src_dir.parent.parent
    xclang_root = (args.xclang_root or (repo_root / ".pixi/envs/default/opt/xclang")).resolve()
    xclang_bin = xclang_root / "bin"
    toolchain_cmake = xclang_root / "lib/cmake/xclang/toolchain.cmake"

    work_dir = args.work_dir.resolve()
    install_dir = args.install_dir.resolve()
    llvm_src = work_dir / "src/llvm-project"
    triton_src = work_dir / "src/triton"
    llvm_build = work_dir / "build/llvm"
    llvm_install = work_dir / "install/llvm"
    ttn_build = work_dir / "build/ttn"

    clone_and_patch_llvm(llvm_src, ttn_src_dir / "patches/llvm-b010a18d.patch")
    clone_and_patch_triton(triton_src, ttn_src_dir / "patches/triton-v3.9.0.patch")

    is_windows = platform.system() == "Windows"
    hot_o2_cmake = (ttn_src_dir / "scripts/llvm_hot_o2.cmake").as_posix()

    if is_windows:
        flags = (
            "/clang:-stdlib=platform /Gw /utf-8 "
            "/D_SILENCE_NONFLOATING_COMPLEX_DEPRECATION_WARNING "
            "/clang:-fno-asynchronous-unwind-tables /clang:-fno-unwind-tables "
            "/DLLVM_STRIP_GPU_ONLY /DMLIR_STRIP_GPU_ONLY"
        )
        min_size_flags = "/clang:-Oz /DNDEBUG"
        compiler_args = [
            f"-DCMAKE_C_COMPILER={(xclang_bin / 'clang-cl.exe').as_posix()}",
            f"-DCMAKE_CXX_COMPILER={(xclang_bin / 'clang-cl.exe').as_posix()}",
            f"-DCMAKE_LINKER={(xclang_bin / 'lld-link.exe').as_posix()}",
            f"-DCMAKE_AR={(xclang_bin / 'llvm-lib.exe').as_posix()}",
            f"-DCMAKE_RC_COMPILER={(xclang_bin / 'llvm-rc.exe').as_posix()}",
            "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL",
        ]
    else:
        flags = (
            "-ffunction-sections -fdata-sections "
            "-fno-asynchronous-unwind-tables -fno-unwind-tables "
            "-DLLVM_STRIP_GPU_ONLY -DMLIR_STRIP_GPU_ONLY"
        )
        min_size_flags = "-Oz -DNDEBUG"
        compiler_args = [
            f"--toolchain={toolchain_cmake.as_posix()}",
            "-DXCLANG_STDLIB=platform",
            "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
        ]

    # 1. Configure, build & install minimal LLVM/MLIR
    llvm_cfg_cmd = [
        "cmake", "-G", "Ninja",
        "-S", str(llvm_src / "llvm"),
        "-B", str(llvm_build),
        "-DCMAKE_BUILD_TYPE=MinSizeRel",
        f"-DCMAKE_INSTALL_PREFIX={llvm_install.as_posix()}",
        *compiler_args,
        f"-DCMAKE_C_FLAGS={flags}",
        f"-DCMAKE_CXX_FLAGS={flags}",
        f"-DCMAKE_C_FLAGS_MINSIZEREL={min_size_flags}",
        f"-DCMAKE_CXX_FLAGS_MINSIZEREL={min_size_flags}",
        f"-DCMAKE_PROJECT_LLVM_INCLUDE={hot_o2_cmake}",
        f"-DPython3_EXECUTABLE={args.python.as_posix()}",
        "-DLLVM_ENABLE_PROJECTS=mlir",
        "-DLLVM_TARGETS_TO_BUILD=NVPTX",
        "-DLLVM_INTRINSIC_KEEP_TARGETS=nvvm",
        "-DLLVM_ENABLE_LTO=Thin",
        "-DLLVM_ENABLE_ASSERTIONS=OFF",
        "-DLLVM_ENABLE_UNWIND_TABLES=OFF",
        "-DLLVM_ENABLE_BACKTRACES=OFF",
        "-DLLVM_ENABLE_CRASH_OVERRIDES=OFF",
        "-DLLVM_BUILD_TOOLS=OFF",
        "-DLLVM_INCLUDE_TOOLS=ON",
        "-DLLVM_BUILD_LLVM_C_DYLIB=OFF",
        "-DLLVM_INCLUDE_TESTS=OFF",
        "-DLLVM_INCLUDE_EXAMPLES=OFF",
        "-DLLVM_INCLUDE_BENCHMARKS=OFF",
        "-DLLVM_INCLUDE_DOCS=OFF",
        "-DLLVM_INCLUDE_UTILS=OFF",
        "-DLLVM_INSTALL_UTILS=OFF",
        "-DMLIR_INCLUDE_TESTS=OFF",
        "-DMLIR_ENABLE_BINDINGS_PYTHON=OFF",
        "-DMLIR_ENABLE_EXECUTION_ENGINE=OFF",
        "-DMLIR_ENABLE_PDL_IN_PATTERNMATCH=OFF",
        "-DMLIR_STRIP_GPU_ONLY=ON",
        "-DLLVM_ENABLE_DIA_SDK=OFF",
        "-DLLVM_ENABLE_ZLIB=OFF",
        "-DLLVM_ENABLE_ZSTD=OFF",
        "-DLLVM_ENABLE_LIBXML2=OFF",
        "-DLLVM_ENABLE_BINDINGS=OFF",
        "-DLLVM_ENABLE_RTTI=OFF",
        "-DLLVM_ENABLE_EH=OFF",
        "-DLLVM_DISABLE_ASSEMBLY_FILES=ON",
        "-DLLVM_PARALLEL_LINK_JOBS=4",
        "-DCMAKE_CXX_MODULE_STD=OFF",
        "-DCMAKE_CXX_SCAN_FOR_MODULES=OFF",
    ]
    run(llvm_cfg_cmd)

    all_libs = LLVM_LIBS + MLIR_LIBS
    run(["cmake", "--build", str(llvm_build), "-j", str(args.jobs),
         "--target", "llvm-tblgen", "mlir-tblgen", "llvm-headers", *all_libs])

    install_comps = [
        "llvm-tblgen", "mlir-tblgen", "llvm-headers", "mlir-headers",
        "cmake-exports", "mlir-cmake-exports", *all_libs,
    ]
    for comp in install_comps:
        run(["cmake", "--install", str(llvm_build), "--component", comp], cwd=work_dir)

    patch_llvm_exports(llvm_install)

    # 2. Configure, build & install ttn
    if is_windows:
        ttn_flags = (
            "/clang:-stdlib=platform /Gw /utf-8 "
            "/D_SILENCE_NONFLOATING_COMPLEX_DEPRECATION_WARNING "
            "/clang:-flto=thin /clang:-fno-asynchronous-unwind-tables /clang:-fno-unwind-tables"
        )
        lto_cache = (work_dir / "build/ttn/lto.cache").as_posix()
        ttn_extra = [
            f"-DCMAKE_SHARED_LINKER_FLAGS=/lldltocache:{lto_cache}",
            f"-DCMAKE_EXE_LINKER_FLAGS=/lldltocache:{lto_cache}",
        ]
    else:
        ttn_flags = (
            "-flto=thin -ffunction-sections -fdata-sections -fvisibility=hidden "
            "-fno-asynchronous-unwind-tables -fno-unwind-tables"
        )
        ttn_extra = [
            "-DCMAKE_SHARED_LINKER_FLAGS=-Wl,--gc-sections,--icf=safe,--exclude-libs,ALL",
        ]

    ttn_cfg_cmd = [
        "cmake", "-G", "Ninja",
        "-S", str(ttn_src_dir / "ttn"),
        "-B", str(ttn_build),
        "-DCMAKE_BUILD_TYPE=MinSizeRel",
        f"-DCMAKE_INSTALL_PREFIX={install_dir.as_posix()}",
        *compiler_args,
        f"-DCMAKE_C_FLAGS={ttn_flags}",
        f"-DCMAKE_CXX_FLAGS={ttn_flags}",
        f"-DCMAKE_C_FLAGS_MINSIZEREL={min_size_flags}",
        f"-DCMAKE_CXX_FLAGS_MINSIZEREL={min_size_flags}",
        *ttn_extra,
        f"-DPython3_EXECUTABLE={args.python.as_posix()}",
        f"-DTRITON_SOURCE_DIR={triton_src.as_posix()}",
        f"-DLLVM_SYSPATH={llvm_install.as_posix()}",
        f"-DMLIR_DIR={(llvm_install / 'lib/cmake/mlir').as_posix()}",
        f"-DLLVM_DIR={(llvm_install / 'lib/cmake/llvm').as_posix()}",
        f"-DTRITON_CACHE_PATH={(work_dir / 'build/triton-cache').as_posix()}",
        "-DTRITON_PARALLEL_LINK_JOBS=2",
        "-DCMAKE_CXX_MODULE_STD=OFF",
        "-DCMAKE_CXX_SCAN_FOR_MODULES=OFF",
    ]
    run(ttn_cfg_cmd)
    run(["cmake", "--build", str(ttn_build), "-j", str(args.jobs), "--target", "ttn"])
    run(["cmake", "--install", str(ttn_build)])
    if not is_windows:
        libttn = install_dir / "lib/libttn.so"
        llvm_strip = xclang_bin / "llvm-strip"
        if libttn.exists() and llvm_strip.exists():
            run([str(llvm_strip), "--strip-unneeded", str(libttn)])


if __name__ == "__main__":
    main()
