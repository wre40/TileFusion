"""Lightweight PEP 517 build backend for TileIR (xclang + nanobind -> abi3 / abi3t wheels)."""

from __future__ import annotations

import base64
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = ROOT / "python" / "tileir"
BINDING_SRCS = [
    ROOT / "python" / "bindings" / "tileir_ext.cpp",
    ROOT / "python" / "bindings" / "bind_ir.cpp",
    ROOT / "python" / "bindings" / "bind_graph.cpp",
    ROOT / "python" / "bindings" / "bind_autograd.cpp",
]
VERSION = "0.2.0"


def _is_free_threaded() -> bool:
    return bool(sysconfig.get_config_var("Py_GIL_DISABLED"))


def _abi_info() -> tuple[str, str, list[str], bool]:
    """Return (ext_suffix, wheel_py_abi_tag, compile_defs, is_split_abi3t)."""
    ext = ".pyd" if sys.platform == "win32" else ".so"
    if _is_free_threaded():
        if sys.version_info < (3, 15):
            raise RuntimeError("abi3t requires free-threaded Python 3.15+")
        return (
            f".abi3t{ext}",
            "cp315-abi3t",
            [
                "-DPy_GIL_DISABLED=1",
                "-DPy_LIMITED_API=0x030F0000",
                "-DNB_FREE_THREADED",
                "-DNB_BACKEND_MODULE=nanobind_backend",
                "-DNB_BACKEND_PYPI=nanobind-backend",
            ],
            True,
        )
    return f".abi3{ext}", "cp312-abi3", ["-DPy_LIMITED_API=0x030C0000"], False


def _platform_tag() -> str:
    sys_name = sys.platform
    machine = platform.machine().lower()
    if machine in ("amd64", "x86_64"):
        arch = "x86_64"
    elif machine in ("arm64", "aarch64"):
        arch = "aarch64"
    else:
        arch = machine
    if sys_name.startswith("linux"):
        return f"linux_{arch}"
    if sys_name == "darwin":
        return f"macosx_13_0_{'arm64' if arch == 'aarch64' else arch}"
    if sys_name == "win32":
        return "win_amd64" if arch == "x86_64" else f"win_{arch}"
    return f"{sys_name}_{arch}"


def _find_xclang() -> Path:
    exe = "clang++.exe" if sys.platform == "win32" else "clang++"
    candidates = [
        ROOT / ".pixi" / "envs" / "default" / "opt" / "xclang" / "bin" / exe,
        ROOT / ".pixi" / "envs" / "default" / "Library" / "opt" / "xclang" / "bin" / exe,
    ]
    for c in candidates:
        if c.exists():
            return c
    if env := os.environ.get("CXX"):
        return Path(env)
    found = shutil.which(exe)
    if found:
        return Path(found)
    raise RuntimeError("xclang (clang++) not found. Run `pixi install` first.")


def _find_libstdcxx_compiler() -> Path:
    """nanobind split mode on Linux ELF requires libstdc++ to match PyPI nanobind-backend."""
    for name in ("g++", "clang++"):
        if found := shutil.which(name):
            return Path(found)
    return _find_xclang()


def _host_triple() -> str:
    machine = platform.machine().lower()
    arch = "x86_64" if machine in ("amd64", "x86_64") else ("aarch64" if machine in ("arm64", "aarch64") else machine)
    if sys.platform.startswith("linux"):
        return f"{arch}-unknown-linux-gnu"
    if sys.platform == "darwin":
        return f"{arch}-apple-darwin"
    if sys.platform == "win32":
        return f"{arch}-w64-mingw32"
    return f"{arch}-unknown-{sys.platform}"


def _ensure_core_libs() -> tuple[Path, Path, Path]:
    triple = _host_triple()
    bdir = ROOT / "build" / triple
    lib_tileir_a = bdir / "libtileir.a"
    lib_asmjit_a = bdir / "libasmjit.a"
    shlib_name = "tileir.dll" if sys.platform == "win32" else ("libtileir.dylib" if sys.platform == "darwin" else "libtileir.so")
    lib_tileir_so = bdir / shlib_name
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build.py"), "--skip-tests"], cwd=ROOT, check=True)
    if not lib_tileir_a.exists():
        raise RuntimeError(f"Expected static library not found: {lib_tileir_a}")
    return lib_tileir_a, lib_asmjit_a, lib_tileir_so


def build_extension(out_dir: Path) -> list[Path]:
    """Build _core.abi3[t].so and return all binary files to bundle in tileir/."""
    import nanobind

    lib_tileir_a, lib_asmjit_a, lib_tileir_so = _ensure_core_libs()
    ext_suffix, py_abi, abi_defs, is_split = _abi_info()

    nb_inc = Path(nanobind.include_dir())
    nb_root = nb_inc.parent
    nb_src = nb_root / "src" / "nb_combined.cpp"
    robin_inc = nb_root / "ext" / "robin_map" / "include"
    py_inc = Path(sysconfig.get_path("include"))

    build_dir = ROOT / "build" / f"pyext-{py_abi}"
    build_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_so = out_dir / f"_core{ext_suffix}"

    if is_split and sys.platform.startswith("linux"):
        # nanobind 3.1+ split mode (abi3t) uses libstdc++ to match PyPI nanobind-backend,
        # and talks to xclang-built libtileir.so purely across the C ABI boundary.
        cxx = _find_libstdcxx_compiler()
        ext_objs = []
        for src in BINDING_SRCS:
            obj = build_dir / f"{src.stem}.o"
            subprocess.run(
                [
                    str(cxx),
                    "-std=c++20",
                    "-O2",
                    "-fPIC",
                    "-fvisibility=hidden",
                    "-ffunction-sections",
                    "-fdata-sections",
                    f"-I{py_inc}",
                    f"-I{nb_inc}",
                    f"-I{ROOT / 'c_api'}",
                    *abi_defs,
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-c",
                    str(src),
                    "-o",
                    str(obj),
                ],
                check=True,
            )
            ext_objs.append(str(obj))
        bundled_so = out_dir / lib_tileir_so.name
        shutil.copy2(lib_tileir_so, bundled_so)
        subprocess.run(
            [
                str(cxx),
                "-shared",
                *ext_objs,
                f"-L{out_dir}",
                "-ltileir",
                "-Wl,-rpath,$ORIGIN",
                "-Wl,--gc-sections",
                "-o",
                str(out_so),
            ],
            check=True,
        )
        return [out_so, bundled_so]

    # Classic abi3 (cp312-abi3): single self-contained extension linked statically with xclang
    cxx = _find_xclang()
    common_flags = [
        str(cxx),
        "-std=c++20",
        "-O2",
        "-fPIC",
        "-fvisibility=hidden",
        "-ffunction-sections",
        "-fdata-sections",
        f"-I{py_inc}",
        f"-I{nb_inc}",
        f"-I{robin_inc}",
        f"-I{ROOT / 'c_api'}",
        *abi_defs,
    ]
    nb_obj = build_dir / "nb_combined.o"
    if not nb_obj.exists() or nb_src.stat().st_mtime > nb_obj.stat().st_mtime:
        subprocess.run([*common_flags, "-include", "stdio.h", "-c", str(nb_src), "-o", str(nb_obj)], check=True)

    ext_objs = []
    for src in BINDING_SRCS:
        obj = build_dir / f"{src.stem}.o"
        subprocess.run(
            [*common_flags, "-include", "stdio.h", "-Wall", "-Wextra", "-Werror", "-c", str(src), "-o", str(obj)],
            check=True,
        )
        ext_objs.append(str(obj))

    obj_dir = lib_tileir_a.parent / "obj"
    c_api_objs = [str(obj_dir / n) for n in (
        "tileir.c_api.internal.o", "c_api_graph.o", "c_api_ir.o", "c_api_autograd.o"
    )]
    link_cmd = [str(cxx), "-shared", *ext_objs, str(nb_obj), *c_api_objs, str(lib_tileir_a)]
    if lib_asmjit_a.exists():
        link_cmd.append(str(lib_asmjit_a))
    if sys.platform == "darwin":
        link_cmd += ["-Wl,-undefined,dynamic_lookup"]
    elif sys.platform.startswith("linux"):
        link_cmd += ["-Wl,--gc-sections", "-lpthread", "-ldl", "-lm"]
    link_cmd += ["-o", str(out_so)]
    subprocess.run(link_cmd, check=True)
    return [out_so]


def _write_wheel(wheel_dir: Path, editable: bool = False) -> str:
    _, py_abi, _, is_split = _abi_info()
    plat = _platform_tag()
    tag = f"{py_abi}-{plat}"
    whl_name = f"tileir-{VERSION}-{tag}.whl"
    whl_path = wheel_dir / whl_name

    stage = ROOT / "build" / f"wheel-stage-{py_abi}"
    if stage.exists():
        shutil.rmtree(stage)
    binaries = build_extension(PKG_DIR if editable else (stage / "tileir"))

    dist_info = f"tileir-{VERSION}.dist-info"
    extra_deps = "Requires-Dist: nanobind-backend\n" if is_split else ""
    metadata = (
        f"Metadata-Version: 2.1\n"
        f"Name: tileir\n"
        f"Version: {VERSION}\n"
        f"Summary: Layered C++23 Module TileIR Compiler & Autograd/AMP Runtime\n"
        f"Requires-Python: >=3.12\n"
        f"Requires-Dist: numpy>=1.26\n"
        f"{extra_deps}"
    ).encode()
    wheel_meta = (
        f"Wheel-Version: 1.0\n"
        f"Generator: tileir-build-backend\n"
        f"Root-Is-Purelib: false\n"
        f"Tag: {tag}\n"
    ).encode()

    records: list[str] = []

    def add_bytes(zf: zipfile.ZipFile, arcname: str, data: bytes) -> None:
        zf.writestr(arcname, data)
        h = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        records.append(f"{arcname},sha256={h},{len(data)}")

    with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if editable:
            pth = (str(ROOT / "python") + "\n").encode()
            add_bytes(zf, "tileir.pth", pth)
        else:
            for py_file in sorted(PKG_DIR.glob("*.py")):
                add_bytes(zf, f"tileir/{py_file.name}", py_file.read_bytes())
            for bin_path in binaries:
                add_bytes(zf, f"tileir/{bin_path.name}", bin_path.read_bytes())
        add_bytes(zf, f"{dist_info}/METADATA", metadata)
        add_bytes(zf, f"{dist_info}/WHEEL", wheel_meta)
        records.append(f"{dist_info}/RECORD,,")
        zf.writestr(f"{dist_info}/RECORD", ("\n".join(records) + "\n").encode())

    return whl_name


def build_wheel(wheel_directory: str, config_settings=None, metadata_directory=None) -> str:
    return _write_wheel(Path(wheel_directory), editable=False)


def build_editable(wheel_directory: str, config_settings=None, metadata_directory=None) -> str:
    return _write_wheel(Path(wheel_directory), editable=True)


def get_requires_for_build_wheel(config_settings=None) -> list[str]:
    return ["nanobind>=3.0"]


def get_requires_for_build_editable(config_settings=None) -> list[str]:
    return ["nanobind>=3.0"]
