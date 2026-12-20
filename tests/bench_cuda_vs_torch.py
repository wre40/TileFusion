"""Benchmark TileIR CUDA PTX backend against cuBLAS (and PyTorch CUDA if installed)."""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
BENCH_EXE = ROOT / "build" / "x86_64-w64-mingw32" / "bench_cuda_ptx.exe"


def run_tileir_vs_cublas() -> int:
    if not BENCH_EXE.exists():
        print(f"Missing {BENCH_EXE}; build with scripts/build.py first.", file=sys.stderr)
        return 1
    proc = subprocess.run([str(BENCH_EXE)], cwd=str(ROOT), check=False)
    return proc.returncode


def run_torch_baseline() -> None:
    if importlib.util.find_spec("torch") is None:
        print("\n[INFO] PyTorch is not installed in this environment; cuBLAS 13.x baseline reported above.")
        return
    import torch  # type: ignore

    if not torch.cuda.is_available():
        print("\n[INFO] PyTorch CUDA unavailable.")
        return
    print(f"\n=== PyTorch {torch.__version__} CUDA Reference ===")
    for name, m, n, k, dtype in [
        ("BF16_1024", 1024, 1024, 1024, torch.bfloat16),
        ("BF16_2048", 2048, 2048, 2048, torch.bfloat16),
        ("BF16_4096", 4096, 4096, 4096, torch.bfloat16),
        ("BF16_4096x11008x4096", 4096, 11008, 4096, torch.bfloat16),
        ("TF32_1024", 1024, 1024, 1024, torch.float32),
        ("TF32_2048", 2048, 2048, 2048, torch.float32),
        ("TF32_4096", 4096, 4096, 4096, torch.float32),
    ]:
        torch.backends.cuda.matmul.allow_tf32 = dtype is torch.float32
        a = torch.randn(m, k, device="cuda", dtype=dtype)
        b = torch.randn(k, n, device="cuda", dtype=dtype)
        for _ in range(5):
            _ = a @ b
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        iters = 20 if m <= 2048 else 5
        ev0.record()
        for _ in range(iters):
            _ = a @ b
        ev1.record()
        torch.cuda.synchronize()
        ms = ev0.elapsed_time(ev1) / iters
        tflops = (2.0 * m * n * k) / (ms * 1e9)
        print(f"  {name:<24s} {ms:8.3f} ms  {tflops:8.2f} TFLOPS")


if __name__ == "__main__":
    rc = run_tileir_vs_cublas()
    run_torch_baseline()
    sys.exit(rc)
