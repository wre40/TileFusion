"""CPU Performance Benchmark: Register-Blocked AVX2/FMA GEMM + ThreadPool + MLP Training."""

import os
import time
import numpy as np

import tileir
from tileir import (
    AdamW,
    Backend,
    DType,
    Graph,
    Linear,
    ReLU,
    Sequential,
    Tape,
    Var,
    autocast,
    mse_loss,
)


def bench_gemm(m: int, n: int, k: int, dtype: int, iters: int = 30) -> tuple[float, float]:
    g = Graph()
    a = g.input("A", [m, k], dtype=DType.F32)
    b = g.input("B", [k, n], dtype=DType.F32)
    c_out = g.output("C", [m, n], dtype=DType.F32)

    a_c = g.cast(a, dtype) if dtype != DType.F32 else a
    b_c = g.cast(b, dtype) if dtype != DType.F32 else b
    c = g.matmul(a_c, b_c, name="gemm")
    if c.dtype != DType.F32:
        g.cast(c, DType.F32, out=c_out)
    else:
        g.cast(c, DType.F32, out=c_out)

    # For pure GEMM timing without extra cast overhead when F32:
    if dtype == DType.F32:
        g2 = Graph()
        a2 = g2.input("A", [m, k], dtype=DType.F32)
        b2 = g2.input("B", [k, n], dtype=DType.F32)
        c2 = g2.matmul(a2, b2, name="gemm")
        # Copy out via elem? Even better: compile raw Graph with matmul -> temp -> output
        # Wait: Graph matmul always creates a temp; let's measure pure GEMM via Kernel directly!
        cg = g.compile()
    else:
        cg = g.compile()

    rt = cg.instantiate(Backend.CPU_UJIT)
    rng = np.random.default_rng(0)
    a_np = rng.standard_normal((m, k)).astype(np.float32)
    b_np = rng.standard_normal((k, n)).astype(np.float32)
    rt.input_view("A", 0)[:] = a_np
    rt.input_view("B", 0)[:] = b_np

    for _ in range(3):
        rt.run(0)
    t0 = time.perf_counter()
    for _ in range(iters):
        rt.run(0)
    dt = (time.perf_counter() - t0) / iters
    gflops = (2.0 * m * n * k) / (dt * 1e9)
    return dt * 1e3, gflops


def bench_numpy_gemm(m: int, n: int, k: int, iters: int = 30) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    a = rng.standard_normal((m, k)).astype(np.float32)
    b = rng.standard_normal((k, n)).astype(np.float32)
    for _ in range(3):
        _ = a @ b
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = a @ b
    dt = (time.perf_counter() - t0) / iters
    gflops = (2.0 * m * n * k) / (dt * 1e9)
    return dt * 1e3, gflops


def bench_mlp_step(batch: int, dims: tuple[int, int, int, int], use_amp: bool, iters: int = 50):
    d_in, h1, h2, d_out = dims
    rng = np.random.default_rng(42)
    model = Sequential(
        Linear(d_in, h1, name="fc1", rng=rng),
        ReLU(),
        Linear(h1, h2, name="fc2", rng=rng),
        ReLU(),
        Linear(h2, d_out, name="fc3", rng=rng),
    )
    g = Graph()
    tape = Tape(g)
    x_v = Var(g.input("x", [batch, d_in]), tape)
    y_v = Var(g.input("y", [batch, d_out]), tape)
    loss_t = g.output("loss", [1])
    with autocast(DType.BF16, enabled=use_amp):
        loss = mse_loss(model(x_v), y_v, loss_t)
    loss.backward()
    opt = AdamW(model.parameters(), lr=1e-2)
    opt.build_step(g)
    cg = g.compile()
    rt = cg.instantiate(Backend.CPU_UJIT)
    model.load_into(rt)
    opt.init_states(rt)
    rt.input_view("x", 0)[:] = rng.standard_normal((batch, d_in)).astype(np.float32)
    rt.input_view("y", 0)[:] = rng.standard_normal((batch, d_out)).astype(np.float32)

    u = opt.step_uniforms(1)
    for _ in range(5):
        rt.run(0, u)
    t0 = time.perf_counter()
    for i in range(1, iters + 1):
        rt.run(0, opt.step_uniforms(i))
    dt = (time.perf_counter() - t0) / iters
    return dt * 1e3, batch / dt, cg.temp_arena_bytes


if __name__ == "__main__":
    nthr = os.environ.get("TILEIR_NUM_THREADS", "auto")
    print(f"=== TileIR CPU Benchmark (TILEIR_NUM_THREADS={nthr}, FREE_THREADED={tileir._core.FREE_THREADED}) ===")
    for sz in (128, 256, 512):
        iters = 40 if sz <= 256 else 10
        ms_f32, gf_f32 = bench_gemm(sz, sz, sz, DType.F32, iters=iters)
        ms_bf16, gf_bf16 = bench_gemm(sz, sz, sz, DType.BF16, iters=iters)
        ms_np, gf_np = bench_numpy_gemm(sz, sz, sz, iters=iters)
        print(
            f"  GEMM {sz}x{sz}x{sz} | TileIR F32: {ms_f32:6.2f} ms ({gf_f32:5.1f} GFLOPS) | "
            f"TileIR BF16: {ms_bf16:6.2f} ms ({gf_bf16:5.1f} GFLOPS) | "
            f"NumPy(OpenBLAS): {ms_np:6.2f} ms ({gf_np:5.1f} GFLOPS)"
        )

    B, dims = 64, (128, 256, 128, 32)
    ms_f32, sps_f32, mem_f32 = bench_mlp_step(B, dims, use_amp=False, iters=50)
    ms_bf16, sps_bf16, mem_bf16 = bench_mlp_step(B, dims, use_amp=True, iters=50)
    print(
        f"  MLP Train (B={B}, 128->256->128->32, Fwd+Bwd+AdamW):\n"
        f"    F32      : {ms_f32:6.2f} ms/step ({sps_f32:8.0f} samples/s) | TempArena={mem_f32:,} B\n"
        f"    BF16 AMP : {ms_bf16:6.2f} ms/step ({sps_bf16:8.0f} samples/s) | TempArena={mem_bf16:,} B "
        f"(-{100*(1 - mem_bf16/mem_f32):.1f}%)"
    )
