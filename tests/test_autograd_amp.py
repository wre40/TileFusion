"""End-to-end test suite for TileIR Python Autograd + autocast(BF16) + AdamW + Multi-threading."""

import threading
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


def _numpy_mlp_train(x: np.ndarray, y: np.ndarray, init_params: list[tuple[str, np.ndarray]],
                     steps: int, lr: float, wd: float) -> tuple[list[float], dict[str, np.ndarray]]:
    params = {k: v.copy() for k, v in init_params}
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    b1, b2, eps = 0.9, 0.999, 1e-8
    losses = []

    for step in range(1, steps + 1):
        z1 = x @ params["fc1.weight"] + params["fc1.bias"]
        h1 = np.maximum(z1, 0.0)
        z2 = h1 @ params["fc2.weight"] + params["fc2.bias"]
        h2 = np.maximum(z2, 0.0)
        pred = h2 @ params["fc3.weight"] + params["fc3.bias"]

        diff = pred - y
        loss = float(np.mean(diff * diff))
        losses.append(loss)

        dpred = (2.0 / diff.size) * diff
        grads = {}
        grads["fc3.weight"] = h2.T @ dpred
        grads["fc3.bias"] = dpred.sum(axis=0)
        dh2 = dpred @ params["fc3.weight"].T
        dz2 = np.where(z2 > 0.0, dh2, 0.0)
        grads["fc2.weight"] = h1.T @ dz2
        grads["fc2.bias"] = dz2.sum(axis=0)
        dh1 = dz2 @ params["fc2.weight"].T
        dz1 = np.where(z1 > 0.0, dh1, 0.0)
        grads["fc1.weight"] = x.T @ dz1
        grads["fc1.bias"] = dz1.sum(axis=0)

        bc1 = 1.0 / (1.0 - b1 ** step)
        bc2 = 1.0 / (1.0 - b2 ** step)
        for k, g in grads.items():
            m[k] = b1 * m[k] + (1.0 - b1) * g
            v[k] = b2 * v[k] + (1.0 - b2) * (g * g)
            params[k] = params[k] * (1.0 - lr * wd) - lr * (m[k] * bc1) / (np.sqrt(v[k] * bc2) + eps)

    return losses, params


def _build_mlp_graph(batch: int, d_in: int, d_h1: int, d_h2: int, d_out: int,
                     use_amp: bool, lr: float = 2e-2, wd: float = 1e-2, seed: int = 123):
    rng = np.random.default_rng(seed)
    model = Sequential(
        Linear(d_in, d_h1, name="fc1", rng=rng),
        ReLU(),
        Linear(d_h1, d_h2, name="fc2", rng=rng),
        ReLU(),
        Linear(d_h2, d_out, name="fc3", rng=rng),
    )
    g = Graph()
    tape = Tape(g)
    x_t = g.input("x", [batch, d_in], dtype=DType.F32)
    y_t = g.input("y", [batch, d_out], dtype=DType.F32)
    loss_t = g.output("loss", [1], dtype=DType.F32)

    x_var = Var(x_t, tape, requires_grad=False)
    y_var = Var(y_t, tape, requires_grad=False)

    with autocast(DType.BF16, enabled=use_amp):
        pred = model(x_var)
        loss = mse_loss(pred, y_var, loss_t)

    loss.backward()
    opt = AdamW(model.parameters(), lr=lr, weight_decay=wd)
    opt.build_step(g)
    cg = g.compile()
    return model, opt, cg


def test_f32_autograd_vs_numpy_and_ref():
    B, Din, H1, H2, Dout = 16, 16, 32, 24, 8
    steps = 30
    lr, wd = 2e-2, 1e-2

    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((B, Din)).astype(np.float32)
    w_true = rng.standard_normal((Din, Dout)).astype(np.float32) * 0.5
    y_np = (np.tanh(x_np @ w_true) + 0.1).astype(np.float32)

    model, opt, cg = _build_mlp_graph(B, Din, H1, H2, Dout, use_amp=False, lr=lr, wd=wd)
    init_params = [(p.name, p.data.copy()) for p in model.parameters()]

    np_losses, np_params = _numpy_mlp_train(x_np, y_np, init_params, steps, lr, wd)

    rt_avx = cg.instantiate(Backend.CPU_UJIT)
    rt_ref = cg.instantiate(Backend.REF_INTERP)
    for rt in (rt_avx, rt_ref):
        model.load_into(rt)
        opt.init_states(rt)
        rt.input_view("x", 0)[:] = x_np
        rt.input_view("y", 0)[:] = y_np

    avx_losses, ref_losses = [], []
    for step in range(1, steps + 1):
        u = opt.step_uniforms(step)
        rt_avx.run(0, u)
        rt_ref.run(0, u)
        avx_losses.append(float(rt_avx.output_view("loss", 0)[0]))
        ref_losses.append(float(rt_ref.output_view("loss", 0)[0]))

    max_loss_err_np = max(abs(a - b) for a, b in zip(avx_losses, np_losses))
    max_loss_err_ref = max(abs(a - b) for a, b in zip(avx_losses, ref_losses))
    max_w_err_np = max(
        float(np.max(np.abs(rt_avx.export_state(p.name) - np_params[p.name])))
        for p in model.parameters()
    )

    assert avx_losses[-1] < avx_losses[0] * 0.25, f"Loss did not converge: {avx_losses[0]} -> {avx_losses[-1]}"
    assert max_loss_err_np < 1e-5, f"AVX2 vs NumPy loss err too high: {max_loss_err_np}"
    assert max_loss_err_ref < 1e-5, f"AVX2 vs RefInterp loss err too high: {max_loss_err_ref}"
    assert max_w_err_np < 2e-5, f"AVX2 vs NumPy weight err too high: {max_w_err_np}"
    print(
        f"[PASS] F32 Autograd 3-Layer MLP ({steps} steps) | loss {avx_losses[0]:.4f}->{avx_losses[-1]:.4f} | "
        f"vs NumPy err={max_loss_err_np:.2e} (W={max_w_err_np:.2e}) | vs Ref err={max_loss_err_ref:.2e} | "
        f"TempArena={cg.temp_arena_bytes} B"
    )
    return cg.temp_arena_bytes


def test_bf16_amp_autograd(f32_temp_bytes: int):
    B, Din, H1, H2, Dout = 16, 16, 32, 24, 8
    steps = 30
    lr, wd = 2e-2, 1e-2

    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((B, Din)).astype(np.float32)
    w_true = rng.standard_normal((Din, Dout)).astype(np.float32) * 0.5
    y_np = (np.tanh(x_np @ w_true) + 0.1).astype(np.float32)

    model, opt, cg = _build_mlp_graph(B, Din, H1, H2, Dout, use_amp=True, lr=lr, wd=wd)

    rt_avx = cg.instantiate(Backend.CPU_UJIT)
    rt_sse = cg.instantiate(Backend.CPU_UJIT_SSE2)
    rt_ref = cg.instantiate(Backend.REF_INTERP)
    for rt in (rt_avx, rt_sse, rt_ref):
        model.load_into(rt)
        opt.init_states(rt)
        rt.input_view("x", 0)[:] = x_np
        rt.input_view("y", 0)[:] = y_np

    avx_losses, sse_losses, ref_losses = [], [], []
    for step in range(1, steps + 1):
        u = opt.step_uniforms(step)
        rt_avx.run(0, u)
        rt_sse.run(0, u)
        rt_ref.run(0, u)
        avx_losses.append(float(rt_avx.output_view("loss", 0)[0]))
        sse_losses.append(float(rt_sse.output_view("loss", 0)[0]))
        ref_losses.append(float(rt_ref.output_view("loss", 0)[0]))

    err_avx_ref = max(abs(a - b) for a, b in zip(avx_losses, ref_losses))
    err_sse_ref = max(abs(a - b) for a, b in zip(sse_losses, ref_losses))
    assert avx_losses[-1] < avx_losses[0] * 0.25, f"BF16 loss did not converge: {avx_losses[0]} -> {avx_losses[-1]}"
    # FMA single-rounding (Ref/AVX2) vs mul+add double-rounding (SSE2) can flip 1 BF16 ULP at ties over 30 steps.
    assert err_avx_ref < 5e-4, f"BF16 AVX2 vs Ref err={err_avx_ref}"
    assert err_sse_ref < 5e-4, f"BF16 SSE2 vs Ref err={err_sse_ref}"
    assert cg.temp_arena_bytes < f32_temp_bytes, (
        f"Expected BF16 TempArena ({cg.temp_arena_bytes}) < F32 ({f32_temp_bytes})"
    )
    print(
        f"[PASS] BF16 AMP Autograd 3-Layer MLP ({steps} steps) | loss {avx_losses[0]:.4f}->{avx_losses[-1]:.4f} | "
        f"AVX2 vs Ref={err_avx_ref:.2e} | SSE2 vs Ref={err_sse_ref:.2e} | "
        f"TempArena={cg.temp_arena_bytes} B (vs F32 {f32_temp_bytes} B, -{100*(1 - cg.temp_arena_bytes/f32_temp_bytes):.1f}%)"
    )


def test_concurrent_runtimes():
    B, Din, H1, H2, Dout = 16, 16, 32, 24, 8
    model, opt, cg = _build_mlp_graph(B, Din, H1, H2, Dout, use_amp=True)
    rng = np.random.default_rng(99)
    x_np = rng.standard_normal((B, Din)).astype(np.float32)
    y_np = rng.standard_normal((B, Dout)).astype(np.float32)

    results = [None, None]

    def worker(idx: int):
        rt = cg.instantiate(Backend.CPU_UJIT)
        model.load_into(rt)
        opt.init_states(rt)
        rt.input_view("x", 0)[:] = x_np
        rt.input_view("y", 0)[:] = y_np
        for step in range(1, 11):
            rt.run(0, opt.step_uniforms(step))
        results[idx] = float(rt.output_view("loss", 0)[0])

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert results[0] == results[1], f"Concurrent run mismatch: {results}"
    print(
        f"[PASS] Concurrent Python Threading (FREE_THREADED={tileir._core.FREE_THREADED}, "
        f"LIMITED_API={hex(tileir._core.LIMITED_API)}) | loss={results[0]:.6f}"
    )


if __name__ == "__main__":
    f32_temp = test_f32_autograd_vs_numpy_and_ref()
    test_bf16_amp_autograd(f32_temp)
    test_concurrent_runtimes()
    print("ALL AUTOGRAD + AMP + NANOBIND TESTS PASSED!")
