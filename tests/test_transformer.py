"""End-to-end Transformer op verification & 2-layer Mini-GPT F32/BF16-AMP training tests."""

import math
import time
import numpy as np
import tileir as tir


def _np_rmsnorm_fwd_bwd(x: np.ndarray, w: np.ndarray, dy: np.ndarray, eps: float = 1e-5):
    x64 = x.astype(np.float64)
    w64 = w.astype(np.float64)
    dy64 = dy.astype(np.float64)
    ms = np.mean(x64 * x64, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(ms + eps)
    y = x64 * inv_rms * w64
    dw = np.sum(dy64 * x64 * inv_rms, axis=tuple(range(x.ndim - 1)))
    gw = dy64 * w64
    dot = np.sum(gw * x64, axis=-1, keepdims=True)
    dx = inv_rms * (gw - x64 * (dot * (inv_rms * inv_rms) / x.shape[-1]))
    return y.astype(np.float32), dx.astype(np.float32), dw.astype(np.float32)


def _np_causal_softmax_fwd_bwd(scores: np.ndarray, dy: np.ndarray, scale: float):
    s = scores.astype(np.float64) * scale
    t = s.shape[-1]
    mask = np.triu(np.ones((t, t), dtype=bool), k=1)
    s = np.where(mask, -1e9, s)
    s = s - np.max(s, axis=-1, keepdims=True)
    ex = np.exp(s)
    p = ex / np.sum(ex, axis=-1, keepdims=True)
    dot = np.sum(dy.astype(np.float64) * p, axis=-1, keepdims=True)
    ds = p * (dy.astype(np.float64) - dot) * scale
    return p.astype(np.float32), ds.astype(np.float32)


def _np_ce_fwd_bwd(logits: np.ndarray, targets: np.ndarray):
    n, v = logits.shape
    l64 = logits.astype(np.float64)
    l64 = l64 - np.max(l64, axis=-1, keepdims=True)
    ex = np.exp(l64)
    p = ex / np.sum(ex, axis=-1, keepdims=True)
    loss = -np.mean(np.log(p[np.arange(n), targets]))
    dl = p.copy()
    dl[np.arange(n), targets] -= 1.0
    dl /= n
    return float(loss), dl.astype(np.float32)


def test_log_f32_all_backends():
    xs = np.array([1e-5, 0.1, 0.5, 0.70710678, 1.0, 1.5, 2.7182818, 10.0, 1234.5, 1e5],
                  dtype=np.float32)
    ref = np.log(xs)
    k = tir.Kernel("test_log")
    px = k.param("x", [len(xs)], tir.DType.F32, is_write=False)
    py = k.param("y", [len(xs)], tir.DType.F32, is_write=True)
    with k.map([len(xs)]):
        k.store(py, k.log_f32(k.load(px)))

    outs = {}
    for bk, nm in [(tir.Backend.REF_INTERP, "Ref"),
                   (tir.Backend.CPU_UJIT, "AVX2"),
                   (tir.Backend.CPU_UJIT_SSE2, "SSE2")]:
        ck = k.compile(bk)
        y = np.zeros_like(xs)
        ck.run([xs, y])
        err = float(np.max(np.abs(y - ref) / np.maximum(np.abs(ref), 1.0)))
        assert err < 2e-6, f"log_f32 {nm} err={err}"
        outs[nm] = y
    assert np.allclose(outs["Ref"], outs["AVX2"], atol=1e-6)
    assert np.allclose(outs["Ref"], outs["SSE2"], atol=1e-6)
    print("[PASS] log_f32 (Ref == AVX2 == SSE2, max rel err < 2e-6)")


def test_embedding_fwd_bwd():
    rng = np.random.default_rng(1)
    v, d, b, t = 16, 12, 2, 6
    table_np = rng.standard_normal((v, d)).astype(np.float32)
    # Include repeated token IDs to verify AtomicAdd accumulation
    idx_np = np.array([[0, 3, 3, 7, 0, 15], [3, 1, 7, 7, 2, 0]], dtype=np.int32)
    dy_np = rng.standard_normal((b, t, d)).astype(np.float32)

    g = tir.Graph()
    tape = tir.Tape(g)
    tbl_t = g.state("tbl", (v, d))
    idx_t = g.input("idx", (b, t), dtype=tir.DType.I32)
    dy_t = g.input("dy", (b, t, d))
    tbl_v = tir.Var(tbl_t, tape, requires_grad=True)
    out_v = tir.autograd.embedding(tbl_v, tir.Var(idx_t, tape))
    out_v.backward(dy_t)
    # Copy outputs
    y_out = g.output("y", (b, t, d))
    dt_out = g.output("dt", (v, d))
    g.cast(out_v.tensor, tir.DType.F32, out=y_out)
    g.cast(tbl_v.grad, tir.DType.F32, out=dt_out)

    cg = g.compile()
    y_ref = table_np[idx_np]
    dt_ref = np.zeros_like(table_np)
    np.add.at(dt_ref, idx_np, dy_np)

    for bk in (tir.Backend.REF_INTERP, tir.Backend.CPU_UJIT, tir.Backend.CPU_UJIT_SSE2):
        rt = cg.instantiate(bk)
        rt.import_state("tbl", table_np)
        rt.input_view("idx")[:] = idx_np
        rt.input_view("dy")[:] = dy_np
        rt.run()
        assert np.allclose(rt.output_view("y"), y_ref, atol=1e-6)
        assert np.allclose(rt.output_view("dt"), dt_ref, atol=1e-5)
    print("[PASS] Embedding fwd + AtomicAdd bwd (Ref == AVX2 == SSE2 vs NumPy)")


def test_rmsnorm_silu_softmax_ce():
    rng = np.random.default_rng(7)

    # 1. RMSNorm
    x_np = rng.standard_normal((2, 5, 16)).astype(np.float32)
    w_np = rng.standard_normal((16,)).astype(np.float32)
    dy_np = rng.standard_normal((2, 5, 16)).astype(np.float32)
    y_ref, dx_ref, dw_ref = _np_rmsnorm_fwd_bwd(x_np, w_np, dy_np)

    g = tir.Graph()
    tape = tir.Tape(g)
    xv = tir.Var(g.input("x", x_np.shape), tape, requires_grad=True)
    wv = tir.Var(g.state("w", w_np.shape), tape, requires_grad=True)
    dy_t = g.input("dy", dy_np.shape)
    yv = tir.autograd.rmsnorm(xv, wv)
    yv.backward(dy_t)
    g.cast(yv.tensor, tir.DType.F32, out=g.output("y", x_np.shape))
    g.cast(xv.grad, tir.DType.F32, out=g.output("dx", x_np.shape))
    g.cast(wv.grad, tir.DType.F32, out=g.output("dw", w_np.shape))
    cg = g.compile()
    for bk in (tir.Backend.REF_INTERP, tir.Backend.CPU_UJIT):
        rt = cg.instantiate(bk)
        rt.import_state("w", w_np)
        rt.input_view("x")[:] = x_np
        rt.input_view("dy")[:] = dy_np
        rt.run()
        assert np.allclose(rt.output_view("y"), y_ref, atol=1e-5)
        assert np.allclose(rt.output_view("dx"), dx_ref, atol=1e-5)
        assert np.allclose(rt.output_view("dw"), dw_ref, atol=1e-5)

    # 2. SiLU
    s_np = rng.standard_normal((4, 16)).astype(np.float32)
    ds_np = rng.standard_normal((4, 16)).astype(np.float32)
    sig = 1.0 / (1.0 + np.exp(-s_np))
    silu_ref = s_np * sig
    dsilu_ref = ds_np * sig * (1.0 + s_np * (1.0 - sig))

    g = tir.Graph()
    tape = tir.Tape(g)
    sv = tir.Var(g.input("s", s_np.shape), tape, requires_grad=True)
    ov = tir.autograd.silu(sv)
    ov.backward(g.input("ds", ds_np.shape))
    g.cast(ov.tensor, tir.DType.F32, out=g.output("o", s_np.shape))
    g.cast(sv.grad, tir.DType.F32, out=g.output("gx", s_np.shape))
    rt = g.compile().instantiate(tir.Backend.CPU_UJIT)
    rt.input_view("s")[:] = s_np
    rt.input_view("ds")[:] = ds_np
    rt.run()
    assert np.allclose(rt.output_view("o"), silu_ref, atol=1e-5)
    assert np.allclose(rt.output_view("gx"), dsilu_ref, atol=1e-5)

    # 3. Causal Softmax + 4D BatchedMatMul + Transpose
    sc_np = rng.standard_normal((2, 3, 8, 8)).astype(np.float32)
    dsc_np = rng.standard_normal((2, 3, 8, 8)).astype(np.float32)
    scale = 1.0 / math.sqrt(8)
    p_ref, gsc_ref = _np_causal_softmax_fwd_bwd(sc_np, dsc_np, scale)

    g = tir.Graph()
    tape = tir.Tape(g)
    scv = tir.Var(g.input("sc", sc_np.shape), tape, requires_grad=True)
    pv = tir.autograd.causal_softmax(scv, scale_factor=scale)
    pv.backward(g.input("dsc", dsc_np.shape))
    g.cast(pv.tensor, tir.DType.F32, out=g.output("p", sc_np.shape))
    g.cast(scv.grad, tir.DType.F32, out=g.output("gsc", sc_np.shape))
    rt = g.compile().instantiate(tir.Backend.CPU_UJIT)
    rt.input_view("sc")[:] = sc_np
    rt.input_view("dsc")[:] = dsc_np
    rt.run()
    assert np.allclose(rt.output_view("p"), p_ref, atol=1e-5)
    assert np.allclose(rt.output_view("gsc"), gsc_ref, atol=1e-5)
    # Verify strict causal upper triangle == 0
    upper = np.triu(np.ones((8, 8), dtype=bool), k=1)
    assert float(np.max(np.abs(rt.output_view("p")[..., upper]))) < 1e-7

    # 4. Cross-Entropy Loss + Grad
    logits_np = rng.standard_normal((12, 20)).astype(np.float32)
    tgt_np = rng.integers(0, 20, size=(12,), dtype=np.int32)
    loss_ref, dl_ref = _np_ce_fwd_bwd(logits_np, tgt_np)

    g = tir.Graph()
    tape = tir.Tape(g)
    lv = tir.Var(g.input("logits", logits_np.shape), tape, requires_grad=True)
    tv = tir.Var(g.input("targets", tgt_np.shape, dtype=tir.DType.I32), tape)
    loss_out = g.output("loss", (1,))
    ce = tir.autograd.cross_entropy_loss(lv, tv, loss_out)
    ce.backward()
    g.cast(lv.grad, tir.DType.F32, out=g.output("dl", logits_np.shape))
    for bk in (tir.Backend.REF_INTERP, tir.Backend.CPU_UJIT):
        rt = g.compile().instantiate(bk)
        rt.input_view("logits")[:] = logits_np
        rt.input_view("targets")[:] = tgt_np
        rt.run()
        assert abs(float(rt.output_view("loss")[0]) - loss_ref) < 1e-5
        assert np.allclose(rt.output_view("dl"), dl_ref, atol=1e-5)

    print("[PASS] RMSNorm + SiLU + CausalSoftmax + CrossEntropy fwd/bwd vs NumPy (<1e-5)")


def test_minigpt_training():
    b, t, v = 4, 16, 32
    dim, n_layers, n_heads, hidden_dim = 64, 2, 4, 128

    # Repeating structured token sequences (predict next token mod V)
    rng_data = np.random.default_rng(123)
    starts = rng_data.integers(0, v, size=(b, 1), dtype=np.int32)
    seq = (starts + np.arange(t + 1, dtype=np.int32)[None, :]) % v
    x_tokens = np.ascontiguousarray(seq[:, :-1], dtype=np.int32)
    y_targets = np.ascontiguousarray(seq[:, 1:], dtype=np.int32)

    def build_and_compile(use_bf16: bool):
        model = tir.MiniGPT(v, t, dim, n_layers, n_heads, hidden_dim,
                            rng=np.random.default_rng(42))
        g = tir.Graph()
        tape = tir.Tape(g)
        inp = tir.Var(g.input("tokens", (b, t), dtype=tir.DType.I32), tape)
        tgt = tir.Var(g.input("targets", (b, t), dtype=tir.DType.I32), tape)
        loss_out = g.output("loss", (1,), dtype=tir.DType.F32)

        with tir.autocast(tir.DType.BF16, enabled=use_bf16):
            logits = model(inp)
            loss = tir.autograd.cross_entropy_loss(logits, tgt, loss_out)
            loss.backward()

        opt = tir.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-2)
        opt.build_step(g)
        cg = g.compile()
        return model, opt, cg

    # F32 Mini-GPT
    model_f32, opt_f32, cg_f32 = build_and_compile(use_bf16=False)
    n_params = sum(int(np.prod(p.shape)) for p in model_f32.parameters())

    # Cross-backend Step-1 check (AVX2 vs SSE2 vs RefInterp)
    step1_losses = {}
    for bk, nm in [(tir.Backend.REF_INTERP, "Ref"),
                   (tir.Backend.CPU_UJIT, "AVX2"),
                   (tir.Backend.CPU_UJIT_SSE2, "SSE2")]:
        rt = cg_f32.instantiate(bk)
        model_f32.load_into(rt)
        opt_f32.init_states(rt)
        rt.input_view("tokens")[:] = x_tokens
        rt.input_view("targets")[:] = y_targets
        rt.run(uniforms=opt_f32.step_uniforms(1))
        step1_losses[nm] = float(rt.output_view("loss")[0])
    assert abs(step1_losses["Ref"] - step1_losses["AVX2"]) < 1e-4, step1_losses
    assert abs(step1_losses["Ref"] - step1_losses["SSE2"]) < 1e-4, step1_losses

    # Train 25 steps in F32
    rt_f32 = cg_f32.instantiate(tir.Backend.CPU_UJIT)
    model_f32.load_into(rt_f32)
    opt_f32.init_states(rt_f32)
    rt_f32.input_view("tokens")[:] = x_tokens
    rt_f32.input_view("targets")[:] = y_targets
    losses_f32 = []
    t0 = time.perf_counter()
    for step in range(1, 26):
        rt_f32.run(uniforms=opt_f32.step_uniforms(step))
        losses_f32.append(float(rt_f32.output_view("loss")[0]))
    f32_ms = (time.perf_counter() - t0) * 1000.0 / 25.0
    assert losses_f32[-1] < losses_f32[0] * 0.2, f"F32 did not converge: {losses_f32[0]} -> {losses_f32[-1]}"

    # BF16 AMP Mini-GPT
    model_bf16, opt_bf16, cg_bf16 = build_and_compile(use_bf16=True)
    assert cg_bf16.temp_arena_bytes < cg_f32.temp_arena_bytes, (
        f"Expected BF16 TempArena < F32: {cg_bf16.temp_arena_bytes} vs {cg_f32.temp_arena_bytes}"
    )

    # BF16 cross-backend Step-1 check (AVX2 vs RefInterp)
    bf16_step1 = {}
    for bk, nm in [(tir.Backend.REF_INTERP, "Ref"), (tir.Backend.CPU_UJIT, "AVX2")]:
        rt = cg_bf16.instantiate(bk)
        model_bf16.load_into(rt)
        opt_bf16.init_states(rt)
        rt.input_view("tokens")[:] = x_tokens
        rt.input_view("targets")[:] = y_targets
        rt.run(uniforms=opt_bf16.step_uniforms(1))
        bf16_step1[nm] = float(rt.output_view("loss")[0])
    assert abs(bf16_step1["Ref"] - bf16_step1["AVX2"]) < 1e-4, bf16_step1

    rt_bf16 = cg_bf16.instantiate(tir.Backend.CPU_UJIT)
    model_bf16.load_into(rt_bf16)
    opt_bf16.init_states(rt_bf16)
    rt_bf16.input_view("tokens")[:] = x_tokens
    rt_bf16.input_view("targets")[:] = y_targets
    losses_bf16 = []
    t0 = time.perf_counter()
    for step in range(1, 26):
        rt_bf16.run(uniforms=opt_bf16.step_uniforms(step))
        losses_bf16.append(float(rt_bf16.output_view("loss")[0]))
    bf16_ms = (time.perf_counter() - t0) * 1000.0 / 25.0
    assert losses_bf16[-1] < losses_bf16[0] * 0.2, f"BF16 did not converge: {losses_bf16[0]} -> {losses_bf16[-1]}"

    print(
        f"[PASS] 2-Layer Mini-GPT ({n_params:,} params, B={b}, T={t}, D={dim}, H={n_heads})\n"
        f"       F32      : loss {losses_f32[0]:.4f} -> {losses_f32[-1]:.4f} | "
        f"{f32_ms:.2f} ms/step ({b*t*1000/f32_ms:.0f} tok/s) | TempArena={cg_f32.temp_arena_bytes:,} B | "
        f"Ref/AVX2/SSE2={step1_losses['Ref']:.5f}/{step1_losses['AVX2']:.5f}/{step1_losses['SSE2']:.5f}\n"
        f"       BF16-AMP : loss {losses_bf16[0]:.4f} -> {losses_bf16[-1]:.4f} | "
        f"{bf16_ms:.2f} ms/step ({b*t*1000/bf16_ms:.0f} tok/s) | TempArena={cg_bf16.temp_arena_bytes:,} B "
        f"({100*(1 - cg_bf16.temp_arena_bytes/cg_f32.temp_arena_bytes):.1f}% smaller) | "
        f"Ref/AVX2={bf16_step1['Ref']:.5f}/{bf16_step1['AVX2']:.5f}"
    )


if __name__ == "__main__":
    test_log_f32_all_backends()
    test_embedding_fwd_bwd()
    test_rmsnorm_silu_softmax_ce()
    test_minigpt_training()
