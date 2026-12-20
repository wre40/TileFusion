"""Stress tests for orthogonal RoPE, dynamic symbolic dims (T_cur & pos_offset),
zero-copy Slice/Reshape views, and 2-layer Llama-style RoPE Mini-GPT training."""

import time
import numpy as np
import tileir as tir


def _np_rope_tables(max_seq: int, head_dim: int, theta: float = 10000.0):
    half = head_dim // 2
    j = np.arange(half, dtype=np.float64)
    inv_freq = theta ** (-2.0 * j / head_dim)
    t = np.arange(max_seq, dtype=np.float64)[:, None]
    angles = t * inv_freq[None, :]
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def _np_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray, pos_offset: int = 0,
             inverse: bool = False) -> np.ndarray:
    t = x.shape[2]
    half = x.shape[3] // 2
    c = cos[pos_offset:pos_offset + t][None, None, :, :]
    s = sin[pos_offset:pos_offset + t][None, None, :, :]
    x0, x1 = x[..., :half], x[..., half:]
    if not inverse:
        y0 = x0 * c - x1 * s
        y1 = x0 * s + x1 * c
    else:
        y0 = x0 * c + x1 * s
        y1 = x1 * c - x0 * s
    return np.concatenate([y0, y1], axis=-1).astype(np.float32)


def test_sin_cos_all_backends():
    xs = np.linspace(-100.0, 100.0, 257, dtype=np.float32)
    ref_s, ref_c = np.sin(xs), np.cos(xs)

    for fn_name, ref in [("sin", ref_s), ("cos", ref_c)]:
        k = tir.Kernel(f"test_{fn_name}")
        px = k.param("x", [len(xs)], tir.DType.F32, is_write=False)
        py = k.param("y", [len(xs)], tir.DType.F32, is_write=True)
        with k.map([len(xs)]):
            v = k.sin_f32(k.load(px)) if fn_name == "sin" else k.cos_f32(k.load(px))
            k.store(py, v)
        outs = {}
        for bk, nm in [(tir.Backend.REF_INTERP, "Ref"),
                       (tir.Backend.CPU_UJIT, "AVX2"),
                       (tir.Backend.CPU_UJIT_SSE2, "SSE2")]:
            y = np.zeros_like(xs)
            k.compile(bk).run([xs, y])
            err = float(np.max(np.abs(y - ref)))
            assert err < 2e-5, f"{fn_name}_f32 {nm} err={err}"
            outs[nm] = y
        assert np.allclose(outs["Ref"], outs["AVX2"], atol=1e-5)
        assert np.allclose(outs["Ref"], outs["SSE2"], atol=1e-5)
    print("[PASS] sin_f32 & cos_f32 (Ref == AVX2 == SSE2, max err < 2e-5 over [-100, 100])")


def test_zero_copy_slice_and_rope_table():
    max_seq, hd = 32, 16
    half = hd // 2
    g = tir.Graph()
    cos_v, sin_v = tir.nn.rope_sincos_table(g, max_seq, hd)
    # Chain another zero-copy slice: rows [5..12) of sin_v
    sin_sub = g.slice(sin_v, 0, 5, 7, name="sin_sub")
    out_cos = g.output("cos", (max_seq, half))
    out_sin = g.output("sin", (max_seq, half))
    out_sub = g.output("sin_sub", (7, half))
    g.cast(cos_v, tir.DType.F32, out=out_cos)
    g.cast(sin_v, tir.DType.F32, out=out_sin)
    g.cast(sin_sub, tir.DType.F32, out=out_sub)

    cg = g.compile()
    # TempArena must hold ONLY the single packed [2, 32, 8] buffer (2048 B), zero extra for views!
    expected_bytes = 2 * max_seq * half * 4
    assert cg.temp_arena_bytes == expected_bytes, (
        f"Zero-copy slice failed: TempArena={cg.temp_arena_bytes}, expected={expected_bytes}"
    )

    cos_ref, sin_ref = _np_rope_tables(max_seq, hd)
    for bk in (tir.Backend.REF_INTERP, tir.Backend.CPU_UJIT, tir.Backend.CPU_UJIT_SSE2):
        rt = cg.instantiate(bk)
        rt.run()
        assert np.allclose(rt.output_view("cos"), cos_ref, atol=1e-5)
        assert np.allclose(rt.output_view("sin"), sin_ref, atol=1e-5)
        assert np.allclose(rt.output_view("sin_sub"), sin_ref[5:12], atol=1e-5)
    print(f"[PASS] Zero-copy chained Slice+Reshape views (TempArena={cg.temp_arena_bytes} B exact, Ref==AVX2==SSE2)")


def test_symbolic_transpose_rope_broadcast():
    """Stress-test dynamic symbolic T_cur & pos_offset through Transpose -> RoPE -> BroadcastElem -> Cast."""
    b, t_max, h, hd = 2, 16, 4, 16
    max_seq = 32
    rng = np.random.default_rng(99)
    x_full = rng.standard_normal((b, t_max, h, hd)).astype(np.float32)
    bias_np = rng.standard_normal((hd,)).astype(np.float32)
    cos_ref, sin_ref = _np_rope_tables(max_seq, hd)

    g = tir.Graph()
    t_uid = g.uniform("t_cur")
    pos_uid = g.uniform("pos_offset")
    x_in = g.input("x", (b, t_max, h, hd), syms=[-1, t_uid, -1, -1])
    bias_st = g.state("bias", (hd,))
    y_out = g.output("y", (b, h, t_max, hd), syms=[-1, -1, t_uid, -1])

    cos_v, sin_v = tir.nn.rope_sincos_table(g, max_seq, hd)
    # Symbolic Transpose: [B, T_sym, H, hd] -> [B, H, T_sym, hd]
    x_t = g.transpose(x_in, (0, 2, 1, 3), name="sym_trans")
    # Symbolic RoPE with dynamic pos_offset & T_cur
    x_rot = tir.nn.rope(g, x_t, cos_v, sin_v, pos_offset_uid=pos_uid, t_sym_uid=t_uid, name="sym_rope")
    # Symbolic Broadcast Elem: [B, H, T_sym, hd] + [hd]
    x_b = g.elem(tir.ElemOp.ADD, [x_rot, bias_st], name="sym_bcast_add")
    # Symbolic Cast to output buffer
    g.cast(x_b, tir.DType.F32, out=y_out, name="sym_out")

    cg = g.compile()
    cases = [(0, 0), (1, 11), (5, 3), (13, 2), (16, 0), (8, 20)]

    for bk, nm in [(tir.Backend.REF_INTERP, "Ref"),
                   (tir.Backend.CPU_UJIT, "AVX2"),
                   (tir.Backend.CPU_UJIT_SSE2, "SSE2")]:
        rt = cg.instantiate(bk)
        rt.import_state("bias", bias_np)
        rt.input_view("x")[:] = x_full
        prev_out = np.zeros_like(rt.output_view("y"))
        for t_cur, pos_off in cases:
            rt.run(uniforms={"t_cur": float(t_cur), "pos_offset": float(pos_off)})
            out_view = rt.output_view("y")
            if t_cur > 0:
                ref_t = np.transpose(x_full[:, :t_cur, :, :], (0, 2, 1, 3))
                ref_y = _np_rope(ref_t, cos_ref, sin_ref, pos_offset=pos_off) + bias_np
                err = float(np.max(np.abs(out_view[:, :, :t_cur, :] - ref_y)))
                assert err < 1e-5, f"{nm} (T={t_cur}, pos={pos_off}) err={err}"
            if t_cur < t_max:
                assert np.array_equal(out_view[:, :, t_cur:, :], prev_out[:, :, t_cur:, :]), (
                    f"{nm} (T={t_cur}) overwrote backend output tail beyond T_cur!"
                )
            prev_out = out_view.copy()
    print(f"[PASS] Symbolic Transpose->RoPE->BroadcastElem->Cast for {len(cases)} (T_cur, pos_offset) pairs (tail strictly untouched, Ref==AVX2==SSE2)")


def test_rope_autograd_fwd_bwd():
    rng = np.random.default_rng(17)
    b, h, t, hd = 2, 3, 10, 16
    x_np = rng.standard_normal((b, h, t, hd)).astype(np.float32)
    dy_np = rng.standard_normal((b, h, t, hd)).astype(np.float32)
    cos_ref, sin_ref = _np_rope_tables(t, hd)
    y_ref = _np_rope(x_np, cos_ref, sin_ref, inverse=False)
    dx_ref = _np_rope(dy_np, cos_ref, sin_ref, inverse=True)

    g = tir.Graph()
    tape = tir.Tape(g)
    xv = tir.Var(g.input("x", x_np.shape), tape, requires_grad=True)
    cos_v, sin_v = tir.nn.rope_sincos_table(g, t, hd)
    yv = tir.rope(xv, cos_v, sin_v)
    yv.backward(g.input("dy", dy_np.shape))
    g.cast(yv.tensor, tir.DType.F32, out=g.output("y", x_np.shape))
    g.cast(xv.grad, tir.DType.F32, out=g.output("dx", x_np.shape))
    cg = g.compile()

    for bk in (tir.Backend.REF_INTERP, tir.Backend.CPU_UJIT, tir.Backend.CPU_UJIT_SSE2):
        rt = cg.instantiate(bk)
        rt.input_view("x")[:] = x_np
        rt.input_view("dy")[:] = dy_np
        rt.run()
        assert np.allclose(rt.output_view("y"), y_ref, atol=1e-5)
        assert np.allclose(rt.output_view("dx"), dx_ref, atol=1e-5)
    print("[PASS] RoPE Autograd fwd + inverse-rotation bwd (Ref == AVX2 == SSE2 vs NumPy < 1e-5)")


def test_rope_minigpt_training():
    b, t, v = 4, 16, 32
    dim, n_layers, n_heads, hidden_dim = 64, 2, 4, 128

    rng_data = np.random.default_rng(123)
    starts = rng_data.integers(0, v, size=(b, 1), dtype=np.int32)
    seq = (starts + np.arange(t + 1, dtype=np.int32)[None, :]) % v
    x_tokens = np.ascontiguousarray(seq[:, :-1], dtype=np.int32)
    y_targets = np.ascontiguousarray(seq[:, 1:], dtype=np.int32)

    def build(use_bf16: bool):
        model = tir.MiniGPT(v, t, dim, n_layers, n_heads, hidden_dim,
                            use_rope=True, rng=np.random.default_rng(42))
        g = tir.Graph()
        tape = tir.Tape(g)
        inp = tir.Var(g.input("tokens", (b, t), dtype=tir.DType.I32), tape)
        tgt = tir.Var(g.input("targets", (b, t), dtype=tir.DType.I32), tape)
        loss_out = g.output("loss", (1,), dtype=tir.DType.F32)
        with tir.autocast(tir.DType.BF16, enabled=use_bf16):
            loss = tir.cross_entropy_loss(model(inp), tgt, loss_out)
            loss.backward()
        opt = tir.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-2)
        opt.build_step(g)
        return model, opt, g.compile()

    m_f32, o_f32, cg_f32 = build(False)
    m_bf16, o_bf16, cg_bf16 = build(True)
    n_params = sum(int(np.prod(p.shape)) for p in m_f32.parameters())

    # Cross-backend Step-1 check (F32)
    s1 = {}
    for bk, nm in [(tir.Backend.REF_INTERP, "Ref"),
                   (tir.Backend.CPU_UJIT, "AVX2"),
                   (tir.Backend.CPU_UJIT_SSE2, "SSE2")]:
        rt = cg_f32.instantiate(bk)
        m_f32.load_into(rt)
        o_f32.init_states(rt)
        rt.input_view("tokens")[:] = x_tokens
        rt.input_view("targets")[:] = y_targets
        rt.run(uniforms=o_f32.step_uniforms(1))
        s1[nm] = float(rt.output_view("loss")[0])
    assert abs(s1["Ref"] - s1["AVX2"]) < 1e-4, s1
    assert abs(s1["Ref"] - s1["SSE2"]) < 1e-4, s1

    # Train 25 steps F32 & BF16-AMP
    results = {}
    for label, model, opt, cg in [("F32", m_f32, o_f32, cg_f32), ("BF16-AMP", m_bf16, o_bf16, cg_bf16)]:
        rt = cg.instantiate(tir.Backend.CPU_UJIT)
        model.load_into(rt)
        opt.init_states(rt)
        rt.input_view("tokens")[:] = x_tokens
        rt.input_view("targets")[:] = y_targets
        losses = []
        t0 = time.perf_counter()
        for step in range(1, 26):
            rt.run(uniforms=opt.step_uniforms(step))
            losses.append(float(rt.output_view("loss")[0]))
        ms = (time.perf_counter() - t0) * 1000.0 / 25.0
        assert losses[-1] < losses[0] * 0.2, f"{label} did not converge: {losses[0]} -> {losses[-1]}"
        results[label] = (losses[0], losses[-1], ms, cg.temp_arena_bytes)

    assert cg_bf16.temp_arena_bytes < cg_f32.temp_arena_bytes
    f0, f1, fms, fmem = results["F32"]
    b0, b1, bms, bmem = results["BF16-AMP"]
    print(
        f"[PASS] 2-Layer Llama-style RoPE Mini-GPT ({n_params:,} params, no pos_emb)\n"
        f"       F32      : loss {f0:.4f} -> {f1:.4f} | {fms:.2f} ms/step | TempArena={fmem:,} B | "
        f"Ref/AVX2/SSE2={s1['Ref']:.5f}/{s1['AVX2']:.5f}/{s1['SSE2']:.5f}\n"
        f"       BF16-AMP : loss {b0:.4f} -> {b1:.4f} | {bms:.2f} ms/step | TempArena={bmem:,} B "
        f"({100*(1 - bmem/fmem):.1f}% smaller)"
    )


if __name__ == "__main__":
    test_sin_cos_all_backends()
    test_zero_copy_slice_and_rope_table()
    test_symbolic_transpose_rope_broadcast()
    test_rope_autograd_fwd_bwd()
    test_rope_minigpt_training()
