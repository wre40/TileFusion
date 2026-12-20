"""Tests for type-agnostic gather, scatter_add, maxpool2d, multi-dtype indices (I32/I64/U8),
capacity-driven argmax lowering, and BF16 end-to-end execution across RefInterp / AVX2 / SSE2."""

import numpy as np
import tileir as tir
from tileir import Backend, DType, Graph, Tape, Var


BACKENDS = [Backend.REF_INTERP, Backend.CPU_UJIT, Backend.CPU_UJIT_SSE2]


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = np.asarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    return (rounded >> 16).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def test_gather_and_scatter_add_multi_index_dtypes():
    rng = np.random.default_rng(101)
    x_np = rng.standard_normal((2, 4, 3)).astype(np.float32)
    # Deliberately include duplicate indices to test atomic scatter_add accumulation
    idx_np_base = np.array([
        [[0, 2, 1], [0, 2, 3]],
        [[3, 1, 1], [2, 0, 1]],
    ], dtype=np.int64)
    dy_np = rng.standard_normal(idx_np_base.shape).astype(np.float32)

    # Reference gather along axis=1
    ref_out = np.take_along_axis(x_np, idx_np_base, axis=1)
    ref_dx = np.zeros_like(x_np)
    for o in range(2):
        for j in range(2):
            for i in range(3):
                ref_dx[o, idx_np_base[o, j, i], i] += dy_np[o, j, i]

    for idx_dt, np_dt in [(DType.I32, np.int32), (DType.I64, np.int64), (DType.U8, np.uint8)]:
        g = Graph()
        tx = g.input("x", x_np.shape, dtype=DType.F32)
        tidx = g.input("idx", idx_np_base.shape, dtype=idx_dt)
        tdy = g.input("dy", dy_np.shape, dtype=DType.F32)
        tape = Tape(g)
        vx = Var(tx, tape, requires_grad=True)
        vidx = Var(tidx, tape, requires_grad=False)
        vy = tir.gather(vx, 1, vidx)
        tape.backward(vy, root_grad=tdy)
        out_t = g.output("out", vy.shape, dtype=DType.F32)
        dx_t = g.output("dx", x_np.shape, dtype=DType.F32)
        g.cast(vy.tensor, DType.F32, out=out_t)
        g.cast(vx.grad, DType.F32, out=dx_t)

        cg = g.compile()
        for bk in BACKENDS:
            rt = cg.instantiate(backend=bk)
            rt.input_view("x")[:] = x_np
            rt.input_view("idx")[:] = idx_np_base.astype(np_dt)
            rt.input_view("dy")[:] = dy_np
            rt.run()
            assert np.allclose(rt.output_view("out"), ref_out, atol=1e-6), f"gather fwd fail dt={idx_dt} bk={bk}"
            assert np.allclose(rt.output_view("dx"), ref_dx, atol=1e-5), f"gather bwd fail dt={idx_dt} bk={bk}"

    # Direct scatter_add fwd + bwd (values grad == gather(dy, axis, idx))
    src_np = rng.standard_normal((2, 4, 3)).astype(np.float32)
    val_np = rng.standard_normal((2, 2, 3)).astype(np.float32)
    dy_sc = rng.standard_normal((2, 4, 3)).astype(np.float32)

    ref_sc = src_np.copy()
    for o in range(2):
        for j in range(2):
            for i in range(3):
                ref_sc[o, idx_np_base[o, j, i], i] += val_np[o, j, i]
    ref_dval = np.take_along_axis(dy_sc, idx_np_base, axis=1)

    g = Graph()
    tsrc = g.input("src", src_np.shape, dtype=DType.F32)
    tidx = g.input("idx", idx_np_base.shape, dtype=DType.I64)
    tval = g.input("val", val_np.shape, dtype=DType.F32)
    tdy = g.input("dy", dy_sc.shape, dtype=DType.F32)
    tape = Tape(g)
    vsrc = Var(tsrc, tape, requires_grad=True)
    vidx = Var(tidx, tape, requires_grad=False)
    vval = Var(tval, tape, requires_grad=True)
    vout = tir.scatter_add(vsrc, 1, vidx, vval)
    tape.backward(vout, root_grad=tdy)
    out_t = g.output("out", vout.shape, dtype=DType.F32)
    dsrc_t = g.output("dsrc", src_np.shape, dtype=DType.F32)
    dval_t = g.output("dval", val_np.shape, dtype=DType.F32)
    g.cast(vout.tensor, DType.F32, out=out_t)
    g.cast(vsrc.grad, DType.F32, out=dsrc_t)
    g.cast(vval.grad, DType.F32, out=dval_t)

    cg = g.compile()
    for bk in BACKENDS:
        rt = cg.instantiate(backend=bk)
        rt.input_view("src")[:] = src_np
        rt.input_view("idx")[:] = idx_np_base
        rt.input_view("val")[:] = val_np
        rt.input_view("dy")[:] = dy_sc
        rt.run()
        assert np.allclose(rt.output_view("out"), ref_sc, atol=1e-5)
        assert np.allclose(rt.output_view("dsrc"), dy_sc, atol=1e-5)
        assert np.allclose(rt.output_view("dval"), ref_dval, atol=1e-5)

    print("[PASS] gather & scatter_add fwd+bwd across I32/I64/U8 indices and Ref/AVX2/SSE2")


def _numpy_maxpool2d(x: np.ndarray, kh: int, kw: int, sh: int, sw: int, ph: int, pw: int, dy: np.ndarray):
    N, C, H, W = x.shape
    oh = (H + 2 * ph - kh) // sh + 1
    ow = (W + 2 * pw - kw) // sw + 1
    out = np.full((N, C, oh, ow), -np.inf, dtype=np.float32)
    dx = np.zeros_like(x, dtype=np.float32)
    for n in range(N):
        for c in range(C):
            for i in range(oh):
                for j in range(ow):
                    best_v = -np.inf
                    best_ih, best_iw = -1, -1
                    for r in range(kh):
                        for col in range(kw):
                            ih = i * sh - ph + r
                            iw = j * sw - pw + col
                            if 0 <= ih < H and 0 <= iw < W:
                                v = x[n, c, ih, iw]
                                if v > best_v:
                                    best_v = v
                                    best_ih, best_iw = ih, iw
                    out[n, c, i, j] = best_v
                    if best_ih >= 0:
                        dx[n, c, best_ih, best_iw] += dy[n, c, i, j]
    return out, dx


def test_maxpool2d_overlapping_padded_and_bf16():
    rng = np.random.default_rng(202)
    # Overlapping 3x3 stride=1 pad=1 tests negative coordinate masking + atomic bwd accumulation
    x_np = rng.standard_normal((2, 3, 5, 6)).astype(np.float32)
    dy_np = rng.standard_normal((2, 3, 5, 6)).astype(np.float32)
    ref_out, ref_dx = _numpy_maxpool2d(x_np, 3, 3, 1, 1, 1, 1, dy_np)

    g = Graph()
    tx = g.input("x", x_np.shape, dtype=DType.F32)
    tdy = g.input("dy", dy_np.shape, dtype=DType.F32)
    tape = Tape(g)
    vx = Var(tx, tape, requires_grad=True)
    pool = tir.MaxPool2d(kernel_size=3, stride=1, padding=1)
    vy = pool(vx)
    tape.backward(vy, root_grad=tdy)
    out_t = g.output("out", vy.shape, dtype=DType.F32)
    dx_t = g.output("dx", x_np.shape, dtype=DType.F32)
    g.cast(vy.tensor, DType.F32, out=out_t)
    g.cast(vx.grad, DType.F32, out=dx_t)

    cg = g.compile()
    # Verify capacity-driven index lowering: 3x3 window argmax must be lowered to U8 (1 byte)
    dump = cg.dump(show_kernels=True)
    assert "u8" in dump, f"Expected capacity-selected u8 argmax in IR dump, got:\n{dump}"

    for bk in BACKENDS:
        rt = cg.instantiate(backend=bk)
        rt.input_view("x")[:] = x_np
        rt.input_view("dy")[:] = dy_np
        rt.run()
        assert np.allclose(rt.output_view("out"), ref_out, atol=1e-6), f"maxpool fwd fail bk={bk}"
        assert np.allclose(rt.output_view("dx"), ref_dx, atol=1e-5), f"maxpool bwd fail bk={bk}"

    # BF16 end-to-end test: type-agnostic maxpool2d + gather on BF16 tensors
    x_bf16_u16 = f32_to_bf16_u16(x_np)
    x_bf16_f32 = bf16_u16_to_f32(x_bf16_u16)
    ref_out_bf16, ref_dx_bf16 = _numpy_maxpool2d(x_bf16_f32, 2, 2, 2, 2, 0, 0,
                                                 np.ones((2, 3, 2, 3), dtype=np.float32))
    g2 = Graph()
    tx2 = g2.input("x", x_np.shape, dtype=DType.BF16)
    tdy2 = g2.input("dy", (2, 3, 2, 3), dtype=DType.F32)
    tape2 = Tape(g2)
    vx2 = Var(tx2, tape2, requires_grad=True)
    vy2 = tir.maxpool2d(vx2, kernel_size=2, stride=2, padding=0)
    assert vy2.tensor.dtype == DType.BF16, "BF16 input should preserve BF16 output dtype"
    tape2.backward(vy2, root_grad=tdy2)
    out2 = g2.output("out", vy2.shape, dtype=DType.BF16)
    dx2 = g2.output("dx", x_np.shape, dtype=DType.F32)
    g2.cast(vy2.tensor, DType.BF16, out=out2)
    g2.cast(vx2.grad, DType.F32, out=dx2)

    cg2 = g2.compile()
    for bk in BACKENDS:
        rt2 = cg2.instantiate(backend=bk)
        rt2.input_view("x")[:] = x_bf16_u16
        rt2.input_view("dy")[:] = 1.0
        rt2.run()
        got_out = bf16_u16_to_f32(rt2.output_view("out"))
        assert np.allclose(got_out, ref_out_bf16, atol=1e-6), f"bf16 maxpool fwd fail bk={bk}"
        assert np.allclose(rt2.output_view("dx"), ref_dx_bf16, atol=1e-5), f"bf16 maxpool bwd fail bk={bk}"

    print("[PASS] maxpool2d (3x3 padded overlapping + U8 capacity-driven argmax + BF16 e2e) across Ref/AVX2/SSE2")



def _numpy_avgpool2d(x: np.ndarray, kh: int, kw: int, sh: int, sw: int, ph: int, pw: int,
                     dy: np.ndarray, count_include_pad: bool):
    N, C, H, W = x.shape
    oh = (H + 2 * ph - kh) // sh + 1
    ow = (W + 2 * pw - kw) // sw + 1
    out = np.zeros((N, C, oh, ow), dtype=np.float32)
    dx = np.zeros_like(x, dtype=np.float32)
    for n in range(N):
        for c in range(C):
            for i in range(oh):
                for j in range(ow):
                    acc, cnt = 0.0, 0
                    for r in range(kh):
                        for col in range(kw):
                            ih = i * sh - ph + r
                            iw = j * sw - pw + col
                            if 0 <= ih < H and 0 <= iw < W:
                                acc += x[n, c, ih, iw]
                                cnt += 1
                    denom = float(kh * kw) if count_include_pad else float(max(cnt, 1))
                    out[n, c, i, j] = acc / denom
                    g = dy[n, c, i, j] / denom
                    for r in range(kh):
                        for col in range(kw):
                            ih = i * sh - ph + r
                            iw = j * sw - pw + col
                            if 0 <= ih < H and 0 <= iw < W:
                                dx[n, c, ih, iw] += g
    return out, dx


def test_avgpool2d_and_scatter_reduce():
    rng = np.random.default_rng(303)
    # Spatial width 19 exercises 8-wide AVX2 vectorized ForOp + vgatherdps + scalar tail (19 = 2*8 + 3)
    x_np = rng.standard_normal((2, 3, 7, 19)).astype(np.float32)
    dy_np = rng.standard_normal((2, 3, 7, 19)).astype(np.float32)

    for include_pad in (True, False):
        ref_out, ref_dx = _numpy_avgpool2d(x_np, 3, 3, 1, 1, 1, 1, dy_np, include_pad)
        g = Graph()
        tx = g.input("x", x_np.shape, dtype=DType.F32)
        tdy = g.input("dy", dy_np.shape, dtype=DType.F32)
        tape = Tape(g)
        vx = Var(tx, tape, requires_grad=True)
        pool = tir.AvgPool2d(kernel_size=3, stride=1, padding=1, count_include_pad=include_pad)
        vy = pool(vx)
        tape.backward(vy, root_grad=tdy)
        out_t = g.output("out", vy.shape, dtype=DType.F32)
        dx_t = g.output("dx", x_np.shape, dtype=DType.F32)
        g.cast(vy.tensor, DType.F32, out=out_t)
        g.cast(vx.grad, DType.F32, out=dx_t)

        cg = g.compile()
        for bk in BACKENDS:
            rt = cg.instantiate(backend=bk)
            rt.input_view("x")[:] = x_np
            rt.input_view("dy")[:] = dy_np
            rt.run()
            assert np.allclose(rt.output_view("out"), ref_out, atol=1e-5), f"avgpool fwd fail pad={include_pad} bk={bk}"
            assert np.allclose(rt.output_view("dx"), ref_dx, atol=1e-5), f"avgpool bwd fail pad={include_pad} bk={bk}"

    # scatter_reduce with max / min
    src_np = rng.standard_normal((2, 4, 3)).astype(np.float32)
    idx_np = np.array([[[0, 2, 1], [0, 2, 3]], [[3, 1, 1], [2, 0, 1]]], dtype=np.int32)
    val_np = rng.standard_normal((2, 2, 3)).astype(np.float32)

    for mode, fn in [("max", max), ("min", min)]:
        ref = src_np.copy()
        for o in range(2):
            for j in range(2):
                for i in range(3):
                    ref[o, idx_np[o, j, i], i] = fn(ref[o, idx_np[o, j, i], i], val_np[o, j, i])
        g = Graph()
        tsrc = g.input("src", src_np.shape, dtype=DType.F32)
        tidx = g.input("idx", idx_np.shape, dtype=DType.I32)
        tval = g.input("val", val_np.shape, dtype=DType.F32)
        tape = Tape(g)
        vout = tir.scatter_reduce(Var(tsrc, tape), 1, Var(tidx, tape), Var(tval, tape), reduce=mode)
        out_t = g.output("out", vout.shape, dtype=DType.F32)
        g.cast(vout.tensor, DType.F32, out=out_t)
        cg = g.compile()
        for bk in BACKENDS:
            rt = cg.instantiate(backend=bk)
            rt.input_view("src")[:] = src_np
            rt.input_view("idx")[:] = idx_np
            rt.input_view("val")[:] = val_np
            rt.run()
            assert np.allclose(rt.output_view("out"), ref, atol=1e-6), f"scatter_reduce({mode}) fail bk={bk}"

    print("[PASS] avgpool2d (include_pad=True/False, 19-wide AVX2 gather+tail) & scatter_reduce(max/min) across Ref/AVX2/SSE2")


def test_vectorized_cpu_backend_perf():
    import time
    rng = np.random.default_rng(404)
    # 1. AvgPool2d 3x3 on [4, 16, 32, 32] -> exercises vectorized ForOp + AVX2 vgatherdps
    x_np = rng.standard_normal((4, 16, 32, 32)).astype(np.float32)
    g = Graph()
    tx = g.input("x", x_np.shape, dtype=DType.F32)
    tape = Tape(g)
    vy = tir.avgpool2d(Var(tx, tape), kernel_size=3, stride=1, padding=1)
    out_t = g.output("out", vy.shape, dtype=DType.F32)
    g.cast(vy.tensor, DType.F32, out=out_t)
    cg = g.compile()

    rt_avx = cg.instantiate(backend=Backend.CPU_UJIT)
    rt_sse = cg.instantiate(backend=Backend.CPU_UJIT_SSE2)
    rt_avx.input_view("x")[:] = x_np
    rt_sse.input_view("x")[:] = x_np
    rt_avx.run()
    rt_sse.run()
    assert np.allclose(rt_avx.output_view("out"), rt_sse.output_view("out"), atol=1e-5)

    for _ in range(5):
        rt_avx.run()
        rt_sse.run()
    t0 = time.perf_counter()
    for _ in range(50):
        rt_avx.run()
    t_avx = (time.perf_counter() - t0) * 1000 / 50
    t0 = time.perf_counter()
    for _ in range(50):
        rt_sse.run()
    t_sse = (time.perf_counter() - t0) * 1000 / 50
    print(f"[PERF] avgpool2d [4,16,32,32] 3x3: AVX2(vec ForOp+vmaskmovps)={t_avx:.3f}ms vs SSE2={t_sse:.3f}ms ({t_sse/max(t_avx,1e-9):.2f}x)")


if __name__ == "__main__":
    test_gather_and_scatter_add_multi_index_dtypes()
    test_maxpool2d_overlapping_padded_and_bf16()
    test_avgpool2d_and_scatter_reduce()
    test_vectorized_cpu_backend_perf()
    print("ALL INDEX & POOLING TESTS PASSED!")
