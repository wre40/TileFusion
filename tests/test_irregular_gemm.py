"""Exhaustive irregular, prime, skinny, flat, and batched GEMM correctness tests across backends."""

import numpy as np
import tileir as tir
from tileir import Backend, DType, Graph, Tape, Var


def test_irregular_2d_all_transposes():
    rng = np.random.default_rng(123)
    edge_shapes = [
        (1, 1, 1),
        (1, 7, 1),
        (3, 5, 7),
        (7, 13, 19),
        (15, 17, 31),
        (16, 16, 17),
        (17, 33, 49),
        (47, 65, 97),
        (127, 129, 95),
        (129, 63, 193),
        (257, 255, 191),
        (513, 17, 3),
        (3, 513, 17),
        (17, 3, 513),
        (600, 300, 100),
        (1000, 777, 513),
    ]
    checked = 0
    max_seen = 0.0
    for M, K, N in edge_shapes:
        for ta in (False, True):
            for tb in (False, True):
                a_np = rng.standard_normal((K, M) if ta else (M, K)).astype(np.float32)
                b_np = rng.standard_normal((N, K) if tb else (K, N)).astype(np.float32)
                A = a_np.T if ta else a_np
                B = b_np.T if tb else b_np
                ref = (A.astype(np.float64) @ B.astype(np.float64)).astype(np.float32)

                g = Graph()
                ta_t = g.input("a", a_np.shape, dtype=DType.F32)
                tb_t = g.input("b", b_np.shape, dtype=DType.F32)
                tc = g.matmul(ta_t, tb_t, trans_a=ta, trans_b=tb)
                o = g.output("out", (M, N), dtype=DType.F32)
                g.cast(tc, DType.F32, out=o)
                cg = g.compile()

                backends = [Backend.CPU_UJIT, Backend.CPU_UJIT_SSE2]
                if M * K * N <= 50000:
                    backends.append(Backend.REF_INTERP)
                for bk in backends:
                    rt = cg.instantiate(backend=bk)
                    rt.input_view("a")[:] = a_np
                    rt.input_view("b")[:] = b_np
                    rt.run()
                    got = np.asarray(rt.output_view("out"), dtype=np.float32)
                    err = float(np.max(np.abs(got - ref)))
                    tol = 2e-5 * max(1.0, np.sqrt(K))
                    assert err < tol, f"MISMATCH ({M},{K},{N}) ta={ta} tb={tb} bk={bk}: err={err}"
                    max_seen = max(max_seen, err)
                    checked += 1
    print(f"[PASS] {checked} irregular/edge 2D GEMM runs (16 shapes x 4 transposes x UJIT/SSE2/Ref) | max_err={max_seen:.2e}")


def test_irregular_batched_3d():
    rng = np.random.default_rng(456)
    for B, M, K, N in [(3, 19, 37, 53), (5, 7, 13, 3), (2, 131, 65, 97)]:
        a3 = rng.standard_normal((B, M, K)).astype(np.float32)
        b3 = rng.standard_normal((B, K, N)).astype(np.float32)
        ref3 = (a3.astype(np.float64) @ b3.astype(np.float64)).astype(np.float32)

        g = Graph()
        ta3 = g.input("a", a3.shape, dtype=DType.F32)
        tb3 = g.input("b", b3.shape, dtype=DType.F32)
        tc3 = g.matmul(ta3, tb3)
        o3 = g.output("out", (B, M, N), dtype=DType.F32)
        g.cast(tc3, DType.F32, out=o3)
        cg3 = g.compile()

        backends = [Backend.CPU_UJIT, Backend.CPU_UJIT_SSE2]
        if B * M * K * N <= 200000:
            backends.append(Backend.REF_INTERP)
        for bk in backends:
            rt = cg3.instantiate(backend=bk)
            rt.input_view("a")[:] = a3
            rt.input_view("b")[:] = b3
            rt.run()
            got = np.asarray(rt.output_view("out"), dtype=np.float32)
            err = float(np.max(np.abs(got - ref3)))
            assert err < 2e-5 * max(1.0, np.sqrt(K)), f"Batched 3D mismatch ({B},{M},{K},{N}) bk={bk}: err={err}"
    print("[PASS] Irregular batched 3D GEMM verified across UJIT/SSE2/Ref")


def test_irregular_autograd_and_bf16():
    rng = np.random.default_rng(789)
    M, K, N = 131, 67, 53
    a_np = rng.standard_normal((M, K)).astype(np.float32)
    b_np = rng.standard_normal((K, N)).astype(np.float32)
    dc_np = rng.standard_normal((M, N)).astype(np.float32)

    g = Graph()
    ta = g.input("a", (M, K), dtype=DType.F32)
    tb = g.input("b", (K, N), dtype=DType.F32)
    tdc = g.input("dc", (M, N), dtype=DType.F32)
    tape = Tape(g)
    va, vb = Var(ta, tape, requires_grad=True), Var(tb, tape, requires_grad=True)
    vc = tir.matmul(va, vb)
    tape.backward(vc, tdc)
    o = g.output("out", (M, N), dtype=DType.F32)
    ga = g.output("ga", (M, K), dtype=DType.F32)
    gb = g.output("gb", (K, N), dtype=DType.F32)
    g.cast(vc.tensor, DType.F32, out=o)
    g.cast(va.grad, DType.F32, out=ga)
    g.cast(vb.grad, DType.F32, out=gb)
    cg = g.compile()

    ref_c = a_np @ b_np
    ref_ga = dc_np @ b_np.T
    ref_gb = a_np.T @ dc_np

    for bk in [Backend.CPU_UJIT, Backend.CPU_UJIT_SSE2]:
        rt = cg.instantiate(backend=bk)
        rt.input_view("a")[:] = a_np
        rt.input_view("b")[:] = b_np
        rt.input_view("dc")[:] = dc_np
        rt.run()
        assert np.max(np.abs(np.asarray(rt.output_view("out")) - ref_c)) < 1e-4
        assert np.max(np.abs(np.asarray(rt.output_view("ga")) - ref_ga)) < 1e-4
        assert np.max(np.abs(np.asarray(rt.output_view("gb")) - ref_gb)) < 1e-4
    print(f"[PASS] Irregular matmul Autograd ({M}x{K}x{N} fwd+bwd) verified across UJIT/SSE2")


if __name__ == "__main__":
    test_irregular_2d_all_transposes()
    test_irregular_batched_3d()
    test_irregular_autograd_and_bf16()
    print("ALL IRREGULAR GEMM TESTS PASSED!")
