"""Phase 3 Compiler Passes & Core Operator Optimization tests."""

import math
import random
import pytest

import tilefusion as tf
import tilefusion.nn.functional as F

pytestmark = pytest.mark.skipif(not tf.cuda.is_available(), reason="CUDA backend required")


def _max_diff(a: tf.Tensor, b: tf.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def _set_req_grad(t: tf.Tensor) -> tf.Tensor:
    t.requires_grad = True
    return t


def test_residual_add_rmsnorm_vertical_fusion():
    B, S, D = 4, 32, 256
    for dt_tf, tol in [(tf.bfloat16, 4e-2), (tf.float16, 1e-2), (tf.float32, 1e-5)]:
        x_tf = tf.randn(B, S, D, dtype=dt_tf, device="cuda", seed=1)
        r_tf = tf.randn(B, S, D, dtype=dt_tf, device="cuda", seed=2)
        w_tf = tf.randn(D, dtype=dt_tf, device="cuda", seed=3)

        @tf.compile
        def fused_fn(x, r, w):
            h = x + r
            normed = F.rms_norm(h, weight=w, eps=1e-6)
            return normed, h

        norm_tf, h_tf = fused_fn(x_tf, r_tf, w_tf)
        expl = fused_fn.explain(x_tf, r_tf, w_tf)
        assert expl.num_kernels == 1, f"Expected 1 fused kernel for ResidualAdd+RmsNorm, got {expl.num_kernels}"

        h_ref = (x_tf + r_tf).float()
        rms = ((h_ref * h_ref).mean(dim=-1, keepdim=True) + 1e-6).rsqrt()
        norm_ref = (h_ref * rms).to(dt_tf) * w_tf

        assert _max_diff(h_tf, h_ref) <= tol
        assert _max_diff(norm_tf, norm_ref) <= tol


def test_horizontal_qkv_gateup_fusion_and_cse():
    M, K, N = 32, 128, 64
    x_tf = tf.randn(M, K, dtype=tf.float16, device="cuda", seed=10)
    wq_tf = tf.randn(N, K, dtype=tf.float16, device="cuda", seed=11)
    wk_tf = tf.randn(N, K, dtype=tf.float16, device="cuda", seed=12)
    wv_tf = tf.randn(N, K, dtype=tf.float16, device="cuda", seed=13)
    nw_tf = tf.randn(K, dtype=tf.float16, device="cuda", seed=14)

    @tf.compile
    def qkv_with_cse(x, nw, wq, wk, wv):
        # Two identical rms_norm calls -> CSE collapses into 1 RmsNorm;
        # Three sibling F.linear projections -> Horizontal Matmul fusion into 1 Concat+Matmul+Split.
        h1 = F.rms_norm(x, weight=nw, eps=1e-6)
        h2 = F.rms_norm(x, weight=nw, eps=1e-6)
        q = F.linear(h1, wq)
        k = F.linear(h2, wk)
        v = F.linear(h1, wv)
        return q, k, v

    q_tf, k_tf, v_tf = qkv_with_cse(x_tf, nw_tf, wq_tf, wk_tf, wv_tf)
    expl = qkv_with_cse.explain(x_tf, nw_tf, wq_tf, wk_tf, wv_tf)
    assert expl.num_kernels <= 3, f"Expected <= 3 kernels after CSE + Horizontal QKV, got {expl.num_kernels}"

    h_ref = F.rms_norm(x_tf, weight=nw_tf, eps=1e-6)
    assert _max_diff(q_tf, F.linear(h_ref, wq_tf)) <= 3e-2
    assert _max_diff(k_tf, F.linear(h_ref, wk_tf)) <= 3e-2
    assert _max_diff(v_tf, F.linear(h_ref, wv_tf)) <= 3e-2


def test_topk_backward_atomic_free():
    rng = random.Random(3)
    # Case 1: Single-pass K <= 32 (1 kernel, no zero-fill, no atomics)
    # Case 2: Multi-step K > 32 & larger N (2 steps: zero-fill + direct indexed store, no atomics)
    for rows, N, K in [(16, 128, 4), (8, 512, 48)]:
        x_list = [
            [rng.gauss(0.0, 1.0) + 0.05 * (j / N) for j in range(N)] for _ in range(rows)
        ]
        g_list = [[rng.gauss(0.0, 1.0) for _ in range(K)] for _ in range(rows)]

        x_tf = _set_req_grad(tf.tensor(x_list, dtype=tf.float32, device="cuda"))
        g_tf = tf.tensor(g_list, dtype=tf.float32, device="cuda")

        vals_tf, idx_tf = tf.topk(x_tf, K, dim=-1)
        vals_tf.backward(g_tf)

        # Reference indices & gradient in pure Python
        grad_ref = [[0.0] * N for _ in range(rows)]
        idx_ref = []
        for r in range(rows):
            order = sorted(range(N), key=lambda j: (-x_list[r][j], j))[:K]
            idx_ref.append(order)
            for k_i, col in enumerate(order):
                grad_ref[r][col] = g_list[r][k_i]

        assert idx_tf.cpu().tolist() == idx_ref
        assert x_tf.grad is not None
        assert _max_diff(x_tf.grad, tf.tensor(grad_ref, dtype=tf.float32, device="cuda")) <= 1e-5

        @tf.compile(dynamic=False)
        def fn_bwd(z, g):
            v, _ = tf.topk(z, K, dim=-1)
            loss = (v * g).sum()
            loss.backward()
            return loss.detach()

        x_c = _set_req_grad(tf.tensor(x_list, dtype=tf.float32, device="cuda"))
        _ = fn_bwd(x_c, g_tf)
        assert x_c.grad is not None
        assert _max_diff(x_c.grad, tf.tensor(grad_ref, dtype=tf.float32, device="cuda")) <= 1e-5


def test_embedding_backward_local_reduction_and_fallback():
    rng = random.Random(4)
    for vocab, seq_len, dim in [(256, 256, 64), (5000, 128, 32)]:
        w_tf = _set_req_grad(tf.randn(vocab, dim, dtype=tf.float32, device="cuda", seed=20 + vocab))
        ids_list = [rng.randrange(vocab) for _ in range(seq_len)]
        for i in range(seq_len // 2):
            ids_list[i] = 0
        ids_tf = tf.tensor(ids_list, dtype=tf.int64, device="cuda")
        grad_out_tf = tf.randn(seq_len, dim, dtype=tf.float32, device="cuda", seed=30 + vocab)

        out_tf = F.embedding(ids_tf, w_tf)
        out_tf.backward(grad_out_tf)

        # Reference forward & gradient
        w_py = w_tf.detach().cpu().tolist()
        g_py = grad_out_tf.cpu().tolist()
        out_ref = [w_py[idx] for idx in ids_list]
        grad_ref = [[0.0] * dim for _ in range(vocab)]
        for s_i, idx in enumerate(ids_list):
            row_g = g_py[s_i]
            row_ref = grad_ref[idx]
            for d_i in range(dim):
                row_ref[d_i] += row_g[d_i]

        assert _max_diff(out_tf, tf.tensor(out_ref, dtype=tf.float32, device="cuda")) <= 1e-5
        assert w_tf.grad is not None
        assert _max_diff(w_tf.grad, tf.tensor(grad_ref, dtype=tf.float32, device="cuda")) <= 1e-4


def test_moe_parallel_scan_64_experts_and_wgrad():
    T, top_k, E, D, H = 64, 2, 64, 64, 128
    x_tf = _set_req_grad(tf.randn(T, D, dtype=tf.float16, device="cuda", seed=41))
    logits_tf = _set_req_grad(tf.randn(T, E, dtype=tf.float16, device="cuda", seed=42))
    wu_tf = _set_req_grad((tf.randn(E, 2 * H, D, dtype=tf.float16, device="cuda", seed=43) * 0.1).detach())
    wd_tf = _set_req_grad((tf.randn(E, D, H, dtype=tf.float16, device="cuda", seed=44) * 0.1).detach())
    g_out_tf = tf.randn(T, D, dtype=tf.float16, device="cuda", seed=45)

    @tf.compile(dynamic=False)
    def moe_step(x, logits, wu, wd, gout):
        out = F.moe_mlp(x, logits, wu, wd, top_k=top_k, renormalize=True, block_m=16)
        out.backward(gout)
        return out.detach()

    out_tf = moe_step(x_tf, logits_tf, wu_tf, wd_tf, g_out_tf)

    # Pure-TileFusion standard-ops (per-expert linear + silu, no MoE kernels) ground truth reference
    x_e = _set_req_grad(x_tf.detach().clone().float())
    l_e = _set_req_grad(logits_tf.detach().clone().float())
    wu_e = _set_req_grad(wu_tf.detach().clone().float())
    wd_e = _set_req_grad(wd_tf.detach().clone().float())
    topv, ids_e = tf.topk(l_e, top_k, dim=-1)
    w_e = F.softmax(topv, dim=-1)
    ids_py = ids_e.cpu().tolist()

    # Route and accumulate using standard linear + silu per token-slot
    out_ref = tf.zeros_like(x_e)
    for e_idx in range(E):
        hits = [(t, k_i) for t in range(T) for k_i in range(top_k) if ids_py[t][k_i] == e_idx]
        if not hits:
            continue
        tok_idx = tf.tensor([h[0] for h in hits], dtype=tf.int64, device="cuda")
        x_slice = F.embedding(tok_idx, x_e)
        gu = F.linear(x_slice, wu_e[e_idx])
        gate, up = gu[:, :H], gu[:, H:]
        act = F.silu(gate) * up
        y_slice = F.linear(act, wd_e[e_idx])
        w_slice = tf.cat([w_e[h[0] : h[0] + 1, h[1] : h[1] + 1] for h in hits], dim=0)
        out_ref = tf.scatter_add(out_ref, 0, tok_idx, y_slice * w_slice)

    out_ref.backward(g_out_tf.float())

    assert _max_diff(out_tf, out_ref) <= 2e-2
    assert x_tf.grad is not None and x_e.grad is not None
    assert logits_tf.grad is not None and l_e.grad is not None
    assert wu_tf.grad is not None and wu_e.grad is not None
    assert wd_tf.grad is not None and wd_e.grad is not None
    assert _max_diff(x_tf.grad, x_e.grad) <= 3e-2
    assert _max_diff(logits_tf.grad, l_e.grad) <= 3e-2
    assert _max_diff(wu_tf.grad, wu_e.grad) <= 3e-2
    assert _max_diff(wd_tf.grad, wd_e.grad) <= 3e-2


def test_arena_buffer_donation_and_deep_chain_parity():
    M, K = 64, 128
    x_tf = tf.randn(M, K, dtype=tf.float16, device="cuda", seed=51)
    w1_tf = tf.randn(K, K, dtype=tf.float16, device="cuda", seed=52) * 0.05
    w2_tf = tf.randn(K, K, dtype=tf.float16, device="cuda", seed=53) * 0.05

    @tf.compile
    def diamond_chain(x, w1, w2):
        # Multiple equal-shaped intermediate temps trigger intra-graph Buffer Donation & Greedy Arena
        a = F.silu(x @ w1)
        b = a * 0.5 + 0.1
        c = F.relu(b)
        d = c @ w2
        return F.rms_norm(d + x, eps=1e-6)

    out_tf = diamond_chain(x_tf, w1_tf, w2_tf)
    a_e = F.silu(x_tf @ w1_tf)
    c_e = F.relu(a_e * 0.5 + 0.1)
    d_e = c_e @ w2_tf
    ref = F.rms_norm(d_e + x_tf, eps=1e-6)
    assert _max_diff(out_tf, ref) <= 2e-2
