"""Phase 4 Optimizer Stack, CUDAGraph Closed-Loop Training, and Native FP8 Tests."""

from __future__ import annotations

import math
from typing import Any
import pytest

import tilefusion as tf
import tilefusion.nn as nn
import tilefusion.nn.functional as F
import tilefusion.optim as optim

pytestmark = pytest.mark.skipif(not tf.cuda.is_available(), reason="CUDA backend required")


def _max_diff(a: tf.Tensor, b: tf.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def _frobenius_orth_err(x: tf.Tensor) -> float:
    # Rectangular X: normalize along shorter dim (rows @ rows.T if M <= N else cols.T @ cols)
    xf = x.float()
    m, n = xf.shape[-2], xf.shape[-1]
    gram = (xf @ xf.transpose(-1, -2)) if m <= n else (xf.transpose(-1, -2) @ xf)
    dim = gram.shape[-1]
    idx = tf.arange(0, dim, dtype=tf.int64, device=x.device)
    eye = (idx.unsqueeze(1) == idx.unsqueeze(0)).float()
    diff = gram - eye
    return math.sqrt(float((diff * diff).sum().item()))


def test_muon_ns_epilogue_fusion_and_polar_express():
    M, N = 64, 64
    A_tf = tf.randn(M, N, dtype=tf.bfloat16, device="cuda", seed=11) * 0.1

    @tf.compile
    def ns_single_step_fused(X):
        # Classic NS iteration: A = X @ X^T; B = b*A + c*(A @ A); Y = a*X + (B @ X)
        A = X @ X.transpose(-1, -2)
        A2 = A @ A
        B = (-4.775 * A) + (2.0315 * A2)
        return (3.4445 * X) + (B @ X)

    out_fused = ns_single_step_fused(A_tf)
    expl = ns_single_step_fused.explain(A_tf)
    # 3 GEMMs cleanly absorb B = b*A + c*A^2 and Y = a*X + B@X into GEMM epilogues (3 kernels total)
    assert expl.num_kernels <= 3, (
        f"Expected NS step to fuse into <= 3 GEMM kernels, got {expl.num_kernels}"
    )

    X_f = A_tf.float()
    Af = X_f @ X_f.transpose(-1, -2)
    Bf = (-4.775 * Af) + (2.0315 * (Af @ Af))
    ref = (3.4445 * X_f) + (Bf @ X_f)
    assert _max_diff(out_fused, ref) <= 2e-2

    # Polar Express 3-step achieves significantly lower orthogonality error than standard Muon 3-step
    idx_d = tf.arange(0, 64, dtype=tf.int64, device="cuda")
    eye64 = (idx_d.unsqueeze(1) == idx_d.unsqueeze(0)).float()
    # Conditioned matrix with singular values well inside [0.1, 1.0] after ||G||_F normalization
    g_cond = (eye64 + tf.randn(64, 64, dtype=tf.float32, device="cuda", seed=23) * 0.015).bfloat16()
    ns_muon3 = optim.newton_schulz(g_cond, steps=3, polar_express=False)
    ns_polar3 = optim.newton_schulz(g_cond, steps=3, polar_express=True)
    err_muon3 = _frobenius_orth_err(ns_muon3)
    err_polar3 = _frobenius_orth_err(ns_polar3)
    assert err_polar3 < err_muon3, (
        f"Polar Express 3-step orth error ({err_polar3:.4f}) should be < Muon 3-step ({err_muon3:.4f})"
    )
    assert err_polar3 < 0.25

    # Muon(..., ns_steps=3) auto-activates Polar Express and converges cleanly
    w = tf.randn(32, 32, dtype=tf.bfloat16, device="cuda", seed=31)
    target = tf.randn(32, 32, dtype=tf.bfloat16, device="cuda", seed=32) * 0.2
    opt = optim.Muon([w], lr=0.25, momentum=0.9, ns_steps=3)
    init_loss = float(((w.float() - target.float()) ** 2).mean().item())
    for _ in range(20):
        w.grad = (w.float() - target.float()).bfloat16()
        opt.step()
    final_loss = float(((w.float() - target.float()) ** 2).mean().item())
    assert final_loss < init_loss * 0.25


def test_unblocked_fused_bucket_kahan_sr_and_low_bit_states():
    # 1. AdamW: fused_bucket + kahan, fused_bucket + stochastic_rounding, bf16 states, uint8 states
    configs: list[dict[str, Any]] = [
        dict(fused_bucket=True, kahan=True, stochastic_rounding=False, state_dtype=tf.float32),
        dict(fused_bucket=True, kahan=False, stochastic_rounding=True, state_dtype=tf.float32),
        dict(fused_bucket=True, kahan=False, stochastic_rounding=True, state_dtype="bfloat16"),
        dict(fused_bucket=True, kahan=False, stochastic_rounding=False, state_dtype="uint8"),
        dict(fused_bucket=False, kahan=False, stochastic_rounding=False, state_dtype="uint8"),
    ]
    for idx, cfg in enumerate(configs):
        p1 = tf.randn(64, 64, dtype=tf.bfloat16, device="cuda", seed=100 + idx)
        p2 = tf.randn(64, dtype=tf.bfloat16, device="cuda", seed=200 + idx)
        t1 = tf.zeros_like(p1)
        t2 = tf.zeros_like(p2)
        opt = optim.AdamW([p1, p2], lr=5e-2, weight_decay=0.0, **cfg)
        ptrs = (p1.data_ptr(), p2.data_ptr())
        loss0 = float(((p1.float() - t1.float()) ** 2).mean().item()) + float(
            ((p2.float() - t2.float()) ** 2).mean().item()
        )
        for _ in range(10):
            p1.grad = (2.0 * (p1.float() - t1.float())).bfloat16()
            p2.grad = (2.0 * (p2.float() - t2.float())).bfloat16()
            opt.step()
        assert (p1.data_ptr(), p2.data_ptr()) == ptrs
        loss1 = float(((p1.float() - t1.float()) ** 2).mean().item()) + float(
            ((p2.float() - t2.float()) ** 2).mean().item()
        )
        assert loss1 < loss0 * 0.65, f"AdamW config {cfg} failed to decrease loss: {loss0} -> {loss1}"

        if str(cfg["state_dtype"]) == "uint8":
            assert opt.state[p1]["exp_avg"].dtype == tf.uint8
            if cfg["fused_bucket"]:
                assert opt._buckets[0].flat_exp_avg_scale is not None
            else:
                assert "exp_avg_scale" in opt.state[p1]

    # 2. Muon: fused_bucket + kahan + bf16 state, plus 8-bit uint8 momentum state
    m_configs: list[dict[str, Any]] = [
        dict(fused_bucket=True, kahan=True, state_dtype="bfloat16", ns_steps=3),
        dict(fused_bucket=True, stochastic_rounding=True, state_dtype="uint8", ns_steps=3),
    ]
    for m_cfg in m_configs:
        w = tf.randn(64, 64, dtype=tf.bfloat16, device="cuda", seed=303)
        w_ptr = w.data_ptr()
        opt_m = optim.Muon([w], lr=0.25, momentum=0.9, **m_cfg)
        norm0 = float((w.float() * w.float()).sum().item())
        for _ in range(15):
            w.grad = w
            opt_m.step()
        assert w.data_ptr() == w_ptr
        norm1 = float((w.float() * w.float()).sum().item())
        assert norm1 < norm0 * 0.65, f"Muon config {m_cfg} failed: {norm0} -> {norm1}"


def test_cudagraph_capturable_adamw_muon_closed_loop():
    x = tf.randn(32, 64, dtype=tf.bfloat16, device="cuda", seed=401)
    y_target = tf.randn(32, 64, dtype=tf.bfloat16, device="cuda", seed=402) * 0.3

    w_muon = tf.randn(64, 64, dtype=tf.bfloat16, device="cuda", seed=403)
    w_muon.requires_grad = True
    b_adam = tf.zeros(64, dtype=tf.bfloat16, device="cuda")
    b_adam.requires_grad = True

    opt_muon = optim.Muon([w_muon], lr=0.25, ns_steps=3, capturable=True)
    opt_adam = optim.AdamW([b_adam], lr=0.25, capturable=True)
    sched_muon = optim.lr_scheduler.CosineAnnealingLR(opt_muon, T_max=40, eta_min=0.05)
    sched_adam = optim.lr_scheduler.CosineAnnealingLR(opt_adam, T_max=40, eta_min=0.05)

    loss_buf = tf.zeros((1,), dtype=tf.float32, device="cuda")

    def train_step():
        opt_muon.zero_grad(set_to_none=False)
        opt_adam.zero_grad(set_to_none=False)
        pred = F.linear(x, w_muon, b_adam)
        diff = (pred - y_target).float()
        loss = (diff * diff).mean()
        loss_buf.copy_(loss.reshape(1))
        loss.backward()
        optim.clip_grad_norm_([w_muon, b_adam], max_norm=5.0)
        opt_muon.step()
        opt_adam.step()

    # Warmup eagerly before CUDAGraph capture so step buffers / CUDA allocator settle
    for _ in range(2):
        train_step()
    tf.cuda.synchronize()
    initial_loss = float(loss_buf.item())

    pool = tf.cuda.graph_pool_handle()
    tf.cuda.empty_cache()
    mem_before = tf.cuda.memory_stats()["allocated_bytes"]

    g = tf.cuda.CUDAGraph(pool=pool)
    with tf.cuda.graph(g, pool=pool):
        train_step()
    tf.cuda.synchronize()
    mem_after_capture = tf.cuda.memory_stats()["allocated_bytes"]

    losses = []
    for _ in range(28):
        g.replay()
        sched_muon.step()
        sched_adam.step()
        losses.append(float(loss_buf.item()))

    tf.cuda.synchronize()
    mem_after_replay = tf.cuda.memory_stats()["allocated_bytes"]

    assert losses[-1] < initial_loss * 0.65, f"Expected captured loop loss drop: {initial_loss} -> {losses}"
    # Verify device LR was mutated in-place (scheduler updated device tensor without recapture)
    assert opt_muon._group_lr_tensors[0] is not None and opt_muon._group_lr_tensors[0].item() < 0.25
    assert opt_adam._group_lr_tensors[0] is not None and opt_adam._group_lr_tensors[0].item() < 0.25
    # Verify replay allocates 0 additional MB on top of graph capture
    assert (mem_after_replay - mem_after_capture) <= 64 * 1024


def test_native_fp8_tensor_core_gemm_pointwise_and_dlpack():
    # 1. Dtype aliases, roundtrip cast, item(), tolist(), DLPack roundtrip
    vals = [-12.5, -1.25, -0.5, 0.0, 0.25, 1.5, 6.0, 448.0]
    t_cpu = tf.tensor(vals, dtype=tf.float32, device="cpu")
    t_e4m3_cpu = t_cpu.float8_e4m3fn()
    t_e5m2_cpu = t_cpu.float8_e5m2()
    assert t_e4m3_cpu.dtype == tf.float8_e4m3fn
    assert t_e5m2_cpu.dtype == tf.float8_e5m2
    assert t_e4m3_cpu.dtype.itemsize == 1
    assert t_e5m2_cpu.dtype.is_floating_point
    assert [round(x, 3) for x in t_e4m3_cpu.tolist()] == [-12.0, -1.25, -0.5, 0.0, 0.25, 1.5, 6.0, 448.0]
    assert max(abs(float(x) - float(y)) for x, y in zip(t_e5m2_cpu.tolist(), vals)) <= 2.5

    # CUDA cast roundtrip + pointwise + reduction
    a_f32 = tf.randn(64, 128, dtype=tf.float32, device="cuda", seed=501) * 0.5
    b_f32 = tf.randn(128, 96, dtype=tf.float32, device="cuda", seed=502) * 0.5
    a_e4m3 = a_f32.float8_e4m3fn()
    b_e4m3 = b_f32.float8_e4m3fn()
    b_e5m2 = b_f32.float8_e5m2()
    assert a_e4m3.dtype == tf.float8_e4m3fn
    assert b_e5m2.dtype == tf.float8_e5m2

    # DLPack roundtrip on GPU FP8 tensor
    cap = a_e4m3.__dlpack__()
    a_dl = tf.from_dlpack(cap)
    assert a_dl.dtype == tf.float8_e4m3fn
    assert a_dl.shape == a_e4m3.shape
    assert _max_diff(a_dl, a_e4m3) == 0.0

    # Compiled pointwise + reduction on FP8
    @tf.compile
    def fp8_pointwise(x):
        return (x * 2.0 + 0.5).sum(dim=-1)

    pw_out = fp8_pointwise(a_e4m3)
    pw_ref = ((a_e4m3.float() * 2.0 + 0.5).float8_e4m3fn().float()).sum(dim=-1).float8_e4m3fn()
    assert _max_diff(pw_out, pw_ref) <= 2.0

    # 2. Native FP8 Tensor Core Matmul (e4m3 x e4m3 -> bf16, and mixed e4m3 x e5m2 -> bf16)
    c_e4 = tf.matmul(a_e4m3, b_e4m3, out_dtype=tf.bfloat16)
    assert c_e4.dtype == tf.bfloat16
    c_ref_e4 = tf.matmul(a_e4m3.float(), b_e4m3.float(), out_dtype=tf.bfloat16)
    assert _max_diff(c_e4, c_ref_e4) <= 0.15

    c_mixed = tf.matmul(a_e4m3, b_e5m2, out_dtype=tf.bfloat16)
    c_ref_mix = tf.matmul(a_e4m3.float(), b_e5m2.float(), out_dtype=tf.bfloat16)
    assert _max_diff(c_mixed, c_ref_mix) <= 0.25

    # F.linear with FP8 activation/weight + BF16 bias -> BF16
    w_e4m3 = tf.randn(96, 128, dtype=tf.float32, device="cuda", seed=503).float8_e4m3fn()
    bias_bf = tf.randn(96, dtype=tf.bfloat16, device="cuda", seed=504)
    lin_fp8 = F.linear(a_e4m3, w_e4m3, bias=bias_bf, out_dtype=tf.bfloat16)
    lin_ref = F.linear(a_e4m3.float(), w_e4m3.float(), bias=bias_bf.float(), out_dtype=tf.bfloat16)
    assert lin_fp8.dtype == tf.bfloat16
    assert _max_diff(lin_fp8, lin_ref) <= 0.15

    # 3. Native FP8 GroupedMatmul
    T, K, N, E, top_k, block_m = 64, 128, 64, 4, 2, 16
    x_g_f32 = tf.randn(T, K, dtype=tf.float32, device="cuda", seed=505) * 0.5
    w_g_f32 = tf.randn(E, K, N, dtype=tf.float32, device="cuda", seed=506) * 0.5
    logits = tf.randn(T, E, dtype=tf.float32, device="cuda", seed=507)
    _, topk_ids = tf.topk(logits, top_k, dim=-1)
    sorted_ids, _, exp_offs, tile_e, tile_m, n_tiles = tf.moe_align_sort(topk_ids, E, block_m)

    gmm_fp8 = tf.grouped_matmul(
        x_g_f32.float8_e4m3fn(),
        w_g_f32.float8_e4m3fn(),
        sorted_ids,
        exp_offs,
        tile_e,
        tile_m,
        n_tiles,
        transpose_b=False,
        input_mode="indirect_token_slot",
        gather_k=top_k,
        block_m=block_m,
        out_dtype=tf.bfloat16,
    )
    gmm_ref = tf.grouped_matmul(
        x_g_f32.float8_e4m3fn().float(),
        w_g_f32.float8_e4m3fn().float(),
        sorted_ids,
        exp_offs,
        tile_e,
        tile_m,
        n_tiles,
        transpose_b=False,
        input_mode="indirect_token_slot",
        gather_k=top_k,
        block_m=block_m,
        out_dtype=tf.bfloat16,
    )
    assert gmm_fp8.dtype == tf.bfloat16
    assert _max_diff(gmm_fp8, gmm_ref) <= 0.15
