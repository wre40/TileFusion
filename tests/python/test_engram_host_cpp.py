"""Roadmap 5 (Phase E) Production C++23 HostSparseTable, PinnedStagingRing & CPU-First Dedup Tests."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any
import pytest

import tilefusion as tf
from tilefusion import _tilefusion as _C
from tilefusion._typing import SparseOptimKindLike, SparseStateDTypeLike
import tilefusion.nn.functional as F
import tilefusion.optim as optim
from tilefusion.nn.engram import (
    DeviceMemoryTable,
    Engram,
    HostOffloadMemoryTable,
    MultiHeadNGramHasher,
    SparseHostAdamW,
    prepare_engram_prefetch,
)

pytestmark = pytest.mark.skipif(not tf.cuda.is_available(), reason="CUDA backend required")


@dataclass
class ForwardContext:
    mode: str = "packed_train"
    positions: tf.Tensor | None = None
    doc_ids: tf.Tensor | None = None
    cpu_token_ids: tf.Tensor | None = None
    cpu_doc_ids: tf.Tensor | None = None
    batch_slots: tf.Tensor | None = None
    state_cache: Any = None
    engram_anchors: dict[str, tf.Tensor] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _max_diff(a: tf.Tensor, b: tf.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def _leaf(t: tf.Tensor) -> tf.Tensor:
    out = t.clone()
    out.requires_grad = True
    return out


# ---------------------------------------------------------------------------
# 1. C++23 Primitives: host_hash_dedup, dedup_indices, host_gather_rows
# ---------------------------------------------------------------------------


def test_cpp_hash_dedup_and_gather_parity():
    V = 128
    B, S = 4, 32
    hasher = MultiHeadNGramHasher(
        V, ngram_orders=(2, 3), num_heads=4, table_sizes=(131, 137), device="cpu"
    )
    toks_cpu = tf.randint(0, V, (B, S), dtype=tf.int32, device="cpu")
    docs_cpu = tf.tensor(
        [[0] * 12 + [1] * 16 + [-1] * 4 for _ in range(B)], dtype=tf.int32, device="cpu"
    )

    ref_idx = hasher(
        toks_cpu, ctx=ForwardContext(mode="packed_train", positions=toks_cpu, doc_ids=docs_cpu)
    )
    lut_cpu, mult_cpu, bias_cpu, prime_cpu, off_cpu = hasher._get_cpu_hash_params()
    plan = _C.host_hash_dedup(
        toks_cpu,
        lut_cpu,
        mult_cpu,
        bias_cpu,
        prime_cpu,
        off_cpu,
        list(hasher.ngram_orders),
        cpu_doc_ids=docs_cpu,
    )
    assert plan.total_indices == B * S * hasher.total_heads
    assert plan.num_unique <= plan.total_indices
    assert plan.unique_ids.dtype == tf.int64
    assert plan.inverse_map.dtype == tf.int32

    reconstructed = tf.gather(plan.unique_ids.cuda(), 0, plan.inverse_map.cuda().to(tf.int64))
    assert reconstructed.tolist() == ref_idx.reshape(-1).tolist()

    # dedup_indices on arbitrary CPU indices
    raw = tf.tensor([5, 10, 5, 2, 10, 5, 7, 2], dtype=tf.int64, device="cpu")
    dplan = _C.dedup_indices(raw, 64)
    assert dplan.num_unique == 4
    assert (
        tf.gather(dplan.unique_ids.cuda(), 0, dplan.inverse_map.cuda().to(tf.int64)).tolist()
        == raw.tolist()
    )

    # host_gather_rows parity
    tbl = tf.randn(hasher.total_slots, 16, dtype=tf.float16, device="cpu", seed=17)
    dst = tf.empty((plan.num_unique, 16), dtype=tf.float16, device="cpu")
    _C.host_gather_rows(tbl, plan.unique_ids, dst)
    ref_rows = tf.gather(tbl.cuda(), 0, plan.unique_ids.cuda())
    assert _max_diff(dst.cuda(), ref_rows) == 0.0


# ---------------------------------------------------------------------------
# 2. CPU-First Dedup + GPU ScatterAdd Backward (Zero .item() Sync) Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [tf.float32, tf.float16, tf.bfloat16])
def test_cpu_first_dedup_forward_backward_parity(dtype: tf.DType):
    tf.manual_seed(900)
    B, S, V, H = 2, 16, 64, 32
    ngram_orders = (2, 3)
    num_heads = 4
    head_dim = 16

    eng_dev = Engram(
        V,
        H,
        ngram_orders=ngram_orders,
        num_heads=num_heads,
        head_dim=head_dim,
        table_sizes=(71, 73),
        memory_backend="device",
        dtype=dtype,
        device="cuda",
    )
    assert isinstance(eng_dev.table, DeviceMemoryTable)
    w_init = eng_dev.table.weight.detach().clone()

    host_table = HostOffloadMemoryTable(
        eng_dev.hasher.total_slots,
        head_dim,
        dtype=dtype,
        requires_grad=True,
        weight=w_init,
        staging_capacity=256,
    )
    # Pageable host memory: MUST NOT pin the whole table!
    assert host_table.host_table.device.is_cpu
    assert not host_table.host_table.is_pinned

    eng_host = Engram(
        V,
        H,
        ngram_orders=ngram_orders,
        num_heads=num_heads,
        head_dim=head_dim,
        table_sizes=(71, 73),
        table=host_table,
        dtype=dtype,
        device="cuda",
    )
    with tf.no_grad():
        eng_host.w_k.weight.copy_(eng_dev.w_k.weight)
        eng_host.w_v.weight.copy_(eng_dev.w_v.weight)
        eng_host.q_norm_weight.copy_(eng_dev.q_norm_weight)
        eng_host.k_norm_weight.copy_(eng_dev.k_norm_weight)
        eng_host.conv_weight.copy_(eng_dev.conv_weight)
        eng_host.conv_bias.copy_(eng_dev.conv_bias)

    try:
        h0 = tf.randn(B, S, H, dtype=dtype, device="cuda", seed=501)
        toks_cpu = tf.randint(0, V, (B, S), dtype=tf.int32, device="cpu")
        toks_gpu = toks_cpu.cuda()
        docs_cpu = tf.tensor(
            [[0] * 7 + [1] * 7 + [-1] * 2, [0] * 10 + [1] * 6], dtype=tf.int32, device="cpu"
        )
        docs_gpu = docs_cpu.cuda()
        dy = tf.randn(B, S, H, dtype=dtype, device="cuda", seed=502)

        h_dev = _leaf(h0)
        ctx_d = ForwardContext(mode="packed_train", positions=toks_gpu, doc_ids=docs_gpu)
        out_dev = eng_dev(h_dev, toks_gpu, ctx_d)
        (out_dev * dy).sum().backward()

        h_host = _leaf(h0)
        ctx_h = ForwardContext(
            mode="packed_train",
            positions=toks_gpu,
            doc_ids=docs_gpu,
            cpu_token_ids=toks_cpu,
            cpu_doc_ids=docs_cpu,
        )
        eng_host.prefetch_begin(toks_gpu, ctx_h)
        out_host = eng_host(h_host, toks_gpu, ctx_h)
        (out_host * dy).sum().backward()

        tol = 1e-4 if dtype == tf.float32 else 2e-2
        assert _max_diff(out_dev, out_host) < tol
        assert h_dev.grad is not None and h_host.grad is not None
        assert eng_dev.w_k.weight.grad is not None and eng_host.w_k.weight.grad is not None
        assert eng_dev.w_v.weight.grad is not None and eng_host.w_v.weight.grad is not None
        assert _max_diff(h_dev.grad, h_host.grad) < tol
        assert _max_diff(eng_dev.w_k.weight.grad, eng_host.w_k.weight.grad) < tol
        assert _max_diff(eng_dev.w_v.weight.grad, eng_host.w_v.weight.grad) < tol

        batches = host_table.pop_pending_sparse_grads()
        assert len(batches) == 1
        u_idx, u_grad_rows = batches[0]
        assert eng_dev.table.weight.grad is not None
        dense_dev_grad = eng_dev.table.weight.grad.float().tolist()
        grad_tol = 1e-4 if dtype == tf.float32 else 5e-2
        for r_id, g_vec in zip(u_idx, u_grad_rows):
            for c in range(head_dim):
                assert abs(g_vec[c] - dense_dev_grad[r_id][c]) < grad_tol
    finally:
        host_table.close()


# ---------------------------------------------------------------------------
# 3. Steady-State Zero Staging Reallocation (PinnedStagingRing)
# ---------------------------------------------------------------------------


def test_steady_state_zero_staging_realloc():
    tf.manual_seed(900)
    B, S, V, H = 2, 16, 64, 32
    eng = Engram(
        V,
        H,
        ngram_orders=(2, 3),
        num_heads=4,
        head_dim=16,
        table_sizes=(67, 71),
        memory_backend="host_offload",
        dtype=tf.float16,
        device="cuda",
    )
    table = eng.table
    assert isinstance(table, HostOffloadMemoryTable)
    try:
        opt = SparseHostAdamW(eng, lr=1e-2)
        h = tf.randn(B, S, H, dtype=tf.float16, device="cuda", seed=601)
        toks_cpu = tf.randint(0, V, (B, S), dtype=tf.int32, device="cpu")
        toks_gpu = toks_cpu.cuda()

        # Warmup 1 step (covers preallocation or initial sizing)
        ctx0 = ForwardContext(mode="packed_train", positions=toks_gpu, cpu_token_ids=toks_cpu)
        eng.prefetch_begin(toks_gpu, ctx0)
        out0 = eng(h, toks_gpu, ctx0)
        (out0 * out0).mean().backward()
        opt.step()

        alloc_after_warmup = table.staging_alloc_count
        realloc_after_warmup = table.staging_realloc_count

        # Steady-state loop must trigger ZERO staging reallocations / cuMemHostAlloc calls!
        for step in range(8):
            opt.zero_grad()
            ctx = ForwardContext(mode="packed_train", positions=toks_gpu, cpu_token_ids=toks_cpu)
            eng.prefetch_begin(toks_gpu, ctx)
            out = eng(h, toks_gpu, ctx)
            (out * out).mean().backward()
            opt.step()
            assert table.staging_alloc_count == alloc_after_warmup, f"step {step} reallocated"
            assert table.staging_realloc_count == realloc_after_warmup, f"step {step} reallocated"
    finally:
        table.close()


# ---------------------------------------------------------------------------
# 4. Sparse Optimizer Variants: f32/bf16/i8, Lazy WD/BC, SR, Adagrad
# ---------------------------------------------------------------------------


def test_lazy_weight_decay_and_bias_correction_exact():
    # 1) With beta1=0 (no momentum drift on zero-grad gaps), lazy WD + lazy BC2 matches
    #    true dense AdamW with zero grads on gap steps!
    # 2) With beta1=0.9, lazy WD + lazy m/v decay matches exact lazy sparse AdamW formula,
    #    and untouched rows remain bitwise identical.
    num_slots, dim = 16, 8
    w0 = tf.randn(num_slots, dim, dtype=tf.float32, device="cpu", seed=701)

    for b1 in (0.0, 0.9):
        tbl = HostOffloadMemoryTable(num_slots, dim, dtype=tf.float32, weight=w0)
        try:
            lr, b2, eps, wd = 0.05, 0.999, 1e-8, 0.1
            cfg = _C.SparseHostOptimConfig(
                optimizer_kind="adamw",
                state_dtype="f32",
                lr=lr,
                beta1=b1,
                beta2=b2,
                eps=eps,
                weight_decay=wd,
                accumulate_only=False,
                apply_immediately=False,
            )

            w_ref = w0.tolist()
            m_ref = [[0.0] * dim for _ in range(num_slots)]
            v_ref = [[0.0] * dim for _ in range(num_slots)]
            last_step_ref = [0] * num_slots

            def lazy_sparse_ref(step_t: int, row_grads: dict[int, list[float]]) -> None:
                bc1 = 1.0 - (b1 ** step_t)
                bc2 = 1.0 - (b2 ** step_t)
                ss = lr / bc1
                inv_bc2 = 1.0 / math.sqrt(bc2)
                for r, g_vec in row_grads.items():
                    prev = last_step_ref[r]
                    delta = step_t - prev if step_t > prev else 1
                    wd_fac = (1.0 - lr * wd) ** delta
                    m_dec = (b1 ** (delta - 1)) if (prev > 0 and delta > 1) else 1.0
                    v_dec = (b2 ** (delta - 1)) if (prev > 0 and delta > 1) else 1.0
                    for j in range(dim):
                        g = g_vec[j]
                        m = b1 * (m_ref[r][j] * m_dec) + (1.0 - b1) * g
                        v = b2 * (v_ref[r][j] * v_dec) + (1.0 - b2) * g * g
                        m_ref[r][j] = m
                        v_ref[r][j] = v
                        w = w_ref[r][j] * wd_fac
                        w_ref[r][j] = w - ss * (m / (math.sqrt(v) * inv_bc2 + eps))
                    last_step_ref[r] = step_t

            schedule = [
                (1, [0, 1], [[0.3] * dim, [-0.5] * dim]),
                (2, [2, 3], [[0.2] * dim, [0.4] * dim]),
                (3, [2, 3], [[-0.1] * dim, [0.7] * dim]),
                (4, [0, 1], [[0.6] * dim, [-0.2] * dim]),  # rows 0,1 missed steps 2 and 3!
            ]
            for step_t, rids, g_rows in schedule:
                r_t = tf.tensor(rids, dtype=tf.int64, device="cpu")
                g_t = tf.tensor(g_rows, dtype=tf.float32, device="cpu")
                touched = tbl._cpp_table.sparse_optim_step_(r_t, g_t, cfg, step_t)
                assert touched == len(rids)
                lazy_sparse_ref(step_t, {r: g for r, g in zip(rids, g_rows)})

            w_cpp = tbl.host_table.tolist()
            for r in range(4):
                for j in range(dim):
                    assert abs(w_cpp[r][j] - w_ref[r][j]) < 1e-5, f"mismatch at ({r}, {j})"

            w0_list = w0.tolist()
            for r in range(4, num_slots):
                assert w_cpp[r] == w0_list[r]
        finally:
            tbl.close()


@pytest.mark.parametrize("state_dtype", ["f32", "bf16", "i8"])
@pytest.mark.parametrize("optimizer_kind", ["adamw", "adagrad"])
def test_sparse_state_dtypes_and_optimizers_convergence(
    state_dtype: SparseStateDTypeLike, optimizer_kind: SparseOptimKindLike
):
    tf.manual_seed(709)
    B, S, V, H = 2, 8, 48, 32
    eng = Engram(
        V,
        H,
        ngram_orders=(2, 3),
        num_heads=4,
        head_dim=8,
        table_sizes=(67, 71),
        memory_backend="host_offload",
        dtype=tf.bfloat16,
        device="cuda",
    )
    table = eng.table
    assert isinstance(table, HostOffloadMemoryTable)
    try:
        before_rows = table.host_table.tolist()
        gpu_opt = optim.AdamW(eng.parameters(), lr=1e-2)
        host_opt = SparseHostAdamW(
            eng,
            lr=5e-2,
            weight_decay=0.01,
            state_dtype=state_dtype,
            optimizer_kind=optimizer_kind,
            stochastic_rounding=(state_dtype == "bf16"),
        )
        h = tf.randn(B, S, H, dtype=tf.bfloat16, device="cuda", seed=710)
        toks_cpu = tf.tensor(
            [[1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 9, 10, 11, 12]],
            dtype=tf.int32,
            device="cpu",
        )
        toks_gpu = toks_cpu.cuda()
        target = tf.randn(B, S, H, dtype=tf.bfloat16, device="cuda", seed=711)
        touched_expected = set(int(i) for i in eng.hasher(toks_cpu).reshape(-1).tolist())

        losses: list[float] = []
        for _ in range(12):
            gpu_opt.zero_grad()
            host_opt.zero_grad()
            ctx = ForwardContext(mode="packed_train", positions=toks_gpu, cpu_token_ids=toks_cpu)
            eng.prefetch_begin(toks_gpu, ctx)
            out = eng(h, toks_gpu, ctx)
            diff = (out - target).float()
            loss = (diff * diff).mean()
            loss.backward()
            gpu_opt.step()
            touched = host_opt.step()
            assert touched == len(touched_expected)
            losses.append(float(loss.item()))

        assert losses[-1] < losses[0] * 0.65, f"Did not converge ({state_dtype}/{optimizer_kind}): {losses}"
        after_rows = table.host_table.tolist()
        for r in range(table.num_slots):
            if r not in touched_expected:
                assert after_rows[r] == before_rows[r]
    finally:
        table.close()


def test_bf16_stochastic_rounding_avoids_stagnation():
    # With tiny updates (~1e-4) on bf16 weights (~1.0), deterministic RTNE stalls to 0,
    # while stochastic rounding moves weights in expectation!
    num_slots, dim = 4, 64
    w_init = tf.ones((num_slots, dim), dtype=tf.bfloat16, device="cpu")
    tbl_det = HostOffloadMemoryTable(num_slots, dim, dtype=tf.bfloat16, weight=w_init)
    tbl_sr = HostOffloadMemoryTable(num_slots, dim, dtype=tf.bfloat16, weight=w_init)
    try:
        cfg_det = _C.SparseHostOptimConfig(
            optimizer_kind="adamw", state_dtype="f32", lr=1e-4, stochastic_rounding=False
        )
        cfg_sr = _C.SparseHostOptimConfig(
            optimizer_kind="adamw", state_dtype="f32", lr=1e-4, stochastic_rounding=True, seed=12345
        )
        rids = tf.tensor([0, 1], dtype=tf.int64, device="cpu")
        grads = tf.ones((2, dim), dtype=tf.float32, device="cpu")
        for step in range(1, 21):
            tbl_det._cpp_table.sparse_optim_step_(rids, grads, cfg_det, step)
            tbl_sr._cpp_table.sparse_optim_step_(rids, grads, cfg_sr, step)

        det_mean = float(tbl_det.host_table[:2].cuda().float().mean().item())
        sr_mean = float(tbl_sr.host_table[:2].cuda().float().mean().item())
        assert det_mean == 1.0  # RTNE stalled completely
        assert sr_mean < 0.999  # Stochastic rounding accumulated negative updates!
    finally:
        tbl_det.close()
        tbl_sr.close()


# ---------------------------------------------------------------------------
# 5. Gradient Accumulation & Layerwise Async Step
# ---------------------------------------------------------------------------


def test_grad_accum_and_layerwise_async_step():
    tf.manual_seed(800)
    B, S, V, H = 2, 8, 48, 32

    # Part A: Gradient Accumulation across 2 microbatches matches single summed step
    eng1 = Engram(
        V, H, ngram_orders=(2, 3), num_heads=4, head_dim=8, table_sizes=(67, 71),
        memory_backend="host_offload", dtype=tf.float32, device="cuda",
    )
    t1 = eng1.table
    assert isinstance(t1, HostOffloadMemoryTable)
    try:
        opt1 = SparseHostAdamW(eng1, lr=2e-2)
        h = tf.randn(B, S, H, dtype=tf.float32, device="cuda", seed=801)
        toks1_cpu = tf.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [2, 3, 4, 5, 6, 7, 8, 9]], dtype=tf.int32, device="cpu")
        toks2_cpu = tf.tensor([[9, 10, 11, 12, 1, 2, 3, 4], [1, 3, 5, 7, 9, 11, 13, 15]], dtype=tf.int32, device="cpu")

        opt1.zero_grad()
        for tc in (toks1_cpu, toks2_cpu):
            tg = tc.cuda()
            ctx = ForwardContext(mode="packed_train", positions=tg, cpu_token_ids=tc)
            eng1.prefetch_begin(tg, ctx)
            out = eng1(h, tg, ctx)
            (out * out).mean().backward()
        touched = opt1.step()
        expected_u = len(
            set(int(i) for i in eng1.hasher(toks1_cpu).reshape(-1).tolist())
            | set(int(i) for i in eng1.hasher(toks2_cpu).reshape(-1).tolist())
        )
        assert touched == expected_u
        assert opt1.last_touched_rows == expected_u
    finally:
        t1.close()

    # Part B: layerwise_async_step overlaps background update during backward
    eng2 = Engram(
        V, H, ngram_orders=(2, 3), num_heads=4, head_dim=8, table_sizes=(67, 71),
        memory_backend="host_offload", dtype=tf.float32, device="cuda",
    )
    t2 = eng2.table
    assert isinstance(t2, HostOffloadMemoryTable)
    try:
        before = t2.host_table.tolist()
        gpu_opt = optim.AdamW(eng2.parameters(), lr=1e-2)
        host_opt = SparseHostAdamW(eng2, lr=5e-2, layerwise_async_step=True)
        h = tf.randn(B, S, H, dtype=tf.float32, device="cuda", seed=802)
        tf.manual_seed(804)
        toks_cpu = tf.randint(0, V, (B, S), dtype=tf.int32, device="cpu")
        toks_gpu = toks_cpu.cuda()
        target = tf.randn(B, S, H, dtype=tf.float32, device="cuda", seed=803)

        losses: list[float] = []
        for _ in range(10):
            gpu_opt.zero_grad()
            host_opt.zero_grad()
            ctx = ForwardContext(mode="packed_train", positions=toks_gpu, cpu_token_ids=toks_cpu)
            eng2.prefetch_begin(toks_gpu, ctx)
            out = eng2(h, toks_gpu, ctx)
            diff = out - target
            loss = (diff * diff).mean()
            loss.backward()
            gpu_opt.step()
            touched = host_opt.step()
            assert touched > 0
            losses.append(float(loss.item()))

        assert losses[-1] < losses[0] * 0.6
        assert t2.host_table.tolist() != before
    finally:
        t2.close()


# ---------------------------------------------------------------------------
# 6. Hot-Row GPU L1 Cache (hot_cache_rows > 0) Hybrid L1/L2 Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_cpu_dedup", [False, True])
def test_hot_cache_rows_l1_l2_parity(use_cpu_dedup: bool):
    B, S, V, H = 2, 8, 64, 32
    ngram_orders = (2, 3)
    num_heads = 4
    head_dim = 8
    table_sizes = (67, 71)

    eng_dev = Engram(
        V,
        H,
        ngram_orders=ngram_orders,
        num_heads=num_heads,
        head_dim=head_dim,
        table_sizes=table_sizes,
        memory_backend="device",
        dtype=tf.float32,
        device="cuda",
    )
    assert isinstance(eng_dev.table, DeviceMemoryTable)
    w_init = eng_dev.table.weight.detach().clone()
    total_slots = eng_dev.hasher.total_slots
    hot_k = total_slots // 2

    host_table = HostOffloadMemoryTable(
        total_slots,
        head_dim,
        dtype=tf.float32,
        requires_grad=True,
        weight=w_init,
        hot_cache_rows=hot_k,
    )
    assert host_table.hot_table is not None
    assert host_table.host_table.shape == (total_slots - hot_k, head_dim)

    eng_hybrid = Engram(
        V,
        H,
        ngram_orders=ngram_orders,
        num_heads=num_heads,
        head_dim=head_dim,
        table_sizes=table_sizes,
        table=host_table,
        dtype=tf.float32,
        device="cuda",
    )
    with tf.no_grad():
        eng_hybrid.w_k.weight.copy_(eng_dev.w_k.weight)
        eng_hybrid.w_v.weight.copy_(eng_dev.w_v.weight)
        eng_hybrid.q_norm_weight.copy_(eng_dev.q_norm_weight)
        eng_hybrid.k_norm_weight.copy_(eng_dev.k_norm_weight)
        eng_hybrid.conv_weight.copy_(eng_dev.conv_weight)
        eng_hybrid.conv_bias.copy_(eng_dev.conv_bias)

    try:
        h0 = tf.randn(B, S, H, dtype=tf.float32, device="cuda", seed=901)
        toks_cpu = tf.randint(0, V, (B, S), dtype=tf.int32, device="cpu")
        toks_gpu = toks_cpu.cuda()
        dy = tf.randn(B, S, H, dtype=tf.float32, device="cuda", seed=902)

        h_d = _leaf(h0)
        out_d = eng_dev(h_d, toks_gpu)
        (out_d * dy).sum().backward()

        h_h = _leaf(h0)
        ctx_h = ForwardContext(
            mode="packed_train",
            positions=toks_gpu,
            cpu_token_ids=(toks_cpu if use_cpu_dedup else None),
        )
        eng_hybrid.prefetch_begin(toks_gpu, ctx_h)
        out_h = eng_hybrid(h_h, toks_gpu, ctx_h)
        (out_h * dy).sum().backward()

        assert _max_diff(out_d, out_h) < 1e-5
        assert h_d.grad is not None and h_h.grad is not None
        assert _max_diff(h_d.grad, h_h.grad) < 1e-4

        # Check hot L1 gradient [0, hot_k)
        dense_grad = eng_dev.table.weight.grad
        assert dense_grad is not None
        assert host_table.hot_table.weight is not None
        assert host_table.hot_table.weight.grad is not None
        assert _max_diff(host_table.hot_table.weight.grad, dense_grad[:hot_k]) < 1e-4

        # Check cold L2 gradient [hot_k, total_slots)
        dense_list = dense_grad.tolist()
        batches = host_table.pop_pending_sparse_grads()
        if batches:
            u_idx, u_grad_rows = batches[0]
            for r_id, g_vec in zip(u_idx, u_grad_rows):
                assert r_id >= hot_k
                for c in range(head_dim):
                    assert abs(g_vec[c] - dense_list[r_id][c]) < 1e-4
    finally:
        host_table.close()


# ---------------------------------------------------------------------------
# 7. RTX 4060 Micro-Benchmark: T=2048, H=8, D=32 (Millisecond-Class C++)
# ---------------------------------------------------------------------------


def test_rtx4060_microbenchmark_t2048_h8_d32(capsys):
    T = 2048
    H = 8
    D = 32
    V = 4096
    # Modest 32k total slots (~2 MB in f16) so 8GB RTX 4060 + host RAM stays tiny
    table_sizes = (4099,) * H  # 8 * 4099 = 32,792 slots

    hasher = MultiHeadNGramHasher(
        V, ngram_orders=(2, 3), num_heads=4, table_sizes=table_sizes, device="cpu"
    )
    assert hasher.total_heads == H
    tbl = _C.HostSparseTable.create(
        hasher.total_slots, D, dtype=tf.float16, requires_grad=True, staging_capacity=T * H
    )
    try:
        lut_cpu, mult_cpu, bias_cpu, prime_cpu, off_cpu = hasher._get_cpu_hash_params()
        toks_cpu = tf.randint(0, V, (1, T), dtype=tf.int32, device="cpu")
        dst_pinned = tf.empty((T * H, D), dtype=tf.float16, device="cpu", pin_memory=True)
        cfg = _C.SparseHostOptimConfig(
            optimizer_kind="adamw", state_dtype="f32", lr=1e-3, weight_decay=0.01
        )

        # Warmup
        plan = tbl.hash_dedup(
            toks_cpu, lut_cpu, mult_cpu, bias_cpu, prime_cpu, off_cpu, list(hasher.ngram_orders)
        )
        tbl.gather_rows(plan.unique_ids, dst_pinned)
        fake_grads = tf.ones((plan.num_unique, D), dtype=tf.float32, device="cpu")
        tbl.sparse_optim_step_(plan.unique_ids, fake_grads, cfg, 1)

        iters = 10
        t_dedup = 0.0
        t_gather = 0.0
        t_optim = 0.0
        for step in range(2, 2 + iters):
            t0 = time.perf_counter()
            plan = tbl.hash_dedup(
                toks_cpu, lut_cpu, mult_cpu, bias_cpu, prime_cpu, off_cpu, list(hasher.ngram_orders)
            )
            t1 = time.perf_counter()
            tbl.gather_rows(plan.unique_ids, dst_pinned)
            t2 = time.perf_counter()
            tbl.sparse_optim_step_(plan.unique_ids, fake_grads, cfg, step)
            t3 = time.perf_counter()

            t_dedup += (t1 - t0) * 1000.0
            t_gather += (t2 - t1) * 1000.0
            t_optim += (t3 - t2) * 1000.0

        avg_dedup = t_dedup / iters
        avg_gather = t_gather / iters
        avg_optim = t_optim / iters
        avg_total = avg_dedup + avg_gather + avg_optim

        with capsys.disabled():
            print(
                f"\n[Phase E Bench T={T}, H={H}, D={D}, U={plan.num_unique}/{T*H}] "
                f"hash_dedup={avg_dedup:.3f}ms, gather={avg_gather:.3f}ms, "
                f"sparse_adamw={avg_optim:.3f}ms, total={avg_total:.3f}ms "
                f"(workers={tbl.num_workers})"
            )

        assert avg_total < 50.0, f"Expected millisecond-level C++ HostSparseTable, got {avg_total:.2f}ms"
    finally:
        tbl.close()


# ---------------------------------------------------------------------------
# 8. @tf.compile CPU-First Dedup (Dynamic U) + Deferred Async Host Step
# ---------------------------------------------------------------------------


def test_zeros_like_dynamic_shape_in_compile():
    @tf.compile(dynamic={"x": 0})
    def make_zeros_sum(x: tf.Tensor) -> tf.Tensor:
        z = tf.zeros_like(x, dtype=tf.float32)
        return (z + 2.0).sum()

    for n in (5, 13, 29):
        x = tf.ones((n, 4), dtype=tf.bfloat16, device="cuda")
        out = make_zeros_sum(x)
        assert float(out.item()) == pytest.approx(float(n * 4 * 2), abs=1e-4)
    assert make_zeros_sum.compile_count() == 1


def test_compiled_cpu_first_dedup_parity_and_zero_recompile():
    from types import SimpleNamespace
    import tilefusion.nn as nn

    class _SimpleEngramBlock(nn.Module):
        def __init__(self, hidden_size: int, engram: Engram | None, dtype: tf.DType) -> None:
            super().__init__()
            self.engram = engram
            self.norm1 = nn.RMSNorm(hidden_size, dtype=dtype, device="cuda")
            self.attn = nn.Attention(
                hidden_size,
                num_heads=4,
                num_kv_heads=2,
                cache_mode="none",
                dtype=dtype,
                device="cuda",
            )
            self.norm2 = nn.RMSNorm(hidden_size, dtype=dtype, device="cuda")
            self.mlp = nn.SwiGLU(hidden_size, 64, bias=False, dtype=dtype, device="cuda")

        def forward(self, h: tf.Tensor, input_ids: tf.Tensor, ctx=None) -> tf.Tensor:
            if self.engram is not None:
                h = self.engram(h, input_ids, ctx)
            h = h + self.attn(self.norm1(h), ctx)
            return h + self.mlp(self.norm2(h), ctx)

    class _SimpleEngramLM(nn.Module):
        def __init__(
            self,
            *,
            vocab_size: int,
            hidden_size: int,
            num_layers: int,
            engram_layers: tuple[int, ...],
            ngram_orders: tuple[int, ...],
            engram_num_heads: int,
            engram_head_dim: int,
            dtype: tf.DType,
        ) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab_size, hidden_size, dtype=dtype, device="cuda")
            self.layers = nn.ModuleList(
                [
                    _SimpleEngramBlock(
                        hidden_size,
                        Engram(
                            vocab_size=vocab_size,
                            hidden_size=hidden_size,
                            ngram_orders=ngram_orders,
                            num_heads=engram_num_heads,
                            head_dim=engram_head_dim,
                            memory_backend="host_offload",
                            layer_key=f"layer_{i}.engram",
                            dtype=dtype,
                            device="cuda",
                        )
                        if i in engram_layers
                        else None,
                        dtype=dtype,
                    )
                    for i in range(num_layers)
                ]
            )
            self.norm = nn.RMSNorm(hidden_size, dtype=dtype, device="cuda")
            self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False, dtype=dtype, device="cuda")

        def forward_hidden(self, input_ids: tf.Tensor, ctx=None) -> tf.Tensor:
            h = self.embed(input_ids)
            for layer in self.layers:
                if layer.engram is not None:
                    layer.engram.prefetch_begin(input_ids, ctx)
            for layer in self.layers:
                h = layer(h, input_ids, ctx)
            return self.norm(h)

    def _make_ctx(*, cpu_token_ids=None, engram_anchors=None):
        return SimpleNamespace(
            mode="packed_train",
            state_cache=None,
            doc_ids=None,
            cpu_doc_ids=None,
            batch_slots=None,
            attn_mask=None,
            positions=None,
            adapter_scale=None,
            cpu_token_ids=cpu_token_ids,
            engram_anchors=engram_anchors,
            extra={},
        )

    tf.manual_seed(900)
    B, S, V, H = 2, 16, 64, 32
    m_eager = _SimpleEngramLM(
        vocab_size=V,
        hidden_size=H,
        num_layers=3,
        engram_layers=(0, 2),
        ngram_orders=(2, 3),
        engram_num_heads=4,
        engram_head_dim=8,
        dtype=tf.bfloat16,
    )
    m_comp = _SimpleEngramLM(
        vocab_size=V,
        hidden_size=H,
        num_layers=3,
        engram_layers=(0, 2),
        ngram_orders=(2, 3),
        engram_num_heads=4,
        engram_head_dim=8,
        dtype=tf.bfloat16,
    )
    m_comp.load_state_dict(m_eager.state_dict())

    e_tables: list[HostOffloadMemoryTable] = []
    for layer in m_eager.layers:
        if isinstance(layer.engram, Engram):
            assert isinstance(layer.engram.table, HostOffloadMemoryTable)
            e_tables.append(layer.engram.table)
    c_tables: list[HostOffloadMemoryTable] = []
    for layer in m_comp.layers:
        if isinstance(layer.engram, Engram):
            assert isinstance(layer.engram.table, HostOffloadMemoryTable)
            c_tables.append(layer.engram.table)

    try:
        gopt_e = optim.AdamW(m_eager.parameters(), lr=2e-3, fused_bucket=True)
        gopt_c = optim.AdamW(m_comp.parameters(), lr=2e-3, fused_bucket=True)
        hopt_e = SparseHostAdamW(m_eager, lr=2e-2, state_dtype="f32", layerwise_async_step=True)
        hopt_c = SparseHostAdamW(
            m_comp, lr=2e-2, state_dtype="f32", layerwise_async_step=True, defer_sync=False
        )
        gopt_e.zero_grad(set_to_none=False)
        gopt_c.zero_grad(set_to_none=False)

        @tf.compile(dynamic={"engram_anchors": 0})
        def compiled_train_step(
            inp: tf.Tensor,
            tgt: tf.Tensor,
            pos: tf.Tensor,
            engram_anchors: dict[str, tf.Tensor],
        ) -> tf.Tensor:
            ctx = _make_ctx(engram_anchors=engram_anchors)
            h_out = m_comp.forward_hidden(inp, ctx)
            loss = F.linear_cross_entropy(
                h_out.reshape(B * S, H), m_comp.lm_head.weight, tgt.reshape(B * S)
            )
            loss.backward()
            return loss

        # Use distinct repetition patterns each step so num_unique U differs across steps!
        batches = [
            tf.tensor([[1] * S, [2] * S], dtype=tf.int32, device="cpu"),
            tf.tensor([[i % 7 for i in range(S)], [10 + (i % 9) for i in range(S)]], dtype=tf.int32, device="cpu"),
            (tf.manual_seed(901), tf.randint(0, V, (B, S), dtype=tf.int32, device="cpu"))[1],
            (tf.manual_seed(902), tf.randint(0, V, (B, S), dtype=tf.int32, device="cpu"))[1],
        ]
        pos_gpu = tf.arange(0, S, dtype=tf.int32, device="cuda").reshape(1, S).expand(B, S).contiguous()

        reallocs_after_warmup = None
        for step_idx, x_cpu in enumerate(batches):
            x_gpu = x_cpu.cuda()
            y_gpu = x_cpu.cuda()

            gopt_e.zero_grad(set_to_none=False)
            hopt_e.zero_grad()
            ctx_e = _make_ctx(cpu_token_ids=x_cpu)
            h_e = m_eager.forward_hidden(x_gpu, ctx_e)
            loss_e = F.linear_cross_entropy(
                h_e.reshape(B * S, H), m_eager.lm_head.weight, y_gpu.reshape(B * S)
            )
            loss_e.backward()

            gopt_c.zero_grad(set_to_none=False)
            hopt_c.zero_grad()
            anchors = prepare_engram_prefetch(m_comp, x_cpu)
            loss_c = compiled_train_step(x_gpu, y_gpu, pos_gpu, anchors)

            assert float(loss_c.item()) == pytest.approx(float(loss_e.item()), abs=2e-2)
            for pe, pc in zip(m_eager.parameters(), m_comp.parameters()):
                assert pe.grad is not None and pc.grad is not None
                assert _max_diff(pe.grad, pc.grad) < 5e-2

            gopt_e.step()
            gopt_c.step()
            touched_e = hopt_e.step()
            touched_c = hopt_c.step()
            assert touched_e == touched_c and touched_c > 0

            if step_idx == 1:
                reallocs_after_warmup = [t.staging_realloc_count for t in c_tables]

        assert compiled_train_step.compile_count() == 1
        assert [t.staging_realloc_count for t in c_tables] == reallocs_after_warmup
        for et, ct in zip(e_tables, c_tables):
            # After 4 optimizer steps, bfloat16 rounding can put max_diff 1 ULP past 5e-2 (e.g. 0.050048828125).
            assert _max_diff(et.host_table.cuda(), ct.host_table.cuda()) < 6e-2
    finally:
        for t in e_tables + c_tables:
            t.close()


def test_deferred_async_host_step_parity():
    B, S, V, H = 2, 16, 48, 32
    eng_sync = Engram(
        V,
        H,
        ngram_orders=(2, 3),
        num_heads=4,
        head_dim=8,
        table_sizes=(67, 71),
        memory_backend="host_offload",
        dtype=tf.bfloat16,
        device="cuda",
    )
    eng_def = Engram(
        V,
        H,
        ngram_orders=(2, 3),
        num_heads=4,
        head_dim=8,
        table_sizes=(67, 71),
        memory_backend="host_offload",
        dtype=tf.bfloat16,
        device="cuda",
    )
    eng_def.load_state_dict(eng_sync.state_dict())
    assert isinstance(eng_sync.table, HostOffloadMemoryTable)
    assert isinstance(eng_def.table, HostOffloadMemoryTable)

    try:
        gopt_s = optim.AdamW(eng_sync.parameters(), lr=1e-2)
        gopt_d = optim.AdamW(eng_def.parameters(), lr=1e-2)
        hopt_s = SparseHostAdamW(eng_sync, lr=2e-2, state_dtype="f32", layerwise_async_step=True, defer_sync=False)
        hopt_d = SparseHostAdamW(eng_def, lr=2e-2, state_dtype="f32", layerwise_async_step=True, defer_sync=True)

        h = tf.randn(B, S, H, dtype=tf.bfloat16, device="cuda", seed=950)
        target = tf.randn(B, S, H, dtype=tf.bfloat16, device="cuda", seed=951)
        pos = tf.arange(0, S, dtype=tf.int32, device="cuda").reshape(1, S).expand(B, S).contiguous()

        for step in range(5):
            tf.manual_seed(960 + step)
            toks_cpu = tf.randint(0, V, (B, S), dtype=tf.int32, device="cpu")
            toks_gpu = toks_cpu.cuda()

            gopt_s.zero_grad()
            hopt_s.zero_grad()
            ctx_s = ForwardContext(mode="packed_train", positions=pos, cpu_token_ids=toks_cpu)
            eng_sync.prefetch_begin(toks_gpu, ctx_s)
            out_s = eng_sync(h, toks_gpu, ctx_s)
            diff_s = (out_s - target).float()
            loss_s = (diff_s * diff_s).mean()
            loss_s.backward()
            gopt_s.step()
            hopt_s.step()

            gopt_d.zero_grad()
            hopt_d.zero_grad()
            ctx_d = ForwardContext(mode="packed_train", positions=pos, cpu_token_ids=toks_cpu)
            eng_def.prefetch_begin(toks_gpu, ctx_d)
            out_d = eng_def(h, toks_gpu, ctx_d)
            diff_d = (out_d - target).float()
            loss_d = (diff_d * diff_d).mean()
            loss_d.backward()
            gopt_d.step()
            hopt_d.step()

            assert float(loss_d.item()) == pytest.approx(float(loss_s.item()), abs=1e-4)

        hopt_d.synchronize()
        assert _max_diff(eng_sync.table.host_table.cuda(), eng_def.table.host_table.cuda()) == 0.0
    finally:
        eng_sync.table.close()
        eng_def.table.close()


def test_host_sparse_table_cpu_zero_copy_passthrough():
    tbl = _C.HostSparseTable.create(
        32, 8, dtype=tf.float32, requires_grad=True, staging_capacity=16, device="cpu"
    )
    try:
        assert tbl.target_device.is_cpu
        assert tbl.is_zero_copy_passthrough is True
        assert tbl.staging_alloc_count == 0
        assert tbl.staging_realloc_count == 0

        raw_ids = tf.tensor([1, 3, 1, 5], dtype=tf.int64, device="cpu")
        plan = tbl.dedup_indices(raw_ids)
        ticket = tbl.prefetch_begin_cpu_dedup(plan)
        assert ticket > 0
        assert tbl.prefetch_count == 1

        dst = tf.empty((plan.num_unique, 8), dtype=tf.float32, device="cpu")
        tbl.gather_rows(plan.unique_ids, dst)
        assert dst.shape == (3, 8)
        assert tbl.staging_alloc_count == 0
    finally:
        tbl.close()
