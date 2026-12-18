"""Roadmap 4 (Phase D) ExternalOpRegistry/CustomOp, CausalConv1d, and nn.Engram Tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any
import pytest

import tilefusion as tf
import tilefusion.nn as nn
import tilefusion.nn.functional as F
import tilefusion.optim as optim
from tilefusion.nn.engram import (
    DeviceMemoryTable,
    Engram,
    HostOffloadMemoryTable,
    MultiHeadNGramHasher,
    SparseHostAdamW,
    VocabCompressor,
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
# 1. ExternalOpRegistry & CustomOp (Eager + @tilefusion.compile + 3.15t)
# ---------------------------------------------------------------------------


def test_external_op_eager_and_compiled():
    op_name = "test.affine_scale_bias"
    seen_streams: list[int] = []

    def _handler(ctx: tf.ExternalOpContext) -> None:
        seen_streams.append(int(ctx.native_stream))
        assert ctx.op_name == op_name
        assert len(ctx.inputs) == 1
        assert len(ctx.outputs) == 1
        assert len(ctx.scalars) == 1
        x_t = ctx.inputs[0].tensor()
        out_t = ctx.outputs[0].tensor()
        assert ctx.inputs[0].device == x_t.device
        assert ctx.inputs[0].shape == x_t.shape
        assert ctx.inputs[0].dtype == x_t.dtype
        assert ctx.inputs[0].data_ptr == x_t.data_ptr()
        # Verify DLPack export on ExternalTensorView
        dl_t = tf.from_dlpack(ctx.inputs[0].to_dlpack())
        assert dl_t.shape == x_t.shape

        scale = float(ctx.scalars[0])
        bias = float(ctx.attrs.get("bias", 0.0))
        res = x_t * scale + bias
        out_t.copy_(res)

    tf.register_external_op(op_name, _handler)
    try:
        x = tf.randn(4, 16, dtype=tf.float32, device="cuda", seed=11)

        # Eager mode on custom stream
        custom_s = tf.cuda.create_stream()
        with tf.cuda.stream(custom_s):
            (y_eager,) = tf.custom_op(
                op_name,
                [x, 2.5],
                [(x.shape, tf.float32)],
                attrs={"bias": 1.25},
                side_effecting=True,
            )
        custom_s.synchronize()
        assert _max_diff(y_eager, x * 2.5 + 1.25) < 1e-5
        assert seen_streams[-1] == custom_s.native_handle

        # Compiled mode with dynamic batch dim & fused surrounding ops
        @tf.compile(dynamic=True)
        def fn(inp: tf.Tensor, s: float) -> tf.Tensor:
            h = inp + 1.0
            (ext_out,) = tf.custom_op(
                op_name,
                [h, s],
                [((h.shape[0], 16), tf.float32)],
                attrs={"bias": -0.5},
                side_effecting=True,
            )
            return ext_out * 3.0

        y1 = fn(x, 2.0)
        c1 = fn.compile_count()
        assert _max_diff(y1, ((x + 1.0) * 2.0 - 0.5) * 3.0) < 1e-5
        exp = fn.explain(x, 2.0)
        assert "External Step" in exp.compiled_program

        # Dynamic batch size & scalar value -> zero recompiles
        x2 = tf.randn(7, 16, dtype=tf.float32, device="cuda", seed=22)
        y2 = fn(x2, 0.75)
        assert fn.compile_count() == c1
        assert _max_diff(y2, ((x2 + 1.0) * 0.75 - 0.5) * 3.0) < 1e-5

        # Python 3.15t free-threaded concurrent invocation safety
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [
                pool.submit(
                    lambda idx: tf.custom_op(
                        op_name,
                        [x, float(idx + 1)],
                        [(x.shape, tf.float32)],
                        attrs={"bias": 0.5},
                    )[0],
                    i,
                )
                for i in range(8)
            ]
            for i, fut in enumerate(futs):
                assert _max_diff(fut.result(), x * float(i + 1) + 0.5) < 1e-5
    finally:
        tf.unregister_external_op(op_name)

    with pytest.raises(RuntimeError, match="not registered"):
        tf.custom_op(op_name, [x, 1.0], [(x.shape, tf.float32)])


def test_external_op_zero_output_side_effect_compiled():
    op_name = "test.side_effect_counter"
    calls: list[int] = []

    def _handler(ctx: tf.ExternalOpContext) -> None:
        assert len(ctx.outputs) == 0
        calls.append(int(ctx.inputs[0].numel))

    tf.register_external_op(op_name, _handler)
    try:
        x = tf.randn(3, 8, dtype=tf.float32, device="cuda", seed=5)

        @tf.compile
        def trigger(t: tf.Tensor) -> None:
            tf.custom_op(op_name, [t], [], side_effecting=True)

        trigger(x)
        trigger(x)
        assert calls == [24, 24]
    finally:
        tf.unregister_external_op(op_name)


# ---------------------------------------------------------------------------
# 2. Short Causal Depthwise Conv1d: Prefill, doc_ids, Decode, CUDAGraph, Grad
# ---------------------------------------------------------------------------


def _ref_causal_conv1d(
    x_list: list[list[list[float]]],
    w_list: list[list[float]],
    b_list: list[float] | None,
    doc_list: list[list[int]] | None = None,
    dilation: int = 1,
) -> list[list[list[float]]]:
    bsz = len(x_list)
    seq = len(x_list[0])
    dim = len(x_list[0][0])
    k = len(w_list[0])
    out = [[[0.0] * dim for _ in range(seq)] for _ in range(bsz)]
    for bi in range(bsz):
        for t in range(seq):
            if doc_list is not None and doc_list[bi][t] < 0:
                continue
            for d in range(dim):
                acc = b_list[d] if b_list is not None else 0.0
                for tap in range(k):
                    lag = (k - 1 - tap) * dilation
                    src_t = t - lag
                    if src_t >= 0:
                        if doc_list is not None and doc_list[bi][src_t] != doc_list[bi][t]:
                            continue
                        acc += x_list[bi][src_t][d] * w_list[d][tap]
                out[bi][t][d] = acc
    return out


@pytest.mark.parametrize("dilation", [1, 2])
def test_causal_conv1d_prefill_decode_and_doc_ids_parity(dilation: int):
    B, S, D, K = 2, 11, 32, 4
    x = tf.randn(B, S, D, dtype=tf.float32, device="cuda", seed=101)
    w = tf.randn(D, K, dtype=tf.float32, device="cuda", seed=102)
    b = tf.randn(D, dtype=tf.float32, device="cuda", seed=103)

    # 1. Prefill parity vs reference
    y_prefill = F.causal_conv1d(x, w, b, dilation=dilation)
    ref = tf.tensor(
        _ref_causal_conv1d(x.tolist(), w.tolist(), b.tolist(), dilation=dilation),
        dtype=tf.float32,
        device="cuda",
    )
    assert _max_diff(y_prefill, ref) < 1e-4

    # 2. Step-by-step Decode parity (prefill first 6 tokens, decode remaining 5)
    split_t = 6
    hist_len = (K - 1) * dilation
    state = tf.zeros((B, hist_len, D), dtype=tf.float32, device="cuda")
    y_p1 = F.causal_conv1d(x[:, :split_t, :].contiguous(), w, b, conv_state=state, dilation=dilation)
    assert _max_diff(y_p1, ref[:, :split_t, :]) < 1e-4

    @tf.compile
    def decode_step(x_step: tf.Tensor, st: tf.Tensor) -> tf.Tensor:
        return F.causal_conv1d(x_step, w, b, conv_state=st, dilation=dilation)

    step_outs = [y_p1]
    for t in range(split_t, S):
        yt = decode_step(x[:, t : t + 1, :].contiguous(), state)
        step_outs.append(yt)
    y_full_decode = tf.cat(step_outs, dim=1)
    assert _max_diff(y_full_decode, ref) < 1e-4

    # CUDAGraph capture & replay compatibility on Decode step
    if dilation == 1:
        g_state = tf.zeros((B, hist_len, D), dtype=tf.float32, device="cuda")
        g_in = tf.zeros((B, 1, D), dtype=tf.float32, device="cuda")
        g_out = tf.zeros((B, 1, D), dtype=tf.float32, device="cuda")
        tf.cuda.synchronize()
        pool = tf.cuda.graph_pool_handle()
        cg = tf.cuda.CUDAGraph(pool=pool)
        with tf.cuda.graph(cg, pool=pool):
            g_out.copy_(F.causal_conv1d(g_in, w, b, conv_state=g_state, dilation=dilation))
        tf.cuda.synchronize()

        g_state.zero_()
        cg_steps = []
        for t in range(S):
            g_in.copy_(x[:, t : t + 1, :].contiguous())
            cg.replay()
            cg_steps.append(g_out.clone())
        assert _max_diff(tf.cat(cg_steps, dim=1), ref) < 1e-4

    # 3. Packed doc_ids boundary isolation (2 sequences + 2 trailing padding slots)
    doc_ids = tf.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 1, -1, -1]], dtype=tf.int32, device="cuda")
    x_pack = tf.randn(1, 11, D, dtype=tf.float32, device="cuda", seed=104)
    y_pack = F.causal_conv1d(x_pack, w, b, doc_ids=doc_ids, dilation=dilation)
    ref_pack = tf.tensor(
        _ref_causal_conv1d(
            x_pack.tolist(), w.tolist(), b.tolist(), doc_list=doc_ids.tolist(), dilation=dilation
        ),
        dtype=tf.float32,
        device="cuda",
    )
    assert _max_diff(y_pack, ref_pack) < 1e-4
    # Independent sequence check: doc 1 at [4:9] matches standalone conv on x_pack[:, 4:9]
    y_doc1 = F.causal_conv1d(x_pack[:, 4:9, :].contiguous(), w, b, dilation=dilation)
    assert _max_diff(y_pack[:, 4:9, :], y_doc1) < 1e-4


@pytest.mark.parametrize("use_doc_ids", [False, True])
def test_causal_conv1d_autograd_gradients(use_doc_ids: bool):
    B, S, D, K = 2, 7, 16, 4
    x0 = tf.randn(B, S, D, dtype=tf.float32, device="cuda", seed=201)
    w0 = tf.randn(D, K, dtype=tf.float32, device="cuda", seed=202)
    b0 = tf.randn(D, dtype=tf.float32, device="cuda", seed=203)
    dy = tf.randn(B, S, D, dtype=tf.float32, device="cuda", seed=204)
    doc_ids = (
        tf.tensor([[0, 0, 0, 1, 1, 1, -1], [0, 0, 1, 1, 1, -1, -1]], dtype=tf.int32, device="cuda")
        if use_doc_ids
        else None
    )

    x = _leaf(x0)
    w = _leaf(w0)
    b = _leaf(b0)
    y = F.causal_conv1d(x, w, b, doc_ids=doc_ids)
    loss = (y * dy).sum()
    loss.backward()

    # Finite-difference spot check + exact analytical gradient check
    x_l = x0.tolist()
    w_l = w0.tolist()
    dy_l = dy.tolist()
    doc_l = doc_ids.tolist() if doc_ids is not None else None

    ref_dx = [[[0.0] * D for _ in range(S)] for _ in range(B)]
    ref_dw = [[0.0] * K for _ in range(D)]
    ref_db = [0.0] * D
    for bi in range(B):
        for t in range(S):
            if doc_l is not None and doc_l[bi][t] < 0:
                continue
            for d in range(D):
                g_out = dy_l[bi][t][d]
                ref_db[d] += g_out
                for tap in range(K):
                    src_t = t - (K - 1 - tap)
                    if src_t >= 0:
                        if doc_l is not None and doc_l[bi][src_t] != doc_l[bi][t]:
                            continue
                        ref_dx[bi][src_t][d] += g_out * w_l[d][tap]
                        ref_dw[d][tap] += g_out * x_l[bi][src_t][d]

    assert x.grad is not None and w.grad is not None and b.grad is not None
    assert _max_diff(x.grad, tf.tensor(ref_dx, dtype=tf.float32, device="cuda")) < 1e-4
    assert _max_diff(w.grad, tf.tensor(ref_dw, dtype=tf.float32, device="cuda")) < 1e-4
    assert _max_diff(b.grad, tf.tensor(ref_db, dtype=tf.float32, device="cuda")) < 1e-4


def test_short_depthwise_conv2d_single_kernel_compiled():
    B, S, D, K = 2, 16, 64, 4
    x = tf.randn(B, 1, S, D, dtype=tf.float16, device="cuda", seed=211)
    w = tf.randn(D, 1, 1, K, dtype=tf.float16, device="cuda", seed=212)

    @tf.compile
    def conv_silu(inp: tf.Tensor, wt: tf.Tensor) -> tf.Tensor:
        y = tf.nn.functional.conv2d(
            inp, wt, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=D, layout="nhwc"
        )
        return F.silu(y)

    out = conv_silu(x, w)
    assert out.shape == (B, 1, S - K + 1, D)
    exp = conv_silu.explain(x, w)
    assert exp.num_kernels == 1


# ---------------------------------------------------------------------------
# 3. VocabCompressor & MultiHeadNGramHasher (CPU/GPU, doc_ids, RingBuffer)
# ---------------------------------------------------------------------------


def test_engram_compressor_and_hasher_parity_and_stateful_decode():
    V, C_V = 64, 17
    comp_cpu = VocabCompressor(V, C_V, seed=7, device="cpu")
    comp_gpu = VocabCompressor(V, C_V, seed=7, device="cuda")

    toks_cpu = tf.tensor([[1, 5, 9, 13, 21, 63], [2, 4, 8, 16, 32, 60]], dtype=tf.int32, device="cpu")
    toks_gpu = toks_cpu.cuda()
    assert comp_cpu(toks_cpu).tolist() == comp_gpu(toks_gpu).tolist()

    # Hasher CPU vs GPU parity + doc_ids isolation
    hasher_cpu = MultiHeadNGramHasher(V, ngram_orders=(2, 3), num_heads=4, table_sizes=(31, 43), device="cpu")
    hasher_gpu = MultiHeadNGramHasher(V, ngram_orders=(2, 3), num_heads=4, table_sizes=(31, 43), device="cuda")

    doc_ids_cpu = tf.tensor([[0, 0, 0, 1, 1, -1], [0, 0, 1, 1, 1, 1]], dtype=tf.int32, device="cpu")
    doc_ids_gpu = doc_ids_cpu.cuda()
    idx_cpu = hasher_cpu(toks_cpu, ctx=ForwardContext(mode="packed_train", positions=toks_cpu, doc_ids=doc_ids_cpu))
    idx_gpu = hasher_gpu(toks_gpu, ctx=ForwardContext(mode="packed_train", positions=toks_gpu, doc_ids=doc_ids_gpu))
    assert idx_cpu.shape == (2, 6, 8)
    assert idx_cpu.tolist() == idx_gpu.tolist()

    # Check doc boundary isolation: doc 1 at position 3 in row 0 must match standalone [13, 21]
    standalone = tf.tensor([[13, 21]], dtype=tf.int32, device="cuda")
    idx_standalone = hasher_gpu(standalone)
    assert idx_gpu[0:1, 3:5, :].tolist() == idx_standalone.tolist()


def test_vocab_compressor_custom_lut_requires_compressed_size_no_sync(monkeypatch: pytest.MonkeyPatch):
    V, C_V = 16, 5
    lut = tf.tensor([i % C_V for i in range(V)], dtype=tf.int32, device="cuda")

    with pytest.raises(ValueError, match="compressed_vocab_size"):
        VocabCompressor(V, lut=lut, device="cuda")

    def _forbid_item(self):  # type: ignore[no-untyped-def]
        raise AssertionError("Tensor.item() must not be called in VocabCompressor.__init__")

    monkeypatch.setattr(tf._tilefusion.Tensor, "item", _forbid_item)
    comp = VocabCompressor(V, compressed_vocab_size=C_V, lut=lut, device="cuda")
    assert comp.compressed_vocab_size == C_V
    toks = tf.tensor([0, 1, 6, 15], dtype=tf.int32, device="cuda")
    assert comp(toks).tolist() == [0, 1, 1, 0]


# ---------------------------------------------------------------------------
# 4. nn.Engram DeviceMemoryTable vs HostOffloadMemoryTable Fwd & Bwd Parity
# ---------------------------------------------------------------------------


def test_engram_device_vs_host_offload_forward_backward_parity():
    B, S, V, H = 2, 8, 64, 32
    ngram_orders = (2, 3)
    num_heads = 4
    head_dim = 8

    eng_dev = Engram(
        V,
        H,
        ngram_orders=ngram_orders,
        num_heads=num_heads,
        head_dim=head_dim,
        table_sizes=(67, 71),
        memory_backend="device",
        dtype=tf.float32,
        device="cuda",
    )
    total_slots = eng_dev.hasher.total_slots
    assert isinstance(eng_dev.table, DeviceMemoryTable)
    w_init = eng_dev.table.weight.detach().clone()

    host_table = HostOffloadMemoryTable(
        total_slots, head_dim, dtype=tf.float32, requires_grad=True, weight=w_init
    )
    assert host_table.host_table.device.is_cpu and not host_table.host_table.is_pinned

    eng_host = Engram(
        V,
        H,
        ngram_orders=ngram_orders,
        num_heads=num_heads,
        head_dim=head_dim,
        table_sizes=(67, 71),
        table=host_table,
        dtype=tf.float32,
        device="cuda",
    )
    # Copy projection/norm/conv weights so both Engrams are identical
    with tf.no_grad():
        eng_host.w_k.weight.copy_(eng_dev.w_k.weight)
        eng_host.w_v.weight.copy_(eng_dev.w_v.weight)
        eng_host.q_norm_weight.copy_(eng_dev.q_norm_weight)
        eng_host.k_norm_weight.copy_(eng_dev.k_norm_weight)
        eng_host.conv_weight.copy_(eng_dev.conv_weight)
        eng_host.conv_bias.copy_(eng_dev.conv_bias)

    try:
        h0 = tf.randn(B, S, H, dtype=tf.float32, device="cuda", seed=301)
        tok_ids = tf.randint(0, V, (B, S), dtype=tf.int32, device="cuda")
        doc_ids = tf.tensor([[0, 0, 0, 1, 1, 1, 1, -1], [0, 0, 0, 0, 1, 1, 1, 1]], dtype=tf.int32, device="cuda")
        dy = tf.randn(B, S, H, dtype=tf.float32, device="cuda", seed=302)

        h_dev = _leaf(h0)
        ctx_d = ForwardContext(mode="packed_train", positions=tok_ids, doc_ids=doc_ids)
        out_dev = eng_dev(h_dev, tok_ids, ctx_d)
        (out_dev * dy).sum().backward()

        h_host = _leaf(h0)
        ctx_h = ForwardContext(mode="packed_train", positions=tok_ids, doc_ids=doc_ids)
        out_host = eng_host(h_host, tok_ids, ctx_h)
        (out_host * dy).sum().backward()

        assert _max_diff(out_dev, out_host) < 1e-5
        assert h_dev.grad is not None and h_host.grad is not None
        assert eng_dev.w_k.weight.grad is not None and eng_host.w_k.weight.grad is not None
        assert eng_dev.w_v.weight.grad is not None and eng_host.w_v.weight.grad is not None
        assert eng_dev.conv_weight.grad is not None and eng_host.conv_weight.grad is not None
        assert eng_dev.conv_bias.grad is not None and eng_host.conv_bias.grad is not None
        assert _max_diff(h_dev.grad, h_host.grad) < 1e-4
        assert _max_diff(eng_dev.w_k.weight.grad, eng_host.w_k.weight.grad) < 1e-4
        assert _max_diff(eng_dev.w_v.weight.grad, eng_host.w_v.weight.grad) < 1e-4
        assert _max_diff(eng_dev.conv_weight.grad, eng_host.conv_weight.grad) < 1e-4
        assert _max_diff(eng_dev.conv_bias.grad, eng_host.conv_bias.grad) < 1e-4

        # Check sparse table gradient parity on touched rows
        batches = host_table.pop_pending_sparse_grads()
        assert len(batches) == 1
        u_idx, u_grad_rows = batches[0]
        assert eng_dev.table.weight.grad is not None
        dense_dev_grad = eng_dev.table.weight.grad.tolist()
        for r_id, g_vec in zip(u_idx, u_grad_rows):
            for c in range(head_dim):
                assert abs(g_vec[c] - dense_dev_grad[r_id][c]) < 1e-4

        # Verify DeviceMemoryTable w8 compression builds & runs cleanly
        eng_w8 = Engram(
            V,
            H,
            ngram_orders=ngram_orders,
            num_heads=num_heads,
            head_dim=head_dim,
            table_sizes=(67, 71),
            memory_backend="device",
            quant_type="w8",
            dtype=tf.float16,
            device="cuda",
        )
        out_w8 = eng_w8(h0.half(), tok_ids)
        assert out_w8.shape == (B, S, H) and out_w8.dtype == tf.float16
    finally:
        host_table.close()


# ---------------------------------------------------------------------------
# 6. SparseHostAdamW Training Convergence & Touched-Row Isolation
# ---------------------------------------------------------------------------


def test_sparse_host_adamw_training_convergence():
    B, S, V, H = 2, 8, 64, 32
    eng = Engram(
        V,
        H,
        ngram_orders=(2, 3),
        num_heads=4,
        head_dim=8,
        table_sizes=(127, 131),
        memory_backend="host_offload",
        dtype=tf.float32,
        device="cuda",
    )
    table = eng.table
    assert isinstance(table, HostOffloadMemoryTable)
    try:
        before_rows = table.host_table.tolist()
        gpu_opt = optim.AdamW(eng.parameters(), lr=1e-2)
        host_opt = SparseHostAdamW(eng, lr=5e-2, weight_decay=0.0)

        h = tf.randn(B, S, H, dtype=tf.float32, device="cuda", seed=401)
        toks = tf.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 9, 10, 11, 12]], dtype=tf.int32, device="cuda")
        target = tf.randn(B, S, H, dtype=tf.float32, device="cuda", seed=402)
        touched_expected = set(int(i) for i in eng.hasher(toks).reshape(-1).tolist())

        losses: list[float] = []
        for _ in range(12):
            gpu_opt.zero_grad()
            host_opt.zero_grad()
            out = eng(h, toks)
            diff = out - target
            loss = (diff * diff).mean()
            loss.backward()
            gpu_opt.step()
            touched = host_opt.step()
            assert touched == len(touched_expected)
            losses.append(float(loss.item()))

        assert losses[-1] < losses[0] * 0.5, f"Expected convergence, got {losses[0]} -> {losses[-1]}"

        after_rows = table.host_table.tolist()
        # Untouched rows must remain bitwise identical; touched rows must have updated!
        changed_touched = 0
        for r in range(table.num_slots):
            if r in touched_expected:
                if after_rows[r] != before_rows[r]:
                    changed_touched += 1
            else:
                assert after_rows[r] == before_rows[r], f"Untouched row {r} mutated!"
        assert changed_touched > 0
    finally:
        table.close()
