"""Comprehensive tests for Gated Attention, SWA, DSA/Block-Sparse Attention, ScoreReduce, and TopK."""

from __future__ import annotations

import math
import pytest

import tilefusion as tf
from tilefusion._typing import AttentionGateMode
import tilefusion.nn as nn
import tilefusion.nn.functional as F

pytestmark = pytest.mark.skipif(not tf.cuda.is_available(), reason="CUDA backend required")


def _max_diff(a: tf.Tensor, b: tf.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def _leaf(t: tf.Tensor) -> tf.Tensor:
    out = t.clone()
    out.requires_grad = True
    return out


def _reference_dense_sdpa(
    q: tf.Tensor,
    k: tf.Tensor,
    v: tf.Tensor,
    *,
    is_causal: bool = False,
    window_left: int | None = None,
    window_right: int | None = None,
    scale: float | None = None,
    softcap: float | None = None,
) -> tf.Tensor:
    """Explicit float32 BSHD reference SDPA (supports GQA and sliding window)."""
    qf = q.float()
    kf = k.float()
    vf = v.float()
    b, sq, hq, d = qf.shape
    sk = int(kf.shape[1])
    hkv = int(kf.shape[2])
    g = hq // hkv
    if g > 1:
        kf = kf.reshape(b, sk, hkv, 1, d).expand((b, sk, hkv, g, d)).reshape(b, sk, hq, d)
        vf = vf.reshape(b, sk, hkv, 1, d).expand((b, sk, hkv, g, int(vf.shape[3]))).reshape(
            b, sk, hq, int(vf.shape[3])
        )
    qh = qf.permute((0, 2, 1, 3))
    kh = kf.permute((0, 2, 1, 3))
    vh = vf.permute((0, 2, 1, 3))
    sc = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    scores = (qh @ kh.transpose(-1, -2)) * sc
    if softcap is not None:
        scores = float(softcap) * (scores / float(softcap)).tanh()

    q_pos = tf.arange(0, sq, dtype=tf.int32, device=q.device).reshape(1, 1, sq, 1)
    k_pos = tf.arange(0, sk, dtype=tf.int32, device=q.device).reshape(1, 1, 1, sk)
    causal_off = (sk - sq) if sq == 1 else 0
    valid = k_pos >= 0
    if is_causal:
        valid = valid & (k_pos <= q_pos + causal_off)
    if window_left is not None:
        valid = valid & (k_pos >= (q_pos + causal_off - int(window_left)))
    if window_right is not None:
        valid = valid & (k_pos <= (q_pos + causal_off + int(window_right)))

    neg_inf = tf.full((1, 1, sq, sk), -1e9, dtype=tf.float32, device=q.device)
    scores_m = tf.where(valid, scores, neg_inf)
    probs = F.softmax(scores_m, dim=-1)
    probs = tf.where(valid, probs, 0.0)
    out_h = probs @ vh
    return out_h.permute((0, 2, 1, 3)).contiguous()


# ---------------------------------------------------------------------------
# 1. Gated Attention: elementwise, headwise, fused q_gate, epilogue fusion, RolloutEngine
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gate_mode,fuse_qg", [
    ("elementwise", False),
    ("elementwise", True),
    ("headwise", False),
])
def test_gated_attention_forward_and_backward_parity(gate_mode: AttentionGateMode, fuse_qg: bool):
    B, S, H, H_kv, D = 2, 16, 4, 2, 16
    hidden = H * D
    attn = nn.Attention(
        hidden,
        H,
        H_kv,
        gate_mode=gate_mode,
        gate_act="sigmoid",
        fuse_q_gate_proj=fuse_qg,
        use_rope=False,
        cache_mode="none",
        dtype=tf.float32,
        device="cuda",
    )
    x = tf.randn(B, S, hidden, dtype=tf.float32, device="cuda", seed=101) * 0.2
    x_test = _leaf(x)
    out = attn(x_test)
    loss = (out * out).sum()
    loss.backward()

    # Manual reference using exact same weights
    x_ref = _leaf(x)
    if fuse_qg:
        qg = F.linear(x_ref, attn.q_proj.weight, attn.q_proj.bias)
        q_2d = qg[:, :, : H * D]
        g_2d = qg[:, :, H * D :]
    else:
        assert attn.gate_proj is not None
        q_2d = F.linear(x_ref, attn.q_proj.weight, attn.q_proj.bias)
        g_2d = F.linear(x_ref, attn.gate_proj.weight, attn.gate_proj.bias)
    q_r = q_2d.reshape(B, S, H, D)
    k_r = F.linear(x_ref, attn.k_proj.weight, attn.k_proj.bias).reshape(B, S, H_kv, D)
    v_r = F.linear(x_ref, attn.v_proj.weight, attn.v_proj.bias).reshape(B, S, H_kv, D)
    sdpa_ref = F.scaled_dot_product_attention(q_r, k_r, v_r, is_causal=True, layout="bshd")
    g_shape = (B, S, H, D) if gate_mode == "elementwise" else (B, S, H, 1)
    g_r = F.sigmoid(g_2d.reshape(*g_shape))
    ref_out = F.linear((sdpa_ref * g_r).reshape(B, S, H * D), attn.o_proj.weight, attn.o_proj.bias)
    ref_loss = (ref_out * ref_out).sum()
    ref_loss.backward()

    assert _max_diff(out, ref_out) < 1e-4
    assert x_test.grad is not None and x_ref.grad is not None
    assert _max_diff(x_test.grad, x_ref.grad) < 1e-4


def test_gated_attention_epilogue_fusion_zero_extra_kernels():
    B, S, H, D = 2, 32, 4, 16
    hidden = H * D
    q = tf.randn(B, S, H, D, dtype=tf.float16, device="cuda", seed=11)
    k = tf.randn(B, S, H, D, dtype=tf.float16, device="cuda", seed=12)
    v = tf.randn(B, S, H, D, dtype=tf.float16, device="cuda", seed=13)
    x = tf.randn(B, S, hidden, dtype=tf.float16, device="cuda", seed=14)
    w_gate = tf.randn(hidden, hidden, dtype=tf.float16, device="cuda", seed=15) * 0.1

    # Variant A: sigmoid(gate_proj(x)).reshape(...) * attn_out
    @tf.compile
    def gated_a(q_in, k_in, v_in, x_in, wg):
        ao = F.scaled_dot_product_attention(q_in, k_in, v_in, is_causal=True, layout="bshd")
        g = F.sigmoid(F.linear(x_in, wg)).reshape(B, S, H, D)
        return ao * g

    # Variant B: sigmoid(gate_proj(x).reshape(...)) * attn_out
    @tf.compile
    def gated_b(q_in, k_in, v_in, x_in, wg):
        ao = F.scaled_dot_product_attention(q_in, k_in, v_in, is_causal=True, layout="bshd")
        g = F.sigmoid(F.linear(x_in, wg).reshape(B, S, H, D))
        return ao * g

    out_a = gated_a(q, k, v, x, w_gate)
    out_b = gated_b(q, k, v, x, w_gate)
    assert _max_diff(out_a, out_b) < 1e-3

    expl_a = gated_a.explain(q, k, v, x, w_gate)
    expl_b = gated_b.explain(q, k, v, x, w_gate)
    # Only 2 kernels: 1 matmul (gate_proj) + 1 attention (fused sigmoid/mul epilogue)
    assert expl_a.num_kernels <= 2, f"Variant A emitted {expl_a.num_kernels} kernels"
    assert expl_b.num_kernels <= 2, f"Variant B emitted {expl_b.num_kernels} kernels"


# ---------------------------------------------------------------------------
# 2. SWA: Paged kv_lo page-alignment fix
# ---------------------------------------------------------------------------


def test_paged_swa_kv_lo_page_alignment_regression():
    """Verify has_paged_kv + window_left aligns kv_lo to physical block boundary (no cross-page leak)."""
    B, H_q, H_kv, D = 1, 4, 2, 32
    block_size = 16
    kv_len = 53
    window_left = 20  # unaligned kv_lo = 52 - 20 = 32 (if kv_len=54 -> unaligned 33!)
    # Use kv_len=54 so causal_offset = 53, unaligned kv_lo = 53 - 20 = 33 (NOT a multiple of 16!)
    kv_len = 54
    num_blocks = 8

    k_seq = tf.randn(B, kv_len, H_kv, D, dtype=tf.float16, device="cuda", seed=201)
    v_seq = tf.randn(B, kv_len, H_kv, D, dtype=tf.float16, device="cuda", seed=202)
    q = tf.randn(B, 1, H_q, D, dtype=tf.float16, device="cuda", seed=203)

    # Place sequence blocks in NON-contiguous scrambled physical blocks with garbage in unused blocks!
    phys_order = [6, 2, 5, 1]
    k_cache = tf.full((num_blocks, block_size, H_kv, D), 100.0, dtype=tf.float16, device="cuda")
    v_cache = tf.full((num_blocks, block_size, H_kv, D), -100.0, dtype=tf.float16, device="cuda")
    for log_b, phys_b in enumerate(phys_order):
        start = log_b * block_size
        end = min(kv_len, start + block_size)
        if end > start:
            k_part = k_seq[:, start:end].reshape(end - start, H_kv, D)
            v_part = v_seq[:, start:end].reshape(end - start, H_kv, D)
            tf.slice_update_(
                k_cache, k_part.reshape(1, end - start, H_kv, D),
                starts=[phys_b, 0, 0, 0], ends=[phys_b + 1, end - start, H_kv, D],
            )
            tf.slice_update_(
                v_cache, v_part.reshape(1, end - start, H_kv, D),
                starts=[phys_b, 0, 0, 0], ends=[phys_b + 1, end - start, H_kv, D],
            )

    bt = tf.tensor([phys_order], dtype=tf.int32, device="cuda")
    kv_len_t = tf.tensor([kv_len], dtype=tf.int32, device="cuda")
    out = F.scaled_dot_product_attention(
        q, k_cache, v_cache,
        is_causal=True, layout="bshd",
        kv_seq_len=kv_len_t, block_table=bt, kv_block_size=block_size,
        window_left=window_left,
    )
    ref = _reference_dense_sdpa(q, k_seq, v_seq, is_causal=True, window_left=window_left)
    assert _max_diff(out, ref) < 1e-2


# ---------------------------------------------------------------------------
# 4. F.indexed_dot_reduce: Dense, Causal, doc_ids, Paged, and Autograd
# ---------------------------------------------------------------------------


def _reference_indexed_dot_reduce(
    q: tf.Tensor,
    k: tf.Tensor,
    weights: tf.Tensor,
    *,
    activation: str = "relu",
    is_causal: bool = False,
    doc_ids: tf.Tensor | None = None,
) -> tf.Tensor:
    qf = q.float()
    kf = k.float()
    if kf.ndim == 4:
        kf = kf.squeeze(2)
    wf = weights.float()
    b, sq, h, d = qf.shape
    sk = int(kf.shape[1])
    qh = qf.permute((0, 2, 1, 3))
    kh = kf.reshape(b, 1, sk, d).expand((b, h, sk, d))
    raw = qh @ kh.transpose(-1, -2)  # [B, H, Sq, Sk]
    act = F.relu(raw) if activation == "relu" else raw
    weighted = act * wf.permute((0, 2, 1)).reshape(b, h, sq, 1)
    scores = weighted.sum(dim=1)  # [B, Sq, Sk]

    q_pos = tf.arange(0, sq, dtype=tf.int32, device=q.device).reshape(1, sq, 1)
    k_pos = tf.arange(0, sk, dtype=tf.int32, device=q.device).reshape(1, 1, sk)
    valid = k_pos >= 0
    if is_causal:
        causal_off = (sk - sq) if sq == 1 else 0
        valid = valid & (k_pos <= q_pos + causal_off)
    if doc_ids is not None:
        qd = doc_ids.reshape(b, sq, 1)
        kd = doc_ids.reshape(b, 1, sk)
        valid = valid & (qd >= 0) & (qd == kd)
    neg_inf = tf.full((b, sq, sk), float("-inf"), dtype=tf.float32, device=q.device)
    return tf.where(valid, scores, neg_inf)


def test_indexed_dot_reduce_forward_and_backward():
    B, Sq, Sk, H, D = 2, 32, 48, 4, 16
    q = tf.randn(B, Sq, H, D, dtype=tf.float16, device="cuda", seed=501) * 0.3
    k = tf.randn(B, Sk, D, dtype=tf.float16, device="cuda", seed=502) * 0.3
    w = tf.randn(B, Sq, H, dtype=tf.float16, device="cuda", seed=503) * 0.3

    out_dense = F.indexed_dot_reduce(q, k, w, activation="relu", is_causal=True)
    ref_dense = _reference_indexed_dot_reduce(q, k, w, activation="relu", is_causal=True)
    # Compare valid finite entries (masked entries are -inf in both)
    valid_mask = out_dense > -1e30
    assert _max_diff(tf.where(valid_mask, out_dense, 0.0), tf.where(valid_mask, ref_dense, 0.0)) < 2e-2
    assert bool(((out_dense < -1e30) == (ref_dense < -1e30)).all().item())

    # doc_ids packed test (Sq == Sk)
    doc_ids = tf.tensor(
        [[0] * 12 + [1] * 16 + [-1] * 4, [0] * 20 + [1] * 12],
        dtype=tf.int32,
        device="cuda",
    )
    k_sq = tf.randn(B, Sq, D, dtype=tf.float16, device="cuda", seed=504) * 0.3
    out_doc = F.indexed_dot_reduce(q, k_sq, w, activation="relu", is_causal=True, doc_ids=doc_ids)
    ref_doc = _reference_indexed_dot_reduce(q, k_sq, w, activation="relu", is_causal=True, doc_ids=doc_ids)
    vm_doc = out_doc > -1e30
    assert _max_diff(tf.where(vm_doc, out_doc, 0.0), tf.where(vm_doc, ref_doc, 0.0)) < 2e-2
    assert bool(((out_doc < -1e30) == (ref_doc < -1e30)).all().item())

    # Paged test (decode Sq=1)
    q1 = tf.randn(B, 1, H, D, dtype=tf.float16, device="cuda", seed=505) * 0.3
    w1 = tf.randn(B, 1, H, dtype=tf.float16, device="cuda", seed=506) * 0.3
    blk_sz = 16
    num_blks = 8
    k_cache = tf.zeros((num_blks, blk_sz, 1, D), dtype=tf.float16, device="cuda")
    lens = [25, 19]
    bt_rows = [[3, 1, 0], [5, 2, 0]]
    for bi in range(B):
        for p in range(lens[bi]):
            blk = bt_rows[bi][p // blk_sz]
            off = p % blk_sz
            tf.slice_update_(
                k_cache, k[bi : bi + 1, p : p + 1].reshape(1, 1, 1, D),
                starts=[blk, off, 0, 0], ends=[blk + 1, off + 1, 1, D],
            )
    bt = tf.tensor(bt_rows, dtype=tf.int32, device="cuda")
    kvl = tf.tensor(lens, dtype=tf.int32, device="cuda")
    out_paged = F.indexed_dot_reduce(
        q1, k_cache, w1, activation="relu", is_causal=True, kv_seq_len=kvl, block_table=bt, kv_block_size=blk_sz
    )
    for bi in range(B):
        ref_bi = _reference_indexed_dot_reduce(
            q1[bi : bi + 1], k[bi : bi + 1, : lens[bi]], w1[bi : bi + 1], activation="relu", is_causal=False
        )
        assert _max_diff(out_paged[bi : bi + 1, :, : lens[bi]], ref_bi) < 2e-2
        assert bool((out_paged[bi, 0, lens[bi] :] < -1e30).all().item())

    # Autograd backward test (f32 for tight gradient verification)
    qf = _leaf(tf.randn(2, 24, 3, 16, dtype=tf.float32, device="cuda", seed=510) * 0.3)
    kf = _leaf(tf.randn(2, 24, 16, dtype=tf.float32, device="cuda", seed=511) * 0.3)
    wf = _leaf(tf.randn(2, 24, 3, dtype=tf.float32, device="cuda", seed=512) * 0.3)
    sc_out = F.indexed_dot_reduce(qf, kf, wf, activation="relu", is_causal=True)
    # Zero out -inf entries via where before summing
    sc_safe = tf.where(sc_out > -1e30, sc_out, 0.0)
    mask_w = tf.randn(2, 24, 24, dtype=tf.float32, device="cuda", seed=513)
    loss_f = (sc_safe * mask_w).sum()
    loss_f.backward()

    qr = _leaf(qf.detach())
    kr = _leaf(kf.detach())
    wr = _leaf(wf.detach())
    ref_sc = _reference_indexed_dot_reduce(qr, kr, wr, activation="relu", is_causal=True)
    ref_safe = tf.where(ref_sc > -1e30, ref_sc, 0.0)
    (ref_safe * mask_w).sum().backward()

    assert qf.grad is not None and kf.grad is not None and wf.grad is not None
    assert qr.grad is not None and kr.grad is not None and wr.grad is not None
    assert _max_diff(qf.grad, qr.grad) < 1e-3
    assert _max_diff(kf.grad, kr.grad) < 1e-3
    assert _max_diff(wf.grad, wr.grad) < 1e-3


# ---------------------------------------------------------------------------
# 5. Fast Large-K Unsorted TopK
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape,k,dtype,largest", [
    ((3, 1024), 64, tf.float32, True),
    ((2, 1024), 64, tf.float16, False),
    ((2, 8192), 128, tf.bfloat16, True),
])
def test_large_k_unsorted_topk(shape, k: int, dtype: tf.DType, largest: bool):
    x = tf.randn(*shape, dtype=dtype, device="cuda", seed=601)
    # Inject ties & negative numbers to stress threshold tie-breaking
    if shape[-1] >= 1024:
        tie_val = tf.full((shape[0], 10), 1.5, dtype=dtype, device="cuda")
        tf.slice_update_(x, tie_val, starts=[0, 100], ends=[shape[0], 110])

    vals, idx = F.topk(x, k=k, dim=-1, largest=largest, sorted=False)
    assert vals.shape == (*shape[:-1], k)
    assert idx.shape == (*shape[:-1], k)

    x_rows = x.float().tolist()
    val_rows = vals.float().tolist()
    idx_rows = idx.tolist()
    for r in range(shape[0]):
        row_idxs = idx_rows[r]
        # Indices must be unique and in range
        assert len(set(row_idxs)) == k
        assert all(0 <= i < shape[-1] for i in row_idxs)
        # Returned values must match x[r, idx]
        for v_got, i_got in zip(val_rows[r], row_idxs):
            assert abs(v_got - x_rows[r][i_got]) < 1e-3
        # Unsorted top-k set must match sorted reference top-k multiset
        ref_sorted = sorted(x_rows[r], reverse=largest)[:k]
        got_sorted = sorted(val_rows[r], reverse=largest)
        assert max(abs(a - b) for a, b in zip(got_sorted, ref_sorted)) < 1e-3


# ---------------------------------------------------------------------------
# 6. Sparse Attention: 3D/4D block_table + token-level kv_indices (dense + paged + bwd)
# ---------------------------------------------------------------------------


def test_sparse_attention_3d_and_4d_block_table():
    B, H_q, H_kv, D = 2, 4, 2, 32
    blk_sz = 16
    num_blks = 16
    k_cache = tf.randn(num_blks, blk_sz, H_kv, D, dtype=tf.float16, device="cuda", seed=701) * 0.2
    v_cache = tf.randn(num_blks, blk_sz, H_kv, D, dtype=tf.float16, device="cuda", seed=702) * 0.2

    # 3D block_table [B, H_kv, max_blocks] with per-head block selection & -1 skipped blocks
    q1 = tf.randn(B, 1, H_q, D, dtype=tf.float16, device="cuda", seed=703)
    bt3 = tf.tensor(
        [
            [[3, 7, -1, 0], [5, 2, 11, -1]],
            [[1, 9, 4, -1], [12, 6, -1, 0]],
        ],
        dtype=tf.int32,
        device="cuda",
    )
    kvl = tf.tensor([48, 48], dtype=tf.int32, device="cuda")
    out3 = F.scaled_dot_product_attention(
        q1, k_cache, v_cache, is_causal=False, layout="bshd",
        kv_seq_len=kvl, block_table=bt3, kv_block_size=blk_sz,
    )
    # Reference per (b, h_kv)
    for bi in range(B):
        for hi in range(H_kv):
            valid_blks = [blk for blk in bt3[bi, hi].tolist()[:3] if blk >= 0]
            k_sel = tf.cat([k_cache[blk : blk + 1, :, hi : hi + 1] for blk in valid_blks], dim=1)
            v_sel = tf.cat([v_cache[blk : blk + 1, :, hi : hi + 1] for blk in valid_blks], dim=1)
            g = H_q // H_kv
            q_sub = q1[bi : bi + 1, :, hi * g : (hi + 1) * g]
            ref_sub = _reference_dense_sdpa(q_sub, k_sel, v_sel, is_causal=False)
            assert _max_diff(out3[bi : bi + 1, :, hi * g : (hi + 1) * g], ref_sub) < 1e-2

    # 4D block_table [B, H_kv, num_q_blocks, top_k_blocks] for block-sparse prefill
    Sq = 32
    q_pre = tf.randn(B, Sq, H_q, D, dtype=tf.float16, device="cuda", seed=704)
    # Note: default block_m can be >= 16; use Sq=32 and query block size check via matching blocks
    # For Sq=32, block_m in lowering_attention is 64 or 32; keep all Q rows sharing num_q_blocks=1 or
    # check num_q_blocks=2 when Sq=32. Let's inspect with num_q_blocks=1 (Sq=16) so pid_m=0 always!
    q_pre16 = q_pre[:, :16].contiguous()
    bt4 = tf.tensor(
        [
            [[[2, 5, -1]], [[8, -1, 1]]],
            [[[0, 4, 9]], [[3, 7, -1]]],
        ],
        dtype=tf.int32,
        device="cuda",
    )  # [B=2, H_kv=2, num_q_blocks=1, top_k_blocks=3]
    out4 = F.scaled_dot_product_attention(
        q_pre16, k_cache, v_cache, is_causal=False, layout="bshd",
        block_table=bt4, kv_block_size=blk_sz,
    )
    for bi in range(B):
        for hi in range(H_kv):
            valid_blks = [blk for blk in bt4[bi, hi, 0].tolist() if blk >= 0]
            k_sel = tf.cat([k_cache[blk : blk + 1, :, hi : hi + 1] for blk in valid_blks], dim=1)
            v_sel = tf.cat([v_cache[blk : blk + 1, :, hi : hi + 1] for blk in valid_blks], dim=1)
            g = H_q // H_kv
            q_sub = q_pre16[bi : bi + 1, :, hi * g : (hi + 1) * g]
            ref_sub = _reference_dense_sdpa(q_sub, k_sel, v_sel, is_causal=False)
            assert _max_diff(out4[bi : bi + 1, :, hi * g : (hi + 1) * g], ref_sub) < 1e-2


def test_sparse_attention_kv_indices_dense_paged_and_backward():
    B, Sq, Sk, H_q, H_kv, D, K_top = 2, 12, 40, 8, 2, 32, 10
    q = _leaf(tf.randn(B, Sq, H_q, D, dtype=tf.float32, device="cuda", seed=801) * 0.2)
    k = _leaf(tf.randn(B, Sk, H_kv, D, dtype=tf.float32, device="cuda", seed=802) * 0.2)
    v = _leaf(tf.randn(B, Sk, H_kv, D, dtype=tf.float32, device="cuda", seed=803) * 0.2)

    # Rank-3 [B, Sq, K_top] with some -1 padding entries
    idx_rows = []
    for bi in range(B):
        b_rows = []
        for qi in range(Sq):
            cand = [((qi * 7 + j * 3 + bi) % Sk) for j in range(K_top - 2)]
            # Deduplicate while preserving order so gather reference matches exact index weights
            uniq = list(dict.fromkeys(cand))
            while len(uniq) < K_top - 2:
                uniq.append((uniq[-1] + 1) % Sk)
            b_rows.append(uniq + [-1, -1])
        idx_rows.append(b_rows)
    kv_idx3 = tf.tensor(idx_rows, dtype=tf.int32, device="cuda")

    out = F.scaled_dot_product_attention(q, k, v, kv_indices=kv_idx3, is_causal=False, layout="bshd")
    w_grad = tf.randn(B, Sq, H_q, D, dtype=tf.float32, device="cuda", seed=804)
    (out * w_grad).sum().backward()

    # Reference via explicit gather per (b, q)
    q_ref = _leaf(q.detach())
    k_ref = _leaf(k.detach())
    v_ref = _leaf(v.detach())
    safe_idx = tf.where(kv_idx3 >= 0, kv_idx3, 0)
    k_g = tf.stack(
        [tf.gather(k_ref[bi], 0, safe_idx[bi]) for bi in range(B)], dim=0
    )  # [B, Sq, K_top, H_kv, D]
    v_g = tf.stack([tf.gather(v_ref[bi], 0, safe_idx[bi]) for bi in range(B)], dim=0)
    g = H_q // H_kv
    q_e = q_ref.reshape(B, Sq, H_kv, g, D).permute((0, 2, 1, 3, 4))  # [B, H_kv, Sq, g, D]
    k_e = k_g.permute((0, 3, 1, 2, 4))  # [B, H_kv, Sq, K_top, D]
    v_e = v_g.permute((0, 3, 1, 2, 4))
    sc = (q_e @ k_e.transpose(-1, -2)) * (1.0 / math.sqrt(D))
    vm = (kv_idx3 >= 0).reshape(B, 1, Sq, 1, K_top)
    sc_m = tf.where(vm, sc, -1e9)
    pr = tf.where(vm, F.softmax(sc_m, dim=-1), 0.0)
    ref_out = (pr @ v_e).permute((0, 2, 1, 3, 4)).reshape(B, Sq, H_q, D)
    (ref_out * w_grad).sum().backward()

    assert _max_diff(out, ref_out) < 1e-4
    assert q.grad is not None and k.grad is not None and v.grad is not None
    assert q_ref.grad is not None and k_ref.grad is not None and v_ref.grad is not None
    assert _max_diff(q.grad, q_ref.grad) < 1e-3
    assert _max_diff(k.grad, k_ref.grad) < 1e-3
    assert _max_diff(v.grad, v_ref.grad) < 1e-3

    # Paged Decode with kv_indices + block_table (H_idx = H_kv rank-4)
    blk_sz = 16
    num_blks = 8
    k16 = k.detach().half()
    v16 = v.detach().half()
    k_cache = tf.zeros((num_blks, blk_sz, H_kv, D), dtype=tf.float16, device="cuda")
    v_cache = tf.zeros((num_blks, blk_sz, H_kv, D), dtype=tf.float16, device="cuda")
    bt_rows = [[5, 2, 6], [1, 4, 7]]
    for bi in range(B):
        for p in range(Sk):
            blk = bt_rows[bi][p // blk_sz]
            off = p % blk_sz
            tf.slice_update_(
                k_cache, k16[bi : bi + 1, p : p + 1], starts=[blk, off, 0, 0], ends=[blk + 1, off + 1, H_kv, D]
            )
            tf.slice_update_(
                v_cache, v16[bi : bi + 1, p : p + 1], starts=[blk, off, 0, 0], ends=[blk + 1, off + 1, H_kv, D]
            )
    q_dec = q.detach()[:, -1:].half().contiguous()
    kv_idx4 = tf.stack([kv_idx3[:, -1:], kv_idx3[:, -1:]], dim=1)  # [B, H_kv, 1, K_top]
    bt = tf.tensor(bt_rows, dtype=tf.int32, device="cuda")
    kvl = tf.tensor([Sk, Sk], dtype=tf.int32, device="cuda")
    out_paged = F.scaled_dot_product_attention(
        q_dec, k_cache, v_cache,
        kv_indices=kv_idx4, block_table=bt, kv_seq_len=kvl, kv_block_size=blk_sz,
        is_causal=False, layout="bshd",
    )
    assert _max_diff(out_paged, ref_out[:, -1:]) < 1e-2
