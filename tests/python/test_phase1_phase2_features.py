import math
import pytest
import tilefusion as tf
import tilefusion.nn.functional as F


def _ref_attention(q, k, v, is_causal=False, kv_seq_len=None):
    # q: [B, Sq, Hq, D], k: [B, Sk, Hkv, D], v: [B, Sk, Hkv, D] (all lists on host f32)
    ql = q.float().tolist()
    kl = k.float().tolist()
    vl = v.float().tolist()
    B, Sq, Hq, D = q.shape
    _, Sk, Hkv, _ = k.shape
    grp = Hq // Hkv
    scale = 1.0 / math.sqrt(D)
    kv_lens = kv_seq_len.tolist() if kv_seq_len is not None else [Sk] * B

    out = [[[[0.0] * D for _ in range(Hq)] for _ in range(Sq)] for _ in range(B)]
    for b in range(B):
        eff_sk = int(kv_lens[b])
        offset = eff_sk - Sq
        for sq_i in range(Sq):
            for hq in range(Hq):
                hk = hq // grp
                scores = []
                mx = -1e30
                for sk_i in range(eff_sk):
                    if is_causal and sk_i > sq_i + offset:
                        continue
                    dot = sum(ql[b][sq_i][hq][d] * kl[b][sk_i][hk][d] for d in range(D)) * scale
                    scores.append((sk_i, dot))
                    if dot > mx:
                        mx = dot
                exps = [(sk_i, math.exp(s - mx)) for sk_i, s in scores]
                denom = sum(e for _, e in exps)
                for d in range(D):
                    acc = sum((e / denom) * vl[b][sk_i][hk][d] for sk_i, e in exps)
                    out[b][sq_i][hq][d] = acc
    return out


def _max_abs_nested(a, b):
    if isinstance(a, list):
        return max(_max_abs_nested(x, y) for x, y in zip(a, b))
    return abs(float(a) - float(b))


def test_cuda_graph_zero_memory_bloat():
    M, K, N = 512, 512, 512
    x = tf.randn(M, K, dtype=tf.float16, device="cuda", seed=1)
    w = tf.randn(K, N, dtype=tf.float16, device="cuda", seed=2)
    rw = tf.ones((N,), dtype=tf.float16, device="cuda")

    def block(inp):
        y = inp @ w
        return F.rms_norm(y, rw)

    fn = tf.compile(block, fullgraph=True)

    # Warmup outside graph
    pool = tf.cuda.graph_pool_handle()
    for _ in range(2):
        _ = fn(x)
    tf.cuda.synchronize()
    tf.cuda.empty_cache()

    mem_before = tf.cuda.memory_stats()["allocated_bytes"]
    g = tf.cuda.CUDAGraph(pool=pool)
    with tf.cuda.graph(g, pool=pool):
        out = fn(x)
    tf.cuda.synchronize()
    mem_after_capture = tf.cuda.memory_stats()["allocated_bytes"]

    for _ in range(3):
        x.copy_(x)
        g.replay()
    tf.cuda.synchronize()
    mem_after_replay = tf.cuda.memory_stats()["allocated_bytes"]

    bloat_mb = (mem_after_replay - mem_before) / (1024 * 1024)
    capture_delta_mb = (mem_after_capture - mem_before) / (1024 * 1024)
    assert out.shape == (M, N)
    assert capture_delta_mb < 32.0, f"Unexpected CUDA Graph capture bloat: {capture_delta_mb:.2f} MiB"
    assert bloat_mb < 32.0, f"Unexpected CUDA Graph replay bloat: {bloat_mb:.2f} MiB"
    assert mem_after_replay <= mem_after_capture


def test_slice_update_scatter_update_and_inplace_views():
    # 1. Functional slice_update with 0-D device dynamic_pos inside @tf.compile + CUDAGraph
    B, MaxS, H, D = 1, 16, 2, 32
    k_cache = tf.zeros((B, MaxS, H, D), dtype=tf.float16, device="cuda")
    k_new = tf.randn(B, 1, H, D, dtype=tf.float16, device="cuda", seed=11)
    pos_buf = tf.zeros((1,), dtype=tf.int32, device="cuda")

    def kv_write_step(cache, new_k, pos_t):
        return tf.slice_update(
            cache,
            new_k,
            starts=[0, 0, 0, 0],
            ends=[B, 1, H, D],
            dynamic_pos=pos_t,
            dynamic_axis=1,
        )

    fn = tf.compile(kv_write_step, fullgraph=True)
    for step_idx in (0, 3, 7):
        pos_buf.fill_(step_idx)
        out = fn(k_cache, k_new, pos_buf)
        tf.cuda.synchronize()
        diff = (out[:, step_idx : step_idx + 1] - k_new).abs().max().item()
        assert diff == 0.0

    # 2. View-aware in-place slice & transpose mutations
    base = tf.zeros((4, 8), dtype=tf.float32, device="cuda")
    src = tf.ones((2, 4), dtype=tf.float32, device="cuda") * 3.0
    base[1:3, 2:6].copy_(src)
    base[0:2, 1:3].add_(2.0)
    bl = base.tolist()
    assert bl[1][2] == pytest.approx(5.0)
    assert bl[2][5] == pytest.approx(3.0)
    assert bl[0][1] == pytest.approx(2.0)
    assert bl[3][7] == pytest.approx(0.0)

    # 3. ScatterUpdateOp
    dst = tf.zeros((6, 4), dtype=tf.float32, device="cuda")
    idx = tf.tensor([1, 4], dtype=tf.int32, device="cuda")
    upd = tf.tensor([[10.0, 20.0, 30.0, 40.0], [5.0, 6.0, 7.0, 8.0]], dtype=tf.float32, device="cuda")
    res = tf.scatter_update(dst, 0, idx, upd)
    rl = res.tolist()
    assert rl[1] == [10.0, 20.0, 30.0, 40.0]
    assert rl[4] == [5.0, 6.0, 7.0, 8.0]
    assert rl[0] == [0.0, 0.0, 0.0, 0.0]


def test_attention_decode_split_kv_and_paged_kv():
    # 1. Decode Split-KV FlashDecoding (Sq=1, Sk=512 -> split_kv > 1, causal GQA)
    B, Hq, Hkv, Sq, Sk, D = 2, 4, 2, 1, 512, 64
    q = tf.randn(B, Sq, Hq, D, dtype=tf.float16, device="cuda", seed=21) * 0.5
    k = tf.randn(B, Sk, Hkv, D, dtype=tf.float16, device="cuda", seed=22) * 0.5
    v = tf.randn(B, Sk, Hkv, D, dtype=tf.float16, device="cuda", seed=23) * 0.5
    kv_len = tf.tensor([31, 417], dtype=tf.int32, device="cuda")

    out = F.scaled_dot_product_attention(q, k, v, is_causal=True, layout="bshd", kv_seq_len=kv_len)
    ref = _ref_attention(q, k, v, is_causal=True, kv_seq_len=kv_len)
    assert _max_abs_nested(out.float().tolist(), ref) < 3e-3

    # 2. Paged KV Cache parity vs contiguous KV (bshd physical blocks: [num_blocks, block_size, Hkv, D])
    block_size = 32
    max_blocks = Sk // block_size
    num_phys_blocks = B * max_blocks
    perm = list(reversed(range(num_phys_blocks)))
    k_blocks = k.reshape(num_phys_blocks, block_size, Hkv, D)
    v_blocks = v.reshape(num_phys_blocks, block_size, Hkv, D)
    # Gather into reversed physical block table
    inv_idx = tf.tensor(perm, dtype=tf.int32, device="cuda")
    k_paged = tf.gather(k_blocks, 0, inv_idx)
    v_paged = tf.gather(v_blocks, 0, inv_idx)
    table_list = [[perm[b * max_blocks + m] for m in range(max_blocks)] for b in range(B)]
    block_table = tf.tensor(table_list, dtype=tf.int32, device="cuda")

    out_paged = F.scaled_dot_product_attention(
        q,
        k_paged,
        v_paged,
        is_causal=True,
        layout="bshd",
        kv_seq_len=kv_len,
        block_table=block_table,
        kv_block_size=block_size,
    )
    assert (out_paged - out).abs().max().item() < 2e-3


def test_rope_kv_cache_write_fusion():
    B, S, H, D = 2, 1, 4, 64
    MaxS = 16
    x = tf.randn(B, S, H, D, dtype=tf.float16, device="cuda", seed=31)
    cos = tf.randn(MaxS, D // 2, dtype=tf.float16, device="cuda", seed=32)
    sin = tf.randn(MaxS, D // 2, dtype=tf.float16, device="cuda", seed=33)
    kv_cache = tf.zeros((B, MaxS, H, D), dtype=tf.float16, device="cuda")
    pos_step = tf.tensor([5], dtype=tf.int32, device="cuda")

    cos1 = cos[:1].contiguous()
    sin1 = sin[:1].contiguous()

    def rope_kv(t, c, s, cache, p):
        rot = F.rope(t, c, s, layout="bshd")
        tf.slice_update_(
            cache, rot, starts=[0, 0, 0, 0], ends=[B, 1, H, D], dynamic_pos=p, dynamic_axis=1
        )
        return cache

    fn = tf.compile(rope_kv, fullgraph=True)
    out = fn(x, cos1, sin1, kv_cache, pos_step)
    ref_rot = F.rope(x, cos1, sin1, layout="bshd")
    assert (out[:, 5:6] - ref_rot).abs().max().item() < 1e-3

    # Verify RoPE + SliceUpdate fused into 1 single kernel (`rope_kv_write`) in compiled diagnostics!
    expl = fn.explain(x, cos1, sin1, kv_cache, pos_step)
    assert expl.num_kernels == 1, f"Expected 1 fused kernel, got {expl}"


def test_sample_tokens_modes():
    logits = tf.tensor(
        [
            [0.1, 5.0, -1.0, 2.0, 0.5],
            [-2.0, 0.0, 1.0, 9.0, 3.0],
        ],
        dtype=tf.float32,
        device="cuda",
    )

    # 1. Greedy argmax
    g_tok = F.sample_tokens(logits, greedy=True)
    assert g_tok.tolist() == [1, 3]

    # 2. Pure 1-kernel Online Gumbel-Max with 0-D device scalar seed/offset
    seed = tf.tensor([42], dtype=tf.int64, device="cuda")
    offset = tf.tensor([0], dtype=tf.int64, device="cuda")
    s1 = F.sample_tokens(logits, temperature=0.8, seed=seed, offset=offset)
    s2 = F.sample_tokens(logits, temperature=0.8, seed=seed, offset=offset)
    assert s1.tolist() == s2.tolist()
    assert all(0 <= t < 5 for t in s1.tolist())

    # 3. 2-stage Top-K + Top-P sampling -> row 0 must only sample from {1, 3}
    logits_sharp = tf.tensor(
        [
            [0.0, 10.0, -50.0, 9.0, -50.0],
            [-50.0, -50.0, 12.0, 0.0, -50.0],
        ],
        dtype=tf.float32,
        device="cuda",
    )
    tp_tok = F.sample_tokens(logits_sharp, temperature=0.5, top_k=2, top_p=0.95, seed=seed, offset=offset)
    tl = tp_tok.tolist()
    assert tl[0] in (1, 3)
    assert tl[1] == 2


def test_dequant_w4_and_w4a16_w8a16_fusion():
    M, K, N = 32, 64, 64
    group_size = 32
    num_groups = K // group_size

    # Generate random 4-bit unsigned nibbles [0..15] packed into uint8 [K, N/2]
    tf.manual_seed(51)
    nib_lo = tf.randint(0, 16, (K, N // 2), dtype=tf.int32, device="cuda")
    nib_hi = tf.randint(0, 16, (K, N // 2), dtype=tf.int32, device="cuda")
    packed_u8 = ((nib_hi << 4) | nib_lo).to(tf.uint8)
    scales = (tf.randn(num_groups, N, dtype=tf.float16, device="cuda", seed=53) * 0.1).abs() + 0.05
    zeros = tf.ones((num_groups, N), dtype=tf.float16, device="cuda") * 8.0

    # 1. Standalone dequant_w4 parity
    dq = F.dequant_w4(packed_u8, scales, zeros, group_size=group_size, out_dtype=tf.float16)
    lo_f = nib_lo.float()
    hi_f = nib_hi.float()
    # Compare even/odd columns via reshape/concat check on host
    dq_l = dq.float().tolist()
    lo_l = lo_f.tolist()
    hi_l = hi_f.tolist()
    sc_l = scales.float().tolist()
    max_err = 0.0
    for k in range(K):
        g = k // group_size
        for j in range(N // 2):
            ref_e = (lo_l[k][j] - 8.0) * sc_l[g][2 * j]
            ref_o = (hi_l[k][j] - 8.0) * sc_l[g][2 * j + 1]
            max_err = max(max_err, abs(dq_l[k][2 * j] - ref_e), abs(dq_l[k][2 * j + 1] - ref_o))
    assert max_err < 1e-2

    # 2. Fused W4A16 MatmulOp prologue fusion (num_kernels == 1)
    x = tf.randn(M, K, dtype=tf.float16, device="cuda", seed=54) * 0.5
    ref_mm = tf.matmul(x, dq)

    def w4a16_mm(a, qw, sc, zp):
        w = F.dequant_w4(qw, sc, zp, group_size=group_size, out_dtype=tf.float16)
        return tf.matmul(a, w)

    fn = tf.compile(w4a16_mm, fullgraph=True)
    fused_mm = fn(x, packed_u8, scales, zeros)
    assert (fused_mm - ref_mm).abs().max().item() < 5e-2
    assert fn.explain(x, packed_u8, scales, zeros).num_kernels == 1

    # 3. Fused W8A16 & W4A16 MoE GroupedMatmul prologue fusion (num_kernels == 1)
    E, T, K_m, N_m, top_k = 4, 16, 64, 64, 2
    xm = tf.randn(T, K_m, dtype=tf.float16, device="cuda", seed=61) * 0.5
    topk_ids = tf.randint(0, E, (T, top_k), dtype=tf.int32, device="cuda")
    sorted_ids, inv_perm, exp_offs, tile_e, tile_m, n_tiles = F.moe_align_sort(
        topk_ids, num_experts=E, block_m=32
    )
    w_i8 = tf.randint(-120, 120, (E, K_m, N_m), dtype=tf.int32, device="cuda").to(tf.int8)

    def w8_gmm(a, wi8, sids, eoffs, te, tm, nt):
        return F.grouped_matmul(
            a, wi8.to(tf.float16), sids, eoffs, te, tm, nt,
            input_mode="indirect_token_slot", gather_k=top_k, block_m=32
        )

    fn_w8 = tf.compile(w8_gmm, fullgraph=True)
    out_w8 = fn_w8(xm, w_i8, sorted_ids, exp_offs, tile_e, tile_m, n_tiles)
    ref_w8 = F.grouped_matmul(
        xm, w_i8.to(tf.float16), sorted_ids, exp_offs, tile_e, tile_m, n_tiles,
        input_mode="indirect_token_slot", gather_k=top_k, block_m=32
    )
    assert (out_w8 - ref_w8).abs().max().item() < 1e-2
    assert fn_w8.explain(xm, w_i8, sorted_ids, exp_offs, tile_e, tile_m, n_tiles).num_kernels == 1

    qw_e = ((tf.randint(0, 16, (E, K_m, N_m // 2), dtype=tf.int32, device="cuda") << 4)
            | tf.randint(0, 16, (E, K_m, N_m // 2), dtype=tf.int32, device="cuda")).to(tf.uint8)
    sc_e = (tf.randn(E, K_m // group_size, N_m, dtype=tf.float16, device="cuda", seed=62) * 0.1).abs() + 0.05

    def w4_gmm(a, qw, sc, sids, eoffs, te, tm, nt):
        w = F.dequant_w4(qw, sc, None, group_size=group_size, out_dtype=tf.float16)
        return F.grouped_matmul(
            a, w, sids, eoffs, te, tm, nt,
            input_mode="indirect_token_slot", gather_k=top_k, block_m=32
        )

    fn_w4 = tf.compile(w4_gmm, fullgraph=True)
    out_w4 = fn_w4(xm, qw_e, sc_e, sorted_ids, exp_offs, tile_e, tile_m, n_tiles)
    ref_w4 = F.grouped_matmul(
        xm, F.dequant_w4(qw_e, sc_e, None, group_size=group_size, out_dtype=tf.float16),
        sorted_ids, exp_offs, tile_e, tile_m, n_tiles,
        input_mode="indirect_token_slot", gather_k=top_k, block_m=32
    )
    assert (out_w4 - ref_w4).abs().max().item() < 5e-2
    assert fn_w4.explain(xm, qw_e, sc_e, sorted_ids, exp_offs, tile_e, tile_m, n_tiles).num_kernels == 1
