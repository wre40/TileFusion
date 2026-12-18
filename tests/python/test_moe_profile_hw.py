import math
import pytest
import tilefusion as tf
import tilefusion.nn as nn
import tilefusion.nn.functional as F


def max_abs_diff(a: tf.Tensor, b: tf.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def dense_moe_reference(
    x: tf.Tensor,
    router_logits: tf.Tensor,
    w_gate_up: tf.Tensor,
    w_down: tf.Tensor,
    top_k: int,
    renormalize: bool = True,
    transpose_weights: bool = True,
) -> tf.Tensor:
    orig_shape = x.shape
    d_model = orig_shape[-1]
    num_experts = w_gate_up.shape[0]
    x_2d = x.reshape(-1, d_model).float()
    logits_2d = router_logits.reshape(-1, num_experts).float()

    probs = F.softmax(logits_2d, dim=-1)
    topk_w, topk_ids = F.topk(probs, k=top_k, dim=-1)
    if renormalize and top_k > 1:
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)

    # Pure dense reference using standard matmul + gather/scatter-free indexing
    t_count = x_2d.shape[0]
    ids_list = topk_ids.tolist()
    w_list = topk_w.tolist()
    x_list = x_2d.tolist()
    wgu_list = w_gate_up.float().tolist()
    wd_list = w_down.float().tolist()
    wgu_experts = [
        (tf.tensor(wgu_list[e], dtype=tf.float32, device=x.device).T
         if transpose_weights
         else tf.tensor(wgu_list[e], dtype=tf.float32, device=x.device))
        for e in range(num_experts)
    ]
    wd_experts = [
        (tf.tensor(wd_list[e], dtype=tf.float32, device=x.device).T
         if transpose_weights
         else tf.tensor(wd_list[e], dtype=tf.float32, device=x.device))
        for e in range(num_experts)
    ]
    out_rows = []
    for t in range(t_count):
        xt = tf.tensor([x_list[t]], dtype=tf.float32, device=x.device)
        acc = tf.zeros((1, d_model), dtype=tf.float32, device=x.device)
        for k_i in range(top_k):
            e = int(ids_list[t][k_i])
            wt = float(w_list[t][k_i])
            gu = xt @ wgu_experts[e]
            g, u = gu.chunk(2, dim=-1)
            act = F.swiglu(g, u)
            dn = act @ wd_experts[e]
            acc = acc + dn * wt
        out_rows.append(acc)
    out_2d = tf.cat(out_rows, dim=0)
    return out_2d.reshape(*orig_shape)


def test_explicit_cuda_profiling_and_hardware_profile():
    assert tf.cuda.is_available()
    hw = tf.cuda.hardware_profile()
    assert hw["sm_version"] >= 70
    assert hw["sm_count"] > 0
    assert hw["fp16_tc_tflops"] > 0.0
    assert hw["hbm_bandwidth_gbps"] > 0.0
    assert hw["l2_cache_bytes"] > 0

    # Verify offline lookup for Pro / Workstation / DataCenter GPUs (RTX 30XX onward)
    pro6000 = tf.cuda.hardware_profile(name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition")
    assert pro6000["sm_version"] == 120 and pro6000["sm_count"] == 188
    assert pro6000["l2_cache_bytes"] == (128 << 20)
    assert pro6000["hbm_bandwidth_gbps"] > 1700.0
    pro6000_srv = tf.cuda.hardware_profile(name="NVIDIA RTX PRO 6000 Blackwell Server Edition")
    assert 1500.0 < pro6000_srv["hbm_bandwidth_gbps"] < pro6000["hbm_bandwidth_gbps"]
    rtx6000_ada = tf.cuda.hardware_profile(name="NVIDIA RTX 6000 Ada Generation")
    assert rtx6000_ada["sm_version"] == 89 and rtx6000_ada["sm_count"] == 142
    rtx_a6000 = tf.cuda.hardware_profile(name="NVIDIA RTX A6000")
    assert rtx_a6000["sm_version"] == 86 and rtx_a6000["sm_count"] == 84

    # Profiling must be explicitly enabled (off by default)
    assert not tf.cuda.is_profiling_enabled()
    tf.cuda.clear_profiles()

    a = tf.randn(64, 64, dtype=tf.float16, device="cuda", seed=101)
    b = tf.randn(64, 64, dtype=tf.float16, device="cuda", seed=102)
    _ = a @ b
    tf.cuda.synchronize()
    assert len(tf.cuda.profile_history()) == 0

    with tf.cuda.profile(clear=True):
        assert tf.cuda.is_profiling_enabled()
        _ = (a @ b).relu()

    assert not tf.cuda.is_profiling_enabled()
    hist = tf.cuda.profile_history()
    assert len(hist) >= 1
    last = tf.cuda.last_profile()
    assert last["total_gpu_ms"] > 0.0
    assert len(last["records"]) >= 1
    rec = last["records"][0]
    assert rec["gpu_time_ms"] > 0.0
    assert rec["num_warps"] >= 1
    assert rec["num_stages"] >= 1
    tf.cuda.clear_profiles()


@pytest.mark.parametrize("dtype", [tf.float16, tf.bfloat16, tf.float32])
@pytest.mark.parametrize("num_tokens,top_k,block_m", [(1, 2, 16), (8, 2, 16), (48, 2, 32), (64, 4, 64)])
def test_moe_mlp_eager_and_compiled(dtype, num_tokens, top_k, block_m):
    num_experts = 8
    d_model = 64
    h_ffn = 128

    x = tf.randn(num_tokens, d_model, dtype=dtype, device="cuda", seed=201)
    logits = tf.randn(num_tokens, num_experts, dtype=dtype, device="cuda", seed=202)
    w_gu = tf.randn(num_experts, 2 * h_ffn, d_model, dtype=dtype, device="cuda", seed=203) * 0.1
    w_dn = tf.randn(num_experts, d_model, h_ffn, dtype=dtype, device="cuda", seed=204) * 0.1

    ref = dense_moe_reference(x, logits, w_gu, w_dn, top_k=top_k, renormalize=True)
    y_eager = F.moe_mlp(
        x, logits, w_gu, w_dn, top_k=top_k, renormalize=True, transpose_weights=True, block_m=block_m
    )
    assert y_eager.shape == x.shape and y_eager.dtype == dtype

    tol = 3e-2 if dtype == tf.bfloat16 else (1.5e-2 if dtype == tf.float16 else 1e-4)
    assert max_abs_diff(y_eager, ref) < tol

    @tf.compile(dynamic="enabled")
    def compiled_moe(inp, lg):
        return F.moe_mlp(inp, lg, w_gu, w_dn, top_k=top_k, renormalize=True, block_m=block_m)

    with tf.cuda.profile(clear=True):
        y_comp = compiled_moe(x, logits)

    assert y_comp.shape == x.shape and y_comp.dtype == dtype
    assert max_abs_diff(y_comp, ref) < tol

    # Verify GroupedMatmul+Split+SwiGLU fused kernel was emitted and profiled
    prof = tf.cuda.last_profile()
    names = [r["name"] for r in prof["records"]]
    assert any("grouped_matmul_split_combine" in n for n in names), f"got kernels: {names}"
    assert any("moe_combine" in n for n in names), f"got kernels: {names}"
    tf.cuda.clear_profiles()


def test_nn_moe_module_3d_and_dynamic_compile():
    moe = nn.MoE(hidden_size=64, intermediate_size=128, num_experts=6, top_k=2, dtype=tf.float16, device="cuda")
    compiled = tf.compile(moe, dynamic="enabled")

    for b, s in [(1, 1), (2, 12), (4, 16)]:
        x = tf.randn(b, s, 64, dtype=tf.float16, device="cuda", seed=300 + b * 10 + s)
        y_eager = moe(x)
        y_comp = compiled(x)
        assert y_eager.shape == (b, s, 64)
        assert y_comp.shape == (b, s, 64)
        assert max_abs_diff(y_eager, y_comp) < 2e-2


def differentiable_dense_moe_ref(
    x: tf.Tensor,
    router_logits: tf.Tensor,
    w_gate_up: tf.Tensor,
    w_down: tf.Tensor,
    top_k: int,
) -> tf.Tensor:
    probs = F.softmax(router_logits.float(), dim=-1)
    topk_w, topk_ids = F.topk(probs, k=top_k, dim=-1)
    if top_k > 1:
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
    ids_list = topk_ids.tolist()
    T, D = x.shape
    out_rows = []
    for t in range(T):
        xt = x[t : t + 1].float()
        acc = tf.zeros((1, D), dtype=tf.float32, device=x.device)
        for k_i in range(top_k):
            e = int(ids_list[t][k_i])
            gu = xt @ w_gate_up[e].float().T
            g, u = gu.chunk(2, dim=-1)
            dn = F.swiglu(g, u) @ w_down[e].float().T
            acc = acc + dn * topk_w[t : t + 1, k_i : k_i + 1]
        out_rows.append(acc)
    return tf.cat(out_rows, dim=0)


@pytest.mark.parametrize("dtype", [tf.float32, tf.float16, tf.bfloat16])
def test_moe_mlp_autograd_eager_and_compiled(dtype):
    num_tokens, d_model, h_ffn, num_experts, top_k = 16, 64, 64, 6, 2
    x0 = tf.randn(num_tokens, d_model, dtype=dtype, device="cuda", seed=401)
    lg0 = tf.randn(num_tokens, num_experts, dtype=dtype, device="cuda", seed=402)
    wgu0 = tf.randn(num_experts, 2 * h_ffn, d_model, dtype=dtype, device="cuda", seed=403) * 0.1
    wdn0 = tf.randn(num_experts, d_model, h_ffn, dtype=dtype, device="cuda", seed=404) * 0.1

    xr, lgr, wgur, wdnr = x0.clone(), lg0.clone(), wgu0.clone(), wdn0.clone()
    for t in (xr, lgr, wgur, wdnr):
        t.requires_grad = True
    ref_out = differentiable_dense_moe_ref(xr, lgr, wgur, wdnr, top_k=top_k)
    ref_loss = (ref_out * ref_out).sum()
    ref_loss.backward()

    xe, lge, wgue, wdne = x0.clone(), lg0.clone(), wgu0.clone(), wdn0.clone()
    for t in (xe, lge, wgue, wdne):
        t.requires_grad = True
    ye = F.moe_mlp(xe, lge, wgue, wdne, top_k=top_k, renormalize=True, block_m=16)
    le = (ye.float() * ye.float()).sum()
    le.backward()

    xc, lgc, wguc, wdnc = x0.clone(), lg0.clone(), wgu0.clone(), wdn0.clone()
    for t in (xc, lgc, wguc, wdnc):
        t.requires_grad = True

    @tf.compile(dynamic=False)
    def step(xi, lgi, wgi, wdi):
        y = F.moe_mlp(xi, lgi, wgi, wdi, top_k=top_k, renormalize=True, block_m=16)
        l = (y.float() * y.float()).sum()
        l.backward()
        return l.detach()

    _ = step(xc, lgc, wguc, wdnc)

    rtol, atol = (1e-4, 1e-4) if dtype == tf.float32 else ((2e-2, 2e-2) if dtype == tf.float16 else (5e-2, 5e-2))
    for g_ref, g_eag, g_cmp in [
        (xr.grad, xe.grad, xc.grad),
        (lgr.grad, lge.grad, lgc.grad),
        (wgur.grad, wgue.grad, wguc.grad),
        (wdnr.grad, wdne.grad, wdnc.grad),
    ]:
        assert g_ref is not None and g_eag is not None and g_cmp is not None
        tf.testing.assert_close(g_eag.float(), g_ref.float(), rtol=rtol, atol=atol)
        tf.testing.assert_close(g_cmp.float(), g_ref.float(), rtol=rtol, atol=atol)


def test_nn_moe_training_step_with_optimizer():
    moe = nn.MoE(hidden_size=64, intermediate_size=128, num_experts=4, top_k=2, dtype=tf.bfloat16, device="cuda")
    opt = tf.optim.AdamW(list(moe.parameters()), lr=1e-2, fused_bucket=True)
    opt.zero_grad(set_to_none=False)
    x = tf.randn(2, 16, 64, dtype=tf.bfloat16, device="cuda", seed=501)
    target = tf.zeros((2, 16, 64), dtype=tf.bfloat16, device="cuda")

    @tf.compile(dynamic=False)
    def train_step(inp, tgt):
        y = moe(inp)
        diff = y.float() - tgt.float()
        loss = (diff * diff).mean()
        loss.backward()
        return loss.detach()

    l0 = float(train_step(x, target).item())
    opt.step()
    opt.zero_grad(set_to_none=False)
    l1 = float(train_step(x, target).item())
    assert l1 < l0


def test_nn_moe_3d_muon_and_cuda_graph_and_dual_dynamic():
    # 1. 3D BatchedMuonBucket on multi-layer MoE weights + CUDAGraph capture/replay
    m1 = nn.MoE(hidden_size=64, intermediate_size=128, num_experts=4, top_k=2, dtype=tf.bfloat16, device="cuda")
    m2 = nn.MoE(hidden_size=64, intermediate_size=128, num_experts=4, top_k=2, dtype=tf.bfloat16, device="cuda")
    muon_3d = [m1.w_gate_up, m2.w_gate_up, m1.w_down, m2.w_down]
    other = [m1.gate.weight, m2.gate.weight]
    opt = tf.optim.Muon(
        [
            {"params": muon_3d, "lr": 0.02, "use_muon": True},
            {"params": other, "lr": 1e-2, "use_muon": False},
        ],
        fused_bucket=True,
        master_dtype=tf.float32,
    )
    opt.zero_grad(set_to_none=False)

    x_buf = tf.randn(2, 16, 64, dtype=tf.bfloat16, device="cuda", seed=601)
    loss_buf = tf.zeros((), dtype=tf.float32, device="cuda")

    @tf.compile(dynamic=False)
    def fwd_bwd(inp):
        y = m2(m1(inp))
        l = (y.float() * y.float()).mean()
        l.backward()
        return l.detach()

    # Warmup before CUDA Graph capture
    l_warm = fwd_bwd(x_buf)
    loss_buf.copy_(l_warm)
    opt.step()
    opt.zero_grad(set_to_none=False)
    tf.cuda.synchronize()

    g = tf.cuda.CUDAGraph()
    with tf.cuda.graph(g):
        loss_buf.copy_(fwd_bwd(x_buf))
    tf.cuda.synchronize()
    assert g.is_captured

    l_before = float(loss_buf.item())
    opt.step()
    opt.zero_grad(set_to_none=False)
    g.replay()
    tf.cuda.synchronize()
    l_after = float(loss_buf.item())
    assert l_after < l_before

    # 2. Dual-dynamic (B, S) MoE forward+backward with zero recompiles
    m_dyn = nn.MoE(hidden_size=64, intermediate_size=128, num_experts=4, top_k=2, dtype=tf.float16, device="cuda")

    @tf.compile(
        dynamic="enabled",
        dynamic_dims=[
            tf.DynamicDimSpec(0, 0, tf.DimSpec("B", 1, 8, 1)),
            tf.DynamicDimSpec(0, 1, tf.DimSpec("S", 1, 32, 1)),
        ],
    )
    def dyn_fwd_bwd(inp):
        y = m_dyn(inp)
        l = (y.float() * y.float()).sum()
        l.backward()
        return l.detach()

    for b, s in [(2, 8), (3, 12), (4, 16)]:
        m_dyn.zero_grad(set_to_none=True)
        xd = tf.randn(b, s, 64, dtype=tf.float16, device="cuda", seed=700 + b * 10 + s)
        ld = dyn_fwd_bwd(xd)
        assert float(ld.item()) >= 0.0
        assert m_dyn.w_gate_up.grad is not None and m_dyn.gate.weight.grad is not None

    assert dyn_fwd_bwd.stats()["compile_count"] == 1


def test_w8a16_int8_matmul_prologue_fusion():
    x = tf.randn(16, 64, dtype=tf.float16, device="cuda", seed=801)
    w_i8 = tf.randint(-64, 64, (64, 128), dtype=tf.int8, device="cuda")
    scale = tf.ones((1, 128), dtype=tf.float16, device="cuda") * 0.02

    @tf.compile(dynamic=False)
    def w8a16_linear(a, w_q, s):
        return (a @ w_q.to(tf.float16)) * s

    expl = w8a16_linear.explain(x, w_i8, scale, include_ir=False)
    assert expl.num_kernels == 1, f"expected single fused W8A16 matmul kernel, got {expl.num_kernels}"
    y = w8a16_linear(x, w_i8, scale)
    ref = (x.float() @ w_i8.float()) * scale.float()
    tf.testing.assert_close(y.float(), ref, rtol=2e-2, atol=2e-2)
