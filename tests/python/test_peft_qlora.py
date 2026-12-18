from __future__ import annotations

import pytest
import tilefusion as tf
from tilefusion._typing import QuantFormat
import tilefusion.nn as nn
import tilefusion.nn.functional as F
from tilefusion.peft import (
    NF4_TABLE,
    DoRALinear,
    LoRALinear,
    LoRAMoE,
    LoraConfig,
    MultiLoRALinear,
    QuantizedLinear,
    adapter_state_dict,
    inject_lora,
    load_adapter_state_dict,
    mark_only_lora_as_trainable,
    merge_and_unload,
    quantize_w4,
    quantize_w8,
    set_adapter_scale,
)

pytestmark = pytest.mark.skipif(
    not tf.cuda.is_available(), reason="CUDA is required for PEFT/QLoRA tests"
)


def _max_abs_diff(a: tf.Tensor, b: tf.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def test_w4_formats_numeric_accuracy():
    K, N = 64, 64
    group_size = 32
    tf.manual_seed(101)
    nib_lo = tf.randint(0, 16, (K, N // 2), dtype=tf.int32, device="cuda")
    nib_hi = tf.randint(0, 16, (K, N // 2), dtype=tf.int32, device="cuda")
    qw = ((nib_hi << 4) | nib_lo).to(tf.uint8)
    scales = (
        tf.randn(K // group_size, N, dtype=tf.float16, device="cuda", seed=102).abs()
        * 0.1
        + 0.05
    )
    zeros = tf.ones((K // group_size, N), dtype=tf.float16, device="cuda") * 7.0

    lo_l = nib_lo.tolist()
    hi_l = nib_hi.tolist()
    sc_l = scales.float().tolist()
    zp_l = zeros.float().tolist()

    # 1. uint4_affine
    dq_aff = F.dequant_w4(
        qw, scales, zeros, group_size=group_size, out_dtype=tf.float16, format="uint4_affine"
    )
    dq_l = dq_aff.float().tolist()
    max_err = 0.0
    for k in range(K):
        g = k // group_size
        for j in range(N // 2):
            max_err = max(
                max_err,
                abs(dq_l[k][2 * j] - (lo_l[k][j] - zp_l[g][2 * j]) * sc_l[g][2 * j]),
                abs(dq_l[k][2 * j + 1] - (hi_l[k][j] - zp_l[g][2 * j + 1]) * sc_l[g][2 * j + 1]),
            )
    assert max_err < 1e-2

    # 2. int4_sym
    dq_sym = tf.dequant_w4(
        qw, scales, None, group_size=group_size, out_dtype=tf.float16, format="int4_sym"
    )
    dq_l = dq_sym.float().tolist()
    max_err = 0.0
    for k in range(K):
        g = k // group_size
        for j in range(N // 2):
            max_err = max(
                max_err,
                abs(dq_l[k][2 * j] - (lo_l[k][j] - 8.0) * sc_l[g][2 * j]),
                abs(dq_l[k][2 * j + 1] - (hi_l[k][j] - 8.0) * sc_l[g][2 * j + 1]),
            )
    assert max_err < 1e-2

    # 3. nf4_lut
    dq_nf4 = F.dequant_w4(
        qw, scales, None, group_size=group_size, out_dtype=tf.float16, format="nf4_lut"
    )
    dq_l = dq_nf4.float().tolist()
    max_err = 0.0
    for k in range(K):
        g = k // group_size
        for j in range(N // 2):
            max_err = max(
                max_err,
                abs(dq_l[k][2 * j] - NF4_TABLE[lo_l[k][j]] * sc_l[g][2 * j]),
                abs(dq_l[k][2 * j + 1] - NF4_TABLE[hi_l[k][j]] * sc_l[g][2 * j + 1]),
            )
    assert max_err < 1e-2

    # 4. zeros rejected for nf4_lut / int4_sym
    with pytest.raises(RuntimeError):
        F.dequant_w4(qw, scales, zeros, group_size=group_size, format="nf4_lut")
    with pytest.raises(RuntimeError):
        F.dequant_w4(qw, scales, zeros, group_size=group_size, format="int4_sym")

    # 5. quantize_w4 + dequant_w4 roundtrip + QuantizedLinear.from_linear across all formats
    lin = nn.Linear(64, 48, bias=True, device="cuda", dtype=tf.float16)
    x = tf.randn(8, 64, dtype=tf.float16, device="cuda", seed=103) * 0.5
    y_fp = lin(x)
    for fmt, tol in (("nf4_lut", 0.35), ("int4_sym", 0.35), ("uint4_affine", 0.35), ("w8", 0.05)):
        qlin = QuantizedLinear.from_linear(lin, quant_type=fmt, group_size=32)
        y_q = qlin(x)
        assert _max_abs_diff(y_q, y_fp) < tol

    # Also check quantize_w8 helper directly
    w_t = tf.randn(32, 64, dtype=tf.float16, device="cuda", seed=104)
    qw8, sc8 = quantize_w8(w_t)
    assert qw8.dtype == tf.int8 and qw8.shape == (32, 64)
    assert sc8.shape == (32,)
    assert _max_abs_diff(qw8.to(tf.float16) * sc8.unsqueeze(-1), w_t) < 0.05

    qw4, sc4, zp4 = quantize_w4(w_t, group_size=16, format="nf4_lut")
    assert qw4.dtype == tf.uint8 and qw4.shape == (32, 32)
    assert sc4.shape == (2, 64) and zp4 is None


@pytest.mark.parametrize("fmt", ["nf4_lut", "int4_sym", "uint4_affine"])
def test_qlora_fused_forward_and_backward_dx_one_kernel(fmt: QuantFormat):
    M, O, I = 32, 64, 64
    group_size = 32
    w_src = tf.randn(O, I, dtype=tf.float16, device="cuda", seed=201) * 0.5
    qw, sc, zp = quantize_w4(w_src, group_size=group_size, format=fmt)
    assert not qw.requires_grad and not sc.requires_grad

    x = tf.randn(M, I, dtype=tf.float16, device="cuda", seed=202) * 0.5
    dy = tf.randn(M, O, dtype=tf.float16, device="cuda", seed=203) * 0.5

    # Reference dequantized weight [O, I]
    w_ref = F.dequant_w4(qw, sc, zp, group_size=group_size, out_dtype=tf.float16, format=fmt)
    ref_fwd = tf.matmul(x, w_ref.transpose(-1, -2))
    ref_dx = tf.matmul(dy, w_ref)

    # 1. Forward X @ dequant_w4(W).T compiles to 1 single fused kernel
    @tf.compile(fullgraph=True, dynamic=False)
    def fused_fwd(inp, qweight, scales, zeros=None):
        w = F.dequant_w4(qweight, scales, zeros, group_size=group_size, out_dtype=tf.float16, format=fmt)
        return tf.matmul(inp, w.transpose(-1, -2))

    expl_fwd = fused_fwd.explain(x, qw, sc, zp)
    assert expl_fwd.num_kernels == 1, f"expected 1 fwd kernel for {fmt}, got {expl_fwd.num_kernels}"
    assert "dequant_w4" not in expl_fwd.compiled_program
    out_fwd = fused_fwd(x, qw, sc, zp)
    assert _max_abs_diff(out_fwd, ref_fwd) < 5e-2

    # 2. Backward dX = dY @ dequant_w4(W) compiles to 1 single fused kernel (dW skipped!)
    x_req = x.detach()
    x_req.requires_grad = True

    @tf.compile(fullgraph=True, dynamic=False)
    def fused_bwd_dx(inp, grad_out, qweight, scales, zeros=None):
        w = F.dequant_w4(qweight, scales, zeros, group_size=group_size, out_dtype=tf.float16, format=fmt)
        y = tf.matmul(inp, w.transpose(-1, -2))
        y.backward(grad_out)

    x_req.zero_grad_()
    expl_bwd = fused_bwd_dx.explain(x_req, dy, qw, sc, zp)
    assert expl_bwd.num_kernels == 1, f"expected 1 bwd_dx kernel for {fmt}, got {expl_bwd.num_kernels}"
    assert "dequant_w4" not in expl_bwd.compiled_program
    x_req.zero_grad_()
    fused_bwd_dx(x_req, dy, qw, sc, zp)
    assert x_req.grad is not None
    assert _max_abs_diff(x_req.grad, ref_dx) < 5e-2

    # 3. Also verify Matmul(dY, dequant_w4(W_kn).T) backward dX when W is stored [K, N]
    qw_kn, sc_kn, zp_kn = quantize_w4(w_src.transpose(0, 1).contiguous(), group_size=group_size, format=fmt)
    w_kn_ref = F.dequant_w4(qw_kn, sc_kn, zp_kn, group_size=group_size, out_dtype=tf.float16, format=fmt)
    ref_dx_kn = tf.matmul(dy, w_kn_ref.transpose(-1, -2))

    @tf.compile(fullgraph=True, dynamic=False)
    def fused_bwd_dx_kn(inp, grad_out, qweight, scales, zeros=None):
        w = F.dequant_w4(qweight, scales, zeros, group_size=group_size, out_dtype=tf.float16, format=fmt)
        y = tf.matmul(inp, w)
        y.backward(grad_out)

    x_req.zero_grad_()
    expl_bwd_kn = fused_bwd_dx_kn.explain(x_req, dy, qw_kn, sc_kn, zp_kn)
    assert expl_bwd_kn.num_kernels == 1, f"expected 1 bwd_dx_kn kernel, got {expl_bwd_kn.num_kernels}"
    x_req.zero_grad_()
    fused_bwd_dx_kn(x_req, dy, qw_kn, sc_kn, zp_kn)
    assert x_req.grad is not None
    assert _max_abs_diff(x_req.grad, ref_dx_kn) < 5e-2

    # 4. Joint Fwd+Bwd in one compiled step uses 2 Matmul kernels (0 standalone dequant_w4)
    @tf.compile(fullgraph=True, dynamic=False)
    def fused_fwd_bwd(inp, grad_out, qweight, scales, zeros=None):
        w = F.dequant_w4(qweight, scales, zeros, group_size=group_size, out_dtype=tf.float16, format=fmt)
        y = F.linear(inp, w)
        y.backward(grad_out)
        return y

    x_req.zero_grad_()
    expl_fb = fused_fwd_bwd.explain(x_req, dy, qw, sc, zp)
    assert expl_fb.num_kernels == 2, f"expected 2 kernels for fwd+bwd, got {expl_fb.num_kernels}"
    assert "dequant_w4" not in expl_fb.compiled_program
    x_req.zero_grad_()
    y_fb = fused_fwd_bwd(x_req, dy, qw, sc, zp)
    assert _max_abs_diff(y_fb, ref_fwd) < 5e-2
    assert x_req.grad is not None
    assert _max_abs_diff(x_req.grad, ref_dx) < 5e-2


def test_dequant_w4_scales_autograd():
    K, N, group_size = 32, 32, 16
    w_src = tf.randn(K, N, dtype=tf.float32, device="cuda", seed=250)
    qw, sc, _ = quantize_w4(w_src, group_size=group_size, format="nf4_lut")
    sc_param = sc.detach()
    sc_param.requires_grad = True
    x = tf.randn(8, K, dtype=tf.float32, device="cuda", seed=251)

    w_dq = F.dequant_w4(qw, sc_param, None, group_size=group_size, out_dtype=tf.float32, format="nf4_lut")
    loss = tf.matmul(x, w_dq).sum()
    loss.backward()
    assert sc_param.grad is not None

    # Reference scale gradient
    w_unit = F.dequant_w4(
        qw, tf.ones_like(sc), None, group_size=group_size, out_dtype=tf.float32, format="nf4_lut"
    )
    dw_ref = tf.matmul(x.transpose(0, 1), tf.ones((8, N), dtype=tf.float32, device="cuda"))
    ref_sc_grad = (dw_ref * w_unit).reshape((K // group_size, group_size, N)).sum(dim=1)
    assert _max_abs_diff(sc_param.grad, ref_sc_grad) < 1e-3


def test_grouped_matmul_w4_transposed_fusion():
    E, T, K, N, top_k = 4, 16, 64, 64, 2
    group_size = 32
    xm = tf.randn(T, K, dtype=tf.float16, device="cuda", seed=301) * 0.5
    topk_ids = tf.randint(0, E, (T, top_k), dtype=tf.int32, device="cuda")
    sids, _, eoffs, te, tm, nt = F.moe_align_sort(topk_ids, num_experts=E, block_m=32)

    w_e = tf.randn(E, N, K, dtype=tf.float16, device="cuda", seed=302) * 0.5
    qw_e, sc_e, _ = quantize_w4(w_e, group_size=group_size, format="nf4_lut")
    w_ref = F.dequant_w4(qw_e, sc_e, None, group_size=group_size, out_dtype=tf.float16, format="nf4_lut")

    @tf.compile(fullgraph=True, dynamic=False)
    def gmm_w4_t(a, qw, sc, s_ids, e_offs, t_e, t_m, n_t):
        w = F.dequant_w4(qw, sc, None, group_size=group_size, out_dtype=tf.float16, format="nf4_lut")
        return F.grouped_matmul(
            a,
            w,
            s_ids,
            e_offs,
            t_e,
            t_m,
            n_t,
            transpose_b=True,
            input_mode="indirect_token_slot",
            gather_k=top_k,
            block_m=32,
        )

    expl = gmm_w4_t.explain(xm, qw_e, sc_e, sids, eoffs, te, tm, nt)
    assert expl.num_kernels == 1, f"expected 1 kernel for transposed W4 GroupedMatmul, got {expl.num_kernels}"
    out = gmm_w4_t(xm, qw_e, sc_e, sids, eoffs, te, tm, nt)
    ref = F.grouped_matmul(
        xm,
        w_ref,
        sids,
        eoffs,
        te,
        tm,
        nt,
        transpose_b=True,
        input_mode="indirect_token_slot",
        gather_k=top_k,
        block_m=32,
    )
    assert _max_abs_diff(out, ref) < 5e-2


def test_qlora_end_to_end_training_and_grad_parity():
    B, H, O, r, group_size = 8, 64, 64, 4, 32
    base_lin = nn.Linear(H, O, bias=True, device="cuda", dtype=tf.float16)
    q_lin = QuantizedLinear.from_linear(base_lin, quant_type="nf4_lut", group_size=group_size)
    qlora = LoRALinear(q_lin, r=r, alpha=8.0)
    with tf.no_grad():
        qlora.lora_B.copy_(tf.randn(O, r, dtype=tf.float16, device="cuda", seed=401) * 0.05)

    mark_only_lora_as_trainable(qlora, bias="none")
    assert qlora.lora_A.requires_grad and qlora.lora_B.requires_grad
    assert not q_lin.qweight.requires_grad and not q_lin.scales.requires_grad
    assert q_lin.bias is not None and not q_lin.bias.requires_grad

    # Gradient parity against explicit dequantized reference
    x = tf.randn(B, H, dtype=tf.float16, device="cuda", seed=402) * 0.5
    x.requires_grad = True
    y = qlora(x)
    dy = tf.randn(B, O, dtype=tf.float16, device="cuda", seed=403) * 0.5
    y.backward(dy)

    w_deq = q_lin.dequant_weight(tf.float16)
    x_ref = x.detach()
    x_ref.requires_grad = True
    a_ref = qlora.lora_A.detach()
    a_ref.requires_grad = True
    b_ref = qlora.lora_B.detach()
    b_ref.requires_grad = True
    y_ref = F.linear(x_ref, w_deq, q_lin.bias.detach()) + F.linear(F.linear(x_ref, a_ref), b_ref) * qlora.scaling
    y_ref.backward(dy)

    assert _max_abs_diff(y, y_ref) < 2e-2
    assert x.grad is not None and x_ref.grad is not None
    assert qlora.lora_A.grad is not None and a_ref.grad is not None
    assert qlora.lora_B.grad is not None and b_ref.grad is not None
    assert _max_abs_diff(x.grad, x_ref.grad) < 2e-2
    assert _max_abs_diff(qlora.lora_A.grad, a_ref.grad) < 2e-2
    assert _max_abs_diff(qlora.lora_B.grad, b_ref.grad) < 2e-2

    # Training loop convergence
    qw_before = q_lin.qweight.tolist()
    opt = tf.optim.AdamW([qlora.lora_A, qlora.lora_B], lr=5e-2)
    target = tf.randn(B, O, dtype=tf.float16, device="cuda", seed=404) * 0.3
    x_in = tf.randn(B, H, dtype=tf.float16, device="cuda", seed=405) * 0.5
    losses = []
    for _ in range(15):
        opt.zero_grad()
        pred = qlora(x_in)
        diff = pred.float() - target.float()
        loss = (diff * diff).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] * 0.5
    assert q_lin.qweight.tolist() == qw_before


def test_dora_linear_training_and_merge():
    B, H, O, r = 8, 32, 32, 4
    base = nn.Linear(H, O, bias=True, device="cuda", dtype=tf.float32)
    dora = DoRALinear(base, r=r, alpha=8.0)
    with tf.no_grad():
        dora.lora_B.copy_(tf.randn(O, r, dtype=tf.float32, device="cuda", seed=501) * 0.05)

    mark_only_lora_as_trainable(dora)
    assert dora.lora_A.requires_grad and dora.lora_B.requires_grad and dora.magnitude.requires_grad
    assert not base.weight.requires_grad

    x = tf.randn(B, H, dtype=tf.float32, device="cuda", seed=502) * 0.5
    target = tf.randn(B, O, dtype=tf.float32, device="cuda", seed=503) * 0.5
    opt = tf.optim.AdamW([dora.lora_A, dora.lora_B, dora.magnitude], lr=5e-2)
    losses = []
    for _ in range(12):
        opt.zero_grad()
        pred = dora(x)
        loss = ((pred - target) * (pred - target)).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0] * 0.5

    y_before = dora(x)
    merged = dora.merge_and_unload()
    y_after = merged(x)
    assert _max_abs_diff(y_before, y_after) < 1e-4


def test_lora_moe_and_qlora_moe():
    T, H, I, E, top_k, r = 8, 64, 64, 4, 2, 4
    moe = nn.MoE(H, I, num_experts=E, top_k=top_k, block_m=32, device="cuda", dtype=tf.float16)
    lora_moe = LoRAMoE(moe, r=r, alpha=8.0, block_m=32)
    mark_only_lora_as_trainable(lora_moe)

    x = tf.randn(T, H, dtype=tf.float16, device="cuda", seed=601) * 0.3
    # Initially lora_B == 0 -> exact match with base nn.MoE
    assert _max_abs_diff(lora_moe(x), moe(x)) < 2e-2

    with tf.no_grad():
        lora_moe.lora_gate_up_B.copy_(
            tf.randn(E, 2 * I, r, dtype=tf.float16, device="cuda", seed=602) * 0.05
        )
        lora_moe.lora_down_B.copy_(
            tf.randn(E, H, r, dtype=tf.float16, device="cuda", seed=603) * 0.05
        )

    # Training loop on LoRAMoE
    params = [
        lora_moe.lora_gate_up_A,
        lora_moe.lora_gate_up_B,
        lora_moe.lora_down_A,
        lora_moe.lora_down_B,
    ]
    opt = tf.optim.AdamW(params, lr=2e-2)
    target = tf.randn(T, H, dtype=tf.float16, device="cuda", seed=604) * 0.2
    losses = []
    for _ in range(10):
        opt.zero_grad()
        out = lora_moe(x)
        diff = out.float() - target.float()
        loss = (diff * diff).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0] * 0.8

    # merge_and_unload parity
    y_before = lora_moe(x)
    merged_moe = lora_moe.merge_and_unload()
    y_after = merged_moe(x)
    assert _max_abs_diff(y_before, y_after) < 3e-2

    # MoE QLoRA (4-bit NF4 experts + LoRAMoE)
    moe2 = nn.MoE(H, I, num_experts=E, top_k=top_k, block_m=32, device="cuda", dtype=tf.float16)
    qlora_moe = LoRAMoE(moe2, r=r, alpha=8.0, block_m=32, quant_type="nf4_lut", group_size=32)
    mark_only_lora_as_trainable(qlora_moe)
    with tf.no_grad():
        qlora_moe.lora_down_B.copy_(
            tf.randn(E, H, r, dtype=tf.float16, device="cuda", seed=605) * 0.05
        )
    y_q = qlora_moe(x)
    y_q.float().sum().backward()
    assert qlora_moe.lora_down_A.grad is not None
    assert qlora_moe.lora_gate_up_A.grad is not None


def test_multi_lora_linear_sgmv():
    T, H, O, num_adapters, r = 12, 32, 32, 3, 4
    base = nn.Linear(H, O, bias=True, device="cuda", dtype=tf.float16)
    mlora = MultiLoRALinear(base, num_adapters=num_adapters, r=r, alpha=8.0, block_m=16)
    with tf.no_grad():
        mlora.lora_B.copy_(
            tf.randn(num_adapters, O, r, dtype=tf.float16, device="cuda", seed=701) * 0.1
        )
    mark_only_lora_as_trainable(mlora)

    x = tf.randn(T, H, dtype=tf.float16, device="cuda", seed=702) * 0.5
    x.requires_grad = True
    # Include -1 (no adapter) along with adapter ids 0, 1, 2
    ids_list = [0, 2, 1, -1, 0, 1, 2, 0, -1, 1, 2, 0]
    adapter_ids = tf.tensor(ids_list, dtype=tf.int32, device="cuda")

    y = mlora(x, adapter_ids)
    dy = tf.randn(T, O, dtype=tf.float16, device="cuda", seed=703) * 0.5
    y.backward(dy)

    # Explicit per-token reference
    y_ref_rows = []
    base_y = base(x.detach())
    a_pool = mlora.lora_A.detach().tolist()
    b_pool = mlora.lora_B.detach().tolist()
    x_l = x.detach().tolist()
    base_l = base_y.tolist()
    for t, aid in enumerate(ids_list):
        if aid < 0:
            y_ref_rows.append(base_l[t])
            continue
        # h = x[t] @ A[aid].T
        h = [sum(x_l[t][k] * a_pool[aid][rr][k] for k in range(H)) for rr in range(r)]
        d = [sum(h[rr] * b_pool[aid][o][rr] for rr in range(r)) * mlora.scaling for o in range(O)]
        y_ref_rows.append([base_l[t][o] + d[o] for o in range(O)])
    y_ref = tf.tensor(y_ref_rows, dtype=tf.float16, device="cuda")
    assert _max_abs_diff(y, y_ref) < 2e-2
    assert x.grad is not None and mlora.lora_A.grad is not None and mlora.lora_B.grad is not None


def test_set_adapter_scale_zero_recompile_and_api():
    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(32, 32, bias=False, device="cuda", dtype=tf.float16)
            self.v_proj = QuantizedLinear.from_linear(
                nn.Linear(32, 32, bias=False, device="cuda", dtype=tf.float16),
                quant_type="nf4_lut",
                group_size=16,
            )
            self.other = nn.Linear(32, 32, bias=False, device="cuda", dtype=tf.float16)

        def forward(self, x: tf.Tensor, adapter_scale: float | None = None) -> tf.Tensor:
            q = self.q_proj(x, adapter_scale=adapter_scale) if isinstance(self.q_proj, (LoRALinear, DoRALinear)) else self.q_proj(x)
            v = self.v_proj(x, adapter_scale=adapter_scale) if isinstance(self.v_proj, (LoRALinear, DoRALinear)) else self.v_proj(x)
            return self.other(q + v)

    model = TinyBlock()
    cfg = LoraConfig(r=4, alpha=8.0, target_modules=("q_proj", "v_proj"))
    inject_lora(model, cfg)
    assert isinstance(model.q_proj, LoRALinear)
    assert isinstance(model.v_proj, LoRALinear)
    assert isinstance(model.other, nn.Linear)

    with tf.no_grad():
        model.q_proj.lora_B.copy_(tf.randn(32, 4, dtype=tf.float16, device="cuda", seed=801) * 0.1)
        model.v_proj.lora_B.copy_(tf.randn(32, 4, dtype=tf.float16, device="cuda", seed=802) * 0.1)

    x = tf.randn(8, 32, dtype=tf.float16, device="cuda", seed=803) * 0.5

    @tf.compile(fullgraph=True)
    def run_with_scale(inp: tf.Tensor, scale: float) -> tf.Tensor:
        return model(inp, adapter_scale=scale)

    y_1 = run_with_scale(x, 1.0)
    y_0 = run_with_scale(x, 0.0)
    y_half = run_with_scale(x, 0.5)
    assert run_with_scale.compile_count() == 1

    # scale=0.0 must equal base output
    y_base = model.other(model.q_proj.base_layer(x) + model.v_proj.base_layer(x))
    assert _max_abs_diff(y_0, y_base) < 1e-3
    assert _max_abs_diff(y_1, y_0) > 1e-3
    assert _max_abs_diff(y_half, 0.5 * (y_0 + y_1)) < 1e-2

    # Zero-recompile host_scalar test for DoRALinear, LoRAMoE, MultiLoRALinear
    dora = DoRALinear(nn.Linear(32, 32, bias=False, device="cuda", dtype=tf.float32), r=4, alpha=8.0)
    with tf.no_grad():
        dora.lora_B.copy_(tf.randn(32, 4, dtype=tf.float32, device="cuda", seed=804) * 0.1)
    x32 = tf.randn(8, 32, dtype=tf.float32, device="cuda", seed=805) * 0.5

    @tf.compile(fullgraph=True)
    def run_dora(inp: tf.Tensor, scale: float) -> tf.Tensor:
        return dora(inp, adapter_scale=scale)

    d_1 = run_dora(x32, 1.0)
    d_0 = run_dora(x32, 0.0)
    assert run_dora.compile_count() == 1
    assert _max_abs_diff(d_0, dora.base_layer(x32)) < 1e-4
    assert _max_abs_diff(d_1, d_0) > 1e-3

    # set_adapter_scale in eager mode + adapter_state_dict roundtrip
    set_adapter_scale(model, 0.0)
    assert _max_abs_diff(model(x), y_base) < 1e-3
    set_adapter_scale(model, 1.0)
    assert _max_abs_diff(model(x), y_1) < 1e-3

    sd = adapter_state_dict(model)
    assert set(sd.keys()) == {"q_proj.lora_A", "q_proj.lora_B", "v_proj.lora_A", "v_proj.lora_B"}
    tf.manual_seed(900)
    model_a = TinyBlock()
    tf.manual_seed(900)
    model_b = TinyBlock()
    # Re-create with identical base weights using load_state_dict on base modules
    model_b.load_state_dict(model_a.state_dict())
    inject_lora(model_a, cfg)
    inject_lora(model_b, cfg)
    with tf.no_grad():
        model_a.q_proj.lora_B.copy_(tf.randn(32, 4, dtype=tf.float16, device="cuda", seed=806) * 0.1)
        model_a.v_proj.lora_B.copy_(tf.randn(32, 4, dtype=tf.float16, device="cuda", seed=807) * 0.1)
    load_adapter_state_dict(model_b, adapter_state_dict(model_a), strict=True)
    assert _max_abs_diff(model_b(x), model_a(x)) < 1e-3

    # Zero-recompile host_scalar test for LoRAMoE and MultiLoRALinear
    moe_s = LoRAMoE(
        nn.MoE(32, 32, num_experts=2, top_k=1, block_m=16, device="cuda", dtype=tf.float16),
        r=4,
        alpha=8.0,
        block_m=16,
    )
    with tf.no_grad():
        moe_s.lora_down_B.copy_(tf.randn(2, 32, 4, dtype=tf.float16, device="cuda", seed=808) * 0.1)

    @tf.compile(fullgraph=True)
    def run_moe(inp: tf.Tensor, scale: float) -> tf.Tensor:
        return moe_s(inp, adapter_scale=scale)

    m1 = run_moe(x, 1.0)
    m0 = run_moe(x, 0.0)
    assert run_moe.compile_count() == 1
    assert _max_abs_diff(m0, moe_s.base_moe(x)) < 2e-2
    assert _max_abs_diff(m1, m0) > 1e-3

    mlora_s = MultiLoRALinear(
        nn.Linear(32, 32, bias=False, device="cuda", dtype=tf.float16),
        num_adapters=2,
        r=4,
        alpha=8.0,
        block_m=16,
    )
    with tf.no_grad():
        mlora_s.lora_B.copy_(tf.randn(2, 32, 4, dtype=tf.float16, device="cuda", seed=809) * 0.1)
    aids = tf.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=tf.int32, device="cuda")

    @tf.compile(fullgraph=True)
    def run_mlora(inp: tf.Tensor, ids: tf.Tensor, scale: float) -> tf.Tensor:
        return mlora_s(inp, ids, adapter_scale=scale)

    ml1 = run_mlora(x, aids, 1.0)
    ml0 = run_mlora(x, aids, 0.0)
    assert run_mlora.compile_count() == 1
    assert _max_abs_diff(ml0, mlora_s.base_layer(x)) < 1e-3
    assert _max_abs_diff(ml1, ml0) > 1e-3

    # merge_and_unload on model
    merge_and_unload(model)
    assert isinstance(model.q_proj, nn.Linear)
    assert isinstance(model.v_proj, nn.Linear)
    assert _max_abs_diff(model(x), y_1) < 2e-2
