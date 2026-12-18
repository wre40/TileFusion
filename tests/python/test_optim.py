from __future__ import annotations

import ast
import math
from pathlib import Path
import sys

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_PY_DIR = _ROOT / "python"
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

import tilefusion as tf
import tilefusion.nn as nn
import tilefusion.optim as optim


_GPU_REQUIRED = pytest.mark.skipif(
    not tf._tilefusion.cuda_is_available(),
    reason="CUDA GPU required",
)


def _ast_unparse(node: ast.AST | None) -> str:
    return ast.unparse(node) if node is not None else ""


def test_pyi_tensor_ops_closed():
    pyi_path = _PY_DIR / "tilefusion" / "_tilefusion.pyi"
    assert pyi_path.exists(), f"missing stub file: {pyi_path}"
    tree = ast.parse(pyi_path.read_text(encoding="utf-8"))

    classes: dict[str, ast.ClassDef] = {}
    funcs: dict[str, list[ast.FunctionDef]] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            classes[node.name] = node
        elif isinstance(node, ast.FunctionDef):
            funcs.setdefault(node.name, []).append(node)

    assert "Tensor" in classes
    assert "Scalar" in classes
    assert "FlatParamBucket" in classes

    tensor_methods: dict[str, list[ast.FunctionDef]] = {}
    for item in classes["Tensor"].body:
        if isinstance(item, ast.FunctionDef):
            tensor_methods.setdefault(item.name, []).append(item)

    expected_tensor_return = [
        "__neg__", "__pos__", "__abs__", "__invert__", "__getitem__",
        "__add__", "__radd__", "__sub__", "__rsub__", "__mul__", "__rmul__",
        "__truediv__", "__rtruediv__", "__mod__", "__rmod__", "__pow__", "__rpow__",
        "__iadd__", "__isub__", "__imul__", "__itruediv__",
        "__matmul__", "__rmatmul__",
        "__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__",
        "__and__", "__rand__", "__or__", "__ror__", "__xor__", "__rxor__",
        "__lshift__", "__rlshift__", "__rshift__", "__rrshift__",
        "zero_", "fill_", "copy_", "add_", "sub_", "mul_", "div_", "zero_grad_",
        "reshape", "view", "transpose", "permute", "unsqueeze", "squeeze",
        "expand", "broadcast_to", "clamp", "softmax",
        "sum", "mean", "max", "min", "prod", "any", "all", "argmax", "argmin",
        "contiguous", "clone", "detach",
    ]
    for mname in expected_tensor_return:
        assert mname in tensor_methods, f"Tensor.{mname} missing from _tilefusion.pyi"
        for fn in tensor_methods[mname]:
            assert _ast_unparse(fn.returns) == "Tensor", (
                f"Tensor.{mname} return annotation expected 'Tensor', got {_ast_unparse(fn.returns)!r}"
            )

    for mname in ("split", "chunk"):
        assert mname in tensor_methods
        for fn in tensor_methods[mname]:
            assert _ast_unparse(fn.returns) == "tuple[Tensor, ...]"

    scalar_methods: dict[str, list[ast.FunctionDef]] = {}
    for item in classes["Scalar"].body:
        if isinstance(item, ast.FunctionDef):
            scalar_methods.setdefault(item.name, []).append(item)

    for mname, mlist in scalar_methods.items():
        for fn in mlist:
            ret = _ast_unparse(fn.returns)
            assert ret != "object", f"Scalar.{mname} leaks '-> object'"

    for op_name in ("__add__", "__sub__", "__mul__", "__truediv__", "__pow__"):
        rets = {_ast_unparse(fn.returns) for fn in scalar_methods[op_name]}
        assert rets == {"Tensor", "Scalar"}, f"Scalar.{op_name} returns={rets}"

    for fname in ("sgd_step_", "adamw_step_", "clip_grad_norm_", "clip_grad_value_", "muon_step_", "newton_schulz"):
        assert fname in funcs, f"module function {fname} missing from _tilefusion.pyi"
        for fn in funcs[fname]:
            assert _ast_unparse(fn.returns) != "object"

    assert "memoryview" in tensor_methods
    assert _ast_unparse(tensor_methods["memoryview"][0].returns) in ("memoryview", "builtins.memoryview")


@_GPU_REQUIRED
def test_grad_and_inplace_eager_and_dunders():
    p = tf.tensor([1.0, 2.0, 3.0, 4.0], dtype=tf.float32, device="cuda")
    g = tf.tensor([0.5, 1.0, 1.5, 2.0], dtype=tf.float32, device="cuda")
    assert p.grad is None
    p.grad = g
    assert p.grad is not None
    assert p.grad.tolist() == pytest.approx([0.5, 1.0, 1.5, 2.0])

    # Scalar - Tensor delegation works cleanly at runtime
    diff_s_t = tf.Scalar(5.0) - p
    assert diff_s_t.tolist() == pytest.approx([4.0, 3.0, 2.0, 1.0])

    orig_ptr = p.data_ptr()
    p.sub_(g, alpha=2.0)
    assert p.data_ptr() == orig_ptr
    assert p.tolist() == pytest.approx([0.0, 0.0, 0.0, 0.0])

    p.fill_(3.0)
    assert p.data_ptr() == orig_ptr
    p += g
    assert p.data_ptr() == orig_ptr
    p *= 2.0
    assert p.data_ptr() == orig_ptr
    p -= 1.0
    assert p.data_ptr() == orig_ptr
    p /= 2.0
    assert p.data_ptr() == orig_ptr
    assert p.tolist() == pytest.approx([((3.0 + gv) * 2.0 - 1.0) / 2.0 for gv in [0.5, 1.0, 1.5, 2.0]])

    p.zero_()
    assert p.data_ptr() == orig_ptr
    assert p.tolist() == pytest.approx([0.0, 0.0, 0.0, 0.0])

    g_ptr = g.data_ptr()
    p.zero_grad_(set_to_none=False)
    assert p.grad is not None
    assert p.grad.data_ptr() == g_ptr
    assert p.grad.tolist() == pytest.approx([0.0, 0.0, 0.0, 0.0])
    p.zero_grad_(set_to_none=True)
    assert p.grad is None


@_GPU_REQUIRED
def test_compiled_dynamic_host_scalar_and_buffer_aliasing():
    w = tf.tensor([[1.0, -1.0], [2.0, -2.0], [0.5, 0.5], [-0.5, 1.5]], dtype=tf.float32, device="cuda")
    x = tf.tensor([[1.0, 0.0, 2.0, 0.0]], dtype=tf.float32, device="cuda")
    g = tf.tensor([[0.2, 0.4], [-0.6, 0.8], [0.1, -0.2], [0.3, 0.1]], dtype=tf.float32, device="cuda")
    w_ptr = w.data_ptr()

    @tf.compile
    def forward(inp: tf.Tensor, weight: tf.Tensor) -> tf.Tensor:
        return inp @ weight

    @tf.compile
    def sgd_update(param: tf.Tensor, grad: tf.Tensor, lr: float | tf.Scalar) -> tf.Tensor:
        param.sub_(grad, alpha=lr)
        return param

    _ = forward(x, w)
    assert forward.compile_count() == 1

    ref_w = [[1.0, -1.0], [2.0, -2.0], [0.5, 0.5], [-0.5, 1.5]]
    ref_g = [[0.2, 0.4], [-0.6, 0.8], [0.1, -0.2], [0.3, 0.1]]

    lrs = [0.1 * (0.8 ** k) for k in range(10)]
    for lr in lrs:
        out = sgd_update(w, g, lr)
        assert w.data_ptr() == w_ptr
        assert out.data_ptr() == w_ptr
        for r in range(4):
            for c in range(2):
                ref_w[r][c] -= lr * ref_g[r][c]

    assert sgd_update.compile_count() == 1
    assert sgd_update.cache_hit_count() == 9

    # Forward cache must remain 100% hit despite in-place updates on w
    y = forward(x, w)
    assert forward.compile_count() == 1
    assert forward.cache_hit_count() == 1
    assert w.reshape(-1).tolist() == pytest.approx([v for row in ref_w for v in row], abs=1e-4)
    expected_y = [ref_w[0][0] + 2.0 * ref_w[2][0], ref_w[0][1] + 2.0 * ref_w[2][1]]
    assert y.reshape(-1).tolist() == pytest.approx(expected_y, abs=1e-4)


@_GPU_REQUIRED
def test_module_zero_grad_and_sgd_tier1_vs_tier2():
    lin1 = nn.Linear(8, 4, bias=True, device="cuda", dtype=tf.float32)
    lin2 = nn.Linear(8, 4, bias=True, device="cuda", dtype=tf.float32)
    # Sync initial weights identically under no_grad (leaf params require_grad=True)
    with tf.no_grad():
        lin2.weight.copy_(lin1.weight)
        lin2.bias.copy_(lin1.bias)

    g_w = tf.full((4, 8), 0.25, dtype=tf.float32, device="cuda")
    g_b = tf.full((4,), -0.5, dtype=tf.float32, device="cuda")

    opt_t1 = optim.SGD(lin1.parameters(), lr=0.05, momentum=0.9, weight_decay=0.01, nesterov=True, fused_bucket=False)
    opt_t2 = optim.SGD(lin2.parameters(), lr=0.05, momentum=0.9, weight_decay=0.01, nesterov=True, fused_bucket=True)

    w2_ptr = lin2.weight.data_ptr()
    b2_ptr = lin2.bias.data_ptr()

    for _ in range(5):
        lin1.weight.grad = g_w.clone()
        lin1.bias.grad = g_b.clone()
        lin2.weight.grad = g_w.clone()
        lin2.bias.grad = g_b.clone()
        opt_t1.step()
        opt_t2.step()
        assert lin2.weight.data_ptr() == w2_ptr
        assert lin2.bias.data_ptr() == b2_ptr
        lin1.zero_grad()
        assert lin1.weight.grad is None and lin1.bias.grad is None
        opt_t2.zero_grad(set_to_none=False)
        assert lin2.weight.grad is not None and lin2.weight.grad.reshape(-1).tolist() == pytest.approx([0.0] * 32)

    assert lin2.weight.reshape(-1).tolist() == pytest.approx(lin1.weight.reshape(-1).tolist(), abs=1e-4)
    assert lin2.bias.tolist() == pytest.approx(lin1.bias.tolist(), abs=1e-4)


@_GPU_REQUIRED
def test_adamw_tier1_tier2_bf16_master_and_state_dict():
    shapes = [(7,), (3, 5), (17,)]
    init_vals = [
        [float(i - 3) * 0.25 for i in range(7)],
        [[float(r * 5 + c - 7) * 0.1 for c in range(5)] for r in range(3)],
        [float(i) * 0.05 - 0.4 for i in range(17)],
    ]
    grad_vals = [
        [0.1 * ((i % 3) - 1) + 0.05 for i in range(7)],
        [[0.02 * (r + c + 1) for c in range(5)] for r in range(3)],
        [-0.03 * ((i % 4) + 1) for i in range(17)],
    ]

    p_t1 = [tf.tensor(v, dtype=tf.float32, device="cuda") for v in init_vals]
    p_t2 = [tf.tensor(v, dtype=tf.float32, device="cuda") for v in init_vals]
    opt1 = optim.AdamW(p_t1, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05, amsgrad=True, fused_bucket=False)
    opt2 = optim.AdamW(p_t2, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05, amsgrad=True, fused_bucket=True)

    t2_ptrs = [p.data_ptr() for p in p_t2]
    for _ in range(5):
        for p1, p2, gv in zip(p_t1, p_t2, grad_vals):
            p1.grad = tf.tensor(gv, dtype=tf.float32, device="cuda")
            p2.grad = tf.tensor(gv, dtype=tf.float32, device="cuda")
        opt1.step()
        opt2.step()
        assert [p.data_ptr() for p in p_t2] == t2_ptrs

    for p1, p2 in zip(p_t1, p_t2):
        assert p2.reshape(-1).tolist() == pytest.approx(p1.reshape(-1).tolist(), abs=1e-4)

    # Mixed precision bf16 params + f32 master weights
    p_bf = [tf.tensor(v, dtype=tf.bfloat16, device="cuda") for v in init_vals]
    opt_bf = optim.AdamW(p_bf, lr=1e-2, weight_decay=0.01, fused_bucket=True, master_dtype=tf.float32)
    bf_ptrs = [p.data_ptr() for p in p_bf]
    for _ in range(5):
        for p, gv in zip(p_bf, grad_vals):
            p.grad = tf.tensor(gv, dtype=tf.bfloat16, device="cuda")
        opt_bf.step()
        assert [p.data_ptr() for p in p_bf] == bf_ptrs

    # Verify master_param state exists and state_dict round-trips cleanly
    assert "master_param" in opt_bf.state[p_bf[0]]
    sd = opt_bf.state_dict()
    opt_bf2 = optim.AdamW(
        [tf.tensor(v, dtype=tf.bfloat16, device="cuda") for v in init_vals],
        lr=1e-2,
        weight_decay=0.01,
        fused_bucket=True,
        master_dtype=tf.float32,
    )
    opt_bf2.load_state_dict(sd)
    assert opt_bf2.param_groups[0]["lr"] == pytest.approx(1e-2)
    for b_p, gv in zip(opt_bf2.param_groups[0]["params"], grad_vals):
        b_p.grad = tf.tensor(gv, dtype=tf.bfloat16, device="cuda")
    opt_bf2.step()
    for b_p, gv in zip(p_bf, grad_vals):
        b_p.grad = tf.tensor(gv, dtype=tf.bfloat16, device="cuda")
    opt_bf.step()
    for a, b in zip(p_bf, opt_bf2.param_groups[0]["params"]):
        assert a.float().reshape(-1).tolist() == pytest.approx(b.float().reshape(-1).tolist(), abs=1e-2)

    # Coupled Adam check
    p_adam = tf.tensor([1.0, 2.0], dtype=tf.float32, device="cuda")
    opt_adam = optim.Adam([p_adam], lr=1e-2, weight_decay=0.1)
    p_adam.grad = tf.tensor([0.5, -0.5], dtype=tf.float32, device="cuda")
    opt_adam.step()
    assert len(p_adam.tolist()) == 2


@_GPU_REQUIRED
def test_clip_grad_norm_and_value():
    p1 = tf.ones((2,), dtype=tf.float32, device="cuda")
    p2 = tf.ones((1,), dtype=tf.float32, device="cuda")
    p1.grad = tf.tensor([3.0, 4.0], dtype=tf.float32, device="cuda")
    p2.grad = tf.tensor([12.0], dtype=tf.float32, device="cuda")

    total_norm = optim.clip_grad_norm_([p1, p2], max_norm=6.5)
    assert total_norm.shape == ()
    assert total_norm.item() == pytest.approx(13.0, abs=1e-4)
    assert p1.grad is not None and p2.grad is not None
    assert p1.grad.tolist() == pytest.approx([1.5, 2.0], abs=1e-4)
    assert p2.grad.tolist() == pytest.approx([6.0], abs=1e-4)

    optim.clip_grad_value_([p1, p2], clip_value=2.0)
    assert p1.grad is not None and p2.grad is not None
    assert p1.grad.tolist() == pytest.approx([1.5, 2.0], abs=1e-5)
    assert p2.grad.tolist() == pytest.approx([2.0], abs=1e-5)


@_GPU_REQUIRED
def test_muon_and_lr_schedulers():
    w2d = tf.ones((16, 16), dtype=tf.float32, device="cuda")
    b1d = tf.ones((16,), dtype=tf.float32, device="cuda")
    w_ptr = w2d.data_ptr()
    b_ptr = b1d.data_ptr()

    opt = optim.Muon([w2d, b1d], lr=0.02, momentum=0.95, nesterov=True, ns_steps=5, use_bf16_ns=False)
    sched = optim.lr_scheduler.WarmupCosineScheduler(opt, warmup_steps=2, total_steps=6, min_lr=1e-4)

    observed_lrs = []
    for _ in range(5):
        observed_lrs.append(opt.param_groups[0]["lr"])
        w2d.grad = tf.full((16, 16), 0.1, dtype=tf.float32, device="cuda")
        b1d.grad = tf.full((16,), -0.2, dtype=tf.float32, device="cuda")
        opt.step()
        assert w2d.data_ptr() == w_ptr
        assert b1d.data_ptr() == b_ptr
        sched.step()

    assert observed_lrs[0] == pytest.approx(0.01)
    assert observed_lrs[1] == pytest.approx(0.02)
    assert observed_lrs[2] == pytest.approx(0.02)
    assert observed_lrs[4] < observed_lrs[2]

    # StepLR, CosineAnnealingLR, LinearLR sanity
    p_dummy = tf.ones((4,), dtype=tf.float32, device="cuda")
    o2 = optim.SGD([p_dummy], lr=0.1)
    s_step = optim.lr_scheduler.StepLR(o2, step_size=2, gamma=0.5)
    s_step.step()
    assert o2.param_groups[0]["lr"] == pytest.approx(0.1)
    s_step.step()
    assert o2.param_groups[0]["lr"] == pytest.approx(0.05)

    o3 = optim.SGD([p_dummy], lr=0.1)
    s_cos = optim.lr_scheduler.CosineAnnealingLR(o3, T_max=4, eta_min=0.0)
    s_cos.step()
    s_cos.step()
    assert o3.param_groups[0]["lr"] == pytest.approx(0.05, abs=1e-6)
    sd_sched = s_cos.state_dict()
    s_cos.load_state_dict(sd_sched)
    assert s_cos.get_last_lr()[0] == pytest.approx(0.05, abs=1e-6)

    o4 = optim.SGD([p_dummy], lr=1.0)
    s_lin = optim.lr_scheduler.LinearLR(o4, start_factor=0.2, end_factor=1.0, total_iters=4)
    assert o4.param_groups[0]["lr"] == pytest.approx(0.2)
    s_lin.step()
    assert o4.param_groups[0]["lr"] == pytest.approx(0.4)


@_GPU_REQUIRED
def test_muon_fused_bucket_parity():
    import random

    rng = random.Random(7)
    for dt_tf, master_dt, tol in [
        (tf.float32, None, 1e-4),
        (tf.bfloat16, "float32", 2e-2),
    ]:
        # Two 16x16 Muon params (batched into BatchedMuonBucket), one singleton 8x16 Muon param, two 1D AdamW biases
        shapes = [(16, 16), (16, 16), (8, 16), (16,), (8,)]
        ref_params = []
        bkt_params = []
        grads = []
        for sh in shapes:
            n = math.prod(sh)
            w_vals = [rng.gauss(0.0, 0.25) for _ in range(n)]
            g_vals = [rng.gauss(0.0, 0.1) for _ in range(n)]
            w_t = tf.tensor(w_vals, dtype=tf.float32, device="cuda").reshape(sh).to(dt_tf)
            g_t = tf.tensor(g_vals, dtype=tf.float32, device="cuda").reshape(sh).to(dt_tf)
            ref_params.append(w_t.clone())
            bkt_params.append(w_t.clone())
            grads.append(g_t)

        opt_ref = optim.Muon(
            ref_params, lr=0.02, momentum=0.95, nesterov=True,
            weight_decay=0.01, ns_steps=5, use_bf16_ns=False,
            master_dtype=master_dt, fused_bucket=False,
        )
        opt_bkt = optim.Muon(
            bkt_params, lr=0.02, momentum=0.95, nesterov=True,
            weight_decay=0.01, ns_steps=5, use_bf16_ns=False,
            master_dtype=master_dt, fused_bucket=True,
        )
        assert any(isinstance(b, optim.BatchedMuonBucket) for b in opt_bkt._buckets)
        assert any(isinstance(b, optim.FlatParamBucket) for b in opt_bkt._buckets)

        for step_idx in range(3):
            scale = 0.5 + 0.25 * step_idx
            for p_r, p_b, g_t in zip(ref_params, bkt_params, grads):
                scaled = (g_t.float() * scale).to(dt_tf)
                p_r.grad = scaled.clone()
                p_b.grad = scaled.clone()
            opt_ref.step()
            opt_bkt.step()
            opt_ref.zero_grad(set_to_none=False)
            opt_bkt.zero_grad(set_to_none=False)

        for p_r, p_b in zip(ref_params, bkt_params):
            assert p_b.float().reshape(-1).tolist() == pytest.approx(
                p_r.float().reshape(-1).tolist(), abs=tol
            )

    sd = opt_bkt.state_dict()
    opt_bkt.load_state_dict(sd)
    norm = opt_bkt._group_plans[0]["muon_buckets"][0].clip_grad_norm_(1.0)
    assert norm.item() == pytest.approx(0.0, abs=1e-6)


@_GPU_REQUIRED
def test_muon_aspect_scaled_dynamic_shapes():
    import random

    rng = random.Random(901)
    shapes = [(32, 16), (48, 24), (64, 16)]
    params_muon = []
    params_ref = []
    for m, n in shapes:
        vals = [rng.uniform(-0.5, 0.5) for _ in range(m * n)]
        pm = tf.tensor(vals, dtype=tf.float32, device="cuda").reshape((m, n))
        pr = pm.clone()
        g = tf.tensor([rng.uniform(-0.5, 0.5) for _ in range(m * n)], dtype=tf.float32, device="cuda").reshape((m, n))
        pm.grad = g
        pr.grad = g.clone()
        params_muon.append(pm)
        params_ref.append(pr)

    opt_muon = optim.Muon(
        params_muon,
        lr=0.05,
        momentum=0.9,
        nesterov=True,
        weight_decay=0.01,
        ns_steps=5,
        use_bf16_ns=False,
        fused_bucket=False,
    )
    opt_ref = optim.Muon(
        params_ref,
        lr=0.05,
        momentum=0.9,
        nesterov=True,
        weight_decay=0.01,
        ns_steps=5,
        use_bf16_ns=False,
        fused_bucket=False,
    )
    opt_muon.step()
    opt_ref.step()

    for pm, pr in zip(params_muon, params_ref):
        # Also sanity check manual Newton-Schulz + aspect scale formula matches
        assert pm.reshape(-1).tolist() == pytest.approx(pr.reshape(-1).tolist(), abs=1e-5)

    # Verify dynamic aspect scaling formula across varying non-square (m, n) shapes with use_bf16_ns=False
    for m, n in ((32, 16), (48, 16), (64, 16)):
        p0 = tf.ones((m, n), dtype=tf.float32, device="cuda")
        g0 = tf.tensor([rng.uniform(-0.5, 0.5) for _ in range(m * n)], dtype=tf.float32, device="cuda").reshape((m, n))
        p0.grad = g0
        opt_single = optim.Muon(
            [p0],
            lr=0.1,
            momentum=0.0,
            nesterov=False,
            weight_decay=0.0,
            ns_steps=5,
            use_bf16_ns=False,
            fused_bucket=False,
        )
        opt_single.step()
        ns_orth = tf._C.newton_schulz(g0, 5, 1e-7, 3.4445, -4.7750, 2.0315, False)
        expected = tf.ones((m, n), dtype=tf.float32, device="cuda") - 0.1 * ((m / n) ** 0.5) * ns_orth
        assert p0.reshape(-1).tolist() == pytest.approx(expected.reshape(-1).tolist(), abs=1e-4)


@_GPU_REQUIRED
def test_muon_large_static_temp_and_chunked_bucket():
    # Static compilation with >256 MiB temp buffer must still populate ArenaPlan (no ordinal OOB),
    # and large 3D parameter lists in Muon(fused_bucket=True) must chunk cleanly.
    p = tf.ones((68 * 1024 * 1024,), dtype=tf.float32, device="cuda")

    @tf.compile(dynamic=False)
    def huge_temp_step(x: tf.Tensor) -> tf.Tensor:
        t = (x * 2.0) + 1.0  # creates >272 MB f32 intermediate temp buffer
        return (t - 0.5).mean()

    out = huge_temp_step(p)
    assert out.item() == pytest.approx(2.5, abs=1e-4)

    # 3 parameters of [32, 768, 768] (~18.87M elems each -> 56.6M total > 32M chunk limit -> 3 buckets)
    big_params = [tf.ones((32, 768, 768), dtype=tf.bfloat16, device="cuda") for _ in range(3)]
    for bp in big_params:
        bp.grad = tf.full((32, 768, 768), 0.1, dtype=tf.bfloat16, device="cuda")
    opt = optim.Muon(big_params, lr=0.01, ns_steps=3, state_dtype="uint8", fused_bucket=True)
    assert len(opt._muon_buckets) == 3
    opt.step()
    opt.zero_grad(set_to_none=True)
