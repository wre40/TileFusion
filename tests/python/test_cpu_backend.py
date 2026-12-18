"""CPU backend end-to-end tests for Python frontend, autograd, compile, and sparse host."""

from __future__ import annotations

import pytest
import tilefusion as tf
import tilefusion.nn as nn
import tilefusion.nn.functional as F
import tilefusion.optim as optim
from tilefusion import _C


def test_cpu_tensor_factories_and_pointwise():
    x = tf.tensor([[1.0, -2.0, 3.0], [4.0, 0.5, -1.5]], dtype=tf.float32, device="cpu")
    assert x.device == tf.Device("cpu")
    y = F.silu(x) + 1.0
    got = y.tolist()
    import math

    for r in range(2):
        for c in range(3):
            v = x.tolist()[r][c]
            expected = v / (1.0 + math.exp(-v)) + 1.0
            assert got[r][c] == pytest.approx(expected, rel=1e-5, abs=1e-5)


def test_cpu_matmul_norm_and_autograd():
    tf.manual_seed(42)
    x = tf.randn(4, 8, dtype=tf.float32, device="cpu", requires_grad=True)
    w = tf.randn(8, 6, dtype=tf.float32, device="cpu", requires_grad=True)
    gamma = tf.ones(6, dtype=tf.float32, device="cpu", requires_grad=True)
    h = x @ w
    out = F.rms_norm(h, gamma, eps=1e-5)
    loss = (out * out).mean()
    loss.backward()

    assert x.grad is not None and x.grad.shape == (4, 8)
    assert w.grad is not None and w.grad.shape == (8, 6)
    assert gamma.grad is not None and gamma.grad.shape == (6,)
    assert float(loss.item()) > 0.0


def test_cpu_compile_eager_parity_and_dynamic_shape():
    @tf.compile(dynamic={"x": 0})
    def fn(x: tf.Tensor, w: tf.Tensor) -> tf.Tensor:
        return F.silu(x @ w) + 0.5

    w = tf.randn(8, 4, dtype=tf.float32, device="cpu", seed=7)
    for rows in (3, 7, 12):
        x = tf.randn(rows, 8, dtype=tf.float32, device="cpu", seed=10 + rows)
        eager = F.silu(x @ w) + 0.5
        comp = fn(x, w)
        assert comp.device == tf.Device("cpu")
        assert comp.shape == (rows, 4)
        e_list = eager.tolist()
        c_list = comp.tolist()
        for r in range(rows):
            for c in range(4):
                assert c_list[r][c] == pytest.approx(e_list[r][c], rel=1e-4, abs=1e-4)

    assert fn.compile_count() == 1


def test_cpu_optim_and_lr_scheduler():
    lin = nn.Linear(8, 4, bias=True, dtype=tf.float32, device="cpu")
    opt = optim.AdamW(lin.parameters(), lr=1e-2)
    sched = optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
    x = tf.randn(4, 8, dtype=tf.float32, device="cpu", seed=123)
    target = tf.zeros(4, 4, dtype=tf.float32, device="cpu")

    losses: list[float] = []
    for _ in range(3):
        opt.zero_grad()
        out = lin(x)
        diff = out - target
        loss = (diff * diff).mean()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0]


def test_cpu_host_sparse_table_passthrough():
    tbl = _C.HostSparseTable.create(
        32, 8, dtype=tf.float32, requires_grad=True, staging_capacity=16, device="cpu"
    )
    try:
        assert tbl.target_device.is_cpu
        assert tbl.is_zero_copy_passthrough
        assert tbl.staging_alloc_count == 0
    finally:
        tbl.close()


def _assert_allclose_2d(got: tf.Tensor, expected: tf.Tensor, tol: float = 1e-4) -> None:
    assert got.shape == expected.shape
    g_list = got.tolist()
    e_list = expected.tolist()
    for r in range(len(e_list)):
        for c in range(len(e_list[r])):
            assert g_list[r][c] == pytest.approx(e_list[r][c], rel=tol, abs=tol)


def test_cpu_frozen_linear_and_lora_prepack_parity():
    from tilefusion.peft import LoRALinear, mark_only_lora_as_trainable

    tf.manual_seed(11)
    lin = nn.Linear(32, 32, bias=True, dtype=tf.float32, device="cpu")
    lin.weight.requires_grad = False
    assert lin.bias is not None
    lin.bias.requires_grad = False

    x1 = tf.randn(4, 32, dtype=tf.float32, device="cpu", seed=101)
    x2 = tf.randn(8, 32, dtype=tf.float32, device="cpu", seed=102)
    eager1 = F.linear(x1, lin.weight, lin.bias)
    eager2 = F.linear(x2, lin.weight, lin.bias)

    lin.compile()
    out1 = lin(x1)
    out2 = lin(x2)
    _assert_allclose_2d(out1, eager1)
    _assert_allclose_2d(out2, eager2)

    expl = lin.explain(x1, include_ir=False)
    assert "PrepackedInputs=1" in expl.fusion_plan

    # Mutating a frozen weight in-place must invalidate via version guard, never returning stale weights.
    with tf.no_grad():
        lin.weight.add_(0.25)
    eager_after_mut = F.linear(x1, lin.weight, lin.bias)
    out_after_mut = lin(x1)
    _assert_allclose_2d(out_after_mut, eager_after_mut)

    # LoRA frozen-backbone: base_layer.weight (!requires_grad) is prepacked,
    # while trainable lora_A / lora_B (requires_grad=True) are not prepacked and update cleanly.
    base = nn.Linear(32, 32, bias=False, dtype=tf.float32, device="cpu")
    lora_mod = LoRALinear(base, r=4, alpha=8.0)
    with tf.no_grad():
        lora_mod.lora_B.copy_(tf.randn(32, 4, dtype=tf.float32, device="cpu", seed=202) * 0.1)
    mark_only_lora_as_trainable(lora_mod, bias="none")
    assert not lora_mod.base_layer.weight.requires_grad
    assert lora_mod.lora_A is not None and lora_mod.lora_A.requires_grad
    assert lora_mod.lora_B is not None and lora_mod.lora_B.requires_grad

    @tf.compile(dynamic="disabled")
    def run_lora(inp: tf.Tensor) -> tf.Tensor:
        return lora_mod(inp)

    lx = tf.randn(4, 32, dtype=tf.float32, device="cpu", seed=203)
    with tf.no_grad():
        eager_lora = lora_mod(lx)
        comp_lora = run_lora(lx)
    _assert_allclose_2d(comp_lora, eager_lora)

    # Update trainable LoRA adapters via optimizer; compiled fn must reflect updated weights with 0 recompiles.
    opt = optim.SGD(
        [p for p in lora_mod.parameters() if p.requires_grad], lr=0.1
    )
    opt.zero_grad()
    loss = (lora_mod(lx) * lora_mod(lx)).mean()
    loss.backward()
    opt.step()

    with tf.no_grad():
        eager_lora_updated = lora_mod(lx)
        comp_lora_updated = run_lora(lx)
    _assert_allclose_2d(comp_lora_updated, eager_lora_updated)
    assert run_lora.compile_count() == 1


def test_cpu_non_frozen_changing_weights_never_stale():
    # Argument 2D f32 !requires_grad tensors must NOT be marked is_frozen,
    # even if the CPU allocator reuses the same data pointer across calls.
    @tf.compile(dynamic="disabled")
    def matmul_fn(x: tf.Tensor, w: tf.Tensor) -> tf.Tensor:
        return x @ w

    x = tf.randn(4, 32, dtype=tf.float32, device="cpu", seed=301)
    for step in range(5):
        w = tf.randn(32, 32, dtype=tf.float32, device="cpu", seed=400 + step)
        eager = x @ w
        comp = matmul_fn(x, w)
        _assert_allclose_2d(comp, eager)
        if step == 0:
            assert "PrepackedInputs=0" in matmul_fn.explain(x, w, include_ir=False).fusion_plan
        del w

    # Trainable (requires_grad=True) captured nn.Linear weight must NOT be frozen.
    lin = nn.Linear(32, 32, bias=False, dtype=tf.float32, device="cpu")
    assert lin.weight.requires_grad
    lin.compile()
    out_before = lin(x)
    assert "PrepackedInputs=0" in lin.explain(x, include_ir=False).fusion_plan

    opt = optim.SGD(lin.parameters(), lr=0.2)
    opt.zero_grad()
    eager_train_out = F.linear(x, lin.weight, None)
    loss = (eager_train_out * eager_train_out).mean()
    loss.backward()
    opt.step()

    with tf.no_grad():
        eager_after = F.linear(x, lin.weight, None)
    comp_after = lin(x)
    _assert_allclose_2d(comp_after, eager_after)
    assert lin.compile_stats()["compile_count"] == 1
    assert out_before.tolist() != comp_after.tolist()
