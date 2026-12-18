from __future__ import annotations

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
from tilefusion.io.checkpoint import load_training_checkpoint, save_checkpoint

_GPU_REQUIRED = pytest.mark.skipif(
    not tf._tilefusion.cuda_is_available(),
    reason="CUDA GPU required",
)


def _max_abs_diff(a: tf.Tensor, b: tf.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


class _TwoLayerNet(nn.Module):
    def __init__(self, in_dim: int = 16, hidden: int = 16, num_classes: int = 8) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden, bias=True, dtype=tf.float32, device="cuda")
        self.head = nn.Linear(hidden, num_classes, bias=True, dtype=tf.float32, device="cuda")

    def forward(self, x: tf.Tensor) -> tf.Tensor:
        return self.head(tf.nn.F.gelu(self.fc1(x)))


@_GPU_REQUIRED
@pytest.mark.parametrize("fused_bucket", [False, True])
def test_1d_lr_buffer_and_multi_group_adamw_sgd_muon(fused_bucket: bool):
    w1 = tf.randn(8, 8, dtype=tf.float32, device="cuda", seed=11, requires_grad=True)
    b1 = tf.zeros(8, dtype=tf.float32, device="cuda", requires_grad=True)
    w2 = tf.randn(8, 8, dtype=tf.float32, device="cuda", seed=12, requires_grad=True)
    b2 = tf.zeros(8, dtype=tf.float32, device="cuda", requires_grad=True)

    opt_aw = optim.AdamW(
        [{"params": [w1], "lr": 1e-2}, {"params": [b1], "lr": 2e-2}],
        fused_bucket=fused_bucket,
    )
    assert opt_aw.lr_tensor.shape == (2,)
    assert opt_aw.lr_tensor.dtype == tf.float32
    assert opt_aw.step_tensor.shape == (2,)
    assert opt_aw.step_tensor.dtype == tf.float32
    assert opt_aw.lr_tensor.tolist() == pytest.approx([1e-2, 2e-2], rel=1e-6)

    # 1-element lr broadcasts by initial group scale [1.0, 2.0]
    lr_1d = tf.tensor([5e-3], dtype=tf.float32, device="cuda")
    w1.grad = tf.ones_like(w1) * 0.1
    b1.grad = tf.ones_like(b1) * 0.1
    opt_aw.step(lr_1d)
    assert opt_aw.lr_tensor.tolist() == pytest.approx([5e-3, 1e-2], rel=1e-6)
    assert opt_aw.step_tensor.tolist() == pytest.approx([1.0, 1.0], rel=1e-6)

    # Explicit per-group 1D lr
    lr_2d = tf.tensor([1e-3, 4e-3], dtype=tf.float32, device="cuda")
    w1.grad = tf.ones_like(w1) * 0.1
    b1.grad = tf.ones_like(b1) * 0.1
    opt_aw.step(lr_2d)
    assert opt_aw.lr_tensor.tolist() == pytest.approx([1e-3, 4e-3], rel=1e-6)
    assert opt_aw.step_tensor.tolist() == pytest.approx([2.0, 2.0], rel=1e-6)

    # SGD multi-group with momentum
    opt_sgd = optim.SGD(
        [{"params": [w2], "lr": 0.1}, {"params": [b2], "lr": 0.05}],
        momentum=0.9,
        fused_bucket=fused_bucket,
    )
    assert opt_sgd.lr_tensor.shape == (2,)
    assert opt_sgd.step_tensor.shape == (2,)
    w2.grad = tf.ones_like(w2) * 0.2
    b2.grad = tf.ones_like(b2) * 0.2
    opt_sgd.step(tf.tensor([0.2], dtype=tf.float32, device="cuda"))
    assert opt_sgd.lr_tensor.tolist() == pytest.approx([0.2, 0.1], rel=1e-6)
    assert opt_sgd.step_tensor.tolist() == pytest.approx([1.0, 1.0], rel=1e-6)

    # Muon with 1 group + explicit adamw_lr -> S = 2 slots [muon_lr, adamw_lr]
    wm = tf.randn(16, 16, dtype=tf.bfloat16, device="cuda", seed=13, requires_grad=True)
    bm = tf.zeros(16, dtype=tf.bfloat16, device="cuda", requires_grad=True)
    opt_m = optim.Muon([wm, bm], lr=0.02, adamw_lr=0.002, ns_steps=3, fused_bucket=fused_bucket)
    assert opt_m.lr_tensor.shape == (2,)
    assert opt_m.step_tensor.shape == (1,)
    assert opt_m.lr_tensor.tolist() == pytest.approx([0.02, 0.002], rel=1e-5)
    wm.grad = tf.ones_like(wm) * 0.1
    bm.grad = tf.ones_like(bm) * 0.1
    opt_m.step(tf.tensor([0.01], dtype=tf.float32, device="cuda"))
    assert opt_m.lr_tensor.tolist() == pytest.approx([0.01, 0.001], rel=1e-5)
    assert opt_m.step_tensor.tolist() == pytest.approx([1.0], rel=1e-6)


@_GPU_REQUIRED
def test_lr_scheduler_next_lr_zero_item_sync(monkeypatch: pytest.MonkeyPatch):
    p = tf.randn(4, 4, dtype=tf.float32, device="cuda", seed=21, requires_grad=True)
    opt = optim.AdamW([p], lr=1e-2)
    sched = optim.lr_scheduler.WarmupCosineScheduler(
        opt, warmup_steps=2, total_steps=6, min_lr=1e-4
    )

    # value_at is pure math and does not mutate last_epoch
    cur_epoch = sched.last_epoch
    v3 = sched.value_at(3)
    assert sched.last_epoch == cur_epoch
    assert len(v3) == 1

    # Ensure .item() is never called during next_lr() or step()
    def _forbid_item(self):  # type: ignore[no-untyped-def]
        raise AssertionError("Tensor.item() must not be called in LRScheduler")

    monkeypatch.setattr(tf._tilefusion.Tensor, "item", _forbid_item)

    first_lr = sched.next_lr()
    ptr0 = first_lr.data_ptr()
    assert first_lr.shape == (1,)
    assert first_lr.dtype == tf.float32

    for _ in range(4):
        nxt = sched.next_lr()
        assert nxt.data_ptr() == ptr0
        sched.step()


@_GPU_REQUIRED
@pytest.mark.parametrize("fused_bucket", [False, True])
def test_compiled_state_machine_return_none_and_1d_lr(fused_bucket: bool):
    # Pin global RNG so model initialization is independent of prior tests.
    tf.manual_seed(42)
    m_eager = _TwoLayerNet()
    m_comp = _TwoLayerNet()
    with tf.no_grad():
        for pe, pc in zip(m_eager.parameters(), m_comp.parameters()):
            pc.copy_(pe)

    opt_eager = optim.AdamW(m_eager.parameters(), lr=1e-2, fused_bucket=fused_bucket)
    opt_comp = optim.AdamW(m_comp.parameters(), lr=1e-2, fused_bucket=fused_bucket)
    sched_eager = optim.lr_scheduler.CosineAnnealingLR(opt_eager, T_max=6, eta_min=1e-4)
    sched_comp = optim.lr_scheduler.CosineAnnealingLR(opt_comp, T_max=6, eta_min=1e-4)

    @tf.compile(dynamic={0: 0, 1: 0})
    def train_step(x: tf.Tensor, y: tf.Tensor, lr: tf.Tensor) -> None:
        logits = m_comp(x)
        loss = tf.nn.F.cross_entropy(logits, y)
        opt_comp.zero_grad()
        loss.backward()
        optim.clip_optimizer_grads(opt_comp, max_norm=1.0)
        opt_comp.step(lr, zero_grad=True)

    for step in range(4):
        x = tf.randn(4 + step, 16, dtype=tf.float32, device="cuda", seed=100 + step)
        y = tf.tensor([(i + step) % 8 for i in range(4 + step)], dtype=tf.int32, device="cuda")

        lr_e = sched_eager.next_lr()
        e_loss = tf.nn.F.cross_entropy(m_eager(x), y)
        opt_eager.zero_grad()
        e_loss.backward()
        optim.clip_optimizer_grads(opt_eager, max_norm=1.0)
        opt_eager.step(lr_e, zero_grad=True)

        lr_c = sched_comp.next_lr()
        ret = train_step(x, y, lr_c)
        assert ret is None

        for pe, pc in zip(m_eager.parameters(), m_comp.parameters()):
            assert _max_abs_diff(pe, pc) <= 5e-4
        assert _max_abs_diff(opt_eager.lr_tensor, opt_comp.lr_tensor) <= 1e-6
        assert _max_abs_diff(opt_eager.step_tensor, opt_comp.step_tensor) <= 1e-6

    assert train_step.compile_count() == 1


@_GPU_REQUIRED
def test_checkpoint_roundtrip_lr_and_step_tensors(tmp_path: Path):
    model = _TwoLayerNet()
    opt = optim.AdamW(model.parameters(), lr=3e-4, fused_bucket=True)
    x = tf.randn(4, 16, dtype=tf.float32, device="cuda", seed=7)
    y = tf.tensor([0, 1, 2, 3], dtype=tf.int32, device="cuda")

    lr_in = tf.tensor([1.5e-4], dtype=tf.float32, device="cuda")
    for _ in range(3):
        loss = tf.nn.F.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step(lr_in, zero_grad=True)

    ckpt_dir = tmp_path / "ckpt_phase5"
    save_checkpoint(ckpt_dir, model, optimizer=opt)

    model2 = _TwoLayerNet()
    opt2 = optim.AdamW(model2.parameters(), lr=9e-4, fused_bucket=True)
    load_training_checkpoint(model2, ckpt_dir, optimizer=opt2, device="cuda")

    assert opt2.lr_tensor.tolist() == pytest.approx([1.5e-4], rel=1e-6)
    assert opt2.step_tensor.tolist() == pytest.approx([3.0], rel=1e-6)


@_GPU_REQUIRED
def test_p01_zero_item_sync_optim_init_scheduler_and_grad_scaler(monkeypatch: pytest.MonkeyPatch):
    def _forbid_item(self):  # type: ignore[no-untyped-def]
        raise AssertionError("Tensor.item() must not be called on hot path")

    monkeypatch.setattr(tf._tilefusion.Tensor, "item", _forbid_item)

    # 1. Optimizer __init__ with multi-group 1D device tensor lr + LRScheduler __init__/step
    p1 = tf.ones((4,), dtype=tf.float32, device="cuda", requires_grad=True)
    p2 = tf.ones((4,), dtype=tf.float32, device="cuda", requires_grad=True)
    lr1 = tf.tensor([0.1], dtype=tf.float32, device="cuda")
    lr2 = tf.tensor([0.05], dtype=tf.float32, device="cuda")

    opt_sgd = optim.SGD([{"params": [p1], "lr": lr1}, {"params": [p2], "lr": lr2}], momentum=0.9)
    opt_aw = optim.AdamW([{"params": [p1], "lr": lr1}, {"params": [p2], "lr": lr2}])
    w_m = tf.randn(8, 8, dtype=tf.bfloat16, device="cuda", seed=31, requires_grad=True)
    b_m = tf.zeros(8, dtype=tf.bfloat16, device="cuda", requires_grad=True)
    opt_m = optim.Muon([w_m, b_m], lr=lr1, adamw_lr=lr2, ns_steps=3)

    sched = optim.lr_scheduler.StepLR(opt_aw, step_size=1, gamma=0.5)
    assert opt_sgd.lr_tensor.tolist() == pytest.approx([0.1, 0.05], rel=1e-6)
    assert opt_m.lr_tensor.tolist() == pytest.approx([0.1, 0.05], rel=1e-6)
    assert opt_aw.lr_tensor.tolist() == pytest.approx([0.1, 0.05], rel=1e-6)
    sched.step()
    assert opt_aw.lr_tensor.tolist() == pytest.approx([0.05, 0.025], rel=1e-6)

    # 2. GradScaler scale/unscale_/step/update without .item()
    p = tf.ones((4,), dtype=tf.float32, device="cuda", requires_grad=True)
    opt = optim.AdamW([p], lr=0.1)
    scaler = tf.GradScaler(init_scale=64.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=1)

    loss = scaler.scale(p.sum())
    assert loss.dtype == tf.float32

    # Inf step: skipped on device, step_tensor & lr_tensor preserved, p unchanged
    p.grad = tf.full((4,), float("inf"), dtype=tf.float32, device="cuda")
    scaler.unscale_(opt)
    scaler.step(opt)
    scaler.update()
    assert p.tolist() == pytest.approx([1.0, 1.0, 1.0, 1.0])
    assert opt.step_tensor.tolist() == pytest.approx([0.0])
    assert opt.lr_tensor.tolist() == pytest.approx([0.1])

    # Finite step: updates p, increments step_tensor, grows scale
    p.grad = tf.full((4,), 32.0, dtype=tf.float32, device="cuda")
    scaler.unscale_(opt)
    assert p.grad.tolist() == pytest.approx([1.0, 1.0, 1.0, 1.0])
    scaler.step(opt)
    scaler.update()
    assert p.tolist()[0] < 1.0
    assert opt.step_tensor.tolist() == pytest.approx([1.0])

    # Explicit user query get_scale() is allowed after restoring .item()
    monkeypatch.undo()
    assert scaler.get_scale() == pytest.approx(64.0)
