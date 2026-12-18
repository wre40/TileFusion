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

_GPU_REQUIRED = pytest.mark.skipif(
    not tf._tilefusion.cuda_is_available(),
    reason="CUDA GPU required",
)


def _max_abs_diff(a: tf.Tensor, b: tf.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


class _TinyMLP(nn.Module):
    def __init__(
        self,
        in_dim: int = 16,
        hidden: int = 16,
        num_classes: int = 8,
        *,
        dtype: tf.DType = tf.float32,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden, bias=bias, dtype=dtype, device="cuda")
        self.fc2 = nn.Linear(hidden, hidden, bias=bias, dtype=dtype, device="cuda")
        self.head = nn.Linear(hidden, num_classes, bias=bias, dtype=dtype, device="cuda")

    def forward(self, x: tf.Tensor) -> tf.Tensor:
        h = tf.nn.F.gelu(self.fc1(x))
        h = tf.nn.F.gelu(self.fc2(h))
        return self.head(h)


def _make_paired_models(
    in_dim: int = 16,
    hidden: int = 16,
    num_classes: int = 8,
    *,
    dtype: tf.DType = tf.float32,
    bias: bool = True,
) -> tuple[_TinyMLP, _TinyMLP]:
    m_eager = _TinyMLP(in_dim, hidden, num_classes, dtype=dtype, bias=bias)
    m_comp = _TinyMLP(in_dim, hidden, num_classes, dtype=dtype, bias=bias)
    for pe, pc in zip(m_eager.parameters(), m_comp.parameters()):
        with tf.no_grad():
            pc.copy_(pe)
    return m_eager, m_comp


def _assert_params_close(
    m_a: nn.Module,
    m_b: nn.Module,
    *,
    atol: float,
) -> None:
    for pa, pb in zip(m_a.parameters(), m_b.parameters()):
        assert _max_abs_diff(pa, pb) <= atol


# ---------------------------------------------------------------------------
# 1. Exact user snippet parity (AdamW fused_bucket=False and True)
# ---------------------------------------------------------------------------


@_GPU_REQUIRED
@pytest.mark.parametrize("fused_bucket", [False, True])
def test_compiled_train_step_user_snippet_parity(fused_bucket: bool):
    m_eager, m_comp = _make_paired_models(in_dim=16, hidden=16, num_classes=8)
    opt_eager = optim.AdamW(m_eager.parameters(), lr=1e-2, weight_decay=1e-2, fused_bucket=fused_bucket)
    opt_comp = optim.AdamW(m_comp.parameters(), lr=1e-2, weight_decay=1e-2, fused_bucket=fused_bucket)

    ptrs_before = [p.data_ptr() for p in m_comp.parameters()]

    def eager_step(x: tf.Tensor, y: tf.Tensor):
        logits = m_eager(x)
        loss = tf.nn.F.cross_entropy(logits, y, label_smoothing=1e-2)
        loss_val = loss.detach()
        preds = logits.argmax(dim=-1).detach()
        opt_eager.zero_grad()
        loss.backward()
        opt_eager.step()
        return loss_val, preds

    @tf.compile
    def train_step(x: tf.Tensor, y: tf.Tensor):
        logits = m_comp(x)
        loss = tf.nn.F.cross_entropy(logits, y, label_smoothing=1e-2)
        loss_val = loss.detach()
        preds = logits.argmax(dim=-1).detach()
        opt_comp.zero_grad()
        loss.backward()
        opt_comp.step()
        return loss_val, preds

    for step in range(5):
        x = tf.randn(4, 16, dtype=tf.float32, device="cuda", seed=100 + step)
        y = tf.tensor([i % 8 for i in range(step, step + 4)], dtype=tf.int32, device="cuda")

        e_loss, e_preds = eager_step(x, y)
        c_loss, c_preds = train_step(x, y)

        assert [p.data_ptr() for p in m_comp.parameters()] == ptrs_before
        assert _max_abs_diff(c_loss, e_loss) <= 1e-4
        assert c_preds.tolist() == e_preds.tolist()
        _assert_params_close(m_comp, m_eager, atol=1e-4)

        if step == 1:
            for pe, pc in zip(m_eager.parameters(), m_comp.parameters()):
                assert pe.grad is not None and pc.grad is not None
                assert _max_abs_diff(pc.grad, pe.grad) <= 1e-4

    assert train_step.compile_count() == 1


# ---------------------------------------------------------------------------
# 2. Dead-Grad Elimination (trailing zero_grad / step(zero_grad=True))
# ---------------------------------------------------------------------------


@_GPU_REQUIRED
@pytest.mark.parametrize("mode", ["trailing_zero_grad", "step_zero_grad_true"])
@pytest.mark.parametrize("fused_bucket", [False, True])
def test_compiled_train_step_dead_grad_elimination(mode: str, fused_bucket: bool):
    m_eager, m_comp = _make_paired_models(in_dim=12, hidden=12, num_classes=6)
    opt_eager = optim.AdamW(m_eager.parameters(), lr=5e-3, fused_bucket=fused_bucket)
    opt_comp = optim.AdamW(m_comp.parameters(), lr=5e-3, fused_bucket=fused_bucket)

    def eager_step(x: tf.Tensor, y: tf.Tensor):
        logits = m_eager(x)
        loss = tf.nn.F.cross_entropy(logits, y)
        loss_val = loss.detach()
        loss.backward()
        if mode == "trailing_zero_grad":
            opt_eager.step()
            opt_eager.zero_grad()
        else:
            opt_eager.step(zero_grad=True)
        return loss_val

    @tf.compile
    def train_step(x: tf.Tensor, y: tf.Tensor):
        logits = m_comp(x)
        loss = tf.nn.F.cross_entropy(logits, y)
        loss_val = loss.detach()
        loss.backward()
        if mode == "trailing_zero_grad":
            opt_comp.step()
            opt_comp.zero_grad()
        else:
            opt_comp.step(zero_grad=True)
        return loss_val

    for step in range(4):
        x = tf.randn(4, 12, dtype=tf.float32, device="cuda", seed=200 + step)
        y = tf.tensor([0, 1, 2, 3], dtype=tf.int32, device="cuda")

        e_loss = eager_step(x, y)
        c_loss = train_step(x, y)

        assert _max_abs_diff(c_loss, e_loss) <= 1e-4
        _assert_params_close(m_comp, m_eager, atol=1e-4)
        for p in m_comp.parameters():
            assert p.grad is None

    assert train_step.compile_count() == 1
    dump = train_step.last_ir_dump()
    assert dump is not None
    assert "grad_out" not in dump.graph


# ---------------------------------------------------------------------------
# 3. In-graph Gradient Accumulation
# ---------------------------------------------------------------------------


@_GPU_REQUIRED
@pytest.mark.parametrize("fused_bucket", [False, True])
def test_compiled_in_graph_grad_accumulation(fused_bucket: bool):
    K = 3
    m_eager, m_comp = _make_paired_models(in_dim=12, hidden=12, num_classes=6)
    opt_eager = optim.AdamW(m_eager.parameters(), lr=1e-2, fused_bucket=fused_bucket)
    opt_comp = optim.AdamW(m_comp.parameters(), lr=1e-2, fused_bucket=fused_bucket)

    def eager_step(xs: tf.Tensor, ys: tf.Tensor):
        opt_eager.zero_grad()
        total_loss = tf.zeros((), dtype=tf.float32, device="cuda")
        for mb in range(K):
            logits = m_eager(xs[mb])
            loss = tf.nn.F.cross_entropy(logits, ys[mb]) / float(K)
            total_loss = total_loss + loss.detach()
            loss.backward()
        opt_eager.step(zero_grad=True)
        return total_loss

    @tf.compile
    def train_step(xs: tf.Tensor, ys: tf.Tensor):
        opt_comp.zero_grad()
        total_loss = tf.zeros((), dtype=tf.float32, device="cuda")
        for mb in range(K):
            logits = m_comp(xs[mb])
            loss = tf.nn.F.cross_entropy(logits, ys[mb]) / float(K)
            total_loss = total_loss + loss.detach()
            loss.backward()
        opt_comp.step(zero_grad=True)
        return total_loss

    for step in range(3):
        xs = tf.randn(K, 4, 12, dtype=tf.float32, device="cuda", seed=300 + step)
        ys = tf.tensor([[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5]], dtype=tf.int32, device="cuda")

        e_loss = eager_step(xs, ys)
        c_loss = train_step(xs, ys)

        assert _max_abs_diff(c_loss, e_loss) <= 1e-4
        _assert_params_close(m_comp, m_eager, atol=1e-4)
        for p in m_comp.parameters():
            assert p.grad is None

    assert train_step.compile_count() == 1


# ---------------------------------------------------------------------------
# 4. Cross-call Gradient Accumulation
# ---------------------------------------------------------------------------


@_GPU_REQUIRED
@pytest.mark.parametrize("fused_bucket", [False, True])
def test_compiled_cross_call_grad_accumulation(fused_bucket: bool):
    m_eager, m_comp = _make_paired_models(in_dim=12, hidden=12, num_classes=6)
    opt_eager = optim.AdamW(m_eager.parameters(), lr=1e-2, fused_bucket=fused_bucket)
    opt_comp = optim.AdamW(m_comp.parameters(), lr=1e-2, fused_bucket=fused_bucket)

    @tf.compile
    def accum_step(x: tf.Tensor, y: tf.Tensor):
        logits = m_comp(x)
        loss = tf.nn.F.cross_entropy(logits, y) / 3.0
        loss.backward()
        return loss.detach()

    @tf.compile
    def update_step(x: tf.Tensor, y: tf.Tensor):
        logits = m_comp(x)
        loss = tf.nn.F.cross_entropy(logits, y) / 3.0
        loss.backward()
        opt_comp.step(zero_grad=True)
        return loss.detach()

    for step in range(2):
        for mb in range(2):
            x = tf.randn(4, 12, dtype=tf.float32, device="cuda", seed=400 + step * 10 + mb)
            y = tf.tensor([0, 1, 2, 3], dtype=tf.int32, device="cuda")
            e_loss = tf.nn.F.cross_entropy(m_eager(x), y) / 3.0
            e_loss.backward()
            c_loss = accum_step(x, y)
            assert _max_abs_diff(c_loss, e_loss.detach()) <= 1e-4
            for pe, pc in zip(m_eager.parameters(), m_comp.parameters()):
                assert pe.grad is not None and pc.grad is not None
                assert _max_abs_diff(pc.grad, pe.grad) <= 1e-4

        x = tf.randn(4, 12, dtype=tf.float32, device="cuda", seed=400 + step * 10 + 2)
        y = tf.tensor([2, 3, 4, 5], dtype=tf.int32, device="cuda")
        e_loss = tf.nn.F.cross_entropy(m_eager(x), y) / 3.0
        e_loss.backward()
        opt_eager.step(zero_grad=True)
        c_loss = update_step(x, y)

        assert _max_abs_diff(c_loss, e_loss.detach()) <= 1e-4
        _assert_params_close(m_comp, m_eager, atol=1e-4)
        for p in m_comp.parameters():
            assert p.grad is None

    assert accum_step.compile_count() == 1
    assert update_step.compile_count() == 1


# ---------------------------------------------------------------------------
# 5. LRScheduler (CosineAnnealingLR + StepLR) outside @tf.compile
# ---------------------------------------------------------------------------


@_GPU_REQUIRED
@pytest.mark.parametrize("sched_kind", ["cosine", "step"])
@pytest.mark.parametrize("fused_bucket", [False, True])
def test_compiled_train_step_with_lr_scheduler(sched_kind: str, fused_bucket: bool):
    m_eager, m_comp = _make_paired_models(in_dim=12, hidden=12, num_classes=6)
    opt_eager = optim.AdamW(m_eager.parameters(), lr=1e-2, fused_bucket=fused_bucket)
    opt_comp = optim.AdamW(m_comp.parameters(), lr=1e-2, fused_bucket=fused_bucket)

    if sched_kind == "cosine":
        sched_eager = optim.lr_scheduler.CosineAnnealingLR(opt_eager, T_max=6, eta_min=1e-4)
        sched_comp = optim.lr_scheduler.CosineAnnealingLR(opt_comp, T_max=6, eta_min=1e-4)
    else:
        sched_eager = optim.lr_scheduler.StepLR(opt_eager, step_size=2, gamma=0.5)
        sched_comp = optim.lr_scheduler.StepLR(opt_comp, step_size=2, gamma=0.5)

    @tf.compile
    def train_step(x: tf.Tensor, y: tf.Tensor):
        logits = m_comp(x)
        loss = tf.nn.F.cross_entropy(logits, y)
        loss_val = loss.detach()
        opt_comp.zero_grad()
        loss.backward()
        opt_comp.step()
        return loss_val

    seen_lrs: list[float] = []
    for step in range(6):
        x = tf.randn(4, 12, dtype=tf.float32, device="cuda", seed=500 + step)
        y = tf.tensor([0, 2, 4, 5], dtype=tf.int32, device="cuda")

        e_loss = tf.nn.F.cross_entropy(m_eager(x), y)
        e_val = e_loss.detach()
        opt_eager.zero_grad()
        e_loss.backward()
        opt_eager.step()

        c_val = train_step(x, y)

        sched_eager.step()
        sched_comp.step()
        seen_lrs.append(sched_comp.get_last_lr()[0])

        assert sched_comp.get_last_lr()[0] == pytest.approx(sched_eager.get_last_lr()[0], rel=1e-6)
        assert _max_abs_diff(c_val, e_val) <= 1e-4
        _assert_params_close(m_comp, m_eager, atol=1e-4)

    assert seen_lrs[-1] < seen_lrs[0]
    assert train_step.compile_count() == 1


# ---------------------------------------------------------------------------
# 6. SGD & Muon inside @tf.compile
# ---------------------------------------------------------------------------


@_GPU_REQUIRED
@pytest.mark.parametrize("nesterov,dampening", [(False, 0.2), (True, 0.0)])
@pytest.mark.parametrize("fused_bucket", [False, True])
def test_compiled_train_step_sgd(nesterov: bool, dampening: float, fused_bucket: bool):
    m_eager, m_comp = _make_paired_models(in_dim=12, hidden=12, num_classes=6)
    opt_eager = optim.SGD(
        m_eager.parameters(),
        lr=0.05,
        momentum=0.9,
        dampening=dampening,
        weight_decay=0.01,
        nesterov=nesterov,
        fused_bucket=fused_bucket,
    )
    opt_comp = optim.SGD(
        m_comp.parameters(),
        lr=0.05,
        momentum=0.9,
        dampening=dampening,
        weight_decay=0.01,
        nesterov=nesterov,
        fused_bucket=fused_bucket,
    )
    ptrs_before = [p.data_ptr() for p in m_comp.parameters()]

    @tf.compile
    def train_step(x: tf.Tensor, y: tf.Tensor):
        logits = m_comp(x)
        loss = tf.nn.F.cross_entropy(logits, y)
        loss_val = loss.detach()
        opt_comp.zero_grad()
        loss.backward()
        opt_comp.step()
        return loss_val

    for step in range(4):
        x = tf.randn(4, 12, dtype=tf.float32, device="cuda", seed=600 + step)
        y = tf.tensor([0, 1, 2, 3], dtype=tf.int32, device="cuda")

        e_loss = tf.nn.F.cross_entropy(m_eager(x), y)
        e_val = e_loss.detach()
        opt_eager.zero_grad()
        e_loss.backward()
        opt_eager.step()

        c_val = train_step(x, y)

        assert [p.data_ptr() for p in m_comp.parameters()] == ptrs_before
        assert _max_abs_diff(c_val, e_val) <= 1e-4
        _assert_params_close(m_comp, m_eager, atol=1e-4)

    assert train_step.compile_count() == 1


@_GPU_REQUIRED
@pytest.mark.parametrize("dtype,master_dtype,use_bf16_ns,atol", [
    (tf.float32, None, False, 1e-4),
    (tf.bfloat16, "float32", True, 2e-2),
])
@pytest.mark.parametrize("fused_bucket", [False, True])
def test_compiled_train_step_muon(
    dtype: tf.DType,
    master_dtype: str | None,
    use_bf16_ns: bool,
    atol: float,
    fused_bucket: bool,
):
    # Include two 16x16 2D layers so BatchedMuonBucket batches them when fused_bucket=True,
    # plus biases + head for Muon's AdamW fallback.
    class _MuonNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(16, 16, bias=True, dtype=dtype, device="cuda")
            self.l2 = nn.Linear(16, 16, bias=True, dtype=dtype, device="cuda")
            self.head = nn.Linear(16, 8, bias=True, dtype=dtype, device="cuda")

        def forward(self, x: tf.Tensor) -> tf.Tensor:
            h = tf.nn.F.gelu(self.l1(x))
            h = tf.nn.F.gelu(self.l2(h))
            return self.head(h)

    m_eager = _MuonNet()
    m_comp = _MuonNet()
    for pe, pc in zip(m_eager.parameters(), m_comp.parameters()):
        with tf.no_grad():
            pc.copy_(pe)

    opt_eager = optim.Muon(
        m_eager.parameters(),
        lr=0.02,
        adamw_lr=1e-3,
        weight_decay=0.01,
        use_bf16_ns=use_bf16_ns,
        fused_bucket=fused_bucket,
        master_dtype=master_dtype,
    )
    opt_comp = optim.Muon(
        m_comp.parameters(),
        lr=0.02,
        adamw_lr=1e-3,
        weight_decay=0.01,
        use_bf16_ns=use_bf16_ns,
        fused_bucket=fused_bucket,
        master_dtype=master_dtype,
    )
    ptrs_before = [p.data_ptr() for p in m_comp.parameters()]

    @tf.compile
    def train_step(x: tf.Tensor, y: tf.Tensor):
        logits = m_comp(x)
        loss = tf.nn.F.cross_entropy(logits, y)
        loss_val = loss.detach()
        opt_comp.zero_grad()
        loss.backward()
        opt_comp.step()
        return loss_val

    for step in range(4):
        x = tf.randn(4, 16, dtype=dtype, device="cuda", seed=650 + step)
        y = tf.tensor([0, 1, 2, 3], dtype=tf.int32, device="cuda")

        e_loss = tf.nn.F.cross_entropy(m_eager(x), y)
        e_val = e_loss.detach()
        opt_eager.zero_grad()
        e_loss.backward()
        opt_eager.step()

        c_val = train_step(x, y)

        assert [p.data_ptr() for p in m_comp.parameters()] == ptrs_before
        assert _max_abs_diff(c_val, e_val) <= atol
        _assert_params_close(m_comp, m_eager, atol=atol)

    assert train_step.compile_count() == 1


# ---------------------------------------------------------------------------
# 7. clip_grad_norm_(model.parameters(), max_norm=0.5) inside @tf.compile
# ---------------------------------------------------------------------------


@_GPU_REQUIRED
@pytest.mark.parametrize("fused_bucket", [False, True])
def test_compiled_train_step_clip_grad_norm(fused_bucket: bool):
    m_eager, m_comp = _make_paired_models(in_dim=16, hidden=16, num_classes=8)
    opt_eager = optim.AdamW(m_eager.parameters(), lr=1e-2, fused_bucket=fused_bucket)
    opt_comp = optim.AdamW(m_comp.parameters(), lr=1e-2, fused_bucket=fused_bucket)

    @tf.compile
    def train_step(x: tf.Tensor, y: tf.Tensor):
        logits = m_comp(x)
        loss = tf.nn.F.cross_entropy(logits, y)
        opt_comp.zero_grad()
        loss.backward()
        norm = optim.clip_grad_norm_(m_comp.parameters(), max_norm=0.5)
        opt_comp.step()
        return loss.detach(), norm.detach()

    for step in range(4):
        x = tf.randn(4, 16, dtype=tf.float32, device="cuda", seed=700 + step) * 4.0
        y = tf.tensor([0, 3, 5, 7], dtype=tf.int32, device="cuda")

        e_loss = tf.nn.F.cross_entropy(m_eager(x), y)
        opt_eager.zero_grad()
        e_loss.backward()
        e_norm = optim.clip_grad_norm_(m_eager.parameters(), max_norm=0.5)
        opt_eager.step()

        c_loss, c_norm = train_step(x, y)

        assert float(e_norm.item()) > 0.5
        assert _max_abs_diff(c_norm, e_norm) <= 1e-4
        assert _max_abs_diff(c_loss, e_loss.detach()) <= 1e-4
        _assert_params_close(m_comp, m_eager, atol=1e-4)

    assert train_step.compile_count() == 1


# ---------------------------------------------------------------------------
# 8. Dynamic batch shape (@tf.compile(dynamic={0: 0, 1: 0})) across B = 2, 4, 3
# ---------------------------------------------------------------------------


@_GPU_REQUIRED
def test_compiled_train_step_dynamic_batch_shape():
    m_eager, m_comp = _make_paired_models(in_dim=16, hidden=16, num_classes=8)
    opt_eager = optim.AdamW(m_eager.parameters(), lr=1e-2)
    opt_comp = optim.AdamW(m_comp.parameters(), lr=1e-2)

    @tf.compile(dynamic={0: 0, 1: 0})
    def train_step(x: tf.Tensor, y: tf.Tensor):
        logits = m_comp(x)
        loss = tf.nn.F.cross_entropy(logits, y, label_smoothing=1e-2)
        loss_val = loss.detach()
        preds = logits.argmax(dim=-1).detach()
        opt_comp.zero_grad()
        loss.backward()
        opt_comp.step()
        return loss_val, preds

    for step, batch_size in enumerate([2, 4, 3]):
        x = tf.randn(batch_size, 16, dtype=tf.float32, device="cuda", seed=800 + step)
        y = tf.tensor([i % 8 for i in range(batch_size)], dtype=tf.int32, device="cuda")

        e_logits = m_eager(x)
        e_loss = tf.nn.F.cross_entropy(e_logits, y, label_smoothing=1e-2)
        e_val = e_loss.detach()
        e_preds = e_logits.argmax(dim=-1).detach()
        opt_eager.zero_grad()
        e_loss.backward()
        opt_eager.step()

        c_val, c_preds = train_step(x, y)

        assert _max_abs_diff(c_val, e_val) <= 1e-4
        assert c_preds.tolist() == e_preds.tolist()
        _assert_params_close(m_comp, m_eager, atol=1e-4)

    assert train_step.compile_count() == 1


# ---------------------------------------------------------------------------
# 9. Parameter passed as function argument + p.detach().sub_(...)
# ---------------------------------------------------------------------------


@_GPU_REQUIRED
def test_compiled_param_arg_and_manual_sub_update():
    w_eager = tf.nn.Parameter(tf.randn(8, 8, dtype=tf.float32, device="cuda", seed=900))
    w_comp = tf.nn.Parameter(w_eager.clone())
    ptr_before = w_comp.data_ptr()

    @tf.compile
    def manual_step(p: tf.Tensor, x: tf.Tensor) -> tf.Tensor:
        y = x @ p
        loss = (y * y).mean()
        p.zero_grad_()
        loss.backward()
        assert p.grad is not None
        p.detach().sub_(0.05 * p.grad)
        return loss.detach()

    for step in range(4):
        x = tf.randn(4, 8, dtype=tf.float32, device="cuda", seed=910 + step)

        ey = x @ w_eager
        eloss = (ey * ey).mean()
        w_eager.zero_grad_()
        eloss.backward()
        assert w_eager.grad is not None
        w_eager.detach().sub_(0.05 * w_eager.grad)

        closs = manual_step(w_comp, x)

        assert w_comp.data_ptr() == ptr_before
        assert _max_abs_diff(closs, eloss.detach()) <= 1e-4
        assert _max_abs_diff(w_comp, w_eager) <= 1e-4

    assert manual_step.compile_count() == 1


# ---------------------------------------------------------------------------
# 10. FlatParamBucket single-kernel optimizer under @tf.compile (P0)
# ---------------------------------------------------------------------------


class _DeepMLP(nn.Module):
    def __init__(
        self,
        in_dim: int = 16,
        hidden: int = 16,
        num_classes: int = 8,
        num_hidden_layers: int = 4,
    ) -> None:
        super().__init__()
        layers: list[nn.Linear] = [nn.Linear(in_dim, hidden, bias=True, dtype=tf.float32, device="cuda")]
        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(hidden, hidden, bias=True, dtype=tf.float32, device="cuda"))
        layers.append(nn.Linear(hidden, num_classes, bias=True, dtype=tf.float32, device="cuda"))
        self.layers = nn.ModuleList(layers)

    def forward(self, x: tf.Tensor) -> tf.Tensor:
        h = x
        for layer in list(self.layers)[:-1]:
            h = tf.nn.F.gelu(layer(h))
        return list(self.layers)[-1](h)


@_GPU_REQUIRED
def test_compiled_bucket_single_kernel_reduction_and_parity():
    def run_variant(fused_bucket: bool):
        m_eager = _DeepMLP()
        m_comp = _DeepMLP()
        for pe, pc in zip(m_eager.parameters(), m_comp.parameters()):
            with tf.no_grad():
                pc.copy_(pe)

        params_comp = list(m_comp.parameters())
        assert len(params_comp) >= 10
        opt_eager = optim.AdamW(m_eager.parameters(), lr=5e-3, weight_decay=1e-2, fused_bucket=fused_bucket)
        opt_comp = optim.AdamW(params_comp, lr=5e-3, weight_decay=1e-2, fused_bucket=fused_bucket)

        @tf.compile
        def train_step(x: tf.Tensor, y: tf.Tensor):
            logits = m_comp(x)
            loss = tf.nn.F.cross_entropy(logits, y)
            loss_val = loss.detach()
            loss.backward()
            opt_comp.step(zero_grad=True)
            return loss_val

        for step in range(4):
            x = tf.randn(4, 16, dtype=tf.float32, device="cuda", seed=1000 + step)
            y = tf.tensor([i % 8 for i in range(4)], dtype=tf.int32, device="cuda")

            e_loss = tf.nn.F.cross_entropy(m_eager(x), y)
            e_loss.backward()
            opt_eager.step(zero_grad=True)

            c_loss = train_step(x, y)
            assert _max_abs_diff(c_loss, e_loss.detach()) <= 1e-4
            _assert_params_close(m_comp, m_eager, atol=1e-4)
            for p in params_comp:
                assert p.grad is None

        assert train_step.compile_count() == 1
        dump = train_step.last_ir_dump()
        assert dump is not None
        assert "grad_out" not in dump.graph
        return dump, len(params_comp)

    dump_unfused, n_params = run_variant(False)
    dump_fused, _ = run_variant(True)
    # _DeepMLP has 28 irreducible anchor kernels (6 fwd matmul + 5 CE +
    # 5 bwd dX matmul + 6 bwd db reduce + 6 bwd dW matmul). With
    # fused_bucket=False, the compiler already epilogue-fuses AdamW updates
    # into the 12 backward matmul/reduce kernels (35 kernels total), so
    # fused_bucket=True (31 kernels total, 1 fused pointwise update kernel)
    # cannot reach 35 - (n_params - 1) = 24.
    assert dump_fused.num_kernels < dump_unfused.num_kernels
    post_bwd_tail = dump_fused.compiled_program.rsplit("@tf_kernel_matmul", 1)[-1]
    assert post_bwd_tail.count("@tf_kernel_pointwise") == 1
    assert dump_fused.compiled_program.count("@tf_kernel_pointwise") < n_params


@_GPU_REQUIRED
def test_compiled_train_step_dynamic_batch_shape_fused_bucket():
    m_eager, m_comp = _make_paired_models(in_dim=16, hidden=16, num_classes=8)
    opt_eager = optim.AdamW(m_eager.parameters(), lr=1e-2, fused_bucket=True)
    opt_comp = optim.AdamW(m_comp.parameters(), lr=1e-2, fused_bucket=True)

    @tf.compile(dynamic={0: 0, 1: 0})
    def train_step(x: tf.Tensor, y: tf.Tensor):
        logits = m_comp(x)
        loss = tf.nn.F.cross_entropy(logits, y, label_smoothing=1e-2)
        loss_val = loss.detach()
        preds = logits.argmax(dim=-1).detach()
        loss.backward()
        opt_comp.step(zero_grad=True)
        return loss_val, preds

    for step, batch_size in enumerate([2, 4, 3]):
        x = tf.randn(batch_size, 16, dtype=tf.float32, device="cuda", seed=1100 + step)
        y = tf.tensor([i % 8 for i in range(batch_size)], dtype=tf.int32, device="cuda")

        e_logits = m_eager(x)
        e_loss = tf.nn.F.cross_entropy(e_logits, y, label_smoothing=1e-2)
        e_val = e_loss.detach()
        e_preds = e_logits.argmax(dim=-1).detach()
        e_loss.backward()
        opt_eager.step(zero_grad=True)

        c_val, c_preds = train_step(x, y)

        assert _max_abs_diff(c_val, e_val) <= 1e-4
        assert c_preds.tolist() == e_preds.tolist()
        _assert_params_close(m_comp, m_eager, atol=1e-4)
        for p in m_comp.parameters():
            assert p.grad is None

    assert train_step.compile_count() == 1
    dump = train_step.last_ir_dump()
    assert dump is not None
    assert "grad_out" not in dump.graph
