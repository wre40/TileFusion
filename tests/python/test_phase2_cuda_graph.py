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
    def __init__(self, in_dim: int = 16, hidden: int = 16, out_dim: int = 8) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden, bias=True, dtype=tf.float32, device="cuda")
        self.fc2 = nn.Linear(hidden, out_dim, bias=True, dtype=tf.float32, device="cuda")

    def forward(self, x: tf.Tensor) -> tf.Tensor:
        return self.fc2(tf.nn.F.relu(self.fc1(x)))


def test_cuda_graph_compile_options_binding():
    opts = tf._tilefusion.CompileOptions()
    assert opts.cuda_graph is False
    opts.cuda_graph = True
    assert opts.cuda_graph is True


def test_gpu_compile_options_binding():
    opts = tf.CompileOptions()
    assert isinstance(opts.gpu, tf.GpuCompileOptions)
    assert opts.gpu.enable_tma is True
    assert opts.gpu.enable_tma_loads is None
    assert opts.gpu.enable_tma_gather is None
    opts.gpu.enable_tma = False
    opts.gpu.enable_tma_loads = True
    opts.gpu.enable_tma_gather = False
    assert opts.gpu.enable_tma is False
    assert opts.gpu.enable_tma_loads is True
    assert opts.gpu.enable_tma_gather is False
    assert not hasattr(opts, "enable_tma")


@_GPU_REQUIRED
@pytest.mark.parametrize("fused_bucket", [True, False])
def test_cuda_graph_train_step_changing_ptrs_and_0d_lr(fused_bucket: bool):
    model_ref = _TinyMLP()
    model_cg = _TinyMLP()
    model_cg.load_state_dict({k: v.clone() for k, v in model_ref.state_dict().items()})

    opt_ref = optim.AdamW(model_ref.parameters(), lr=1e-2, fused_bucket=fused_bucket)
    opt_cg = optim.AdamW(model_cg.parameters(), lr=1e-2, fused_bucket=fused_bucket)

    def step_ref(x: tf.Tensor, y: tf.Tensor, lr: tf.Tensor) -> tf.Tensor:
        opt_ref.zero_grad(set_to_none=False)
        pred = model_ref(x)
        diff = pred - y
        loss = (diff * diff).mean()
        loss.backward()
        opt_ref.step(lr)
        return loss

    @tf.compile(cuda_graph=True)
    def step_cg(x: tf.Tensor, y: tf.Tensor, lr: tf.Tensor) -> tf.Tensor:
        opt_cg.zero_grad(set_to_none=False)
        pred = model_cg(x)
        diff = pred - y
        loss = (diff * diff).mean()
        loss.backward()
        opt_cg.step(lr)
        return loss

    lrs = [1e-2, 5e-3, 2e-3, 1e-3, 5e-4]
    for step_idx, lr_val in enumerate(lrs):
        # Fresh tensors every step -> changing data_ptr()s and 0-D lr updates.
        x = tf.randn(8, 16, dtype=tf.float32, device="cuda", seed=100 + step_idx)
        y = tf.randn(8, 8, dtype=tf.float32, device="cuda", seed=200 + step_idx)
        lr_0d = tf.tensor(lr_val, dtype=tf.float32, device="cuda")
        assert lr_0d.ndim == 0

        loss_ref = step_ref(x.clone(), y.clone(), lr_0d.clone())
        loss_cg = step_cg(x, y, lr_0d)

        assert _max_abs_diff(loss_cg, loss_ref) < 1e-5

    assert step_cg.compile_count() == 1
    assert step_cg.cache_hit_count() == len(lrs) - 1

    for p_ref, p_cg in zip(model_ref.parameters(), model_cg.parameters()):
        assert _max_abs_diff(p_cg, p_ref) < 1e-5


@_GPU_REQUIRED
def test_cuda_graph_non_contiguous_input_views():
    model_ref = _TinyMLP()
    model_cg = _TinyMLP()
    model_cg.load_state_dict({k: v.clone() for k, v in model_ref.state_dict().items()})

    opt_ref = optim.SGD(model_ref.parameters(), lr=1e-2, fused_bucket=True)
    opt_cg = optim.SGD(model_cg.parameters(), lr=1e-2, fused_bucket=True)

    @tf.compile(cuda_graph=True)
    def step_cg(x: tf.Tensor, y: tf.Tensor, lr: tf.Tensor) -> tf.Tensor:
        opt_cg.zero_grad(set_to_none=False)
        pred = model_cg(x)
        diff = pred - y
        loss = (diff * diff).mean()
        loss.backward()
        opt_cg.step(lr)
        return loss

    for step_idx in range(4):
        # Non-contiguous transpose & strided slice views with different data_ptr()s.
        x_base = tf.randn(16, 8, dtype=tf.float32, device="cuda", seed=300 + step_idx)
        x_view = x_base.transpose(0, 1)  # shape (8, 16), non-contiguous
        y_base = tf.randn(8, 16, dtype=tf.float32, device="cuda", seed=400 + step_idx)
        y_view = y_base[:, ::2]  # shape (8, 8), non-contiguous
        lr_0d = tf.tensor(1e-2 / (step_idx + 1), dtype=tf.float32, device="cuda")

        opt_ref.zero_grad(set_to_none=False)
        pred_ref = model_ref(x_view.contiguous())
        diff_ref = pred_ref - y_view.contiguous()
        loss_ref = (diff_ref * diff_ref).mean()
        loss_ref.backward()
        opt_ref.step(lr_0d.clone())

        loss_cg = step_cg(x_view, y_view, lr_0d)
        assert _max_abs_diff(loss_cg, loss_ref) < 1e-5

    assert step_cg.compile_count() == 1
    assert step_cg.cache_hit_count() == 3


@_GPU_REQUIRED
def test_cuda_graph_strict_input_contract_scalars():
    @tf.compile(cuda_graph=True)
    def fn_const_scalar(x: tf.Tensor, scale: float) -> tf.Tensor:
        return x * scale + 1.0

    x = tf.randn(4, 8, dtype=tf.float32, device="cuda", seed=500)
    out1 = fn_const_scalar(x, 2.0)
    assert _max_abs_diff(out1, x * 2.0 + 1.0) < 1e-5
    assert fn_const_scalar.compile_count() == 1

    # Same scalar hits cache; different scalar creates separate graph bucket.
    out1b = fn_const_scalar(x, 2.0)
    assert _max_abs_diff(out1b, x * 2.0 + 1.0) < 1e-5
    assert fn_const_scalar.compile_count() == 1

    out2 = fn_const_scalar(x, 3.5)
    assert _max_abs_diff(out2, x * 3.5 + 1.0) < 1e-5
    assert fn_const_scalar.compile_count() == 2

    # Dynamic tf.Scalar is forbidden in cuda_graph=True mode.
    with pytest.raises(tf.TraceError, match="cuda_graph=True"):
        fn_const_scalar(x, tf.Scalar(2.0))


@_GPU_REQUIRED
def test_cuda_graph_zero_grad_set_to_none_recapture():
    w = tf.randn(8, 8, dtype=tf.float32, device="cuda", seed=600, requires_grad=True)
    opt = optim.SGD([w], lr=0.05, fused_bucket=False)

    @tf.compile(cuda_graph=True)
    def step_fn(x: tf.Tensor, y: tf.Tensor) -> tf.Tensor:
        pred = x @ w
        diff = pred - y
        loss = (diff * diff).mean()
        loss.backward()
        return loss

    for step_idx in range(4):
        # set_to_none=True outside the compiled graph causes leaf.grad data_ptr() drift
        # on step 1 -> must re-capture CUDAGraph without recompiling.
        opt.zero_grad(set_to_none=True)
        x = tf.randn(4, 8, dtype=tf.float32, device="cuda", seed=700 + step_idx)
        y = tf.randn(4, 8, dtype=tf.float32, device="cuda", seed=800 + step_idx)
        loss = step_fn(x, y)
        assert float(loss.item()) >= 0.0
        opt.step()

    assert step_fn.compile_count() == 1


@_GPU_REQUIRED
def test_cuda_graph_alias_input_slot_writeback():
    @tf.compile(cuda_graph=True)
    def add_inplace(x: tf.Tensor, y: tf.Tensor) -> tf.Tensor:
        x.add_(y)
        return x

    for i in range(3):
        x = tf.ones(4, 4, dtype=tf.float32, device="cuda") * float(i + 1)
        y = tf.ones(4, 4, dtype=tf.float32, device="cuda") * 2.0
        out = add_inplace(x, y)
        expected = tf.ones(4, 4, dtype=tf.float32, device="cuda") * float(i + 3)
        assert _max_abs_diff(x, expected) < 1e-6
        assert _max_abs_diff(out, expected) < 1e-6

    assert add_inplace.compile_count() == 1
