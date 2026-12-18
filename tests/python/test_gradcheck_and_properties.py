"""Finite-difference gradcheck and random-shape eager-vs-compile property tests on CPU."""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence

import pytest
import tilefusion as tf
import tilefusion.nn.functional as F


def _flatten(nested: object) -> list[float]:
    if isinstance(nested, list):
        out: list[float] = []
        for item in nested:
            out.extend(_flatten(item))
        return out
    return [float(nested)]


def _unflatten(flat: list[float], shape: tuple[int, ...]) -> object:
    if not shape:
        return flat[0]
    if len(shape) == 1:
        return list(flat[: shape[0]])
    stride = 1
    for dim in shape[1:]:
        stride *= dim
    return [
        _unflatten(flat[i * stride : (i + 1) * stride], shape[1:])
        for i in range(shape[0])
    ]


def _assert_gradcheck(
    fn: Callable[..., tf.Tensor],
    inputs: Sequence[tf.Tensor],
    *,
    eps: float = 1e-6,
    rtol: float = 1e-3,
    atol: float = 1e-4,
) -> None:
    """Compare autograd backward gradients against central finite differences."""
    dtype = inputs[0].dtype
    # Compute analytical gradients using a deterministic non-uniform projection weight.
    ana_inputs = [
        tf.tensor(inp.tolist(), dtype=dtype, device="cpu", requires_grad=True)
        for inp in inputs
    ]
    out = fn(*ana_inputs)
    out_flat = _flatten(out.tolist())
    proj_vals = [0.3 + 0.17 * ((i % 7) - 3) for i in range(len(out_flat))]
    proj = tf.tensor(_unflatten(proj_vals, tuple(out.shape)), dtype=dtype, device="cpu")
    loss = (out * proj).sum() if out.numel() > 1 else out * proj
    loss.backward()

    for idx, (inp, ana_inp) in enumerate(zip(inputs, ana_inputs)):
        assert ana_inp.grad is not None, f"Missing grad for input {idx}"
        ana_grad = _flatten(ana_inp.grad.tolist())
        base_flat = _flatten(inp.tolist())
        shape = tuple(inp.shape)

        for elem_idx in range(len(base_flat)):
            plus_flat = list(base_flat)
            minus_flat = list(base_flat)
            plus_flat[elem_idx] += eps
            minus_flat[elem_idx] -= eps

            with tf.no_grad():
                plus_inputs = [
                    tf.tensor(_unflatten(plus_flat, shape), dtype=dtype, device="cpu")
                    if j == idx
                    else tf.tensor(other.tolist(), dtype=other.dtype, device="cpu")
                    for j, other in enumerate(inputs)
                ]
                minus_inputs = [
                    tf.tensor(_unflatten(minus_flat, shape), dtype=dtype, device="cpu")
                    if j == idx
                    else tf.tensor(other.tolist(), dtype=other.dtype, device="cpu")
                    for j, other in enumerate(inputs)
                ]
                out_plus = fn(*plus_inputs)
                out_minus = fn(*minus_inputs)
                l_plus = float(((out_plus * proj).sum() if out_plus.numel() > 1 else out_plus * proj).item())
                l_minus = float(((out_minus * proj).sum() if out_minus.numel() > 1 else out_minus * proj).item())

            num_grad = (l_plus - l_minus) / (2.0 * eps)
            assert ana_grad[elem_idx] == pytest.approx(num_grad, rel=rtol, abs=atol), (
                f"Grad mismatch for input {idx} element {elem_idx}: "
                f"analytical={ana_grad[elem_idx]}, numerical={num_grad}"
            )


def test_gradcheck_add_and_mul() -> None:
    a = tf.tensor([[1.2, -0.7, 0.4], [0.9, 1.5, -1.1]], dtype=tf.float64, device="cpu")
    b = tf.tensor([[0.3, 0.8, -0.5]], dtype=tf.float64, device="cpu")
    _assert_gradcheck(lambda x, y: x + y, [a, b])
    _assert_gradcheck(lambda x, y: x * y, [a, b])


def test_gradcheck_matmul() -> None:
    a = tf.tensor(
        [[0.5, -1.1, 0.8, 0.2], [-0.4, 0.9, -0.3, 1.2], [0.7, 0.1, -0.6, 0.4]],
        dtype=tf.float32,
        device="cpu",
    )
    b = tf.tensor(
        [[0.6, -0.2], [1.1, 0.4], [-0.5, 0.9], [0.3, -0.7]],
        dtype=tf.float32,
        device="cpu",
    )
    _assert_gradcheck(lambda x, w: x @ w, [a, b], eps=1e-3, rtol=1e-2, atol=1e-3)


@pytest.mark.parametrize(
    "act_fn",
    [
        pytest.param(F.silu, id="silu"),
        pytest.param(F.gelu, id="gelu"),
        pytest.param(F.relu, id="relu"),
    ],
)
def test_gradcheck_activations(act_fn: Callable[[tf.Tensor], tf.Tensor]) -> None:
    # Keep entries away from 0 so ReLU has no kink at the sample points.
    x = tf.tensor([[-1.3, -0.4, 0.6], [0.9, -1.1, 1.4]], dtype=tf.float64, device="cpu")
    _assert_gradcheck(act_fn, [x])


def test_gradcheck_layer_norm_and_rms_norm() -> None:
    x = tf.tensor(
        [[0.8, -0.5, 1.2, -0.3], [-1.1, 0.4, 0.7, 0.2]],
        dtype=tf.float32,
        device="cpu",
    )
    w = tf.tensor([1.1, 0.8, -0.6, 1.3], dtype=tf.float32, device="cpu")
    b = tf.tensor([0.1, -0.2, 0.3, -0.1], dtype=tf.float32, device="cpu")

    _assert_gradcheck(
        lambda inp, weight, bias: F.layer_norm(inp, weight=weight, bias=bias, eps=1e-5),
        [x, w, b],
        eps=1e-3,
        rtol=2e-2,
        atol=2e-3,
    )
    _assert_gradcheck(
        lambda inp, weight: F.rms_norm(inp, weight=weight, eps=1e-5),
        [x, w],
        eps=1e-3,
        rtol=2e-2,
        atol=2e-3,
    )


def test_gradcheck_sum_and_mean() -> None:
    x = tf.tensor([[0.5, -1.2, 0.9], [1.4, 0.3, -0.7]], dtype=tf.float64, device="cpu")
    _assert_gradcheck(lambda t: t.sum(), [x])
    _assert_gradcheck(lambda t: t.sum(dim=-1), [x])
    _assert_gradcheck(lambda t: t.mean(), [x])
    _assert_gradcheck(lambda t: t.mean(dim=-1), [x])


def test_property_random_small_shapes_eager_vs_compile_cpu() -> None:
    """Random small-shape graphs produce equivalent results between eager and tf.compile on CPU."""
    rng = random.Random(2026)

    for trial in range(6):
        m = rng.randint(1, 7)
        k = rng.randint(2, 9)
        n = rng.randint(1, 6)

        x = tf.randn(m, k, dtype=tf.float32, device="cpu", seed=100 + trial)
        w = tf.randn(k, n, dtype=tf.float32, device="cpu", seed=200 + trial)
        bias = tf.randn(n, dtype=tf.float32, device="cpu", seed=300 + trial)
        gamma = tf.ones(n, dtype=tf.float32, device="cpu")

        def graph_fn(inp: tf.Tensor, weight: tf.Tensor, b_vec: tf.Tensor, g: tf.Tensor) -> tf.Tensor:
            h = (inp @ weight) + b_vec
            if trial % 3 == 0:
                act = F.silu(h)
            elif trial % 3 == 1:
                act = F.gelu(h)
            else:
                act = F.relu(h)
            normed = F.rms_norm(act, weight=g, eps=1e-5)
            return normed * 0.5 + normed.mean(dim=-1, keepdim=True)

        compiled_fn = tf.compile(graph_fn)
        eager_out = graph_fn(x, w, bias, gamma)
        comp_out = compiled_fn(x, w, bias, gamma)

        assert comp_out.shape == eager_out.shape
        assert comp_out.device == tf.Device("cpu")
        e_flat = _flatten(eager_out.tolist())
        c_flat = _flatten(comp_out.tolist())
        for ev, cv in zip(e_flat, c_flat):
            assert cv == pytest.approx(ev, rel=1e-4, abs=1e-4)
