"""WS8 compile-phase timing, cache-hit, and determinism checks on CPU."""

from __future__ import annotations

import logging
import math
import statistics
import time
from typing import Any

import pytest
import tilefusion as tf
import tilefusion.nn as nn
import tilefusion.nn.functional as F

_LOGGER = logging.getLogger(__name__)


class _SmallCpuMLP(nn.Module):
    """Representative small CPU model for compile timing & determinism checks."""

    def __init__(self, dim: int = 16, hidden: int = 32) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden, bias=True, dtype=tf.float32, device="cpu")
        self.fc2 = nn.Linear(hidden, dim, bias=True, dtype=tf.float32, device="cpu")
        self.gamma = nn.Parameter(tf.ones(dim, dtype=tf.float32, device="cpu"))

    def forward(self, x: tf.Tensor) -> tf.Tensor:
        h = F.silu(self.fc1(x))
        out = self.fc2(h) + x
        return F.rms_norm(out, self.gamma, eps=1e-5)


def _measure_compile_breakdown(
    fn: Any,
    *args: Any,
    warm_iters: int = 5,
) -> tuple[tf.Tensor, dict[str, Any]]:
    """Run one cold call and `warm_iters` warm calls, recording timing & cache stats."""
    t0 = time.perf_counter()
    cold_out = fn(*args)
    cold_s = time.perf_counter() - t0

    compiles_after_cold = fn.compile_count()
    hits_after_cold = fn.cache_hit_count()

    warm_times_s: list[float] = []
    last_warm_out = cold_out
    for _ in range(warm_iters):
        tw0 = time.perf_counter()
        last_warm_out = fn(*args)
        warm_times_s.append(time.perf_counter() - tw0)

    compiles_after_warm = fn.compile_count()
    hits_after_warm = fn.cache_hit_count()

    te0 = time.perf_counter()
    explanation = fn.explain(*args, profile=False, execute=False)
    explain_s = time.perf_counter() - te0

    warm_median_s = statistics.median(warm_times_s)
    breakdown: dict[str, Any] = {
        "cold_compile_ms": cold_s * 1000.0,
        "warm_median_ms": warm_median_s * 1000.0,
        "warm_min_ms": min(warm_times_s) * 1000.0,
        "warm_max_ms": max(warm_times_s) * 1000.0,
        "explain_ms": explain_s * 1000.0,
        "cold_to_warm_ratio": (cold_s / warm_median_s) if warm_median_s > 0.0 else math.inf,
        "compiles_after_cold": compiles_after_cold,
        "compiles_after_warm": compiles_after_warm,
        "new_compiles_during_warm": compiles_after_warm - compiles_after_cold,
        "hits_after_cold": hits_after_cold,
        "hits_after_warm": hits_after_warm,
        "cache_size": fn.cache_size(),
        "num_kernels": explanation.num_kernels,
        "arena_bytes": explanation.arena_bytes,
        "naive_temp_bytes": explanation.naive_temp_bytes,
    }
    _LOGGER.info("WS8 compile breakdown: %s", breakdown)
    return last_warm_out, breakdown


def _assert_allclose_2d(got: tf.Tensor, expected: tf.Tensor, tol: float = 1e-5) -> None:
    assert got.shape == expected.shape
    g_rows = got.tolist()
    e_rows = expected.tolist()
    for g_row, e_row in zip(g_rows, e_rows):
        for g_val, e_val in zip(g_row, e_row):
            assert g_val == pytest.approx(e_val, rel=tol, abs=tol)


def test_cpu_compile_timing_cache_hits_and_breakdown() -> None:
    tf.manual_seed(2026)
    model = _SmallCpuMLP(dim=16, hidden=32)
    model.eval()
    compiled = tf.compile(model)
    x = tf.randn(4, 16, dtype=tf.float32, device="cpu", seed=77)

    warm_iters = 5
    out, breakdown = _measure_compile_breakdown(compiled, x, warm_iters=warm_iters)

    assert out.device == tf.Device("cpu")
    assert out.shape == (4, 16)

    # Cache hit & zero-recompilation invariants.
    assert breakdown["compiles_after_cold"] == 1
    assert breakdown["compiles_after_warm"] == 1
    assert breakdown["new_compiles_during_warm"] == 0
    assert breakdown["hits_after_cold"] == 0
    assert breakdown["hits_after_warm"] == warm_iters
    assert breakdown["cache_size"] == 1
    assert compiled.recompile_history() == []

    # Timing breakdown invariants.
    for key in ("cold_compile_ms", "warm_median_ms", "warm_min_ms", "warm_max_ms", "explain_ms"):
        val = float(breakdown[key])
        assert math.isfinite(val) and val >= 0.0
    assert breakdown["cold_compile_ms"] > 0.0
    assert breakdown["warm_median_ms"] < breakdown["cold_compile_ms"]
    assert breakdown["num_kernels"] >= 1
    assert breakdown["arena_bytes"] >= 0
    assert breakdown["naive_temp_bytes"] >= 0

    # Eager parity check.
    eager_out = model(x)
    _assert_allclose_2d(out, eager_out, tol=1e-4)


def test_cpu_compile_determinism_across_independent_compilations() -> None:
    # Two independent models initialized with identical seed & inputs must
    # produce identical IR dumps, kernel counts, and numerical outputs.
    dumps: list[tuple[int, int, int, str, str, str]] = []
    outputs: list[list[list[float]]] = []

    for _ in range(2):
        tf.manual_seed(1337)
        model = _SmallCpuMLP(dim=16, hidden=32)
        model.eval()
        compiled = tf.compile(model)
        x = tf.randn(4, 16, dtype=tf.float32, device="cpu", seed=99)

        out = compiled(x)
        assert compiled.compile_count() == 1
        assert compiled.cache_hit_count() == 0

        dump = compiled.last_ir_dump()
        assert dump is not None
        dumps.append((
            int(dump.num_kernels),
            int(dump.arena_bytes),
            int(dump.naive_temp_bytes),
            dump.fusion_plan,
            dump.graph,
            dump.compiled_program,
        ))
        outputs.append(out.tolist())

    assert dumps[0] == dumps[1]
    assert outputs[0] == outputs[1]


def test_cpu_dynamic_compile_zero_recompiles_and_timing_breakdown() -> None:
    @tf.compile(dynamic={"x": 0})
    def residual_ffn(x: tf.Tensor, w1: tf.Tensor, w2: tf.Tensor, gamma: tf.Tensor) -> tf.Tensor:
        h = F.silu(x @ w1)
        return F.rms_norm((h @ w2) + x, gamma, eps=1e-5)

    w1 = tf.randn(16, 32, dtype=tf.float32, device="cpu", seed=11)
    w2 = tf.randn(32, 16, dtype=tf.float32, device="cpu", seed=12)
    gamma = tf.ones(16, dtype=tf.float32, device="cpu")

    x_cold = tf.randn(4, 16, dtype=tf.float32, device="cpu", seed=21)
    t0 = time.perf_counter()
    y_cold = residual_ffn(x_cold, w1, w2, gamma)
    cold_ms = (time.perf_counter() - t0) * 1000.0
    assert y_cold.shape == (4, 16)
    assert residual_ffn.compile_count() == 1

    warm_latencies_ms: list[float] = []
    for batch in (8, 12, 16):
        x_warm = tf.randn(batch, 16, dtype=tf.float32, device="cpu", seed=20 + batch)
        tw0 = time.perf_counter()
        y_warm = residual_ffn(x_warm, w1, w2, gamma)
        warm_latencies_ms.append((time.perf_counter() - tw0) * 1000.0)
        assert y_warm.shape == (batch, 16)

    assert residual_ffn.compile_count() == 1
    assert residual_ffn.cache_hit_count() == 3
    assert residual_ffn.recompile_history() == []
    assert statistics.median(warm_latencies_ms) < cold_ms
