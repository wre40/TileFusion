from __future__ import annotations

import threading
from typing import Any

import pytest

import tilefusion as tf
import tilefusion.nn as nn


def _require_cuda() -> None:
    if not tf.cuda.is_available():
        pytest.skip("CUDA required for GPU defaults verification")


def test_default_device_context_manager_and_reset() -> None:
    orig = tf.get_default_device()
    try:
        tf.set_default_device("cpu")
        assert tf.get_default_device() == tf.Device("cpu")
        with tf.default_device("meta"):
            assert tf.get_default_device() == tf.Device("meta")
            assert tf.zeros((2, 2)).is_meta
            with tf.default_device("cpu"):
                assert tf.get_default_device() == tf.Device("cpu")
            assert tf.get_default_device() == tf.Device("meta")
        assert tf.get_default_device() == tf.Device("cpu")

        tf.set_default_device(None)
        expected_default = tf.Device("cuda", 0) if tf.cuda.is_available() else tf.Device("cpu")
        assert tf.get_default_device() == expected_default
    finally:
        tf.set_default_device(orig)


def test_default_dtype_api_contexts_threads_and_modules() -> None:
    orig_dev = tf.get_default_device()
    orig_dt = tf.get_default_dtype()
    try:
        tf.set_default_device("cpu")
        assert orig_dt == tf.float32

        tf.set_default_dtype(tf.bfloat16)
        assert tf.get_default_dtype() == tf.bfloat16
        assert tf.empty((2, 3)).dtype == tf.bfloat16
        assert tf.zeros((2, 3)).dtype == tf.bfloat16
        assert tf.ones((2, 3)).dtype == tf.bfloat16
        assert tf.full((2, 2), 1.5).dtype == tf.bfloat16
        assert tf.tensor([[1.0, 2.0]]).dtype == tf.bfloat16
        assert tf.tensor([], dtype=None).dtype == tf.bfloat16
        # Non-float scalar inference remains integer / bool
        assert tf.full((2, 2), 3).dtype == tf.int64
        assert tf.full((2, 2), True).dtype == tf.bool
        assert tf.tensor([[1, 2]]).dtype == tf.int64
        assert tf.tensor([[True, False]]).dtype == tf.bool

        # Modules pick up global default dtype when dtype=None
        lin = nn.Linear(4, 4)
        norm = nn.RMSNorm(4)
        attn = nn.Attention(16, 4, use_rope=False, cache_mode="none")
        assert lin.weight.dtype == tf.bfloat16
        assert norm.weight is not None and norm.weight.dtype == tf.bfloat16
        assert attn.q_proj.weight.dtype == tf.bfloat16

        # Nested context managers
        with tf.default_dtype("float16") as d_in:
            assert d_in == tf.float16
            assert tf.get_default_dtype() == tf.float16
            assert tf.zeros((2, 2)).dtype == tf.float16
            with tf.default_dtype(tf.float64):
                assert tf.get_default_dtype() == tf.float64
                assert tf.ones((2, 2)).dtype == tf.float64
            assert tf.get_default_dtype() == tf.float16

        assert tf.get_default_dtype() == tf.bfloat16

        # Global base propagates to newly spawned worker threads; `with default_dtype` stays thread-local
        seen: list[tuple[tf.DType, tf.DType]] = []

        def worker() -> None:
            before = tf.get_default_dtype()
            with tf.default_dtype("float16"):
                inside = tf.get_default_dtype()
            seen.append((before, inside))

        with tf.default_dtype("float32"):
            th = threading.Thread(target=worker)
            th.start()
            th.join()
            assert tf.get_default_dtype() == tf.float32

        assert seen == [(tf.bfloat16, tf.float16)]

        # Reject non-floating dtypes
        for bad_dt in (tf.int32, tf.bool, tf.float8_e4m3fn):
            with pytest.raises(ValueError):
                tf.set_default_dtype(bad_dt)
            with pytest.raises(ValueError):
                with tf.default_dtype(bad_dt):
                    pass

        tf.set_default_dtype(None)
        assert tf.get_default_dtype() == tf.float32
    finally:
        tf.set_default_dtype(orig_dt)
        tf.set_default_device(orig_dev)


def test_default_dtype_cuda_rand_and_randn() -> None:
    _require_cuda()
    orig_dev = tf.get_default_device()
    orig_dt = tf.get_default_dtype()
    try:
        tf.set_defaults(device="cuda", dtype="bf16")
        assert tf.rand((2, 4)).dtype == tf.bfloat16
        assert tf.randn((2, 4)).dtype == tf.bfloat16
    finally:
        tf.set_default_dtype(orig_dt)
        tf.set_default_device(orig_dev)


def test_default_precision_api_aliases_contexts_and_threads() -> None:
    orig = tf.get_default_precision()
    try:
        assert orig == "default"

        tf.set_default_precision("tf32")
        assert tf.get_default_precision() == "tf32"
        assert tf.get_float32_matmul_precision() == "tf32"

        tf.set_float32_matmul_precision("highest")
        assert tf.get_default_precision() == "ieee"
        tf.set_float32_matmul_precision("high")
        assert tf.get_default_precision() == "tf32"
        tf.set_float32_matmul_precision("medium")
        assert tf.get_default_precision() == "tf32"
        tf.set_default_precision("fp32")
        assert tf.get_default_precision() == "ieee"
        tf.set_default_precision("bf16x3")
        assert tf.get_default_precision() == "bf16x3"

        with tf.default_precision("ieee") as p1:
            assert p1 == "ieee"
            with tf.default_precision("tf32") as p2:
                assert p2 == "tf32"
                assert tf.get_default_precision() == "tf32"
            assert tf.get_default_precision() == "ieee"
        assert tf.get_default_precision() == "bf16x3"

        seen: list[tuple[str, str]] = []

        def worker() -> None:
            before = tf.get_default_precision()
            with tf.default_precision("ieee"):
                inside = tf.get_default_precision()
            seen.append((before, inside))

        with tf.default_precision("tf32"):
            th = threading.Thread(target=worker)
            th.start()
            th.join()
            assert tf.get_default_precision() == "tf32"

        assert seen == [("bf16x3", "ieee")]

        bad_prec: Any = "bad_prec"
        with pytest.raises(ValueError):
            tf.set_default_precision(bad_prec)

        tf.set_default_precision(None)
        assert tf.get_default_precision() == "default"
    finally:
        tf.set_default_precision(orig)


def test_compiled_precision_ir_emission_and_cache_guard() -> None:
    _require_cuda()
    orig_prec = tf.get_default_precision()
    orig_dt = tf.get_default_dtype()
    try:
        a = tf.randn((32, 64), dtype=tf.float32, device="cuda", seed=11)
        b = tf.randn((64, 32), dtype=tf.float32, device="cuda", seed=12)

        @tf.compile(dynamic=False)
        def mm_default(x: tf.Tensor, y: tf.Tensor) -> tf.Tensor:
            return tf.matmul(x, y)

        @tf.compile(dynamic=False)
        def mm_explicit_ieee(x: tf.Tensor, y: tf.Tensor) -> tf.Tensor:
            return tf.matmul(x, y, precision="ieee")

        tf.set_default_precision("ieee")
        _ = mm_default(a, b)
        assert mm_default.compile_count() == 1
        d_ieee = mm_default.last_ir_dump()
        assert d_ieee is not None and "inputPrecision = ieee" in d_ieee.compiled_program

        # Cache hit under same precision
        _ = mm_default(a, b)
        assert mm_default.compile_count() == 1

        # Switching default precision triggers recompile and updates TTIR precision
        tf.set_default_precision("tf32")
        _ = mm_default(a, b)
        assert mm_default.compile_count() == 2
        d_tf32 = mm_default.last_ir_dump()
        assert d_tf32 is not None and "inputPrecision = tf32" in d_tf32.compiled_program

        # bf16x3 triggers recompile and emits inputPrecision = bf16x3
        tf.set_default_precision("bf16x3")
        _ = mm_default(a, b)
        assert mm_default.compile_count() == 3
        d_bf16x3 = mm_default.last_ir_dump()
        assert d_bf16x3 is not None and "inputPrecision = bf16x3" in d_bf16x3.compiled_program

        # Explicit precision argument overrides global default precision
        _ = mm_explicit_ieee(a, b)
        d_override = mm_explicit_ieee.last_ir_dump()
        assert d_override is not None and "inputPrecision = ieee" in d_override.compiled_program

        # Default dtype also participates in compile cache guard
        @tf.compile(dynamic=False)
        def add_default_ones(inp: tf.Tensor) -> tf.Tensor:
            return inp + tf.ones((4, 4))

        x_f16 = tf.zeros((4, 4), dtype=tf.float16, device="cuda")
        tf.set_defaults(device="cuda", dtype=tf.float16)
        t_f16 = add_default_ones(x_f16)
        assert t_f16.dtype == tf.float16
        assert add_default_ones.compile_count() == 1

        tf.set_default_dtype(tf.float32)
        t_f32 = add_default_ones(x_f16)
        assert t_f32.dtype == tf.float32
        assert add_default_ones.compile_count() == 2
    finally:
        tf.set_default_dtype(orig_dt)
        tf.set_default_precision(orig_prec)


def test_eager_fp32_matmul_ieee_vs_tf32_accuracy() -> None:
    _require_cuda()
    orig_prec = tf.get_default_precision()
    try:
        # 1.0001 has fractional bits beyond TF32's 10-bit mantissa (~1e-4 difference per multiply).
        m, k, n = 16, 16, 16
        a_rows = [[1.0 + 1e-4 * ((i + j) % 7 + 1) for j in range(k)] for i in range(m)]
        b_rows = [[1.0 + 1e-4 * ((i * 3 + j) % 7 + 1) for j in range(n)] for i in range(k)]
        a = tf.tensor(a_rows, dtype=tf.float32, device="cuda")
        b = tf.tensor(b_rows, dtype=tf.float32, device="cuda")

        ref = [
            [sum(a_rows[i][p] * b_rows[p][j] for p in range(k)) for j in range(n)]
            for i in range(m)
        ]

        with tf.default_precision("ieee"):
            out_ieee = tf.matmul(a, b).tolist()

        with tf.default_precision("tf32"):
            out_tf32 = tf.matmul(a, b).tolist()

        max_err_ieee = max(
            abs(out_ieee[i][j] - ref[i][j]) for i in range(m) for j in range(n)
        )
        max_err_tf32 = max(
            abs(out_tf32[i][j] - ref[i][j]) for i in range(m) for j in range(n)
        )
        assert max_err_ieee < 1e-5
        assert max_err_tf32 > 1e-4
    finally:
        tf.set_default_precision(orig_prec)


def test_set_defaults_combined() -> None:
    orig_dev = tf.get_default_device()
    orig_dt = tf.get_default_dtype()
    orig_prec = tf.get_default_precision()
    try:
        tf.set_defaults(device="cpu", dtype="float16", precision="tf32")
        assert tf.get_default_device() == tf.Device("cpu")
        assert tf.get_default_dtype() == tf.float16
        assert tf.get_default_precision() == "tf32"
        assert tf.zeros((2, 2)).device == tf.Device("cpu")
        assert tf.zeros((2, 2)).dtype == tf.float16
    finally:
        tf.set_defaults(device=orig_dev, dtype=orig_dt, precision=orig_prec)
