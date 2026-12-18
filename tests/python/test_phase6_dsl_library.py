"""Phase 6 D3 tests: @tf.library.custom_op and ExecutionMode.captured_graph wiring."""

from __future__ import annotations

import pytest
import tilefusion as tf
from tilefusion import _tilefusion as _C


def test_library_custom_op_eager_and_compile_pure_python():
    op_name = "test_phase6::scale_shift"
    tf.library.unregister_custom_op(op_name)
    try:
        @tf.library.custom_op(op_name)
        def scale_shift(x: tf.Tensor, scale: float = 2.0) -> tf.Tensor:
            return x * scale + 1.0

        assert tf.library.get_custom_op(op_name) is scale_shift
        assert op_name in tf.library.list_custom_ops()

        if tf.cuda.is_available():
            x = tf.ones((8,), dtype=tf.f32, device="cuda")
            y_eager = scale_shift(x, 3.0)
            assert tf.allclose(y_eager, tf.full((8,), 4.0, dtype=tf.f32, device="cuda"))

            @tf.compile(dynamic=False)
            def run(t: tf.Tensor) -> tf.Tensor:
                return scale_shift(t, 3.0)

            y_comp = run(x)
            assert tf.allclose(y_comp, y_eager)
    finally:
        tf.library.unregister_custom_op(op_name)
        assert tf.library.get_custom_op(op_name) is None


def test_library_custom_op_with_register_fake_and_external_op():
    if not tf.cuda.is_available():
        pytest.skip("CUDA required for external custom_op execution")

    op_name = "test_phase6::ext_add_one"
    tf.library.unregister_custom_op(op_name)
    tf.unregister_external_op(op_name)
    try:
        @tf.library.custom_op(op_name, side_effecting=True)
        def ext_add_one(x: tf.Tensor) -> tf.Tensor:
            return x + 1.0

        @ext_add_one.register_fake
        def _(x: tf.Tensor) -> tuple[tuple[int, ...], tf.DType]:
            return (tuple(x.shape), x.dtype)

        def _ext_impl(ctx: tf.ExternalOpContext) -> None:
            # Verify ExternalOpContext receives the input and output views
            assert len(ctx.inputs) == 1
            assert len(ctx.outputs) == 1

        tf.register_external_op(op_name, _ext_impl)

        @tf.compile(dynamic=False)
        def run(x: tf.Tensor) -> tf.Tensor:
            return ext_add_one(x)

        x = tf.ones((16,), dtype=tf.f32, device="cuda")
        out = run(x)
        assert tuple(out.shape) == (16,)
        assert out.dtype == tf.f32
        dump = run.last_ir_dump()
        assert dump is not None
        assert "External Step" in dump.compiled_program
    finally:
        tf.library.unregister_custom_op(op_name)
        tf.unregister_external_op(op_name)


def test_execution_mode_captured_graph_wiring():
    assert _C.current_execution_mode() == tf.ExecutionMode.direct_launch
    opts = tf.CompileOptions()
    assert opts.execution_mode == tf.ExecutionMode.direct_launch
    opts.execution_mode = tf.ExecutionMode.captured_graph
    assert opts.execution_mode == tf.ExecutionMode.captured_graph

    assert not tf.cuda.is_capturing()
    if not tf.cuda.is_available():
        pytest.skip("CUDA required for CUDAGraph capture test")

    g = tf.cuda.CUDAGraph()
    s = tf.cuda.capture_stream()
    x = tf.ones((64,), dtype=tf.f32, device="cuda")
    y_holder: list[tf.Tensor] = []

    @tf.compile(dynamic=False)
    def add_two(t: tf.Tensor) -> tf.Tensor:
        return t + 2.0

    # Warmup / capture inside CUDAGraph context
    with tf.cuda.graph(g, stream=s):
        assert tf.cuda.is_capturing()
        assert _C.current_execution_mode() == tf.ExecutionMode.captured_graph
        with tf.cuda.stream(s):
            y_holder.append(add_two(x))

    assert not tf.cuda.is_capturing()
    assert _C.current_execution_mode() == tf.ExecutionMode.direct_launch
    g.replay(s)
    s.synchronize()
    assert tf.allclose(y_holder[0], tf.full((64,), 3.0, dtype=tf.f32, device="cuda"))
