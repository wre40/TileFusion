import array
import math
import pytest
import tilefusion as tf


def assert_close_list(got, ref, atol=1e-4):
    if isinstance(ref, list):
        assert isinstance(got, list) and len(got) == len(ref)
        for g, r in zip(got, ref):
            assert_close_list(g, r, atol=atol)
    else:
        assert abs(float(got) - float(ref)) <= atol, f"got={got}, ref={ref}, atol={atol}"


def test_factories_dtypes_and_buffer_protocol():
    dev = tf.device("cuda", 0)
    assert dev.type == "cuda" and dev.index == 0
    assert tf.device("cpu").type == "cpu"

    t = tf.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=tf.float32, device="cuda")
    assert t.shape == (2, 3)
    assert t.dtype == tf.float32
    assert t.is_cuda and not t.is_cpu
    assert t.numel() == 6
    assert_close_list(t.tolist(), [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    # PEP 3118 zero-dep buffer protocol import & CPU memoryview export
    raw = array.array("f", [1.5, -2.5, 3.5, 4.5])
    t_buf = tf.tensor(memoryview(raw), dtype=tf.float32, device="cpu").reshape(2, 2)
    assert t_buf.is_cpu
    mv = t_buf.memoryview()
    assert mv.shape == (2, 2)
    assert abs(mv[1, 0] - 3.5) < 1e-6

    z = tf.zeros(2, 3, dtype=tf.float16, device="cuda")
    o = tf.ones((2, 3), dtype=tf.float16, device="cuda")
    f = tf.full((2, 3), 2.5, dtype=tf.float16, device="cuda")
    assert z.dtype == tf.half
    assert_close_list(((o + z) * f).tolist(), [[2.5, 2.5, 2.5], [2.5, 2.5, 2.5]], atol=1e-2)

    ar = tf.arange(0, 6, 1, dtype=tf.int32, device="cuda")
    assert ar.tolist() == [0, 1, 2, 3, 4, 5]


def test_arithmetic_broadcast_promotion_and_getitem():
    a = tf.tensor([[1.0, 2.0, 3.0, 4.0], [-1.0, -2.0, 0.5, 2.0]], dtype=tf.float16, device="cuda")
    b = tf.tensor([0.5, -0.5, 1.0, -1.0], dtype=tf.float32, device="cuda")

    c = a + b
    assert c.dtype == tf.float32
    assert c.shape == (2, 4)
    assert_close_list(c.tolist(), [[1.5, 1.5, 4.0, 3.0], [-0.5, -2.5, 1.5, 1.0]], atol=1e-3)

    # Scalar ops & comparisons + where
    pos = tf.where(a > 0.0, a, 0.0)
    assert_close_list(pos.tolist(), [[1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 0.5, 2.0]], atol=1e-3)

    # Python __getitem__: slice, int index, None, Ellipsis
    sub = c[1, 1:3]
    assert sub.shape == (2,)
    assert_close_list(sub.tolist(), [-2.5, 1.5], atol=1e-3)

    exp_none = c[..., None, :]
    assert exp_none.shape == (2, 1, 4)

    # Reductions & .item()
    assert abs(c.sum().item() - 9.5) < 1e-3
    assert abs(c.mean().item() - (9.5 / 8.0)) < 1e-3
    assert c.argmax(dim=-1).tolist() == [2, 2]
    assert bool((tf.ones(3, dtype=tf.bool, device="cuda")).all().item()) is True


def test_pending_views_and_eager_cache():
    x = tf.randn(16, 32, dtype=tf.float16, device="cuda", seed=11)
    xt = x.T
    assert not xt.is_contiguous()
    assert xt.data_ptr() == x.data_ptr()
    assert xt.shape == (32, 16)

    with pytest.raises(RuntimeError):
        _ = xt.view(512)

    xr = xt.reshape(8, 64)
    assert xr.is_contiguous() and xr.shape == (8, 64)

    # Eager symbolic bucketing cache test
    a1 = tf.ones(3, 17, dtype=tf.float32, device="cuda")
    b1 = tf.ones(3, 17, dtype=tf.float32, device="cuda")
    a2 = tf.ones(5, 29, dtype=tf.float32, device="cuda")
    b2 = tf.ones(5, 29, dtype=tf.float32, device="cuda")
    tf.clear_eager_cache()

    _ = a1 + b1
    st1 = tf.eager_cache_stats()
    assert st1["misses"] == 1 and st1["hits"] == 0

    c2 = a2 + b2
    st2 = tf.eager_cache_stats()
    assert st2["misses"] == 1 and st2["hits"] == 1
    assert abs(c2.mean().item() - 2.0) < 1e-5

    m1 = a1 * 1.5
    m2 = a2 * 3.25
    st3 = tf.eager_cache_stats()
    # c2.mean() above also runs one Eager reduction micro-graph, so misses == 3 (binary, mean, binary_scalar).
    assert st3["misses"] == 3 and st3["hits"] == 2
    assert abs(m1.mean().item() - 1.5) < 1e-5
    assert abs(m2.mean().item() - 3.25) < 1e-5


def test_dlpack_zero_copy_cpu_and_cuda():
    # CPU DLPack round-trip (must share data_ptr)
    cpu_t = tf.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=tf.float32, device="cpu")
    assert cpu_t.__dlpack_device__() == (1, 0)
    cap_cpu = cpu_t.__dlpack__()
    cpu_rt = tf.from_dlpack(cap_cpu)
    assert cpu_rt.is_cpu and cpu_rt.shape == (2, 3) and cpu_rt.dtype == tf.float32
    assert cpu_rt.data_ptr() == cpu_t.data_ptr()
    assert_close_list(cpu_rt.tolist(), cpu_t.tolist())

    # CUDA DLPack round-trip via object implementing __dlpack__
    gpu_t = tf.randn(4, 8, dtype=tf.bfloat16, device="cuda", seed=42)
    assert gpu_t.__dlpack_device__() == (2, 0)
    gpu_rt = tf.from_dlpack(gpu_t)
    assert gpu_rt.is_cuda and gpu_rt.shape == (4, 8) and gpu_rt.dtype == tf.bfloat16
    assert gpu_rt.data_ptr() == gpu_t.data_ptr()
    assert_close_list((gpu_rt - gpu_t).abs().max().tolist(), 0.0, atol=1e-6)


def test_stubs_and_py_typed():
    import ast
    from pathlib import Path

    pkg_dir = Path(tf.__file__).resolve().parent
    pyi_path = pkg_dir / "_tilefusion.pyi"
    typed_marker = pkg_dir / "py.typed"
    assert pyi_path.is_file(), f"missing stub file: {pyi_path}"
    assert typed_marker.is_file(), f"missing PEP 561 marker: {typed_marker}"

    src = pyi_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert len(tree.body) > 10
    for expected in (
        "class Tensor:",
        "class CompiledFunction:",
        "def linear(",
        "def scaled_dot_product_attention(",
    ):
        assert expected in src, f"missing expected stub declaration: {expected}"
