"""Thread-safety tests for concurrent read-only Tensor access and thread-local defaults."""

from __future__ import annotations

import concurrent.futures
import threading

import pytest
import tilefusion as tf


def test_concurrent_readonly_tensor_access() -> None:
    """Multiple threads can concurrently read and compute on shared CPU tensors."""
    x = tf.tensor(
        [[1.0, 2.0, 3.0, 4.0], [-1.5, 0.5, 2.5, -0.5], [0.25, 1.25, -2.0, 3.0]],
        dtype=tf.float32,
        device="cpu",
    )
    w = tf.tensor(
        [[1.0, -1.0], [0.5, 0.5], [-0.25, 1.0], [2.0, 0.0]],
        dtype=tf.float32,
        device="cpu",
    )

    expected_list = x.tolist()
    expected_row0_elem0 = float(x[0][0].item())
    expected_w_list = w.tolist()

    num_threads = 8
    iters_per_thread = 50

    def worker(tid: int) -> None:
        for _ in range(iters_per_thread):
            assert x.shape == (3, 4)
            assert x.dtype == tf.float32
            assert x.device == tf.Device("cpu")
            assert x.numel() == 12
            assert not x.requires_grad
            assert x.tolist() == expected_list
            assert w.tolist() == expected_w_list
            assert float(x[0][0].item()) == pytest.approx(expected_row0_elem0, rel=1e-6, abs=1e-6)
            sliced = x[tid % 3]
            assert sliced.shape == (4,)
            assert sliced.tolist() == expected_list[tid % 3]

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as pool:
        futures = [pool.submit(worker, tid) for tid in range(num_threads)]
        for fut in futures:
            fut.result()


def test_thread_local_default_device_isolation() -> None:
    """`tf.device` context managers remain isolated across concurrent threads."""
    orig_dev = tf.get_default_device()
    try:
        tf.set_default_device("cpu")
        num_threads = 6
        barrier = threading.Barrier(num_threads)

        def worker(tid: int) -> tuple[tf.Device, tf.Device, tf.Device]:
            worker_base = tf.get_default_device()
            target = "meta" if tid % 2 == 0 else "cpu"
            expected = tf.Device(target)
            with tf.device(target):
                barrier.wait(timeout=5.0)
                dev_before = tf.get_default_device()
                t = tf.zeros((2, 2))
                barrier.wait(timeout=5.0)
                dev_after = tf.get_default_device()
                assert t.device == expected
            assert tf.get_default_device() == worker_base
            return dev_before, t.device, dev_after

        with tf.device("cpu"):
            with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as pool:
                results = list(pool.map(worker, range(num_threads)))

            assert tf.get_default_device() == tf.Device("cpu")

        for tid, (dev_before, t_dev, dev_after) in enumerate(results):
            expected = tf.Device("meta" if tid % 2 == 0 else "cpu")
            assert dev_before == expected
            assert t_dev == expected
            assert dev_after == expected
    finally:
        tf.set_default_device(orig_dev)


def test_thread_local_default_dtype_isolation() -> None:
    """`tf.default_dtype` and scoped `tf.set_default_dtype` stay isolated per thread."""
    orig_dev = tf.get_default_device()
    orig_dt = tf.get_default_dtype()
    try:
        tf.set_default_device("cpu")
        tf.set_default_dtype(tf.float32)

        dtypes = [tf.float32, tf.float16, tf.bfloat16, tf.float64]
        num_threads = len(dtypes) * 2
        barrier = threading.Barrier(num_threads)

        def worker(tid: int) -> tuple[tf.DType, tf.DType, tf.DType]:
            dt = dtypes[tid % len(dtypes)]
            alt_dt = dtypes[(tid + 1) % len(dtypes)]
            with tf.default_dtype(dt):
                barrier.wait(timeout=5.0)
                seen_enter = tf.get_default_dtype()
                t1 = tf.zeros((2, 2))
                # Mutating via set_default_dtype inside an active scope only affects this thread's scope.
                tf.set_default_dtype(alt_dt)
                barrier.wait(timeout=5.0)
                seen_after_set = tf.get_default_dtype()
                t2 = tf.ones((2, 2))
                assert t1.dtype == dt
                assert t2.dtype == alt_dt
            assert tf.get_default_dtype() == tf.float32
            return seen_enter, t1.dtype, seen_after_set

        with tf.default_dtype(tf.float64):
            with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as pool:
                results = list(pool.map(worker, range(num_threads)))
            assert tf.get_default_dtype() == tf.float64

        assert tf.get_default_dtype() == tf.float32
        for tid, (seen_enter, t1_dt, seen_after_set) in enumerate(results):
            dt = dtypes[tid % len(dtypes)]
            alt_dt = dtypes[(tid + 1) % len(dtypes)]
            assert seen_enter == dt
            assert t1_dt == dt
            assert seen_after_set == alt_dt
    finally:
        tf.set_default_dtype(orig_dt)
        tf.set_default_device(orig_dev)
