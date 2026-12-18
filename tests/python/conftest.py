"""Pytest configuration for splitting heavy E2E/benchmark suites from fast defaults."""

from pathlib import Path

import pytest

_BENCH_FILES = frozenset({
    "test_diffusion_policy_bench.py",
    "test_resnet_bench.py",
    "test_vit_example.py",
})

_SLOW_FILES = frozenset({
    "test_compiled_train_step.py",
    "test_cv_pool_and_norm.py",
    "test_engram_and_external_ops.py",
    "test_engram_host_cpp.py",
    "test_llm_training_features.py",
    "test_moe_profile_hw.py",
    "test_peft_qlora.py",
    "test_sparse_gated_swa_attention.py",
})

_GPU_FILES = frozenset({
    "test_moe_profile_hw.py",
    "test_nn_and_compile.py",
    "test_phase1_phase2_features.py",
    "test_python_dx.py",
    "test_tensor_ops.py",
})


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        filename = Path(str(item.fspath)).name
        if filename in _BENCH_FILES:
            item.add_marker(pytest.mark.bench)
        elif filename in _SLOW_FILES:
            item.add_marker(pytest.mark.slow)
        if filename in _GPU_FILES:
            item.add_marker(pytest.mark.gpu)
