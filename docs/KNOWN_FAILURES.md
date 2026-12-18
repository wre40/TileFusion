# Known Failures (M0 Quarantine / D9 -> R1 RESOLVED)

> **Status: RESOLVED (2026-12-15, R1 / WS10)**  
> All 10 failures below were fixed in R1, their `xfail` quarantine entries were removed from `tests/python/conftest.py`, and the full correctness suite (`pytest tests/python -m "not bench"`) passes with **271 passed, 0 failed, 0 xfailed**. Root-cause summaries are recorded in `docs/REFACTOR_PLAN.md` §14 (R1 / WS10).

## Environment

- **OS**: Windows x64
- **GPU**: NVIDIA GeForce RTX 4060 Laptop GPU (8 GB)
- **Python**: 3.15.2 free-threading (`3.15t`)
- **Compiler**: `xclang` (via `pixi`)

## Reproducing

Run all 10 quarantined tests directly:

```powershell
$env:PYTHONPATH='python'; .\.venv\Scripts\pytest.exe `
  "tests/python/test_compiled_train_step.py::test_compiled_in_graph_grad_accumulation[False]" `
  "tests/python/test_compiled_train_step.py::test_compiled_in_graph_grad_accumulation[True]" `
  "tests/python/test_compiled_train_step.py::test_compiled_bucket_single_kernel_reduction_and_parity" `
  "tests/python/test_cv_pool_and_norm.py::test_pool1d_wrappers_and_cnn_nchw_promotion" `
  "tests/python/test_moe_profile_hw.py::test_nn_moe_training_step_with_optimizer" `
  "tests/python/test_moe_profile_hw.py::test_nn_moe_3d_muon_and_cuda_graph_and_dual_dynamic" `
  "tests/python/test_peft_qlora.py::test_qlora_fused_forward_and_backward_dx_one_kernel[nf4_lut]" `
  "tests/python/test_peft_qlora.py::test_qlora_fused_forward_and_backward_dx_one_kernel[int4_sym]" `
  "tests/python/test_peft_qlora.py::test_qlora_fused_forward_and_backward_dx_one_kernel[uint4_affine]" `
  "tests/python/test_peft_qlora.py::test_set_adapter_scale_zero_recompile_and_api" `
  -m "" --tb=short -q
```

## Registered Failures

### 1. `tests/python/test_compiled_train_step.py::test_compiled_in_graph_grad_accumulation[False]`
- **Category**: Compiler / fusion error
- **Observed Error**:
  `RuntimeError: tilefusion::compile failed: internal fusion error: missing producer step for external value`
- **Repro**:
  ```powershell
  $env:PYTHONPATH='python'; .\.venv\Scripts\pytest.exe "tests/python/test_compiled_train_step.py::test_compiled_in_graph_grad_accumulation[False]" -m "" --tb=short
  ```

### 2. `tests/python/test_compiled_train_step.py::test_compiled_in_graph_grad_accumulation[True]`
- **Category**: Compiler / fusion error
- **Observed Error**:
  `RuntimeError: tilefusion::compile failed: internal fusion error: missing producer step for external value`
- **Repro**:
  ```powershell
  $env:PYTHONPATH='python'; .\.venv\Scripts\pytest.exe "tests/python/test_compiled_train_step.py::test_compiled_in_graph_grad_accumulation[True]" -m "" --tb=short
  ```

### 3. `tests/python/test_compiled_train_step.py::test_compiled_bucket_single_kernel_reduction_and_parity`
- **Category**: Fusion kernel-count assertion
- **Observed Error**:
  `AssertionError: assert 31 <= (35 - (12 - 1))` (expected fused bucket reduction to reduce kernel count by at least `n_params - 1 = 11`, got `31` vs unfused `35`)
- **Repro**:
  ```powershell
  $env:PYTHONPATH='python'; .\.venv\Scripts\pytest.exe "tests/python/test_compiled_train_step.py::test_compiled_bucket_single_kernel_reduction_and_parity" -m "" --tb=short
  ```

### 4. `tests/python/test_cv_pool_and_norm.py::test_pool1d_wrappers_and_cnn_nchw_promotion`
- **Category**: Layout promotion assertion
- **Observed Error**:
  `AssertionError: assert False` (`conv2d` / `group_norm` / `max_pool2d` / `adaptive_avg_pool2d` remained `{layout=nchw}` instead of being promoted to `{layout=nhwc}` in `expl.graph_ir`)
- **Repro**:
  ```powershell
  $env:PYTHONPATH='python'; .\.venv\Scripts\pytest.exe "tests/python/test_cv_pool_and_norm.py::test_pool1d_wrappers_and_cnn_nchw_promotion" -m "" --tb=short
  ```

### 5. `tests/python/test_moe_profile_hw.py::test_nn_moe_training_step_with_optimizer`
- **Category**: Compiler / fusion error
- **Observed Error**:
  `RuntimeError: tilefusion::compile failed: internal fusion error: cyclic dependency detected between execution steps`
- **Repro**:
  ```powershell
  $env:PYTHONPATH='python'; .\.venv\Scripts\pytest.exe "tests/python/test_moe_profile_hw.py::test_nn_moe_training_step_with_optimizer" -m "" --tb=short
  ```

### 6. `tests/python/test_moe_profile_hw.py::test_nn_moe_3d_muon_and_cuda_graph_and_dual_dynamic`
- **Category**: Compiler / fusion error
- **Observed Error**:
  `RuntimeError: tilefusion::compile failed: internal fusion error: cyclic dependency detected between execution steps`
- **Repro**:
  ```powershell
  $env:PYTHONPATH='python'; .\.venv\Scripts\pytest.exe "tests/python/test_moe_profile_hw.py::test_nn_moe_3d_muon_and_cuda_graph_and_dual_dynamic" -m "" --tb=short
  ```

### 7. `tests/python/test_peft_qlora.py::test_qlora_fused_forward_and_backward_dx_one_kernel[nf4_lut]`
- **Category**: Fusion kernel-count assertion
- **Observed Error**:
  `AssertionError: expected 1 fwd kernel for nf4_lut, got 23`
- **Repro**:
  ```powershell
  $env:PYTHONPATH='python'; .\.venv\Scripts\pytest.exe "tests/python/test_peft_qlora.py::test_qlora_fused_forward_and_backward_dx_one_kernel[nf4_lut]" -m "" --tb=short
  ```

### 8. `tests/python/test_peft_qlora.py::test_qlora_fused_forward_and_backward_dx_one_kernel[int4_sym]`
- **Category**: Fusion kernel-count assertion
- **Observed Error**:
  `AssertionError: expected 1 fwd kernel for int4_sym, got 2`
- **Repro**:
  ```powershell
  $env:PYTHONPATH='python'; .\.venv\Scripts\pytest.exe "tests/python/test_peft_qlora.py::test_qlora_fused_forward_and_backward_dx_one_kernel[int4_sym]" -m "" --tb=short
  ```

### 9. `tests/python/test_peft_qlora.py::test_qlora_fused_forward_and_backward_dx_one_kernel[uint4_affine]`
- **Category**: Fusion kernel-count assertion
- **Observed Error**:
  `AssertionError: expected 1 fwd kernel for uint4_affine, got 2`
- **Repro**:
  ```powershell
  $env:PYTHONPATH='python'; .\.venv\Scripts\pytest.exe "tests/python/test_peft_qlora.py::test_qlora_fused_forward_and_backward_dx_one_kernel[uint4_affine]" -m "" --tb=short
  ```

### 10. `tests/python/test_peft_qlora.py::test_set_adapter_scale_zero_recompile_and_api`
- **Category**: Compiler / fusion error
- **Observed Error**:
  `RuntimeError: tilefusion::compile failed: horizontal_contraction B operand does not trace to a cluster live_in`
- **Repro**:
  ```powershell
  $env:PYTHONPATH='python'; .\.venv\Scripts\pytest.exe "tests/python/test_peft_qlora.py::test_set_adapter_scale_zero_recompile_and_api" -m "" --tb=short
  ```
