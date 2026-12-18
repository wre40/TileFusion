import importlib.util
import json
import sys
import types

import pytest
import tilefusion as tf
import tilefusion.nn as nn
import tilefusion.nn.functional as F


def test_tensor_repr_and_testing_helpers():
    # 0-D scalar, small tensor, large truncated tensor, CUDA + autograd metadata
    s = tf.tensor(3.5, dtype=tf.float32, device="cpu")
    assert "3.5" in repr(s)
    assert "device=" not in repr(s)  # CPU omits device like PyTorch

    small = tf.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=tf.float32, device="cpu")
    r_small = repr(small)
    assert "tensor([" in r_small and "1." in r_small and "4." in r_small

    empty_t = tf.empty((0, 4), dtype=tf.float16, device="cuda")
    assert "size=(0, 4)" in repr(empty_t) and "cuda:0" in repr(empty_t)

    big = tf.ones((64, 64), dtype=tf.float16, device="cuda")
    r_big = repr(big)
    assert "..." in r_big and "cuda:0" in r_big and "float16" in r_big

    leaf = tf.tensor([1.0, 2.0], dtype=tf.float32, device="cuda")
    leaf.requires_grad = True
    assert "requires_grad=True" in repr(leaf)
    out = (leaf * 2.0).sum()
    assert "grad_fn=<" in repr(out)

    # tf.isclose / tf.allclose / tf.testing.assert_close
    a = tf.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=tf.float32, device="cuda")
    b = tf.tensor([[1.0, 2.00001], [3.0, 4.0]], dtype=tf.float32, device="cuda")
    assert tf.allclose(a, b, rtol=1e-4, atol=1e-4)
    tf.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)

    bad = tf.tensor([[1.0, 2.0], [3.5, 4.0]], dtype=tf.float32, device="cuda")
    assert not tf.allclose(a, bad)
    with pytest.raises(AssertionError) as exc:
        tf.testing.assert_close(a, bad, rtol=1e-5, atol=1e-5)
    err_msg = str(exc.value)
    assert "1 / 4" in err_msg and "(1, 0)" in err_msg

    # equal_nan handling
    nan_t = tf.tensor([float("nan"), 1.0], dtype=tf.float32, device="cuda")
    assert not tf.allclose(nan_t, nan_t, equal_nan=False)
    assert tf.allclose(nan_t, nan_t, equal_nan=True)


def test_nn_module_repr_and_num_parameters():
    moe = nn.MoE(hidden_size=64, intermediate_size=128, num_experts=4, top_k=2, dtype=tf.float16)
    s = repr(moe)
    assert "MoE(" in s
    assert "hidden_size=64, intermediate_size=128, num_experts=4, top_k=2" in s
    assert "(gate): Linear(in_features=64, out_features=4, bias=False)" in s

    expected_params = 64 * 4 + 4 * 256 * 64 + 4 * 64 * 128
    assert moe.num_parameters() == expected_params
    moe.gate.weight.requires_grad = False
    assert moe.num_parameters(only_trainable=True) == expected_params - (64 * 4)

    seq = nn.Sequential(nn.Linear(32, 64), nn.RMSNorm(64), nn.Dropout(0.1))
    seq_s = repr(seq)
    assert "(0): Linear(" in seq_s and "(1): RMSNorm(64" in seq_s and "(2): Dropout(p=0.1" in seq_s


def test_cuda_profile_summary_chrome_trace_and_benchmark(tmp_path, capsys):
    a = tf.randn(64, 64, dtype=tf.float16, device="cuda", seed=11)
    b = tf.randn(64, 64, dtype=tf.float16, device="cuda", seed=12)

    with tf.cuda.profile(clear=True, print_summary=True, label="matmul-relu") as prof:
        _ = (a @ b).relu()

    captured = capsys.readouterr()
    assert "CUDA Profile [matmul-relu]" in captured.out
    assert "GPU%" in captured.out
    assert prof.last_profile is not None
    assert len(prof.profiles) >= 1

    trace_file = tmp_path / "trace.json"
    written = prof.export_chrome_trace(trace_file)
    assert trace_file.exists() and str(trace_file) == written
    payload = json.loads(trace_file.read_text(encoding="utf-8"))
    cats = {ev.get("cat") for ev in payload["traceEvents"] if ev.get("ph") == "X"}
    assert {"execution", "cuda_kernel", "cpu_launch"}.issubset(cats)

    bench = tf.cuda.benchmark(lambda x, y: (x @ y).relu(), a, b, warmup=2, iters=5)
    assert bench["iters"] == 5
    assert bench["wall_median_ms"] >= bench["wall_min_ms"] > 0.0
    assert bench["gpu_median_ms"] >= bench["gpu_min_ms"] > 0.0
    assert len(bench["top_kernels"]) >= 1
    assert "Benchmark(iters=5)" in bench["summary"]


def test_compile_explain_and_logging(monkeypatch, capsys):
    @tf.compile(dynamic="enabled")
    def fused_ffn(x, w1, w2):
        h = F.silu(x @ w1)
        return h @ w2

    x = tf.randn(16, 64, dtype=tf.float16, device="cuda", seed=31)
    w1 = tf.randn(64, 128, dtype=tf.float16, device="cuda", seed=32)
    w2 = tf.randn(128, 64, dtype=tf.float16, device="cuda", seed=33)

    monkeypatch.setenv("TILEFUSION_LOG_COMPILE", "1")
    expl = fused_ffn.explain(x, w1, w2, include_ir=True)
    captured = capsys.readouterr()
    assert "[tilefusion.compile]" in captured.err and "status=COMPILE" in captured.err

    text = str(expl)
    assert "TileFusion Compile Explanation" in text
    assert "Target Hardware:" in text
    assert "Fusion Plan" in text
    assert "Execution Profile" in text
    assert expl.num_kernels >= 1
    assert expl.profile is not None

    # Second call hits cache and logs status=HIT
    _ = fused_ffn(x, w1, w2)
    captured2 = capsys.readouterr()
    assert "status=HIT" in captured2.err

    # Symbolic Tensor.__repr__ inside @tf.compile trace
    seen_sym_repr = []

    @tf.compile(dynamic="enabled")
    def inspect_sym(t):
        seen_sym_repr.append(repr(t))
        return t + 1.0

    _ = inspect_sym(x)
    assert seen_sym_repr and "symbolic=True" in seen_sym_repr[0]


def test_numpy_interop_contract(monkeypatch):
    t_cuda = tf.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=tf.float32, device="cuda")
    t_bf16 = tf.tensor([1.0, 2.0], dtype=tf.bfloat16, device="cpu")

    has_real_numpy = importlib.util.find_spec("numpy") is not None
    if not has_real_numpy:
        # Lightweight PEP-3118 fake numpy module to test binding control flow cleanly without skipping.
        class _FakeDType:
            byteorder = "="

        class _FakeArray:
            def __init__(self, mv):
                self._mv = memoryview(mv)
                self.dtype = _FakeDType()

            def __buffer__(self, flags):
                return self._mv

            def tolist(self):
                return self._mv.tolist()

        fake_np = types.ModuleType("numpy")
        setattr(fake_np, "asarray", lambda obj: _FakeArray(obj))
        setattr(fake_np, "ascontiguousarray", lambda obj: obj)
        monkeypatch.setitem(sys.modules, "numpy", fake_np)

    # Error contracts match PyTorch safety rules
    with pytest.raises(RuntimeError, match="cuda"):
        _ = t_cuda.numpy()
    with pytest.raises(RuntimeError, match="bfloat16"):
        _ = t_bf16.numpy()

    arr_cpu = t_cuda.cpu().numpy()
    assert arr_cpu.tolist() == [[1.0, 2.0], [3.0, 4.0]]

    arr_forced = t_cuda.numpy(force=True)
    assert arr_forced.tolist() == [[1.0, 2.0], [3.0, 4.0]]

    arr_bf16 = t_bf16.numpy(force=True)
    assert arr_bf16.tolist() == [1.0, 2.0]

    reimported = tf.from_numpy(arr_cpu)
    assert reimported.is_cpu and reimported.dtype == tf.float32
    assert reimported.tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_dx_non_executing_explain_modulelist_weight_tying_and_helpers(tmp_path):
    # 1. explain(execute=False) / last_explanation() never re-runs backward or mutates .grad
    w = tf.randn(8, 8, dtype=tf.float32, device="cuda", seed=61, requires_grad=True)
    x = tf.randn(4, 8, dtype=tf.float32, device="cuda", seed=62)
    assert w.requires_grad

    @tf.compile(dynamic=False)
    def train_step(inp):
        loss = (inp @ w).sum()
        loss.backward()
        return loss.detach()

    _ = train_step(x)
    assert w.grad is not None
    grad_after_step1 = w.grad.clone()

    expl_no_exec = train_step.explain(execute=False, include_ir=False)
    assert expl_no_exec.num_kernels >= 1
    assert expl_no_exec.profile is None
    assert (w.grad - grad_after_step1).abs().max().item() == 0.0

    last_expl = train_step.last_explanation()
    assert last_expl is not None and last_expl.num_kernels == expl_no_exec.num_kernels
    assert (w.grad - grad_after_step1).abs().max().item() == 0.0

    # 2. nn.ModuleList + nn.Module.to() preserves weight tying
    class TiedNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(16, 8, device="cuda", dtype=tf.float32)
            self.layers = nn.ModuleList([nn.Linear(8, 8, bias=False, device="cuda", dtype=tf.float32) for _ in range(2)])
            self.head = nn.Linear(8, 16, bias=False, device="cuda", dtype=tf.float32)
            self.head.weight = self.emb.weight

    net = TiedNet()
    assert len(net.layers) == 2
    assert net.head.weight is net.emb.weight
    net.bfloat16()
    assert net.head.weight is net.emb.weight
    assert net.emb.weight.dtype == tf.bfloat16
    assert net.layers[0].weight.dtype == tf.bfloat16

    # 3. nn.MoE(..., return_router_logits=True)
    moe = nn.MoE(16, 32, num_experts=4, top_k=2, dtype=tf.float16, device="cuda")
    m_out, r_logits = moe(tf.randn(2, 4, 16, dtype=tf.float16, device="cuda", seed=63), return_router_logits=True)
    assert m_out.shape == (2, 4, 16) and r_logits.shape == (2, 4, 4)

    # 4. tf.logsumexp forward & backward parity
    lx = tf.tensor([[1.0, 2.0, 3.0], [-1.0, 0.5, 0.5]], dtype=tf.float32, device="cuda", requires_grad=True)
    lse = tf.logsumexp(lx, dim=-1, keepdim=False)
    lse.sum().backward()
    probs_ref = tf.nn.functional.softmax(lx.detach(), dim=-1)
    assert lx.grad is not None
    tf.testing.assert_close(lx.grad, probs_ref, rtol=1e-4, atol=1e-4)

    # 5. requires_grad on factories + tf.cuda memory queries + save/load_metadata
    z = tf.zeros((2, 3), dtype=tf.float32, device="cuda", requires_grad=True)
    o = tf.ones((2, 3), dtype=tf.float32, device="cuda", requires_grad=True)
    assert z.requires_grad and o.requires_grad

    free_b, total_b = tf.cuda.mem_get_info()
    assert 0 < free_b <= total_b
    assert tf.cuda.memory_allocated() > 0
    tf.cuda.reset_peak_memory_stats()
    assert tf.cuda.max_memory_allocated() >= tf.cuda.memory_allocated()

    ckpt = tmp_path / "meta_test.tfckpt"
    tf.save({"z": z.detach()}, ckpt, metadata={"step": "7", "arch": "tilemoe"})
    assert tf.load_metadata(ckpt) == {"step": "7", "arch": "tilemoe"}
    loaded = tf.load(ckpt, map_location="cuda")
    assert loaded["z"].shape == (2, 3)

    # 6. Optimizer.state_dict(clone=False) + Muon capturable with explicit adamw_lr
    import tilefusion.optim as optim

    w2 = tf.randn(16, 16, dtype=tf.bfloat16, device="cuda", seed=64, requires_grad=True)
    b1 = tf.ones(16, dtype=tf.bfloat16, device="cuda", requires_grad=True)
    opt_m = optim.Muon([w2, b1], lr=0.02, adamw_lr=0.002, ns_steps=3, capturable=True)
    assert opt_m._group_adamw_lr_tensors[0] is not None
    w2.grad = tf.ones_like(w2) * 0.1
    b1.grad = tf.ones_like(b1) * 0.1
    opt_m.step()
    sd_nocopy = opt_m.state_dict(clone=False)
    assert sd_nocopy["state"][0]["momentum_buffer"].data_ptr() == opt_m.state[w2]["momentum_buffer"].data_ptr()
