from concurrent.futures import ThreadPoolExecutor
import math
import sys
import sysconfig
import pytest
import tilefusion as tf
import tilefusion.nn as nn
import tilefusion.nn.functional as F


def max_abs_diff(a: tf.Tensor, b: tf.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def test_nn_modules_and_functional():
    x = tf.randn(2, 16, 64, dtype=tf.bfloat16, device="cuda", seed=7)
    lin = nn.Linear(64, 128, dtype=tf.bfloat16, device="cuda")
    norm = nn.RMSNorm(128, eps=1e-6, dtype=tf.bfloat16, device="cuda")
    ln = nn.LayerNorm(128, eps=1e-5, dtype=tf.bfloat16, device="cuda")

    y = ln(norm(F.gelu(lin(x))))
    assert y.shape == (2, 16, 128) and y.dtype == tf.bfloat16

    emb = nn.Embedding(32, 64, dtype=tf.float32, device="cuda")
    idx = tf.tensor([[1, 5, 2], [0, 3, 7]], dtype=tf.int32, device="cuda")
    e = emb(idx)
    assert e.shape == (2, 3, 64)

    # Attention & CrossEntropy
    q = tf.randn(2, 16, 4, 32, dtype=tf.float16, device="cuda", seed=8)
    k = tf.randn(2, 16, 2, 32, dtype=tf.float16, device="cuda", seed=9)
    v = tf.randn(2, 16, 2, 32, dtype=tf.float16, device="cuda", seed=10)
    out, lse = F.scaled_dot_product_attention(q, k, v, is_causal=True, return_lse=True, layout="bshd")
    assert out.shape == (2, 16, 4, 32) and lse.shape == (2, 4, 16)

    logits = tf.randn(8, 16, dtype=tf.float32, device="cuda", seed=11)
    targets = tf.arange(0, 8, dtype=tf.int32, device="cuda")
    loss = F.cross_entropy(logits, targets)
    assert loss.shape == ()
    vals, idxs = F.topk(logits, 3, dim=-1)
    assert vals.shape == (8, 3) and idxs.shape == (8, 3)


def test_compile_modes_guards_and_fallback():
    # 1. dynamic="auto" static->dynamic promotion + zero-recompile copy_
    w = tf.randn(16, 16, dtype=tf.float16, device="cuda", seed=20)
    b = tf.randn(16, dtype=tf.float16, device="cuda", seed=21)

    @tf.compile(dynamic="auto")
    def mlp(x):
        return F.gelu(F.linear(x, w, b))

    x1 = tf.randn(1, 16, dtype=tf.float16, device="cuda", seed=22)
    y1 = mlp(x1)
    assert mlp.stats()["compile_count"] == 1
    _ = mlp(x1)
    assert mlp.stats()["cache_hit_count"] == 1

    x2 = tf.randn(4, 16, dtype=tf.float16, device="cuda", seed=23)
    _ = mlp(x2)
    assert mlp.stats()["compile_count"] == 2

    x3 = tf.randn(6, 16, dtype=tf.float16, device="cuda", seed=24)
    y3 = mlp(x3)
    assert mlp.stats()["compile_count"] == 2 and mlp.stats()["cache_hit_count"] == 2
    assert max_abs_diff(y3, F.gelu(F.linear(x3, w, b))) < 2e-2

    w_new = tf.randn(16, 16, dtype=tf.float16, device="cuda", seed=25)
    w.copy_(w_new)
    y4 = mlp(x3)
    assert mlp.stats()["compile_count"] == 2 and mlp.stats()["cache_hit_count"] == 3
    assert max_abs_diff(y4, F.gelu(F.linear(x3, w, b))) < 2e-2

    # 2. Multi-symbol reshape auto-retry
    @tf.compile(dynamic="enabled")
    def flatten_gelu(x):
        B, S, H = x.shape
        return F.gelu(x.reshape(B * S, H))

    rx = tf.randn(2, 8, 16, dtype=tf.float32, device="cuda", seed=26)
    ry = flatten_gelu(rx)
    assert ry.shape == (16, 16)
    assert max_abs_diff(ry, F.gelu(rx.reshape(16, 16))) < 1e-4

    # 3. fullgraph=True raises TraceError on .item(), fullgraph=False falls back cleanly
    @tf.compile(dynamic="enabled", fullgraph=True)
    def bad_strict(x):
        if x.sum().item() > 0:
            return x + 1.0
        return x - 1.0

    with pytest.raises(tf.TraceError):
        _ = bad_strict(tf.ones(4, dtype=tf.float32, device="cuda"))

    @tf.compile(dynamic="enabled", fullgraph=False)
    def ok_fallback(x):
        if x.sum().item() > 0:
            return x + 1.0
        return x - 1.0

    res = ok_fallback(tf.ones(4, dtype=tf.float32, device="cuda"))
    assert max_abs_diff(res, tf.full((4,), 2.0, dtype=tf.float32, device="cuda")) < 1e-5


class LlamaBlock(nn.Module):
    def __init__(self, hidden_size=2048, ffn_size=5632, n_heads=32, n_kv_heads=8, max_seq=256):
        super().__init__()
        self.hidden_size = hidden_size
        self.ffn_size = ffn_size
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = hidden_size // n_heads
        qkv_out = (n_heads + 2 * n_kv_heads) * self.head_dim

        self.norm1 = nn.RMSNorm(hidden_size, eps=1e-6, dtype=tf.bfloat16, device="cuda")
        self.qkv_proj = nn.Linear(hidden_size, qkv_out, bias=False, dtype=tf.bfloat16, device="cuda")
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False, dtype=tf.bfloat16, device="cuda")
        self.norm2 = nn.RMSNorm(hidden_size, eps=1e-6, dtype=tf.bfloat16, device="cuda")
        self.gate_up_proj = nn.Linear(hidden_size, 2 * ffn_size, bias=False, dtype=tf.bfloat16, device="cuda")
        self.down_proj = nn.Linear(ffn_size, hidden_size, bias=False, dtype=tf.bfloat16, device="cuda")

        # Build RoPE frequency tables on CPU and transfer to CUDA
        half_d = self.head_dim // 2
        cos_data = []
        sin_data = []
        for s in range(max_seq):
            cos_row = []
            sin_row = []
            for d in range(half_d):
                freq = float(s) / (10000.0 ** (2.0 * d / self.head_dim))
                cos_row.append(math.cos(freq))
                sin_row.append(math.sin(freq))
            cos_data.append(cos_row)
            sin_data.append(sin_row)
        self.register_buffer("cos", tf.tensor(cos_data, dtype=tf.float32, device="cuda"))
        self.register_buffer("sin", tf.tensor(sin_data, dtype=tf.float32, device="cuda"))

    def forward_eager(self, x: tf.Tensor) -> tf.Tensor:
        B, S, _ = x.shape
        D = self.head_dim
        h1 = self.norm1(x)
        qkv = self.qkv_proj(h1)
        q, k, v = qkv.split(
            (self.n_heads * D, self.n_kv_heads * D, self.n_kv_heads * D), dim=2
        )
        q4 = F.rope(q.reshape(B, S, self.n_heads, D), self.cos, self.sin, layout="bshd")
        k4 = F.rope(k.reshape(B, S, self.n_kv_heads, D), self.cos, self.sin, layout="bshd")
        v4 = v.reshape(B, S, self.n_kv_heads, D)
        attn_out = F.scaled_dot_product_attention(q4, k4, v4, layout="bshd", is_causal=True)
        resid1 = x + self.o_proj(attn_out.reshape(B, S, self.hidden_size))
        h2 = self.norm2(resid1)
        gate, up = self.gate_up_proj(h2).split((self.ffn_size, self.ffn_size), dim=2)
        return resid1 + self.down_proj(F.swiglu(gate, up))

    @tf.compile(
        dynamic="enabled",
        dynamic_dims=[
            tf.DynamicDimSpec(0, 0, tf.DimSpec("B", 1, 8, 1)),
            tf.DynamicDimSpec(0, 1, tf.DimSpec("S", 1, 512, 16)),
        ],
    )
    def forward(self, x: tf.Tensor) -> tf.Tensor:
        return self.forward_eager(x)


def test_llama_1b_block_compiled_vs_eager():
    block = LlamaBlock()
    x1 = tf.randn(2, 128, 2048, dtype=tf.bfloat16, device="cuda", seed=101, std=0.5)

    eager_ref = block.forward_eager(x1)
    comp_out = block(x1)
    assert max_abs_diff(comp_out, eager_ref) < 6e-2

    dump = LlamaBlock.forward.last_ir_dump()
    assert dump is not None
    assert dump.num_kernels == 9
    assert dump.arena_bytes < dump.naive_temp_bytes

    # Dynamic shape cache hit with (B=1, S=64)
    x2 = tf.randn(1, 64, 2048, dtype=tf.bfloat16, device="cuda", seed=102, std=0.5)
    eager_ref2 = block.forward_eager(x2)
    comp_out2 = block(x2)
    assert LlamaBlock.forward.stats()["compile_count"] == 1
    assert LlamaBlock.forward.stats()["cache_hit_count"] == 1
    assert max_abs_diff(comp_out2, eager_ref2) < 6e-2


def test_python315t_free_threading_concurrent_execution():
    if sysconfig.get_config_var("Py_GIL_DISABLED") == 1 and hasattr(sys, "_is_gil_enabled"):
        assert not sys._is_gil_enabled()

    @tf.compile(dynamic="enabled")
    def fused_act(x, y):
        return F.silu(x) * y + 1.0

    inputs = [
        (
            tf.randn(4, 64, dtype=tf.float32, device="cuda", seed=200 + i),
            tf.randn(4, 64, dtype=tf.float32, device="cuda", seed=300 + i),
        )
        for i in range(4)
    ]

    # Warm compile once, then stress parallel dispatch across free-threaded workers
    _ = fused_act(*inputs[0])

    def worker(idx):
        a, b = inputs[idx % len(inputs)]
        out = fused_act(a, b)
        ref = F.silu(a) * b + 1.0
        return max_abs_diff(out, ref)

    with ThreadPoolExecutor(max_workers=4) as pool:
        diffs = list(pool.map(worker, range(16)))
    assert max(diffs) < 1e-4


def test_compile_simplified_dynamic_specs():
    # 1. Explicit axis int (bool vs int safety) symbolizes extent==1 on call #1!
    @tf.compile(dynamic=0)
    def add_scale(x, bias):
        return F.silu(x) + bias

    x_b1 = tf.randn(1, 16, dtype=tf.float32, device="cuda", seed=400)
    b_b1 = tf.randn(1, 16, dtype=tf.float32, device="cuda", seed=401)
    y1 = add_scale(x_b1, b_b1)
    assert add_scale.compile_count() == 1
    assert max_abs_diff(y1, F.silu(x_b1) + b_b1) < 1e-5

    x_b5 = tf.randn(5, 16, dtype=tf.float32, device="cuda", seed=402)
    b_b5 = tf.randn(5, 16, dtype=tf.float32, device="cuda", seed=403)
    y2 = add_scale(x_b5, b_b5)
    assert add_scale.compile_count() == 1
    assert add_scale.cache_hit_count() == 1
    assert max_abs_diff(y2, F.silu(x_b5) + b_b5) < 1e-5

    # 2. Sequence of axes (including negative axis)
    @tf.compile(dynamic=(0, -2))
    def scale_shift(x):
        return x * 2.0 - 0.5

    _ = scale_shift(tf.randn(1, 1, 8, dtype=tf.float32, device="cuda", seed=404))
    assert scale_shift.compile_count() == 1
    z = tf.randn(3, 7, 8, dtype=tf.float32, device="cuda", seed=405)
    assert max_abs_diff(scale_shift(z), z * 2.0 - 0.5) < 1e-5
    assert scale_shift.compile_count() == 1

    # 3. Dict mapping param names -> axis tuple and {axis: tf.DimSpec} + invalid param name
    @tf.compile(dynamic={"x": (0, 1), "y": {0: tf.DimSpec("B", 1, None, 2)}})
    def mix_fn(x, y):
        return x + y

    a1 = tf.randn(2, 4, dtype=tf.float32, device="cuda", seed=406)
    b1 = tf.randn(2, 4, dtype=tf.float32, device="cuda", seed=407)
    _ = mix_fn(a1, b1)
    assert mix_fn.compile_count() == 1
    a2 = tf.randn(4, 4, dtype=tf.float32, device="cuda", seed=408)
    b2 = tf.randn(4, 4, dtype=tf.float32, device="cuda", seed=409)
    assert max_abs_diff(mix_fn(a2, b2), a2 + b2) < 1e-5
    assert mix_fn.compile_count() == 1

    with pytest.raises(ValueError, match="unknown parameter"):
        @tf.compile(dynamic={"does_not_exist": 0})
        def bad_fn(x):
            return x

    # 4. dynamic=False specializes statically
    @tf.compile(dynamic=False)
    def static_only(x):
        return x * 3.0

    _ = static_only(tf.ones((2, 8), dtype=tf.float32, device="cuda"))
    _ = static_only(tf.ones((4, 8), dtype=tf.float32, device="cuda"))
    assert static_only.compile_count() == 2


def test_cache_canonicalization_python():
    # 1. Reallocating leaf .grad with matching shape/dtype reuses compiled graph (Case A)
    w = tf.ones((2, 4), dtype=tf.float32, device="cuda", requires_grad=True)
    w.grad = tf.zeros((2, 4), dtype=tf.float32, device="cuda")

    @tf.compile(dynamic=True)
    def step(x: tf.Tensor) -> tf.Tensor:
        loss = (x * w).sum()
        loss.backward()
        return loss

    x1 = tf.ones((2, 4), dtype=tf.float32, device="cuda")
    step(x1)
    assert w.grad is not None
    assert w.grad.reshape(-1).tolist() == pytest.approx([1.0] * 8, abs=1e-5)

    # Freshly allocated .grad TensorImpl still hits the same CompiledEntry
    w.grad = tf.ones((2, 4), dtype=tf.float32, device="cuda")
    step(x1 * 2.0)
    assert step.compile_count() == 1
    assert step.cache_hit_count() == 1
    assert w.grad is not None
    assert w.grad.reshape(-1).tolist() == pytest.approx([3.0] * 8, abs=1e-5)

    # 2. Eager prefix slices stay dynamic rather than falling back to fixed_all
    x_buf = tf.ones((2, 64, 16), dtype=tf.float32, device="cuda")
    tf.clear_eager_cache()
    for s in (13, 27, 45):
        out = F.silu(x_buf[:, :s, :])
        assert out.shape == (2, s, 16)
    st = tf.eager_cache_stats()
    assert st["misses"] == 1 and st["hits"] == 2

    # 3. Bounded LRU caps + driver-isolated L2 .cubin without redundant .ptx
    import os
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as tmp_cache:
        env = os.environ.copy()
        env["TILEFUSION_EAGER_CACHE_MAX"] = "2"
        env["TILEFUSION_COMPILED_CACHE_MAX"] = "2"
        env["TILEFUSION_L1_CACHE_MAX"] = "2"
        env["TILEFUSION_CACHE_DIR"] = tmp_cache
        script = (
            "import tilefusion as tf, tilefusion.nn.functional as F\n"
            "tf.clear_eager_cache()\n"
            "for i, (op, n) in enumerate([\n"
            "    (F.silu, 8), (F.gelu, 8), (F.sigmoid, 8), (F.relu, 8)\n"
            "]):\n"
            "    _ = op(tf.ones((2, n), dtype=tf.float32, device='cuda'))\n"
            "assert tf.eager_cache_stats()['cache_size'] <= 2\n"
            "@tf.compile(dynamic=False)\n"
            "def f(x):\n"
            "    return x + 1.0\n"
            "for n in (8, 12, 16, 20):\n"
            "    _ = f(tf.ones((2, n), dtype=tf.float32, device='cuda'))\n"
            "assert f.cache_size() <= 2\n"
        )
        res = subprocess.run([sys.executable, "-c", script], env=env, check=True, capture_output=True, text=True)
        ptx_dir = os.path.join(tmp_cache, "ptx")
        cubins = []
        ptxs = []
        for root, _, files in os.walk(ptx_dir):
            for fname in files:
                if fname.endswith(".cubin"):
                    cubins.append(os.path.join(root, fname))
                elif fname.endswith(".ptx"):
                    ptxs.append(os.path.join(root, fname))
        assert len(cubins) >= 1 and len(ptxs) == 0
        assert all("cubin_d" in os.path.relpath(c, ptx_dir) for c in cubins)


def _ref_conv2d_nchw(x_list, w_list, b_list, stride, padding, dilation, groups):
    N = len(x_list)
    C_in = len(x_list[0])
    H = len(x_list[0][0])
    W = len(x_list[0][0][0])
    C_out = len(w_list)
    C_in_g = len(w_list[0])
    KH = len(w_list[0][0])
    KW = len(w_list[0][0][0])
    sH, sW = stride
    pH, pW = padding
    dH, dW = dilation
    OH = (H + 2 * pH - dH * (KH - 1) - 1) // sH + 1
    OW = (W + 2 * pW - dW * (KW - 1) - 1) // sW + 1
    oc_g = C_out // groups
    out = []
    for n in range(N):
        on = []
        for oc in range(C_out):
            g = oc // oc_g
            ic0 = g * C_in_g
            oh_rows = []
            for oh in range(OH):
                ow_cols = []
                for ow in range(OW):
                    acc = b_list[oc] if b_list is not None else 0.0
                    for ic_sub in range(C_in_g):
                        ic = ic0 + ic_sub
                        for kh in range(KH):
                            ih = oh * sH - pH + kh * dH
                            if 0 <= ih < H:
                                for kw in range(KW):
                                    iw = ow * sW - pW + kw * dW
                                    if 0 <= iw < W:
                                        acc += x_list[n][ic][ih][iw] * w_list[oc][ic_sub][kh][kw]
                    ow_cols.append(acc)
                oh_rows.append(ow_cols)
            on.append(oh_rows)
        out.append(on)
    return out


def test_conv1d_conv2d_numerical_and_compile():
    if not tf.cuda.is_available():
        pytest.skip("CUDA GPU required")

    # 1. Conv2d NCHW & NHWC numerical parity (strided, dilated, padded, grouped)
    x = tf.randn(2, 4, 7, 6, dtype=tf.float32, device="cuda", seed=101)
    w = tf.randn(6, 2, 3, 2, dtype=tf.float32, device="cuda", seed=102)
    b = tf.randn(6, dtype=tf.float32, device="cuda", seed=103)
    y = F.conv2d(x, w, b, stride=(2, 1), padding=(1, 1), dilation=(1, 2), groups=2, layout="nchw")
    ref = tf.tensor(
        _ref_conv2d_nchw(x.tolist(), w.tolist(), b.tolist(), (2, 1), (1, 1), (1, 2), 2),
        dtype=tf.float32,
        device="cuda",
    )
    assert y.shape == ref.shape
    assert max_abs_diff(y, ref) < 1e-4

    # NHWC parity against permuted NCHW
    x_nhwc = x.permute((0, 2, 3, 1)).contiguous()
    y_nhwc = F.conv2d(
        x_nhwc, w, b, stride=(2, 1), padding=(1, 1), dilation=(1, 2), groups=2, layout="nhwc"
    )
    assert y_nhwc.shape == (2, 4, 6, 6)
    assert max_abs_diff(y_nhwc.permute((0, 3, 1, 2)), y) < 1e-4

    # 2. 1x1 NHWC fast path & Depthwise nn.Conv2d (both groups=8 and groups=32)
    conv1x1 = nn.Conv2d(16, 16, kernel_size=1, layout="nhwc", dtype=tf.float16, device="cuda")
    x_1x1 = tf.randn(2, 5, 5, 16, dtype=tf.float16, device="cuda", seed=104)
    y_1x1 = conv1x1(x_1x1)
    ref_1x1 = F.linear(x_1x1, conv1x1.weight.reshape((16, 16)), conv1x1.bias)
    assert max_abs_diff(y_1x1, ref_1x1) < 5e-3

    dw = nn.Conv2d(8, 8, kernel_size=3, padding=1, groups=8, dtype=tf.float32, device="cuda")
    x_dw = tf.randn(2, 8, 6, 5, dtype=tf.float32, device="cuda", seed=105)
    y_dw = dw(x_dw)
    ref_dw = tf.tensor(
        _ref_conv2d_nchw(x_dw.tolist(), dw.weight.tolist(), dw.bias.tolist(), (1, 1), (1, 1), (1, 1), 8),
        dtype=tf.float32,
        device="cuda",
    )
    assert max_abs_diff(y_dw, ref_dw) < 1e-4

    # 3. Conv1d (NCL & NLC)
    c1d = nn.Conv1d(4, 6, kernel_size=3, padding=1, stride=2, dtype=tf.float32, device="cuda")
    x1d = tf.randn(2, 4, 9, dtype=tf.float32, device="cuda", seed=106)
    y1d = c1d(x1d)
    y1d_ref = F.conv2d(
        x1d.unsqueeze(2), c1d.weight.unsqueeze(2), c1d.bias, stride=(1, 2), padding=(0, 1)
    ).squeeze(2)
    assert y1d.shape == (2, 6, 5)
    assert max_abs_diff(y1d, y1d_ref) < 1e-5

    x1d_nlc = x1d.permute((0, 2, 1)).contiguous()
    y1d_nlc = F.conv1d(x1d_nlc, c1d.weight, c1d.bias, stride=2, padding=1, layout="nlc")
    assert y1d_nlc.shape == (2, 5, 6)
    assert max_abs_diff(y1d_nlc.permute((0, 2, 1)), y1d) < 1e-5

    # 4. @tilefusion.compile fused conv chain + dynamic batch/spatial reuse + layout optimization
    w_a = tf.randn(8, 8, 3, 3, dtype=tf.float16, device="cuda", seed=107)
    b_a = tf.randn(8, dtype=tf.float16, device="cuda", seed=108)
    w_b = tf.randn(8, 8, 1, 1, dtype=tf.float16, device="cuda", seed=109)

    @tf.compile(dynamic=True)
    def res_conv_block(inp: tf.Tensor) -> tf.Tensor:
        h = F.silu(F.conv2d(inp, w_a, b_a, padding=1, layout="nchw"))
        return inp + F.conv2d(h, w_b, padding=0, layout="nchw")

    for shape in [(2, 8, 8, 8), (3, 8, 8, 8), (4, 8, 12, 10)]:
        xt = tf.randn(*shape, dtype=tf.float16, device="cuda", seed=110)
        yc = res_conv_block(xt)
        ye = xt + F.conv2d(F.silu(F.conv2d(xt, w_a, b_a, padding=1, layout="nchw")), w_b, padding=0, layout="nchw")
        assert yc.shape == xt.shape
        assert max_abs_diff(yc, ye) < 5e-3
    assert res_conv_block.compile_count() == 1
