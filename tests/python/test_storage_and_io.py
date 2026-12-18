from __future__ import annotations

import ctypes
import mmap
from pathlib import Path
import threading

import pytest

import tilefusion as tf
import tilefusion.nn as nn
from tilefusion.io import (
    GGUF_TYPE,
    GGUFReader,
    GGUFWriter,
    SafetensorsReader,
    SafetensorsWriter,
    WeightPlan,
    WeightRule,
    load_checkpoint,
)


def _require_cuda() -> None:
    if not tf.cuda.is_available():
        pytest.skip("CUDA driver not available")


# =============================================================================
# 1. Meta device, default device stack, and module zero-memory instantiation
# =============================================================================


def test_meta_device_basics_and_compute_guards():
    d_meta = tf.Device("meta")
    assert d_meta.type == "meta"
    assert d_meta == tf.device("meta")
    assert hash(d_meta) == hash(tf.Device("meta"))
    assert "meta" in repr(d_meta)

    tf.cuda.empty_cache()
    alloc_before = tf.cuda.memory_allocated() if tf.cuda.is_available() else 0

    e = tf.empty((4, 8), dtype=tf.bf16, device="meta")
    z = tf.zeros((4, 8), dtype=tf.f32, device="meta")
    o = tf.ones((4, 8), dtype=tf.f16, device="meta")
    f = tf.full((4, 8), 3.25, dtype=tf.f32, device="meta")

    for t in (e, z, o, f):
        assert t.is_meta
        assert not t.is_cuda
        assert not t.is_cpu
        assert t.data_ptr() == 0
        assert "device='meta'" in repr(t)

    assert e.nbytes == 4 * 8 * 2
    assert z.nbytes == 4 * 8 * 4

    if tf.cuda.is_available():
        assert tf.cuda.memory_allocated() == alloc_before

    # Compute & host-access ops must reject meta cleanly
    with pytest.raises(RuntimeError, match="meta"):
        _ = z + 1.0
    with pytest.raises(RuntimeError, match="meta"):
        _ = tf.cast(z, tf.f16)
    with pytest.raises(RuntimeError, match="meta"):
        _ = z.tolist()
    with pytest.raises(RuntimeError, match="meta"):
        _ = z.memoryview()
    with pytest.raises(RuntimeError, match="meta"):
        _ = z.cpu()
    with pytest.raises(RuntimeError, match="meta"):
        z.zero_()
    with pytest.raises(RuntimeError, match="meta"):
        z.fill_(1.0)
    with pytest.raises(RuntimeError, match="meta"):
        z.copy_(tf.ones((4, 8), dtype=tf.f32, device="cpu"))

    @tf.compile
    def compiled_add(x):
        return x + 1.0

    with pytest.raises(RuntimeError, match="meta"):
        _ = compiled_add(z)


def test_default_device_context_and_thread_locality():
    orig = tf.get_default_device()
    try:
        assert orig == tf.Device("cuda", 0)
        tf.set_default_device("cpu")
        assert tf.get_default_device() == tf.Device("cpu")
        assert tf.empty((2, 3)).is_cpu

        with tf.device("meta"):
            assert tf.get_default_device() == tf.Device("meta")
            m = tf.zeros((3, 4), dtype=tf.f32)
            assert m.is_meta

            # Nested context
            with tf.device("cpu"):
                assert tf.get_default_device() == tf.Device("cpu")
                assert tf.ones((2, 2)).is_cpu

            assert tf.get_default_device() == tf.Device("meta")

        assert tf.get_default_device() == tf.Device("cpu")

        # Verify thread-local isolation
        seen_in_worker = []

        def worker():
            seen_in_worker.append(tf.get_default_device())
            with tf.device("meta"):
                seen_in_worker.append(tf.get_default_device())
            seen_in_worker.append(tf.get_default_device())

        with tf.device("meta"):
            th = threading.Thread(target=worker)
            th.start()
            th.join()
            assert tf.get_default_device() == tf.Device("meta")

        assert seen_in_worker == [
            tf.Device("cuda", 0),
            tf.Device("meta"),
            tf.Device("cuda", 0),
        ]
    finally:
        tf.set_default_device(orig)


def test_nn_modules_on_meta_and_rebind_materialization():
    _require_cuda()
    tf.cuda.empty_cache()
    alloc_before = tf.cuda.memory_allocated()

    with tf.device("meta"):
        lin = nn.Linear(16, 32, bias=True, dtype=tf.f32)
        emb = nn.Embedding(64, 16, dtype=tf.f32)
        rms = nn.RMSNorm(16, dtype=tf.f32)
        ln = nn.LayerNorm(16, dtype=tf.f32)
        conv2 = nn.Conv2d(4, 8, kernel_size=3, padding=1, dtype=tf.f32)
        conv1 = nn.Conv1d(4, 8, kernel_size=3, padding=1, dtype=tf.f32)
        gn = nn.GroupNorm(2, 8, dtype=tf.f32)
        inn = nn.InstanceNorm2d(8, affine=True, dtype=tf.f32)
        bn = nn.BatchNorm2d(8, dtype=tf.f32)
        moe = nn.MoE(16, 32, num_experts=4, top_k=2, dtype=tf.f16)

    assert tf.cuda.memory_allocated() == alloc_before

    for mod in (lin, emb, rms, ln, conv2, conv1, gn, inn, bn, moe):
        for p in mod.parameters():
            assert p.is_meta
            assert p.data_ptr() == 0
        for b in mod.buffers():
            assert b.is_meta
            assert b.data_ptr() == 0

    # Materialize Linear via rebind_storage_from while preserving Parameter identity & requires_grad
    w_id = id(lin.weight)
    b_id = id(lin.bias)
    lin.weight.requires_grad = True
    lin.bias.requires_grad = True

    real_w = tf.ones((32, 16), dtype=tf.f32, device="cuda") * 0.5
    real_b = tf.zeros((32,), dtype=tf.f32, device="cuda") + 0.1
    lin.weight.rebind_storage_from(real_w)
    lin.bias.rebind_storage_from(real_b)

    assert id(lin.weight) == w_id
    assert id(lin.bias) == b_id
    assert lin.weight.requires_grad is True
    assert not lin.weight.is_meta
    assert lin.weight.is_cuda

    x = tf.ones((2, 16), dtype=tf.f32, device="cuda", requires_grad=True)
    y = lin(x)
    loss = y.sum()
    loss.backward()
    assert lin.weight.grad is not None
    assert lin.bias.grad is not None
    assert x.grad is not None


# =============================================================================
# 2. from_buffer, host_pinned, Event, Stream.wait_event, release_workspace
# =============================================================================


def test_from_buffer_zero_copy_and_dtypes(tmp_path: Path):
    # Zero-copy from mutable bytearray (verify address & live mutation visibility)
    raw = bytearray(4 * 4)
    mv = memoryview(raw).cast("f")
    mv[0], mv[1], mv[2], mv[3] = 1.5, -2.5, 3.0, 4.25
    mv.release()

    t_cpu = tf.from_buffer(raw, (2, 2), tf.f32, device="cpu")
    assert t_cpu.is_cpu
    assert not t_cpu.is_pinned
    buf_addr = ctypes.addressof((ctypes.c_uint8 * len(raw)).from_buffer(raw))
    assert t_cpu.data_ptr() == buf_addr
    assert t_cpu.tolist() == [[1.5, -2.5], [3.0, 4.25]]

    # BF16 and FP8 direct zero-copy via raw bytes / memoryview
    # BF16 for 1.0 (0x3F80), -2.0 (0xC000) in little-endian
    bf16_bytes = b"\x80\x3f\x00\xc0"
    t_bf16 = tf.from_buffer(memoryview(bf16_bytes), (2,), tf.bf16, device="cpu")
    assert t_bf16.dtype == tf.bf16
    assert t_bf16.tolist() == pytest.approx([1.0, -2.0], abs=1e-6)

    # F8E4M3FN: 0x38 = 1.0, 0xB8 = -1.0
    fp8_bytes = b"\x38\xb8"
    t_fp8 = tf.from_buffer(fp8_bytes, (2,), tf.f8e4m3fn, device="cpu")
    assert t_fp8.dtype == tf.f8e4m3fn
    assert t_fp8.tolist() == pytest.approx([1.0, -1.0], abs=1e-6)

    # Direct mmap zero-copy
    bin_file = tmp_path / "raw_bf16.bin"
    bin_file.write_bytes(bf16_bytes)
    with open(bin_file, "rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            t_mm = tf.from_buffer(mm, (2,), tf.bf16, device="cpu")
            assert t_mm.tolist() == pytest.approx([1.0, -2.0], abs=1e-6)
            del t_mm  # Release Py_buffer before closing mmap on Windows


def test_pin_memory_and_cross_stream_event_sync():
    _require_cuda()

    src_cpu = tf.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=tf.f32, device="cpu")
    assert not src_cpu.is_pinned
    pinned = src_cpu.pin_memory()
    assert pinned.is_cpu
    assert pinned.is_pinned
    assert pinned.tolist() == src_cpu.tolist()

    # Also test from_buffer(..., pin_memory=True)
    raw = bytearray(8 * 4)
    fmv = memoryview(raw).cast("f")
    for i in range(8):
        fmv[i] = float(i + 1)
    fmv.release()
    pinned_buf = tf.from_buffer(raw, (2, 4), tf.f32, device="cpu", pin_memory=True)
    assert pinned_buf.is_cpu
    assert pinned_buf.is_pinned

    # Cross-stream async H2D copy + Event + wait_event + compute
    copy_stream = tf.cuda.create_stream()
    compute_stream = tf.cuda.create_stream()
    ev = tf.cuda.Event()

    gpu_dst = tf.empty((2, 4), dtype=tf.f32, device="cuda")
    with tf.cuda.stream(copy_stream):
        gpu_dst.copy_(pinned_buf, non_blocking=True)
        ev.record(copy_stream)

    with tf.cuda.stream(compute_stream):
        compute_stream.wait_event(ev)
        out = gpu_dst * 2.0 + 1.0

    compute_stream.synchronize()
    assert ev.query() is True
    ev.synchronize()
    assert out.cpu().tolist() == [[3.0, 5.0, 7.0, 9.0], [11.0, 13.0, 15.0, 17.0]]


def test_cuda_release_workspace():
    _require_cuda()

    @tf.compile
    def fn(x):
        return (x @ x.T).sum(dim=-1)

    x = tf.randn(16, 32, dtype=tf.f16, device="cuda", seed=1)
    y1 = fn(x)
    tf.cuda.synchronize()
    tf.cuda.release_workspace()
    y2 = fn(x)
    tf.cuda.synchronize()
    assert tf.allclose(y1, y2, rtol=1e-3, atol=1e-3)


# =============================================================================
# 3. SafetensorsReader / SafetensorsWriter (single & sharded)
# =============================================================================


def test_safetensors_single_and_sharded_roundtrip(tmp_path: Path):
    _require_cuda()

    # Create tensors across dtypes including bf16, f8e4m3fn, f8e5m2, i8, i32, u8, bool
    t_f32 = tf.tensor([[1.0, -2.5], [3.25, 0.5]], dtype=tf.f32, device="cpu")
    t_f16 = t_f32.half()
    t_bf16 = t_f32.bfloat16()
    t_fp8_e4 = tf.tensor([1.0, -1.0, 2.0, 0.5], dtype=tf.f8e4m3fn, device="cpu")
    t_fp8_e5 = tf.tensor([1.0, -2.0, 4.0, 0.25], dtype=tf.f8e5m2, device="cpu")
    t_i8 = tf.tensor([-128, -1, 0, 127], dtype=tf.i8, device="cpu")
    t_i32 = tf.tensor([10, -20, 30], dtype=tf.i32, device="cpu")
    t_i64 = tf.tensor([100, -200], dtype=tf.i64, device="cpu")
    t_u8 = tf.tensor([0, 128, 255], dtype=tf.u8, device="cpu")
    t_bool = tf.tensor([True, False, True], dtype=tf.bool, device="cpu")

    tensors = {
        "w_f32": t_f32,
        "w_f16": t_f16,
        "w_bf16": t_bf16,
        "w_fp8_e4": t_fp8_e4,
        "w_fp8_e5": t_fp8_e5,
        "w_i8": t_i8,
        "w_i32": t_i32,
        "w_i64": t_i64,
        "w_u8": t_u8,
        "w_bool": t_bool,
    }
    st_path = tmp_path / "model.safetensors"
    SafetensorsWriter.save_file(tensors, st_path, metadata={"format": "pt", "test": "1"})

    with SafetensorsReader(st_path) as reader:
        assert reader.metadata() == {"format": "pt", "test": "1"}
        assert set(reader.keys()) == set(tensors.keys())
        info = reader.tensor_info("w_bf16")
        assert info.shape == (2, 2)
        assert info.dtype == tf.bf16
        assert info.nbytes == 8

        mv = reader.get_view("w_i8")
        assert bytes(mv) == bytes(t_i8.memoryview().cast("B"))
        mv.release()

        for name, orig in tensors.items():
            loaded_cpu = reader.get_tensor(name, device="cpu")
            assert loaded_cpu.dtype == orig.dtype
            assert loaded_cpu.shape == orig.shape
            assert loaded_cpu.tolist() == orig.tolist()
            del loaded_cpu

            loaded_pin = reader.get_tensor(name, device="cpu", pin_memory=True)
            assert loaded_pin.is_pinned
            assert loaded_pin.tolist() == orig.tolist()
            del loaded_pin

            loaded_cuda = reader.get_tensor(name, device="cuda")
            assert loaded_cuda.is_cuda
            assert loaded_cuda.dtype == orig.dtype
            assert loaded_cuda.cpu().tolist() == orig.tolist()

    # Sharded save + index.json load
    shard_dir = tmp_path / "sharded"
    index_path = SafetensorsWriter.save_sharded(
        tensors, shard_dir, max_shard_bytes=16, metadata={"sharded": "yes"}
    )
    assert index_path.is_file()
    shard_files = sorted(shard_dir.glob("*.safetensors"))
    assert len(shard_files) >= 3

    with SafetensorsReader(index_path) as sreader:
        assert set(sreader.keys()) == set(tensors.keys())
        for name, orig in tensors.items():
            loaded = sreader.get_tensor(name, device="cuda")
            assert loaded.cpu().tolist() == orig.tolist()


# =============================================================================
# 4. GGUFReader / GGUFWriter (F32 / F16 / BF16 / Q8_0 / Q4_0)
# =============================================================================


def test_gguf_reader_writer_formats(tmp_path: Path):
    _require_cuda()

    gguf_path = tmp_path / "test_model.gguf"
    w_f32 = tf.tensor([[1.0, -2.0, 3.0, -4.0]], dtype=tf.f32, device="cpu")
    w_f16 = w_f32.half()
    w_bf16 = w_f32.bfloat16()
    # 64 elements (2 blocks of 32) for Q8_0 and Q4_0
    vals_64 = [((i % 15) - 7) * 0.25 for i in range(64)]
    w_q8_src = tf.tensor([vals_64[:32], vals_64[32:]], dtype=tf.f32, device="cpu")
    w_q4_src = tf.tensor([vals_64[:32], vals_64[32:]], dtype=tf.f32, device="cpu")

    writer = GGUFWriter(gguf_path)
    writer.add_string("general.architecture", "llama")
    writer.add_uint32("llama.block_count", 2)
    writer.add_float32("llama.rms_norm_eps", 1e-6)
    writer.add_bool("general.quantized", True)
    writer.add_tensor("t.f32", w_f32, ggml_type=GGUF_TYPE.F32)
    writer.add_tensor("t.f16", w_f16, ggml_type=GGUF_TYPE.F16)
    writer.add_tensor("t.bf16", w_bf16, ggml_type=GGUF_TYPE.BF16)
    writer.add_tensor("t.q8", w_q8_src, ggml_type=GGUF_TYPE.Q8_0)
    writer.add_tensor("t.q4", w_q4_src, ggml_type=GGUF_TYPE.Q4_0)
    writer.write()

    with GGUFReader(gguf_path) as r:
        assert r.version == 3
        meta = r.metadata()
        assert meta["general.architecture"] == "llama"
        assert meta["llama.block_count"] == 2
        assert meta["llama.rms_norm_eps"] == pytest.approx(1e-6)
        assert meta["general.quantized"] is True

        assert r.tensor_info("t.f32").shape == (1, 4)
        assert r.get_tensor("t.f32", device="cpu").tolist() == w_f32.tolist()
        assert r.get_tensor("t.f16", device="cpu").tolist() == w_f16.tolist()
        assert r.get_tensor("t.bf16", device="cuda").cpu().tolist() == w_bf16.tolist()

        # Q8_0 dequantized + raw packed blocks
        q8_raw = r.get_tensor("t.q8", device="cpu", dequantize=False)
        assert q8_raw.dtype == tf.u8
        assert q8_raw.shape == (2 * 34,)
        del q8_raw
        q8_deq = r.get_tensor("t.q8", device="cuda", dequantize=True)
        assert q8_deq.shape == (2, 32)
        assert tf.allclose(q8_deq, w_q8_src.cuda(), rtol=2e-2, atol=2e-2)

        # Q4_0 dequantized + raw packed blocks
        q4_raw = r.get_tensor("t.q4", device="cpu", dequantize=False)
        assert q4_raw.dtype == tf.u8
        assert q4_raw.shape == (2 * 18,)
        del q4_raw
        q4_deq = r.get_tensor("t.q4", device="cuda", dequantize=True)
        assert q4_deq.shape == (2, 32)
        assert tf.allclose(q4_deq, w_q4_src.cuda(), rtol=0.15, atol=0.25)


# =============================================================================
# 5. WeightPlan (rename, merge, stack_experts, split, placement, transform, tie)
#    + End-to-End meta model -> streaming load -> forward & backward
# =============================================================================


class TinyBlock(nn.Module):
    def __init__(self, dim: int = 16, inter: int = 32, num_experts: int = 4) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(dim, dtype=tf.f16)
        self.qkv = nn.Linear(dim, dim * 3, bias=False, dtype=tf.f16)
        self.q_out = nn.Linear(dim, dim, bias=False, dtype=tf.f16)
        self.k_out = nn.Linear(dim, dim, bias=False, dtype=tf.f16)
        self.moe = nn.MoE(dim, inter, num_experts=num_experts, top_k=2, dtype=tf.f16)

    def forward(self, x: tf.Tensor) -> tf.Tensor:
        h = self.norm(x)
        qkv_h = self.qkv(h)
        q_part, k_part, _ = qkv_h.split(x.shape[-1], dim=-1)
        attn_out = self.q_out(q_part) + self.k_out(k_part)
        return x + self.moe(attn_out)


class TinyModel(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16, inter: int = 32) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, dim, dtype=tf.f16)
        self.layers = nn.ModuleList([TinyBlock(dim, inter, num_experts=4)])
        self.lm_head = nn.Linear(dim, vocab, bias=False, dtype=tf.f16)

    def forward(self, ids: tf.Tensor) -> tf.Tensor:
        h = self.embed(ids)
        for blk in self.layers:
            h = blk(h)
        return self.lm_head(h)


def test_weight_plan_e2e_meta_streaming_load_and_backward(tmp_path: Path):
    _require_cuda()

    dim, inter, vocab, num_experts = 16, 32, 32, 4

    # Build a synthetic HF-style safetensors checkpoint
    ckpt_tensors: dict[str, tf.Tensor] = {
        "tok_embeddings.weight": tf.randn(vocab, dim, dtype=tf.f16, device="cpu", seed=10),
        "model.layers.0.input_layernorm.weight": tf.ones((dim,), dtype=tf.f16, device="cpu"),
        "model.layers.0.attn.q_proj.weight": tf.randn(dim, dim, dtype=tf.f16, device="cpu", seed=11),
        "model.layers.0.attn.k_proj.weight": tf.randn(dim, dim, dtype=tf.f16, device="cpu", seed=12),
        "model.layers.0.attn.v_proj.weight": tf.randn(dim, dim, dtype=tf.f16, device="cpu", seed=13),
        # Will be split into q_out and k_out
        "model.layers.0.attn.out_packed.weight": tf.randn(
            2 * dim, dim, dtype=tf.f16, device="cpu", seed=14
        ),
        "model.layers.0.block_sparse_moe.gate.weight": tf.randn(
            num_experts, dim, dtype=tf.f16, device="cpu", seed=15
        ),
        "unused.rotary.inv_freq": tf.ones((8,), dtype=tf.f32, device="cpu"),
    }
    for e in range(num_experts):
        ckpt_tensors[f"model.layers.0.block_sparse_moe.experts.{e}.w1.weight"] = tf.randn(
            inter, dim, dtype=tf.f16, device="cpu", seed=20 + e
        )
        ckpt_tensors[f"model.layers.0.block_sparse_moe.experts.{e}.w3.weight"] = tf.randn(
            inter, dim, dtype=tf.f16, device="cpu", seed=30 + e
        )
        ckpt_tensors[f"model.layers.0.block_sparse_moe.experts.{e}.w2.weight"] = tf.randn(
            dim, inter, dtype=tf.f16, device="cpu", seed=40 + e
        )

    ckpt_path = tmp_path / "hf_tiny.safetensors"
    SafetensorsWriter.save_file(ckpt_tensors, ckpt_path)

    # Instantiate entire model on meta device with 0 CUDA memory
    tf.cuda.empty_cache()
    alloc_before = tf.cuda.memory_allocated()
    with tf.device("meta"):
        model = TinyModel(vocab=vocab, dim=dim, inter=inter)
    assert tf.cuda.memory_allocated() == alloc_before
    assert all(p.is_meta for p in model.parameters())

    scaled_norm_hook_called = []

    def scale_norm(name: str, t: tf.Tensor) -> tf.Tensor:
        scaled_norm_hook_called.append(name)
        return t * 1.5

    plan = WeightPlan(
        rules=[
            WeightRule.rename(r"tok_embeddings\.weight", "embed.weight"),
            WeightRule.rename(
                r"model\.layers\.(\d+)\.input_layernorm\.weight",
                r"layers.\1.norm.weight",
                transform=scale_norm,
            ),
            WeightRule.merge(
                [
                    r"model\.layers\.(\d+)\.attn\.q_proj\.weight",
                    r"model\.layers\.(\d+)\.attn\.k_proj\.weight",
                    r"model\.layers\.(\d+)\.attn\.v_proj\.weight",
                ],
                r"layers.\1.qkv.weight",
                dim=0,
            ),
            WeightRule.split(
                r"model\.layers\.(\d+)\.attn\.out_packed\.weight",
                [r"layers.\1.q_out.weight", r"layers.\1.k_out.weight"],
                dim=0,
            ),
            WeightRule.rename(
                r"model\.layers\.(\d+)\.block_sparse_moe\.gate\.weight",
                r"layers.\1.moe.gate.weight",
            ),
            WeightRule.stack_experts(
                [
                    r"model\.layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.w1\.weight",
                    r"model\.layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.w3\.weight",
                ],
                r"layers.\1.moe.w_gate_up",
                expert_group=2,
                concat_dim=0,
                stack_dim=0,
            ),
            WeightRule.stack_experts(
                r"model\.layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.w2\.weight",
                r"layers.\1.moe.w_down",
                expert_group=2,
                stack_dim=0,
            ),
        ],
        ignore=[r"unused\..*"],
    )

    res = load_checkpoint(
        model,
        ckpt_path,
        plan=plan,
        device="cuda",
        strict=True,
        tie_embeddings=("lm_head.weight", "embed.weight"),
    )
    assert res.missing_keys == ()
    assert res.unexpected_keys == ()
    assert scaled_norm_hook_called == ["layers.0.norm.weight"]

    # Verify all parameters materialized on CUDA and tie_embeddings shares storage
    assert all(p.is_cuda and not p.is_meta for p in model.parameters())
    assert model.lm_head.weight.data_ptr() == model.embed.weight.data_ptr()

    # Verify merge & stack numerical correctness
    expected_qkv = tf.cat(
        [
            ckpt_tensors["model.layers.0.attn.q_proj.weight"].cuda(),
            ckpt_tensors["model.layers.0.attn.k_proj.weight"].cuda(),
            ckpt_tensors["model.layers.0.attn.v_proj.weight"].cuda(),
        ],
        dim=0,
    )
    assert tf.allclose(model.layers[0].qkv.weight, expected_qkv)

    expected_w_down = tf.stack(
        [
            ckpt_tensors[f"model.layers.0.block_sparse_moe.experts.{e}.w2.weight"].cuda()
            for e in range(num_experts)
        ],
        dim=0,
    )
    assert tf.allclose(model.layers[0].moe.w_down, expected_w_down)
    assert tf.allclose(
        model.layers[0].norm.weight, tf.ones((dim,), dtype=tf.f16, device="cuda") * 1.5
    )

    # Verify end-to-end forward and backward pass on materialized model
    ids = tf.tensor([[1, 2, 3, 4]], dtype=tf.i64, device="cuda")
    logits = model(ids)
    assert logits.shape == (1, 4, vocab)
    loss = logits.float().sum()
    loss.backward()
    assert model.layers[0].moe.w_down.grad is not None
    assert model.layers[0].qkv.weight.grad is not None


def test_weight_plan_host_pinned_placement_and_strict(tmp_path: Path):
    _require_cuda()

    with tf.device("meta"):
        emb = nn.Embedding(16, 8, dtype=tf.f32)
        lin = nn.Linear(8, 4, bias=False, dtype=tf.f32)

    class TwoPart(nn.Module):
        def __init__(self, e, l):
            super().__init__()
            self.embed = e
            self.proj = l

    m = TwoPart(emb, lin)
    ckpt = {
        "embed.weight": tf.full((16, 8), 2.0, dtype=tf.f32, device="cpu"),
        "proj.weight": tf.full((4, 8), 3.0, dtype=tf.f32, device="cpu"),
    }
    plan = WeightPlan(placement={"embed.weight": "host_pinned"})
    load_checkpoint(m, ckpt, plan=plan, device="cuda", strict=True)

    assert m.embed.weight.is_cpu
    assert m.embed.weight.is_pinned
    assert m.proj.weight.is_cuda

    # Strict failure on unexpected / missing keys
    with pytest.raises(KeyError, match="strict mismatch"):
        load_checkpoint(m, {"embed.weight": ckpt["embed.weight"], "extra": ckpt["proj.weight"]}, strict=True)
