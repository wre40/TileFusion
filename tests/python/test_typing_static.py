from __future__ import annotations

import subprocess
import sys
from typing import TYPE_CHECKING, assert_type

import pytest
import tilefusion as tf
import tilefusion.nn as nn
import tilefusion.nn.functional as F

if TYPE_CHECKING:
    from tilefusion._typing import CanonicalPrecisionMode
    from tilefusion.compile import CompiledCallable, CompiledModule


class _MyBlock(nn.Module):
    def __init__(self, device: str = "cpu") -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4, device=device)

    def forward(self, x: tf.Tensor) -> tf.Tensor:
        return self.proj(x)


def _static_type_assertions(
    a: tf.Tensor,
    b: tf.Tensor,
    q: tf.Tensor,
    k: tf.Tensor,
    v: tf.Tensor,
    w: tf.Tensor,
) -> None:
    if not TYPE_CHECKING:
        return

    # 1. Module subclass chaining preserves concrete type via Self
    m = _MyBlock().cuda().bfloat16().eval().freeze()
    assert_type(m, _MyBlock)

    # 2. Generic ModuleList and ModuleDict preserve element type
    layers = nn.ModuleList[nn.Linear]([nn.Linear(4, 4, device="cpu")])
    assert_type(layers[0], nn.Linear)
    assert_type(layers[:1], nn.ModuleList[nn.Linear])

    mod_dict = nn.ModuleDict[nn.Linear]({"proj": nn.Linear(4, 4, device="cpu")})
    assert_type(mod_dict["proj"], nn.Linear)

    # 3. @tf.compile preserves function signatures and Module wrapper types
    @tf.compile
    def scaled_add(x: tf.Tensor, scale: float) -> tf.Tensor:
        return x * scale

    assert_type(scaled_add(a, 2.0), tf.Tensor)
    assert_type(scaled_add(x=a, scale=2.0), tf.Tensor)

    compiled_mod = tf.compile(_MyBlock())
    assert_type(compiled_mod, CompiledModule[_MyBlock])

    # 4. Factory overloads accept both *size and tuple/Sequence size
    assert_type(tf.zeros((2, 3)), tf.Tensor)
    assert_type(tf.zeros(2, 3), tf.Tensor)
    assert_type(tf.ones((4,), dtype="bf16", device="cuda"), tf.Tensor)
    assert_type(tf.empty((2, 4)), tf.Tensor)
    assert_type(tf.randn((2, 3)), tf.Tensor)

    # 5. Lazy submodules resolve statically
    _sc_cls = tf.inference.StateCache
    _inj_fn = tf.peft.inject_lora
    _grpo_cls = tf.rl.GRPOTrainer
    _ = (_sc_cls, _grpo_cls)
    adapted = _inj_fn(_MyBlock(), tf.peft.LoraConfig())
    assert_type(adapted, _MyBlock)

    # 6. SDPA return_lse overloads
    attn_out = F.scaled_dot_product_attention(q, k, v, return_lse=False)
    assert_type(attn_out, tf.Tensor)
    attn_pair = F.scaled_dot_product_attention(q, k, v, return_lse=True)
    assert_type(attn_pair, tuple[tf.Tensor, tf.Tensor])

    # 7. rms_norm return_rstd overloads
    norm_out = F.rms_norm(a, w, return_rstd=False)
    assert_type(norm_out, tf.Tensor)
    norm_pair = F.rms_norm(a, w, return_rstd=True)
    assert_type(norm_pair, tuple[tf.Tensor, tf.Tensor])

    # 8. Tightened C++ binding stubs (_tilefusion.pyi)
    mm = tf.matmul(a, b, out_dtype="f32")
    assert_type(mm, tf.Tensor)
    tf.set_default_device("cuda")
    empty_dev = a.to_empty("cuda")
    assert_type(empty_dev, tf.Tensor)
    sliced = a[:, 0, None, ...]
    assert_type(sliced, tf.Tensor)
    buf_t = tf.from_buffer(memoryview(b"abcd"), (4,), "u8")
    assert_type(buf_t, tf.Tensor)
    _ = a.tolist()[0]

    # 9. @tf.compile on Module.forward and top-level _tilefusion overloads
    class _CompiledForwardBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 4, device="cpu")

        @tf.compile(dynamic=False)
        def forward(self, x: tf.Tensor) -> tf.Tensor:
            return self.proj(x)

    compiled_fwd_block = _CompiledForwardBlock()
    _ = compiled_fwd_block(a)
    _ = compiled_fwd_block.forward(a)
    assert_type(tf.cross_entropy(a, b), tf.Tensor)
    assert_type(tf.rms_norm(a, w), tf.Tensor)

    # 10. Global defaults: device, dtype, and computation precision
    assert_type(tf.get_default_dtype(), tf.DType)
    tf.set_default_dtype("bf16")
    tf.set_default_dtype(tf.float16)
    tf.set_default_dtype(None)
    assert_type(tf.get_default_precision(), CanonicalPrecisionMode)
    tf.set_default_precision("tf32")
    tf.set_default_precision("bf16x3")
    tf.set_float32_matmul_precision("high")
    tf.set_default_precision(None)
    tf.set_defaults(device="cuda", dtype="float32", precision="ieee")
    with tf.default_device("cpu") as dd_dev:
        assert_type(dd_dev, tf.Device)
    with tf.default_dtype("bf16") as dd_dt:
        assert_type(dd_dt, tf.DType)
    with tf.default_precision("tf32") as dd_prec:
        assert_type(dd_prec, CanonicalPrecisionMode)


def test_typing_module_exports() -> None:
    import tilefusion._typing as _t

    assert hasattr(_t, "DeviceLike")
    assert hasattr(_t, "DTypeLike")
    assert hasattr(_t, "SupportsDLPack")
    assert hasattr(_t, "QuantFormat")


def test_generic_module_containers_runtime() -> None:
    lin1 = nn.Linear(4, 4, device="cpu")
    lin2 = nn.Linear(4, 4, device="cpu")
    layers = nn.ModuleList[nn.Linear]([lin1, lin2])
    assert isinstance(layers, nn.Module)
    assert len(layers) == 2
    assert layers[0] is lin1
    assert isinstance(layers[:1], nn.ModuleList)

    mod_dict = nn.ModuleDict[nn.Linear]({"a": lin1, "b": lin2})
    assert isinstance(mod_dict, nn.Module)
    assert mod_dict["a"] is lin1
    assert list(mod_dict.keys()) == ["a", "b"]


def test_compile_generics_runtime() -> None:
    if not tf.cuda.is_available():
        pytest.skip("CUDA required for Tensor execution")

    from tilefusion.compile import CompiledCallable, CompiledModule

    @tf.compile
    def add_one(x: tf.Tensor) -> tf.Tensor:
        return x + 1.0

    assert isinstance(add_one, CompiledCallable)
    compiled_mod = tf.compile(_MyBlock(device="cuda"))
    assert isinstance(compiled_mod, CompiledModule)

    x = tf.ones((2, 4), dtype=tf.float32, device="cuda")
    with tf.eager_debug():
        out_fn = add_one(x)
        out_mod = compiled_mod(x)
    assert out_fn.shape == (2, 4)
    assert out_mod.shape == (2, 4)


def test_lazy_submodules_remain_lazy() -> None:
    script = (
        "import sys, tilefusion as tf; "
        "assert 'peft' not in tf.__dict__; "
        "assert 'tilefusion.peft' not in sys.modules; "
        "_ = tf.peft.inject_lora; "
        "assert 'peft' in tf.__dict__; "
        "assert 'tilefusion.peft' in sys.modules"
    )
    res = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
