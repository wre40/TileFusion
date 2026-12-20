"""Composable Parameter & Module abstractions with F32 Master Weights."""

import math
from typing import Optional
import numpy as np

from . import autograd as ag, nn
from .graph import Runtime, Tensor
from .ir import DType


class Parameter:
    """Trainable F32 Master Weight parameter bound into a TileIR Graph on demand."""

    def __init__(self, name: str, init_data: np.ndarray, dtype: int = DType.F32):
        self.name = name
        self.data = np.ascontiguousarray(init_data, dtype=np.float32)
        self.shape = tuple(int(d) for d in self.data.shape)
        self.dtype = int(dtype)
        self._var: Optional[ag.Var] = None

    def bind(self, tape: ag.Tape) -> ag.Var:
        if self._var is None or self._var.tape is not tape:
            t = tape.graph.state(self.name, self.shape, dtype=self.dtype)
            self._var = ag.Var(t, tape, requires_grad=True)
        return self._var

    @property
    def var(self) -> ag.Var:
        if self._var is None:
            raise RuntimeError(f"Parameter '{self.name}' has not been bound to a Graph/Tape yet.")
        return self._var

    def load_into(self, rt: Runtime) -> None:
        rt.import_state(self.name, self.data)

    def sync_from(self, rt: Runtime) -> np.ndarray:
        self.data = rt.export_state(self.name)
        return self.data


class Module:
    def parameters(self) -> list[Parameter]:
        return []

    def load_into(self, rt: Runtime) -> None:
        for p in self.parameters():
            p.load_into(rt)

    def sync_from(self, rt: Runtime) -> None:
        for p in self.parameters():
            p.sync_from(rt)

    def __call__(self, *args, **kwargs) -> ag.Var:
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs) -> ag.Var:
        raise NotImplementedError


class Linear(Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 name: str = "linear", rng: Optional[np.random.Generator] = None,
                 init_std: Optional[float] = None):
        rng = rng or np.random.default_rng(42)
        scale = init_std if init_std is not None else math.sqrt(2.0 / in_features)
        w_init = (rng.standard_normal((in_features, out_features)) * scale).astype(np.float32)
        self.weight = Parameter(f"{name}.weight", w_init, dtype=DType.F32)
        self.bias: Optional[Parameter] = (
            Parameter(f"{name}.bias", np.zeros((out_features,), dtype=np.float32), dtype=DType.F32)
            if bias
            else None
        )
        self.name = name

    def parameters(self) -> list[Parameter]:
        return [self.weight, self.bias] if self.bias is not None else [self.weight]

    def forward(self, x: ag.Var) -> ag.Var:
        w = self.weight.bind(x.tape)
        y = ag.matmul(x, w, name=f"{self.name}_mm")
        if self.bias is not None:
            b = self.bias.bind(x.tape)
            y = ag.bias_add(y, b, name=f"{self.name}_bias")
        return y


class ReLU(Module):
    def forward(self, x: ag.Var) -> ag.Var:
        return ag.relu(x)


class GELU(Module):
    def forward(self, x: ag.Var) -> ag.Var:
        return ag.gelu(x)


class SiLU(Module):
    def forward(self, x: ag.Var) -> ag.Var:
        return ag.silu(x)


class Sigmoid(Module):
    def forward(self, x: ag.Var) -> ag.Var:
        return ag.sigmoid(x)


class Tanh(Module):
    def forward(self, x: ag.Var) -> ag.Var:
        return ag.tanh(x)


class Embedding(Module):
    def __init__(self, vocab_size: int, dim: int, name: str = "emb",
                 rng: Optional[np.random.Generator] = None, init_std: float = 0.02):
        rng = rng or np.random.default_rng(42)
        w = (rng.standard_normal((vocab_size, dim)) * init_std).astype(np.float32)
        self.weight = Parameter(f"{name}.weight", w, dtype=DType.F32)
        self.name = name

    def parameters(self) -> list[Parameter]:
        return [self.weight]

    def forward(self, indices: ag.Var) -> ag.Var:
        return ag.embedding(self.weight.bind(indices.tape), indices, name=self.name)


class RMSNorm(Module):
    def __init__(self, dim: int, eps: float = 1e-5, name: str = "rmsnorm"):
        self.weight = Parameter(f"{name}.weight", np.ones((dim,), dtype=np.float32), dtype=DType.F32)
        self.eps = eps
        self.name = name

    def parameters(self) -> list[Parameter]:
        return [self.weight]

    def forward(self, x: ag.Var) -> ag.Var:
        return ag.rmsnorm(x, self.weight.bind(x.tape), eps=self.eps, name=self.name)


class LayerNorm(Module):
    def __init__(self, dim: int, eps: float = 1e-5, affine: bool = True, name: str = "layernorm"):
        self.eps = eps
        self.name = name
        self.weight: Optional[Parameter] = (
            Parameter(f"{name}.weight", np.ones((dim,), dtype=np.float32), dtype=DType.F32) if affine else None
        )
        self.bias: Optional[Parameter] = (
            Parameter(f"{name}.bias", np.zeros((dim,), dtype=np.float32), dtype=DType.F32) if affine else None
        )

    def parameters(self) -> list[Parameter]:
        return [p for p in (self.weight, self.bias) if p is not None]

    def forward(self, x: ag.Var) -> ag.Var:
        w = self.weight.bind(x.tape) if self.weight is not None else None
        b = self.bias.bind(x.tape) if self.bias is not None else None
        return ag.layernorm(x, w, b, eps=self.eps, name=self.name)


class CausalSelfAttention(Module):
    def __init__(self, dim: int, n_heads: int, name: str = "attn",
                 rng: Optional[np.random.Generator] = None):
        assert dim % n_heads == 0
        rng = rng or np.random.default_rng(42)
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.name = name
        std = 1.0 / math.sqrt(dim)
        self.wq = Linear(dim, dim, bias=False, name=f"{name}.wq", rng=rng, init_std=std)
        self.wk = Linear(dim, dim, bias=False, name=f"{name}.wk", rng=rng, init_std=std)
        self.wv = Linear(dim, dim, bias=False, name=f"{name}.wv", rng=rng, init_std=std)
        self.wo = Linear(dim, dim, bias=False, name=f"{name}.wo", rng=rng, init_std=std)

    def parameters(self) -> list[Parameter]:
        return (self.wq.parameters() + self.wk.parameters()
                + self.wv.parameters() + self.wo.parameters())

    def forward(self, x: ag.Var, rope_cos: Optional[Tensor] = None,
                rope_sin: Optional[Tensor] = None, pos_offset_uid: int = -1,
                t_sym_uid: int = -1) -> ag.Var:
        b, t, c = x.shape
        h, hd = self.n_heads, self.head_dim
        q = self.wq(x).reshape((b, t, h, hd)).transpose((0, 2, 1, 3))
        k = self.wk(x).reshape((b, t, h, hd)).transpose((0, 2, 1, 3))
        v = self.wv(x).reshape((b, t, h, hd)).transpose((0, 2, 1, 3))
        if rope_cos is not None and rope_sin is not None:
            q = ag.rope(q, rope_cos, rope_sin, pos_offset_uid=pos_offset_uid,
                        t_sym_uid=t_sym_uid, name=f"{self.name}_rope_q")
            k = ag.rope(k, rope_cos, rope_sin, pos_offset_uid=pos_offset_uid,
                        t_sym_uid=t_sym_uid, name=f"{self.name}_rope_k")
        scores = ag.matmul(q, k, trans_b=True, name=f"{self.name}_qk")
        probs = ag.causal_softmax(scores, scale_factor=1.0 / math.sqrt(hd), name=f"{self.name}_sm")
        ctx = ag.matmul(probs, v, name=f"{self.name}_pv")
        merged = ctx.transpose((0, 2, 1, 3)).reshape((b, t, c))
        return self.wo(merged)


class SwiGLU(Module):
    def __init__(self, dim: int, hidden_dim: int, name: str = "ffn",
                 rng: Optional[np.random.Generator] = None):
        rng = rng or np.random.default_rng(42)
        std = 1.0 / math.sqrt(dim)
        self.w_gate = Linear(dim, hidden_dim, bias=False, name=f"{name}.w_gate", rng=rng, init_std=std)
        self.w_up = Linear(dim, hidden_dim, bias=False, name=f"{name}.w_up", rng=rng, init_std=std)
        self.w_down = Linear(hidden_dim, dim, bias=False, name=f"{name}.w_down",
                             rng=rng, init_std=1.0 / math.sqrt(hidden_dim))

    def parameters(self) -> list[Parameter]:
        return self.w_gate.parameters() + self.w_up.parameters() + self.w_down.parameters()

    def forward(self, x: ag.Var) -> ag.Var:
        return self.w_down(ag.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(Module):
    def __init__(self, dim: int, n_heads: int, hidden_dim: int, name: str = "block",
                 rng: Optional[np.random.Generator] = None):
        rng = rng or np.random.default_rng(42)
        self.norm1 = RMSNorm(dim, name=f"{name}.norm1")
        self.attn = CausalSelfAttention(dim, n_heads, name=f"{name}.attn", rng=rng)
        self.norm2 = RMSNorm(dim, name=f"{name}.norm2")
        self.ffn = SwiGLU(dim, hidden_dim, name=f"{name}.ffn", rng=rng)

    def parameters(self) -> list[Parameter]:
        return (self.norm1.parameters() + self.attn.parameters()
                + self.norm2.parameters() + self.ffn.parameters())

    def forward(self, x: ag.Var, rope_cos: Optional[Tensor] = None,
                rope_sin: Optional[Tensor] = None, pos_offset_uid: int = -1,
                t_sym_uid: int = -1) -> ag.Var:
        h = x + self.attn(self.norm1(x), rope_cos=rope_cos, rope_sin=rope_sin,
                          pos_offset_uid=pos_offset_uid, t_sym_uid=t_sym_uid)
        return h + self.ffn(self.norm2(h))


class MiniGPT(Module):
    """Decoder-Only Transformer supporting learned pos_emb or Llama-style RoPE."""

    def __init__(self, vocab_size: int, seq_len: int, dim: int, n_layers: int,
                 n_heads: int, hidden_dim: int, use_rope: bool = False,
                 rope_theta: float = 10000.0, rng: Optional[np.random.Generator] = None):
        rng = rng or np.random.default_rng(42)
        self.seq_len = seq_len
        self.head_dim = dim // n_heads
        self.use_rope = use_rope
        self.rope_theta = rope_theta
        self.tok_emb = Embedding(vocab_size, dim, name="tok_emb", rng=rng, init_std=0.05)
        self.pos_emb: Optional[Parameter] = (
            None if use_rope
            else Parameter("pos_emb", (rng.standard_normal((seq_len, dim)) * 0.05).astype(np.float32))
        )
        self.blocks = [
            TransformerBlock(dim, n_heads, hidden_dim, name=f"block{i}", rng=rng)
            for i in range(n_layers)
        ]
        self.norm_f = RMSNorm(dim, name="norm_f")
        self.lm_head = Linear(dim, vocab_size, bias=False, name="lm_head",
                              rng=rng, init_std=1.0 / math.sqrt(dim))

    def parameters(self) -> list[Parameter]:
        out = self.tok_emb.parameters()
        if self.pos_emb is not None:
            out.append(self.pos_emb)
        for blk in self.blocks:
            out.extend(blk.parameters())
        out.extend(self.norm_f.parameters())
        out.extend(self.lm_head.parameters())
        return out

    def forward(self, token_ids: ag.Var) -> ag.Var:
        x = self.tok_emb(token_ids)
        rope_cos = rope_sin = None
        if self.use_rope:
            rope_cos, rope_sin = nn.rope_sincos_table(
                token_ids.tape.graph, self.seq_len, self.head_dim, theta=self.rope_theta
            )
        elif self.pos_emb is not None:
            x = x + self.pos_emb.bind(token_ids.tape)
        for blk in self.blocks:
            x = blk(x, rope_cos=rope_cos, rope_sin=rope_sin)
        return self.lm_head(self.norm_f(x))


class MaxPool2d(Module):
    def __init__(self, kernel_size: int | tuple[int, int],
                 stride: Optional[int | tuple[int, int]] = None,
                 padding: int | tuple[int, int] = 0):
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: ag.Var) -> ag.Var:
        return ag.maxpool2d(x, self.kernel_size, stride=self.stride, padding=self.padding)


class Sequential(Module):
    def __init__(self, *layers: Module):
        self.layers = list(layers)

    def parameters(self) -> list[Parameter]:
        out: list[Parameter] = []
        for layer in self.layers:
            out.extend(layer.parameters())
        return out

    def forward(self, x: ag.Var) -> ag.Var:
        for layer in self.layers:
            x = layer(x)
        return x


class AvgPool2d(Module):
    def __init__(self, kernel_size: int | tuple[int, int],
                 stride: Optional[int | tuple[int, int]] = None,
                 padding: int | tuple[int, int] = 0,
                 count_include_pad: bool = True, name: str = "avgpool2d"):
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.count_include_pad = count_include_pad
        self.name = name

    def forward(self, x: ag.Var) -> ag.Var:
        return ag.avgpool2d(x, self.kernel_size, self.stride, self.padding,
                            self.count_include_pad, name=self.name)
