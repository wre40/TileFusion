import math

from .. import _tilefusion as _C
from .._tilefusion import Tensor
from . import functional
from .linear import Linear
from .module import Module

__all__ = ["MultiHeadAttention", "RotaryEmbedding"]


class RotaryEmbedding(Module):
    """Precomputed [seq_len, head_dim // 2] cosine/sine tables for RoPE."""

    def __init__(
        self, seq_len: int, head_dim: int, base: float = 10000.0, device: str | _C.device = "cpu"
    ) -> None:
        super().__init__()
        if seq_len <= 0 or head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError("RotaryEmbedding requires positive seq_len and even head_dim")
        half = head_dim // 2
        inv_freq = [base ** (-2.0 * i / head_dim) for i in range(half)]
        cos_rows = [[math.cos(pos * f) for f in inv_freq] for pos in range(seq_len)]
        sin_rows = [[math.sin(pos * f) for f in inv_freq] for pos in range(seq_len)]
        self.cos = _C.tensor(cos_rows, device=device)
        self.sin = _C.tensor(sin_rows, device=device)

    def forward(self, x: Tensor) -> Tensor:
        return functional.rope(x, self.cos, self.sin)


class MultiHeadAttention(Module):
    """Multi-head self-attention on 3D [B, S, embed_dim] inputs with optional RoPE."""

    def __init__(
        self, embed_dim: int, num_heads: int, *, causal: bool = True,
        bias: bool = False, device: str | _C.device = "cpu",
    ) -> None:
        super().__init__()
        if embed_dim <= 0 or num_heads <= 0 or embed_dim % num_heads != 0:
            raise ValueError("MultiHeadAttention requires positive num_heads dividing embed_dim")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.causal = causal
        self.q_proj = Linear(embed_dim, embed_dim, bias=bias, device=device)
        self.k_proj = Linear(embed_dim, embed_dim, bias=bias, device=device)
        self.v_proj = Linear(embed_dim, embed_dim, bias=bias, device=device)
        self.o_proj = Linear(embed_dim, embed_dim, bias=bias, device=device)

    def forward(
        self, x: Tensor, *, rotary: RotaryEmbedding | None = None
    ) -> Tensor:
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        cos = rotary.cos if rotary is not None else None
        sin = rotary.sin if rotary is not None else None
        out = functional.multi_head_attention(
            q, k, v, self.num_heads, is_causal=self.causal, cos=cos, sin=sin
        )
        return self.o_proj(out)
