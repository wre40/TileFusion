from random import uniform

from .. import _tilefusion as _C
from .._tilefusion import Parameter, Tensor
from . import functional
from .module import Module

__all__ = ["Embedding"]


class Embedding(Module):
    """Lookup table mapping int32 token indices to [N, embedding_dim] rows."""

    def __init__(
        self, num_embeddings: int, embedding_dim: int, device: str | _C.device = "cpu"
    ) -> None:
        super().__init__()
        if num_embeddings <= 0 or embedding_dim <= 0:
            raise ValueError("Embedding requires positive num_embeddings and embedding_dim")
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        bound = embedding_dim ** -0.5
        rows = [[uniform(-bound, bound) for _ in range(embedding_dim)] for _ in range(num_embeddings)]
        self.weight = Parameter(_C.tensor(rows, device=device))

    def forward(self, indices: Tensor) -> Tensor:
        return functional.embedding(self.weight, indices)
