"""Frontend Optimizer builders using generic TileIR Graph State + Uniforms."""

from typing import Iterable
import numpy as np

from . import nn
from .graph import Graph, Runtime
from .ir import DType
from .module import Parameter


class AdamW:
    """Stateless-Graph AdamW optimizer: emits F32 m/v states and updates F32 Master Weights."""

    def __init__(self, params: Iterable[Parameter], lr: float = 1e-2, beta1: float = 0.9,
                 beta2: float = 0.999, eps: float = 1e-8, weight_decay: float = 1e-2):
        self.params = list(params)
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self._state_names: list[tuple[str, tuple[int, ...]]] = []

    def build_step(self, g: Graph) -> list[int]:
        uni_ids = nn.adamw_uniforms(g)
        self._state_names.clear()
        for p in self.params:
            grad = p.var.grad
            if grad is None:
                continue
            grad_f32 = g.cast(grad, DType.F32)
            m_name = f"adamw.{p.name}.m"
            v_name = f"adamw.{p.name}.v"
            m = g.state(m_name, p.shape, dtype=DType.F32)
            v = g.state(v_name, p.shape, dtype=DType.F32)
            self._state_names.append((m_name, p.shape))
            self._state_names.append((v_name, p.shape))
            nn.adamw_update(g, p.var.tensor, grad_f32, m, v, uni_ids, name=f"adamw_{p.name}")
        return uni_ids

    def init_states(self, rt: Runtime) -> None:
        for name, sh in self._state_names:
            rt.import_state(name, np.zeros(sh, dtype=np.float32))

    def step_uniforms(self, step_1based: int) -> dict[str, float]:
        return nn.adamw_step_dict(
            step_1based,
            lr=self.lr,
            beta1=self.beta1,
            beta2=self.beta2,
            eps=self.eps,
            wd=self.weight_decay,
        )
