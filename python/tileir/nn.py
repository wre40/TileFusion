"""Thin Python facade over C++ tileir::nn Single-Source-of-Truth operators."""

from __future__ import annotations

from .graph import Graph, Tensor


def _wrap(g: Graph, tid: int, name: str) -> Tensor:
    return Tensor(g, tid, tuple(g._impl.tensor_shape(tid)), name, int(g._impl.tensor_dtype(tid)))


def adamw_uniforms(g: Graph) -> list[int]:
    names = ("adamw.lr", "adamw.beta1", "adamw.one_minus_b1", "adamw.beta2",
             "adamw.one_minus_b2", "adamw.eps", "adamw.wd_factor",
             "adamw.bc1_inv", "adamw.bc2_inv")
    return [g.uniform(n) for n in names]


def adamw_step_dict(step_1based: int, lr: float = 1e-2, beta1: float = 0.9,
                    beta2: float = 0.999, eps: float = 1e-8,
                    wd: float = 0.0) -> dict[str, float]:
    t = float(step_1based)
    return {
        "adamw.lr": lr,
        "adamw.beta1": beta1,
        "adamw.one_minus_b1": 1.0 - beta1,
        "adamw.beta2": beta2,
        "adamw.one_minus_b2": 1.0 - beta2,
        "adamw.eps": eps,
        "adamw.wd_factor": 1.0 - lr * wd,
        "adamw.bc1_inv": 1.0 / (1.0 - beta1 ** t),
        "adamw.bc2_inv": 1.0 / (1.0 - beta2 ** t),
    }


def scale(g: Graph, x: Tensor, factor: float, name: str = "scale") -> Tensor:
    return _wrap(g, g._impl.nn_scale(name, x.id, float(factor)), name + "_out")


def exp_tensor(g: Graph, x: Tensor, name: str = "exp") -> Tensor:
    return _wrap(g, g._impl.nn_exp(name, x.id), name + "_out")


def bias_add(g: Graph, x: Tensor, bias: Tensor, name: str = "bias_add") -> Tensor:
    return _wrap(g, g._impl.nn_bias_add(name, x.id, bias.id), name + "_out")


def relu(g: Graph, x: Tensor, name: str = "relu") -> Tensor:
    return _wrap(g, g._impl.nn_relu(name, x.id), name + "_out")


def relu_grad(g: Graph, z: Tensor, dy: Tensor, name: str = "relu_grad") -> Tensor:
    return _wrap(g, g._impl.nn_relu_grad(name, z.id, dy.id), name + "_out")


def silu(g: Graph, x: Tensor, name: str = "silu") -> Tensor:
    return _wrap(g, g._impl.nn_silu(name, x.id), name + "_out")


def silu_grad(g: Graph, x: Tensor, dy: Tensor, name: str = "silu_grad") -> Tensor:
    return _wrap(g, g._impl.nn_silu_grad(name, x.id, dy.id), name + "_out")


def embedding(g: Graph, table: Tensor, indices: Tensor, name: str = "embedding") -> Tensor:
    return _wrap(g, g._impl.nn_embedding(name, table.id, indices.id), name + "_out")


def embedding_grad(g: Graph, dy: Tensor, indices: Tensor, vocab_size: int,
                   name: str = "embedding_grad") -> Tensor:
    return _wrap(g, g._impl.nn_embedding_grad(name, dy.id, indices.id, int(vocab_size)), name + "_out")


def rmsnorm(g: Graph, x: Tensor, weight: Tensor, eps: float = 1e-5,
            name: str = "rmsnorm") -> tuple[Tensor, Tensor]:
    y, inv = g._impl.nn_rmsnorm(name, x.id, weight.id, float(eps))
    return _wrap(g, y, name + "_out"), _wrap(g, inv, name + "_inv2d")


def rmsnorm_grad(g: Graph, x: Tensor, weight: Tensor, inv_rms_2d: Tensor, dy: Tensor,
                 name: str = "rmsnorm_grad") -> tuple[Tensor, Tensor]:
    dx, dw = g._impl.nn_rmsnorm_grad(name, x.id, weight.id, inv_rms_2d.id, dy.id)
    return _wrap(g, dx, name + "_dx"), _wrap(g, dw, name + "_dw")


def causal_softmax(g: Graph, scores: Tensor, scale_factor: float = 1.0,
                   name: str = "causal_softmax") -> Tensor:
    return _wrap(g, g._impl.nn_causal_softmax(name, scores.id, float(scale_factor)), name + "_probs")


def causal_softmax_grad(g: Graph, probs: Tensor, dy: Tensor, scale_factor: float = 1.0,
                        name: str = "causal_softmax_grad") -> Tensor:
    return _wrap(g, g._impl.nn_causal_softmax_grad(name, probs.id, dy.id, float(scale_factor)), name + "_out")


def cross_entropy_loss(g: Graph, logits: Tensor, targets: Tensor, loss_out: Tensor,
                       name: str = "ce_loss") -> tuple[Tensor, Tensor]:
    loss_tid, probs_tid = g._impl.nn_cross_entropy_loss(name, logits.id, targets.id, loss_out.id)
    return _wrap(g, loss_tid, loss_out.name), _wrap(g, probs_tid, name + "_probs")


def cross_entropy_grad(g: Graph, probs: Tensor, targets: Tensor, orig_shape: tuple[int, ...],
                       name: str = "ce_grad") -> Tensor:
    tid = g._impl.nn_cross_entropy_grad(name, probs.id, targets.id, [int(d) for d in orig_shape])
    return _wrap(g, tid, name + "_out")


def mse_loss(g: Graph, pred: Tensor, target: Tensor, loss_out: Tensor,
             name: str = "mse_loss") -> Tensor:
    return _wrap(g, g._impl.nn_mse_loss(name, pred.id, target.id, loss_out.id), loss_out.name)


def mse_grad(g: Graph, pred: Tensor, target: Tensor, name: str = "mse_grad") -> Tensor:
    return _wrap(g, g._impl.nn_mse_grad(name, pred.id, target.id), name + "_out")


def adamw_update(g: Graph, param: Tensor, grad: Tensor, m: Tensor, v: Tensor,
                 uni_ids: list[int], name: str = "adamw") -> None:
    g._impl.nn_adamw_update(name, param.id, grad.id, m.id, v.id, [int(u) for u in uni_ids])


def rope_sincos_table(g: Graph, max_seq: int, head_dim: int, theta: float = 10000.0,
                      name: str = "rope_table") -> tuple[Tensor, Tensor]:
    c, s = g._impl.nn_rope_sincos_table(name, int(max_seq), int(head_dim), float(theta))
    return _wrap(g, c, name + "_cos"), _wrap(g, s, name + "_sin")


def rope(g: Graph, x: Tensor, cos_table: Tensor, sin_table: Tensor,
         pos_offset_uid: int = -1, t_sym_uid: int = -1, inverse: bool = False,
         name: str = "rope") -> Tensor:
    tid = g._impl.nn_rope(name, x.id, cos_table.id, sin_table.id,
                          int(pos_offset_uid), int(t_sym_uid), bool(inverse))
    return _wrap(g, tid, name + "_out")
