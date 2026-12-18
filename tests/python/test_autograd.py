from __future__ import annotations

import math
import random
import pytest

import tilefusion as tf
import tilefusion.nn as nn
import tilefusion.nn.functional as F
import tilefusion.optim as optim
from tilefusion._typing import ConvLayout

_C = tf._tilefusion

_GPU_REQUIRED = pytest.mark.skipif(
    not tf.cuda.is_available(),
    reason="CUDA GPU required",
)


def _rand_list(rng: random.Random, n: int, lo: float = -0.8, hi: float = 0.8) -> list[float]:
    return [rng.uniform(lo, hi) for _ in range(n)]


def _make_f32(vals: list[float], shape: tuple[int, ...], requires_grad: bool = True) -> tf.Tensor:
    t = tf.tensor(vals, dtype=tf.float32, device="cuda").reshape(shape)
    t.requires_grad = requires_grad
    return t


def _flatten(t: tf.Tensor) -> list[float]:
    return t.float().reshape(-1).tolist()


def gradcheck(
    fn,
    inputs: tuple[tf.Tensor, ...],
    *,
    eps: float = 1e-3,
    atol: float = 5e-3,
    rtol: float = 3e-2,
    seed: int = 123,
) -> None:
    """Verify analytical autograd.grad against central finite differences on GPU (f32)."""
    rng = random.Random(seed)
    outs = fn(*inputs)
    out_list = list(outs) if isinstance(outs, (tuple, list)) else [outs]

    weights: list[tf.Tensor] = []
    for o in out_list:
        w = tf.tensor(
            _rand_list(rng, o.numel(), 0.3, 1.1), dtype=tf.float32, device="cuda"
        ).reshape(o.shape)
        weights.append(w)

    def _weighted_scalar(*args) -> tf.Tensor:
        res = fn(*args)
        rl = list(res) if isinstance(res, (tuple, list)) else [res]
        total = None
        for r, w in zip(rl, weights):
            if not r.dtype.is_floating_point:
                continue
            term = (r.float() * w).sum()
            total = term if total is None else (total + term)
        assert total is not None
        return total

    loss = _weighted_scalar(*inputs)
    req_inputs = [inp for inp in inputs if inp.requires_grad]
    ana_grads = tf.autograd.grad(loss, req_inputs, allow_unused=False)

    base_inputs = [inp.detach() for inp in inputs]
    req_idx = 0
    for idx, inp in enumerate(inputs):
        if not inp.requires_grad:
            continue
        ana_grad = ana_grads[req_idx]
        assert ana_grad is not None
        ana = _flatten(ana_grad)
        req_idx += 1

        orig_vals = _flatten(inp)
        num_grad: list[float] = []
        with tf.no_grad():
            for k in range(len(orig_vals)):
                v_p = list(orig_vals)
                v_p[k] = orig_vals[k] + eps
                tp = tf.tensor(v_p, dtype=tf.float32, device="cuda").reshape(inp.shape)
                args_p = list(base_inputs)
                args_p[idx] = tp
                lp = _weighted_scalar(*args_p).item()

                v_m = list(orig_vals)
                v_m[k] = orig_vals[k] - eps
                tm = tf.tensor(v_m, dtype=tf.float32, device="cuda").reshape(inp.shape)
                args_m = list(base_inputs)
                args_m[idx] = tm
                lm = _weighted_scalar(*args_m).item()

                num_grad.append((lp - lm) / (2.0 * eps))

        assert ana == pytest.approx(num_grad, abs=atol, rel=rtol), (
            f"gradcheck mismatch on input {idx}: ana={ana[:8]}, num={num_grad[:8]}"
        )


@_GPU_REQUIRED
def test_gradcheck_unary_and_activations():
    rng = random.Random(101)
    # Positive domain away from zero kinks
    x_pos = _make_f32([rng.uniform(0.35, 1.35) for _ in range(12)], (3, 4))
    # Signed domain away from 0.0 kink (for abs/relu)
    x_signed = _make_f32(
        [(rng.choice([-1.0, 1.0]) * rng.uniform(0.25, 0.9)) for _ in range(12)], (3, 4)
    )

    for fn in (tf.neg, tf.abs, tf.relu, tf.silu, tf.gelu, tf.sin, tf.cos, tf.tanh, tf.sigmoid, tf.erf):
        gradcheck(fn, (x_signed,))

    for fn in (tf.exp, tf.log, tf.sqrt, tf.rsqrt, tf.exp2, tf.log2):
        gradcheck(fn, (x_pos,))

    gate = _make_f32(_rand_list(rng, 12, -0.7, 0.7), (3, 4))
    up = _make_f32(_rand_list(rng, 12, -0.7, 0.7), (3, 4))
    gradcheck(lambda g, u: tf.swiglu(g, u), (gate, up))


@_GPU_REQUIRED
def test_gradcheck_binary_broadcast_where_clamp_fma_cast():
    rng = random.Random(202)
    a = _make_f32([rng.uniform(0.4, 1.3) for _ in range(12)], (3, 4))
    b = _make_f32([rng.uniform(0.4, 1.3) for _ in range(12)], (3, 4))
    a_bc = _make_f32([rng.uniform(0.4, 1.2) for _ in range(3)], (3, 1))
    b_bc = _make_f32([rng.uniform(0.4, 1.2) for _ in range(4)], (1, 4))

    for fn in (tf.add, tf.sub, tf.mul, tf.div, tf.pow):
        gradcheck(fn, (a, b))
        gradcheck(fn, (a_bc, b_bc))

    # Avoid a == b kinks for maximum/minimum
    a_sep = _make_f32([0.2 + 0.1 * i for i in range(6)], (2, 3))
    b_sep = _make_f32([0.5 - 0.08 * i for i in range(6)], (2, 3))
    gradcheck(tf.maximum, (a_sep, b_sep))
    gradcheck(tf.minimum, (a_sep, b_sep))

    # Tensor-scalar and scalar-tensor variants
    gradcheck(lambda x: tf.add(x, 1.5), (a,))
    gradcheck(lambda x: tf.sub(2.0, x), (a,))
    gradcheck(lambda x: tf.mul(x, -0.7), (a,))
    gradcheck(lambda x: tf.div(1.2, x), (a,))
    gradcheck(lambda x: tf.pow(x, 1.7), (a,))

    # where (tensor-tensor and tensor-scalar)
    cond = tf.tensor([True, False, True, False, True, False], dtype=tf.bool, device="cuda").reshape((2, 3))
    gradcheck(lambda x, y: tf.where(cond, x, y), (a_sep, b_sep))
    gradcheck(lambda x: tf.where(cond, x, 0.5), (a_sep,))
    gradcheck(lambda x: tf.where(cond, -0.25, x), (b_sep,))

    # clamp away from bounds
    x_cl = _make_f32([-0.8, -0.2, 0.1, 0.4, 0.8, -0.6], (2, 3))
    gradcheck(lambda x: tf.clamp(x, -0.45, 0.45), (x_cl,))

    # fma
    c = _make_f32(_rand_list(rng, 12, -0.6, 0.6), (3, 4))
    gradcheck(lambda x, y, z: tf.fma(x, y, z), (a, b, c))

    # cast preserves exact grad modulo precision (f32 -> f64 -> f32)
    gradcheck(lambda x: tf.cast(tf.cast(x, tf.float64), tf.float32), (a,))
    x_bf = a.bfloat16().detach()
    x_bf.requires_grad = True
    y_bf = x_bf.float() * 2.0
    y_bf.sum().backward()
    assert x_bf.grad is not None and x_bf.grad.dtype == tf.bfloat16
    assert _flatten(x_bf.grad) == pytest.approx([2.0] * 12, abs=1e-2)


@_GPU_REQUIRED
def test_gradcheck_views_slice_cat_stack_split():
    rng = random.Random(303)
    x = _make_f32(_rand_list(rng, 24, -0.7, 0.7), (2, 3, 4))

    gradcheck(lambda t: t.reshape((6, 4)), (x,))
    gradcheck(lambda t: t.transpose(0, 2), (x,))
    gradcheck(lambda t: t.permute((2, 0, 1)), (x,))
    gradcheck(lambda t: t.unsqueeze(1).squeeze(1), (x,))
    gradcheck(lambda t: t[:, 1:3, ::2], (x,))

    x_small = _make_f32(_rand_list(rng, 4, -0.7, 0.7), (1, 4))
    gradcheck(lambda t: tf.broadcast_to(t, (3, 4)), (x_small,))

    p1 = _make_f32(_rand_list(rng, 6, -0.7, 0.7), (2, 3))
    p2 = _make_f32(_rand_list(rng, 9, -0.7, 0.7), (3, 3))
    gradcheck(lambda a, b: tf.cat([a, b], dim=0), (p1, p2))

    s1 = _make_f32(_rand_list(rng, 6, -0.7, 0.7), (2, 3))
    s2 = _make_f32(_rand_list(rng, 6, -0.7, 0.7), (2, 3))
    gradcheck(lambda a, b: tf.stack([a, b], dim=1), (s1, s2))

    # split & chunk: downstream loss uses subsets / scaled parts
    x2 = _make_f32(_rand_list(rng, 12, -0.7, 0.7), (2, 6))
    gradcheck(
        lambda t: (tf.split(t, [2, 4], dim=1)[0] * 1.5, tf.split(t, [2, 4], dim=1)[1] * -0.5),
        (x2,),
    )
    gradcheck(
        lambda t: (tf.chunk(t, 3, dim=1)[0], tf.chunk(t, 3, dim=1)[2] * 2.0),
        (x2,),
    )


@_GPU_REQUIRED
def test_gradcheck_reductions_and_indexing():
    rng = random.Random(404)
    x = _make_f32([rng.uniform(0.35, 1.25) for _ in range(24)], (2, 3, 4))

    for keep in (False, True):
        gradcheck(lambda t, k=keep: tf.sum(t, dim=1, keepdim=k), (x,))
        gradcheck(lambda t, k=keep: tf.sum(t, dim=(0, 2), keepdim=k), (x,))
        gradcheck(lambda t, k=keep: tf.mean(t, dim=-1, keepdim=k), (x,))
        gradcheck(lambda t, k=keep: tf.prod(t, dim=1, keepdim=k), (x,))
    gradcheck(lambda t: tf.sum(t), (x,))
    gradcheck(lambda t: tf.mean(t), (x,))
    gradcheck(lambda t: tf.prod(t), (_make_f32([0.8, 1.1, 0.9, 1.2, 0.7, 1.3], (2, 3)),))

    # Unique elements per row so max/min have no tie ambiguity
    x_uniq = _make_f32([0.1 * i - 0.5 for i in range(12)], (3, 4))
    gradcheck(lambda t: tf.max(t, dim=1, keepdim=False), (x_uniq,))
    gradcheck(lambda t: tf.min(t, dim=0, keepdim=True), (x_uniq,))
    gradcheck(lambda t: tf.max(t), (x_uniq,))

    # gather (repeated indices test gradient accumulation)
    table = _make_f32(_rand_list(rng, 12, -0.8, 0.8), (4, 3))
    idx_g = tf.tensor([0, 2, 2, 1], dtype=tf.int64, device="cuda").reshape((2, 2))
    gradcheck(lambda t: tf.gather(t, 0, tf.tensor([[0, 2, 0], [1, 1, 3]], dtype=tf.int64, device="cuda")), (table,))

    # embedding(indices, weight) with repeated token ids
    emb_w = _make_f32(_rand_list(rng, 20, -0.8, 0.8), (5, 4))
    gradcheck(lambda w: tf.embedding(idx_g, w), (emb_w,))

    # scatter_add(base, dim, index, updates) with repeated destination indices (1D & 2D index)
    base = _make_f32(_rand_list(rng, 12, -0.5, 0.5), (4, 3))
    upd1 = _make_f32(_rand_list(rng, 9, -0.5, 0.5), (3, 3))
    idx_sc1 = tf.tensor([0, 3, 0], dtype=tf.int64, device="cuda")
    gradcheck(lambda b, u: tf.scatter_add(b, 0, idx_sc1, u), (base, upd1))
    upd2 = _make_f32(_rand_list(rng, 12, -0.5, 0.5), (2, 2, 3))
    idx_sc2 = tf.tensor([[0, 1], [1, 3]], dtype=tf.int64, device="cuda")
    gradcheck(lambda b, u: tf.scatter_add(b, 0, idx_sc2, u), (base, upd2))


@_GPU_REQUIRED
def test_gradcheck_linalg_and_nn():
    rng = random.Random(505)

    # matmul 2D & 3D
    a2 = _make_f32(_rand_list(rng, 12, -0.7, 0.7), (3, 4))
    b2 = _make_f32(_rand_list(rng, 20, -0.7, 0.7), (4, 5))
    gradcheck(lambda x, y: tf.matmul(x, y), (a2, b2))

    a3 = _make_f32(_rand_list(rng, 24, -0.6, 0.6), (2, 3, 4))
    b3 = _make_f32(_rand_list(rng, 40, -0.6, 0.6), (2, 4, 5))
    gradcheck(lambda x, y: tf.matmul(x, y), (a3, b3))

    # linear 2D & 3D with and without bias
    w_lin = _make_f32(_rand_list(rng, 20, -0.6, 0.6), (5, 4))
    b_lin = _make_f32(_rand_list(rng, 5, -0.5, 0.5), (5,))
    gradcheck(lambda x, w, b: tf.linear(x, w, b), (a2, w_lin, b_lin))
    gradcheck(lambda x, w: tf.linear(x, w), (a3, w_lin))

    # rms_norm with & without weight
    x_rn = _make_f32(_rand_list(rng, 24, -0.9, 0.9), (2, 3, 4))
    w_rn = _make_f32([rng.uniform(0.7, 1.3) for _ in range(4)], (4,))
    gradcheck(lambda x, w: tf.rms_norm(x, w, eps=1e-5), (x_rn, w_rn))
    gradcheck(lambda x: tf.rms_norm(x, None, eps=1e-5), (x_rn,))

    # layer_norm with weight & bias and without bias
    b_ln = _make_f32(_rand_list(rng, 4, -0.4, 0.4), (4,))
    gradcheck(lambda x, w, b: tf.layer_norm(x, w, b, eps=1e-5), (x_rn, w_rn, b_ln))
    gradcheck(lambda x, w: tf.layer_norm(x, w, None, eps=1e-5), (x_rn, w_rn))

    # softmax & log_softmax along different dims
    x_sm = _make_f32(_rand_list(rng, 12, -0.9, 0.9), (3, 4))
    gradcheck(lambda x: tf.softmax(x, dim=-1), (x_sm,))
    gradcheck(lambda x: tf.softmax(x, dim=0), (x_sm,))
    gradcheck(lambda x: F.log_softmax(x, dim=-1), (x_sm,))

    # rope (bshd interleaved=False/True, and bhsd with positions)
    x_rope = _make_f32(_rand_list(rng, 32, -0.7, 0.7), (1, 4, 2, 4))
    cos = tf.tensor([math.cos(0.3 * s + d) for s in range(4) for d in range(2)], dtype=tf.float32, device="cuda").reshape((4, 2))
    sin = tf.tensor([math.sin(0.3 * s + d) for s in range(4) for d in range(2)], dtype=tf.float32, device="cuda").reshape((4, 2))
    gradcheck(lambda x: tf.rope(x, cos, sin, layout="bshd", interleaved=False), (x_rope,))
    gradcheck(lambda x: tf.rope(x, cos, sin, layout="bshd", interleaved=True), (x_rope,))
    x_bhsd = _make_f32(_rand_list(rng, 32, -0.7, 0.7), (1, 2, 4, 4))
    pos = tf.tensor([[3, 1, 2, 0]], dtype=tf.int64, device="cuda")
    gradcheck(lambda x: tf.rope(x, cos, sin, layout="bhsd", interleaved=False, positions=pos), (x_bhsd,))

    # scaled_dot_product_attention (causal & GQA Hq=2, Hkv=1)
    q = _make_f32(_rand_list(rng, 1 * 4 * 2 * 4, -0.5, 0.5), (1, 4, 2, 4))
    k = _make_f32(_rand_list(rng, 1 * 4 * 1 * 4, -0.5, 0.5), (1, 4, 1, 4))
    v = _make_f32(_rand_list(rng, 1 * 4 * 1 * 4, -0.5, 0.5), (1, 4, 1, 4))
    gradcheck(
        lambda qq, kk, vv: tf.scaled_dot_product_attention(qq, kk, vv, is_causal=True, layout="bshd"),
        (q, k, v),
        atol=8e-3,
        rtol=4e-2,
    )

    # cross_entropy (mean, sum, none + ignore_index + label_smoothing)
    logits = _make_f32(_rand_list(rng, 20, -0.8, 0.8), (4, 5))
    targets = tf.tensor([1, -100, 3, 0], dtype=tf.int64, device="cuda")
    gradcheck(
        lambda z: tf.cross_entropy(z, targets, reduction="mean", ignore_index=-100, label_smoothing=0.1),
        (logits,),
    )
    gradcheck(
        lambda z: tf.cross_entropy(z, targets, reduction="sum", ignore_index=-100, label_smoothing=0.0),
        (logits,),
    )
    gradcheck(
        lambda z: tf.cross_entropy(z, targets, reduction="none", ignore_index=-100, label_smoothing=0.0),
        (logits,),
    )

    # topk values VJP (gcd(7, 10) == 1 ensures 10 distinct values with zero ties)
    x_tk = _make_f32([0.13 * ((i * 7 + 3) % 10) - 0.5 for i in range(10)], (2, 5))
    gradcheck(lambda x: tf.topk(x, k=2, dim=-1)[0], (x_tk,))


@_GPU_REQUIRED
def test_autograd_mechanics_dag_guards_and_modes():
    # Diamond DAG accumulation: loss = sum((a + b) * (a * b)) = sum(a^2 * b + a * b^2)
    # dloss/da = 2*a*b + b^2, dloss/db = a^2 + 2*a*b
    a = tf.tensor([2.0, -1.5, 3.0], dtype=tf.float32, device="cuda")
    b = tf.tensor([0.5, 4.0, -2.0], dtype=tf.float32, device="cuda")
    a.requires_grad = True
    b.requires_grad = True
    assert a.is_leaf and a.grad_fn is None

    y = a + b
    z = a * b
    loss = (y * z).sum()
    assert not y.is_leaf and y.grad_fn == "BinaryBackward"
    assert not loss.is_leaf and loss.grad_fn == "SumBackward"

    loss.backward(retain_graph=True)
    assert a.grad is not None and b.grad is not None
    assert _flatten(a.grad) == pytest.approx([2 * 2 * 0.5 + 0.25, 2 * (-1.5) * 4 + 16, 2 * 3 * (-2) + 4], abs=1e-5)
    assert _flatten(b.grad) == pytest.approx([4 + 2 * 2 * 0.5, 2.25 + 2 * (-1.5) * 4, 9 + 2 * 3 * (-2)], abs=1e-5)

    # retain_graph=True allowed a second backward accumulating 2x grads
    loss.backward(retain_graph=False)
    assert a.grad is not None
    assert _flatten(a.grad) == pytest.approx([4.5, 8.0, -16.0], abs=1e-5)

    # zero_grad_ in-place vs set_to_none=True
    ptr_before = a.grad.data_ptr()
    a.zero_grad_(set_to_none=False)
    assert a.grad is not None and a.grad.data_ptr() == ptr_before
    assert _flatten(a.grad) == pytest.approx([0.0, 0.0, 0.0])
    a.zero_grad_(set_to_none=True)
    assert a.grad is None

    # Checked requires_grad setters
    iv = tf.tensor([1, 2, 3], dtype=tf.int32, device="cuda")
    with pytest.raises(RuntimeError):
        iv.requires_grad = True
    non_leaf = a * 2.0
    with pytest.raises(RuntimeError):
        non_leaf.requires_grad = False

    # detach breaks graph
    d = non_leaf.detach()
    assert d.is_leaf and not d.requires_grad and d.grad_fn is None
    (d * a).sum().backward()
    assert _flatten(a.grad) == pytest.approx(_flatten(d), abs=1e-5)

    # Leaf in-place guard outside no_grad vs allowed inside no_grad
    with pytest.raises(RuntimeError):
        a.add_(1.0)
    with tf.no_grad():
        a.add_(1.0)
    assert _flatten(a) == pytest.approx([3.0, -0.5, 4.0])

    # no_grad / enable_grad nesting and decorators (decorator must not mutate global mode!)
    assert tf.is_grad_enabled() is True

    @tf.set_grad_enabled(False)
    def infer_fn(t):
        return t * 3.0

    @tf.no_grad()
    def nograd_fn(t):
        return t + 1.0

    assert tf.is_grad_enabled() is True
    assert not infer_fn(a).requires_grad
    assert not nograd_fn(a).requires_grad
    with tf.no_grad():
        assert tf.is_grad_enabled() is False
        assert not (a * 2.0).requires_grad
        with tf.enable_grad():
            assert tf.is_grad_enabled() is True
            assert (a * 2.0).requires_grad
        assert tf.is_grad_enabled() is False
    assert tf.is_grad_enabled() is True

    tf.set_grad_enabled(False)
    assert tf.is_grad_enabled() is False
    tf.set_grad_enabled(True)
    assert tf.is_grad_enabled() is True

    # allow_unused in autograd.grad
    unused = tf.tensor([5.0], dtype=tf.float32, device="cuda")
    unused.requires_grad = True
    with pytest.raises(RuntimeError):
        tf.autograd.grad(a * 2.0, [a, unused], grad_outputs=tf.ones_like(a), allow_unused=False)
    ga, gu = tf.autograd.grad(a * 2.0, [a, unused], grad_outputs=tf.ones_like(a), allow_unused=True)
    assert ga is not None and _flatten(ga) == pytest.approx([2.0, 2.0, 2.0])
    assert gu is None


class _MiniTransformerBlock(nn.Module):
    def __init__(self, dim: int = 8, num_heads: int = 2, dtype=tf.float32):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.RMSNorm(dim, eps=1e-5, device="cuda", dtype=dtype)
        self.q_proj = nn.Linear(dim, dim, bias=False, device="cuda", dtype=dtype)
        self.k_proj = nn.Linear(dim, dim, bias=False, device="cuda", dtype=dtype)
        self.v_proj = nn.Linear(dim, dim, bias=False, device="cuda", dtype=dtype)
        self.o_proj = nn.Linear(dim, dim, bias=True, device="cuda", dtype=dtype)
        self.norm2 = nn.RMSNorm(dim, eps=1e-5, device="cuda", dtype=dtype)
        self.w_gate = nn.Linear(dim, dim * 2, bias=False, device="cuda", dtype=dtype)
        self.w_up = nn.Linear(dim, dim * 2, bias=False, device="cuda", dtype=dtype)
        self.w_down = nn.Linear(dim * 2, dim, bias=False, device="cuda", dtype=dtype)

    def forward(self, x: tf.Tensor) -> tf.Tensor:
        b, s, d = x.shape[0], x.shape[1], x.shape[2]
        h = self.norm1(x)
        q = self.q_proj(h).reshape((b, s, self.num_heads, self.head_dim))
        k = self.k_proj(h).reshape((b, s, self.num_heads, self.head_dim))
        v = self.v_proj(h).reshape((b, s, self.num_heads, self.head_dim))
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, layout="bshd")
        x = x + self.o_proj(attn.reshape((b, s, d)))
        h2 = self.norm2(x)
        return x + self.w_down(F.swiglu(self.w_gate(h2), self.w_up(h2)))


@_GPU_REQUIRED
def test_eager_vs_compiled_training_parity_adamw_muon_and_dynamic():
    rng = random.Random(606)

    # 1. AdamW(fused_bucket=True) Case A + Case B + Dynamic shapes in float32
    def _make_pair(dtype=tf.float32):
        m_eager = _MiniTransformerBlock(dim=8, num_heads=2, dtype=dtype)
        m_comp = _MiniTransformerBlock(dim=8, num_heads=2, dtype=dtype)
        m_comp.load_state_dict(m_eager.state_dict())
        return m_eager, m_comp

    m_e, m_c = _make_pair(tf.float32)
    opt_e = optim.AdamW(m_e.parameters(), lr=5e-3, fused_bucket=True)
    opt_c = optim.AdamW(m_c.parameters(), lr=5e-3, fused_bucket=True)
    # Pre-allocate bucket .grad slices cleanly (Case A)
    opt_e.zero_grad(set_to_none=False)
    opt_c.zero_grad(set_to_none=False)

    @tf.compile(dynamic={"x": (0, 1)})
    def compiled_step(x: tf.Tensor) -> tf.Tensor:
        out = m_c(x)
        loss = (out ** 2).mean(dim=-1).sum()
        loss.backward()
        return loss

    # Dynamic (B, S) across steps while keeping compile_count == 1!
    for step_idx, (bs, seq) in enumerate([(2, 4), (3, 5), (2, 6)]):
        xv = _rand_list(rng, bs * seq * 8, -0.5, 0.5)
        x_in = tf.tensor(xv, dtype=tf.float32, device="cuda").reshape((bs, seq, 8))

        loss_e = (m_e(x_in) ** 2).mean(dim=-1).sum()
        loss_e.backward()

        loss_c = compiled_step(x_in)
        assert loss_c.item() == pytest.approx(loss_e.item(), abs=1e-4)

        for pe, pc in zip(m_e.parameters(), m_c.parameters()):
            assert pe.grad is not None and pc.grad is not None
            assert _flatten(pc.grad) == pytest.approx(_flatten(pe.grad), abs=2e-4)

        opt_e.step()
        opt_c.step()
        opt_e.zero_grad(set_to_none=False)
        opt_c.zero_grad(set_to_none=False)

    assert compiled_step.compile_count() == 1
    for pe, pc in zip(m_e.parameters(), m_c.parameters()):
        assert _flatten(pc) == pytest.approx(_flatten(pe), abs=3e-4)

    # Also verify cross_entropy dynamic training parity along dynamic seq axis with tgt
    @tf.compile(dynamic={"x": 1, "tgt": 0})
    def compiled_ce_step(x: tf.Tensor, tgt: tf.Tensor) -> tf.Tensor:
        logits = m_c(x).reshape((-1, 8))
        loss = tf.cross_entropy(logits, tgt, reduction="mean")
        loss.backward()
        return loss

    for seq in (4, 5, 6):
        xv = _rand_list(rng, seq * 8, -0.5, 0.5)
        tv = [rng.randrange(8) for _ in range(seq)]
        x_in = tf.tensor(xv, dtype=tf.float32, device="cuda").reshape((1, seq, 8))
        tgt = tf.tensor(tv, dtype=tf.int64, device="cuda")

        loss_e = tf.cross_entropy(m_e(x_in).reshape((-1, 8)), tgt, reduction="mean")
        loss_e.backward()
        loss_c = compiled_ce_step(x_in, tgt)
        assert loss_c.item() == pytest.approx(loss_e.item(), abs=1e-4)
        for pe, pc in zip(m_e.parameters(), m_c.parameters()):
            assert _flatten(pc.grad) == pytest.approx(_flatten(pe.grad), abs=2e-4)
        opt_e.step()
        opt_c.step()
        opt_e.zero_grad(set_to_none=False)
        opt_c.zero_grad(set_to_none=False)
    assert compiled_ce_step.compile_count() == 1

    # 2. Non-bucketed Case B (grad == None initially)
    lin_e = nn.Linear(8, 4, bias=True, device="cuda", dtype=tf.float32)
    lin_c = nn.Linear(8, 4, bias=True, device="cuda", dtype=tf.float32)
    lin_c.load_state_dict(lin_e.state_dict())

    @tf.compile(dynamic=False)
    def step_case_b(x: tf.Tensor) -> tf.Tensor:
        loss = F.silu(lin_c(x)).sum()
        loss.backward()
        return loss

    for _ in range(2):
        assert lin_c.weight.grad is None and lin_c.bias.grad is None
        x_b = tf.tensor(_rand_list(rng, 2 * 8, -0.5, 0.5), dtype=tf.float32, device="cuda").reshape((2, 8))
        le = F.silu(lin_e(x_b)).sum()
        le.backward()
        lc = step_case_b(x_b)
        assert lc.item() == pytest.approx(le.item(), abs=1e-4)
        assert lin_c.weight.grad is not None and lin_c.bias.grad is not None
        assert _flatten(lin_c.weight.grad) == pytest.approx(_flatten(lin_e.weight.grad), abs=1e-4)
        assert _flatten(lin_c.bias.grad) == pytest.approx(_flatten(lin_e.bias.grad), abs=1e-4)
        lin_e.zero_grad(set_to_none=True)
        lin_c.zero_grad(set_to_none=True)
    assert step_case_b.compile_count() == 1

    # 3. Muon(fused_bucket=True, master_dtype="float32") in bf16 (BatchedMuonBucket + FlatParamBucket)
    me_bf, mc_bf = _make_pair(tf.bfloat16)
    opt_me = optim.Muon(me_bf.parameters(), lr=1e-2, master_dtype="float32", fused_bucket=True)
    opt_mc = optim.Muon(mc_bf.parameters(), lr=1e-2, master_dtype="float32", fused_bucket=True)
    assert any(isinstance(b, optim.BatchedMuonBucket) for b in opt_mc._buckets)
    assert any(isinstance(b, optim.FlatParamBucket) for b in opt_mc._buckets)
    opt_me.zero_grad(set_to_none=False)
    opt_mc.zero_grad(set_to_none=False)

    @tf.compile(dynamic=False)
    def step_muon(x: tf.Tensor) -> tf.Tensor:
        loss = (mc_bf(x).float() ** 2).mean()
        loss.backward()
        return loss

    for _ in range(2):
        xm = tf.tensor(_rand_list(rng, 2 * 4 * 8, -0.4, 0.4), dtype=tf.float32, device="cuda").reshape((2, 4, 8)).bfloat16()
        lm_e = (me_bf(xm).float() ** 2).mean()
        lm_e.backward()
        lm_c = step_muon(xm)
        assert lm_c.item() == pytest.approx(lm_e.item(), abs=1e-2)
        opt_me.step()
        opt_mc.step()
        opt_me.zero_grad(set_to_none=False)
        opt_mc.zero_grad(set_to_none=False)

    assert step_muon.compile_count() == 1
    for pe, pc in zip(me_bf.parameters(), mc_bf.parameters()):
        assert _flatten(pc) == pytest.approx(_flatten(pe), abs=3e-2)


class _ResMLPStack(nn.Module):
    def __init__(self, depth: int = 8, width: int = 128):
        super().__init__()
        self.layers = [nn.Linear(width, width, bias=False, device="cuda", dtype=tf.float32) for _ in range(depth)]
        for i, l in enumerate(self.layers):
            self.add_module(f"layer_{i}", l)
        self.norms = [nn.RMSNorm(width, device="cuda", dtype=tf.float32) for _ in range(depth)]
        for i, n in enumerate(self.norms):
            self.add_module(f"norm_{i}", n)

    def forward_block(self, idx: int, h: tf.Tensor) -> tf.Tensor:
        return h + F.silu(self.layers[idx](self.norms[idx](h)))

    def forward(self, x: tf.Tensor, use_ckpt: bool = False) -> tf.Tensor:
        h = x
        for i in range(len(self.layers)):
            if use_ckpt:
                h = tf.checkpoint(lambda t, idx=i: self.forward_block(idx, t), h)
            else:
                h = self.forward_block(i, h)
        return h


@_GPU_REQUIRED
def test_checkpoint_parity_compiled_and_memory_reduction():
    rng = random.Random(707)

    # 1. Eager gradient parity + closure-captured nn.Parameters + CUDA memory reduction
    m_base = _ResMLPStack(depth=8, width=128)
    m_ckpt = _ResMLPStack(depth=8, width=128)
    m_ckpt.load_state_dict(m_base.state_dict())

    x_vals = _rand_list(rng, 32 * 128, -0.3, 0.3)
    x_base = _make_f32(x_vals, (32, 128), requires_grad=True)
    x_ckpt = _make_f32(x_vals, (32, 128), requires_grad=True)

    tf.cuda.synchronize()
    mem_before_base = tf.cuda.memory_stats()["allocated_bytes"]
    out_base = m_base(x_base, use_ckpt=False)
    loss_base = (out_base ** 2).mean()
    tf.cuda.synchronize()
    mem_fwd_base = tf.cuda.memory_stats()["allocated_bytes"] - mem_before_base
    loss_base.backward()
    base_param_grads: list[list[float]] = []
    for p in m_base.parameters():
        assert p.grad is not None
        base_param_grads.append(_flatten(p.grad))
    assert x_base.grad is not None
    base_x_grad = _flatten(x_base.grad)
    del out_base, loss_base, m_base, x_base
    tf.cuda.synchronize()

    mem_before_ckpt = tf.cuda.memory_stats()["allocated_bytes"]
    out_ckpt = m_ckpt(x_ckpt, use_ckpt=True)
    loss_ckpt = (out_ckpt ** 2).mean()
    tf.cuda.synchronize()
    mem_fwd_ckpt = tf.cuda.memory_stats()["allocated_bytes"] - mem_before_ckpt
    assert mem_fwd_ckpt < mem_fwd_base * 0.5, (
        f"Expected checkpointing to drop saved activation memory substantially: "
        f"ckpt={mem_fwd_ckpt} vs base={mem_fwd_base}"
    )

    loss_ckpt.backward()
    assert x_ckpt.grad is not None
    assert _flatten(x_ckpt.grad) == pytest.approx(base_x_grad, abs=1e-4)
    for pg, pc in zip(base_param_grads, m_ckpt.parameters()):
        assert pc.grad is not None
        assert _flatten(pc.grad) == pytest.approx(pg, abs=2e-4)

    # 2. @tilefusion.compile checkpoint parity vs eager (explicit + captured Parameter grads)
    m_e2 = _ResMLPStack(depth=3, width=16)
    m_c2 = _ResMLPStack(depth=3, width=16)
    m_c2.load_state_dict(m_e2.state_dict())

    @tf.compile(dynamic=False)
    def compiled_ckpt_step(x: tf.Tensor) -> tf.Tensor:
        out = m_c2(x, use_ckpt=True)
        loss = out.sum()
        loss.backward()
        return loss

    for _ in range(2):
        x2 = tf.tensor(_rand_list(rng, 4 * 16, -0.4, 0.4), dtype=tf.float32, device="cuda").reshape((4, 16))
        le2 = m_e2(x2, use_ckpt=False).sum()
        le2.backward()
        lc2 = compiled_ckpt_step(x2)
        assert lc2.item() == pytest.approx(le2.item(), abs=1e-4)
        for pe, pc in zip(m_e2.parameters(), m_c2.parameters()):
            assert pc.grad is not None and pe.grad is not None
            assert _flatten(pc.grad) == pytest.approx(_flatten(pe.grad), abs=1e-4)
        m_e2.zero_grad(set_to_none=True)
        m_c2.zero_grad(set_to_none=True)

    assert compiled_ckpt_step.compile_count() == 1


@_GPU_REQUIRED
def test_conv_autograd_and_gradcheck():
    rng = random.Random(808)

    # 1. NCHW Conv2d with stride, padding, dilation, groups, and bias
    x = _make_f32(_rand_list(rng, 2 * 4 * 5 * 5, -0.4, 0.4), (2, 4, 5, 5))
    w = _make_f32(_rand_list(rng, 4 * 2 * 3 * 2, -0.4, 0.4), (4, 2, 3, 2))
    b = _make_f32(_rand_list(rng, 4, -0.4, 0.4), (4,))
    gradcheck(
        lambda xt, wt, bt: F.conv2d(
            xt, wt, bt, stride=(2, 1), padding=(1, 1), dilation=(1, 2), groups=2, layout="nchw"
        ),
        (x, w, b),
        atol=6e-3,
        rtol=4e-2,
    )

    # 2. NHWC Conv2d (3x3 and 1x1)
    x_nhwc = _make_f32(_rand_list(rng, 2 * 5 * 5 * 4, -0.4, 0.4), (2, 5, 5, 4))
    w_nhwc = _make_f32(_rand_list(rng, 4 * 4 * 3 * 3, -0.4, 0.4), (4, 4, 3, 3))
    b_nhwc = _make_f32(_rand_list(rng, 4, -0.4, 0.4), (4,))
    gradcheck(
        lambda xt, wt, bt: F.conv2d(xt, wt, bt, padding=1, layout="nhwc"),
        (x_nhwc, w_nhwc, b_nhwc),
        atol=6e-3,
        rtol=4e-2,
    )

    # 3. Depthwise Conv2d + Conv1d
    x_dw = _make_f32(_rand_list(rng, 2 * 4 * 5 * 5, -0.4, 0.4), (2, 4, 5, 5))
    w_dw = _make_f32(_rand_list(rng, 4 * 1 * 3 * 3, -0.4, 0.4), (4, 1, 3, 3))
    gradcheck(
        lambda xt, wt: F.conv2d(xt, wt, padding=1, groups=4, layout="nchw"),
        (x_dw, w_dw),
        atol=6e-3,
        rtol=4e-2,
    )

    x_1d = _make_f32(_rand_list(rng, 2 * 3 * 7, -0.4, 0.4), (2, 3, 7))
    w_1d = _make_f32(_rand_list(rng, 4 * 3 * 3, -0.4, 0.4), (4, 3, 3))
    b_1d = _make_f32(_rand_list(rng, 4, -0.4, 0.4), (4,))
    gradcheck(
        lambda xt, wt, bt: F.conv1d(xt, wt, bt, stride=2, padding=1, layout="nchw"),
        (x_1d, w_1d, b_1d),
        atol=6e-3,
        rtol=4e-2,
    )

    # 4. Compiled Conv2d + SiLU + Residual backward + AdamW parity vs Eager
    me = nn.Conv2d(4, 4, kernel_size=3, padding=1, device="cuda", dtype=tf.float32)
    mc = nn.Conv2d(4, 4, kernel_size=3, padding=1, device="cuda", dtype=tf.float32)
    mc.load_state_dict(me.state_dict())
    opt_e = optim.AdamW(me.parameters(), lr=1e-2)
    opt_c = optim.AdamW(mc.parameters(), lr=1e-2)

    @tf.compile(dynamic=False)
    def step_conv(inp: tf.Tensor) -> tf.Tensor:
        out = inp + F.silu(mc(inp))
        loss = (out ** 2).mean()
        loss.backward()
        return loss

    for _ in range(2):
        xc = _make_f32(_rand_list(rng, 2 * 4 * 6 * 6, -0.3, 0.3), (2, 4, 6, 6), requires_grad=False)
        le = ((xc + F.silu(me(xc))) ** 2).mean()
        le.backward()
        lc = step_conv(xc)
        assert lc.item() == pytest.approx(le.item(), abs=1e-4)
        opt_e.step()
        opt_c.step()
        opt_e.zero_grad(set_to_none=True)
        opt_c.zero_grad(set_to_none=True)

    assert step_conv.compile_count() == 1
    for pe, pc in zip(me.parameters(), mc.parameters()):
        assert _flatten(pc) == pytest.approx(_flatten(pe), abs=1e-4)

    # 5. Fused BatchNorm2d gradcheck (NHWC & NCHW) + Compiled Conv+BN+ReLU parity
    bn_cases: list[tuple[ConvLayout, tuple[int, ...]]] = [("nhwc", (2, 4, 4, 6)), ("nchw", (2, 6, 4, 4))]
    for lay, sh in bn_cases:
        xb = _make_f32(_rand_list(rng, 2 * 4 * 4 * 6, -0.5, 0.5), sh)
        wb = _make_f32(_rand_list(rng, 6, 0.5, 1.5), (6,))
        bb = _make_f32(_rand_list(rng, 6, -0.4, 0.4), (6,))

        def _bn_fn(xt: tf.Tensor, wt: tf.Tensor, bt: tf.Tensor, l: ConvLayout = lay) -> tf.Tensor:
            return F.batch_norm(xt, None, None, wt, bt, training=True, layout=l)

        gradcheck(
            _bn_fn,
            (xb, wb, bb),
            atol=6e-3,
            rtol=4e-2,
        )
