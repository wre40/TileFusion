from __future__ import annotations

import math
from pathlib import Path
import struct
import sys

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_PY_DIR = _ROOT / "python"
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

import tilefusion as tf
import tilefusion.nn as nn
import tilefusion.nn.functional as F
import tilefusion.optim as optim


_GPU_REQUIRED = pytest.mark.skipif(
    not tf._tilefusion.cuda_is_available(),
    reason="CUDA GPU required",
)


def _flatten(t: tf.Tensor) -> list[float]:
    return t.float().reshape((-1,)).tolist()


def _flatten_i64(t: tf.Tensor) -> list[int]:
    return t.reshape((-1,)).tolist()


@_GPU_REQUIRED
def test_prng_generator_and_factories():
    g1 = tf.Generator("cuda", seed=12345)
    g2 = tf.Generator("cuda", seed=12345)

    u1 = tf.rand((32, 32), device="cuda", generator=g1)
    u2 = tf.rand((32, 32), device="cuda", generator=g2)
    u1_v = _flatten(u1)
    u2_v = _flatten(u2)
    assert u1_v == pytest.approx(u2_v, abs=0.0)
    assert all(0.0 <= v < 1.0 for v in u1_v)

    n1 = tf.randn((64, 64), device="cuda", generator=g1)
    n1_v = _flatten(n1)
    mean_n = sum(n1_v) / len(n1_v)
    var_n = sum((v - mean_n) ** 2 for v in n1_v) / len(n1_v)
    assert abs(mean_n) < 0.08
    assert 0.85 < var_n < 1.15

    # Both 3-arg and 2-arg PyTorch randint forms
    ri3 = tf.randint(5, 25, (128,), device="cuda", generator=g1)
    ri3_v = _flatten_i64(ri3)
    assert all(5 <= v < 25 for v in ri3_v)
    ri2 = tf.randint(10, (64,), device="cuda", generator=g2)
    ri2_v = _flatten_i64(ri2)
    assert all(0 <= v < 10 for v in ri2_v)

    rl = tf.rand_like(u1, dtype=tf.bf16)
    rnl = tf.randn_like(u1, dtype=tf.f16)
    assert rl.shape == u1.shape and rl.dtype == tf.bf16
    assert rnl.shape == u1.shape and rnl.dtype == tf.f16

    tf.manual_seed(999)
    a = _flatten(tf.rand((16,), device="cuda"))
    tf.manual_seed(999)
    b = _flatten(tf.rand((16,), device="cuda"))
    assert a == pytest.approx(b, abs=0.0)


@_GPU_REQUIRED
def test_nn_init_and_module_apply_and_buffers():
    assert nn.init.calculate_gain("relu") == pytest.approx(math.sqrt(2.0), rel=1e-6)
    assert nn.init.calculate_gain("linear") == pytest.approx(1.0)

    w = tf.empty((32, 64), dtype=tf.f32, device="cuda")
    nn.init.xavier_uniform_(w)
    vals = _flatten(w)
    bound_xu = math.sqrt(6.0 / (32 + 64))
    assert all(-bound_xu - 1e-5 <= v <= bound_xu + 1e-5 for v in vals)

    nn.init.xavier_normal_(w)
    vals = _flatten(w)
    std_xn = math.sqrt(2.0 / (32 + 64))
    assert 0.7 * std_xn < (sum(v * v for v in vals) / len(vals)) ** 0.5 < 1.3 * std_xn

    nn.init.kaiming_normal_(w, nonlinearity="relu")
    vals = _flatten(w)
    std_kn = math.sqrt(2.0 / 64.0)
    assert 0.7 * std_kn < (sum(v * v for v in vals) / len(vals)) ** 0.5 < 1.3 * std_kn

    nn.init.trunc_normal_(w, mean=0.5, std=0.2, a=0.0, b=1.0)
    vals = _flatten(w)
    assert all(0.0 - 1e-5 <= v <= 1.0 + 1e-5 for v in vals)

    sq = tf.empty((16, 16), dtype=tf.f32, device="cuda")
    nn.init.orthogonal_(sq)
    qqt = _flatten(tf.matmul(sq, sq.transpose(0, 1)))
    for i in range(16):
        for j in range(16):
            assert qqt[i * 16 + j] == pytest.approx(1.0 if i == j else 0.0, abs=1e-4)

    nn.init.eye_(sq)
    eye_v = _flatten(sq)
    for i in range(16):
        for j in range(16):
            assert eye_v[i * 16 + j] == pytest.approx(1.0 if i == j else 0.0, abs=1e-6)

    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(16, 16)
            self.emb = nn.Embedding(8, 16, padding_idx=0)
            self.drop = nn.Dropout(0.25)
            self.register_buffer("persist_buf", tf.ones((4,), device="cuda"), persistent=True)
            self.register_buffer("rope_cache", tf.zeros((4,), device="cuda"), persistent=False)

        def forward(self, x):
            return self.drop(self.proj(x))

    m = TinyBlock()
    sd = m.state_dict()
    assert "persist_buf" in sd
    assert "rope_cache" not in sd
    emb_row0 = _flatten(m.emb.weight)[0:16]
    assert all(v == 0.0 for v in emb_row0)

    def _zero_bias(mod: nn.Module):
        if isinstance(mod, nn.Linear) and mod.bias is not None:
            nn.init.constant_(mod.bias, 0.25)

    m.apply(_zero_bias)
    assert all(v == pytest.approx(0.25) for v in _flatten(m.proj.bias))


@_GPU_REQUIRED
def test_dropout_masking_and_sdpa_dropout():
    x = tf.ones((64, 64), dtype=tf.f32, device="cuda")
    x.requires_grad = True
    y = F.dropout(x, p=0.4, training=True)
    y_vals = _flatten(y)
    zero_frac = sum(1 for v in y_vals if v == 0.0) / len(y_vals)
    assert 0.30 < zero_frac < 0.50
    y.sum().backward()
    assert x.grad is not None
    gx_vals = _flatten(x.grad)
    assert gx_vals == pytest.approx(y_vals, abs=1e-5)

    # eval mode is exact identity
    y_eval = F.dropout(x, p=0.9, training=False)
    assert _flatten(y_eval) == pytest.approx([1.0] * len(y_vals), abs=1e-6)

    # tril / triu / masked_fill / masked_fill_
    a = tf.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], device="cuda")
    a.requires_grad = True
    tl = tf.tril(a, diagonal=0)
    assert _flatten(tl) == pytest.approx([1.0, 0.0, 0.0, 4.0, 5.0, 0.0, 7.0, 8.0, 9.0])
    tl.sum().backward()
    assert a.grad is not None
    assert _flatten(a.grad) == pytest.approx([1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0])

    mask = tf.tensor([[False, True, False], [True, False, False], [False, False, True]], device="cuda")
    b = tf.ones((3, 3), device="cuda")
    b.requires_grad = True
    mf = b.masked_fill(mask, -1e4)
    mf.sum().backward()
    assert b.grad is not None
    assert _flatten(b.grad) == pytest.approx([1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0])

    b_ip = tf.ones((3, 3), device="cuda")
    b_ip.masked_fill_(mask, 7.0)
    assert _flatten(b_ip) == pytest.approx([1.0, 7.0, 1.0, 7.0, 1.0, 1.0, 1.0, 1.0, 7.0])

    # SDPA with dropout_p > 0 forward + backward
    q = tf.randn((1, 8, 2, 16), dtype=tf.f32, device="cuda")
    k = tf.randn((1, 8, 2, 16), dtype=tf.f32, device="cuda")
    v = tf.randn((1, 8, 2, 16), dtype=tf.f32, device="cuda")
    q.requires_grad = True
    k.requires_grad = True
    v.requires_grad = True
    attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.2, is_causal=True)
    attn_out.sum().backward()
    assert q.grad is not None and k.grad is not None and v.grad is not None
    assert all(math.isfinite(val) for val in _flatten(q.grad))
    assert all(math.isfinite(val) for val in _flatten(k.grad))


@_GPU_REQUIRED
def test_chunked_linear_cross_entropy_parity():
    g = tf.Generator("cuda", seed=77)
    N, D, V = 24, 12, 32
    x_data = tf.randn((N, D), device="cuda", generator=g) * 0.5
    w_data = tf.randn((V, D), device="cuda", generator=g) * 0.4
    b_data = tf.randn((V,), device="cuda", generator=g) * 0.2
    tgt = tf.tensor([i % V if i % 6 != 1 else -100 for i in range(N)], dtype=tf.i64, device="cuda")

    x1 = x_data.clone()
    w1 = w_data.clone()
    b1 = b_data.clone()
    x1.requires_grad = True
    w1.requires_grad = True
    b1.requires_grad = True
    ref_loss = F.cross_entropy(F.linear(x1, w1, b1), tgt, reduction="mean", ignore_index=-100, label_smoothing=0.1)
    ref_loss.backward()

    x2 = x_data.clone()
    w2 = w_data.clone()
    b2 = b_data.clone()
    x2.requires_grad = True
    w2.requires_grad = True
    b2.requires_grad = True
    chk_loss = F.chunked_linear_cross_entropy(
        x2, w2, tgt, bias=b2, reduction="mean", ignore_index=-100, label_smoothing=0.1, chunk_size=7
    )
    chk_loss.backward()

    assert chk_loss.item() == pytest.approx(ref_loss.item(), abs=1e-4)
    assert x1.grad is not None and x2.grad is not None
    assert w1.grad is not None and w2.grad is not None
    assert b1.grad is not None and b2.grad is not None
    assert _flatten(x2.grad) == pytest.approx(_flatten(x1.grad), abs=1e-4)
    assert _flatten(w2.grad) == pytest.approx(_flatten(w1.grad), abs=1e-4)
    assert _flatten(b2.grad) == pytest.approx(_flatten(b1.grad), abs=1e-4)

    # Compiled @tf.compile Tier-2 LinearCrossEntropyOp + LinearCrossEntropyBackwardOp
    # with dual-dynamic (B, S): single compile (zero graph unrolling, zero recompiles).
    @tf.compile(
        dynamic={
            0: {
                0: tf.DimSpec("B", 1, 8, 1),
                1: tf.DimSpec("S", 1, 64, 1),
            },
            1: {
                0: tf.DimSpec("B", 1, 8, 1),
                1: tf.DimSpec("S", 1, 64, 1),
            },
        }
    )
    def compiled_lce_step(x_in, t_in, w_in, b_in):
        loss = F.chunked_linear_cross_entropy(
            x_in,
            w_in,
            t_in,
            bias=b_in,
            reduction="mean",
            ignore_index=-100,
            label_smoothing=0.1,
            chunk_size=7,
        )
        dx, dw, db = tf.autograd.grad(loss, [x_in, w_in, b_in])
        return loss, dx, dw, db

    for bsz, seqlen in ((2, 12), (3, 19)):
        xd = tf.randn((bsz, seqlen, D), device="cuda", generator=g) * 0.5
        wd = tf.randn((V, D), device="cuda", generator=g) * 0.4
        bd = tf.randn((V,), device="cuda", generator=g) * 0.2
        td = tf.tensor(
            [[(bi * seqlen + si) % V if (bi + si) % 5 != 1 else -100 for si in range(seqlen)]
             for bi in range(bsz)],
            dtype=tf.i64,
            device="cuda",
        )
        xr = xd.clone()
        wr = wd.clone()
        br = bd.clone()
        xr.requires_grad = True
        wr.requires_grad = True
        br.requires_grad = True
        lref = F.cross_entropy(
            F.linear(xr.reshape((-1, D)), wr, br),
            td.reshape((-1,)),
            reduction="mean",
            ignore_index=-100,
            label_smoothing=0.1,
        )
        dxr, dwr, dbr = tf.autograd.grad(lref, [xr, wr, br])

        xc = xd.clone()
        wc = wd.clone()
        bc = bd.clone()
        xc.requires_grad = True
        wc.requires_grad = True
        bc.requires_grad = True
        lc, dxc, dwc, dbc = compiled_lce_step(xc, td, wc, bc)
        assert lc.item() == pytest.approx(lref.item(), abs=1e-4)
        assert dxr is not None and dwr is not None and dbr is not None
        assert _flatten(dxc) == pytest.approx(_flatten(dxr), abs=1e-4)
        assert _flatten(dwc) == pytest.approx(_flatten(dwr), abs=1e-4)
        assert _flatten(dbc) == pytest.approx(_flatten(dbr), abs=1e-4)

    assert compiled_lce_step.stats()["compile_count"] == 1
    assert compiled_lce_step.stats()["cache_hit_count"] == 1
    ir_dump = compiled_lce_step.last_ir_dump()
    assert ir_dump is not None
    assert "linear_cross_entropy " in ir_dump.graph
    assert "linear_cross_entropy_backward " in ir_dump.graph
    # Input flatten reshapes ([-1, D], [-1]) are zero-copy aliased, reducing 9 -> 7 kernels.
    assert ir_dump.num_kernels == 7


@_GPU_REQUIRED
def test_compiled_dual_dynamic_bs_expr_zero_recompiles():
    D = 16
    w = tf.randn((D, D), dtype=tf.f32, device="cuda") * 0.2
    w.requires_grad = True

    @tf.compile(
        dynamic={
            0: {
                0: tf.DimSpec("B", 1, 8, 1),
                1: tf.DimSpec("S", 1, 64, 4),
            }
        }
    )
    def step(x):
        b_sym, s_sym, _ = x.shape
        pos = tf.arange(s_sym, dtype=tf.i64, device="cuda")
        flat = x.reshape((b_sym * s_sym, D))
        h = F.dropout(flat, p=0.1, training=False)
        y = F.linear(h, w)
        loss = y.sum() + (pos.float().sum() * 0.0)
        dw = tf.autograd.grad(loss, [w])[0]
        return loss, dw

    x1 = tf.randn((2, 12, D), dtype=tf.f32, device="cuda")
    x2 = tf.randn((3, 20, D), dtype=tf.f32, device="cuda")
    l1, dw1 = step(x1)
    l2, dw2 = step(x2)
    assert step.stats()["compile_count"] == 1
    assert step.stats()["cache_hit_count"] == 1
    assert dw1.shape == (D, D) and dw2.shape == (D, D)


@_GPU_REQUIRED
def test_amp_autocast_grad_scaler_and_kahan_sr_optim_and_save_load(tmp_path):
    # 1. Autocast bf16
    a = tf.randn((16, 16), dtype=tf.f32, device="cuda")
    b = tf.randn((16, 16), dtype=tf.f32, device="cuda")
    with tf.autocast("cuda", dtype=tf.bf16):
        c = tf.matmul(a, b)
        assert c.dtype == tf.bf16
    assert tf.matmul(a, b).dtype == tf.f32

    @tf.autocast(tf.bf16)
    def fn(x, y):
        return F.linear(x, y)

    assert fn(a, b).dtype == tf.bf16

    # 2. GradScaler Inf detection & scale backoff
    p = tf.ones((4,), dtype=tf.f32, device="cuda")
    p.requires_grad = True
    opt = optim.AdamW([p], lr=0.1)
    scaler = tf.GradScaler(init_scale=64.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=2)
    p.grad = tf.full((4,), float("inf"), dtype=tf.f32, device="cuda")
    scaler.unscale_(opt)
    res = scaler.step(opt)
    assert res is None  # step skipped due to Inf
    scaler.update()
    assert scaler.get_scale() == pytest.approx(32.0)
    assert _flatten(p) == pytest.approx([1.0, 1.0, 1.0, 1.0])

    # Finite step increments normally and after growth_interval=2 doubles scale
    p.grad = tf.full((4,), 64.0, dtype=tf.f32, device="cuda")
    scaler.unscale_(opt)
    assert p.grad is not None
    assert _flatten(p.grad) == pytest.approx([2.0, 2.0, 2.0, 2.0])
    scaler.step(opt)
    scaler.update()
    p.grad = tf.full((4,), 64.0, dtype=tf.f32, device="cuda")
    scaler.step(opt)
    scaler.update()
    assert scaler.get_scale() == pytest.approx(64.0)

    # 3. AdamW & Muon Kahan + Stochastic Rounding on BF16
    pk = tf.ones((8,), dtype=tf.bf16, device="cuda")
    pn = tf.ones((8,), dtype=tf.bf16, device="cuda")
    opt_k = optim.AdamW([pk], lr=5e-4, weight_decay=0.0, kahan=True)
    opt_n = optim.AdamW([pn], lr=5e-4, weight_decay=0.0, kahan=False)
    for _ in range(20):
        pk.grad = tf.ones((8,), dtype=tf.bf16, device="cuda")
        pn.grad = tf.ones((8,), dtype=tf.bf16, device="cuda")
        opt_k.step()
        opt_n.step()
    assert _flatten(pk)[0] < 0.995
    assert _flatten(pn)[0] == pytest.approx(1.0, abs=1e-4)

    pm_sr = tf.randn((8, 8), dtype=tf.bf16, device="cuda")
    opt_muon = optim.Muon([pm_sr], lr=1e-3, kahan=True, stochastic_rounding=True)
    pm_sr.grad = tf.randn((8, 8), dtype=tf.bf16, device="cuda")
    opt_muon.step()
    assert all(math.isfinite(v) for v in _flatten(pm_sr))

    # 4. Native binary save / load roundtrip with bf16
    ckpt = tmp_path / "model.tfbin"
    w_bf16 = tf.randn((4, 8), dtype=tf.bf16, device="cuda")
    idx_i64 = tf.arange(8, dtype=tf.i64, device="cuda")
    tf.save({"w": w_bf16, "idx": idx_i64}, ckpt)
    loaded = tf.load(ckpt, map_location="cuda")
    assert set(loaded.keys()) == {"w", "idx"}
    assert loaded["w"].dtype == tf.bf16 and loaded["idx"].dtype == tf.i64
    assert _flatten(loaded["w"]) == pytest.approx(_flatten(w_bf16), abs=0.0)
    assert _flatten_i64(loaded["idx"]) == list(range(8))
