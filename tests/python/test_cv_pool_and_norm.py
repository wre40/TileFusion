from __future__ import annotations

import math
import time
import pytest

import tilefusion as tf
import tilefusion.nn as nn
import tilefusion.nn.functional as F

pytestmark = pytest.mark.skipif(not tf.cuda.is_available(), reason="CUDA backend required")


def _max_diff(a: tf.Tensor, b: tf.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def _assert_close(a: tf.Tensor, b: tf.Tensor, rtol: float, atol: float) -> None:
    af = a.float()
    bf = b.float()
    diff = (af - bf).abs()
    bound = bf.abs() * rtol + atol
    if bool((diff > bound).any().item()):
        raise AssertionError(
            f"max abs diff={float(diff.max().item())}, max rel diff="
            f"{float((diff / bf.abs().clamp(min=1e-6)).max().item())} exceeded rtol={rtol}, atol={atol}"
        )


def _to_nhwc_list(x_nchw: list) -> list:
    N = len(x_nchw)
    C = len(x_nchw[0])
    H = len(x_nchw[0][0])
    W = len(x_nchw[0][0][0])
    return [[[[x_nchw[n][c][h][w] for c in range(C)] for w in range(W)] for h in range(H)] for n in range(N)]


def _to_nchw_list(x_nhwc: list) -> list:
    N = len(x_nhwc)
    H = len(x_nhwc[0])
    W = len(x_nhwc[0][0])
    C = len(x_nhwc[0][0][0])
    return [[[[x_nhwc[n][h][w][c] for w in range(W)] for h in range(H)] for c in range(C)] for n in range(N)]


def _ref_group_norm_nchw(x_l, w_l, b_l, G: int, eps: float):
    N, C, H, W = len(x_l), len(x_l[0]), len(x_l[0][0]), len(x_l[0][0][0])
    cg = C // G
    m = cg * H * W
    out = [[[[0.0] * W for _ in range(H)] for _ in range(C)] for _ in range(N)]
    for n in range(N):
        for g in range(G):
            s = 0.0
            for c in range(g * cg, (g + 1) * cg):
                for h in range(H):
                    for w in range(W):
                        s += x_l[n][c][h][w]
            mean = s / m
            sq = 0.0
            for c in range(g * cg, (g + 1) * cg):
                for h in range(H):
                    for w in range(W):
                        d = x_l[n][c][h][w] - mean
                        sq += d * d
            rstd = 1.0 / math.sqrt(sq / m + eps)
            for c in range(g * cg, (g + 1) * cg):
                wc = w_l[c] if w_l is not None else 1.0
                bc = b_l[c] if b_l is not None else 0.0
                for h in range(H):
                    for w in range(W):
                        out[n][c][h][w] = ((x_l[n][c][h][w] - mean) * rstd) * wc + bc
    return out


def _ref_max_pool2d_nchw(x_l, k, s, p, d, ceil_mode=False):
    N, C, H, W = len(x_l), len(x_l[0]), len(x_l[0][0]), len(x_l[0][0][0])
    kh, kw = k
    sh, sw = s
    ph, pw = p
    dh, dw = d
    eff_kh = dh * (kh - 1) + 1
    eff_kw = dw * (kw - 1) + 1
    if ceil_mode:
        OH = (H + 2 * ph - eff_kh + sh - 1) // sh + 1
        if (OH - 1) * sh >= H + ph:
            OH -= 1
        OW = (W + 2 * pw - eff_kw + sw - 1) // sw + 1
        if (OW - 1) * sw >= W + pw:
            OW -= 1
    else:
        OH = (H + 2 * ph - eff_kh) // sh + 1
        OW = (W + 2 * pw - eff_kw) // sw + 1

    out = [[[[0.0] * OW for _ in range(OH)] for _ in range(C)] for _ in range(N)]
    idx = [[[[0] * OW for _ in range(OH)] for _ in range(C)] for _ in range(N)]
    for n in range(N):
        for c in range(C):
            for oh in range(OH):
                for ow in range(OW):
                    best = -float("inf")
                    best_i = -1
                    for r in range(kh):
                        ih = oh * sh - ph + r * dh
                        if 0 <= ih < H:
                            for col in range(kw):
                                iw = ow * sw - pw + col * dw
                                if 0 <= iw < W:
                                    v = x_l[n][c][ih][iw]
                                    if v > best:
                                        best = v
                                        best_i = ih * W + iw
                    out[n][c][oh][ow] = best
                    idx[n][c][oh][ow] = best_i
    return out, idx


def _ref_avg_pool2d_nchw(x_l, k, s, p, ceil_mode=False, count_include_pad=True, divisor_override=None):
    N, C, H, W = len(x_l), len(x_l[0]), len(x_l[0][0]), len(x_l[0][0][0])
    kh, kw = k
    sh, sw = s
    ph, pw = p
    if ceil_mode:
        OH = (H + 2 * ph - kh + sh - 1) // sh + 1
        if (OH - 1) * sh >= H + ph:
            OH -= 1
        OW = (W + 2 * pw - kw + sw - 1) // sw + 1
        if (OW - 1) * sw >= W + pw:
            OW -= 1
    else:
        OH = (H + 2 * ph - kh) // sh + 1
        OW = (W + 2 * pw - kw) // sw + 1

    out = [[[[0.0] * OW for _ in range(OH)] for _ in range(C)] for _ in range(N)]
    for n in range(N):
        for c in range(C):
            for oh in range(OH):
                h_st = oh * sh - ph
                h_en = h_st + kh
                for ow in range(OW):
                    w_st = ow * sw - pw
                    w_en = w_st + kw
                    acc = 0.0
                    cnt = 0
                    for ih in range(max(0, h_st), min(H, h_en)):
                        for iw in range(max(0, w_st), min(W, w_en)):
                            acc += x_l[n][c][ih][iw]
                            cnt += 1
                    div = divisor_override if divisor_override is not None else (kh * kw if count_include_pad else cnt)
                    out[n][c][oh][ow] = acc / max(1, div)
    return out


def _ref_adaptive_avg_pool2d_nchw(x_l, out_size):
    N, C, H, W = len(x_l), len(x_l[0]), len(x_l[0][0]), len(x_l[0][0][0])
    OH, OW = out_size
    out = [[[[0.0] * OW for _ in range(OH)] for _ in range(C)] for _ in range(N)]
    for n in range(N):
        for c in range(C):
            for oh in range(OH):
                h_st = (oh * H) // OH
                h_en = ((oh + 1) * H + OH - 1) // OH
                for ow in range(OW):
                    w_st = (ow * W) // OW
                    w_en = ((ow + 1) * W + OW - 1) // OW
                    acc = 0.0
                    for ih in range(h_st, h_en):
                        for iw in range(w_st, w_en):
                            acc += x_l[n][c][ih][iw]
                    out[n][c][oh][ow] = acc / ((h_en - h_st) * (w_en - w_st))
    return out


def _finite_diff_check(fn, x_t: tf.Tensor, g_out: tf.Tensor, eps: float = 2e-3, tol: float = 2e-2):
    x_ref = x_t.detach().clone()
    x_ref.requires_grad = True
    y = fn(x_ref)
    y.backward(g_out)
    assert x_ref.grad is not None
    analytic = x_ref.grad.float().reshape((-1,)).tolist()

    flat_vals = x_t.detach().float().reshape((-1,)).tolist()
    g_flat = g_out.float().reshape((-1,)).tolist()
    shape = x_t.shape
    for idx in range(len(flat_vals)):
        p_vals = list(flat_vals)
        m_vals = list(flat_vals)
        p_vals[idx] += eps
        m_vals[idx] -= eps
        xp = tf.tensor(p_vals, dtype=tf.float32, device="cuda").reshape(shape)
        xm = tf.tensor(m_vals, dtype=tf.float32, device="cuda").reshape(shape)
        with tf.no_grad():
            yp = fn(xp).float().reshape((-1,)).tolist()
            ym = fn(xm).float().reshape((-1,)).tolist()
        num = sum(((a - b) / (2.0 * eps)) * g for a, b, g in zip(yp, ym, g_flat))
        assert abs(analytic[idx] - num) <= tol, f"idx={idx}: analytic={analytic[idx]} vs num={num}"


@pytest.mark.parametrize("layout", ["nchw", "nhwc"])
@pytest.mark.parametrize("G,C,H,W", [(4, 8, 6, 7), (8, 8, 5, 5), (2, 6, 40, 40)])
def test_group_norm_and_instance_norm_parity_and_gradcheck(layout, G, C, H, W):
    N = 2
    x_nchw = tf.randn(N, C, H, W, dtype=tf.float32, device="cuda", seed=101 + G)
    w = tf.randn(C, dtype=tf.float32, device="cuda", seed=102)
    b = tf.randn(C, dtype=tf.float32, device="cuda", seed=103)
    ref_nchw = tf.tensor(
        _ref_group_norm_nchw(x_nchw.cpu().tolist(), w.cpu().tolist(), b.cpu().tolist(), G, 1e-5),
        dtype=tf.float32,
        device="cuda",
    )

    x_in = x_nchw if layout == "nchw" else tf.tensor(_to_nhwc_list(x_nchw.cpu().tolist()), dtype=tf.float32, device="cuda")
    ref = ref_nchw if layout == "nchw" else tf.tensor(_to_nhwc_list(ref_nchw.cpu().tolist()), dtype=tf.float32, device="cuda")

    y_eager = F.group_norm(x_in, G, weight=w, bias=b, eps=1e-5, layout=layout)
    assert _max_diff(y_eager, ref) <= 2e-5

    # Compiled + Autograd parity (f16/bf16/f32)
    for dt, tol in [(tf.float32, 2e-5), (tf.float16, 2e-2), (tf.bfloat16, 4e-2)]:
        xc = x_in.to(dt)
        wc = w.to(dt)
        bc = b.to(dt)
        xc.requires_grad = True
        wc.requires_grad = True
        bc.requires_grad = True

        @tf.compile
        def gn_step(xi, wi, bi):
            out = F.group_norm(xi, G, weight=wi, bias=bi, eps=1e-5, layout=layout)
            loss = (out * out).sum()
            dx, dw, db = tf.autograd.grad(loss, [xi, wi, bi])
            return out, dx, dw, db

        yo, dxc, dwc, dbc = gn_step(xc, wc, bc)
        assert _max_diff(yo, ref) <= tol

        xe = x_in.to(dt).detach()
        we = w.to(dt).detach()
        be = b.to(dt).detach()
        xe.requires_grad = True
        we.requires_grad = True
        be.requires_grad = True
        ye = F.group_norm(xe, G, weight=we, bias=be, eps=1e-5, layout=layout)
        (ye * ye).sum().backward()
        rtol = 1e-5 if dt == tf.float32 else tol
        assert xe.grad is not None and we.grad is not None and be.grad is not None
        _assert_close(dxc, xe.grad, rtol=rtol, atol=tol)
        _assert_close(dwc, we.grad, rtol=rtol, atol=tol * 2.0)
        _assert_close(dbc, be.grad, rtol=rtol, atol=tol * 2.0)

    # InstanceNorm2d module check on G == C
    if G == C:
        inst = nn.InstanceNorm2d(C, affine=True, layout=layout, device="cuda")
        with tf.no_grad():
            inst.weight.copy_(w)
            inst.bias.copy_(b)
        assert _max_diff(inst(x_in), ref) <= 2e-5


def test_group_norm_gradcheck_small():
    x = tf.randn(2, 4, 3, 4, dtype=tf.float32, device="cuda", seed=201)
    w = tf.randn(4, dtype=tf.float32, device="cuda", seed=202)
    b = tf.randn(4, dtype=tf.float32, device="cuda", seed=203)
    g = tf.randn(2, 4, 3, 4, dtype=tf.float32, device="cuda", seed=204)
    _finite_diff_check(lambda z: F.group_norm(z, 2, weight=w, bias=b, eps=1e-4, layout="nchw"), x, g)


@pytest.mark.parametrize("layout", ["nchw", "nhwc"])
@pytest.mark.parametrize(
    "k,s,p,d,ceil_m",
    [
        ((2, 2), (2, 2), (0, 0), (1, 1), False),
        ((3, 3), (2, 2), (1, 1), (1, 1), False),
        ((3, 3), (2, 2), (1, 1), (1, 1), True),
        ((3, 3), (1, 1), (1, 1), (2, 2), False),
    ],
)
def test_max_pool2d_parity_and_gradcheck(layout, k, s, p, d, ceil_m):
    # Slightly perturb inputs so values in each window are distinct for clean finite-diff gradcheck
    N, C, H, W = 2, 4, 7, 8
    x_nchw = tf.randn(N, C, H, W, dtype=tf.float32, device="cuda", seed=301)
    x_l = x_nchw.cpu().tolist()
    for n in range(N):
        for c in range(C):
            for ih in range(H):
                for iw in range(W):
                    x_l[n][c][ih][iw] += 0.05 * ((ih * W + iw) / (H * W))
    x_nchw = tf.tensor(x_l, dtype=tf.float32, device="cuda")

    ref_out_l, ref_idx_l = _ref_max_pool2d_nchw(x_l, k, s, p, d, ceil_mode=ceil_m)
    x_in = x_nchw if layout == "nchw" else tf.tensor(_to_nhwc_list(x_l), dtype=tf.float32, device="cuda")
    ref_out = tf.tensor(
        ref_out_l if layout == "nchw" else _to_nhwc_list(ref_out_l), dtype=tf.float32, device="cuda"
    )
    ref_idx = ref_idx_l if layout == "nchw" else _to_nhwc_list(ref_idx_l)

    y, idx = F.max_pool2d(x_in, k, stride=s, padding=p, dilation=d, ceil_mode=ceil_m, return_indices=True, layout=layout)
    assert _max_diff(y, ref_out) <= 1e-6
    assert idx.cpu().tolist() == ref_idx

    g_out = tf.randn(*ref_out.shape, dtype=tf.float32, device="cuda", seed=302)
    _finite_diff_check(
        lambda z: F.max_pool2d(z, k, stride=s, padding=p, dilation=d, ceil_mode=ceil_m, layout=layout),
        x_in,
        g_out,
        eps=1e-3,
        tol=2e-2,
    )

    # @tf.compile + bf16 forward/backward check
    xb = x_in.bfloat16()
    xb.requires_grad = True

    @tf.compile(dynamic=False)
    def mp_compiled(z):
        out = F.max_pool2d(z, k, stride=s, padding=p, dilation=d, ceil_mode=ceil_m, layout=layout)
        dx = tf.autograd.grad(out.float().sum(), [z])[0]
        return out, dx

    yo, dxo = mp_compiled(xb)
    assert _max_diff(yo, ref_out) <= 2e-2
    assert dxo.shape == xb.shape and dxo.dtype == tf.bfloat16


@pytest.mark.parametrize("layout", ["nchw", "nhwc"])
@pytest.mark.parametrize("count_pad,div_ovr", [(True, None), (False, None), (True, 5)])
def test_avg_pool2d_and_adaptive_avg_pool2d_parity_and_gradcheck(layout, count_pad, div_ovr):
    N, C, H, W = 2, 4, 7, 9
    x_nchw = tf.randn(N, C, H, W, dtype=tf.float32, device="cuda", seed=401)
    x_l = x_nchw.cpu().tolist()
    x_in = x_nchw if layout == "nchw" else tf.tensor(_to_nhwc_list(x_l), dtype=tf.float32, device="cuda")

    # AvgPool2d
    ref_ap_l = _ref_avg_pool2d_nchw(x_l, (3, 3), (2, 2), (1, 1), False, count_pad, div_ovr)
    ref_ap = tf.tensor(ref_ap_l if layout == "nchw" else _to_nhwc_list(ref_ap_l), dtype=tf.float32, device="cuda")
    y_ap = F.avg_pool2d(
        x_in, 3, stride=2, padding=1, count_include_pad=count_pad, divisor_override=div_ovr, layout=layout
    )
    assert _max_diff(y_ap, ref_ap) <= 1e-5

    g_ap = tf.randn(*ref_ap.shape, dtype=tf.float32, device="cuda", seed=402)
    _finite_diff_check(
        lambda z: F.avg_pool2d(
            z, 3, stride=2, padding=1, count_include_pad=count_pad, divisor_override=div_ovr, layout=layout
        ),
        x_in,
        g_ap,
    )

    # AdaptiveAvgPool2d: both (1, 1) Global Avg Pool fast path and (3, 5) general path
    if div_ovr is None:
        for out_sz in [(1, 1), (3, 5)]:
            ref_aap_l = _ref_adaptive_avg_pool2d_nchw(x_l, out_sz)
            ref_aap = tf.tensor(
                ref_aap_l if layout == "nchw" else _to_nhwc_list(ref_aap_l), dtype=tf.float32, device="cuda"
            )
            y_aap = F.adaptive_avg_pool2d(x_in, out_sz, layout=layout)
            assert _max_diff(y_aap, ref_aap) <= 1e-5
            g_aap = tf.randn(*ref_aap.shape, dtype=tf.float32, device="cuda", seed=403)
            _finite_diff_check(lambda z: F.adaptive_avg_pool2d(z, out_sz, layout=layout), x_in, g_aap)


def test_pool1d_wrappers_and_cnn_nchw_promotion():
    # 1D Pooling wrappers
    x1 = tf.randn(2, 4, 16, dtype=tf.float32, device="cuda", seed=501)
    assert nn.MaxPool1d(2)(x1).shape == (2, 4, 8)
    assert nn.AvgPool1d(2)(x1).shape == (2, 4, 8)
    assert nn.AdaptiveAvgPool1d(4)(x1).shape == (2, 4, 4)

    # End-to-end CNN block in NCHW verifying layout promotion + autograd + zero internal transposes
    class MiniConvNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(4, 16, kernel_size=3, padding=1, bias=False, layout="nchw", dtype=tf.float16)
            self.gn1 = nn.GroupNorm(4, 16, layout="nchw", dtype=tf.float16)
            self.pool1 = nn.MaxPool2d(3, stride=2, padding=1, layout="nchw")
            self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False, layout="nchw", dtype=tf.float16)
            self.pool2 = nn.AdaptiveAvgPool2d((1, 1), layout="nchw")
            self.fc = nn.Linear(32, 10, dtype=tf.float16)

        def forward(self, x):
            h = F.relu(self.gn1(self.conv1(x)))
            h = self.pool1(h)
            h = F.relu(self.conv2(h))
            h = self.pool2(h).reshape((-1, 32))
            return self.fc(h)

    net = MiniConvNet()
    x_img = tf.randn(8, 4, 32, 32, dtype=tf.float16, device="cuda", seed=502)
    tgt = tf.arange(0, 8, dtype=tf.int32, device="cuda") % 10

    @tf.compile(dynamic=True)
    def step(inp, target):
        logits = net(inp)
        loss = F.cross_entropy(logits.float(), target)
        loss.backward()
        return loss

    loss_val = step(x_img, tgt)
    assert math.isfinite(loss_val.item())
    for p in net.parameters():
        assert p.grad is not None

    expl = step.explain(x_img, tgt, include_ir=True)
    ir_lines = expl.graph_ir.splitlines()
    # All NCHW spatial ops (conv2d, group_norm, max_pool2d, adaptive_avg_pool2d + bwd) promote to NHWC
    for op_name in ("group_norm", "max_pool2d", "adaptive_avg_pool2d", "group_norm_backward", "max_pool2d_backward"):
        assert any(f" = {op_name} " in ln and "{layout=nhwc" in ln for ln in ir_lines), expl.graph_ir

    # Quick throughput smoke check on ResNet-scale feature maps (32 x 64 x 56 x 56 NHWC)
    x_bench = tf.randn(32, 56, 56, 64, dtype=tf.float16, device="cuda", seed=503)
    w_bench = tf.ones((64,), dtype=tf.float16, device="cuda")
    b_bench = tf.zeros((64,), dtype=tf.float16, device="cuda")
    for fn_name, fn_call in [
        ("GroupNorm_32x56x56x64", lambda: F.group_norm(x_bench, 16, w_bench, b_bench, layout="nhwc")),
        ("MaxPool2d_3x3s2", lambda: F.max_pool2d(x_bench, 3, stride=2, padding=1, layout="nhwc")),
        ("AvgPool2d_3x3s2", lambda: F.avg_pool2d(x_bench, 3, stride=2, padding=1, layout="nhwc")),
        ("GlobalAvgPool2d", lambda: F.adaptive_avg_pool2d(x_bench, (1, 1), layout="nhwc")),
    ]:
        res = tf.cuda.benchmark(fn_call, warmup=3, iters=10)
        assert res["gpu_median_ms"] < 5.0, f"{fn_name} unexpectedly slow: {res['gpu_median_ms']:.3f} ms"


def _to_nlc_list(x_ncl: list) -> list:
    N, C, L = len(x_ncl), len(x_ncl[0]), len(x_ncl[0][0])
    return [[[x_ncl[n][c][i] for c in range(C)] for i in range(L)] for n in range(N)]


def _ref_mish_nested(v):
    if isinstance(v, list):
        return [_ref_mish_nested(item) for item in v]
    sp = math.log1p(math.exp(v)) if v < 20.0 else v + math.log1p(math.exp(-v))
    return v * math.tanh(sp)


def _ref_interp_coords_1d(in_sz: int, out_sz: int, mode: str, align_corners: bool):
    if mode == "nearest":
        return [((i * in_sz) // out_sz, (i * in_sz) // out_sz, 1.0, 0.0) for i in range(out_sz)]
    coords = []
    for i in range(out_sz):
        if in_sz == 1:
            c = 0.0
        elif align_corners:
            c = (i * (in_sz - 1)) / (out_sz - 1) if out_sz > 1 else 0.0
        else:
            c = min(max((i + 0.5) * in_sz / out_sz - 0.5, 0.0), float(in_sz - 1))
        i0 = int(math.floor(c))
        i1 = min(i0 + 1, in_sz - 1)
        w1 = c - i0
        w0 = 1.0 - w1
        coords.append((i0, i1, w0, w1))
    return coords


def _ref_interpolate_1d_ncl(x_l: list, out_l: int, mode: str, align_corners: bool = False) -> list:
    N, C, L = len(x_l), len(x_l[0]), len(x_l[0][0])
    c_l = _ref_interp_coords_1d(L, out_l, mode, align_corners)
    out = [[[0.0] * out_l for _ in range(C)] for _ in range(N)]
    for n in range(N):
        for c in range(C):
            for ol, (i0, i1, w0, w1) in enumerate(c_l):
                out[n][c][ol] = w0 * x_l[n][c][i0] + w1 * x_l[n][c][i1]
    return out


def _ref_interpolate_2d_nchw(
    x_l: list, out_hw: tuple[int, int], mode: str, align_corners: bool = False
) -> list:
    N, C, H, W = len(x_l), len(x_l[0]), len(x_l[0][0]), len(x_l[0][0][0])
    OH, OW = out_hw
    ch = _ref_interp_coords_1d(H, OH, mode, align_corners)
    cw = _ref_interp_coords_1d(W, OW, mode, align_corners)
    out = [[[[0.0] * OW for _ in range(OH)] for _ in range(C)] for _ in range(N)]
    for n in range(N):
        for c in range(C):
            for oh, (h0, h1, wh0, wh1) in enumerate(ch):
                for ow, (w0, w1, ww0, ww1) in enumerate(cw):
                    out[n][c][oh][ow] = (
                        wh0 * ww0 * x_l[n][c][h0][w0]
                        + wh0 * ww1 * x_l[n][c][h0][w1]
                        + wh1 * ww0 * x_l[n][c][h1][w0]
                        + wh1 * ww1 * x_l[n][c][h1][w1]
                    )
    return out


def test_mish_parity_stability_gradcheck_and_compile():
    # Normal range parity + nn.Mish module
    x = tf.randn(3, 5, 7, dtype=tf.float32, device="cuda", seed=601)
    ref = tf.tensor(_ref_mish_nested(x.cpu().tolist()), dtype=tf.float32, device="cuda")

    mish_mod = nn.Mish()
    y_fn = F.mish(x)
    y_mod = mish_mod(x)
    assert _max_diff(y_fn, ref) <= 1e-5
    assert _max_diff(y_mod, ref) <= 1e-5

    # Extreme values [-50, 50] numerical stability across fp32 / fp16 / bf16
    ext_vals = [[-50.0, -30.0, -15.0, -2.0, -0.5, 0.0, 0.5, 2.0, 15.0, 30.0, 50.0]]
    ext_ref = tf.tensor(_ref_mish_nested(ext_vals), dtype=tf.float32, device="cuda")
    ext_f32 = tf.tensor(ext_vals, dtype=tf.float32, device="cuda")
    for dt, rtol, atol in [(tf.float32, 1e-5, 1e-6), (tf.float16, 1e-2, 5e-2), (tf.bfloat16, 2e-2, 2e-1)]:
        xt = ext_f32.to(dt)
        yt = F.mish(xt)
        assert yt.dtype == dt
        assert bool(tf.isfinite(yt).all().item())
        _assert_close(yt, ext_ref, rtol=rtol, atol=atol)

    # Finite-diff gradient check
    x_small = tf.randn(2, 3, 4, dtype=tf.float32, device="cuda", seed=602)
    g_small = tf.randn(2, 3, 4, dtype=tf.float32, device="cuda", seed=603)
    _finite_diff_check(lambda z: F.mish(z), x_small, g_small)

    # @tf.compile parity (forward + backward) in fp16/bf16/fp32
    for dt, tol in [(tf.float32, 1e-5), (tf.float16, 1e-2), (tf.bfloat16, 3e-2)]:
        xc = x.to(dt).detach()
        xc.requires_grad = True
        xe = x.to(dt).detach()
        xe.requires_grad = True

        @tf.compile(dynamic=False)
        def mish_step(z):
            out = mish_mod(z)
            loss = (out * out).sum()
            dx = tf.autograd.grad(loss, [z])[0]
            return out, dx

        yc, dxc = mish_step(xc)
        ye = F.mish(xe)
        (ye * ye).sum().backward()
        assert yc.dtype == dt and dxc.dtype == dt
        assert _max_diff(yc, ref) <= tol
        assert xe.grad is not None
        _assert_close(dxc, xe.grad, rtol=tol if dt != tf.float32 else 1e-5, atol=tol)


@pytest.mark.parametrize("layout", ["ncl", "nlc"])
@pytest.mark.parametrize(
    "mode,align_corners,kwargs",
    [
        ("nearest", None, {"scale_factor": 2}),
        ("nearest", None, {"size": 7}),
        ("linear", False, {"size": 7}),
        ("linear", True, {"size": 7}),
        ("linear", False, {"scale_factor": 1.5}),
    ],
)
def test_interpolate_3d_parity_gradcheck_and_compile(layout, mode, align_corners, kwargs):
    N, C, L = 2, 3, 4
    x_ncl = tf.randn(N, C, L, dtype=tf.float32, device="cuda", seed=701)
    x_l = x_ncl.cpu().tolist()
    x_in = x_ncl if layout == "ncl" else tf.tensor(_to_nlc_list(x_l), dtype=tf.float32, device="cuda")

    out_l = kwargs["size"] if "size" in kwargs else int(math.floor(L * kwargs["scale_factor"]))
    ref_ncl_l = _ref_interpolate_1d_ncl(x_l, out_l, mode, bool(align_corners))
    ref = tf.tensor(
        ref_ncl_l if layout == "ncl" else _to_nlc_list(ref_ncl_l), dtype=tf.float32, device="cuda"
    )

    up = nn.Upsample(mode=mode, align_corners=align_corners, layout=layout, **kwargs)
    y_fn = F.interpolate(x_in, mode=mode, align_corners=align_corners, layout=layout, **kwargs)
    y_mod = up(x_in)
    assert _max_diff(y_fn, ref) <= 1e-5
    assert _max_diff(y_mod, ref) <= 1e-5

    g_out = tf.randn(*ref.shape, dtype=tf.float32, device="cuda", seed=702)
    _finite_diff_check(
        lambda z: F.interpolate(z, mode=mode, align_corners=align_corners, layout=layout, **kwargs),
        x_in,
        g_out,
    )

    # @tf.compile parity (forward + backward)
    xb = x_in.bfloat16().detach()
    xb.requires_grad = True
    xe = x_in.bfloat16().detach()
    xe.requires_grad = True

    @tf.compile(dynamic=False)
    def interp3d_step(z):
        out = up(z)
        dx = tf.autograd.grad(out.float().sum(), [z])[0]
        return out, dx

    yc, dxc = interp3d_step(xb)
    ye = up(xe)
    ye.float().sum().backward()
    assert yc.dtype == tf.bfloat16 and dxc.dtype == tf.bfloat16
    assert _max_diff(yc, ref) <= 4e-2
    assert xe.grad is not None
    _assert_close(dxc, xe.grad, rtol=4e-2, atol=4e-2)


@pytest.mark.parametrize("layout", ["nchw", "nhwc"])
@pytest.mark.parametrize(
    "mode,align_corners,kwargs",
    [
        ("nearest", None, {"scale_factor": 2}),
        ("nearest", None, {"scale_factor": (2, 3)}),
        ("nearest", None, {"size": (5, 7)}),
        ("bilinear", False, {"size": (5, 7)}),
        ("bilinear", True, {"size": (5, 7)}),
        ("bilinear", False, {"scale_factor": (1.5, 2.0)}),
    ],
)
def test_interpolate_4d_parity_gradcheck_and_compile(layout, mode, align_corners, kwargs):
    N, C, H, W = 1, 2, 3, 4
    x_nchw = tf.randn(N, C, H, W, dtype=tf.float32, device="cuda", seed=801)
    x_l = x_nchw.cpu().tolist()
    x_in = x_nchw if layout == "nchw" else tf.tensor(_to_nhwc_list(x_l), dtype=tf.float32, device="cuda")

    if "size" in kwargs:
        out_hw = kwargs["size"]
    else:
        sf = kwargs["scale_factor"]
        sh, sw = (sf, sf) if isinstance(sf, (int, float)) else sf
        out_hw = (int(math.floor(H * sh)), int(math.floor(W * sw)))

    ref_nchw_l = _ref_interpolate_2d_nchw(x_l, out_hw, mode, bool(align_corners))
    ref = tf.tensor(
        ref_nchw_l if layout == "nchw" else _to_nhwc_list(ref_nchw_l), dtype=tf.float32, device="cuda"
    )

    up = nn.Upsample(mode=mode, align_corners=align_corners, layout=layout, **kwargs)
    y_fn = F.interpolate(x_in, mode=mode, align_corners=align_corners, layout=layout, **kwargs)
    y_mod = up(x_in)
    assert _max_diff(y_fn, ref) <= 1e-5
    assert _max_diff(y_mod, ref) <= 1e-5

    g_out = tf.randn(*ref.shape, dtype=tf.float32, device="cuda", seed=802)
    _finite_diff_check(
        lambda z: F.interpolate(z, mode=mode, align_corners=align_corners, layout=layout, **kwargs),
        x_in,
        g_out,
    )

    # @tf.compile parity (forward + backward) in fp16
    xh = x_in.half().detach()
    xh.requires_grad = True
    xe = x_in.half().detach()
    xe.requires_grad = True

    @tf.compile(dynamic=False)
    def interp4d_step(z):
        out = up(z)
        dx = tf.autograd.grad(out.float().sum(), [z])[0]
        return out, dx

    yc, dxc = interp4d_step(xh)
    ye = up(xe)
    ye.float().sum().backward()
    assert yc.dtype == tf.float16 and dxc.dtype == tf.float16
    assert _max_diff(yc, ref) <= 2e-2
    assert xe.grad is not None
    _assert_close(dxc, xe.grad, rtol=2e-2, atol=2e-2)

    if mode == "nearest" and "scale_factor" in kwargs:
        expl = interp4d_step.explain(xh, include_ir=True)
        assert " = gather " not in expl.graph_ir, expl.graph_ir


def test_interpolate_validation():
    x4 = tf.randn(1, 2, 4, 4, dtype=tf.float32, device="cuda", seed=901)
    x3 = tf.randn(1, 2, 4, dtype=tf.float32, device="cuda", seed=902)

    with pytest.raises(ValueError):
        F.interpolate(x4)
    with pytest.raises(ValueError):
        F.interpolate(x4, size=(8, 8), scale_factor=2.0)
    with pytest.raises(ValueError):
        F.interpolate(x4, size=(8, 8), mode="nearest", align_corners=False)
    with pytest.raises(ValueError):
        F.interpolate(x4, size=(8, 8), mode="linear")
    with pytest.raises(ValueError):
        F.interpolate(x3, size=8, mode="bilinear")
    with pytest.raises(ValueError):
        F.interpolate(x4, size=(8, 8), layout="ncl")
