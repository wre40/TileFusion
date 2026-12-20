"""Comprehensive forward + backward verification for common TileIR operators
against NumPy and finite-difference gradients across RefInterp, AVX2, and SSE2."""

import numpy as np
import tileir as tir


BACKENDS = [
    (tir.Backend.REF_INTERP, "Ref"),
    (tir.Backend.CPU_UJIT, "AVX2"),
    (tir.Backend.CPU_UJIT_SSE2, "SSE2"),
]


def _run_fwd_bwd(build_fn, inputs_np, dy_np, out_shape):
    """Build a graph with build_fn(g, tape, var_dict) -> y_var, run fwd+bwd on all backends."""
    g = tir.Graph()
    tape = tir.Tape(g)
    vs = {k: tir.Var(g.input(k, v.shape), tape, requires_grad=True) for k, v in inputs_np.items()}
    yv = build_fn(g, tape, vs)
    dy_t = g.input("_dy", dy_np.shape)
    yv.backward(dy_t)
    g.cast(yv.tensor, tir.DType.F32, out=g.output("_y", out_shape))
    for k, v in vs.items():
        if v.grad is not None:
            g.cast(v.grad, tir.DType.F32, out=g.output(f"_d_{k}", inputs_np[k].shape))
    cg = g.compile()

    results = {}
    for bk, nm in BACKENDS:
        rt = cg.instantiate(bk)
        for k, arr in inputs_np.items():
            rt.input_view(k)[:] = arr
        rt.input_view("_dy")[:] = dy_np
        rt.run()
        grads = {k: rt.output_view(f"_d_{k}").copy() for k in inputs_np if vs[k].grad is not None}
        results[nm] = (rt.output_view("_y").copy(), grads)
    return results


def _fd_grad(np_fn, inputs_np, dy_np, key, eps=1e-3):
    x = inputs_np[key].astype(np.float64)
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        xp = x.copy(); xp[idx] += eps
        xm = x.copy(); xm[idx] -= eps
        in_p = {**inputs_np, key: xp}
        in_m = {**inputs_np, key: xm}
        yp = np_fn(in_p)
        ym = np_fn(in_m)
        grad[idx] = np.sum(((yp - ym) / (2.0 * eps)) * dy_np.astype(np.float64))
        it.iternext()
    return grad.astype(np.float32)


def test_elementwise_math_ops():
    rng = np.random.default_rng(7)
    a = rng.uniform(0.5, 2.5, size=(4, 6)).astype(np.float32)
    b = rng.uniform(0.5, 2.5, size=(1, 6)).astype(np.float32)
    x = rng.uniform(-2.0, 2.0, size=(4, 6)).astype(np.float32)
    x[np.abs(x) < 0.15] = 0.5  # stay away from non-differentiable 0
    dy = rng.standard_normal((4, 6)).astype(np.float32)

    cases = [
        ("sub_bcast", {"a": a, "b": b}, lambda g, t, v: v["a"] - v["b"], lambda d: d["a"] - d["b"]),
        ("div_bcast", {"a": a, "b": b}, lambda g, t, v: v["a"] / v["b"], lambda d: d["a"] / d["b"]),
        ("neg", {"x": x}, lambda g, t, v: -v["x"], lambda d: -d["x"]),
        ("abs", {"x": x}, lambda g, t, v: abs(v["x"]), lambda d: np.abs(d["x"])),
        ("scale", {"x": x}, lambda g, t, v: 2.5 * v["x"] / 1.25, lambda d: 2.0 * d["x"]),
        ("exp", {"x": x}, lambda g, t, v: v["x"].exp(), lambda d: np.exp(d["x"])),
        ("log", {"a": a}, lambda g, t, v: v["a"].log(), lambda d: np.log(d["a"])),
        ("sqrt", {"a": a}, lambda g, t, v: v["a"].sqrt(), lambda d: np.sqrt(d["a"])),
        ("pow2", {"x": x}, lambda g, t, v: v["x"] ** 2, lambda d: d["x"] ** 2),
        ("pow1.5", {"a": a}, lambda g, t, v: v["a"] ** 1.5, lambda d: d["a"] ** 1.5),
        ("clamp", {"x": x}, lambda g, t, v: v["x"].clamp(-0.9, 0.9), lambda d: np.clip(d["x"], -0.9, 0.9)),
    ]
    for name, ins, build_fn, np_fn in cases:
        y_ref = np_fn({k: v.astype(np.float64) for k, v in ins.items()}).astype(np.float32)
        res = _run_fwd_bwd(build_fn, ins, dy, y_ref.shape)
        for nm, (y, grads) in res.items():
            assert np.allclose(y, y_ref, atol=2e-5, rtol=1e-4), f"{name} fwd {nm}"
            for k in ins:
                g_ref = _fd_grad(np_fn, ins, dy, k)
                assert np.allclose(grads[k], g_ref, atol=2e-3, rtol=2e-3), f"{name} bwd {k} {nm}"
    print("[PASS] Elementwise & math ops (sub/div bcast, neg, abs, scale, exp, log, sqrt, pow, clamp) fwd+bwd")


def test_activations():
    rng = np.random.default_rng(11)
    x = rng.uniform(-3.0, 3.0, size=(4, 8)).astype(np.float32)
    x[np.abs(x) < 0.1] = 0.25
    dy = rng.standard_normal((4, 8)).astype(np.float32)

    def np_gelu(z):
        return 0.5 * z * (1.0 + np.tanh(0.7978845608 * (z + 0.044715 * (z ** 3))))

    cases = [
        ("leaky_relu", lambda g, t, v: v["x"].leaky_relu(0.1), lambda d: np.where(d["x"] > 0, d["x"], 0.1 * d["x"])),
        ("sigmoid", lambda g, t, v: v["x"].sigmoid(), lambda d: 1.0 / (1.0 + np.exp(-d["x"]))),
        ("tanh", lambda g, t, v: v["x"].tanh(), lambda d: np.tanh(d["x"])),
        ("gelu", lambda g, t, v: v["x"].gelu(), lambda d: np_gelu(d["x"])),
    ]
    for name, build_fn, np_fn in cases:
        y_ref = np_fn({"x": x.astype(np.float64)}).astype(np.float32)
        g_ref = _fd_grad(np_fn, {"x": x}, dy, "x")
        res = _run_fwd_bwd(build_fn, {"x": x}, dy, y_ref.shape)
        for nm, (y, grads) in res.items():
            assert np.allclose(y, y_ref, atol=2e-5, rtol=1e-4), f"{name} fwd {nm}"
            assert np.allclose(grads["x"], g_ref, atol=2e-3, rtol=2e-3), f"{name} bwd {nm}"
    print("[PASS] Activations (leaky_relu, sigmoid, tanh, gelu) fwd+bwd across Ref/AVX2/SSE2")


def test_reductions():
    rng = np.random.default_rng(19)
    x = rng.standard_normal((3, 4, 5)).astype(np.float32)

    for op_name, fn, np_op in [
        ("sum_all", lambda v: v.sum(), lambda a: np.sum(a, keepdims=False).reshape(1)),
        ("sum_ax1", lambda v: v.sum(axis=1, keepdim=False), lambda a: np.sum(a, axis=1)),
        ("sum_axm1_kd", lambda v: v.sum(axis=-1, keepdim=True), lambda a: np.sum(a, axis=-1, keepdims=True)),
        ("mean_all", lambda v: v.mean(), lambda a: np.mean(a, keepdims=False).reshape(1)),
        ("mean_ax0_kd", lambda v: v.mean(axis=0, keepdim=True), lambda a: np.mean(a, axis=0, keepdims=True)),
        ("max_all", lambda v: v.max(), lambda a: np.max(a, keepdims=False).reshape(1)),
        ("max_ax1", lambda v: v.max(axis=1, keepdim=False), lambda a: np.max(a, axis=1)),
        ("max_axm1_kd", lambda v: v.max(axis=-1, keepdim=True), lambda a: np.max(a, axis=-1, keepdims=True)),
    ]:
        y_ref = np_op(x.astype(np.float64)).astype(np.float32)
        dy = rng.standard_normal(y_ref.shape).astype(np.float32)
        g_ref = _fd_grad(lambda d: np_op(d["x"]), {"x": x}, dy, "x")
        res = _run_fwd_bwd(lambda g, t, v: fn(v["x"]), {"x": x}, dy, y_ref.shape)
        for nm, (y, grads) in res.items():
            assert np.allclose(y, y_ref, atol=2e-5, rtol=1e-4), f"{op_name} fwd {nm}"
            assert np.allclose(grads["x"], g_ref, atol=2e-3, rtol=2e-3), f"{op_name} bwd {nm}"

    # Tie-breaking test for max (2 equal maxima should split gradient 0.5 / 0.5)
    xt = np.array([[1.0, 5.0, 5.0, 2.0]], dtype=np.float32)
    res_tie = _run_fwd_bwd(lambda g, t, v: v["x"].max(axis=-1), {"x": xt}, np.array([1.0], dtype=np.float32), (1,))
    for nm, (y, grads) in res_tie.items():
        assert np.allclose(y, [5.0]) and np.allclose(grads["x"], [[0.0, 0.5, 0.5, 0.0]]), f"max tie {nm}"
    print("[PASS] Reductions (sum, mean, max with axis/keepdim + tie-splitting) fwd+bwd across Ref/AVX2/SSE2")


def test_layernorm_and_softmax():
    rng = np.random.default_rng(23)
    x = rng.standard_normal((2, 4, 8)).astype(np.float32)
    w = rng.uniform(0.5, 1.5, size=(8,)).astype(np.float32)
    b = rng.standard_normal((8,)).astype(np.float32)
    dy = rng.standard_normal((2, 4, 8)).astype(np.float32)

    def np_ln(d):
        xx = d["x"]
        m = np.mean(xx, axis=-1, keepdims=True)
        v = np.mean((xx - m) ** 2, axis=-1, keepdims=True)
        xh = (xx - m) / np.sqrt(v + 1e-5)
        return xh * d["w"] + d["b"]

    y_ref = np_ln({"x": x.astype(np.float64), "w": w.astype(np.float64), "b": b.astype(np.float64)}).astype(np.float32)
    res = _run_fwd_bwd(lambda g, t, v: tir.layernorm(v["x"], v["w"], v["b"], eps=1e-5),
                       {"x": x, "w": w, "b": b}, dy, x.shape)
    for nm, (y, grads) in res.items():
        assert np.allclose(y, y_ref, atol=2e-5, rtol=1e-4), f"layernorm fwd {nm}"
        for k in ("x", "w", "b"):
            g_ref = _fd_grad(np_ln, {"x": x, "w": w, "b": b}, dy, k)
            assert np.allclose(grads[k], g_ref, atol=2e-3, rtol=2e-3), f"layernorm bwd {k} {nm}"

    for ax in (-1, 1):
        def np_sm(d, ax=ax):
            xx = d["x"] - np.max(d["x"], axis=ax, keepdims=True)
            e = np.exp(xx)
            return e / np.sum(e, axis=ax, keepdims=True)

        def np_lsm(d, ax=ax):
            xx = d["x"] - np.max(d["x"], axis=ax, keepdims=True)
            return xx - np.log(np.sum(np.exp(xx), axis=ax, keepdims=True))

        for name, build_fn, np_fn in [
            (f"softmax_ax{ax}", lambda g, t, v, ax=ax: v["x"].softmax(axis=ax), np_sm),
            (f"log_softmax_ax{ax}", lambda g, t, v, ax=ax: v["x"].log_softmax(axis=ax), np_lsm),
        ]:
            y_r = np_fn({"x": x.astype(np.float64)}).astype(np.float32)
            g_r = _fd_grad(np_fn, {"x": x}, dy, "x")
            r = _run_fwd_bwd(build_fn, {"x": x}, dy, x.shape)
            for nm, (y, grads) in r.items():
                assert np.allclose(y, y_r, atol=2e-5, rtol=1e-4), f"{name} fwd {nm}"
                assert np.allclose(grads["x"], g_r, atol=2e-3, rtol=2e-3), f"{name} bwd {nm}"
    print("[PASS] LayerNorm (affine fwd+bwd) & Softmax/LogSoftmax (axis=-1,1 fwd+bwd) across Ref/AVX2/SSE2")


def test_slice_concat_and_bce():
    rng = np.random.default_rng(31)
    x = rng.standard_normal((2, 5, 4)).astype(np.float32)
    dy_sl = rng.standard_normal((2, 3, 4)).astype(np.float32)
    res_sl = _run_fwd_bwd(lambda g, t, v: v["x"].slice(1, 1, 3), {"x": x}, dy_sl, (2, 3, 4))
    dx_ref = np.zeros_like(x)
    dx_ref[:, 1:4, :] = dy_sl
    for nm, (y, grads) in res_sl.items():
        assert np.allclose(y, x[:, 1:4, :]) and np.allclose(grads["x"], dx_ref), f"slice {nm}"

    a = rng.standard_normal((2, 3, 4)).astype(np.float32)
    b = rng.standard_normal((2, 2, 4)).astype(np.float32)
    dy_cat = rng.standard_normal((2, 5, 4)).astype(np.float32)
    res_cat = _run_fwd_bwd(lambda g, t, v: tir.concat([v["a"], v["b"]], axis=1),
                           {"a": a, "b": b}, dy_cat, (2, 5, 4))
    for nm, (y, grads) in res_cat.items():
        assert np.allclose(y, np.concatenate([a, b], axis=1)), f"concat fwd {nm}"
        assert np.allclose(grads["a"], dy_cat[:, :3, :]) and np.allclose(grads["b"], dy_cat[:, 3:, :]), f"concat bwd {nm}"

    # BCEWithLogitsLoss
    logits = rng.standard_normal((4, 6)).astype(np.float32)
    targets = rng.integers(0, 2, size=(4, 6)).astype(np.float32)
    g = tir.Graph()
    tape = tir.Tape(g)
    lv = tir.Var(g.input("logits", logits.shape), tape, requires_grad=True)
    tv = tir.Var(g.input("targets", targets.shape), tape, requires_grad=False)
    loss_out = g.output("loss", (1,))
    loss = tir.bce_with_logits_loss(lv, tv, loss_out)
    loss.backward()
    g.cast(lv.grad, tir.DType.F32, out=g.output("dlogits", logits.shape))
    cg = g.compile()

    bce_ref = float(np.mean(np.maximum(logits, 0) - logits * targets + np.log1p(np.exp(-np.abs(logits)))))
    dl_ref = ((1.0 / (1.0 + np.exp(-logits))) - targets) / logits.size
    for bk, nm in BACKENDS:
        rt = cg.instantiate(bk)
        rt.input_view("logits")[:] = logits
        rt.input_view("targets")[:] = targets
        rt.run()
        assert abs(float(rt.output_view("loss")[0]) - bce_ref) < 2e-5, f"bce fwd {nm}"
        assert np.allclose(rt.output_view("dlogits"), dl_ref, atol=2e-5), f"bce bwd {nm}"
    print("[PASS] Slice, Concat (zero-copy bwd), and BCEWithLogitsLoss fwd+bwd across Ref/AVX2/SSE2")


if __name__ == "__main__":
    test_elementwise_math_ops()
    test_activations()
    test_reductions()
    test_layernorm_and_softmax()
    test_slice_concat_and_bce()
    print("ALL COMMON OPS TESTS PASSED!")
