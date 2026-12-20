"""Layered Python frontend tests: IR parse/passes, Graph + nn.py MLP, multi-backend oracle, symbolic graph."""

import numpy as np
import tileir as tir


def test_ir_parse_and_passes():
    src = """
kernel @py_pass(%X: f32[8], mut %Y: f32[8]) {
  map<logical> [8] {
    %v0: f32 = load %X strides=[1]
    %v1: f32 = const 2
    %v2: f32 = const 4
    %v3: f32 = elem.add %v1 %v2
    %v4: f32 = elem.mul %v0 %v3
    %v5: f32 = const 123
    %v6: f32 = elem.add %v4 %v5
    store %Y strides=[1] <- %v4
  }
}
"""
    k = tir.Kernel.parse(src).run_default_passes()
    dumped = k.dump()
    assert "const 6" in dumped
    assert "123" not in dumped

    x = np.arange(8, dtype=np.float32)
    y_jit = np.zeros_like(x)
    y_ref = np.zeros_like(x)
    k.compile(tir.Backend.CPU_UJIT).run([x, y_jit])
    k.compile(tir.Backend.REF_INTERP).run([x, y_ref])
    assert np.allclose(y_jit, x * 6.0) and np.allclose(y_jit, y_ref)
    print("[PASS] Python Kernel.parse + run_default_passes + multi-backend execution")


def test_whole_step_mlp_python():
    B, Din, H, Dout = 13, 19, 35, 11
    g = tir.Graph()
    u_adam = tir.nn.adamw_uniforms(g)

    X = g.input("X", [B, Din])
    Y = g.input("Y", [B, Dout])
    loss_out = g.output("loss", [1])

    W1 = g.state("layer1.weight", [Din, H])
    b1 = g.state("layer1.bias", [H])
    W2 = g.state("layer2.weight", [H, Dout])
    b2 = g.state("layer2.bias", [Dout])
    mW1, vW1 = g.state("adam.m.W1", [Din, H]), g.state("adam.v.W1", [Din, H])
    mb1, vb1 = g.state("adam.m.b1", [H]), g.state("adam.v.b1", [H])
    mW2, vW2 = g.state("adam.m.W2", [H, Dout]), g.state("adam.v.W2", [H, Dout])
    mb2, vb2 = g.state("adam.m.b2", [Dout]), g.state("adam.v.b2", [Dout])

    z1 = tir.nn.bias_add(g, X @ W1, b1, name="fwd_b1")
    h1 = tir.nn.relu(g, z1, name="fwd_relu1")
    pred = tir.nn.bias_add(g, h1 @ W2, b2, name="fwd_b2")
    tir.nn.mse_loss(g, pred, Y, loss_out, name="fwd_loss")

    dpred = tir.nn.mse_grad(g, pred, Y, name="bwd_mse")
    dW2 = h1.matmul(dpred, trans_a=True, name="bwd_dW2")
    db2 = dpred.reduce(tir.ReduceOp.SUM, axis=0, name="bwd_db2")
    dh1 = dpred.matmul(W2, trans_b=True, name="bwd_dH1")
    dz1 = tir.nn.relu_grad(g, z1, dh1, name="bwd_dZ1")
    dW1 = X.matmul(dz1, trans_a=True, name="bwd_dW1")
    db1 = dz1.reduce(tir.ReduceOp.SUM, axis=0, name="bwd_db1")

    tir.nn.adamw_update(g, W1, dW1, mW1, vW1, u_adam, name="adamw_W1")
    tir.nn.adamw_update(g, b1, db1, mb1, vb1, u_adam, name="adamw_b1")
    tir.nn.adamw_update(g, W2, dW2, mW2, vW2, u_adam, name="adamw_W2")
    tir.nn.adamw_update(g, b2, db2, mb2, vb2, u_adam, name="adamw_b2")

    cg = g.compile()
    rng = np.random.default_rng(42)
    W1_0 = rng.normal(0, 0.2, (Din, H)).astype(np.float32)
    b1_0 = rng.normal(0, 0.1, (H,)).astype(np.float32)
    W2_0 = rng.normal(0, 0.2, (H, Dout)).astype(np.float32)
    b2_0 = rng.normal(0, 0.1, (Dout,)).astype(np.float32)
    batches = [(rng.normal(0, 1, (B, Din)).astype(np.float32),
                rng.normal(0, 1, (B, Dout)).astype(np.float32)) for _ in range(5)]

    results = {}
    for label, be in [("RefInterp", tir.Backend.REF_INTERP),
                      ("AVX2", tir.Backend.CPU_UJIT),
                      ("SSE2", tir.Backend.CPU_UJIT_SSE2)]:
        rt = cg.instantiate(backend=be, io_slots=2)
        rt.import_state("layer1.weight", W1_0)
        rt.import_state("layer1.bias", b1_0)
        rt.import_state("layer2.weight", W2_0)
        rt.import_state("layer2.bias", b2_0)
        for step, (xb, yb) in enumerate(batches, start=1):
            slot = (step - 1) % 2
            rt.input_view("X", slot)[:] = xb
            rt.input_view("Y", slot)[:] = yb
            rt.run(slot=slot, uniforms=tir.nn.adamw_step_dict(step))
        results[label] = (rt.export_state("layer1.weight"), rt.export_state("layer2.weight"))

    err_avx = max(np.max(np.abs(results["AVX2"][0] - results["RefInterp"][0])),
                  np.max(np.abs(results["AVX2"][1] - results["RefInterp"][1])))
    err_sse = max(np.max(np.abs(results["SSE2"][0] - results["RefInterp"][0])),
                  np.max(np.abs(results["SSE2"][1] - results["RefInterp"][1])))
    assert err_avx < 1e-5 and err_sse < 1e-5
    print(f"[PASS] Python Whole-Step MLP (Graph + nn.py) | AVX2 err={err_avx:.2e} | SSE2 err={err_sse:.2e}")


def test_symbolic_graph_python():
    T_MAX, D = 16, 10
    g = tir.Graph()
    sT = g.uniform("T_cur")
    A = g.input("A", [T_MAX, D], syms=[sT, -1])
    B = g.input("B", [T_MAX, D], syms=[sT, -1])
    C = g.elem(tir.ElemOp.ADD, [A, B], name="add_sym")
    O = g.output("O", [T_MAX, D], syms=[sT, -1])

    k = tir.Kernel("copy_sym")
    pc = k.param("C", [T_MAX, D], is_write=False)
    po = k.param("O", [T_MAX, D], is_write=True)
    ls = k.scalar("T_cur")
    with k.map([T_MAX, D], syms=[ls, -1]):
        k.store(po, k.load(pc, [D, 1]), [D, 1])
    g.custom("copy_sym", k, [C], [O], [], [sT])

    cg = g.compile()
    rt = cg.instantiate(backend=tir.Backend.CPU_UJIT, io_slots=1)
    a_val = np.arange(T_MAX * D, dtype=np.float32).reshape(T_MAX, D)
    b_val = np.full((T_MAX, D), 3.0, dtype=np.float32)
    rt.input_view("A", 0)[:] = a_val
    rt.input_view("B", 0)[:] = b_val
    for t_cur in (0, 5, 13, 16):
        rt.run(slot=0, uniforms={"T_cur": float(t_cur)})
        out = rt.output_view("O", 0)
        if t_cur > 0:
            assert np.allclose(out[:t_cur], a_val[:t_cur] + b_val[:t_cur])
    print("[PASS] Python Symbolic Graph (T_cur=0,5,13,16)")


if __name__ == "__main__":
    test_ir_parse_and_passes()
    test_whole_step_mlp_python()
    test_symbolic_graph_python()
    print("ALL LAYERED PYTHON TESTS PASSED!")
