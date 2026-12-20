"""Numerical & performance benchmark: TileIR (CPU uJIT) vs PyTorch CPU."""

import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

import tileir as tir
from tileir import Backend, DType, Graph, Tape, Var


def bench_ms(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def run_op_pair(name: str, shape_desc: str, tir_setup, torch_setup,
                check_grad: bool = True, warmup: int = 10, iters: int = 50):
    rt, tir_out_name, tir_grad_name, tir_run = tir_setup()
    t_out, t_grad, torch_run = torch_setup()

    tir_run()
    torch_run()

    out_tir = np.asarray(rt.output_view(tir_out_name), dtype=np.float32)
    out_ref = t_out().detach().float().numpy()
    fwd_err = float(np.max(np.abs(out_tir - out_ref)))

    bwd_err = None
    if check_grad and tir_grad_name is not None and t_grad is not None:
        g_tir = np.asarray(rt.output_view(tir_grad_name), dtype=np.float32)
        g_ref = t_grad().detach().float().numpy()
        bwd_err = float(np.max(np.abs(g_tir - g_ref)))

    ms_tir = bench_ms(tir_run, warmup=warmup, iters=iters)
    ms_pt = bench_ms(torch_run, warmup=warmup, iters=iters)
    ratio = ms_pt / max(ms_tir, 1e-9)
    bwd_str = f"{bwd_err:.2e}" if bwd_err is not None else "   n/a  "
    print(f"{name:<24} {shape_desc:<18} | fwd_err={fwd_err:.2e} bwd_err={bwd_str} | "
          f"TileIR={ms_tir:7.3f}ms  Torch={ms_pt:7.3f}ms  ({ratio:5.2f}x)")


def main():
    n_threads = torch.get_num_threads()
    os.environ["TILEIR_NUM_THREADS"] = str(n_threads)
    rng = np.random.default_rng(42)

    print(f"=== TileIR (CPU uJIT) vs PyTorch {torch.__version__} (threads={n_threads}, os.cpu_count={os.cpu_count()}) ===")
    print("-" * 114)

    # 1. GEMM (F32)
    for M, K, N in [(128, 128, 128), (256, 256, 256), (512, 512, 512)]:
        a_np = rng.standard_normal((M, K)).astype(np.float32)
        b_np = rng.standard_normal((K, N)).astype(np.float32)

        def _tir(a_np=a_np, b_np=b_np):
            g = Graph()
            ta = g.input("a", a_np.shape, dtype=DType.F32)
            tb = g.input("b", b_np.shape, dtype=DType.F32)
            tape = Tape(g)
            vc = tir.matmul(Var(ta, tape), Var(tb, tape))
            o = g.output("out", vc.shape, dtype=DType.F32)
            g.cast(vc.tensor, DType.F32, out=o)
            rt = g.compile().instantiate(backend=Backend.CPU_UJIT)
            rt.input_view("a")[:] = a_np
            rt.input_view("b")[:] = b_np
            return rt, "out", None, rt.run

        def _pt(a_np=a_np, b_np=b_np):
            ta = torch.from_numpy(a_np)
            tb = torch.from_numpy(b_np)
            box = [None]
            def _run():
                with torch.no_grad():
                    box[0] = ta @ tb
            return (lambda: box[0]), None, _run

        run_op_pair("GEMM F32", f"{M}x{K}x{N}", _tir, _pt, check_grad=False,
                    iters=30 if M <= 256 else 15)

    # 2. Elementwise / Activations (Fwd + Bwd)
    for op_name, tir_fn, pt_fn in [
        ("GELU (fwd+bwd)", lambda v: tir.gelu(v), lambda t: F.gelu(t, approximate="tanh")),
        ("SiLU (fwd+bwd)", lambda v: tir.silu(v), lambda t: F.silu(t)),
    ]:
        x_np = rng.standard_normal((256, 1024)).astype(np.float32)
        dy_np = rng.standard_normal((256, 1024)).astype(np.float32)

        def _tir(x_np=x_np, dy_np=dy_np, tir_fn=tir_fn):
            g = Graph()
            tx = g.input("x", x_np.shape, dtype=DType.F32)
            tdy = g.input("dy", dy_np.shape, dtype=DType.F32)
            tape = Tape(g)
            vx = Var(tx, tape, requires_grad=True)
            vy = tir_fn(vx)
            tape.backward(vy, root_grad=tdy)
            o = g.output("out", vy.shape, dtype=DType.F32)
            dx = g.output("dx", x_np.shape, dtype=DType.F32)
            g.cast(vy.tensor, DType.F32, out=o)
            g.cast(vx.grad, DType.F32, out=dx)
            rt = g.compile().instantiate(backend=Backend.CPU_UJIT)
            rt.input_view("x")[:] = x_np
            rt.input_view("dy")[:] = dy_np
            return rt, "out", "dx", rt.run

        def _pt(x_np=x_np, dy_np=dy_np, pt_fn=pt_fn):
            tx = torch.from_numpy(x_np.copy()).requires_grad_(True)
            tdy = torch.from_numpy(dy_np)
            box = [None]
            def _run():
                tx.grad = None
                y = pt_fn(tx)
                y.backward(tdy)
                box[0] = y
            return (lambda: box[0]), (lambda: tx.grad), _run

        run_op_pair(op_name, "[256,1024]", _tir, _pt)

    # 3. LayerNorm & Softmax (Fwd + Bwd)
    x_np = rng.standard_normal((128, 512)).astype(np.float32)
    w_np = rng.standard_normal((512,)).astype(np.float32)
    b_np = rng.standard_normal((512,)).astype(np.float32)
    dy_np = rng.standard_normal((128, 512)).astype(np.float32)

    def _tir_ln():
        g = Graph()
        tx = g.input("x", x_np.shape, dtype=DType.F32)
        tw = g.input("w", w_np.shape, dtype=DType.F32)
        tb = g.input("b", b_np.shape, dtype=DType.F32)
        tdy = g.input("dy", dy_np.shape, dtype=DType.F32)
        tape = Tape(g)
        vx = Var(tx, tape, requires_grad=True)
        vy = tir.layernorm(vx, Var(tw, tape, True), Var(tb, tape, True), eps=1e-5)
        tape.backward(vy, root_grad=tdy)
        o = g.output("out", vy.shape, dtype=DType.F32)
        dx = g.output("dx", x_np.shape, dtype=DType.F32)
        g.cast(vy.tensor, DType.F32, out=o)
        g.cast(vx.grad, DType.F32, out=dx)
        rt = g.compile().instantiate(backend=Backend.CPU_UJIT)
        rt.input_view("x")[:] = x_np
        rt.input_view("w")[:] = w_np
        rt.input_view("b")[:] = b_np
        rt.input_view("dy")[:] = dy_np
        return rt, "out", "dx", rt.run

    def _pt_ln():
        tx = torch.from_numpy(x_np.copy()).requires_grad_(True)
        tw = torch.from_numpy(w_np.copy()).requires_grad_(True)
        tb = torch.from_numpy(b_np.copy()).requires_grad_(True)
        tdy = torch.from_numpy(dy_np)
        box = [None]
        def _run():
            tx.grad = tw.grad = tb.grad = None
            y = F.layer_norm(tx, (512,), tw, tb, eps=1e-5)
            y.backward(tdy)
            box[0] = y
        return (lambda: box[0]), (lambda: tx.grad), _run

    run_op_pair("LayerNorm (fwd+bwd)", "[128,512]", _tir_ln, _pt_ln)

    def _tir_sm():
        g = Graph()
        tx = g.input("x", x_np.shape, dtype=DType.F32)
        tdy = g.input("dy", dy_np.shape, dtype=DType.F32)
        tape = Tape(g)
        vx = Var(tx, tape, requires_grad=True)
        vy = tir.softmax(vx, axis=-1)
        tape.backward(vy, root_grad=tdy)
        o = g.output("out", vy.shape, dtype=DType.F32)
        dx = g.output("dx", x_np.shape, dtype=DType.F32)
        g.cast(vy.tensor, DType.F32, out=o)
        g.cast(vx.grad, DType.F32, out=dx)
        rt = g.compile().instantiate(backend=Backend.CPU_UJIT)
        rt.input_view("x")[:] = x_np
        rt.input_view("dy")[:] = dy_np
        return rt, "out", "dx", rt.run

    def _pt_sm():
        tx = torch.from_numpy(x_np.copy()).requires_grad_(True)
        tdy = torch.from_numpy(dy_np)
        box = [None]
        def _run():
            tx.grad = None
            y = F.softmax(tx, dim=-1)
            y.backward(tdy)
            box[0] = y
        return (lambda: box[0]), (lambda: tx.grad), _run

    run_op_pair("Softmax (fwd+bwd)", "[128,512]", _tir_sm, _pt_sm)

    # 4. Pooling & Indexing (Fwd + Bwd)
    p_np = rng.standard_normal((4, 16, 32, 32)).astype(np.float32)
    pdy_np = rng.standard_normal((4, 16, 32, 32)).astype(np.float32)

    for pname, tir_p, pt_p in [
        ("MaxPool2d 3x3p1 fwd", lambda v: tir.maxpool2d(v, 3, 1, 1), lambda t: F.max_pool2d(t, 3, 1, 1)),
        ("AvgPool2d 3x3p1 fwd", lambda v: tir.avgpool2d(v, 3, 1, 1, True), lambda t: F.avg_pool2d(t, 3, 1, 1, count_include_pad=True)),
    ]:
        def _tir_pf(tir_p=tir_p):
            g = Graph()
            tx = g.input("x", p_np.shape, dtype=DType.F32)
            tape = Tape(g)
            vy = tir_p(Var(tx, tape))
            o = g.output("out", vy.shape, dtype=DType.F32)
            g.cast(vy.tensor, DType.F32, out=o)
            rt = g.compile().instantiate(backend=Backend.CPU_UJIT)
            rt.input_view("x")[:] = p_np
            return rt, "out", None, rt.run

        def _pt_pf(pt_p=pt_p):
            tx = torch.from_numpy(p_np.copy())
            box = [None]
            def _run():
                with torch.no_grad():
                    box[0] = pt_p(tx)
            return (lambda: box[0]), None, _run

        run_op_pair(pname, "[4,16,32,32]", _tir_pf, _pt_pf, check_grad=False)

    for pname, tir_p, pt_p in [
        ("MaxPool2d 3x3p1 f+b", lambda v: tir.maxpool2d(v, 3, 1, 1), lambda t: F.max_pool2d(t, 3, 1, 1)),
        ("AvgPool2d 3x3p1 f+b", lambda v: tir.avgpool2d(v, 3, 1, 1, True), lambda t: F.avg_pool2d(t, 3, 1, 1, count_include_pad=True)),
        ("AvgPool2d nopad f+b", lambda v: tir.avgpool2d(v, 3, 1, 1, False), lambda t: F.avg_pool2d(t, 3, 1, 1, count_include_pad=False)),
    ]:
        def _tir_p(tir_p=tir_p):
            g = Graph()
            tx = g.input("x", p_np.shape, dtype=DType.F32)
            tdy = g.input("dy", pdy_np.shape, dtype=DType.F32)
            tape = Tape(g)
            vx = Var(tx, tape, requires_grad=True)
            vy = tir_p(vx)
            tape.backward(vy, root_grad=tdy)
            o = g.output("out", vy.shape, dtype=DType.F32)
            dx = g.output("dx", p_np.shape, dtype=DType.F32)
            g.cast(vy.tensor, DType.F32, out=o)
            g.cast(vx.grad, DType.F32, out=dx)
            rt = g.compile().instantiate(backend=Backend.CPU_UJIT)
            rt.input_view("x")[:] = p_np
            rt.input_view("dy")[:] = pdy_np
            return rt, "out", "dx", rt.run

        def _pt_p(pt_p=pt_p):
            tx = torch.from_numpy(p_np.copy()).requires_grad_(True)
            tdy = torch.from_numpy(pdy_np)
            box = [None]
            def _run():
                tx.grad = None
                y = pt_p(tx)
                y.backward(tdy)
                box[0] = y
            return (lambda: box[0]), (lambda: tx.grad), _run

        run_op_pair(pname, "[4,16,32,32]", _tir_p, _pt_p)

    # Gather + ScatterReduce(amax)
    gx_np = rng.standard_normal((64, 32, 32)).astype(np.float32)
    gidx_np = rng.integers(0, 32, size=(64, 32, 32), dtype=np.int64)
    gdy_np = rng.standard_normal((64, 32, 32)).astype(np.float32)

    def _tir_g():
        g = Graph()
        tx = g.input("x", gx_np.shape, dtype=DType.F32)
        tidx = g.input("idx", gidx_np.shape, dtype=DType.I64)
        tdy = g.input("dy", gdy_np.shape, dtype=DType.F32)
        tape = Tape(g)
        vx = Var(tx, tape, requires_grad=True)
        vy = tir.gather(vx, 1, Var(tidx, tape))
        tape.backward(vy, root_grad=tdy)
        o = g.output("out", vy.shape, dtype=DType.F32)
        dx = g.output("dx", gx_np.shape, dtype=DType.F32)
        g.cast(vy.tensor, DType.F32, out=o)
        g.cast(vx.grad, DType.F32, out=dx)
        rt = g.compile().instantiate(backend=Backend.CPU_UJIT)
        rt.input_view("x")[:] = gx_np
        rt.input_view("idx")[:] = gidx_np
        rt.input_view("dy")[:] = gdy_np
        return rt, "out", "dx", rt.run

    def _pt_g():
        tx = torch.from_numpy(gx_np.copy()).requires_grad_(True)
        tidx = torch.from_numpy(gidx_np)
        tdy = torch.from_numpy(gdy_np)
        box = [None]
        def _run():
            tx.grad = None
            y = torch.gather(tx, 1, tidx)
            y.backward(tdy)
            box[0] = y
        return (lambda: box[0]), (lambda: tx.grad), _run

    run_op_pair("Gather (fwd+bwd)", "[64,32,32]", _tir_g, _pt_g)

    # 5. End-to-End 3-Layer MLP Training Step (Fwd + Bwd + AdamW)
    B, D0, D1, D2, D3 = 64, 128, 256, 128, 32
    mx = rng.standard_normal((B, D0)).astype(np.float32)
    my = rng.standard_normal((B, D3)).astype(np.float32)
    w1 = (rng.standard_normal((D0, D1)) * 0.1).astype(np.float32)
    b1 = np.zeros((D1,), dtype=np.float32)
    w2 = (rng.standard_normal((D1, D2)) * 0.1).astype(np.float32)
    b2 = np.zeros((D2,), dtype=np.float32)
    w3 = (rng.standard_normal((D2, D3)) * 0.1).astype(np.float32)
    b3 = np.zeros((D3,), dtype=np.float32)

    # TileIR MLP
    g = Graph()
    tx = g.input("x", (B, D0), dtype=DType.F32)
    ty = g.input("y", (B, D3), dtype=DType.F32)
    tloss = g.output("loss", (1,), dtype=DType.F32)
    tape = Tape(g)
    l1 = tir.Linear(D0, D1, name="l1")
    l2 = tir.Linear(D1, D2, name="l2")
    l3 = tir.Linear(D2, D3, name="l3")
    l1.weight.data[:] = w1; l1.bias.data[:] = b1
    l2.weight.data[:] = w2; l2.bias.data[:] = b2
    l3.weight.data[:] = w3; l3.bias.data[:] = b3
    params = l1.parameters() + l2.parameters() + l3.parameters()
    h = tir.silu(l1(Var(tx, tape)))
    h = tir.silu(l2(h))
    pred = l3(h)
    loss_v = tir.mse_loss(pred, Var(ty, tape), tloss)
    tape.backward(loss_v)
    opt = tir.AdamW(params, lr=1e-3, weight_decay=0.01)
    opt.build_step(g)
    rt_mlp = g.compile().instantiate(backend=Backend.CPU_UJIT)
    for p in params:
        rt_mlp.import_state(p.name, p.data)
    opt.init_states(rt_mlp)
    rt_mlp.input_view("x")[:] = mx
    rt_mlp.input_view("y")[:] = my

    # PyTorch MLP
    pt_l1 = torch.nn.Linear(D0, D1)
    pt_l2 = torch.nn.Linear(D1, D2)
    pt_l3 = torch.nn.Linear(D2, D3)
    with torch.no_grad():
        pt_l1.weight.copy_(torch.from_numpy(w1.T)); pt_l1.bias.copy_(torch.from_numpy(b1))
        pt_l2.weight.copy_(torch.from_numpy(w2.T)); pt_l2.bias.copy_(torch.from_numpy(b2))
        pt_l3.weight.copy_(torch.from_numpy(w3.T)); pt_l3.bias.copy_(torch.from_numpy(b3))
    pt_opt = torch.optim.AdamW(list(pt_l1.parameters()) + list(pt_l2.parameters()) + list(pt_l3.parameters()),
                               lr=1e-3, weight_decay=0.01)
    pt_x = torch.from_numpy(mx)
    pt_y = torch.from_numpy(my)

    # Compare 10 training steps numerically first
    step_i = [0]
    def tir_mlp_step():
        step_i[0] += 1
        rt_mlp.run(uniforms=opt.step_uniforms(step_i[0]))

    pt_loss_val = [0.0]
    def pt_mlp_step():
        pt_opt.zero_grad(set_to_none=True)
        p = pt_l3(F.silu(pt_l2(F.silu(pt_l1(pt_x)))))
        l = F.mse_loss(p, pt_y)
        l.backward()
        pt_opt.step()
        pt_loss_val[0] = float(l.item())

    max_loss_diff = 0.0
    for _ in range(10):
        tir_mlp_step()
        pt_mlp_step()
        max_loss_diff = max(max_loss_diff, abs(float(rt_mlp.output_view("loss")[0]) - pt_loss_val[0]))

    ms_tir_mlp = bench_ms(tir_mlp_step, warmup=10, iters=50)
    ms_pt_mlp = bench_ms(pt_mlp_step, warmup=10, iters=50)
    print("-" * 114)
    print(f"{'MLP Train (Fwd+Bwd+AdamW)':<24} {'B=64 128-256-128-32':<18} | 10-step loss_err={max_loss_diff:.2e}   | "
          f"TileIR={ms_tir_mlp:7.3f}ms  Torch={ms_pt_mlp:7.3f}ms  ({ms_pt_mlp/ms_tir_mlp:5.2f}x)")

    # 6. End-to-End 2-Layer Mini-GPT Training Step (Fwd + Bwd + AdamW)
    GB, GT, GD, GH, GV = 4, 16, 64, 4, 64
    tok_np = rng.integers(0, GV, size=(GB, GT), dtype=np.int32)
    tgt_np = rng.integers(0, GV, size=(GB, GT), dtype=np.int32)

    g_gpt = Graph()
    t_tok = g_gpt.input("tok", (GB, GT), dtype=DType.I32)
    t_tgt = g_gpt.input("tgt", (GB, GT), dtype=DType.I32)
    t_gpt_loss = g_gpt.output("loss", (1,), dtype=DType.F32)
    tape_g = Tape(g_gpt)
    gpt = tir.MiniGPT(vocab_size=GV, seq_len=GT, dim=GD, n_heads=GH, n_layers=2, hidden_dim=GD * 2, use_rope=False)
    logits_v = gpt(Var(t_tok, tape_g))
    loss_g = tir.cross_entropy_loss(logits_v, Var(t_tgt, tape_g), t_gpt_loss)
    tape_g.backward(loss_g)
    opt_g = tir.AdamW(gpt.parameters(), lr=1e-3, weight_decay=0.01)
    opt_g.build_step(g_gpt)
    rt_gpt = g_gpt.compile().instantiate(backend=Backend.CPU_UJIT)
    for p in gpt.parameters():
        rt_gpt.import_state(p.name, p.data)
    opt_g.init_states(rt_gpt)
    rt_gpt.input_view("tok")[:] = tok_np
    rt_gpt.input_view("tgt")[:] = tgt_np

    # Equivalent PyTorch 2-Layer Mini-GPT
    class PtMiniGPT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tok_emb = torch.nn.Embedding(GV, GD)
            self.pos_emb = torch.nn.Parameter(torch.randn(GT, GD) * 0.02)
            self.blocks = torch.nn.ModuleList([
                torch.nn.ModuleDict({
                    "n1": torch.nn.RMSNorm(GD, eps=1e-5),
                    "wq": torch.nn.Linear(GD, GD, bias=False),
                    "wk": torch.nn.Linear(GD, GD, bias=False),
                    "wv": torch.nn.Linear(GD, GD, bias=False),
                    "wo": torch.nn.Linear(GD, GD, bias=False),
                    "n2": torch.nn.RMSNorm(GD, eps=1e-5),
                    "wg": torch.nn.Linear(GD, GD * 2, bias=False),
                    "wu": torch.nn.Linear(GD, GD * 2, bias=False),
                    "wd": torch.nn.Linear(GD * 2, GD, bias=False),
                }) for _ in range(2)
            ])
            self.norm_f = torch.nn.RMSNorm(GD, eps=1e-5)
            self.lm_head = torch.nn.Linear(GD, GV, bias=False)

        def forward(self, idx):
            b, t = idx.shape
            x = self.tok_emb(idx) + self.pos_emb[:t]
            mask = torch.triu(torch.full((t, t), float("-inf")), diagonal=1)
            for blk in self.blocks:
                h = blk["n1"](x)
                q = blk["wq"](h).view(b, t, GH, GD // GH).transpose(1, 2)
                k = blk["wk"](h).view(b, t, GH, GD // GH).transpose(1, 2)
                v = blk["wv"](h).view(b, t, GH, GD // GH).transpose(1, 2)
                att = F.softmax((q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(GD // GH)) + mask, dim=-1)
                ctx = (att @ v).transpose(1, 2).contiguous().view(b, t, GD)
                x = x + blk["wo"](ctx)
                h2 = blk["n2"](x)
                x = x + blk["wd"](F.silu(blk["wg"](h2)) * blk["wu"](h2))
            return self.lm_head(self.norm_f(x))

    pt_gpt = PtMiniGPT()
    pt_opt_g = torch.optim.AdamW(pt_gpt.parameters(), lr=1e-3, weight_decay=0.01)
    pt_tok = torch.from_numpy(tok_np).long()
    pt_tgt = torch.from_numpy(tgt_np).long()

    g_step = [0]
    def tir_gpt_step():
        g_step[0] += 1
        rt_gpt.run(uniforms=opt_g.step_uniforms(g_step[0]))

    def pt_gpt_step():
        pt_opt_g.zero_grad(set_to_none=True)
        logits = pt_gpt(pt_tok)
        loss = F.cross_entropy(logits.view(-1, GV), pt_tgt.view(-1))
        loss.backward()
        pt_opt_g.step()

    ms_tir_gpt = bench_ms(tir_gpt_step, warmup=5, iters=30)
    ms_pt_gpt = bench_ms(pt_gpt_step, warmup=5, iters=30)
    print(f"{'Mini-GPT 2L (Fwd+Bwd+Opt)':<24} {'B=4 T=16 D=64 H=4':<18} | {'(same arch, ~87K params)':<26} | "
          f"TileIR={ms_tir_gpt:7.3f}ms  Torch={ms_pt_gpt:7.3f}ms  ({ms_pt_gpt/ms_tir_gpt:5.2f}x)")


if __name__ == "__main__":
    main()
