from __future__ import annotations

from collections import defaultdict
import time
import pytest

import tilefusion as tf
import tilefusion.nn as nn
import tilefusion.nn.functional as F
import tilefusion.optim as optim
from tilefusion._typing import ConvLayout


class BatchNorm2d(nn.Module):
    """Fused Tier-2 BatchNorm2d supporting both NCHW and NHWC layouts."""

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        track_running_stats: bool = False,
        layout: ConvLayout = "nhwc",
        device=None,
        dtype=None,
    ):
        super().__init__()
        self._inner = nn.BatchNorm2d(
            num_features,
            eps=eps,
            momentum=momentum,
            affine=True,
            track_running_stats=track_running_stats,
            layout=layout,
            device=device,
            dtype=dtype,
        )

    def forward(self, x: tf.Tensor) -> tf.Tensor:
        return self._inner(x)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(
        self,
        in_planes: int,
        planes: int,
        stride: int = 1,
        *,
        use_bn: bool = True,
        track_running_stats: bool = False,
        layout: ConvLayout = "nhwc",
        dtype=tf.float16,
        device="cuda",
    ):
        super().__init__()
        self.layout = layout
        self.use_bn = use_bn
        self.conv1 = nn.Conv2d(
            in_planes,
            planes,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=not use_bn,
            layout=layout,
            dtype=dtype,
            device=device,
        )
        self.conv2 = nn.Conv2d(
            planes,
            planes,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=not use_bn,
            layout=layout,
            dtype=dtype,
            device=device,
        )
        if use_bn:
            self.bn1 = BatchNorm2d(planes, track_running_stats=track_running_stats, layout=layout, dtype=dtype, device=device)
            self.bn2 = BatchNorm2d(planes, track_running_stats=track_running_stats, layout=layout, dtype=dtype, device=device)
        if stride != 1 or in_planes != planes:
            down_layers: list[nn.Module] = [
                nn.Conv2d(
                    in_planes,
                    planes,
                    kernel_size=1,
                    stride=stride,
                    bias=not use_bn,
                    layout=layout,
                    dtype=dtype,
                    device=device,
                )
            ]
            if use_bn:
                down_layers.append(BatchNorm2d(planes, track_running_stats=track_running_stats, layout=layout, dtype=dtype, device=device))
            self.downsample: nn.Module | None = nn.Sequential(*down_layers)
        else:
            self.downsample = None

    def forward(self, x: tf.Tensor) -> tf.Tensor:
        identity = x
        out = self.conv1(x)
        if self.use_bn:
            out = self.bn1(out)
        out = F.relu(out)

        out = self.conv2(out)
        if self.use_bn:
            out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        return F.relu(out + identity)


class ResNet18(nn.Module):
    def __init__(
        self,
        num_classes: int = 1000,
        *,
        in_channels: int = 4,
        base_width: int = 64,
        use_bn: bool = True,
        track_running_stats: bool = False,
        layout: ConvLayout = "nhwc",
        dtype=tf.float16,
        device="cuda",
    ):
        super().__init__()
        self.layout = layout
        self.use_bn = use_bn
        self.in_planes = base_width
        self.conv1 = nn.Conv2d(
            in_channels,
            base_width,
            kernel_size=3,
            stride=2,
            padding=1,
            bias=not use_bn,
            layout=layout,
            dtype=dtype,
            device=device,
        )
        if use_bn:
            self.bn1 = BatchNorm2d(base_width, track_running_stats=track_running_stats, layout=layout, dtype=dtype, device=device)
        self.layer1 = self._make_layer(base_width, 2, stride=1, use_bn=use_bn, track_running_stats=track_running_stats, layout=layout, dtype=dtype, device=device)
        self.layer2 = self._make_layer(base_width * 2, 2, stride=2, use_bn=use_bn, track_running_stats=track_running_stats, layout=layout, dtype=dtype, device=device)
        self.layer3 = self._make_layer(base_width * 4, 2, stride=2, use_bn=use_bn, track_running_stats=track_running_stats, layout=layout, dtype=dtype, device=device)
        self.layer4 = self._make_layer(base_width * 8, 2, stride=2, use_bn=use_bn, track_running_stats=track_running_stats, layout=layout, dtype=dtype, device=device)
        self.fc = nn.Linear(base_width * 8, num_classes, dtype=dtype, device=device)

    def _make_layer(
        self,
        planes: int,
        blocks: int,
        stride: int,
        *,
        use_bn: bool,
        track_running_stats: bool,
        layout: ConvLayout,
        dtype,
        device,
    ) -> nn.Sequential:
        layers = [BasicBlock(self.in_planes, planes, stride=stride, use_bn=use_bn, track_running_stats=track_running_stats, layout=layout, dtype=dtype, device=device)]
        self.in_planes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.in_planes, planes, stride=1, use_bn=use_bn, track_running_stats=track_running_stats, layout=layout, dtype=dtype, device=device))
        return nn.Sequential(*layers)

    def forward(self, x: tf.Tensor) -> tf.Tensor:
        out = self.conv1(x)
        if self.use_bn:
            out = self.bn1(out)
        out = F.relu(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        if self.layout == "nhwc":
            out = out.mean(dim=(1, 2))
        else:
            out = out.mean(dim=(2, 3))
        return self.fc(out)


def _resnet18_conv_flops(n: int, h: int, w: int, in_c: int = 4, base: int = 64) -> int:
    """Exact ResNet-18 forward Conv2d + Linear FLOPs (2 * MACs) for stride-2 3x3 stem."""
    total = 0
    # Stem conv1: k=3, s=2
    oh, ow = (h + 1) // 2, (w + 1) // 2
    total += 2 * n * base * oh * ow * in_c * 9
    cur_c = base
    for stage_idx, planes in enumerate([base, base * 2, base * 4, base * 8]):
        stride = 1 if stage_idx == 0 else 2
        nxt_h = oh if stride == 1 else (oh + 1) // 2
        nxt_w = ow if stride == 1 else (ow + 1) // 2
        # Block 0
        total += 2 * n * planes * nxt_h * nxt_w * cur_c * 9
        total += 2 * n * planes * nxt_h * nxt_w * planes * 9
        if stride != 1 or cur_c != planes:
            total += 2 * n * planes * nxt_h * nxt_w * cur_c * 1
        # Block 1
        total += 2 * n * planes * nxt_h * nxt_w * planes * 9
        total += 2 * n * planes * nxt_h * nxt_w * planes * 9
        cur_c, oh, ow = planes, nxt_h, nxt_w
    return total


def _classify_kernel(name: str) -> str:
    if "conv2d_bwd_in" in name or "conv2d_backward_input" in name:
        return "conv2d_bwd_in"
    if "conv2d_bwd_w" in name or "conv2d_backward_weight" in name:
        return "conv2d_bwd_w"
    if "conv2d_1x1" in name:
        return "conv2d_1x1_fwd"
    if "conv2d" in name:
        return "conv2d_fwd"
    if "matmul" in name:
        return "matmul"
    if "reduce" in name:
        return "reduce"
    if "pointwise" in name:
        return "pointwise"
    if "cross_entropy" in name or "ce_bwd" in name:
        return "cross_entropy"
    if "adamw" in name or "sgd" in name or "bucket" in name:
        return "optimizer"
    return f"other:{name}"


def _profile_step(
    label: str,
    fn,
    *,
    warmup: int = 2,
    iters: int = 5,
    flops_fwd: int = 0,
    top_n: int = 8,
):
    for _ in range(warmup):
        fn()
    tf.cuda.synchronize()

    wall_times = []
    for _ in range(iters):
        tf.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        tf.cuda.synchronize()
        t1 = time.perf_counter()
        wall_times.append((t1 - t0) * 1000.0)

    wall_times.sort()
    wall_med_ms = wall_times[len(wall_times) // 2]

    with tf.cuda.profile(clear=True, print_summary=False, label=label) as sess:
        fn()
        tf.cuda.synchronize()

    rep_profs = sess.profiles
    cat_ms = defaultdict(float)
    cat_cnt = defaultdict(int)
    total_gpu_ms = 0.0
    total_cpu_launch_ms = 0.0
    total_kernels = 0
    all_records = []

    for p in rep_profs:
        total_gpu_ms += float(p.get("total_gpu_ms", 0.0))
        for k in p.get("records", []):
            name = str(k.get("name", ""))
            cat = _classify_kernel(name)
            dur = float(k.get("gpu_time_ms", 0.0))
            cpu_us = float(k.get("cpu_launch_us", 0.0))
            cat_ms[cat] += dur
            cat_cnt[cat] += 1
            total_cpu_launch_ms += cpu_us / 1000.0
            total_kernels += 1
            all_records.append(k)

    # Fwd + dX + dW ~= 3 * flops_fwd
    tflops = (3.0 * flops_fwd / (wall_med_ms * 1e-3)) / 1e12 if flops_fwd > 0 and wall_med_ms > 0 else 0.0
    gpu_tflops = (3.0 * flops_fwd / (total_gpu_ms * 1e-3)) / 1e12 if flops_fwd > 0 and total_gpu_ms > 0 else 0.0

    print(f"\n=== [{label}] ===")
    print(
        f"wall_med={wall_med_ms:.2f} ms | gpu_sum={total_gpu_ms:.2f} ms | "
        f"cpu_launch={total_cpu_launch_ms:.2f} ms | kernels/step={total_kernels} (profs={len(rep_profs)}) | "
        f"wall_eff={tflops:.2f} TF/s | gpu_eff={gpu_tflops:.2f} TF/s"
    )
    for cat, ms in sorted(cat_ms.items(), key=lambda kv: -kv[1]):
        pct = 100.0 * ms / max(total_gpu_ms, 1e-9)
        print(f"  {cat:<18s}: {ms:7.3f} ms ({pct:5.1f}%)  [calls={cat_cnt[cat]}]")

    if top_n > 0 and all_records:
        all_records.sort(key=lambda r: -float(r.get("gpu_time_ms", 0.0)))
        print("  Top kernels:")
        for r in all_records[:top_n]:
            print(
                f"    - {str(r.get('name', '')):<36s} {float(r.get('gpu_time_ms', 0.0)):6.3f} ms "
                f"grid={r.get('grid')} blk={r.get('block_x')} W={r.get('num_warps')} "
                f"S={r.get('num_stages')} smem={r.get('shared_bytes')}B"
            )

    return {
        "wall_med_ms": wall_med_ms,
        "gpu_ms": total_gpu_ms,
        "cpu_launch_ms": total_cpu_launch_ms,
        "kernels": total_kernels,
        "cat_ms": dict(cat_ms),
        "cat_cnt": dict(cat_cnt),
        "tflops": tflops,
    }


def test_resnet18_training_and_bottleneck_profile():
    if not tf.cuda.is_available():
        pytest.skip("CUDA GPU required")

    hw = tf.cuda.hardware_profile()
    print(f"\nHardware: {hw}")

    batch, in_c, h, w, num_classes = 32, 4, 64, 64, 100
    flops_fwd = _resnet18_conv_flops(batch, h, w, in_c=in_c, base=64)
    print(f"ResNet-18 fwd Conv FLOPs (N={batch}, {h}x{w}): {flops_fwd / 1e9:.3f} GFLOPs (fwd+bwd ~ {3*flops_fwd/1e9:.3f} GFLOPs)")

    targets = tf.arange(0, batch, dtype=tf.int32, device="cuda") % num_classes

    # 1. ResNet-18 NHWC (with Fused BatchNorm2d): Eager vs @tf.compile
    m_nhwc_bn = ResNet18(num_classes=num_classes, in_channels=in_c, use_bn=True, layout="nhwc", dtype=tf.float16)
    opt_nhwc_bn = optim.SGD(m_nhwc_bn.parameters(), lr=1e-2, momentum=0.9, fused_bucket=True)
    x_nhwc = tf.randn(batch, h, w, in_c, dtype=tf.float16, device="cuda", seed=1)

    def eager_step_bn():
        opt_nhwc_bn.zero_grad(set_to_none=True)
        logits = m_nhwc_bn(x_nhwc)
        loss = F.cross_entropy(logits.float(), targets)
        loss.backward()
        opt_nhwc_bn.step()
        return loss

    res_eager_bn = _profile_step("ResNet18 NHWC + BN (Eager)", eager_step_bn, warmup=1, iters=3, flops_fwd=flops_fwd)

    @tf.compile(dynamic=False)
    def compiled_fwd_bwd_bn(inp: tf.Tensor, tgt: tf.Tensor) -> tf.Tensor:
        logits = m_nhwc_bn(inp)
        loss = F.cross_entropy(logits.float(), tgt)
        loss.backward()
        return loss

    def compiled_step_bn():
        opt_nhwc_bn.zero_grad(set_to_none=True)
        loss = compiled_fwd_bwd_bn(x_nhwc, targets)
        opt_nhwc_bn.step()
        return loss

    res_comp_bn = _profile_step("ResNet18 NHWC + BN (Compiled fwd+bwd)", compiled_step_bn, warmup=2, iters=3, flops_fwd=flops_fwd)
    assert res_comp_bn["wall_med_ms"] < res_eager_bn["wall_med_ms"]

    # 2. ResNet-18 NHWC without BN (Conv + Bias + ReLU only, isolating pure Conv + Epilogue)
    m_nhwc_nobn = ResNet18(num_classes=num_classes, in_channels=in_c, use_bn=False, layout="nhwc", dtype=tf.float16)
    opt_nobn = optim.SGD(m_nhwc_nobn.parameters(), lr=1e-2, momentum=0.9, fused_bucket=True)

    @tf.compile(dynamic=False)
    def compiled_fwd_bwd_nobn(inp: tf.Tensor, tgt: tf.Tensor) -> tf.Tensor:
        logits = m_nhwc_nobn(inp)
        loss = F.cross_entropy(logits.float(), tgt)
        loss.backward()
        return loss

    def compiled_step_nobn():
        opt_nobn.zero_grad(set_to_none=True)
        loss = compiled_fwd_bwd_nobn(x_nhwc, targets)
        opt_nobn.step()
        return loss

    _profile_step("ResNet18 NHWC Conv+Bias+ReLU (Compiled fwd+bwd only)", lambda: compiled_fwd_bwd_nobn(x_nhwc, targets), warmup=2, iters=3, flops_fwd=flops_fwd, top_n=12)
    res_comp_nobn = _profile_step("ResNet18 NHWC Conv+Bias+ReLU (Compiled step + fused SGD)", compiled_step_nobn, warmup=2, iters=3, flops_fwd=flops_fwd, top_n=10)

    # 3. ResNet-18 NCHW without BN (exercises NCHW->NHWC layout promotion in @tf.compile)
    m_nchw = ResNet18(num_classes=num_classes, in_channels=in_c, use_bn=False, layout="nchw", dtype=tf.float16)
    opt_nchw = optim.SGD(m_nchw.parameters(), lr=1e-2, momentum=0.9, fused_bucket=True)
    x_nchw = tf.randn(batch, in_c, h, w, dtype=tf.float16, device="cuda", seed=2)

    @tf.compile(dynamic=False)
    def compiled_fwd_bwd_nchw(inp: tf.Tensor, tgt: tf.Tensor) -> tf.Tensor:
        logits = m_nchw(inp)
        loss = F.cross_entropy(logits.float(), tgt)
        loss.backward()
        return loss

    def compiled_step_nchw():
        opt_nchw.zero_grad(set_to_none=True)
        loss = compiled_fwd_bwd_nchw(x_nchw, targets)
        opt_nchw.step()
        return loss

    res_comp_nchw = _profile_step("ResNet18 NCHW Conv+Bias+ReLU (Compiled step + fused SGD)", compiled_step_nchw, warmup=2, iters=3, flops_fwd=flops_fwd, top_n=10)

    # 4. Larger ImageNet-scale spatial resolution check (N=16, 224x224) Conv-only compiled step
    n2, h2, w2 = 16, 224, 224
    flops_224 = _resnet18_conv_flops(n2, h2, w2, in_c=in_c, base=64)
    print(f"\nResNet-18 fwd Conv FLOPs (N={n2}, {h2}x{w2}): {flops_224 / 1e9:.3f} GFLOPs (fwd+bwd ~ {3*flops_224/1e9:.3f} GFLOPs)")
    x_224 = tf.randn(n2, h2, w2, in_c, dtype=tf.float16, device="cuda", seed=3)
    t_224 = tf.arange(0, n2, dtype=tf.int32, device="cuda") % num_classes

    @tf.compile(dynamic=False)
    def compiled_fwd_bwd_224(inp: tf.Tensor, tgt: tf.Tensor) -> tf.Tensor:
        logits = m_nhwc_nobn(inp)
        loss = F.cross_entropy(logits.float(), tgt)
        loss.backward()
        return loss

    res_224 = _profile_step("ResNet18 NHWC 224x224 (Compiled fwd+bwd only)", lambda: compiled_fwd_bwd_224(x_224, t_224), warmup=1, iters=3, flops_fwd=flops_224, top_n=12)

    # 5. Closed-loop CUDAGraph Replay on 32x64x64 NHWC (eliminates host launch overhead)
    m_cg = ResNet18(num_classes=num_classes, in_channels=in_c, use_bn=False, layout="nhwc", dtype=tf.float16)
    opt_cg = optim.SGD(m_cg.parameters(), lr=1e-2, momentum=0.9, fused_bucket=True)
    loss_buf = tf.empty((1,), dtype=tf.float32, device="cuda")

    @tf.compile(dynamic=False)
    def compiled_cg_fb(inp: tf.Tensor, tgt: tf.Tensor) -> tf.Tensor:
        logits = m_cg(inp)
        loss = F.cross_entropy(logits.float(), tgt)
        loss.backward()
        return loss

    def cg_step():
        opt_cg.zero_grad(set_to_none=True)
        loss = compiled_cg_fb(x_nhwc, targets)
        loss_buf.copy_(loss.reshape(1))
        opt_cg.step()

    for _ in range(2):
        cg_step()
    tf.cuda.synchronize()
    pool = tf.cuda.graph_pool_handle()
    g = tf.cuda.CUDAGraph(pool=pool)
    with tf.cuda.graph(g, pool=pool):
        cg_step()
    tf.cuda.synchronize()

    for _ in range(2):
        g.replay()
    tf.cuda.synchronize()
    cg_times = []
    for _ in range(5):
        tf.cuda.synchronize()
        t0 = time.perf_counter()
        g.replay()
        tf.cuda.synchronize()
        cg_times.append((time.perf_counter() - t0) * 1000.0)
    cg_times.sort()
    cg_med = cg_times[len(cg_times) // 2]
    cg_tflops = (3.0 * flops_fwd) / (cg_med * 1e9)
    print(f"\n=== [ResNet18 NHWC 32x64x64 CUDAGraph Replay (fwd+bwd+SGD)] ===")
    print(f"wall_med={cg_med:.2f} ms | wall_eff={cg_tflops:.2f} TF/s")

    # 6. Inference Conv + BatchNorm(eval) + ReLU Fusion Check
    m_eval = ResNet18(num_classes=num_classes, in_channels=in_c, use_bn=True, track_running_stats=True, layout="nhwc", dtype=tf.float16)
    m_eval.eval()
    @tf.compile(dynamic=False)
    def compiled_eval_224(inp: tf.Tensor) -> tf.Tensor:
        with tf.no_grad():
            return m_eval(inp)
    expl_eval = compiled_eval_224.explain(x_224, profile=True, include_ir=False)
    bn_calls_eval = sum(1 for r in (expl_eval.profile or {}).get("records", []) if "batch_norm" in r.get("name", ""))
    eval_ms = float((expl_eval.profile or {}).get("total_gpu_ms", 0.0))
    print(f"\n=== [ResNet18 NHWC 224x224 Eval (Inference BN Fused into Conv)] ===")
    print(f"gpu_sum={eval_ms:.2f} ms | batch_norm_kernels={bn_calls_eval} | total_kernels={len((expl_eval.profile or {}).get('records', []))}")

    assert res_comp_bn["gpu_ms"] > 0.0
    assert res_comp_nobn["gpu_ms"] > 0.0
    assert res_comp_nchw["gpu_ms"] > 0.0
    assert res_224["gpu_ms"] > 0.0
    assert cg_med > 0.0
    assert bn_calls_eval == 0
