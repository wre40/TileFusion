"""Run with python tests/python/test_p4a.py cpu|cuda against the public package."""

import math
import random
import sys
import unittest

import tilefusion as tf

F = tf.nn.functional
DEVICE = "cpu"
INPUT_ERROR = (TypeError, ValueError, RuntimeError)


def tensor(data, *, requires_grad=False):
    return tf.tensor(data, device=DEVICE, requires_grad=requires_grad)


class Training(unittest.TestCase):
    def test_linear_module(self):
        layer = tf.nn.Linear(2, 3, device=DEVICE)
        weight, bias = layer.parameters()
        self.assertEqual((weight.shape, bias.shape), ((2, 3), (3,)))
        self.assertTrue(weight.requires_grad and bias.requires_grad)
        x = tensor([[1, 2], [3, 4]])
        y = layer(x)
        self.assertEqual(y.device, tf.device(DEVICE))
        self.assertEqual(y.tolist(), F.linear(x, weight, bias).tolist())
        y.sum().backward()
        self.assertEqual(weight.grad.tolist(), [[4] * 3, [6] * 3])
        self.assertEqual(bias.grad.tolist(), [2] * 3)
        tf.optim.SGD(layer.parameters(), lr=0.1).zero_grad(set_to_none=True)
        self.assertIsNone(weight.grad)
        self.assertIsNone(bias.grad)

    def test_sgd_trajectory(self):
        # Same orthogonal design as the native 32x16x16 test: lr=4 halves the error.
        x = [[(-1) ** (i & h).bit_count() for h in range(16)] for i in range(32)]
        truth = [[(((16*h + j)*13 + h*3) % 9 - 4) / 32 for j in range(16)]
                 for h in range(16)]
        target = [[sum(a*b for a, b in zip(row, col)) for col in zip(*truth)] for row in x]
        x, target = tensor(x), tensor(target)
        w = tf.nn.Parameter(tf.zeros((16, 16), device=DEVICE))
        opt = tf.optim.SGD([w], lr=4.0)

        @tf.compile
        def step(x, y, lr):
            opt.zero_grad()
            loss = F.mse_loss(F.linear(x, w), y)
            loss.backward()
            opt.step(lr)
            return loss

        def expected(n):
            return [[v * (1 - 2**-n) for v in row] for row in truth]

        for i in range(5):
            previous = w.detach()
            loss = step(x, target, tensor([4.0 if i < 4 else 0.0]))
            self.assertEqual(loss.item(), 0.10382080078125 / 4**i)
            self.assertEqual(previous.tolist(), expected(i))
            self.assertEqual(w.tolist(), expected(min(i + 1, 4)))
        self.assertEqual(step.compile_count(), 1)

    def test_clip_across_groups(self):
        p, q = [tf.nn.Parameter(tensor([[0.0]])) for _ in range(2)]
        opt = tf.optim.SGD([dict(params=[p], lr=1.0), dict(params=[q], lr=tensor([0.5]))],
                           lr=0.125)
        self.assertEqual([g["lr"].item() for g in opt.param_groups], [1.0, 0.5])

        @tf.compile
        def step(a, b):
            opt.zero_grad()
            loss = (p * a + q * b).sum()
            loss.backward()
            tf.nn.utils.clip_grad_norm_([p, q], 2.5)
            opt.step()
            return loss

        for a, b, u, v in [(3, 4, -1.5, -1), (1, -1, -2.5, -0.5), (0, 0, -2.5, -0.5)]:
            step(tensor([[a]]), tensor([[b]]))
            self.assertAlmostEqual(p.item(), u, delta=1e-5)
            self.assertAlmostEqual(q.item(), v, delta=1e-5)

    def test_group_rate_input(self):
        p, q = [tf.nn.Parameter(tensor([[0.0]])) for _ in range(2)]
        opt = tf.optim.SGD([dict(params=[p], lr=1.0), dict(params=[q], lr=0.5)])
        old = opt.lr

        def train(g, lr=None):
            opt.zero_grad()
            loss = ((p + q) * g).sum()
            loss.backward()
            opt.step(lr)
            return loss

        step = tf.compile(train)
        g = tensor([[1.0]])
        step(g, tensor([0.5, 0.25]))
        step(g, tensor([0.125, 0.0]))
        self.assertEqual(step.compile_count(), 1)
        self.assertEqual(old.tolist(), [1, 0.5])
        self.assertEqual(opt.lr.tolist(), [0.125, 0])
        self.assertEqual([group["lr"].item() for group in opt.param_groups], [0.125, 0])
        train(g)  # No new rate: continue from the successful graph submission.
        self.assertEqual([p.item(), q.item()], [-0.75, -0.25])

    def test_checkpoint(self):
        w = tf.nn.Parameter(tensor([[2.0]]))

        def grad(x):
            w.zero_grad()
            y = tf.checkpoint(lambda z: F.relu(z * w) * z, x)
            loss = y.sum()
            loss.backward()
            return loss

        compiled = tf.compile(grad, dynamic=False)
        for f in (grad, compiled, compiled):
            x = tensor([[3.0]], requires_grad=True)
            self.assertEqual(f(x).item(), 18.0)
            self.assertEqual(x.grad.item(), 12.0)
            self.assertEqual(w.grad.item(), 9.0)
        self.assertGreaterEqual(compiled.last_ir_dump().graph.count("relu("), 2)

    def test_adamw(self):
        for compiled in (False, True):
            with self.subTest(compiled=compiled):
                self.check_adamw(compiled)

    def check_adamw(self, compiled):
        ref, m, v = -0.75, 0.0, 0.0
        lr = 0.125
        p = tf.nn.Parameter(tensor([[ref]]))
        opt = tf.optim.AdamW([p], lr=tensor([lr]), betas=(0.82, 0.967),
                             eps=0.003, weight_decay=0.18)

        def train(g, lr):
            opt.zero_grad()
            loss = (p * g).sum()
            loss.backward()
            opt.step(lr)
            return loss

        step = tf.compile(train) if compiled else train
        # Zero lr freezes the weight, not the clock or moments. None reuses the last lr.
        rates = [None, 0.0625, None, 0.0, None, 0.03125, None]
        for t, (g, change) in enumerate(zip([0, -1, 0.5, 2, 1, -2, 0.25], rates), 1):
            if t == 2:
                for bad in (tensor([[0.5]]), tensor([0.5, 0.5]), 0.5):
                    with self.assertRaises(INPUT_ERROR):
                        step(tensor([[g]]), bad)
                if compiled:
                    with self.assertRaises(INPUT_ERROR):
                        step(tensor([[1, 2]]), tensor([0.5]))
                self.assertEqual(opt.lr.item(), 0.125)
                self.assertAlmostEqual(p.item(), ref, delta=4e-6)
            if change is not None:
                lr = change
            rate = tensor([lr]) if compiled or change is not None else None
            grad = tensor([[g]])
            before = tf.host.host_syncs()
            loss = step(grad, rate)
            if compiled and t > 1:
                self.assertEqual(tf.host.host_syncs(), before)
            self.assertAlmostEqual(loss.item(), ref * g, delta=1e-5)
            self.assertEqual(opt.lr.shape, (1,))
            self.assertEqual(opt.lr.item(), lr)
            self.assertEqual(opt.param_groups[0]["lr"].item(), lr)
            m = 0.82 * m + 0.18 * g
            v = 0.967 * v + 0.033 * g * g
            update = (m / (1 - 0.82**t)) / (math.sqrt(v / (1 - 0.967**t)) + 0.003)
            ref = (1 - lr * 0.18) * ref - lr * update
            self.assertAlmostEqual(p.item(), ref, delta=4e-6)
        if compiled:
            self.assertEqual(step.compile_count(), 1)

    def test_async_history(self):
        rng = random.Random(123)

        def sample():
            return tensor([[rng.randint(-16, 16) / 32 for _ in range(16)] for _ in range(32)])

        def make_step():
            w = tf.nn.Parameter(tf.zeros((16, 16), device=DEVICE))
            opt = tf.optim.SGD([w], lr=1.0)

            def train(x, y):
                opt.zero_grad()
                loss = F.mse_loss(F.linear(x, w), y)
                loss.backward()
                opt.step()
                return loss

            return train, w

        # Keep all inputs live: each submission must use fresh addresses.
        batches = [(sample(), sample()) for _ in range(100)]
        eager, reference = make_step()
        expected = [eager(*batch).item() for batch in batches]
        self.assertEqual(len(set(expected[:3])), 3)
        train, w = make_step()
        step = tf.compile(cuda_graph=True)(train)
        step.reserve_results(100)
        if DEVICE == "cuda":
            stream = tf.host.create_stream(DEVICE)
        history = [step(*batches[0])]
        frames = step.stats().frames  # First call also traces and captures.
        waits = tf.host.host_syncs()
        history.append(step(*batches[1]))
        views = [loss.view((1, 1)) for loss in history]
        for i, batch in enumerate(batches[2:], 2):
            # Drop the original wrapper immediately on even steps.
            loss = step(*batch)
            history.append(loss if i % 2 else loss.view((1, 1)))
            del loss
        self.assertEqual(tf.host.host_syncs(), waits)
        self.assertEqual(step.compile_count(), 1)
        stats = step.stats()
        self.assertEqual(stats.frames, frames)
        self.assertEqual(stats.captures, 2 if DEVICE == "cuda" else 0)
        history.extend(views)
        del views
        if DEVICE == "cuda":
            self.assertEqual(stats.replays, [50, 50])
            history = [loss.copy("cpu", stream=stream) for loss in history]
            self.assertEqual(tf.host.host_syncs(), waits)
        self.assertEqual([loss.item() for loss in history], expected + expected[:2])
        self.assertEqual(w.tolist(), reference.tolist())

    def test_gradcheck(self):
        x = [[0.25, -0.5], [0.75, 1.0]]
        w = [[-0.5, 1.0, 0.5, -1.0], [0.25, -0.5, 0.75, 0.5]]
        b = [0.125, 0.25, -0.5, 0.5]
        seed = [[1, -2, 0.5, 1.5], [0.25, 0.75, -1, 0.5]]

        def reference():
            loss = 0.0
            for row, cotangent in zip(x, seed):
                z = [sum(a*c for a, c in zip(row, col)) + bias
                     for col, bias in zip(zip(*w), b)]
                y = [s / (1 + math.exp(-s)) for s in z]
                rms = math.sqrt(sum(s*s for s in y) / len(y) + 0.125)
                loss += sum(s*c for s, c in zip(y, cotangent)) / rms
            return loss

        def gradients(x, w, b, seed):
            y = F.rms_norm(F.silu(F.linear(x, w, b)), eps=0.125)
            return tf.autograd.grad((y * seed).sum(), (x, w, b))

        compiled = tf.compile(gradients)
        for run in (gradients, compiled):
            inputs = [tensor(a, requires_grad=True) for a in (x, w, b)]
            result = run(*inputs, tensor(seed))
            self.assertIsInstance(result, tuple)
            for data, grad in zip((x, w, b), result, strict=True):
                h = 1e-5
                rows = data if isinstance(data[0], list) else [data]
                grows = grad.tolist() if isinstance(data[0], list) else [grad.tolist()]
                for row, values in zip(rows, grows, strict=True):
                    for j, (value, actual) in enumerate(zip(row, values, strict=True)):
                        row[j] = value + h
                        plus = reference()
                        row[j] = value - h
                        minus = reference()
                        row[j] = value
                        ref = (plus - minus) / (2*h)
                        self.assertAlmostEqual(actual, ref, delta=1e-3 * (1 + abs(ref)))
        graph = compiled.last_ir_dump().graph
        for token in ("gemm_bias(", "sigmoid(", "rmsnorm_no_affine(", "eps=0.125"):
            self.assertIn(token, graph)

    def test_dispatch(self):
        @tf.compile
        def forward(x, mask, img, w):
            causal = F.scaled_dot_product_attention(x, x, x, is_causal=True)
            masked = F.scaled_dot_product_attention(x, x, x, attn_mask=mask)
            return causal, masked, F.layer_norm(x), F.conv2d(img, w)

        x, mask, img, w = [tf.ones(s, device=DEVICE) for s in ((3, 4), (3, 3), (1, 4, 1, 3), (3, 4, 1, 2))]
        causal, masked, norm, conv = forward(x, mask, img, w)
        self.assertEqual((causal.shape, masked.shape), (x.shape, x.shape))
        self.assertEqual(norm.tolist(), [[0] * 4] * 3)
        self.assertEqual(conv.shape, (1, 3, 1, 2))
        self.assertEqual(conv.tolist(), [[[[8.0, 8.0]], [[8.0, 8.0]], [[8.0, 8.0]]]])
        graph = forward.last_ir_dump().graph
        for token in ("flash_attn_causal(", "softmax(", "layernorm_no_affine(", "im2col"):
            self.assertIn(token, graph)
        self.assertNotIn("flash_attn_full(", graph)

    def test_nd_tensor_ops(self):
        sc = tensor(3.5)
        self.assertEqual((sc.ndim, sc.shape, sc.numel(), sc.item(), sc.tolist()), (0, (), 1, 3.5, 3.5))
        x_flat = tf.tensor([float(i) for i in range(24)], device=DEVICE, requires_grad=True)
        x = x_flat.view((2, 3, 2, 2))
        w = tf.nn.Parameter(tf.tensor([1.0, 2.0, 3.0], device=DEVICE).view((1, 3, 1, 1)))
        y = (x * w).permute((0, 2, 3, 1)).transpose(1, 2)
        self.assertEqual(y.shape, (2, 2, 2, 3))
        loss = y.sum()
        self.assertEqual(loss.shape, ())
        loss.backward()
        self.assertEqual(x_flat.grad.shape, (24,))
        self.assertEqual(w.grad.shape, (1, 3, 1, 1))
        self.assertEqual(x.squeeze().shape, (2, 3, 2, 2))
        self.assertEqual(w.squeeze().shape, (3,))
        self.assertEqual(w.squeeze().unsqueeze(0).shape, (1, 3))
        # 3D batched matmul & 4D GQA attention
        a = tf.ones((2, 3, 4), device=DEVICE)
        b = tf.ones((2, 4, 5), device=DEVICE)
        self.assertEqual((a @ b).shape, (2, 3, 5))
        q = tf.ones((2, 4, 6, 8), device=DEVICE)
        kv = tf.ones((2, 2, 6, 8), device=DEVICE)
        attn = F.scaled_dot_product_attention(q, kv, kv, is_causal=True)
        self.assertEqual(attn.shape, (2, 4, 6, 8))

    def test_invalid_inputs(self):
        x = tensor([[1, 2]], requires_grad=True)
        with self.assertRaises(INPUT_ERROR):
            x.backward()
        with self.assertRaises(INPUT_ERROR):
            tensor([[1, 2], [3]])
        for lr in (tensor([[0.5]]), tensor([0.5, 0.5])):
            with self.assertRaises(INPUT_ERROR):
                tf.optim.AdamW([x], lr=lr)

    def test_calibration(self):
        tf.init(device=DEVICE)
        self.assertEqual(tf.host.profile(DEVICE).level, 0)
        tf.init(enable_level1_calibration=True, device=DEVICE)
        self.assertEqual(tf.host.profile(DEVICE).level, 1)
        p = tf.host.calibrate(DEVICE)
        self.assertGreater(min(p.num_units, p.launch_overhead_s, p.dot_flops_s, p.mem_bw_bytes_s), 0)
        if DEVICE == "cuda":
            self.assertTrue(tf.cuda.is_available())
            self.assertEqual(tf.cuda.hardware_profile().dot_flops_s, p.dot_flops_s)
        self.assertEqual(tf.host.profile(DEVICE).level, 1)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("cpu", "cuda"):
        sys.exit("usage: python tests/python/test_p4a.py cpu|cuda")
    DEVICE = sys.argv[1]
    if not tf.host.available(DEVICE):
        sys.exit(77)
    unittest.main(argv=sys.argv[:1], verbosity=2)
