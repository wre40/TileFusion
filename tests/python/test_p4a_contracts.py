"""Run with python tests/python/test_p4a_contracts.py cpu|cuda."""

import math
import sys
import unittest

import tilefusion as tf

F = tf.nn.functional
DEVICE = "cpu"
ERROR = (TypeError, ValueError, RuntimeError)


def tensor(data, *, requires_grad=False):
    return tf.tensor(data, device=DEVICE, requires_grad=requires_grad)


class Contracts(unittest.TestCase):
    def test_retrace_after_callback_error(self):
        w = tf.nn.Parameter(tensor([[2.0], [-1.0]]))
        fail = True

        @tf.compile
        def step(x):
            y = F.linear(x, w)
            if fail:
                raise RuntimeError("trace failure")
            return y

        x = tensor([[3.0, 4.0]])
        with self.assertRaisesRegex(RuntimeError, "trace failure"):
            step(x)
        self.assertEqual(step.compile_count(), 0)
        fail = False
        self.assertEqual(step(x).item(), 2.0)
        self.assertEqual(step.compile_count(), 1)

    def test_symbol_escape_rejected(self):
        w = tf.nn.Parameter(tensor([[2.0]]))
        escaped = {}

        @tf.compile
        def fn(x):
            escaped["arg"] = x
            escaped["mid"] = x * w
            return escaped["mid"]

        x = tensor([[3.0]], requires_grad=True)
        self.assertEqual(fn(x).item(), 6.0)
        for sym in escaped.values():
            with self.assertRaises(ERROR):
                sym.item()
            with self.assertRaises(ERROR):
                _ = sym + x
            with self.assertRaises(ERROR):
                _ = x + sym
            with self.assertRaises(ERROR):
                sym.backward()

    def test_eager_shared_leaf_branches(self):
        w = tf.nn.Parameter(tensor([[1.0], [-2.0]]))
        a = F.linear(tensor([[3.0, 4.0]]), w)
        b = F.linear(tensor([[-1.0, 5.0]]), w)
        (a + b).backward()
        self.assertEqual(w.grad.tolist(), [[2.0], [9.0]])

    def test_eager_held_loss_across_steps(self):
        x, y = tensor([[2.0]]), tensor([[6.0]])
        w = tf.nn.Parameter(tensor([[0.0]]))
        opt = tf.optim.SGD([w], lr=0.0625)
        held = []
        ref_w = 0.0
        for _ in range(6):
            opt.zero_grad()
            loss = F.mse_loss(F.linear(x, w), y)
            loss.backward()
            opt.step()
            held.append(loss)
            self.assertAlmostEqual(loss.item(), (2.0 * ref_w - 6.0) ** 2, delta=1e-5)
            ref_w -= 0.0625 * 4.0 * (2.0 * ref_w - 6.0)
        self.assertAlmostEqual(held[0].item(), 36.0, delta=1e-5)
        self.assertAlmostEqual(w.item(), ref_w, delta=1e-5)

    def test_external_weight_mutation_rejected(self):
        w = tf.nn.Parameter(tensor([[3.0]]))
        opt = tf.optim.SGD([w], lr=0.5)

        @tf.compile
        def step(x):
            opt.zero_grad()
            loss = x * w
            loss.backward()
            opt.step()
            return loss

        self.assertEqual(step(tensor([[2.0]])).item(), 6.0)
        # Mutate w outside the compiled function.
        w.zero_grad()
        (w * tensor([[1.0]])).backward()
        tf.optim.SGD([w], lr=1.0).step()
        mutated = w.item()
        with self.assertRaises(ERROR):
            step(tensor([[2.0]]))
        self.assertEqual(w.item(), mutated)

    def test_unconsumed_grad_export_and_history_view(self):
        w = tf.nn.Parameter(tensor([[3.0]]))

        @tf.compile
        def backward_only(x):
            w.zero_grad()
            loss = x * w
            loss.backward()
            return loss

        x1, x2 = tensor([[2.0]], requires_grad=True), tensor([[-4.0]], requires_grad=True)
        out1 = backward_only(x1)
        v1 = out1.view((1,))
        del out1
        self.assertEqual(x1.grad.item(), 3.0)
        self.assertEqual(w.grad.item(), 2.0)
        out2 = backward_only(x2)
        self.assertEqual(v1.item(), 6.0)
        self.assertEqual(out2.item(), -12.0)
        self.assertEqual(w.grad.item(), -4.0)

    def test_zero_grad_both_modes_and_group_adamw(self):
        p, q = tf.nn.Parameter(tensor([[1.0]])), tf.nn.Parameter(tensor([[-2.0]]))
        opt = tf.optim.AdamW(
            [{"params": [p], "lr": 0.125}, {"params": [q], "lr": 0.0625}],
            betas=(0.8, 0.95), eps=0.01, weight_decay=0.1,
        )
        for set_to_none in (False, True):
            (p + q).backward()
            self.assertIsNotNone(p.grad)
            opt.zero_grad(set_to_none=set_to_none)
            self.assertIsNone(p.grad)
            self.assertIsNone(q.grad)

        @tf.compile
        def step(g, lr):
            opt.zero_grad()
            loss = p * g + q * g
            loss.backward()
            opt.step(lr)
            return loss

        mp = vp = mq = vq = 0.0
        rp, rq = 1.0, -2.0
        for t, (g, lrp, lrq) in enumerate([(2.0, 0.125, 0.0), (-1.0, 0.0, 0.25), (0.5, 0.0625, 0.125)], 1):
            prev_p, prev_q = p.item(), q.item()
            if t == 2:
                with self.assertRaises(ERROR):
                    step(tensor([[g]]), tensor([0.25]))
                self.assertEqual(opt.lr.tolist(), [0.125, 0.0])
            step(tensor([[g]]), tensor([lrp, lrq]))
            if lrp == 0.0:
                self.assertEqual(p.item(), prev_p)
            if lrq == 0.0:
                self.assertEqual(q.item(), prev_q)
            for state, lr in ((0, lrp), (1, lrq)):
                if state == 0:
                    mp = 0.8 * mp + 0.2 * g
                    vp = 0.95 * vp + 0.05 * g * g
                    rp = (1 - lr * 0.1) * rp - lr * (mp / (1 - 0.8**t)) / (math.sqrt(vp / (1 - 0.95**t)) + 0.01)
                else:
                    mq = 0.8 * mq + 0.2 * g
                    vq = 0.95 * vq + 0.05 * g * g
                    rq = (1 - lr * 0.1) * rq - lr * (mq / (1 - 0.8**t)) / (math.sqrt(vq / (1 - 0.95**t)) + 0.01)
            self.assertAlmostEqual(p.item(), rp, delta=5e-6)
            self.assertAlmostEqual(q.item(), rq, delta=5e-6)
        self.assertEqual(step.compile_count(), 1)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("cpu", "cuda"):
        sys.exit("usage: python tests/python/test_p4a_contracts.py cpu|cuda")
    DEVICE = sys.argv[1]
    if not tf.host.available(DEVICE):
        sys.exit(77)
    unittest.main(argv=sys.argv[:1], verbosity=2)
