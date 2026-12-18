"""Run with python tests/python/test_r4_modules.py cpu|cuda."""

import math
import sys
import unittest

import tilefusion as tf

F = tf.nn.functional
DEVICE = "cpu"
ERROR = (TypeError, ValueError, RuntimeError)


def tensor(data, *, requires_grad=False):
    return tf.tensor(data, device=DEVICE, requires_grad=requires_grad)


class TwoLayerMLP(tf.nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.first = tf.nn.Linear(width, width, bias=True, device=DEVICE)
        self.second = tf.nn.Linear(width, width, bias=True, device=DEVICE)

    def forward(self, x: tf.Tensor) -> tf.Tensor:
        return self.second(F.silu(self.first(x)))


class Modules(unittest.TestCase):
    def test_nested_linear_and_shared_weight_dedup(self):
        mlp = TwoLayerMLP(2)
        names = [name for name, _ in mlp.named_parameters()]
        self.assertEqual(names, ["first.weight", "first.bias", "second.weight", "second.bias"])
        self.assertEqual(len(mlp.parameters()), 4)

        # Tie weights across nested Linear layers: traversal order stays deterministic and deduped.
        mlp.second.weight = mlp.first.weight
        self.assertEqual(mlp.first.weight.id, mlp.second.weight.id)
        self.assertNotEqual(mlp.first.weight.id, mlp.first.weight.detach().id)
        tied_names = [name for name, _ in mlp.named_parameters()]
        self.assertEqual(tied_names, ["first.weight", "first.bias", "second.bias"])
        self.assertEqual(len(mlp.parameters()), 3)

        # Duplicate parameter across optimizer groups must be rejected explicitly.
        with self.assertRaises(ERROR):
            tf.optim.SGD([{"params": [mlp.first.weight]}, {"params": [mlp.second.weight]}], lr=0.1)

        opt = tf.optim.AdamW(mlp.parameters(), lr=0.0625)

        @tf.compile
        def step(x, y):
            opt.zero_grad()
            loss = F.mse_loss(mlp(x), y)
            loss.backward()
            opt.step()
            return loss

        x = tensor([[1.0, -0.5], [0.25, 0.75]])
        y = tensor([[0.5, 0.25], [-0.5, 1.0]])
        first = step(x, y).item()
        for _ in range(10):
            last = step(x, y).item()
        self.assertEqual(step.compile_count(), 1)
        self.assertLess(last, first)

    def test_conv2d_variants_and_gelu(self):
        x = tensor([((i * 7 + 3) % 11 - 5) / 8.0 for i in range(24)]).view((1, 2, 3, 4))
        x = tf.tensor(x.tolist(), device=DEVICE, requires_grad=True)
        w = tf.nn.Parameter(tensor([((i * 5 + 11) % 9 - 4) / 8.0 for i in range(54)]).view((3, 2, 3, 3)))

        @tf.compile
        def winograd(inp):
            return F.conv2d(inp, w, stride=1, padding=1)

        @tf.compile
        def strided_im2col(inp):
            return F.conv2d(inp, w, stride=2, padding=1)

        y_wino = winograd(x)
        y_im2col = strided_im2col(x)
        self.assertEqual(y_wino.shape, (1, 3, 3, 4))
        self.assertEqual(y_im2col.shape, (1, 3, 2, 2))
        self.assertIn("conv2d_winograd_3x3(", winograd.last_ir_dump().graph)
        self.assertIn("conv2d_im2col(", strided_im2col.last_ir_dump().graph)

        # GELU forward & backward check against tanh approximation reference.
        g_in = tensor([[-1.5, -0.25, 0.5, 1.25]], requires_grad=True)
        g_out = F.gelu(g_in)
        for v, actual in zip([-1.5, -0.25, 0.5, 1.25], g_out.tolist()[0]):
            u = math.sqrt(2 / math.pi) * (v + 0.044715 * v**3)
            ref = 0.5 * v * (1 + math.tanh(u))
            self.assertAlmostEqual(actual, ref, delta=1e-5)
        g_out.sum().backward()
        self.assertEqual(g_in.grad.shape, (1, 4))

    def test_package_exports_are_clean(self):
        self.assertEqual(tf.nn.Linear.__module__, "tilefusion.nn.linear")
        self.assertEqual(tf.nn.Module.__module__, "tilefusion.nn.module")
        self.assertEqual(tf.optim.SGD.__module__, "tilefusion.optim.sgd")
        self.assertEqual(tf.optim.AdamW.__module__, "tilefusion.optim.adamw")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("cpu", "cuda"):
        sys.exit("usage: python tests/python/test_r4_modules.py cpu|cuda")
    DEVICE = sys.argv[1]
    if not tf.host.available(DEVICE):
        sys.exit(77)
    unittest.main(argv=sys.argv[:1], verbosity=2)
