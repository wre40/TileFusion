"""Run with python tests/python/test_cv_e2e.py cpu|cuda."""

import math
import random
import sys
import unittest

import tilefusion as tf

F = tf.nn.functional
DEVICE = "cpu"
BATCH, H, W, C_IN, CLASSES = 4, 8, 8, 2, 4


class MiniResNet(tf.nn.Module):
    """Mini ResNet-D covering Winograd 3x3, depthwise, strided/1x1 im2col, GN, Max/Avg/GAP."""

    def __init__(self) -> None:
        super().__init__()
        self.stem_conv = tf.nn.Conv2d(C_IN, 8, 3, padding=1, bias=True, device=DEVICE)
        self.stem_gn = tf.nn.GroupNorm(2, 8, device=DEVICE)
        self.stem_pool = tf.nn.MaxPool2d(3, stride=2, padding=1)

        self.b1_dw = tf.nn.Conv2d(8, 8, 3, padding=1, groups=8, device=DEVICE)
        self.b1_gn1 = tf.nn.GroupNorm(2, 8, device=DEVICE)
        self.b1_wino = tf.nn.Conv2d(8, 8, 3, padding=1, bias=True, device=DEVICE)
        self.b1_gn2 = tf.nn.GroupNorm(2, 8, device=DEVICE)

        self.b2_stride = tf.nn.Conv2d(8, 16, 3, stride=2, padding=1, device=DEVICE)
        self.b2_gn1 = tf.nn.GroupNorm(4, 16, device=DEVICE)
        self.b2_wino = tf.nn.Conv2d(16, 16, 3, padding=1, bias=True, device=DEVICE)
        self.b2_gn2 = tf.nn.GroupNorm(4, 16, device=DEVICE)
        self.b2_avg = tf.nn.AvgPool2d(2, stride=2)
        self.b2_skip = tf.nn.Conv2d(8, 16, 1, device=DEVICE)

        self.relu = tf.nn.ReLU()
        self.gap = tf.nn.GlobalAvgPool2d()
        self.head = tf.nn.Linear(16, CLASSES, bias=True, device=DEVICE)

    def forward(self, x: tf.Tensor) -> tf.Tensor:
        h = self.stem_pool(self.relu(self.stem_gn(self.stem_conv(x))))
        r1 = self.b1_gn2(self.b1_wino(self.relu(self.b1_gn1(self.b1_dw(h)))))
        h = self.relu(h + r1)
        main = self.b2_gn2(self.b2_wino(self.relu(self.b2_gn1(self.b2_stride(h)))))
        skip = self.b2_skip(self.b2_avg(h))
        h = self.relu(main + skip)
        return self.head(self.gap(h))


def synthetic_images():
    imgs = []
    for b in range(BATCH):
        c0 = [[0.0] * W for _ in range(H)]
        c1 = [[0.0] * W for _ in range(H)]
        for y in range(H):
            for x in range(W):
                u, v = (x - 3.5) / 3.5, (y - 3.5) / 3.5
                if b == 0:
                    s0 = 1.0 if y < 4 else -1.0
                elif b == 1:
                    s0 = 1.0 if x < 4 else -1.0
                elif b == 2:
                    s0 = 1.0 if ((x + y) & 1) else -1.0
                else:
                    s0 = 1.0 if u * v > 0 else -1.0
                c0[y][x] = s0 + 0.05 * u
                c1[y][x] = (-0.8 if (b & 1) else 0.8) * s0 + 0.05 * v
        imgs.append([c0, c1])
    return imgs


class CVE2E(unittest.TestCase):
    def test_cv_training_loop(self):
        images = tf.tensor(synthetic_images(), device=DEVICE)
        labels = tf.tensor([0, 1, 2, 3], device=DEVICE, dtype=tf.int32)

        random.seed(123)
        eager_model = MiniResNet()
        random.seed(123)
        comp_model = MiniResNet()

        eager_params = eager_model.parameters()
        comp_params = comp_model.parameters()
        eager_opt = tf.optim.AdamW(eager_params, lr=0.03)
        comp_opt = tf.optim.AdamW(comp_params, lr=0.03)

        @tf.compile
        def step(x, y):
            comp_opt.zero_grad()
            loss = F.cross_entropy_loss(comp_model(x), y)
            loss.backward()
            tf.nn.utils.clip_grad_norm_(comp_params, 2.0)
            comp_opt.step()
            return loss

        parity_steps, total_steps = 3, 30
        step.reserve_results(total_steps)
        history = []
        for _ in range(parity_steps):
            eager_opt.zero_grad()
            eloss = F.cross_entropy_loss(eager_model(images), labels)
            eloss.backward()
            tf.nn.utils.clip_grad_norm_(eager_params, 2.0)
            eager_opt.step()
            closs = step(images, labels)
            self.assertAlmostEqual(eloss.item(), closs.item(), delta=5e-4)
            history.append(closs)

        syncs = tf.host.host_syncs()
        for _ in range(parity_steps, total_steps):
            history.append(step(images, labels))
        self.assertEqual(tf.host.host_syncs(), syncs)
        self.assertEqual(step.compile_count(), 1)
        if DEVICE == "cuda":
            stats = step.stats()
            self.assertEqual(stats.captures, 2)
            self.assertEqual(stats.replays, [15, 15])

        first, last = history[0].item(), history[-1].item()
        self.assertTrue(math.isfinite(last))
        self.assertLess(last, first * 0.25)

        preds = [row[0] for row in F.argmax_rows(comp_model(images)).tolist()]
        self.assertEqual(preds, [0, 1, 2, 3])

        ir = step.last_ir_dump().graph
        for op in ("conv2d_winograd_3x3(", "conv2d_depthwise(", "conv2d_im2col(",
                   "spatial_unfold(", "row_max(", "argmax_rows(", "scatter_cols(",
                   "spatial_fold(", "avg_pool2d(", "avg_pool2d_bwd(", "permute(",
                   "reshape(", "log_softmax(", "gather_cols("):
            self.assertIn(op, ir)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("cpu", "cuda"):
        sys.exit("usage: python tests/python/test_cv_e2e.py cpu|cuda")
    DEVICE = sys.argv[1]
    if not tf.host.available(DEVICE):
        sys.exit(77)
    unittest.main(argv=sys.argv[:1], verbosity=2)
