"""Run with python tests/python/test_transformer_e2e.py cpu|cuda."""

import math
import random
import sys
import unittest

import tilefusion as tf

F = tf.nn.functional
DEVICE = "cpu"
BATCH, SEQ, VOCAB, MODEL, HEADS, D_FF = 2, 8, 16, 16, 2, 32


class TransformerBlock(tf.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm1 = tf.nn.RMSNorm(MODEL, device=DEVICE)
        self.attn = tf.nn.MultiHeadAttention(MODEL, HEADS, causal=True, device=DEVICE)
        self.norm2 = tf.nn.RMSNorm(MODEL, device=DEVICE)
        self.gate = tf.nn.Linear(MODEL, D_FF, bias=False, device=DEVICE)
        self.up = tf.nn.Linear(MODEL, D_FF, bias=False, device=DEVICE)
        self.down = tf.nn.Linear(D_FF, MODEL, bias=False, device=DEVICE)
        self.act = tf.nn.SwiGLU()

    def forward(self, x: tf.Tensor, rotary: tf.nn.RotaryEmbedding) -> tf.Tensor:
        h = x + self.attn(self.norm1(x), rotary=rotary)
        n = self.norm2(h)
        return h + self.down(self.act(self.gate(n), self.up(n)))


class MiniTransformer(tf.nn.Module):
    def __init__(self, *, use_checkpoint: bool = False) -> None:
        super().__init__()
        self.embed = tf.nn.Embedding(VOCAB, MODEL, device=DEVICE)
        self.rotary = tf.nn.RotaryEmbedding(SEQ, MODEL // HEADS, device=DEVICE)
        self.block0 = TransformerBlock()
        self.block1 = TransformerBlock()
        self.final_norm = tf.nn.RMSNorm(MODEL, device=DEVICE)
        self.lm_head = tf.nn.Linear(MODEL, VOCAB, bias=False, device=DEVICE)
        self.use_checkpoint = use_checkpoint

    def forward(self, tokens: tf.Tensor) -> tf.Tensor:
        x = self.embed(tokens)
        if self.use_checkpoint:
            x = tf.checkpoint(lambda h: self.block0(h, self.rotary), x)
        else:
            x = self.block0(x, self.rotary)
        x = self.block1(x, self.rotary)
        return self.lm_head(self.final_norm(x))


class TransformerE2E(unittest.TestCase):
    def test_i32_contracts(self):
        idx = tf.tensor([0, 3, 5], device=DEVICE, dtype=tf.int32)
        self.assertEqual(idx.dtype, tf.int32)
        self.assertEqual(idx.tolist(), [0, 3, 5])
        with self.assertRaises((TypeError, ValueError, RuntimeError)):
            tf.tensor([0, 1], device=DEVICE, dtype=tf.int32, requires_grad=True)

    def test_transformer_training_loop(self):
        tok_data = [[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]]
        tgt_data = [[1, 2, 3, 4, 5, 6, 7, 0], [9, 10, 11, 12, 13, 14, 15, 8]]
        tokens = tf.tensor(tok_data, device=DEVICE, dtype=tf.int32)
        targets = tf.tensor(tgt_data, device=DEVICE, dtype=tf.int32)

        random.seed(42)
        eager_model = MiniTransformer()
        random.seed(42)
        comp_model = MiniTransformer()

        eager_params = eager_model.parameters()
        comp_params = comp_model.parameters()
        eager_opt = tf.optim.AdamW(eager_params, lr=0.05)
        comp_opt = tf.optim.AdamW(comp_params, lr=0.05)

        @tf.compile
        def step(tok, tgt):
            comp_opt.zero_grad()
            loss = F.cross_entropy_loss(comp_model(tok), tgt)
            loss.backward()
            tf.nn.utils.clip_grad_norm_(comp_params, 1.0)
            comp_opt.step()
            return loss

        parity_steps, total_steps = 3, 30
        step.reserve_results(total_steps)
        history = []
        for _ in range(parity_steps):
            eager_opt.zero_grad()
            eloss = F.cross_entropy_loss(eager_model(tokens), targets)
            eloss.backward()
            tf.nn.utils.clip_grad_norm_(eager_params, 1.0)
            eager_opt.step()
            closs = step(tokens, targets)
            self.assertAlmostEqual(eloss.item(), closs.item(), delta=5e-4)
            history.append(closs)

        syncs = tf.host.host_syncs()
        for _ in range(parity_steps, total_steps):
            history.append(step(tokens, targets))
        self.assertEqual(tf.host.host_syncs(), syncs)
        self.assertEqual(step.compile_count(), 1)
        if DEVICE == "cuda":
            stats = step.stats()
            self.assertEqual(stats.captures, 2)
            self.assertEqual(stats.replays, [15, 15])

        first, last = history[0].item(), history[-1].item()
        self.assertTrue(math.isfinite(last))
        self.assertLess(last, first * 0.25)

        preds = [cell[0] for row in F.argmax_rows(comp_model(tokens)).tolist() for cell in row]
        flat_tgt = [v for row in tgt_data for v in row]
        correct = sum(p == t for p, t in zip(preds, flat_tgt, strict=True))
        self.assertGreaterEqual(correct, 14)

        ir = step.last_ir_dump().graph
        for op in ("gather_rows(", "scatter_add_rows(", "rope(", "flash_attn_causal(",
                   "swiglu(", "log_softmax(", "gather_cols(", "scatter_cols("):
            self.assertIn(op, ir)

    def test_checkpointed_transformer_block(self):
        tokens = tf.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]],
                           device=DEVICE, dtype=tf.int32)
        targets = tf.tensor([[1, 2, 3, 4, 5, 6, 7, 0], [9, 10, 11, 12, 13, 14, 15, 8]],
                            device=DEVICE, dtype=tf.int32)
        random.seed(7)
        model = MiniTransformer(use_checkpoint=True)
        opt = tf.optim.AdamW(model.parameters(), lr=0.05)

        @tf.compile
        def step(tok, tgt):
            opt.zero_grad()
            loss = F.cross_entropy_loss(model(tok), tgt)
            loss.backward()
            opt.step()
            return loss

        first = step(tokens, targets).item()
        for _ in range(6):
            last = step(tokens, targets).item()
        self.assertEqual(step.compile_count(), 1)
        self.assertLess(last, first)
        self.assertGreaterEqual(step.last_ir_dump().graph.count("flash_attn_causal("), 3)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("cpu", "cuda"):
        sys.exit("usage: python tests/python/test_transformer_e2e.py cpu|cuda")
    DEVICE = sys.argv[1]
    if not tf.host.available(DEVICE):
        sys.exit(77)
    unittest.main(argv=sys.argv[:1], verbosity=2)
