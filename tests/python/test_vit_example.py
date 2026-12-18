from __future__ import annotations

import importlib
import math
from pathlib import Path
import re
import pytest

import tilefusion as tf
import tilefusion.nn as nn
import tilefusion.nn.functional as F
from tilefusion.compile import CompiledModule
from tilefusion.io import load_checkpoint, save_checkpoint
from tilefusion.optim import AdamW


def _require_cuda() -> None:
    if not tf.cuda.is_available():
        pytest.skip("CUDA GPU required")


def _max_abs_diff(a: tf.Tensor, b: tf.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


class ViTBlock(nn.Module):
    """Pre-norm Transformer encoder block built with Attention(cache_mode='none') and SwiGLU."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        *,
        mlp_ratio: float = 2.5,
        dropout: float = 0.0,
        use_rms_norm: bool = False,
        dtype: tf.DType = tf.float32,
        device: str = "cuda",
    ):
        super().__init__()
        norm_cls = nn.RMSNorm if use_rms_norm else nn.LayerNorm
        self.norm1 = norm_cls(embed_dim, dtype=dtype, device=device)
        self.attn = nn.Attention(
            embed_dim,
            num_heads,
            use_rope=False,
            is_causal=False,
            cache_mode="none",
            dtype=dtype,
            device=device,
        )
        self.drop1 = nn.Dropout(p=dropout) if dropout > 0.0 else None
        self.norm2 = norm_cls(embed_dim, dtype=dtype, device=device)
        inter_size = int(embed_dim * mlp_ratio)
        self.mlp = nn.SwiGLU(embed_dim, intermediate_size=inter_size, dtype=dtype, device=device)
        self.drop2 = nn.Dropout(p=dropout) if dropout > 0.0 else None

    def forward(self, x: tf.Tensor) -> tf.Tensor:
        h = self.attn(self.norm1(x))
        if self.drop1 is not None:
            h = self.drop1(h)
        x = x + h
        m = self.mlp(self.norm2(x))
        if self.drop2 is not None:
            m = self.drop2(m)
        return x + m


class VisionTransformer(nn.Module):
    """Idiomatic Vision Transformer built with TileFusion Phase G Frontend DX."""

    def __init__(
        self,
        image_size: int = 16,
        patch_size: int = 4,
        in_channels: int = 3,
        num_classes: int = 4,
        embed_dim: int = 64,
        depth: int = 2,
        num_heads: int = 4,
        *,
        dropout: float = 0.0,
        use_rms_norm: bool = False,
        dtype: tf.DType = tf.float32,
        device: str = "cuda",
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_embed = nn.PatchEmbed(
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
            image_size=image_size,
            input_layout="nhwc",
            dtype=dtype,
            device=device,
        )
        assert self.patch_embed.num_patches is not None
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(
            tf.randn(1, 1, embed_dim, dtype=dtype, device=device, std=0.02, seed=10)
        )
        self.pos_embed = nn.Parameter(
            tf.randn(1, num_patches + 1, embed_dim, dtype=dtype, device=device, std=0.02, seed=11)
        )
        self.pos_drop = nn.Dropout(p=dropout) if dropout > 0.0 else None
        self.blocks = nn.ModuleList(
            [
                ViTBlock(
                    embed_dim,
                    num_heads,
                    dropout=dropout,
                    use_rms_norm=use_rms_norm,
                    dtype=dtype,
                    device=device,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim, dtype=dtype, device=device)
        self.head = nn.Linear(embed_dim, num_classes, dtype=dtype, device=device)

    def forward(self, x: tf.Tensor) -> tf.Tensor:
        patches = self.patch_embed(x)  # [B, N_patches, embed_dim]
        cls = self.cls_token + tf.zeros_like(patches[:, :1, :])
        tokens = tf.cat([cls, patches], dim=1)
        tokens = tokens + self.pos_embed
        if self.pos_drop is not None:
            tokens = self.pos_drop(tokens)
        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.norm(tokens)
        return self.head(tokens[:, 0, :])


def _make_separable_uint8_nhwc_batch(
    batch_size: int,
    image_size: int = 16,
    num_classes: int = 4,
    *,
    seed: int = 0,
) -> tuple[tf.Tensor, tf.Tensor]:
    """Build a synthetic visually separable uint8 NHWC dataset on CPU (adapted via tf.as_tensor)."""
    half = image_size // 2
    labels_list: list[int] = []
    imgs_rows: list[list[list[list[int]]]] = []
    # Deterministic class-distinct quadrant/color signatures so a small ViT separates them cleanly.
    for i in range(batch_size):
        cls_id = (i + seed) % num_classes
        labels_list.append(cls_id)
        bg = 20 + ((i * 7 + seed) % 15)
        img = [[[bg, bg, bg] for _ in range(image_size)] for _ in range(image_size)]
        r0 = 0 if (cls_id // 2) == 0 else half
        c0 = 0 if (cls_id % 2) == 0 else half
        color = [
            235 if cls_id in (0, 3) else 30,
            235 if cls_id in (1, 3) else 30,
            235 if cls_id == 2 else 40,
        ]
        for r in range(r0, r0 + half):
            for c in range(c0, c0 + half):
                img[r][c] = color
        imgs_rows.append(img)

    host_imgs = tf.tensor(imgs_rows, dtype=tf.uint8, device="cpu")
    host_labels = tf.tensor(labels_list, dtype=tf.int64, device="cpu")
    return host_imgs, host_labels


def test_vit_uint8_nhwc_forward_backward_and_multiview():
    _require_cuda()
    tf.manual_seed(42)

    vit = VisionTransformer(
        image_size=16, patch_size=4, num_classes=4, embed_dim=64, depth=2, num_heads=4, device="cuda"
    )
    host_imgs, host_labels = _make_separable_uint8_nhwc_batch(4, image_size=16, num_classes=4)
    # Adapt PEP-3118 memoryviews on CPU -> pinned CUDA uint8 NHWC tensor via tf.as_tensor
    x_gpu = tf.as_tensor(host_imgs.memoryview(), device="cuda")
    y_gpu = tf.as_tensor(host_labels.memoryview(), device="cuda")
    assert x_gpu.shape == (4, 16, 16, 3) and x_gpu.dtype == tf.uint8 and x_gpu.is_cuda

    logits = vit(x_gpu)
    assert logits.shape == (4, 4) and logits.dtype == tf.float32
    loss = F.cross_entropy(logits, y_gpu)
    assert math.isfinite(float(loss.item()))

    vit.zero_grad()
    loss.backward()
    for name, p in vit.named_parameters():
        assert p.grad is not None, f"missing gradient for {name}"
        assert bool(tf.isfinite(p.grad).all().item()), f"non-finite gradient for {name}"

    # Multi-view 5D uint8 NHWC sanity on PatchEmbed: [B, V, H, W, C] -> [B, V * N_patches, D]
    mv_host = tf.randint(0, 256, (2, 3, 16, 16, 3), dtype=tf.uint8, device="cpu")
    mv_gpu = tf.as_tensor(mv_host.memoryview(), device="cuda")
    mv_tokens = vit.patch_embed(mv_gpu)
    assert mv_tokens.shape == (2, 3 * 16, 64)
    vit.zero_grad()
    mv_tokens.sum().backward()
    assert vit.patch_embed.proj.weight.grad is not None


def test_vit_end_to_end_training_loop():
    _require_cuda()
    tf.manual_seed(123)

    vit = VisionTransformer(
        image_size=16,
        patch_size=4,
        num_classes=4,
        embed_dim=64,
        depth=2,
        num_heads=4,
        use_rms_norm=True,
        device="cuda",
    )
    opt = AdamW(vit.trainable_parameters(), lr=5e-3, weight_decay=0.0, fused_bucket=True)

    host_imgs, host_labels = _make_separable_uint8_nhwc_batch(16, image_size=16, num_classes=4, seed=1)
    x = tf.as_tensor(host_imgs.memoryview(), device="cuda")
    y = tf.as_tensor(host_labels.memoryview(), device="cuda")

    losses: list[float] = []
    for _ in range(8):
        opt.zero_grad()
        logits = vit(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        for name, p in vit.named_parameters():
            assert p.grad is not None, f"missing grad for {name}"
            assert bool(tf.isfinite(p.grad).all().item()), f"non-finite grad for {name}"
        opt.step()
        losses.append(float(loss.item()))

    assert all(math.isfinite(v) for v in losses)
    assert losses[-1] < losses[0] * 0.5, f"expected clear loss decrease, got {losses}"


def test_vit_compile_dynamic_batch_parity_and_train_eval_isolation():
    _require_cuda()
    tf.manual_seed(77)

    # 1. model.compile(dynamic={0: 0}) & dynamic batch size B=4 -> B=8 without recompile
    vit = VisionTransformer(
        image_size=16,
        patch_size=4,
        num_classes=4,
        embed_dim=64,
        depth=2,
        num_heads=4,
        dropout=0.2,
        device="cuda",
    )
    x_b4 = tf.as_tensor(_make_separable_uint8_nhwc_batch(4, seed=2)[0], device="cuda")
    x_b8 = tf.as_tensor(_make_separable_uint8_nhwc_batch(8, seed=3)[0], device="cuda")

    vit.eval()
    with tf.eager_debug():
        ref_b4 = vit(x_b4)
        ref_b8 = vit(x_b8)

    ret = vit.compile(dynamic={0: 0})
    assert ret is vit

    # Evaluate in eval() mode with B=4 then B=8: should compile once and hit cache on B=8
    comp_b4 = vit(x_b4)
    assert vit.compile_stats()["compile_count"] == 1
    comp_b8 = vit(x_b8)
    assert vit.compile_stats()["compile_count"] == 1
    assert vit.compile_stats()["cache_hit_count"] == 1
    assert _max_abs_diff(comp_b4, ref_b4) < 1e-4
    assert _max_abs_diff(comp_b8, ref_b8) < 1e-4

    # Switch to train() mode: Dropout is active, so train() MUST compile a separate graph
    vit.train()
    comp_train_b4 = vit(x_b4)
    assert vit.compile_stats()["compile_count"] == 2
    assert _max_abs_diff(comp_train_b4, comp_b4) > 1e-3

    # Repeat eval() call hits cached eval graph without recompiling
    vit.eval()
    comp_b4_again = vit(x_b4)
    assert vit.compile_stats()["compile_count"] == 2
    assert _max_abs_diff(comp_b4_again, comp_b4) < 1e-6

    # 2. tf.compile(model, dynamic={0: 0}) -> CompiledModule parity & train/eval separation
    vit_det = VisionTransformer(
        image_size=16,
        patch_size=4,
        num_classes=4,
        embed_dim=64,
        depth=2,
        num_heads=4,
        dropout=0.2,
        device="cuda",
    )
    cm = tf.compile(vit_det, dynamic={0: 0})
    assert isinstance(cm, CompiledModule)
    cm.eval()
    with tf.eager_debug():
        det_ref_b4 = cm(x_b4)
        det_ref_b8 = cm(x_b8)
    assert cm.compile_count() == 0

    cm_eval_b4 = cm(x_b4)
    cm_eval_b8 = cm(x_b8)
    assert cm.compile_count() == 1
    assert cm.cache_hit_count() == 1
    assert _max_abs_diff(cm_eval_b4, det_ref_b4) < 1e-4
    assert _max_abs_diff(cm_eval_b8, det_ref_b8) < 1e-4

    cm.train()
    cm_train_b4 = cm(x_b4)
    assert cm.compile_count() == 2
    assert _max_abs_diff(cm_train_b4, cm_eval_b4) > 1e-3


def test_vit_partial_finetuning_freeze_patch_embed():
    _require_cuda()
    tf.manual_seed(99)

    vit = VisionTransformer(
        image_size=16, patch_size=4, num_classes=4, embed_dim=64, depth=2, num_heads=4, device="cuda"
    )
    vit.freeze("patch_embed")

    frozen_params = list(vit.patch_embed.parameters())
    assert len(frozen_params) >= 2
    assert all(not p.requires_grad for p in frozen_params)

    trainable_list = list(vit.trainable_parameters())
    assert all(p.requires_grad for p in trainable_list)
    assert vit.num_parameters(only_trainable=True) < vit.num_parameters(only_trainable=False)

    patch_w_before = vit.patch_embed.proj.weight.detach().clone()
    patch_b_before = vit.patch_embed.proj.bias.detach().clone()
    head_w_before = vit.head.weight.detach().clone()

    opt = AdamW(vit.trainable_parameters(), lr=1e-2, fused_bucket=True)
    imgs, labels = _make_separable_uint8_nhwc_batch(8, seed=4)
    x = tf.as_tensor(imgs, device="cuda")
    y = tf.as_tensor(labels, device="cuda")

    opt.zero_grad()
    loss = F.cross_entropy(vit(x), y)
    loss.backward()

    for p in frozen_params:
        assert p.grad is None
    assert vit.head.weight.grad is not None

    opt.step()

    assert _max_abs_diff(vit.patch_embed.proj.weight, patch_w_before) == 0.0
    assert _max_abs_diff(vit.patch_embed.proj.bias, patch_b_before) == 0.0
    assert _max_abs_diff(vit.head.weight, head_w_before) > 1e-4


def test_vit_zero_pickle_checkpoint_resume(tmp_path: Path):
    _require_cuda()

    def _build_vit_and_opt(seed: int):
        tf.manual_seed(seed)
        m = VisionTransformer(
            image_size=16, patch_size=4, num_classes=4, embed_dim=64, depth=2, num_heads=4, device="cuda"
        )
        opt = AdamW(m.trainable_parameters(), lr=3e-3, weight_decay=0.01, fused_bucket=True)
        return m, opt

    def _step(m: VisionTransformer, opt: AdamW, x: tf.Tensor, y: tf.Tensor) -> float:
        opt.zero_grad()
        loss = F.cross_entropy(m(x), y)
        loss.backward()
        opt.step()
        return float(loss.item())

    batches = [
        (
            tf.as_tensor(_make_separable_uint8_nhwc_batch(8, seed=10 + s)[0], device="cuda"),
            tf.as_tensor(_make_separable_uint8_nhwc_batch(8, seed=10 + s)[1], device="cuda"),
        )
        for s in range(5)
    ]

    m_ref, opt_ref = _build_vit_and_opt(500)
    ckpt_dir = tmp_path / "vit_ckpt_step3"
    ref_losses: list[float] = []
    for idx, (bx, by) in enumerate(batches):
        ref_losses.append(_step(m_ref, opt_ref, bx, by))
        if idx == 2:
            save_checkpoint(
                ckpt_dir,
                m_ref,
                optimizer=opt_ref,
                extra={"step": 3, "model": "vit_tiny"},
                metadata={"task": "vit_resume"},
            )

    ckpt_files = {p.name for p in ckpt_dir.iterdir()}
    assert ckpt_files == {
        "model.safetensors",
        "optimizer.safetensors",
        "optimizer_meta.json",
        "checkpoint.json",
    }
    assert not any(f.endswith((".pt", ".pth", ".pkl", ".pickle")) for f in ckpt_files)

    m_res, opt_res = _build_vit_and_opt(999)
    res = load_checkpoint(m_res, ckpt_dir, optimizer=opt_res, device="cuda")
    assert res.missing_keys == ()
    assert res.unexpected_keys == ()
    assert res.extra == {"step": 3, "model": "vit_tiny"}

    for idx in range(3, 5):
        bx, by = batches[idx]
        loss_res = _step(m_res, opt_res, bx, by)
        assert math.isclose(loss_res, ref_losses[idx], rel_tol=1e-6, abs_tol=1e-6)

    for k, p_ref in m_ref.state_dict().items():
        assert _max_abs_diff(p_ref, m_res.state_dict()[k]) < 1e-6


def test_agent_documentation_guide_and_module_docstrings():
    expected_topics = (
        "overview",
        "tensors",
        "nn",
        "compile",
        "optim",
        "io",
        "peft",
        "inference",
        "rl",
        "debug",
    )
    assert set(tf.API_GUIDE.keys()) == set(expected_topics)

    index_txt = tf.guide()
    assert isinstance(index_txt, str) and len(index_txt) > 100
    for topic in expected_topics:
        assert topic in index_txt
        body = tf.guide(topic)
        assert isinstance(body, str) and len(body.strip()) > 80
        assert body == tf.API_GUIDE[topic]

    with pytest.raises(KeyError, match="overview"):
        tf.guide("nonexistent_topic_xyz")

    documented_modules = (
        "tilefusion",
        "tilefusion.nn",
        "tilefusion.nn.blocks",
        "tilefusion.optim",
        "tilefusion.io",
        "tilefusion.peft",
        "tilefusion.compile",
        "tilefusion.cuda",
        "tilefusion.amp",
    )
    for mod_name in documented_modules:
        mod = importlib.import_module(mod_name)
        doc = getattr(mod, "__doc__", None)
        assert isinstance(doc, str) and len(doc.strip()) >= 60, f"missing/short __doc__ on {mod_name}"

    # Verify key symbols & functions also carry informative docstrings
    assert tf.as_tensor.__doc__ and "__dlpack__" in tf.as_tensor.__doc__
    assert tf.eager_debug.__doc__ and "TILEFUSION_EAGER_DEBUG" in tf.eager_debug.__doc__
    assert save_checkpoint.__doc__ and "safetensors" in save_checkpoint.__doc__
    assert load_checkpoint.__doc__ and "LoadResult" in load_checkpoint.__doc__

    # Verify qualified symbol references across API_GUIDE and module __doc__ strings are live (no stale symbols)
    ns_map = {
        "tf": tf,
        "nn": nn,
        "F": F,
        "tf.nn": tf.nn,
        "tf.optim": tf.optim,
        "tf.io": tf.io,
        "tf.peft": tf.peft,
        "tf.inference": tf.inference,
        "tf.rl": tf.rl,
        "tf.cuda": tf.cuda,
        "tf.amp": tf.amp,
        "tf.testing": tf.testing,
    }
    texts_to_check = [index_txt, *tf.API_GUIDE.values()] + [
        importlib.import_module(m).__doc__ or "" for m in documented_modules
    ]
    qual_pat = re.compile(
        r"\b(tf\.(?:nn|optim|io|peft|inference|rl|cuda|amp|testing)|tf|nn|F)\.([A-Za-z_][A-Za-z0-9_]*)\b"
    )
    for text in texts_to_check:
        for prefix, attr in qual_pat.findall(text):
            if prefix == "tf" and attr in {"guide", "API_GUIDE"}:
                assert hasattr(tf, attr)
                continue
            target_ns = ns_map[prefix]
            assert hasattr(target_ns, attr), f"Stale symbol reference in docs: {prefix}.{attr}"
