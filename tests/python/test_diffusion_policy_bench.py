from __future__ import annotations

from collections import defaultdict
import time
from typing import Literal

import pytest

import tilefusion as tf
import tilefusion.nn as nn
import tilefusion.nn.functional as F
from tilefusion.optim import AdamW, clip_optimizer_grads
from tilefusion._typing import ConvLayout


Layout2D = Literal["nhwc", "nchw"]
Layout1D = Literal["nlc", "ncl"]
ActKind = Literal["mish", "silu"]


def _gn_layout(layout: Layout2D | Layout1D) -> ConvLayout:
    return "nhwc" if layout in ("nhwc", "nlc") else "nchw"


def _apply_act(x: tf.Tensor, act: ActKind) -> tf.Tensor:
    return F.mish(x) if act == "mish" else F.silu(x)


def _conv2d_out_dim(size: int, kernel: int, stride: int, padding: int, dilation: int = 1) -> int:
    return (size + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1


def _resnet18_feat_hw(img_h: int, img_w: int) -> tuple[int, int]:
    # Stem 7x7 s=2 p=3 -> MaxPool 3x3 s=2 p=1 -> stages with stride 1, 2, 2, 2
    h = _conv2d_out_dim(img_h, 7, 2, 3)
    w = _conv2d_out_dim(img_w, 7, 2, 3)
    h = _conv2d_out_dim(h, 3, 2, 1)
    w = _conv2d_out_dim(w, 3, 2, 1)
    for stride in (1, 2, 2, 2):
        h = _conv2d_out_dim(h, 3, stride, 1)
        w = _conv2d_out_dim(w, 3, stride, 1)
    return h, w


class SpatialSoftmax(nn.Module):
    """Spatial Softmax keypoint pooling (Chi et al. / Mandlekar et al.)."""

    def __init__(
        self,
        in_channels: int,
        num_kp: int,
        height: int,
        width: int,
        *,
        layout: Layout2D = "nhwc",
        dtype=tf.float16,
        device="cuda",
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_kp = int(num_kp)
        self.height = int(height)
        self.width = int(width)
        self.layout: Layout2D = layout

        self.nets: nn.Conv2d | None
        if self.num_kp > 0 and self.num_kp != self.in_channels:
            self.nets = nn.Conv2d(
                self.in_channels,
                self.num_kp,
                kernel_size=1,
                bias=True,
                layout=layout,
                dtype=dtype,
                device=device,
            )
        else:
            self.nets = None
            self.num_kp = self.in_channels

        hw = self.height * self.width
        xs = [(-1.0 + 2.0 * j / max(1, self.width - 1)) if self.width > 1 else 0.0 for j in range(self.width)]
        ys = [(-1.0 + 2.0 * i / max(1, self.height - 1)) if self.height > 1 else 0.0 for i in range(self.height)]
        pos_x_list = [xs[j] for _ in range(self.height) for j in range(self.width)]
        pos_y_list = [ys[i] for i in range(self.height) for _ in range(self.width)]
        self.register_buffer("pos_x", tf.tensor(pos_x_list, dtype=tf.float32, device=device).reshape(1, 1, hw))
        self.register_buffer("pos_y", tf.tensor(pos_y_list, dtype=tf.float32, device=device).reshape(1, 1, hw))

    def forward(self, feature: tf.Tensor) -> tf.Tensor:
        if self.nets is not None:
            feature = self.nets(feature)

        in_dtype = feature.dtype
        if self.layout == "nhwc":
            n, h, w, c = feature.shape
            feat_nc_hw = feature.reshape(n, h * w, c).permute((0, 2, 1)).contiguous()
        else:
            n, c, h, w = feature.shape
            feat_nc_hw = feature.reshape(n, c, h * w)

        attn = F.softmax(feat_nc_hw.float(), dim=-1)
        assert self.pos_x is not None and self.pos_y is not None
        expected_x = (attn * self.pos_x).sum(dim=-1)
        expected_y = (attn * self.pos_y).sum(dim=-1)
        out = tf.cat([expected_x, expected_y], dim=-1)
        return out if in_dtype == tf.float32 else out.to(in_dtype)


class _BasicBlock(nn.Module):
    def __init__(
        self,
        in_planes: int,
        planes: int,
        stride: int = 1,
        *,
        norm: Literal["gn", "bn"] = "gn",
        layout: Layout2D = "nhwc",
        dtype=tf.float16,
        device="cuda",
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False, layout=layout, dtype=dtype, device=device
        )
        self.norm1 = self._make_norm(norm, planes, layout, dtype, device)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False, layout=layout, dtype=dtype, device=device
        )
        self.norm2 = self._make_norm(norm, planes, layout, dtype, device)
        if stride != 1 or in_planes != planes:
            self.downsample: nn.Module | None = nn.Sequential(
                nn.Conv2d(
                    in_planes, planes, kernel_size=1, stride=stride, bias=False, layout=layout, dtype=dtype, device=device
                ),
                self._make_norm(norm, planes, layout, dtype, device),
            )
        else:
            self.downsample = None

    @staticmethod
    def _make_norm(norm: Literal["gn", "bn"], channels: int, layout: Layout2D, dtype, device) -> nn.Module:
        if norm == "gn":
            return nn.GroupNorm(max(1, channels // 16), channels, layout=layout, dtype=dtype, device=device)
        return nn.BatchNorm2d(channels, track_running_stats=False, layout=layout, dtype=dtype, device=device)

    def forward(self, x: tf.Tensor) -> tf.Tensor:
        identity = x
        out = F.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return F.relu(out + identity)


class ResNet18Encoder(nn.Module):
    """Diffusion Policy ResNet-18 vision backbone (GroupNorm/BatchNorm + SpatialSoftmax)."""

    def __init__(
        self,
        in_channels: int = 3,
        base_width: int = 64,
        *,
        img_h: int = 96,
        img_w: int = 96,
        num_kp: int = 32,
        use_spatial_softmax: bool = True,
        norm: Literal["gn", "bn"] = "gn",
        layout: Layout2D = "nhwc",
        dtype=tf.float16,
        device="cuda",
    ) -> None:
        super().__init__()
        self.layout: Layout2D = layout
        self.use_spatial_softmax = use_spatial_softmax
        self.in_planes = base_width

        self.conv1 = nn.Conv2d(
            in_channels, base_width, kernel_size=7, stride=2, padding=3, bias=False, layout=layout, dtype=dtype, device=device
        )
        self.norm1 = _BasicBlock._make_norm(norm, base_width, layout, dtype, device)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1, layout=layout)

        self.layer1 = self._make_layer(base_width, 2, stride=1, norm=norm, layout=layout, dtype=dtype, device=device)
        self.layer2 = self._make_layer(base_width * 2, 2, stride=2, norm=norm, layout=layout, dtype=dtype, device=device)
        self.layer3 = self._make_layer(base_width * 4, 2, stride=2, norm=norm, layout=layout, dtype=dtype, device=device)
        self.layer4 = self._make_layer(base_width * 8, 2, stride=2, norm=norm, layout=layout, dtype=dtype, device=device)

        feat_dim = base_width * 8
        if use_spatial_softmax:
            fh, fw = _resnet18_feat_hw(img_h, img_w)
            self.head: nn.Module = SpatialSoftmax(feat_dim, num_kp, fh, fw, layout=layout, dtype=dtype, device=device)
            self.out_dim = 2 * num_kp
        else:
            self.head = nn.AdaptiveAvgPool2d((1, 1), layout=layout)
            self.out_dim = feat_dim

    def _make_layer(
        self,
        planes: int,
        blocks: int,
        stride: int,
        *,
        norm: Literal["gn", "bn"],
        layout: Layout2D,
        dtype,
        device,
    ) -> nn.Sequential:
        layers: list[nn.Module] = [
            _BasicBlock(self.in_planes, planes, stride=stride, norm=norm, layout=layout, dtype=dtype, device=device)
        ]
        self.in_planes = planes
        for _ in range(1, blocks):
            layers.append(
                _BasicBlock(self.in_planes, planes, stride=1, norm=norm, layout=layout, dtype=dtype, device=device)
            )
        return nn.Sequential(*layers)

    def forward(self, x: tf.Tensor) -> tf.Tensor:
        out = self.maxpool(F.relu(self.norm1(self.conv1(x))))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.head(out)
        if not self.use_spatial_softmax:
            return out.reshape(out.shape[0], self.out_dim)
        return out


class Conv1dBlock(nn.Module):
    """Conv1d -> GroupNorm -> Mish/SiLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        n_groups: int = 8,
        *,
        act: ActKind = "mish",
        layout: Layout1D = "nlc",
        dtype=tf.float16,
        device="cuda",
    ) -> None:
        super().__init__()
        self.act: ActKind = act
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=False,
            layout=layout,
            dtype=dtype,
            device=device,
        )
        eff_groups = min(n_groups, out_channels)
        while out_channels % eff_groups != 0:
            eff_groups -= 1
        self.norm = nn.GroupNorm(eff_groups, out_channels, layout=_gn_layout(layout), dtype=dtype, device=device)

    def forward(self, x: tf.Tensor) -> tf.Tensor:
        return _apply_act(self.norm(self.conv(x)), self.act)


class Downsample1d(nn.Module):
    def __init__(self, dim: int, *, layout: Layout1D = "nlc", dtype=tf.float16, device="cuda") -> None:
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, kernel_size=3, stride=2, padding=1, layout=layout, dtype=dtype, device=device)

    def forward(self, x: tf.Tensor) -> tf.Tensor:
        return self.conv(x)


class Upsample1d(nn.Module):
    def __init__(self, dim: int, *, layout: Layout1D = "nlc", dtype=tf.float16, device="cuda") -> None:
        super().__init__()
        self.layout: Layout1D = layout
        self.conv = nn.Conv1d(dim, dim, kernel_size=3, padding=1, layout=layout, dtype=dtype, device=device)

    def forward(self, x: tf.Tensor) -> tf.Tensor:
        x_up = F.interpolate(x, scale_factor=2, mode="nearest", layout=self.layout)
        return self.conv(x_up)


class ConditionalResidualBlock1D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_dim: int,
        kernel_size: int = 5,
        n_groups: int = 8,
        *,
        cond_predict_scale: bool = True,
        act: ActKind = "mish",
        layout: Layout1D = "nlc",
        dtype=tf.float16,
        device="cuda",
    ) -> None:
        super().__init__()
        self.out_channels = int(out_channels)
        self.cond_predict_scale = bool(cond_predict_scale)
        self.act: ActKind = act
        self.layout: Layout1D = layout

        self.block1 = Conv1dBlock(
            in_channels, out_channels, kernel_size=kernel_size, n_groups=n_groups, act=act, layout=layout, dtype=dtype, device=device
        )
        self.block2 = Conv1dBlock(
            out_channels, out_channels, kernel_size=kernel_size, n_groups=n_groups, act=act, layout=layout, dtype=dtype, device=device
        )
        cond_out = out_channels * 2 if cond_predict_scale else out_channels
        self.cond_proj = nn.Linear(cond_dim, cond_out, dtype=dtype, device=device)

        if in_channels != out_channels:
            self.residual_conv: nn.Conv1d | None = nn.Conv1d(
                in_channels, out_channels, kernel_size=1, layout=layout, dtype=dtype, device=device
            )
        else:
            self.residual_conv = None

    def forward(self, x: tf.Tensor, cond: tf.Tensor) -> tf.Tensor:
        out = self.block1(x)
        embed = self.cond_proj(_apply_act(cond, self.act))
        b = embed.shape[0]
        if self.cond_predict_scale:
            scale, bias = embed.chunk(2, dim=-1)
            if self.layout == "nlc":
                scale = scale.reshape(b, 1, self.out_channels)
                bias = bias.reshape(b, 1, self.out_channels)
            else:
                scale = scale.reshape(b, self.out_channels, 1)
                bias = bias.reshape(b, self.out_channels, 1)
            out = scale * out + bias
        else:
            if self.layout == "nlc":
                embed = embed.reshape(b, 1, self.out_channels)
            else:
                embed = embed.reshape(b, self.out_channels, 1)
            out = out + embed
        out = self.block2(out)
        res = self.residual_conv(x) if self.residual_conv is not None else x
        return out + res


class ConditionalUnet1D(nn.Module):
    """Chi et al. 1D Conditional U-Net for Robotic Diffusion Policy."""

    def __init__(
        self,
        input_dim: int,
        global_cond_dim: int,
        diffusion_step_embed_dim: int = 256,
        down_dims: tuple[int, ...] = (256, 512, 1024),
        kernel_size: int = 5,
        n_groups: int = 8,
        *,
        cond_predict_scale: bool = True,
        act: ActKind = "mish",
        layout: Layout1D = "nlc",
        dtype=tf.float16,
        device="cuda",
    ) -> None:
        super().__init__()
        self.layout: Layout1D = layout
        self.act: ActKind = act
        self.down_dims = tuple(down_dims)
        dsed = int(diffusion_step_embed_dim)
        cond_dim = dsed + int(global_cond_dim)

        self.time_emb = nn.SinusoidalPosEmb(dsed, dtype=dtype, device=device)
        self.time_fc1 = nn.Linear(dsed, dsed * 4, dtype=dtype, device=device)
        self.time_fc2 = nn.Linear(dsed * 4, dsed, dtype=dtype, device=device)

        all_dims = [input_dim, *self.down_dims]
        in_out = list(zip(all_dims[:-1], all_dims[1:]))

        self.down_res1 = nn.ModuleList()
        self.down_res2 = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for idx, (dim_in, dim_out) in enumerate(in_out):
            self.down_res1.append(
                ConditionalResidualBlock1D(
                    dim_in, dim_out, cond_dim, kernel_size, n_groups,
                    cond_predict_scale=cond_predict_scale, act=act, layout=layout, dtype=dtype, device=device,
                )
            )
            self.down_res2.append(
                ConditionalResidualBlock1D(
                    dim_out, dim_out, cond_dim, kernel_size, n_groups,
                    cond_predict_scale=cond_predict_scale, act=act, layout=layout, dtype=dtype, device=device,
                )
            )
            if idx < len(in_out) - 1:
                self.downsamples.append(Downsample1d(dim_out, layout=layout, dtype=dtype, device=device))

        mid_dim = self.down_dims[-1]
        self.mid_res1 = ConditionalResidualBlock1D(
            mid_dim, mid_dim, cond_dim, kernel_size, n_groups,
            cond_predict_scale=cond_predict_scale, act=act, layout=layout, dtype=dtype, device=device,
        )
        self.mid_res2 = ConditionalResidualBlock1D(
            mid_dim, mid_dim, cond_dim, kernel_size, n_groups,
            cond_predict_scale=cond_predict_scale, act=act, layout=layout, dtype=dtype, device=device,
        )

        self.up_res1 = nn.ModuleList()
        self.up_res2 = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for dim_in, dim_out in reversed(in_out[1:]):
            self.up_res1.append(
                ConditionalResidualBlock1D(
                    dim_out * 2, dim_in, cond_dim, kernel_size, n_groups,
                    cond_predict_scale=cond_predict_scale, act=act, layout=layout, dtype=dtype, device=device,
                )
            )
            self.up_res2.append(
                ConditionalResidualBlock1D(
                    dim_in, dim_in, cond_dim, kernel_size, n_groups,
                    cond_predict_scale=cond_predict_scale, act=act, layout=layout, dtype=dtype, device=device,
                )
            )
            self.upsamples.append(Upsample1d(dim_in, layout=layout, dtype=dtype, device=device))

        start_dim = self.down_dims[0]
        self.final_block = Conv1dBlock(
            start_dim * 2, start_dim, kernel_size=kernel_size, n_groups=n_groups, act=act, layout=layout, dtype=dtype, device=device
        )
        self.final_conv = nn.Conv1d(start_dim, input_dim, kernel_size=1, layout=layout, dtype=dtype, device=device)

    def forward(
        self,
        sample: tf.Tensor,
        timestep: tf.Tensor,
        global_cond: tf.Tensor | None = None,
    ) -> tf.Tensor:
        t_feat = self.time_emb(timestep)
        t_feat = self.time_fc2(_apply_act(self.time_fc1(t_feat), self.act))
        cond = tf.cat([t_feat, global_cond], dim=-1) if global_cond is not None else t_feat
        cat_dim = -1 if self.layout == "nlc" else 1

        h_skips: list[tf.Tensor] = []
        x = sample
        num_levels = len(self.down_res1)
        for idx in range(num_levels):
            x = self.down_res1[idx](x, cond)
            x = self.down_res2[idx](x, cond)
            h_skips.append(x)
            if idx < num_levels - 1:
                x = self.downsamples[idx](x)

        x = self.mid_res1(x, cond)
        x = self.mid_res2(x, cond)

        for idx in range(len(self.up_res1)):
            skip = h_skips.pop()
            x = tf.cat([x, skip], dim=cat_dim)
            x = self.up_res1[idx](x, cond)
            x = self.up_res2[idx](x, cond)
            x = self.upsamples[idx](x)

        skip0 = h_skips.pop()
        x = tf.cat([x, skip0], dim=cat_dim)
        x = self.final_block(x)
        return self.final_conv(x)


class DiffusionPolicy(nn.Module):
    """End-to-end ResNet-18 Vision Encoder + ConditionalUnet1D Diffusion Policy."""

    def __init__(
        self,
        *,
        n_obs_steps: int = 2,
        n_views: int = 2,
        img_h: int = 96,
        img_w: int = 96,
        img_channels: int = 3,
        state_dim: int = 14,
        action_dim: int = 10,
        num_kp: int = 32,
        use_spatial_softmax: bool = True,
        vision_norm: Literal["gn", "bn"] = "gn",
        down_dims: tuple[int, ...] = (256, 512, 1024),
        diffusion_step_embed_dim: int = 256,
        kernel_size: int = 5,
        n_groups: int = 8,
        cond_predict_scale: bool = True,
        act: ActKind = "mish",
        layout_2d: Layout2D = "nhwc",
        layout_1d: Layout1D = "nlc",
        dtype=tf.float16,
        device="cuda",
    ) -> None:
        super().__init__()
        self.n_obs_steps = int(n_obs_steps)
        self.n_views = int(n_views)
        self.layout_2d: Layout2D = layout_2d
        self.layout_1d: Layout1D = layout_1d

        self.vision_encoder = ResNet18Encoder(
            in_channels=img_channels,
            base_width=64,
            img_h=img_h,
            img_w=img_w,
            num_kp=num_kp,
            use_spatial_softmax=use_spatial_softmax,
            norm=vision_norm,
            layout=layout_2d,
            dtype=dtype,
            device=device,
        )
        global_cond_dim = self.n_obs_steps * (self.n_views * self.vision_encoder.out_dim + int(state_dim))
        self.noise_pred_net = ConditionalUnet1D(
            input_dim=action_dim,
            global_cond_dim=global_cond_dim,
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=down_dims,
            kernel_size=kernel_size,
            n_groups=n_groups,
            cond_predict_scale=cond_predict_scale,
            act=act,
            layout=layout_1d,
            dtype=dtype,
            device=device,
        )

    def encode_obs(self, obs_imgs: tf.Tensor, obs_state: tf.Tensor) -> tf.Tensor:
        # obs_imgs: [B, T_o, V, H, W, C] (nhwc) or [B, T_o, V, C, H, W] (nchw)
        b, to, v, d1, d2, d3 = obs_imgs.shape
        imgs_flat = obs_imgs.reshape(b * to * v, d1, d2, d3)
        vis_feat = self.vision_encoder(imgs_flat).reshape(b, to * v * self.vision_encoder.out_dim)
        state_flat = obs_state.reshape(b, -1)
        return tf.cat([vis_feat, state_flat], dim=-1)

    def forward(
        self,
        obs_imgs: tf.Tensor,
        obs_state: tf.Tensor,
        noisy_actions: tf.Tensor,
        timesteps: tf.Tensor,
    ) -> tf.Tensor:
        global_cond = self.encode_obs(obs_imgs, obs_state)
        return self.noise_pred_net(noisy_actions, timesteps, global_cond=global_cond)

    def compute_loss(
        self,
        obs_imgs: tf.Tensor,
        obs_state: tf.Tensor,
        actions: tf.Tensor,
        noise: tf.Tensor,
        timesteps: tf.Tensor,
        sqrt_alpha_bar: tf.Tensor,
        sqrt_one_minus_alpha_bar: tf.Tensor,
    ) -> tf.Tensor:
        noisy_actions = sqrt_alpha_bar * actions + sqrt_one_minus_alpha_bar * noise
        pred = self.forward(obs_imgs, obs_state, noisy_actions, timesteps)
        diff = pred.float() - noise.float()
        return (diff * diff).mean()


def _resnet18_dp_flops(
    n_imgs: int,
    h: int,
    w: int,
    *,
    in_c: int = 3,
    base: int = 64,
    num_kp: int = 32,
    use_spatial_softmax: bool = True,
) -> int:
    total = 0
    # Stem 7x7 s=2 p=3 + 3x3 s=2 p=1 MaxPool
    oh = _conv2d_out_dim(h, 7, 2, 3)
    ow = _conv2d_out_dim(w, 7, 2, 3)
    total += 2 * n_imgs * base * oh * ow * in_c * 49
    oh = _conv2d_out_dim(oh, 3, 2, 1)
    ow = _conv2d_out_dim(ow, 3, 2, 1)

    cur_c = base
    for stage_idx, planes in enumerate((base, base * 2, base * 4, base * 8)):
        stride = 1 if stage_idx == 0 else 2
        nxt_h = _conv2d_out_dim(oh, 3, stride, 1)
        nxt_w = _conv2d_out_dim(ow, 3, stride, 1)
        total += 2 * n_imgs * planes * nxt_h * nxt_w * cur_c * 9
        total += 2 * n_imgs * planes * nxt_h * nxt_w * planes * 9
        if stride != 1 or cur_c != planes:
            total += 2 * n_imgs * planes * nxt_h * nxt_w * cur_c * 1
        total += 2 * n_imgs * planes * nxt_h * nxt_w * planes * 9
        total += 2 * n_imgs * planes * nxt_h * nxt_w * planes * 9
        cur_c, oh, ow = planes, nxt_h, nxt_w

    if use_spatial_softmax and num_kp != cur_c:
        total += 2 * n_imgs * num_kp * oh * ow * cur_c * 1
    return total


def _unet1d_flops(
    b: int,
    t_p: int,
    action_dim: int,
    global_cond_dim: int,
    *,
    dsed: int = 256,
    down_dims: tuple[int, ...] = (256, 512, 1024),
    kernel_size: int = 5,
    cond_predict_scale: bool = True,
) -> int:
    total = 0
    cond_dim = dsed + global_cond_dim
    # Timestep MLP
    total += 2 * b * dsed * (dsed * 4)
    total += 2 * b * (dsed * 4) * dsed

    def res_block_flops(cin: int, cout: int, length: int) -> int:
        f = 0
        f += 2 * b * length * cout * cin * kernel_size
        f += 2 * b * length * cout * cout * kernel_size
        cond_out = cout * 2 if cond_predict_scale else cout
        f += 2 * b * cond_dim * cond_out
        if cin != cout:
            f += 2 * b * length * cout * cin * 1
        return f

    all_dims = [action_dim, *down_dims]
    in_out = list(zip(all_dims[:-1], all_dims[1:]))
    cur_l = t_p
    for idx, (cin, cout) in enumerate(in_out):
        total += res_block_flops(cin, cout, cur_l)
        total += res_block_flops(cout, cout, cur_l)
        if idx < len(in_out) - 1:
            cur_l = (cur_l + 2 * 1 - 3) // 2 + 1
            total += 2 * b * cur_l * cout * cout * 3

    mid_dim = down_dims[-1]
    total += res_block_flops(mid_dim, mid_dim, cur_l)
    total += res_block_flops(mid_dim, mid_dim, cur_l)

    for cin, cout in reversed(in_out[1:]):
        total += res_block_flops(cout * 2, cin, cur_l)
        total += res_block_flops(cin, cin, cur_l)
        cur_l *= 2
        total += 2 * b * cur_l * cin * cin * 3

    start_dim = down_dims[0]
    total += 2 * b * cur_l * start_dim * (start_dim * 2) * kernel_size
    total += 2 * b * cur_l * action_dim * start_dim * 1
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
    if "group_norm_bwd" in name:
        return "group_norm_bwd"
    if "group_norm" in name:
        return "group_norm_fwd"
    if "batch_norm_bwd" in name:
        return "batch_norm_bwd"
    if "batch_norm" in name:
        return "batch_norm_fwd"
    if "max_pool2d" in name:
        return "max_pool2d"
    if "softmax" in name:
        return "softmax"
    if "matmul" in name:
        return "matmul"
    if "reduce" in name:
        return "reduce"
    if "pointwise" in name:
        return "pointwise"
    if "adamw" in name or "sgd" in name or "bucket" in name or "clip_grad" in name:
        return "optimizer"
    return f"other:{name}"


def _profile_step(
    label: str,
    fn,
    *,
    batch_size: int,
    warmup: int = 2,
    iters: int = 5,
    flops_fwd: int = 0,
    top_n: int = 8,
    bwd_multiplier: float = 3.0,
) -> dict:
    for _ in range(warmup):
        fn()
    tf.cuda.synchronize()
    tf.cuda.reset_peak_memory_stats()

    wall_times: list[float] = []
    for _ in range(iters):
        tf.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        tf.cuda.synchronize()
        t1 = time.perf_counter()
        wall_times.append((t1 - t0) * 1000.0)

    peak_vram_mb = tf.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    wall_times.sort()
    wall_med_ms = wall_times[len(wall_times) // 2]

    with tf.cuda.profile(clear=True, print_summary=False, label=label) as sess:
        fn()
        tf.cuda.synchronize()

    rep_profs = sess.profiles
    cat_ms: dict[str, float] = defaultdict(float)
    cat_cnt: dict[str, int] = defaultdict(int)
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

    total_flops = bwd_multiplier * flops_fwd
    tflops = (total_flops / (wall_med_ms * 1e-3)) / 1e12 if flops_fwd > 0 and wall_med_ms > 0 else 0.0
    gpu_tflops = (total_flops / (total_gpu_ms * 1e-3)) / 1e12 if flops_fwd > 0 and total_gpu_ms > 0 else 0.0
    samples_per_s = batch_size / (wall_med_ms * 1e-3) if wall_med_ms > 0 else 0.0

    print(f"\n=== [{label}] ===")
    print(
        f"wall_med={wall_med_ms:.2f} ms | gpu_sum={total_gpu_ms:.2f} ms | "
        f"cpu_launch={total_cpu_launch_ms:.2f} ms | kernels/step={total_kernels} (profs={len(rep_profs)}) | "
        f"peak_vram={peak_vram_mb:.1f} MB | {samples_per_s:.1f} samples/s | "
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
        "peak_vram_mb": peak_vram_mb,
        "samples_per_s": samples_per_s,
        "cat_ms": dict(cat_ms),
        "cat_cnt": dict(cat_cnt),
        "tflops": tflops,
        "gpu_tflops": gpu_tflops,
    }


def _cleanup_cuda() -> None:
    tf.cuda.synchronize()
    tf.cuda.empty_cache()
    tf.cuda.release_workspace()


def test_diffusion_policy_correctness_and_convergence():
    if not tf.cuda.is_available():
        pytest.skip("CUDA GPU required")

    b, t_o, v, h, w, c = 4, 2, 1, 64, 64, 3
    t_p, action_dim, state_dim = 16, 7, 8

    m_eager = DiffusionPolicy(
        n_obs_steps=t_o,
        n_views=v,
        img_h=h,
        img_w=w,
        img_channels=c,
        state_dim=state_dim,
        action_dim=action_dim,
        num_kp=16,
        down_dims=(64, 128, 256),
        diffusion_step_embed_dim=64,
        kernel_size=5,
        n_groups=8,
        dtype=tf.float32,
        device="cuda",
    )
    m_comp = DiffusionPolicy(
        n_obs_steps=t_o,
        n_views=v,
        img_h=h,
        img_w=w,
        img_channels=c,
        state_dim=state_dim,
        action_dim=action_dim,
        num_kp=16,
        down_dims=(64, 128, 256),
        diffusion_step_embed_dim=64,
        kernel_size=5,
        n_groups=8,
        dtype=tf.float32,
        device="cuda",
    )
    m_comp.load_state_dict(m_eager.state_dict())

    obs_imgs = tf.randn(b, t_o, v, h, w, c, dtype=tf.float32, device="cuda", seed=11)
    obs_state = tf.randn(b, t_o, state_dim, dtype=tf.float32, device="cuda", seed=12)
    actions = tf.randn(b, t_p, action_dim, dtype=tf.float32, device="cuda", seed=13)
    noise = tf.randn(b, t_p, action_dim, dtype=tf.float32, device="cuda", seed=14)
    timesteps = tf.tensor([5, 17, 42, 88], dtype=tf.int32, device="cuda")
    sqrt_ab = tf.full((b, 1, 1), 0.7, dtype=tf.float32, device="cuda")
    sqrt_1mab = tf.full((b, 1, 1), 0.7141428, dtype=tf.float32, device="cuda")

    loss_e = m_eager.compute_loss(obs_imgs, obs_state, actions, noise, timesteps, sqrt_ab, sqrt_1mab)
    loss_e.backward()

    @tf.compile(dynamic=False)
    def compiled_fb(imgs, st, act, eps, ts, sab, s1mab):
        loss = m_comp.compute_loss(imgs, st, act, eps, ts, sab, s1mab)
        loss.backward()
        return loss.detach()

    loss_c = compiled_fb(obs_imgs, obs_state, actions, noise, timesteps, sqrt_ab, sqrt_1mab)
    assert abs(float(loss_e.item()) - float(loss_c.item())) < 1e-4

    for (name, pe), (_, pc) in zip(m_eager.named_parameters(), m_comp.named_parameters()):
        assert pe.grad is not None and pc.grad is not None, f"missing grad on {name}"
        diff = float((pe.grad - pc.grad).abs().max().item())
        assert diff < 1e-2, f"grad mismatch on {name}: max_diff={diff}"

    # Verify multi-step AdamW + clip_optimizer_grads convergence
    opt = AdamW(m_comp.parameters(), lr=1e-3, fused_bucket=True)
    losses: list[float] = []
    for _ in range(8):
        opt.zero_grad(set_to_none=False)
        lval = compiled_fb(obs_imgs, obs_state, actions, noise, timesteps, sqrt_ab, sqrt_1mab)
        clip_optimizer_grads(opt, max_norm=1.0)
        opt.step()
        losses.append(float(lval.item()))

    assert all(tf.isfinite(tf.tensor([v], dtype=tf.float32)).item() for v in losses)
    assert losses[-1] < losses[0] * 0.7, f"expected convergence, got losses={losses}"
    print(f"\n[Correctness & Convergence] eager_loss={float(loss_e.item()):.5f}, compiled_losses={[round(v, 5) for v in losses]}")

    del m_eager, m_comp, opt, compiled_fb
    _cleanup_cuda()


def test_diffusion_policy_training_and_bottleneck_profile():
    if not tf.cuda.is_available():
        pytest.skip("CUDA GPU required")

    hw = tf.cuda.hardware_profile()
    print(f"\nHardware: {hw}")

    # Standard Chi et al. Diffusion Policy workload
    b, t_o, v, h, w, c = 32, 2, 2, 96, 96, 3
    t_p, action_dim, state_dim = 16, 10, 14
    down_dims = (256, 512, 1024)
    num_kp = 32
    dsed = 256

    flops_vis = _resnet18_dp_flops(b * t_o * v, h, w, in_c=c, base=64, num_kp=num_kp, use_spatial_softmax=True)
    global_cond_dim = t_o * (v * (2 * num_kp) + state_dim)
    flops_unet = _unet1d_flops(
        b, t_p, action_dim, global_cond_dim, dsed=dsed, down_dims=down_dims, kernel_size=5, cond_predict_scale=True
    )
    flops_total = flops_vis + flops_unet
    print(
        f"Diffusion Policy Standard (B={b}, To={t_o}, V={v}, {h}x{w}, Tp={t_p}, down={down_dims}):\n"
        f"  Fwd FLOPs: Vision={flops_vis/1e9:.3f} GF + UNet1D={flops_unet/1e9:.3f} GF => Total={flops_total/1e9:.3f} GF "
        f"(Fwd+Bwd ~ {3*flops_total/1e9:.3f} GF)"
    )

    obs_imgs = tf.randn(b, t_o, v, h, w, c, dtype=tf.float16, device="cuda", seed=1)
    obs_state = tf.randn(b, t_o, state_dim, dtype=tf.float16, device="cuda", seed=2)
    actions = tf.randn(b, t_p, action_dim, dtype=tf.float16, device="cuda", seed=3)
    noise = tf.randn(b, t_p, action_dim, dtype=tf.float16, device="cuda", seed=4)
    timesteps = tf.randint(0, 100, (b,), dtype=tf.int32, device="cuda")
    sqrt_ab = tf.full((b, 1, 1), 0.7, dtype=tf.float16, device="cuda")
    sqrt_1mab = tf.full((b, 1, 1), 0.714, dtype=tf.float16, device="cuda")

    # ------------------------------------------------------------------
    # Scenario 1: Standard NHWC/NLC FP16 (Eager vs Compiled vs CUDAGraph)
    # ------------------------------------------------------------------
    m_std = DiffusionPolicy(
        n_obs_steps=t_o, n_views=v, img_h=h, img_w=w, img_channels=c,
        state_dim=state_dim, action_dim=action_dim, num_kp=num_kp,
        down_dims=down_dims, diffusion_step_embed_dim=dsed,
        layout_2d="nhwc", layout_1d="nlc", dtype=tf.float16, device="cuda",
    )
    n_vis_params = m_std.vision_encoder.num_parameters()
    n_unet_params = m_std.noise_pred_net.num_parameters()
    print(f"Parameters: Vision(ResNet18+SpatialSoftmax)={n_vis_params/1e6:.2f}M, UNet1D={n_unet_params/1e6:.2f}M, Total={(n_vis_params+n_unet_params)/1e6:.2f}M")

    opt_std = AdamW(m_std.parameters(), lr=1e-4, fused_bucket=True)

    def eager_step():
        opt_std.zero_grad(set_to_none=False)
        loss = m_std.compute_loss(obs_imgs, obs_state, actions, noise, timesteps, sqrt_ab, sqrt_1mab)
        loss.backward()
        clip_optimizer_grads(opt_std, max_norm=1.0)
        opt_std.step()
        return loss

    res_eager = _profile_step("1a. DiffusionPolicy NHWC/NLC FP16 (Eager)", eager_step, batch_size=b, warmup=1, iters=3, flops_fwd=flops_total)

    @tf.compile(dynamic=False)
    def compiled_fb_std(imgs, st, act, eps, ts, sab, s1mab):
        loss = m_std.compute_loss(imgs, st, act, eps, ts, sab, s1mab)
        loss.backward()
        return loss.detach()

    def compiled_step_std():
        opt_std.zero_grad(set_to_none=False)
        loss = compiled_fb_std(obs_imgs, obs_state, actions, noise, timesteps, sqrt_ab, sqrt_1mab)
        clip_optimizer_grads(opt_std, max_norm=1.0)
        opt_std.step()
        return loss

    res_comp = _profile_step("1b. DiffusionPolicy NHWC/NLC FP16 (Compiled + fused AdamW)", compiled_step_std, batch_size=b, warmup=2, iters=5, flops_fwd=flops_total, top_n=12)
    assert res_comp["wall_med_ms"] < res_eager["wall_med_ms"]

    del opt_std, compiled_fb_std

    # 1c. Closed-loop CUDAGraph Replay (capturable=True AdamW)
    opt_cg = AdamW(m_std.parameters(), lr=1e-4, fused_bucket=True, capturable=True)
    loss_buf = tf.empty((1,), dtype=tf.float32, device="cuda")

    @tf.compile(dynamic=False)
    def compiled_fb_cg(imgs, st, act, eps, ts, sab, s1mab):
        loss = m_std.compute_loss(imgs, st, act, eps, ts, sab, s1mab)
        loss.backward()
        return loss.detach()

    def cg_step():
        opt_cg.zero_grad(set_to_none=False)
        loss = compiled_fb_cg(obs_imgs, obs_state, actions, noise, timesteps, sqrt_ab, sqrt_1mab)
        with tf.no_grad():
            loss_buf.copy_(loss.reshape(1))
        clip_optimizer_grads(opt_cg, max_norm=1.0)
        opt_cg.step()

    for _ in range(2):
        cg_step()
    tf.cuda.synchronize()
    pool = tf.cuda.graph_pool_handle()
    g = tf.cuda.CUDAGraph(pool=pool)
    with tf.cuda.graph(g, pool=pool):
        cg_step()
    tf.cuda.synchronize()

    res_cg = _profile_step("1c. DiffusionPolicy NHWC/NLC FP16 (CUDAGraph Replay)", g.replay, batch_size=b, warmup=2, iters=5, flops_fwd=flops_total)
    assert res_cg["wall_med_ms"] > 0.0

    del g, pool, opt_cg, compiled_fb_cg, m_std, loss_buf
    _cleanup_cuda()

    # ------------------------------------------------------------------
    # Scenario 2: Component Isolation (ResNet18 GN vs BN, UNet1D Tp=16 vs Tp=64)
    # ------------------------------------------------------------------
    n_vis_imgs = b * t_o * v
    x_vis = tf.randn(n_vis_imgs, h, w, c, dtype=tf.float16, device="cuda", seed=21)
    for norm_kind in ("gn", "bn"):
        enc = ResNet18Encoder(in_channels=c, base_width=64, img_h=h, img_w=w, num_kp=num_kp, use_spatial_softmax=True, norm=norm_kind, layout="nhwc", dtype=tf.float16, device="cuda")

        @tf.compile(dynamic=False)
        def vis_fb(xi):
            y = enc(xi)
            loss = (y.float() * y.float()).mean()
            loss.backward()
            return loss.detach()

        _profile_step(f"2a. ResNet18Encoder ({norm_kind.upper()} + SpatialSoftmax, N={n_vis_imgs}, 96x96)", lambda: vis_fb(x_vis), batch_size=n_vis_imgs, warmup=2, iters=5, flops_fwd=flops_vis, top_n=10)
        del enc, vis_fb
        _cleanup_cuda()
    del x_vis

    for b_u, tp_u, label_u in [(32, 16, "Tp=16, B=32"), (64, 64, "Tp=64, B=64")]:
        unet = ConditionalUnet1D(action_dim, global_cond_dim, diffusion_step_embed_dim=dsed, down_dims=down_dims, layout="nlc", dtype=tf.float16, device="cuda")
        xu = tf.randn(b_u, tp_u, action_dim, dtype=tf.float16, device="cuda", seed=31)
        tu = tf.randint(0, 100, (b_u,), dtype=tf.int32, device="cuda")
        cu = tf.randn(b_u, global_cond_dim, dtype=tf.float16, device="cuda", seed=33)
        fl_u = _unet1d_flops(b_u, tp_u, action_dim, global_cond_dim, dsed=dsed, down_dims=down_dims)

        @tf.compile(dynamic=False)
        def unet_fb(x_in, t_in, c_in):
            y = unet(x_in, t_in, c_in)
            loss = (y.float() * y.float()).mean()
            loss.backward()
            return loss.detach()

        _profile_step(f"2b. ConditionalUnet1D NLC ({label_u})", lambda: unet_fb(xu, tu, cu), batch_size=b_u, warmup=2, iters=5, flops_fwd=fl_u, top_n=10)
        del unet, unet_fb, xu, tu, cu
        _cleanup_cuda()

    # ------------------------------------------------------------------
    # Scenario 3: NCHW / NCL Layout Promotion Analysis under @tf.compile
    # ------------------------------------------------------------------
    obs_imgs_nchw = tf.randn(b, t_o, v, c, h, w, dtype=tf.float16, device="cuda", seed=41)
    actions_ncl = tf.randn(b, action_dim, t_p, dtype=tf.float16, device="cuda", seed=42)
    noise_ncl = tf.randn(b, action_dim, t_p, dtype=tf.float16, device="cuda", seed=43)
    sqrt_ab_ncl = tf.full((b, 1, 1), 0.7, dtype=tf.float16, device="cuda")
    sqrt_1mab_ncl = tf.full((b, 1, 1), 0.714, dtype=tf.float16, device="cuda")

    m_nchw = DiffusionPolicy(
        n_obs_steps=t_o, n_views=v, img_h=h, img_w=w, img_channels=c,
        state_dim=state_dim, action_dim=action_dim, num_kp=num_kp,
        down_dims=down_dims, diffusion_step_embed_dim=dsed,
        layout_2d="nchw", layout_1d="ncl", dtype=tf.float16, device="cuda",
    )
    opt_nchw = AdamW(m_nchw.parameters(), lr=1e-4, fused_bucket=True)

    @tf.compile(dynamic=False)
    def compiled_fb_nchw(imgs, st, act, eps, ts, sab, s1mab):
        loss = m_nchw.compute_loss(imgs, st, act, eps, ts, sab, s1mab)
        loss.backward()
        return loss.detach()

    def compiled_step_nchw():
        opt_nchw.zero_grad(set_to_none=False)
        loss = compiled_fb_nchw(obs_imgs_nchw, obs_state, actions_ncl, noise_ncl, timesteps, sqrt_ab_ncl, sqrt_1mab_ncl)
        clip_optimizer_grads(opt_nchw, max_norm=1.0)
        opt_nchw.step()
        return loss

    res_nchw = _profile_step("3. DiffusionPolicy NCHW/NCL FP16 (Compiled + fused AdamW)", compiled_step_nchw, batch_size=b, warmup=2, iters=5, flops_fwd=flops_total, top_n=10)

    expl_nchw = compiled_fb_nchw.explain(obs_imgs_nchw, obs_state, actions_ncl, noise_ncl, timesteps, sqrt_ab_ncl, sqrt_1mab_ncl, include_ir=True)
    ir_lines = expl_nchw.graph_ir.splitlines()
    nhwc_ops = sum(1 for ln in ir_lines if ("conv2d" in ln or "group_norm" in ln or "max_pool2d" in ln) and "layout=nhwc" in ln)
    nchw_ops = sum(1 for ln in ir_lines if ("conv2d" in ln or "group_norm" in ln or "max_pool2d" in ln) and "layout=nchw" in ln)
    transpose_ops = sum(1 for ln in ir_lines if " = transpose " in ln)
    print(f"  [NCHW/NCL IR Promotion]: promoted_nhwc_ops={nhwc_ops}, remaining_nchw_ops={nchw_ops}, transpose_ops={transpose_ops}")
    assert nchw_ops < 50, f"expected NCHW/NCL promotion to reduce remaining_nchw_ops below 50, got {nchw_ops}"
    assert transpose_ops < 273, f"expected transpose_ops < 273, got {transpose_ops}"
    assert res_comp["cat_cnt"].get("pointwise", 0) < 348, (
        f"expected GroupNorm epilogue fusion to reduce pointwise calls below 348, got {res_comp['cat_cnt'].get('pointwise', 0)}"
    )

    del m_nchw, opt_nchw, compiled_fb_nchw, expl_nchw, obs_imgs_nchw, actions_ncl, noise_ncl, sqrt_ab_ncl, sqrt_1mab_ncl
    _cleanup_cuda()

    # ------------------------------------------------------------------
    # Scenario 4: BF16 Standard & 224x224 High-Res Dual-Camera Scaling
    # ------------------------------------------------------------------
    m_bf16 = DiffusionPolicy(
        n_obs_steps=t_o, n_views=v, img_h=h, img_w=w, img_channels=c,
        state_dim=state_dim, action_dim=action_dim, num_kp=num_kp,
        down_dims=down_dims, diffusion_step_embed_dim=dsed,
        layout_2d="nhwc", layout_1d="nlc", dtype=tf.bfloat16, device="cuda",
    )
    opt_bf16 = AdamW(m_bf16.parameters(), lr=1e-4, fused_bucket=True)
    obs_imgs_bf = obs_imgs.bfloat16()
    obs_state_bf = obs_state.bfloat16()
    actions_bf = actions.bfloat16()
    noise_bf = noise.bfloat16()
    sab_bf = sqrt_ab.bfloat16()
    s1mab_bf = sqrt_1mab.bfloat16()

    @tf.compile(dynamic=False)
    def compiled_fb_bf16(imgs, st, act, eps, ts, sab, s1mab):
        loss = m_bf16.compute_loss(imgs, st, act, eps, ts, sab, s1mab)
        loss.backward()
        return loss.detach()

    def compiled_step_bf16():
        opt_bf16.zero_grad(set_to_none=False)
        loss = compiled_fb_bf16(obs_imgs_bf, obs_state_bf, actions_bf, noise_bf, timesteps, sab_bf, s1mab_bf)
        clip_optimizer_grads(opt_bf16, max_norm=1.0)
        opt_bf16.step()
        return loss

    res_bf16 = _profile_step("4a. DiffusionPolicy NHWC/NLC BF16 (Compiled + fused AdamW)", compiled_step_bf16, batch_size=b, warmup=2, iters=5, flops_fwd=flops_total)
    del m_bf16, opt_bf16, compiled_fb_bf16, obs_imgs_bf, obs_state_bf, actions_bf, noise_bf, sab_bf, s1mab_bf
    del obs_imgs, obs_state, actions, noise, timesteps, sqrt_ab, sqrt_1mab
    _cleanup_cuda()

    # 4b. High-res 224x224 Dual-Camera (B=16, To=2, V=2, 224x224x3, Tp=32)
    b2, h2, w2, tp2 = 16, 224, 224, 32
    flops_224 = (
        _resnet18_dp_flops(b2 * t_o * v, h2, w2, in_c=c, base=64, num_kp=num_kp, use_spatial_softmax=True)
        + _unet1d_flops(b2, tp2, action_dim, global_cond_dim, dsed=dsed, down_dims=down_dims)
    )
    print(f"\nHigh-Res 224x224 Fwd FLOPs (B={b2}, To={t_o}, V={v}, Tp={tp2}): {flops_224/1e9:.3f} GF (Fwd+Bwd ~ {3*flops_224/1e9:.3f} GF)")
    m_224 = DiffusionPolicy(
        n_obs_steps=t_o, n_views=v, img_h=h2, img_w=w2, img_channels=c,
        state_dim=state_dim, action_dim=action_dim, num_kp=num_kp,
        down_dims=down_dims, diffusion_step_embed_dim=dsed,
        layout_2d="nhwc", layout_1d="nlc", dtype=tf.float16, device="cuda",
    )
    opt_224 = AdamW(m_224.parameters(), lr=1e-4, fused_bucket=True)
    imgs_224 = tf.randn(b2, t_o, v, h2, w2, c, dtype=tf.float16, device="cuda", seed=51)
    st_224 = tf.randn(b2, t_o, state_dim, dtype=tf.float16, device="cuda", seed=52)
    act_224 = tf.randn(b2, tp2, action_dim, dtype=tf.float16, device="cuda", seed=53)
    eps_224 = tf.randn(b2, tp2, action_dim, dtype=tf.float16, device="cuda", seed=54)
    ts_224 = tf.randint(0, 100, (b2,), dtype=tf.int32, device="cuda")
    sab_224 = tf.full((b2, 1, 1), 0.7, dtype=tf.float16, device="cuda")
    s1mab_224 = tf.full((b2, 1, 1), 0.714, dtype=tf.float16, device="cuda")

    @tf.compile(dynamic=False)
    def compiled_fb_224(imgs, st, act, eps, ts, sab, s1mab):
        loss = m_224.compute_loss(imgs, st, act, eps, ts, sab, s1mab)
        loss.backward()
        return loss.detach()

    def compiled_step_224():
        opt_224.zero_grad(set_to_none=False)
        loss = compiled_fb_224(imgs_224, st_224, act_224, eps_224, ts_224, sab_224, s1mab_224)
        clip_optimizer_grads(opt_224, max_norm=1.0)
        opt_224.step()
        return loss

    res_224 = _profile_step("4b. DiffusionPolicy 224x224 Dual-Cam FP16 (Compiled + fused AdamW)", compiled_step_224, batch_size=b2, warmup=1, iters=3, flops_fwd=flops_224, top_n=10)
    del m_224, opt_224, compiled_fb_224, imgs_224, st_224, act_224, eps_224, ts_224, sab_224, s1mab_224
    _cleanup_cuda()

    # ------------------------------------------------------------------
    # Scenario 5: DDIM 10-Step Real-Time Inference Rollout (B=1, 96x96, FP16)
    # ------------------------------------------------------------------
    m_eval = DiffusionPolicy(
        n_obs_steps=t_o, n_views=v, img_h=h, img_w=w, img_channels=c,
        state_dim=state_dim, action_dim=action_dim, num_kp=num_kp,
        down_dims=down_dims, diffusion_step_embed_dim=dsed,
        layout_2d="nhwc", layout_1d="nlc", dtype=tf.float16, device="cuda",
    )
    m_eval.eval()

    obs_img_1 = tf.randn(1, t_o, v, h, w, c, dtype=tf.float16, device="cuda", seed=61)
    obs_st_1 = tf.randn(1, t_o, state_dim, dtype=tf.float16, device="cuda", seed=62)
    traj_1 = tf.randn(1, t_p, action_dim, dtype=tf.float16, device="cuda", seed=63)
    ts_list = [tf.tensor([90 - i * 10], dtype=tf.int32, device="cuda") for i in range(10)]
    alpha_step = tf.full((1, 1, 1), 0.9, dtype=tf.float16, device="cuda")
    noise_step = tf.full((1, 1, 1), 0.1, dtype=tf.float16, device="cuda")

    flops_ddim = (
        _resnet18_dp_flops(1 * t_o * v, h, w, in_c=c, base=64, num_kp=num_kp, use_spatial_softmax=True)
        + 10 * _unet1d_flops(1, t_p, action_dim, global_cond_dim, dsed=dsed, down_dims=down_dims)
    )

    @tf.compile(dynamic=False)
    def eval_encode(imgs, st):
        with tf.no_grad():
            return m_eval.encode_obs(imgs, st)

    @tf.compile(dynamic=False)
    def eval_unet(x_in, t_in, cond_in):
        with tf.no_grad():
            return m_eval.noise_pred_net(x_in, t_in, global_cond=cond_in)

    out_traj = tf.empty((1, t_p, action_dim), dtype=tf.float16, device="cuda")

    def ddim_10step_rollout():
        with tf.no_grad():
            cond = eval_encode(obs_img_1, obs_st_1)
            x_cur = traj_1
            for t_cur in ts_list:
                eps_pred = eval_unet(x_cur, t_cur, cond)
                x_cur = alpha_step * x_cur - noise_step * eps_pred
            out_traj.copy_(x_cur)

    res_ddim_comp = _profile_step(
        "5a. DDIM 10-Step Eval Rollout B=1 (Compiled encode + 10x UNet)",
        ddim_10step_rollout,
        batch_size=1,
        warmup=2,
        iters=5,
        flops_fwd=flops_ddim,
        bwd_multiplier=1.0,
    )

    for _ in range(2):
        ddim_10step_rollout()
    tf.cuda.synchronize()
    eval_pool = tf.cuda.graph_pool_handle()
    g_eval = tf.cuda.CUDAGraph(pool=eval_pool)
    with tf.cuda.graph(g_eval, pool=eval_pool):
        ddim_10step_rollout()
    tf.cuda.synchronize()

    res_ddim_cg = _profile_step(
        "5b. DDIM 10-Step Eval Rollout B=1 (CUDAGraph Replay)",
        g_eval.replay,
        batch_size=1,
        warmup=2,
        iters=5,
        flops_fwd=flops_ddim,
        bwd_multiplier=1.0,
    )
    hz_comp = 1000.0 / res_ddim_comp["wall_med_ms"]
    hz_cg = 1000.0 / res_ddim_cg["wall_med_ms"]
    print(f"Control Loop Frequency (B=1, DDIM-10): Compiled={hz_comp:.1f} Hz | CUDAGraph={hz_cg:.1f} Hz")

    del g_eval, eval_pool, eval_encode, eval_unet, m_eval
    _cleanup_cuda()

    assert res_comp["gpu_ms"] > 0.0
    assert res_nchw["gpu_ms"] > 0.0
    assert res_bf16["gpu_ms"] > 0.0
    assert res_224["gpu_ms"] > 0.0
    assert hz_cg > 0.0
