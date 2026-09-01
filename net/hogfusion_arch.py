"""HOGFusion: robust infrared-visible image fusion under complex degradations.

This file is self-contained.  It re-implements the HOGFormer building blocks
and adds a continuous cross-modal fusion-state stream, so it does not import
anything from ``hogformer_arch.py``.

Network topology
----------------
* Visible and infrared branches use HOGFormer TransformerBlocks.
* A FusionTB follows every encoder/latent/decoder stage.
* FusionTB returns three tensors: enhanced visible, enhanced infrared, fusion.
* The fusion tensor is propagated continuously across scales (no fusion skip
  connections), while modality-specific encoder features use U-Net skips.
* Three image heads produce a fused intensity image, a restored visible image,
  and a restored infrared image. During training ``forward`` returns all three;
  during evaluation it returns only the fused image.
"""

from __future__ import annotations

import numbers
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


Conv2d = nn.Conv2d


# -----------------------------------------------------------------------------
# Layer normalization
# -----------------------------------------------------------------------------
def to_3d(x: torch.Tensor) -> torch.Tensor:
    return rearrange(x, "b c h w -> b (h w) c")


def to_4d(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    return rearrange(x, "b (h w) c -> b c h w", h=h, w=w)


# Numerical constants are deliberately representable in FP16/BF16.
_NORM_EPS = 1e-6
_HOG_EPS = 1e-6
_TEMPERATURE_MIN = 1e-3
_TEMPERATURE_MAX = 100.0


def _normalize_fp32(
    x: torch.Tensor,
    dim: int = -1,
    eps: float = _NORM_EPS,
) -> torch.Tensor:
    """L2-normalize in FP32 and return FP32.

    PyTorch's default F.normalize epsilon is 1e-12. It underflows to zero in
    FP16 and can therefore turn an all-zero feature vector into NaN. Keeping
    both the norm and division in FP32 removes that failure mode.
    """

    x_float = x.float()
    denominator = torch.linalg.vector_norm(
        x_float, ord=2, dim=dim, keepdim=True
    ).clamp_min(eps)
    return x_float / denominator


def _bounded_temperature(temperature: torch.Tensor) -> torch.Tensor:
    """Return a finite FP32 attention temperature within a safe range."""

    return temperature.float().clamp(
        min=_TEMPERATURE_MIN,
        max=_TEMPERATURE_MAX,
    )


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape: Union[int, Sequence[int]]):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        if len(normalized_shape) != 1:
            raise ValueError("LayerNorm expects a one-dimensional normalized shape.")
        self.normalized_shape = normalized_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_float = x.float()
        sigma = x_float.var(-1, keepdim=True, unbiased=False)
        output = x_float * torch.rsqrt(sigma + 1e-5)
        return output.to(input_dtype)


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape: Union[int, Sequence[int]]):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        if len(normalized_shape) != 1:
            raise ValueError("LayerNorm expects a one-dimensional normalized shape.")
        self.normalized_shape = normalized_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_float = x.float()
        mu = x_float.mean(-1, keepdim=True)
        sigma = x_float.var(-1, keepdim=True, unbiased=False)
        output = (x_float - mu) * torch.rsqrt(sigma + 1e-5)
        return output.to(input_dtype)


class LayerNorm(nn.Module):
    def __init__(self, dim: int, layer_norm_type: str = "WithBias"):
        super().__init__()
        if layer_norm_type == "BiasFree":
            self.body = BiasFree_LayerNorm(dim)
        elif layer_norm_type == "WithBias":
            self.body = WithBias_LayerNorm(dim)
        else:
            raise ValueError(
                f"Unsupported LayerNorm type: {layer_norm_type}. "
                "Expected 'BiasFree' or 'WithBias'."
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


# -----------------------------------------------------------------------------
# HOGFormer DIFF feed-forward network
# -----------------------------------------------------------------------------
def channel_shuffle(x: torch.Tensor, groups: int) -> torch.Tensor:
    if groups <= 0 or x.shape[1] % groups != 0:
        raise ValueError(
            f"groups must divide channels, got channels={x.shape[1]}, groups={groups}."
        )
    b, c, h, w = x.shape
    x = x.view(b, groups, c // groups, h, w)
    x = torch.transpose(x, 1, 2).contiguous()
    return x.view(b, c, h, w)


class ElementScale(nn.Module):
    def __init__(
        self,
        embed_dims: int,
        init_value: float = 0.0,
        requires_grad: bool = True,
    ):
        super().__init__()
        self.scale = nn.Parameter(
            init_value * torch.ones((1, embed_dims, 1, 1)),
            requires_grad=requires_grad,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


def _make_multiple(value: float, divisor: int = 4) -> int:
    """Round to a positive multiple required by PixelShuffle/PixelUnshuffle.

    The supplied HOGFormer source uses ``int(dim * expansion)``.  With the
    default dim=48 and expansion=2.66 this gives 127, which is incompatible
    with PixelShuffle(2).  Rounding to a multiple of four preserves the
    intended width (128) and makes all configured stages executable.
    """

    return max(divisor, int(round(value / divisor)) * divisor)


class FFN_DIFF(nn.Module):
    def __init__(
        self,
        dim: int,
        ffn_expansion_factor: float = 2.667,
        bias: bool = False,
    ):
        super().__init__()
        hidden_features = _make_multiple(dim * ffn_expansion_factor, 4)
        branch_channels = hidden_features // 4

        self.sigma = ElementScale(branch_channels, init_value=1e-5)
        self.decompose = nn.Conv2d(branch_channels, 1, kernel_size=1)
        self.decompose_act = nn.GELU()

        self.project_in = nn.Conv2d(
            dim, hidden_features * 2, kernel_size=1, bias=bias
        )
        self.dwconv_5 = nn.Conv2d(
            branch_channels,
            branch_channels,
            kernel_size=5,
            stride=1,
            padding=2,
            groups=branch_channels,
            bias=bias,
        )
        self.dwconv_dilated2_1 = nn.Conv2d(
            branch_channels,
            branch_channels,
            kernel_size=3,
            stride=1,
            padding=2,
            groups=branch_channels,
            bias=bias,
            dilation=2,
        )
        self.pixel_unshuffle = nn.PixelUnshuffle(2)
        self.pixel_shuffle = nn.PixelShuffle(2)
        self.project_out = nn.Conv2d(
            hidden_features, dim, kernel_size=1, bias=bias
        )

    def feat_decompose(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.sigma(x - self.decompose_act(self.decompose(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.project_in(x)
        x = self.pixel_shuffle(x)
        # Kept consistent with the supplied HOGFormer implementation.
        x = channel_shuffle(x, groups=1)
        x1, x2 = x.chunk(2, dim=1)
        x1 = self.dwconv_5(x1)
        x2 = self.dwconv_dilated2_1(x2)
        x = F.mish(x2) * x1
        x = self.feat_decompose(x)
        x = self.pixel_unshuffle(x)
        return self.project_out(x)


# -----------------------------------------------------------------------------
# HOGFormer dynamic HOG-aware self-attention
# -----------------------------------------------------------------------------
class Attention_DHOGSA(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        bias: bool,
        if_box: bool = True,
        patch_size: int = 8,
        n_bins: int = 9,
    ):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"DHOGSA requires an even channel dimension, got {dim}.")
        if dim % num_heads != 0:
            raise ValueError(
                f"dim must be divisible by num_heads, got dim={dim}, heads={num_heads}."
            )

        self.factor = num_heads
        self.if_box = if_box
        self.num_heads = num_heads
        self.patch_size = patch_size
        self.n_bins = n_bins

        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = Conv2d(dim, dim * 5, kernel_size=1, bias=bias)
        self.qkv_dwconv = Conv2d(
            dim * 5,
            dim * 5,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=dim * 5,
            bias=bias,
        )
        self.project_out = Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.bin_proj = Conv2d(n_bins, dim // 2, kernel_size=1, bias=bias)

        sobel_x = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32
        ).reshape(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32
        ).reshape(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x.repeat(dim, 1, 1, 1))
        self.register_buffer("sobel_y", sobel_y.repeat(dim, 1, 1, 1))

    @staticmethod
    def _pad_last(x: torch.Tensor, factor: int) -> Tuple[torch.Tensor, int]:
        hw = x.shape[-1]
        pad_right = (factor - hw % factor) % factor
        if pad_right:
            x = F.pad(x, (0, pad_right), mode="constant", value=0)
        return x, pad_right

    @staticmethod
    def _unpad_last(x: torch.Tensor, pad_right: int) -> torch.Tensor:
        return x if pad_right == 0 else x[..., :-pad_right]

    @staticmethod
    def _softmax_with_sink(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """Numerically stable exp/(sum(exp)+1), always computed in FP32."""

        x_float = x.float()
        x_float = x_float - x_float.amax(dim=dim, keepdim=True)
        exp_x = x_float.exp()
        denominator = exp_x.sum(dim=dim, keepdim=True) + 1.0
        return exp_x / denominator

    def reshape_attn(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        if_box: bool,
    ) -> torch.Tensor:
        b = q.shape[0]
        q, pad_right = self._pad_last(q, self.factor)
        k, _ = self._pad_last(k, self.factor)
        v, _ = self._pad_last(v, self.factor)
        hw = q.shape[-1] // self.factor

        shape_ori = (
            "b (head c) (factor hw)"
            if if_box
            else "b (head c) (hw factor)"
        )
        shape_tar = "b head (c factor) hw"

        q = rearrange(
            q,
            f"{shape_ori} -> {shape_tar}",
            factor=self.factor,
            hw=hw,
            head=self.num_heads,
        )
        k = rearrange(
            k,
            f"{shape_ori} -> {shape_tar}",
            factor=self.factor,
            hw=hw,
            head=self.num_heads,
        )
        v = rearrange(
            v,
            f"{shape_ori} -> {shape_tar}",
            factor=self.factor,
            hw=hw,
            head=self.num_heads,
        )

        output_dtype = v.dtype
        q = _normalize_fp32(q, dim=-1)
        k = _normalize_fp32(k, dim=-1)
        v = v.float()

        temperature = _bounded_temperature(self.temperature)
        attn = (q @ k.transpose(-2, -1)) * temperature
        attn = self._softmax_with_sink(attn, dim=-1)
        out = attn @ v
        out = rearrange(
            out,
            f"{shape_tar} -> {shape_ori}",
            factor=self.factor,
            hw=hw,
            b=b,
            head=self.num_heads,
        )
        out = self._unpad_last(out, pad_right)
        return out.to(output_dtype)

    def split_into_patches(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, Tuple[int, int, int, int, int, int, int, int]]:
        b, c, h, w = x.shape
        pad_h = (self.patch_size - h % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - w % self.patch_size) % self.patch_size
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        patches = rearrange(
            x,
            "b c (h p1) (w p2) -> b (h w) c (p1 p2)",
            p1=self.patch_size,
            p2=self.patch_size,
        )
        n_h = (h + pad_h) // self.patch_size
        n_w = (w + pad_w) // self.patch_size
        return patches, (b, c, h, w, pad_h, pad_w, n_h, n_w)

    def merge_patches(
        self,
        patches: torch.Tensor,
        shape_info: Tuple[int, int, int, int, int, int, int, int],
    ) -> torch.Tensor:
        _, _, h, w, pad_h, pad_w, n_h, n_w = shape_info
        x = rearrange(
            patches,
            "b (h w) c (p1 p2) -> b c (h p1) (w p2)",
            h=n_h,
            w=n_w,
            p1=self.patch_size,
            p2=self.patch_size,
        )
        if pad_h or pad_w:
            x = x[:, :, :h, :w]
        return x

    def apply_hog_to_patch(
        self, x_half: torch.Tensor
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Tuple[int, int, int, int, int, int, int, int],
    ]:
        _, c, _, _ = x_half.shape
        input_dtype = x_half.dtype

        # Gradient magnitudes and histogram normalization are sensitive to
        # FP16 overflow/underflow, so this path is accumulated in FP32.
        x_float = x_half.float()
        gx = F.conv2d(
            x_float,
            self.sobel_x[:c].float(),
            padding=1,
            groups=c,
        )
        gy = F.conv2d(
            x_float,
            self.sobel_y[:c].float(),
            padding=1,
            groups=c,
        )
        magnitude = torch.sqrt(gx.square() + gy.square() + _HOG_EPS)

        # The orientation is converted to integer bins immediately. Therefore
        # it is intentionally detached; no useful gradient exists through
        # floor/long/bin assignment, while detaching avoids atan2 singularities.
        with torch.no_grad():
            orientation = torch.atan2(gy.detach(), gx.detach())
            orientation_bin = (
                ((orientation + torch.pi) / (2 * torch.pi) * self.n_bins).long()
                % self.n_bins
            )

        patches_x, shape_info = self.split_into_patches(x_half)
        patches_mag, _ = self.split_into_patches(magnitude)
        patches_ori, _ = self.split_into_patches(orientation_bin)

        b, n_patches, channels, patch_area = patches_x.shape
        sort_values = torch.zeros(
            b,
            n_patches,
            channels,
            patch_area,
            device=x_half.device,
            dtype=torch.float32,
        )
        hog_features = torch.zeros(
            b,
            n_patches,
            self.n_bins,
            device=x_half.device,
            dtype=torch.float32,
        )

        for i in range(self.n_bins):
            bin_mask = (patches_ori == i).to(patches_mag.dtype)
            bin_magnitude = patches_mag * bin_mask
            sort_values = sort_values + bin_magnitude * float(i + 1)
            hog_features[..., i] = bin_magnitude.mean(dim=(-1, -2))

        denominator = hog_features.sum(dim=-1, keepdim=True).clamp_min(_NORM_EPS)
        hog_features = hog_features / denominator
        sort_indices = (
            sort_values.sum(dim=2, keepdim=True)
            .expand_as(patches_x)
            .sort(dim=-1)
            .indices
        )
        patches_x_sorted = torch.gather(patches_x, -1, sort_indices)
        x_processed = self.merge_patches(patches_x_sorted, shape_info)
        return x_processed, sort_indices, hog_features.to(input_dtype), shape_info

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        half_c = c // 2

        x_half = x[:, :half_c]
        x_half_processed, idx_patch, hog_features, shape_info = (
            self.apply_hog_to_patch(x_half)
        )

        n_h, n_w = shape_info[-2:]
        hog_map = rearrange(
            hog_features,
            "b (nh nw) bins -> b bins nh nw",
            nh=n_h,
            nw=n_w,
        ).contiguous()
        hog_map = self.bin_proj(hog_map)
        hog_map = F.interpolate(
            hog_map, size=(h, w), mode="bilinear", align_corners=False
        )
        x = torch.cat((x_half_processed + hog_map, x[:, half_c:]), dim=1)

        q1, k1, q2, k2, v = self.qkv_dwconv(self.qkv(x)).chunk(5, dim=1)

        # Sorting indices are discrete and must not participate in backward.
        # Compute them in FP32 to avoid half-precision Sobel-square overflow.
        with torch.no_grad():
            v_sort = v.detach().float()
            gx = F.conv2d(
                v_sort,
                self.sobel_x[:c].float(),
                padding=1,
                groups=c,
            )
            gy = F.conv2d(
                v_sort,
                self.sobel_y[:c].float(),
                padding=1,
                groups=c,
            )
            magnitude = torch.sqrt(
                gx.square() + gy.square() + _HOG_EPS
            ).view(b, c, -1)
            orientation = torch.atan2(gy, gx).view(b, c, -1)
            orientation_norm = (orientation + torch.pi) / (2 * torch.pi)

            weighted_magnitude = magnitude * orientation_norm
            idx = weighted_magnitude.sum(dim=1).sort(dim=-1).indices
            idx = idx.unsqueeze(1).expand(b, c, -1)

        v = torch.gather(v.view(b, c, -1), dim=2, index=idx)
        q1 = torch.gather(q1.view(b, c, -1), dim=2, index=idx)
        k1 = torch.gather(k1.view(b, c, -1), dim=2, index=idx)
        q2 = torch.gather(q2.view(b, c, -1), dim=2, index=idx)
        k2 = torch.gather(k2.view(b, c, -1), dim=2, index=idx)

        out1 = self.reshape_attn(q1, k1, v, True)
        out2 = self.reshape_attn(q2, k2, v, False)

        out1 = torch.zeros_like(out1).scatter(2, idx, out1).view(b, c, h, w)
        out2 = torch.zeros_like(out2).scatter(2, idx, out2).view(b, c, h, w)

        # The original out1 * out2 is an unbounded quadratic interaction.
        # tanh preserves signed modulation while bounding the multiplier.
        out = self.project_out(out1 * torch.tanh(out2))

        out_replace = out[:, :half_c]
        patches_out, _ = self.split_into_patches(out_replace)
        patches_out = torch.zeros_like(patches_out).scatter(
            -1, idx_patch, patches_out
        )
        out_first = self.merge_patches(patches_out, shape_info)

        # Avoid an in-place slice assignment on an autograd-tracked tensor.
        return torch.cat([out_first, out[:, half_c:]], dim=1)


class TransformerBlock(nn.Module):
    """The HOGTB used by both modality branches."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_expansion_factor: float,
        bias: bool,
        layer_norm_type: str,
    ):
        super().__init__()
        self.attn_g_spatial = Attention_DHOGSA(dim, num_heads, bias)
        self.norm_g = LayerNorm(dim, layer_norm_type)
        self.ffn = FFN_DIFF(dim, ffn_expansion_factor, bias)
        self.norm_ff1 = LayerNorm(dim, layer_norm_type)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn_g_spatial(self.norm_g(x))
        return x + self.ffn(self.norm_ff1(x))


# -----------------------------------------------------------------------------
# Embedding and scale conversion
# -----------------------------------------------------------------------------
class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c: int, embed_dim: int, bias: bool = False):
        super().__init__()
        self.proj = Conv2d(
            in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class Downsample(nn.Module):
    def __init__(self, n_feat: int):
        super().__init__()
        self.body = nn.Sequential(
            Conv2d(
                n_feat,
                n_feat // 2,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat: int):
        super().__init__()
        self.body = nn.Sequential(
            Conv2d(
                n_feat,
                n_feat * 2,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.PixelShuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class FusionDownsample(nn.Module):
    """Downsample the continuous fusion state and change its channels."""

    def __init__(self, in_channels: int, out_channels: int, bias: bool = False):
        super().__init__()
        self.body = nn.Sequential(
            Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=bias,
            ),
            nn.GELU(),
            Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                groups=out_channels,
                bias=bias,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class FusionUpsample(nn.Module):
    """Upsample the continuous fusion state and change its channels."""

    def __init__(self, in_channels: int, out_channels: int, bias: bool = False):
        super().__init__()
        self.project = nn.Sequential(
            Conv2d(in_channels, out_channels, kernel_size=1, bias=bias),
            nn.GELU(),
            Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                groups=out_channels,
                bias=bias,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.project(x)


# -----------------------------------------------------------------------------
# Cross-modal HOG-guided Fusion Transformer Block
# -----------------------------------------------------------------------------
class PolarityInvariantHOG(nn.Module):
    """Differentiable, polarity-invariant gradient descriptor.

    Cross-spectral edges can reverse polarity between visible and infrared
    imagery.  Encoding cos(2*theta) and sin(2*theta) treats theta and theta+pi
    as the same edge orientation, which is more suitable for cross-modal
    matching than directly comparing signed gradients.
    """

    def __init__(self, dim: int, descriptor_channels: int = 16, bias: bool = False):
        super().__init__()
        descriptor_channels = max(8, descriptor_channels)
        self.pre = nn.Sequential(
            Conv2d(dim, descriptor_channels, kernel_size=1, bias=bias),
            nn.GELU(),
            Conv2d(
                descriptor_channels,
                descriptor_channels,
                kernel_size=3,
                padding=1,
                groups=descriptor_channels,
                bias=bias,
            ),
        )
        self.post = nn.Sequential(
            Conv2d(3, descriptor_channels, kernel_size=1, bias=bias),
            nn.GELU(),
            Conv2d(
                descriptor_channels,
                descriptor_channels,
                kernel_size=3,
                padding=1,
                groups=descriptor_channels,
                bias=bias,
            ),
        )

        sobel_x = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32
        ).reshape(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32
        ).reshape(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        input_dtype = x.dtype
        structural = self.pre(x).mean(dim=1, keepdim=True).float()

        gx = F.conv2d(structural, self.sobel_x.float(), padding=1)
        gy = F.conv2d(structural, self.sobel_y.float(), padding=1)
        energy = gx.square() + gy.square()
        magnitude = torch.sqrt(energy + _HOG_EPS)

        local_magnitude = F.avg_pool2d(
            magnitude,
            kernel_size=7,
            stride=1,
            padding=3,
        )
        magnitude_norm = magnitude / local_magnitude.clamp_min(1e-4)
        magnitude_norm = magnitude_norm.clamp(max=20.0)

        # Algebraic double-angle representation avoids the singular gradient
        # of atan2 at gx=gy=0 while preserving polarity invariance.
        orientation_denominator = energy + 1e-4
        cos_2theta = (gx.square() - gy.square()) / orientation_denominator
        sin_2theta = (2.0 * gx * gy) / orientation_denominator

        raw = torch.cat(
            [magnitude_norm, cos_2theta, sin_2theta],
            dim=1,
        ).to(input_dtype)
        descriptor = self.post(raw)
        return descriptor, magnitude_norm.to(input_dtype)


class CrossModalChannelAttention(nn.Module):
    """Efficient cross-attention with channel-wise, rather than HWxHW, affinity."""

    def __init__(self, dim: int, num_heads: int, bias: bool = False):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(
                f"dim must be divisible by num_heads, got dim={dim}, heads={num_heads}."
            )
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.q = Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.q_dw = Conv2d(
            dim, dim, kernel_size=3, padding=1, groups=dim, bias=bias
        )
        self.kv = Conv2d(dim, dim * 2, kernel_size=1, bias=bias)
        self.kv_dw = Conv2d(
            dim * 2,
            dim * 2,
            kernel_size=3,
            padding=1,
            groups=dim * 2,
            bias=bias,
        )
        self.project_out = Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(
        self,
        target: torch.Tensor,
        source: torch.Tensor,
        spatial_gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, c, h, w = target.shape
        q = self.q_dw(self.q(target))
        k, v = self.kv_dw(self.kv(source)).chunk(2, dim=1)
        if spatial_gate is not None:
            v = v * spatial_gate

        q = rearrange(q, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        k = rearrange(k, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        v = rearrange(v, "b (head c) h w -> b head c (h w)", head=self.num_heads)

        output_dtype = v.dtype
        q = _normalize_fp32(q, dim=-1)
        k = _normalize_fp32(k, dim=-1)
        v = v.float()

        temperature = _bounded_temperature(self.temperature)
        attn = (q @ k.transpose(-2, -1)) * temperature
        attn = torch.softmax(attn, dim=-1)
        out = attn @ v
        out = rearrange(
            out,
            "b head c (h w) -> b (head c) h w",
            head=self.num_heads,
            h=h,
            w=w,
        ).to(output_dtype)
        return self.project_out(out)


class FusionTB(nn.Module):
    """HOG-guided complementary interaction and continuous fusion-state update.

    Inputs
    ------
    visible, infrared:
        Modality features of identical shape [B, C, H, W].
    fusion_context:
        Previous fusion state after scale conversion.  It is optional for the
        first encoder stage and mandatory in subsequent stages.

    Outputs
    -------
    visible_out, infrared_out, fusion_out:
        Complemented visible/infrared features and the updated fusion state.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        bias: bool = False,
        layer_norm_type: str = "WithBias",
        context_init: float = 0.05,
        complement_init: float = 0.05,
    ):
        super().__init__()
        desc_dim = max(8, min(32, dim // 4))

        self.vis_norm = LayerNorm(dim, layer_norm_type)
        self.ir_norm = LayerNorm(dim, layer_norm_type)
        self.hog_vis = PolarityInvariantHOG(dim, desc_dim, bias)
        self.hog_ir = PolarityInvariantHOG(dim, desc_dim, bias)

        # [H_v, H_i, |H_v-H_i|, cosine similarity, magnitudes]
        gate_channels = desc_dim * 3 + 3
        hidden_gate = max(16, dim // 4)
        self.gate_predictor = nn.Sequential(
            Conv2d(gate_channels, hidden_gate, kernel_size=1, bias=bias),
            nn.GELU(),
            Conv2d(
                hidden_gate,
                hidden_gate,
                kernel_size=3,
                padding=1,
                groups=hidden_gate,
                bias=bias,
            ),
            nn.GELU(),
            Conv2d(hidden_gate, 4, kernel_size=1, bias=True),
        )

        self.ir_to_vis = CrossModalChannelAttention(dim, num_heads, bias)
        self.vis_to_ir = CrossModalChannelAttention(dim, num_heads, bias)
        self.vis_scale = ElementScale(dim, init_value=complement_init)
        self.ir_scale = ElementScale(dim, init_value=complement_init)

        self.vis_refine = nn.Sequential(
            Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=bias),
            nn.GELU(),
            Conv2d(dim, dim, kernel_size=1, bias=bias),
        )
        self.ir_refine = nn.Sequential(
            Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=bias),
            nn.GELU(),
            Conv2d(dim, dim, kernel_size=1, bias=bias),
        )

        self.fusion_local = nn.Sequential(
            Conv2d(dim * 4, dim * 2, kernel_size=1, bias=bias),
            nn.GELU(),
            Conv2d(
                dim * 2,
                dim * 2,
                kernel_size=3,
                padding=1,
                groups=dim * 2,
                bias=bias,
            ),
            nn.GELU(),
            Conv2d(dim * 2, dim, kernel_size=1, bias=bias),
        )
        self.context_norm = LayerNorm(dim, layer_norm_type)
        self.context_proj = nn.Sequential(
            Conv2d(dim, dim, kernel_size=1, bias=bias),
            nn.GELU(),
            Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=bias),
        )
        self.context_scale = ElementScale(dim, init_value=context_init)
        self.fusion_refine = nn.Sequential(
            Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=bias),
            nn.GELU(),
            Conv2d(dim, dim, kernel_size=1, bias=bias),
        )

    def forward(
        self,
        visible: torch.Tensor,
        infrared: torch.Tensor,
        fusion_context: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if visible.shape != infrared.shape:
            raise ValueError(
                "Visible and infrared features must have identical shapes, "
                f"got {tuple(visible.shape)} and {tuple(infrared.shape)}."
            )

        vis_n = self.vis_norm(visible)
        ir_n = self.ir_norm(infrared)
        hog_v, mag_v = self.hog_vis(vis_n)
        hog_i, mag_i = self.hog_ir(ir_n)

        similarity = F.cosine_similarity(
            hog_v.float(),
            hog_i.float(),
            dim=1,
            eps=_NORM_EPS,
        ).unsqueeze(1)
        similarity = ((similarity.clamp(-1.0, 1.0) + 1.0) * 0.5).to(hog_v.dtype)
        gate_input = torch.cat(
            [hog_v, hog_i, (hog_v - hog_i).abs(), similarity, mag_v, mag_i],
            dim=1,
        )
        gates = torch.sigmoid(self.gate_predictor(gate_input))
        gate_i2v, gate_v2i, select_v, select_i = gates.chunk(4, dim=1)

        delta_v = self.ir_to_vis(vis_n, ir_n, gate_i2v)
        delta_i = self.vis_to_ir(ir_n, vis_n, gate_v2i)
        visible_out = visible + self.vis_scale(delta_v)
        infrared_out = infrared + self.ir_scale(delta_i)
        visible_out = visible_out + self.vis_scale(self.vis_refine(visible_out))
        infrared_out = infrared_out + self.ir_scale(self.ir_refine(infrared_out))

        common = similarity * 0.5 * (visible_out + infrared_out)
        difference = (visible_out - infrared_out).abs()
        selected = select_v * visible_out + select_i * infrared_out
        fusion_local = self.fusion_local(
            torch.cat([visible_out, infrared_out, common, difference + selected], dim=1)
        )

        if fusion_context is not None:
            if fusion_context.shape != fusion_local.shape:
                raise ValueError(
                    "fusion_context must match the current fusion shape after "
                    f"scale conversion, got {tuple(fusion_context.shape)} and "
                    f"{tuple(fusion_local.shape)}."
                )
            fusion_local = fusion_local + self.context_scale(
                self.context_proj(self.context_norm(fusion_context))
            )

        fusion_out = fusion_local + self.fusion_refine(fusion_local)
        return visible_out, infrared_out, fusion_out


# -----------------------------------------------------------------------------
# HOGFusion network
# -----------------------------------------------------------------------------
def _make_hog_stage(
    dim: int,
    depth: int,
    heads: int,
    ffn_expansion_factor: float,
    bias: bool,
    layer_norm_type: str,
) -> nn.Sequential:
    return nn.Sequential(
        *[
            TransformerBlock(
                dim=dim,
                num_heads=heads,
                ffn_expansion_factor=ffn_expansion_factor,
                bias=bias,
                layer_norm_type=layer_norm_type,
            )
            for _ in range(depth)
        ]
    )


class HOGFusionNet(nn.Module):
    """HOGFusion network for the fixed DroneVehicle infrared-visible protocol.

    The dataset interface is fixed to RGB visible input/output, one-channel
    infrared input/output, and one-channel fused intensity output. Only the
    model width/depth parameters remain configurable.
    """

    def __init__(
        self,
        dim: int = 48,
        num_blocks: Sequence[int] = (4, 6, 6, 8),
        num_refinement_blocks: int = 4,
        heads: Sequence[int] = (1, 2, 4, 8),
    ):
        super().__init__()
        if len(num_blocks) != 4 or len(heads) != 4:
            raise ValueError("num_blocks and heads must each contain four values.")
        if dim % 2 != 0:
            raise ValueError("Base dimension must be even.")

        # Fixed by the DroneVehicle data protocol.
        vis_in_channels = 3
        ir_in_channels = 1
        vis_out_channels = 3
        ir_out_channels = 1
        fusion_out_channels = 1
        ffn_expansion_factor = 2.66
        bias = False
        layer_norm_type = "WithBias"

        self.vis_in_channels = vis_in_channels
        self.ir_in_channels = ir_in_channels

        dims = [dim, dim * 2, dim * 4, dim * 8]
        dec1_dim = dim * 2

        self.vis_patch_embed = OverlapPatchEmbed(vis_in_channels, dim, bias)
        self.ir_patch_embed = OverlapPatchEmbed(ir_in_channels, dim, bias)

        def build_pair(stage_dim: int, depth: int, stage_heads: int):
            return (
                _make_hog_stage(
                    stage_dim,
                    depth,
                    stage_heads,
                    ffn_expansion_factor,
                    bias,
                    layer_norm_type,
                ),
                _make_hog_stage(
                    stage_dim,
                    depth,
                    stage_heads,
                    ffn_expansion_factor,
                    bias,
                    layer_norm_type,
                ),
            )

        self.vis_encoder_level1, self.ir_encoder_level1 = build_pair(
            dims[0], num_blocks[0], heads[0]
        )
        self.vis_encoder_level2, self.ir_encoder_level2 = build_pair(
            dims[1], num_blocks[1], heads[1]
        )
        self.vis_encoder_level3, self.ir_encoder_level3 = build_pair(
            dims[2], num_blocks[2], heads[2]
        )
        self.vis_latent, self.ir_latent = build_pair(
            dims[3], num_blocks[3], heads[3]
        )
        self.vis_decoder_level3, self.ir_decoder_level3 = build_pair(
            dims[2], num_blocks[2], heads[2]
        )
        self.vis_decoder_level2, self.ir_decoder_level2 = build_pair(
            dims[1], num_blocks[1], heads[1]
        )
        self.vis_decoder_level1, self.ir_decoder_level1 = build_pair(
            dec1_dim, num_blocks[0], heads[0]
        )
        self.vis_refinement, self.ir_refinement = build_pair(
            dec1_dim, num_refinement_blocks, heads[0]
        )

        # Modality scale conversion.
        self.vis_down1_2 = Downsample(dims[0])
        self.vis_down2_3 = Downsample(dims[1])
        self.vis_down3_4 = Downsample(dims[2])
        self.ir_down1_2 = Downsample(dims[0])
        self.ir_down2_3 = Downsample(dims[1])
        self.ir_down3_4 = Downsample(dims[2])

        self.vis_up4_3 = Upsample(dims[3])
        self.vis_up3_2 = Upsample(dims[2])
        self.vis_up2_1 = Upsample(dims[1])
        self.ir_up4_3 = Upsample(dims[3])
        self.ir_up3_2 = Upsample(dims[2])
        self.ir_up2_1 = Upsample(dims[1])

        self.vis_reduce_level3 = Conv2d(dims[3], dims[2], kernel_size=1, bias=bias)
        self.vis_reduce_level2 = Conv2d(dims[2], dims[1], kernel_size=1, bias=bias)
        self.ir_reduce_level3 = Conv2d(dims[3], dims[2], kernel_size=1, bias=bias)
        self.ir_reduce_level2 = Conv2d(dims[2], dims[1], kernel_size=1, bias=bias)

        # Seven FusionTBs: three encoder, one latent, three decoder.
        self.fusion_enc1 = FusionTB(dims[0], heads[0], bias, layer_norm_type)
        self.fusion_enc2 = FusionTB(dims[1], heads[1], bias, layer_norm_type)
        self.fusion_enc3 = FusionTB(dims[2], heads[2], bias, layer_norm_type)
        self.fusion_latent = FusionTB(dims[3], heads[3], bias, layer_norm_type)
        self.fusion_dec3 = FusionTB(dims[2], heads[2], bias, layer_norm_type)
        self.fusion_dec2 = FusionTB(dims[1], heads[1], bias, layer_norm_type)
        self.fusion_dec1 = FusionTB(dec1_dim, heads[0], bias, layer_norm_type)

        # Continuous fusion-state scale conversion; there are no blue U-Net skips.
        self.fusion_down1_2 = FusionDownsample(dims[0], dims[1], bias)
        self.fusion_down2_3 = FusionDownsample(dims[1], dims[2], bias)
        self.fusion_down3_4 = FusionDownsample(dims[2], dims[3], bias)
        self.fusion_up4_3 = FusionUpsample(dims[3], dims[2], bias)
        self.fusion_up3_2 = FusionUpsample(dims[2], dims[1], bias)
        self.fusion_up2_1 = FusionUpsample(dims[1], dec1_dim, bias)

        self.vis_output = Conv2d(
            dec1_dim, vis_out_channels, kernel_size=3, padding=1, bias=bias
        )
        self.ir_output = Conv2d(
            dec1_dim, ir_out_channels, kernel_size=3, padding=1, bias=bias
        )
        self.fusion_output = Conv2d(
            dec1_dim, fusion_out_channels, kernel_size=3, padding=1, bias=bias
        )

    @staticmethod
    def _pad_pair(
        visible: torch.Tensor,
        infrared: torch.Tensor,
        multiple: int = 8,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
        if visible.ndim != 4 or infrared.ndim != 4:
            raise ValueError("Inputs must be BCHW tensors.")
        if visible.shape[0] != infrared.shape[0] or visible.shape[-2:] != infrared.shape[-2:]:
            raise ValueError(
                "Visible and infrared inputs must share batch and spatial dimensions, "
                f"got {tuple(visible.shape)} and {tuple(infrared.shape)}."
            )
        h, w = visible.shape[-2:]
        pad_h = (multiple - h % multiple) % multiple
        pad_w = (multiple - w % multiple) % multiple
        if pad_h or pad_w:
            mode = "reflect" if h > 1 and w > 1 else "replicate"
            visible = F.pad(visible, (0, pad_w, 0, pad_h), mode=mode)
            infrared = F.pad(infrared, (0, pad_w, 0, pad_h), mode=mode)
        return visible, infrared, (h, w)

    @staticmethod
    def _crop(x: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        h, w = size
        return x[..., :h, :w]

    def forward(
        self,
        visible: torch.Tensor,
        infrared: torch.Tensor,
        return_restoration: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if visible.shape[1] != self.vis_in_channels:
            raise ValueError(
                f"Expected visible input with {self.vis_in_channels} channels, "
                f"got {visible.shape[1]}."
            )
        if infrared.shape[1] != self.ir_in_channels:
            raise ValueError(
                f"Expected infrared input with {self.ir_in_channels} channels, "
                f"got {infrared.shape[1]}."
            )

        visible, infrared, original_size = self._pad_pair(visible, infrared)

        # ----------------------------- Encoder level 1
        vis_embed = self.vis_patch_embed(visible)
        ir_embed = self.ir_patch_embed(infrared)
        vis_e1 = self.vis_encoder_level1(vis_embed)
        ir_e1 = self.ir_encoder_level1(ir_embed)

        # The first FusionTB also requires a valid fusion state.  Using the
        # mean of the modality-aligned patch embeddings introduces no extra
        # parameters and keeps every context branch trainable under DDP.
        fusion_init = 0.5 * (vis_embed + ir_embed)
        vis_e1, ir_e1, fus_e1 = self.fusion_enc1(vis_e1, ir_e1, fusion_init)

        # ----------------------------- Encoder level 2
        vis_e2 = self.vis_encoder_level2(self.vis_down1_2(vis_e1))
        ir_e2 = self.ir_encoder_level2(self.ir_down1_2(ir_e1))
        vis_e2, ir_e2, fus_e2 = self.fusion_enc2(
            vis_e2, ir_e2, self.fusion_down1_2(fus_e1)
        )

        # ----------------------------- Encoder level 3
        vis_e3 = self.vis_encoder_level3(self.vis_down2_3(vis_e2))
        ir_e3 = self.ir_encoder_level3(self.ir_down2_3(ir_e2))
        vis_e3, ir_e3, fus_e3 = self.fusion_enc3(
            vis_e3, ir_e3, self.fusion_down2_3(fus_e2)
        )

        # ----------------------------- Latent level 4
        vis_l4 = self.vis_latent(self.vis_down3_4(vis_e3))
        ir_l4 = self.ir_latent(self.ir_down3_4(ir_e3))
        vis_l4, ir_l4, fus_l4 = self.fusion_latent(
            vis_l4, ir_l4, self.fusion_down3_4(fus_e3)
        )

        # ----------------------------- Decoder level 3
        vis_d3 = self.vis_reduce_level3(
            torch.cat([self.vis_up4_3(vis_l4), vis_e3], dim=1)
        )
        ir_d3 = self.ir_reduce_level3(
            torch.cat([self.ir_up4_3(ir_l4), ir_e3], dim=1)
        )
        vis_d3 = self.vis_decoder_level3(vis_d3)
        ir_d3 = self.ir_decoder_level3(ir_d3)
        vis_d3, ir_d3, fus_d3 = self.fusion_dec3(
            vis_d3, ir_d3, self.fusion_up4_3(fus_l4)
        )

        # ----------------------------- Decoder level 2
        vis_d2 = self.vis_reduce_level2(
            torch.cat([self.vis_up3_2(vis_d3), vis_e2], dim=1)
        )
        ir_d2 = self.ir_reduce_level2(
            torch.cat([self.ir_up3_2(ir_d3), ir_e2], dim=1)
        )
        vis_d2 = self.vis_decoder_level2(vis_d2)
        ir_d2 = self.ir_decoder_level2(ir_d2)
        vis_d2, ir_d2, fus_d2 = self.fusion_dec2(
            vis_d2, ir_d2, self.fusion_up3_2(fus_d3)
        )

        # ----------------------------- Decoder level 1 + refinement
        vis_d1 = torch.cat([self.vis_up2_1(vis_d2), vis_e1], dim=1)
        ir_d1 = torch.cat([self.ir_up2_1(ir_d2), ir_e1], dim=1)
        vis_d1 = self.vis_refinement(self.vis_decoder_level1(vis_d1))
        ir_d1 = self.ir_refinement(self.ir_decoder_level1(ir_d1))
        vis_d1, ir_d1, fus_d1 = self.fusion_dec1(
            vis_d1, ir_d1, self.fusion_up2_1(fus_d2)
        )

        fused = self._crop(self.fusion_output(fus_d1), original_size)

        # Keep the original evaluation interface by default, while allowing
        # test.py to explicitly request both restoration results.
        if not self.training and not return_restoration:
            return fused

        restored_vis = self._crop(self.vis_output(vis_d1), original_size)
        restored_ir = self._crop(self.ir_output(ir_d1), original_size)
        return fused, restored_vis, restored_ir


# Backward-compatible class name for scripts that imported the uploaded name.
HOGFusion = HOGFusionNet


if __name__ == "__main__":
    torch.manual_seed(0)
    torch.set_num_threads(1)

    model = HOGFusionNet(
        dim=8,
        num_blocks=(1, 1, 1, 1),
        num_refinement_blocks=1,
        heads=(1, 1, 2, 4),
    )

    visible = torch.randn(1, 3, 17, 25)
    infrared = torch.randn(1, 1, 17, 25)

    model.train()
    fused_out, vis_out, ir_out = model(visible, infrared)
    loss = fused_out.abs().mean() + vis_out.abs().mean() + ir_out.abs().mean()
    loss.backward()

    tensors = {
        "train fused": fused_out,
        "train restored visible": vis_out,
        "train restored infrared": ir_out,
        "loss": loss,
    }
    for name, tensor in tensors.items():
        print(name, tuple(tensor.shape), "finite=", bool(torch.isfinite(tensor).all()))

    gradients_finite = all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
    print("gradients finite=", bool(gradients_finite))

    model.eval()
    with torch.no_grad():
        fused_eval = model(visible, infrared)
    print(
        "eval fused",
        tuple(fused_eval.shape),
        "finite=",
        bool(torch.isfinite(fused_eval).all()),
    )
