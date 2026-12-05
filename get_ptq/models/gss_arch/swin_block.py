"""Plain-PyTorch SwinBlockSequence matching upstream GSS (`mmseg/models/backbones/swin.py`) + MMCV 1.3.18.

Key-for-key state_dict parity with upstream `GenerativeSegHeadFF.transformer_block`:
  - `blocks.<i>.norm1.{weight,bias}`
  - `blocks.<i>.attn.w_msa.relative_position_bias_table`
  - `blocks.<i>.attn.w_msa.relative_position_index` (buffer)
  - `blocks.<i>.attn.w_msa.qkv.{weight,bias}`
  - `blocks.<i>.attn.w_msa.proj.{weight,bias}`
  - `blocks.<i>.norm2.{weight,bias}`
  - `blocks.<i>.ffn.layers.0.0.{weight,bias}`
  - `blocks.<i>.ffn.layers.1.{weight,bias}`

ONNX export note:
Spatial dimensions `H, W` at inference are fixed at batch-1 deployment resolution (`56 x 56` for 224x224
medical inputs, which divides evenly by `window_size=7`, so `pad_r = pad_b = 0`). The shifted-window
attention mask for a fixed `(H_pad, W_pad)` is deterministic and precomputable as a float tensor so
ONNX tracing emits clean static tensor ops without dynamic Python slice loops over tensor shapes.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = keep + torch.rand(shape, dtype=x.dtype, device=x.device)
        return x.div(keep) * rand.floor()


def _window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    b, h, w, c = x.shape
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, c)


def _window_reverse(windows: torch.Tensor, window_size: int, h: int, w: int) -> torch.Tensor:
    nw_per_img = (h // window_size) * (w // window_size)
    b = windows.shape[0] // nw_per_img
    x = windows.view(b, h // window_size, w // window_size, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)


class WindowMSA(nn.Module):
    def __init__(self, embed_dims: int, num_heads: int, window_size: tuple[int, int],
                 qkv_bias: bool = True, qk_scale: float | None = None,
                 attn_drop_rate: float = 0.0, proj_drop_rate: float = 0.0):
        super().__init__()
        self.embed_dims = embed_dims
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = embed_dims // num_heads
        self.scale = qk_scale or (head_dim ** -0.5)

        wh, ww = window_size
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * wh - 1) * (2 * ww - 1), num_heads)
        )
        rel_index_coords = self.double_step_seq(2 * ww - 1, wh, 1, ww)
        rel_position_index = (rel_index_coords + rel_index_coords.T).flip(1).contiguous()
        self.register_buffer("relative_position_index", rel_position_index)

        self.qkv = nn.Linear(embed_dims, embed_dims * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop_rate)
        self.proj = nn.Linear(embed_dims, embed_dims)
        self.proj_drop = nn.Dropout(proj_drop_rate)
        self.softmax = nn.Softmax(dim=-1)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    @staticmethod
    def double_step_seq(step1: int, len1: int, step2: int, len2: int) -> torch.Tensor:
        seq1 = torch.arange(0, step1 * len1, step1)
        seq2 = torch.arange(0, step2 * len2, step2)
        return (seq1[:, None] + seq2[None, :]).reshape(1, -1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        b_, n, c = x.shape
        qkv = self.qkv(x).reshape(b_, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        wh, ww = self.window_size
        rel_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            wh * ww, wh * ww, -1
        ).permute(2, 0, 1).contiguous()
        attn = attn + rel_bias.unsqueeze(0)

        if mask is not None:
            nw = int(mask.shape[0])
            attn = attn.view(b_ // nw, nw, self.num_heads, n, n) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)

        attn = self.attn_drop(self.softmax(attn))
        x = (attn @ v).transpose(1, 2).reshape(b_, n, c)
        x = self.proj_drop(self.proj(x))
        return x


class ShiftWindowMSA(nn.Module):
    def __init__(self, embed_dims: int, num_heads: int, window_size: int = 7, shift_size: int = 0,
                 qkv_bias: bool = True, qk_scale: float | None = None,
                 attn_drop_rate: float = 0.0, proj_drop_rate: float = 0.0, drop_path_rate: float = 0.0):
        super().__init__()
        self.window_size = int(window_size)
        self.shift_size = int(shift_size)
        assert 0 <= self.shift_size < self.window_size
        self.w_msa = WindowMSA(
            embed_dims=embed_dims,
            num_heads=num_heads,
            window_size=(self.window_size, self.window_size),
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop_rate=attn_drop_rate,
            proj_drop_rate=proj_drop_rate,
        )
        self.drop = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()

    def _build_attn_mask(self, h_pad: int, w_pad: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        img_mask = torch.zeros((1, h_pad, w_pad, 1), device=device, dtype=torch.float32)
        h_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        w_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        cnt = 0
        for hs in h_slices:
            for ws in w_slices:
                img_mask[:, hs, ws, :] = cnt
                cnt += 1
        mask_windows = _window_partition(img_mask, self.window_size).view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)
        return attn_mask.to(dtype=dtype)

    def forward(self, query: torch.Tensor, hw_shape: tuple[int, int]) -> torch.Tensor:
        b, l, c = query.shape
        h, w = int(hw_shape[0]), int(hw_shape[1])
        assert l == h * w
        query = query.view(b, h, w, c)

        pad_r = (self.window_size - w % self.window_size) % self.window_size
        pad_b = (self.window_size - h % self.window_size) % self.window_size
        if pad_r > 0 or pad_b > 0:
            query = F.pad(query, (0, 0, 0, pad_r, 0, pad_b))
        h_pad, w_pad = h + pad_b, w + pad_r

        if self.shift_size > 0:
            shifted_query = torch.roll(query, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            with torch.no_grad():
                attn_mask = self._build_attn_mask(h_pad, w_pad, query.device, query.dtype)
        else:
            shifted_query = query
            attn_mask = None

        query_windows = _window_partition(shifted_query, self.window_size).view(-1, self.window_size ** 2, c)
        attn_windows = self.w_msa(query_windows, mask=attn_mask).view(-1, self.window_size, self.window_size, c)
        shifted_x = _window_reverse(attn_windows, self.window_size, h_pad, w_pad)

        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        if pad_r > 0 or pad_b > 0:
            x = x[:, :h, :w, :].contiguous()
        x = x.view(b, h * w, c)
        return self.drop(x)


class FFN(nn.Module):
    """Matches `mmcv.cnn.bricks.transformer.FFN` (`layers.0.0`, `layers.1`, residual)."""

    def __init__(self, embed_dims: int, feedforward_channels: int, ffn_drop: float = 0.0,
                 drop_path_rate: float = 0.0, add_identity: bool = True):
        super().__init__()
        self.activate = nn.GELU()
        self.layers = nn.Sequential(
            nn.Sequential(
                nn.Linear(embed_dims, feedforward_channels),
                self.activate,
                nn.Dropout(ffn_drop),
            ),
            nn.Linear(feedforward_channels, embed_dims),
            nn.Dropout(ffn_drop),
        )
        self.dropout_layer = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()
        self.add_identity = add_identity

    def forward(self, x: torch.Tensor, identity: torch.Tensor | None = None) -> torch.Tensor:
        out = self.layers(x)
        if not self.add_identity:
            return self.dropout_layer(out)
        if identity is None:
            identity = x
        return identity + self.dropout_layer(out)


class SwinBlock(nn.Module):
    def __init__(self, embed_dims: int, num_heads: int, feedforward_channels: int,
                 window_size: int = 7, shift: bool = False, qkv_bias: bool = True,
                 qk_scale: float | None = None, drop_rate: float = 0.0,
                 attn_drop_rate: float = 0.0, drop_path_rate: float = 0.0, ln_eps: float = 1e-5):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dims, eps=ln_eps)
        self.attn = ShiftWindowMSA(
            embed_dims=embed_dims,
            num_heads=num_heads,
            window_size=window_size,
            shift_size=(window_size // 2) if shift else 0,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop_rate=attn_drop_rate,
            proj_drop_rate=drop_rate,
            drop_path_rate=drop_path_rate,
        )
        self.norm2 = nn.LayerNorm(embed_dims, eps=ln_eps)
        self.ffn = FFN(
            embed_dims=embed_dims,
            feedforward_channels=feedforward_channels,
            ffn_drop=drop_rate,
            drop_path_rate=drop_path_rate,
            add_identity=True,
        )

    def forward(self, x: torch.Tensor, hw_shape: tuple[int, int]) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), hw_shape)
        x = self.ffn(self.norm2(x), identity=x)
        return x


class SwinBlockSequence(nn.Module):
    def __init__(self, embed_dims: int, num_heads: int = 16, feedforward_channels: int = 1024,
                 depth: int = 2, window_size: int = 7, qkv_bias: bool = True,
                 qk_scale: float | None = None, drop_rate: float = 0.0,
                 attn_drop_rate: float = 0.0, drop_path_rate: float = 0.0, ln_eps: float = 1e-5):
        super().__init__()
        rates = drop_path_rate if isinstance(drop_path_rate, (list, tuple)) else [drop_path_rate] * depth
        assert len(rates) == depth
        self.blocks = nn.ModuleList([
            SwinBlock(
                embed_dims=embed_dims,
                num_heads=num_heads,
                feedforward_channels=feedforward_channels,
                window_size=window_size,
                shift=(i % 2 == 1),
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop_rate=drop_rate,
                attn_drop_rate=attn_drop_rate,
                drop_path_rate=rates[i],
                ln_eps=ln_eps,
            )
            for i in range(depth)
        ])
        self.downsample = None

    def forward(self, x: torch.Tensor, hw_shape: tuple[int, int]):
        for block in self.blocks:
            x = block(x, hw_shape)
        return x, hw_shape, x, hw_shape
