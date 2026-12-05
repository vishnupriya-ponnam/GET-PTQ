"""Plain-PyTorch ResNetV1c backbone matching upstream GSS / MMSegmentation v0.26.0.

Verified against `GSS/mmseg/models/backbones/resnet.py` and `res_layer.py`:
- `deep_stem=True`, `avg_down=False`, `style='pytorch'`
- `strides=(1, 2, 1, 1)`, `dilations=(1, 1, 2, 4)`, `contract_dilation=True`
- Exact `state_dict` keys match OpenMMLab `resnet50_v1c` / `resnet101_v1c` checkpoints:
    `stem.0` (conv), `stem.1` (bn), `stem.2` (relu), `stem.3`, `stem.4`, `stem.5`, `stem.6`, `stem.7`, `stem.8`
    `maxpool`
    `layer1..4.<idx>.conv1..3`, `bn1..3`, `downsample.0`, `downsample.1`
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _bn(channels: int, eps: float = 1e-5, momentum: float = 0.1) -> nn.BatchNorm2d:
    return nn.BatchNorm2d(channels, eps=eps, momentum=momentum)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes: int, planes: int, stride: int = 1, dilation: int = 1,
                 downsample: nn.Module | None = None, bn_eps: float = 1e-5, bn_momentum: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, stride=1, bias=False)
        self.bn1 = _bn(planes, bn_eps, bn_momentum)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=dilation, dilation=dilation, bias=False)
        self.bn2 = _bn(planes, bn_eps, bn_momentum)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = _bn(planes * self.expansion, bn_eps, bn_momentum)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.dilation = dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = out + identity
        return self.relu(out)


class ResNetV1c(nn.Module):
    ARCH_SETTINGS = {
        50: (3, 4, 6, 3),
        101: (3, 4, 23, 3),
        152: (3, 8, 36, 3),
    }

    def __init__(self, depth: int = 50, in_channels: int = 3, stem_channels: int = 64,
                 base_channels: int = 64, strides: tuple[int, ...] = (1, 2, 1, 1),
                 dilations: tuple[int, ...] = (1, 1, 2, 4), out_indices: tuple[int, ...] = (0, 1, 2, 3),
                 contract_dilation: bool = True, bn_eps: float = 1e-5, bn_momentum: float = 0.1,
                 norm_eval: bool = False, frozen_stages: int = -1, zero_init_residual: bool = True):
        super().__init__()
        if depth not in self.ARCH_SETTINGS:
            raise ValueError(f"unsupported ResNetV1c depth {depth}; choose from {sorted(self.ARCH_SETTINGS)}")
        stage_blocks = self.ARCH_SETTINGS[depth]
        assert len(strides) == len(dilations) == len(stage_blocks) == 4
        self.depth = depth
        self.out_indices = tuple(out_indices)
        self.contract_dilation = bool(contract_dilation)
        self.norm_eval = bool(norm_eval)
        self.frozen_stages = int(frozen_stages)
        self.zero_init_residual = bool(zero_init_residual)

        half = stem_channels // 2
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, half, kernel_size=3, stride=2, padding=1, bias=False),
            _bn(half, bn_eps, bn_momentum),
            nn.ReLU(inplace=True),
            nn.Conv2d(half, half, kernel_size=3, stride=1, padding=1, bias=False),
            _bn(half, bn_eps, bn_momentum),
            nn.ReLU(inplace=True),
            nn.Conv2d(half, stem_channels, kernel_size=3, stride=1, padding=1, bias=False),
            _bn(stem_channels, bn_eps, bn_momentum),
            nn.ReLU(inplace=True),
        )
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        inplanes = stem_channels
        self.res_layers = []
        for i, num_blocks in enumerate(stage_blocks):
            planes = base_channels * (2 ** i)
            stride = strides[i]
            dilation = dilations[i]
            layer = self._make_layer(inplanes, planes, num_blocks, stride=stride, dilation=dilation,
                                     contract_dilation=self.contract_dilation,
                                     bn_eps=bn_eps, bn_momentum=bn_momentum)
            inplanes = planes * Bottleneck.expansion
            name = f"layer{i + 1}"
            self.add_module(name, layer)
            self.res_layers.append(name)

        self.init_weights()
        self._freeze_stages()

    @staticmethod
    def _make_layer(inplanes: int, planes: int, num_blocks: int, stride: int, dilation: int,
                    contract_dilation: bool, bn_eps: float, bn_momentum: float) -> nn.Sequential:
        outplanes = planes * Bottleneck.expansion
        downsample = None
        if stride != 1 or inplanes != outplanes:
            downsample = nn.Sequential(
                nn.Conv2d(inplanes, outplanes, kernel_size=1, stride=stride, bias=False),
                _bn(outplanes, bn_eps, bn_momentum),
            )
        first_dilation = dilation // 2 if (dilation > 1 and contract_dilation) else dilation
        layers = [Bottleneck(inplanes, planes, stride=stride, dilation=first_dilation,
                             downsample=downsample, bn_eps=bn_eps, bn_momentum=bn_momentum)]
        for _ in range(1, num_blocks):
            layers.append(Bottleneck(outplanes, planes, stride=1, dilation=dilation,
                                     downsample=None, bn_eps=bn_eps, bn_momentum=bn_momentum))
        return nn.Sequential(*layers)

    def init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
        if self.zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0.0)

    def load_pretrained(self, path: str, strict_backbone: bool = True) -> dict:
        """Load an OpenMMLab `resnet50_v1c` / `resnet101_v1c` checkpoint (drops `fc.*`)."""
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        sd = ckpt.get("state_dict", ckpt)
        cleaned = {}
        dropped = []
        for k, v in sd.items():
            if k.startswith("backbone."):
                k = k[len("backbone."):]
            if k.startswith("fc."):
                dropped.append(k)
                continue
            cleaned[k] = v
        incompatible = self.load_state_dict(cleaned, strict=strict_backbone)
        return {"dropped": dropped, "missing": list(incompatible.missing_keys),
                "unexpected": list(incompatible.unexpected_keys)}

    def _freeze_stages(self) -> None:
        if self.frozen_stages >= 0:
            self.stem.eval()
            for p in self.stem.parameters():
                p.requires_grad_(False)
        for i in range(1, self.frozen_stages + 1):
            m = getattr(self, f"layer{i}")
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        self._freeze_stages()
        if mode and self.norm_eval:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x = self.maxpool(self.stem(x))
        outs = []
        for i, name in enumerate(self.res_layers):
            x = getattr(self, name)(x)
            if i in self.out_indices:
                outs.append(x)
        return tuple(outs)


class NormalizedBackbone(nn.Module):
    """Wraps ResNetV1c with folded ImageNet normalization from canonical `[-1, 1]` RGB input.

    Canonical `get_ptq` input `x` is float32 RGB in `[-1, 1]`.
    Upstream GSS expects RGB normalized by ImageNet mean/std in `[0, 1]` (equivalently 0..255 with
    `[123.675, 116.28, 103.53]` / `[58.395, 57.12, 57.375]`):
        x_01   = (x + 1) * 0.5
        x_norm = (x_01 - mean) / std
    Folding this inside Stage 1 lets `experiments.py` feed the identical `[-1, 1]` image tensor to
    GET, GMS, and GSS without a model-specific data loader.
    """

    def __init__(self, backbone: ResNetV1c,
                 mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
                 std: tuple[float, float, float] = (0.229, 0.224, 0.225)):
        super().__init__()
        self.backbone = backbone
        m = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        s = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("mean", m, persistent=False)
        self.register_buffer("std", s, persistent=False)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (((x + 1.0) * 0.5) - self.mean) / self.std

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.backbone(self.normalize(x))
