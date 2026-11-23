"""DS-CNN, the convolutional baseline (Zhang et al., "Hello Edge", 2017, the
'S' size: 64 channels, 4 depthwise-separable blocks).

One change from the paper: my input is 49 x 40 log-mel instead of 49 x 10
MFCC, so the first conv sees four times more columns. I kept the stride
(2, 2), which gives a 25 x 20 x 64 feature map, and ~10.6 M MACs instead of
the paper's ~5.4 M. Same front end for every model in the comparison, so the
comparison stays fair; the absolute MAC figure is just not the paper's.

Two versions:
  * DSCNN: float, conv + BatchNorm + ReLU, for normal training.
  * QuantDSCNN: built from a trained DSCNN. BatchNorm is folded into the conv
    weights and bias (that is what the MCU will run), weights are fake-quantized
    per output channel and every activation per tensor.
"""

from __future__ import annotations

import copy

import torch
from torch import nn
from torch.nn import functional as F

from ..quant import ActQuant, fake_quant, per_channel_scale

N_CLASSES = 12
IN_FRAMES = 49
IN_MELS = 40


class ConvBNReLU(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel, stride=1, padding=0, groups: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)))

    def folded(self) -> nn.Conv2d:
        """Conv with the BatchNorm (eval statistics) folded in:
        w' = w * gamma / sqrt(var + eps),  b' = beta - mean * gamma / sqrt(var + eps)."""
        conv, bn = self.conv, self.bn
        factor = bn.weight.detach() / torch.sqrt(bn.running_var + bn.eps)
        out = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, stride=conv.stride,
                        padding=conv.padding, groups=conv.groups, bias=True)
        with torch.no_grad():
            out.weight.copy_(conv.weight * factor.reshape(-1, 1, 1, 1))
            out.bias.copy_(bn.bias - bn.running_mean * factor)
        return out


class DSCNN(nn.Module):
    def __init__(self, n_classes: int = N_CLASSES, channels: int = 64, n_blocks: int = 4) -> None:
        super().__init__()
        # 49 x 40 input -> (49 + 2*5 - 10) // 2 + 1 = 25 rows, (40 + 2*1 - 4) // 2 + 1 = 20 columns
        layers = [ConvBNReLU(1, channels, (10, 4), stride=(2, 2), padding=(5, 1))]
        for _ in range(n_blocks):
            layers.append(ConvBNReLU(channels, channels, 3, padding=1, groups=channels))  # depthwise
            layers.append(ConvBNReLU(channels, channels, 1))  # pointwise
        self.features = nn.Sequential(*layers)
        self.fc = nn.Linear(channels, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, frames, mels) normalised log-mel -> logits (batch, classes)."""
        h = self.features(x.unsqueeze(1))
        return self.fc(h.mean(dim=(2, 3)))


class QuantDSCNN(nn.Module):
    """Folded, fake-quantized DS-CNN. Quantization points: the input, the
    output of every conv+ReLU, the pooled vector. Logits stay as the int32
    accumulator plus bias (argmax doesn't need them requantized)."""

    def __init__(self, trained: DSCNN) -> None:
        super().__init__()
        trained = copy.deepcopy(trained).eval()
        self.convs = nn.ModuleList(block.folded() for block in trained.features)
        self.fc = copy.deepcopy(trained.fc)
        self.in_q = ActQuant()
        self.act_q = nn.ModuleList(ActQuant() for _ in self.convs)
        self.pool_q = ActQuant()

    def set_observing(self, flag: bool) -> None:
        for m in self.modules():
            if isinstance(m, ActQuant):
                m.observing = flag

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_q(x.unsqueeze(1))
        for conv, aq in zip(self.convs, self.act_q):
            w = fake_quant(conv.weight, per_channel_scale(conv.weight))
            h = aq(F.relu(F.conv2d(h, w, conv.bias, conv.stride, conv.padding, 1, conv.groups)))
        pooled = self.pool_q(h.mean(dim=(2, 3)))
        w_fc = fake_quant(self.fc.weight, per_channel_scale(self.fc.weight))
        return F.linear(pooled, w_fc, self.fc.bias)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_macs(model: nn.Module, frames: int = IN_FRAMES, mels: int = IN_MELS) -> int:
    """Multiply-accumulates of one inference for conv and linear layers
    (pooling, BatchNorm and ReLU are not counted)."""
    total = 0

    def conv_hook(m: nn.Conv2d, _inp, out):
        nonlocal total
        kh, kw = m.kernel_size
        total += out.numel() * (m.in_channels // m.groups) * kh * kw

    def linear_hook(m: nn.Linear, _inp, out):
        nonlocal total
        total += out.numel() * m.in_features

    hooks = []
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, frames, mels))
    model.train(was_training)
    for h in hooks:
        h.remove()
    return total
