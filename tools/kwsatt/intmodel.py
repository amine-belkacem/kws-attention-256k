"""Integer model: the exact arithmetic the C runtime performs, in NumPy.

This file is the specification of the runtime. The C code must give the same
int32 logits bit for bit, and the tests check exactly that.

From fake-quant to integers
---------------------------
QuantDSCNN (quant.py) works in float with quantize/dequantize steps. Here every
tensor is an int8 code q with a real value q * s. For a conv layer with input
scale s_in, per-channel weight scales s_w[c] and output scale s_out:

    acc[c]  = sum(q_in * q_w[c]) + q_b[c]          int32
    q_b[c]  = round(b[c] / (s_in * s_w[c]))         bias folded into the int32 accumulator
    q_out   = clamp(requant(acc, M[c]), 0, 127)     M[c] = s_in * s_w[c] / s_out

requant(acc, M) is a fixed-point multiply: M is stored as an int32 m and a shift
s with M ~= m / 2**s, and

    requant(acc, m, s) = floor((acc * m + 2**(s-1)) / 2**s)

computed in int64 (|acc * m| < 2**62). That is round-half-up, which differs from
the half-to-even rounding of the fake-quant model on exact ties; the agreement
between the two is measured, not assumed.

The global average pool sums int8 codes over H*W in int32 and requantizes with
M = s_h / (H*W * s_pool). The final linear layer keeps per-channel weight
scales, so raw accumulators of different classes are not comparable; it
requantizes each class to a common fixed-point scale (2**16 per logit unit)
and returns int32 logits whose argmax is the prediction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

QMAX = 127
INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1
LOGIT_FRAC_BITS = 16  # int32 logits are real logits * 2**16


def quantize_multiplier(real: float) -> tuple[int, int]:
    """(m, s) with m in [2**30, 2**31) and real ~= m / 2**s.

    The mantissa always has 31 significant bits, whatever the magnitude of
    `real`, so the relative error is below 2**-31.
    """
    if not (real > 0.0 and math.isfinite(real)):
        raise ValueError(f"multiplier must be positive and finite, got {real}")
    mant, exp = math.frexp(real)  # real = mant * 2**exp, mant in [0.5, 1)
    m = round(mant * 2**31)
    shift = 31 - exp
    if m == 2**31:  # mant rounded up to 1.0
        m //= 2
        shift -= 1
    if not 1 <= shift <= 62:
        raise ValueError(f"multiplier {real} needs a shift of {shift}, outside [1, 62]")
    return m, shift


def requant(acc: np.ndarray, m: np.ndarray | int, s: np.ndarray | int,
            lo: int, hi: int) -> np.ndarray:
    """floor((acc * m + 2**(s-1)) / 2**s), clamped to [lo, hi]. Broadcasts m and s."""
    acc64 = np.asarray(acc, dtype=np.int64)
    m64 = np.asarray(m, dtype=np.int64)
    s64 = np.asarray(s, dtype=np.int64)
    prod = acc64 * m64 + (np.int64(1) << (s64 - 1))
    return np.clip(prod >> s64, lo, hi)  # >> on int64 is a floor shift in NumPy


@dataclass
class Conv:
    weight: np.ndarray  # int8, (out_c, k_h, k_w, in_c // groups)
    bias: np.ndarray    # int32, (out_c,)
    mult: np.ndarray    # int32, (out_c,)
    shift: np.ndarray   # int32, (out_c,)
    stride: tuple[int, int]
    pad: tuple[int, int]  # (top, left); bottom/right follow from the output size
    groups: int
    out_hw: tuple[int, int]
    act: tuple[int, int] = (0, QMAX)  # ReLU folded into the clamp

    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: int8 (H, W, C) -> int8 (OH, OW, OC)."""
        h, w, c_in = x.shape
        c_out, kh, kw, cg = self.weight.shape
        oh, ow = self.out_hw
        sh, sw = self.stride
        pt, pl = self.pad
        out_per_group = c_out // self.groups
        # zero padding is exact: the zero point of every tensor is 0
        pb = max(0, (oh - 1) * sh + kh - pt - h)
        pr = max(0, (ow - 1) * sw + kw - pl - w)
        xp = np.pad(x.astype(np.int32), ((pt, pb), (pl, pr), (0, 0)))
        acc = np.empty((oh, ow, c_out), dtype=np.int64)
        for g in range(self.groups):
            xs = xp[:, :, g * cg:(g + 1) * cg]
            wg = self.weight[g * out_per_group:(g + 1) * out_per_group].astype(np.int32)
            # im2col for this group: (oh, ow, kh, kw, cg)
            cols = np.empty((oh, ow, kh, kw, cg), dtype=np.int32)
            for ky in range(kh):
                for kx in range(kw):
                    cols[:, :, ky, kx, :] = xs[ky:ky + sh * oh:sh, kx:kx + sw * ow:sw, :]
            acc[:, :, g * out_per_group:(g + 1) * out_per_group] = np.einsum(
                "yxabc,oabc->yxo", cols, wg, dtype=np.int64)
        acc += self.bias.astype(np.int64)
        return requant(acc, self.mult, self.shift, *self.act).astype(np.int8)


@dataclass
class GlobalAvgPool:
    mult: int
    shift: int
    act: tuple[int, int] = (-QMAX, QMAX)

    def forward(self, x: np.ndarray) -> np.ndarray:
        total = x.astype(np.int64).sum(axis=(0, 1))
        return requant(total, self.mult, self.shift, *self.act).astype(np.int8)


@dataclass
class Linear:
    weight: np.ndarray  # int8, (out_n, in_n)
    bias: np.ndarray    # int32
    mult: np.ndarray    # int32
    shift: np.ndarray   # int32

    def forward(self, x: np.ndarray) -> np.ndarray:
        acc = self.weight.astype(np.int64) @ x.astype(np.int64) + self.bias.astype(np.int64)
        return requant(acc, self.mult, self.shift, INT32_MIN, INT32_MAX).astype(np.int32)


@dataclass
class IntModel:
    in_shape: tuple[int, int, int]  # (H, W, C)
    input_scale: float
    layers: list = field(default_factory=list)

    def forward(self, x_q: np.ndarray) -> np.ndarray:
        """int8 input (H, W, C) -> int32 logits (n_classes,)."""
        if x_q.shape != self.in_shape or x_q.dtype != np.int8:
            raise ValueError(f"expected int8 {self.in_shape}, got {x_q.dtype} {x_q.shape}")
        h = x_q
        for layer in self.layers:
            h = layer.forward(h)
        return h

    def quantize_input(self, x: np.ndarray) -> np.ndarray:
        """Normalised log-mel (frames, mels) -> int8 (frames, mels, 1), half-to-even
        rounding like the QAT model's input quantizer."""
        q = np.clip(np.rint(x / self.input_scale), -QMAX, QMAX).astype(np.int8)
        return q.reshape(self.in_shape)


def _conv_out(n: int, k: int, s: int, p_total: int) -> int:
    return (n + p_total - k) // s + 1


def from_quant_dscnn(qmodel) -> IntModel:
    """Convert a trained (and observed) QuantDSCNN into an IntModel."""
    import torch  # only needed here, so the runtime tests can run without torch

    from .quant import per_channel_scale, quantize

    qmodel = qmodel.eval().cpu()
    s_in = float(qmodel.in_q.scale)
    in_h, in_w = 49, 40
    model = IntModel((in_h, in_w, 1), s_in)
    h, w, s_prev = in_h, in_w, s_in
    with torch.no_grad():
        for conv, aq in zip(qmodel.convs, qmodel.act_q):
            s_w = per_channel_scale(conv.weight).flatten().double()
            s_out = float(aq.scale)
            w_q = quantize(conv.weight, per_channel_scale(conv.weight))  # (out, in/g, kh, kw)
            kh, kw = conv.kernel_size
            sh, sw = conv.stride
            ph, pw = conv.padding
            oh, ow = _conv_out(h, kh, sh, 2 * ph), _conv_out(w, kw, sw, 2 * pw)
            mults = [quantize_multiplier(s_prev * float(sc) / s_out) for sc in s_w]
            bias = torch.round(conv.bias.double() / (s_prev * s_w)).clamp(INT32_MIN, INT32_MAX)
            model.layers.append(Conv(
                weight=w_q.permute(0, 2, 3, 1).contiguous().numpy(),
                bias=bias.to(torch.int64).numpy().astype(np.int32),
                mult=np.array([m for m, _ in mults], dtype=np.int32),
                shift=np.array([s for _, s in mults], dtype=np.int32),
                stride=(sh, sw), pad=(ph, pw), groups=conv.groups, out_hw=(oh, ow)))
            h, w, s_prev = oh, ow, s_out
        s_pool = float(qmodel.pool_q.scale)
        m, s = quantize_multiplier(s_prev / (h * w * s_pool))
        model.layers.append(GlobalAvgPool(m, s))
        fc = qmodel.fc
        s_w = per_channel_scale(fc.weight).flatten().double()
        mults = [quantize_multiplier(s_pool * float(sc) * 2**LOGIT_FRAC_BITS) for sc in s_w]
        bias = torch.round(fc.bias.double() / (s_pool * s_w)).clamp(INT32_MIN, INT32_MAX)
        model.layers.append(Linear(
            weight=quantize(fc.weight, per_channel_scale(fc.weight)).numpy(),
            bias=bias.to(torch.int64).numpy().astype(np.int32),
            mult=np.array([m for m, _ in mults], dtype=np.int32),
            shift=np.array([s for _, s in mults], dtype=np.int32)))
    return model


def random_dscnn(rng: np.random.Generator, channels: int = 64, n_blocks: int = 4,
                 n_classes: int = 12) -> IntModel:
    """DS-CNN-shaped IntModel with random weights and plausible multipliers.

    Used to test the C runtime against this reference without training
    anything (and without torch). Multipliers are drawn so activations neither
    saturate nor collapse to zero, otherwise the test would prove little.
    """
    def conv(c_in, c_out, k, stride, pad, groups, out_hw):
        cg = c_in // groups
        fan_in = k[0] * k[1] * cg
        weight = rng.integers(-QMAX, QMAX + 1, size=(c_out, k[0], k[1], cg), dtype=np.int64)
        # accumulators are ~ sqrt(fan_in) * 127 * 64 in size; scale them back to ~30
        target = 30.0 / (math.sqrt(fan_in) * 127 * 64)
        mults = [quantize_multiplier(target * rng.uniform(0.5, 2.0)) for _ in range(c_out)]
        return Conv(weight.astype(np.int8),
                    rng.integers(-2000, 2001, size=c_out).astype(np.int32),
                    np.array([m for m, _ in mults], dtype=np.int32),
                    np.array([s for _, s in mults], dtype=np.int32),
                    stride, pad, groups, out_hw)

    model = IntModel((49, 40, 1), 0.05)
    model.layers.append(conv(1, channels, (10, 4), (2, 2), (5, 1), 1, (25, 20)))
    for _ in range(n_blocks):
        model.layers.append(conv(channels, channels, (3, 3), (1, 1), (1, 1), channels, (25, 20)))
        model.layers.append(conv(channels, channels, (1, 1), (1, 1), (0, 0), 1, (25, 20)))
    m, s = quantize_multiplier(1.0 / 500)
    model.layers.append(GlobalAvgPool(m, s))
    mults = [quantize_multiplier(rng.uniform(1.0, 4.0)) for _ in range(n_classes)]
    model.layers.append(Linear(
        rng.integers(-QMAX, QMAX + 1, size=(n_classes, channels)).astype(np.int8),
        rng.integers(-5000, 5001, size=n_classes).astype(np.int32),
        np.array([m for m, _ in mults], dtype=np.int32),
        np.array([s for _, s in mults], dtype=np.int32)))
    return model
