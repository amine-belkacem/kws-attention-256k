"""Symmetric int8 fake quantization for quantization-aware training (QAT).

I wrote this instead of using torch.ao.quantization for two reasons. The
quantization rules have to match the C runtime exactly, and I'd rather have
them in 60 lines I can read than inside a framework whose defaults change
between releases. And the attention models later need custom quantization
points (scores, softmax output) that the framework doesn't handle.

Rules (the C runtime follows the same ones):
  * int8 values are kept in [-127, 127]; -128 is never produced, so negating
    a value can't overflow.
  * weights: one scale per output channel, scale = max|w| / 127.
  * activations: one scale per tensor, scale = running max|x| / 127, tracked
    with an exponential moving average during QAT, then frozen.
  * rounding: torch.round, i.e. round half to even.
  * gradients use the straight-through estimator: they pass unchanged inside
    the representable range and are zero where the value was clipped.
"""

from __future__ import annotations

import torch
from torch import nn

QMAX = 127
MIN_SCALE = 1e-8


class _FakeQuantSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        q = torch.round(x / scale)
        ctx.save_for_backward((q.abs() <= QMAX).to(x.dtype))
        return torch.clamp(q, -QMAX, QMAX) * scale

    @staticmethod
    def backward(ctx, grad: torch.Tensor):  # type: ignore[override]
        (inside,) = ctx.saved_tensors
        return grad * inside, None


def fake_quant(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Quantize to int8 with `scale` (broadcastable to x) and back to float."""
    return _FakeQuantSTE.apply(x, scale.clamp_min(MIN_SCALE))


def quantize(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Integer codes (as int8) for export and for the integer reference."""
    return torch.clamp(torch.round(x / scale.clamp_min(MIN_SCALE)), -QMAX, QMAX).to(torch.int8)


def per_channel_scale(w: torch.Tensor) -> torch.Tensor:
    """Scale per output channel (dim 0), shaped to broadcast against w."""
    max_abs = w.detach().abs().reshape(w.shape[0], -1).amax(dim=1)
    return (max_abs / QMAX).clamp_min(MIN_SCALE).reshape((-1,) + (1,) * (w.dim() - 1))


class ActQuant(nn.Module):
    """Per-tensor activation fake quantizer with an EMA range observer."""

    def __init__(self, momentum: float = 0.95) -> None:
        super().__init__()
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {momentum}")
        self.momentum = momentum
        self.observing = True
        self.register_buffer("max_abs", torch.zeros(()))
        self.register_buffer("initialised", torch.zeros((), dtype=torch.bool))

    @property
    def scale(self) -> torch.Tensor:
        return (self.max_abs / QMAX).clamp_min(MIN_SCALE)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.observing:
            batch_max = x.detach().abs().amax()
            if bool(self.initialised):
                self.max_abs.mul_(self.momentum).add_((1.0 - self.momentum) * batch_max)
            else:
                self.max_abs.copy_(batch_max)
                self.initialised.fill_(True)
        if not bool(self.initialised):
            raise RuntimeError("ActQuant used in eval before seeing any training batch")
        return fake_quant(x, self.scale)
