"""Serialise an IntModel and its memory plan into the binary format the C
runtime reads (runtime/include/ta/model.h documents the same layout).

All fields are little-endian 32-bit words, except the int8 weight arrays,
which are padded with zeros to a multiple of 4 bytes.

  header  (13 words)
    magic 'TAM1', version, header bytes, layer count, arena bytes (planned peak),
    input H, W, C, class count, input offset, output offset,
    payload bytes, payload CRC-32
  layers  (payload), each starting with: type, record bytes, input offset, output offset
    CONV  in_h in_w in_c out_h out_w out_c k_h k_w stride_h stride_w pad_top pad_left
          groups act_min act_max | bias[out_c] mult[out_c] shift[out_c] | weights int8
    GAP   h w c mult shift act_min act_max
    FC    in_n out_n | bias[out_n] mult[out_n] shift[out_n] | weights int8 (int32 output)
"""

from __future__ import annotations

import struct
import zlib

import numpy as np

from .intmodel import Conv, GlobalAvgPool, IntModel, Linear
from .planner import Tensor, plan

MAGIC = 0x314D4154  # "TAM1" read as a little-endian word
VERSION = 1
HEADER_WORDS = 13
TYPE_CONV, TYPE_GAP, TYPE_FC = 1, 2, 3


def tensor_sizes(model: IntModel) -> list[int]:
    """Bytes of the input and of every layer output, in execution order."""
    h, w, c = model.in_shape
    sizes = [h * w * c]
    for layer in model.layers:
        if isinstance(layer, Conv):
            h, w = layer.out_hw
            c = layer.weight.shape[0]
            sizes.append(h * w * c)
        elif isinstance(layer, GlobalAvgPool):
            h = w = 1
            sizes.append(c)
        elif isinstance(layer, Linear):
            c = layer.weight.shape[0]
            sizes.append(4 * c)  # int32 logits
        else:
            raise TypeError(f"unknown layer {type(layer).__name__}")
    return sizes


def memory_plan(model: IntModel) -> tuple[list[int], int]:
    """Offsets of [input, out_0, out_1, ...] and the planned arena peak.
    Tensor k is written at step k-1 and read at step k (a plain chain); the
    last one, the logits, is read by the caller right after the last step."""
    sizes = tensor_sizes(model)
    n = len(sizes)
    tensors = [Tensor(f"t{k}", size, k - 1, min(k, n - 1)) for k, size in enumerate(sizes)]
    offsets, peak = plan(tensors)
    return [offsets[f"t{k}"] for k in range(n)], peak


def _words(values) -> bytes:
    return struct.pack(f"<{len(values)}i", *[int(v) for v in values])


def _int8_padded(a: np.ndarray) -> bytes:
    raw = np.ascontiguousarray(a, dtype=np.int8).tobytes()
    return raw + b"\0" * (-len(raw) % 4)


def to_blob(model: IntModel) -> tuple[bytes, int]:
    """(blob bytes, planned arena peak)."""
    offsets, peak = memory_plan(model)
    h, w, c = model.in_shape
    records = []
    for k, layer in enumerate(model.layers):
        in_off, out_off = offsets[k], offsets[k + 1]
        if isinstance(layer, Conv):
            out_c, kh, kw, _ = layer.weight.shape
            oh, ow = layer.out_hw
            body = _words([h, w, c, oh, ow, out_c, kh, kw, *layer.stride, *layer.pad,
                           layer.groups, *layer.act])
            body += _words(layer.bias) + _words(layer.mult) + _words(layer.shift)
            body += _int8_padded(layer.weight)
            kind = TYPE_CONV
            h, w, c = oh, ow, out_c
        elif isinstance(layer, GlobalAvgPool):
            body = _words([h, w, c, layer.mult, layer.shift, *layer.act])
            kind = TYPE_GAP
            h = w = 1
        else:
            out_n, in_n = layer.weight.shape
            body = _words([in_n, out_n]) + _words(layer.bias) + _words(layer.mult) + _words(layer.shift)
            body += _int8_padded(layer.weight)
            kind = TYPE_FC
            c = out_n
        records.append(_words([kind, 16 + len(body), in_off, out_off]) + body)
    payload = b"".join(records)
    in_h, in_w, in_c = model.in_shape
    header = _words([MAGIC, VERSION, 4 * HEADER_WORDS, len(model.layers), peak, in_h, in_w, in_c,
                     c, offsets[0], offsets[-1], len(payload)])
    header += struct.pack("<I", zlib.crc32(payload))
    return header + payload, peak
