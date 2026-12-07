"""Integer reference, planner and blob format. Expected values derived by hand."""

import struct
import zlib

import numpy as np
import pytest

from kwsatt.blob import HEADER_WORDS, MAGIC, memory_plan, tensor_sizes, to_blob
from kwsatt.intmodel import (
    Conv,
    GlobalAvgPool,
    IntModel,
    Linear,
    quantize_multiplier,
    random_dscnn,
    requant,
)
from kwsatt.planner import Tensor, chain_lower_bound, plan


# ---- fixed-point multiplier ---------------------------------------------------

def test_quantize_multiplier_powers_of_two():
    # 0.5 = 0.5 * 2**0 -> m = 0.5 * 2**31 = 2**30, shift = 31 - 0 = 31
    assert quantize_multiplier(0.5) == (2**30, 31), f"ECHEC M=0.5 : obtenu {quantize_multiplier(0.5)}"
    # 1.0 = 0.5 * 2**1 -> m = 2**30, shift = 30
    assert quantize_multiplier(1.0) == (2**30, 30), f"ECHEC M=1 : obtenu {quantize_multiplier(1.0)}"


def test_quantize_multiplier_general_value():
    # 0.3 = 0.6 * 2**-1 -> m = round(0.6 * 2**31) = round(1288490188.8) = 1288490189, shift = 32
    got = quantize_multiplier(0.3)
    assert got == (1288490189, 32), f"ECHEC M=0.3 : obtenu {got}, attendu (1288490189, 32)"


def test_quantize_multiplier_rejects_bad_values():
    for bad in (0.0, -1.0, float("inf")):
        with pytest.raises(ValueError):
            quantize_multiplier(bad)


def test_requant_rounds_half_up():
    m, s = quantize_multiplier(0.5)
    # floor((acc * 2**30 + 2**30) / 2**31) = floor((acc + 1) / 2)
    #   3 -> floor(4/2) = 2   (1.5 rounds up)
    #  -3 -> floor(-2/2) = -1 (-1.5 rounds up, towards +inf)
    #   4 -> floor(5/2) = 2
    got = requant(np.array([3, -3, 4]), m, s, -127, 127).tolist()
    assert got == [2, -1, 2], f"ECHEC requant x0.5 : obtenu {got}, attendu [2, -1, 2]"


def test_requant_identity_and_clamp():
    m, s = quantize_multiplier(1.0)
    got = requant(np.array([5, -5, 300, -300]), m, s, 0, 127).tolist()
    # identity, then ReLU clamp [0, 127]: 5, 0, 127, 0
    assert got == [5, 0, 127, 0], f"ECHEC requant x1 + clamp : obtenu {got}"


def test_requant_extreme_accumulator_does_not_overflow():
    # |acc * m| < 2**31 * 2**31 = 2**62 fits int64; M close to 1 keeps the value
    m, s = quantize_multiplier(0.999999)
    got = int(requant(np.array([2**31 - 1]), m, s, -(2**31), 2**31 - 1)[0])
    assert abs(got - 2147481500) < 10, f"ECHEC grand accumulateur : obtenu {got}"


# ---- layers -------------------------------------------------------------------

def unit_conv(weight, **kw):
    out_c = weight.shape[0]
    m, s = quantize_multiplier(1.0)
    defaults = dict(bias=np.zeros(out_c, np.int32), mult=np.full(out_c, m, np.int32),
                    shift=np.full(out_c, s, np.int32), stride=(1, 1), pad=(0, 0), groups=1,
                    act=(-127, 127))
    defaults.update(kw)
    return Conv(weight=weight.astype(np.int8), **defaults)


def test_conv_2x2_on_3x3():
    # input (one channel)   kernel     output = sum of each 2x2 window x kernel
    #  1 2 3                1 0        [1*1 + 5*1, 2*1 + 6*1]   [ 6,  8]
    #  4 5 6                0 1        [4*1 + 8*1, 5*1 + 9*1] = [12, 14]
    #  7 8 9
    x = np.arange(1, 10, dtype=np.int8).reshape(3, 3, 1)
    conv = unit_conv(np.array([[1, 0], [0, 1]]).reshape(1, 2, 2, 1), out_hw=(2, 2))
    got = conv.forward(x)[:, :, 0].tolist()
    assert got == [[6, 8], [12, 14]], f"ECHEC conv 2x2 : obtenu {got}, attendu [[6, 8], [12, 14]]"


def test_conv_padding_stride_and_bias():
    # 2x2 input of ones, 3x3 kernel of ones, pad 1, stride 2 -> one output at (0,0):
    # window covers padded rows/cols -1..1, i.e. the 4 real ones -> 4, + bias 10 = 14
    x = np.ones((2, 2, 1), np.int8)
    conv = unit_conv(np.ones((1, 3, 3, 1)), stride=(2, 2), pad=(1, 1), out_hw=(1, 1),
                     bias=np.array([10], np.int32))
    got = int(conv.forward(x)[0, 0, 0])
    assert got == 14, f"ECHEC conv pad/stride/biais : obtenu {got}, attendu 14"


def test_depthwise_keeps_channels_apart():
    # 1x1 input with 2 channels (3, 5); depthwise 1x1 kernels (2, -1) -> (6, -5)
    x = np.array([3, 5], np.int8).reshape(1, 1, 2)
    conv = unit_conv(np.array([2, -1]).reshape(2, 1, 1, 1), groups=2, out_hw=(1, 1))
    got = conv.forward(x).ravel().tolist()
    assert got == [6, -5], f"ECHEC depthwise : obtenu {got}, attendu [6, -5]"


def test_global_avg_pool_rounding():
    # sum(1, 2, 3, 4) = 10, x 1/4 = 2.5 -> half up -> 3
    m, s = quantize_multiplier(0.25)
    got = GlobalAvgPool(m, s).forward(np.array([1, 2, 3, 4], np.int8).reshape(2, 2, 1)).tolist()
    assert got == [3], f"ECHEC moyenne : obtenu {got}, attendu [3]"


def test_linear_per_class_scale():
    # x = (2, 3); class 0 weights (1, 1), bias 1 -> acc 6, scale x2 -> 12
    #             class 1 weights (1, -1), bias 0 -> acc -1, scale x0.5 -> floor(-0.5 + 0.5) = 0
    m2, s2 = quantize_multiplier(2.0)
    m05, s05 = quantize_multiplier(0.5)
    fc = Linear(np.array([[1, 1], [1, -1]], np.int8), np.array([1, 0], np.int32),
                np.array([m2, m05], np.int32), np.array([s2, s05], np.int32))
    got = fc.forward(np.array([2, 3], np.int8)).tolist()
    assert got == [12, 0], f"ECHEC linear : obtenu {got}, attendu [12, 0]"


# ---- planner ------------------------------------------------------------------

def test_plan_chain_reaches_lower_bound():
    # chain of 4 tensors 100, 300, 200, 50: pairs 400, 500, 250 -> bound 500
    sizes = [100, 300, 200, 50]
    tensors = [Tensor(f"t{k}", s, k - 1, k) for k, s in enumerate(sizes)]
    offsets, peak = plan(tensors)
    assert chain_lower_bound(sizes) == 500
    assert peak == 500, f"ECHEC pic chaine : obtenu {peak}, attendu 500"
    # biggest first: t1 at 0; t2 lives with t1 -> 300; t0 lives with t1 only -> 300; t3 lives with t2 -> 0
    assert offsets == {"t1": 0, "t2": 300, "t0": 300, "t3": 0}, f"ECHEC decalages : obtenu {offsets}"


def test_plan_never_overlaps_live_tensors():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(2, 9))
        tensors = []
        for k in range(n):
            a, b = sorted(rng.integers(0, 10, size=2).tolist())
            tensors.append(Tensor(f"x{k}", int(rng.integers(1, 100)), a, b))
        offsets, peak = plan(tensors)
        for i, t in enumerate(tensors):
            for u in tensors[i + 1:]:
                if t.overlaps_in_time(u):
                    a0, a1 = offsets[t.name], offsets[t.name] + t.size
                    b0, b1 = offsets[u.name], offsets[u.name] + u.size
                    assert a1 <= b0 or b1 <= a0, f"ECHEC chevauchement {t} @{a0} / {u} @{b0}"
        assert all(off % 4 == 0 for off in offsets.values()), "ECHEC alignement"


def test_dscnn_plan_is_two_feature_maps():
    # feature maps are 25 x 20 x 64 = 32000 bytes; the plan needs exactly two of them
    model = random_dscnn(np.random.default_rng(0))
    sizes = tensor_sizes(model)
    assert sizes[:2] == [1960, 32000] and sizes[-2:] == [64, 48], f"ECHEC tailles : {sizes}"
    _, peak = memory_plan(model)
    assert peak == 64000, f"ECHEC pic DS-CNN : obtenu {peak}, attendu 64000"


# ---- blob ---------------------------------------------------------------------

def test_blob_header_and_crc():
    model = random_dscnn(np.random.default_rng(1))
    blob, peak = to_blob(model)
    words = struct.unpack_from(f"<{HEADER_WORDS - 1}iI", blob)
    magic, version, header_bytes, n_layers, arena, in_h, in_w, in_c, n_cls, in_off, out_off, size, crc = words
    assert magic == MAGIC and version == 1 and header_bytes == 52
    assert n_layers == 11, f"ECHEC couches : obtenu {n_layers}, attendu 1 + 2*4 + pool + fc = 11"
    assert (arena, in_h, in_w, in_c, n_cls) == (peak, 49, 40, 1, 12)
    assert size == len(blob) - 52 and crc == zlib.crc32(blob[52:]), "ECHEC taille ou CRC"


# ---- end to end ---------------------------------------------------------------

def test_random_dscnn_activations_are_not_degenerate():
    # the golden vectors for the C tests come from this model: make sure
    # activations neither collapse to 0 nor saturate everywhere
    model = random_dscnn(np.random.default_rng(2))
    x = np.random.default_rng(3).integers(-127, 128, size=(49, 40, 1)).astype(np.int8)
    h = x
    for layer in model.layers[:-2]:
        h = layer.forward(h)
        frac_zero, frac_sat = float((h == 0).mean()), float((h == 127).mean())
        assert frac_zero < 0.9 and frac_sat < 0.5, f"ECHEC activations : {frac_zero:.2f} nulles, {frac_sat:.2f} saturees"


def test_integer_model_tracks_the_fake_quant_model():
    torch = pytest.importorskip("torch")
    from kwsatt.intmodel import from_quant_dscnn
    from kwsatt.models.dscnn import DSCNN, QuantDSCNN

    torch.manual_seed(0)
    q = QuantDSCNN(DSCNN().eval()).train()
    xs = torch.randn(64, 49, 40)
    q(xs)  # observe ranges
    q.eval()
    with torch.no_grad():
        ref = q(xs).numpy()
    im = from_quant_dscnn(q)
    got = np.stack([im.forward(im.quantize_input(x)) for x in xs.numpy()]) / 2**16
    err = np.abs(got - ref).max() / np.abs(ref).max()
    assert err < 0.05, f"ECHEC ecart logits entiers / fake-quant : {err:.3f} (attendu < 0.05)"
