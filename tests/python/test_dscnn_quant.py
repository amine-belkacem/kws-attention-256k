"""DS-CNN size, BatchNorm folding, fake quantization and training helpers.
Expected values are worked out by hand in the comments."""

import math

import numpy as np
import pytest
import torch

from kwsatt.models.dscnn import DSCNN, ConvBNReLU, QuantDSCNN, count_macs, count_params
from kwsatt.quant import ActQuant, fake_quant, per_channel_scale, quantize
from kwsatt.train import Normaliser, balanced_indices, confusion, time_shift


def test_dscnn_parameter_count():
    # conv1 10x4, 1 -> 64, no bias: 64*40 = 2560, + BN (gamma, beta) 128
    # per block: depthwise 64*9 = 576 + BN 128, pointwise 64*64 = 4096 + BN 128 -> 4928
    # 4 blocks: 19712 ; fc 64*12 + 12 = 780
    # total: 2560 + 128 + 19712 + 780 = 23180
    got = count_params(DSCNN())
    assert got == 23180, f"ECHEC parametres DS-CNN : obtenu {got}, attendu 23180"


def test_dscnn_macs():
    # feature map after conv1: 25 x 20 x 64 = 32000 outputs
    # conv1: 32000 * 40          = 1,280,000
    # depthwise: 32000 * 9       =   288,000   (x4 =   1,152,000)
    # pointwise: 32000 * 64      = 2,048,000   (x4 =   8,192,000)
    # fc: 12 * 64                =       768
    # total = 1,280,000 + 1,152,000 + 8,192,000 + 768 = 10,624,768
    got = count_macs(DSCNN())
    assert got == 10_624_768, f"ECHEC MAC DS-CNN : obtenu {got}, attendu 10624768"


def test_dscnn_output_shape():
    out = DSCNN()(torch.zeros(3, 49, 40))
    assert out.shape == (3, 12), f"ECHEC forme : obtenu {tuple(out.shape)}, attendu (3, 12)"


def test_fake_quant_values_and_clipping():
    # scale 0.01: 0.3 -> 30 -> 0.30 ; -1.0 -> -100 -> -1.00 ; 2.0 -> 200, clipped to 127 -> 1.27
    x = torch.tensor([0.3, -1.0, 2.0], requires_grad=True)
    y = fake_quant(x, torch.tensor(0.01))
    assert torch.allclose(y, torch.tensor([0.30, -1.00, 1.27])), f"ECHEC fake quant : obtenu {y.tolist()}"
    y.sum().backward()
    # straight-through: gradient 1 where not clipped, 0 where clipped
    assert x.grad.tolist() == [1.0, 1.0, 0.0], f"ECHEC gradient STE : obtenu {x.grad.tolist()}, attendu [1, 1, 0]"


def test_rounding_is_half_to_even():
    # scale 0.5 keeps everything exact in binary: 1.25 / 0.5 = 2.5 -> 2 ; 1.75 / 0.5 = 3.5 -> 4
    q = quantize(torch.tensor([1.25, 1.75, -1.25]), torch.tensor(0.5))
    assert q.tolist() == [2, 4, -2], f"ECHEC arrondi : obtenu {q.tolist()}, attendu [2, 4, -2]"


def test_never_produces_minus_128():
    q = quantize(torch.tensor([-1000.0]), torch.tensor(1.0))
    assert q.item() == -127, f"ECHEC borne basse : obtenu {q.item()}, attendu -127"


def test_per_channel_scale():
    # channel 0: max|w| = 2.54 -> 2.54 / 127 = 0.02 ; channel 1: 1.27 -> 0.01
    w = torch.tensor([[0.5, -2.54], [1.27, 0.0]])
    s = per_channel_scale(w).flatten()
    assert torch.allclose(s, torch.tensor([0.02, 0.01])), f"ECHEC echelles : obtenu {s.tolist()}, attendu [0.02, 0.01]"


def test_act_quant_ema():
    # momentum 0.5: first batch max 2 -> 2 ; second batch max 4 -> 0.5*2 + 0.5*4 = 3
    aq = ActQuant(momentum=0.5).train()
    aq(torch.tensor([1.0, -2.0]))
    aq(torch.tensor([4.0, 0.0]))
    assert math.isclose(float(aq.max_abs), 3.0), f"ECHEC EMA : obtenu {float(aq.max_abs)}, attendu 3.0"
    aq.observing = False
    aq(torch.tensor([100.0]))
    assert math.isclose(float(aq.max_abs), 3.0), "ECHEC l'observateur gele a bouge"


def test_act_quant_refuses_eval_before_training():
    with pytest.raises(RuntimeError):
        ActQuant().eval()(torch.ones(2))


def test_batchnorm_folding_is_exact():
    torch.manual_seed(0)
    block = ConvBNReLU(4, 6, 3, padding=1)
    with torch.no_grad():
        block.bn.running_mean.uniform_(-1, 1)
        block.bn.running_var.uniform_(0.5, 2)
        block.bn.weight.uniform_(0.5, 1.5)
        block.bn.bias.uniform_(-0.5, 0.5)
    block.eval()
    x = torch.randn(2, 4, 7, 5)
    ref = block(x)
    got = torch.relu(block.folded()(x))
    err = (ref - got).abs().max().item()
    assert err < 1e-5, f"ECHEC repliement BN : ecart max {err}, attendu < 1e-5"


def test_quant_dscnn_runs_and_matches_float_roughly():
    torch.manual_seed(0)
    f = DSCNN().eval()
    q = QuantDSCNN(f).train()
    x = torch.randn(8, 49, 40)
    q(x)  # one batch to initialise the activation ranges
    q.eval()
    with torch.no_grad():
        ref, got = f(x), q(x)
    assert got.shape == (8, 12)
    # int8 everywhere on an untrained net: loose bound, it only catches a wiring error
    rel = ((ref - got).norm() / ref.norm()).item()
    assert rel < 0.1, f"ECHEC ecart relatif float/int8 : obtenu {rel:.3f}, attendu < 0.1"


def test_balanced_indices():
    # 20 keyword clips (label 2), 3 silence (0), 50 unknown (1)
    # unknown kept = ceil(0.10 * 20) = 2 -> 20 + 3 + 2 = 25 indices
    y = np.array([2] * 20 + [0] * 3 + [1] * 50)
    idx = balanced_indices(y, np.random.default_rng(0))
    assert len(idx) == 25, f"ECHEC taille : obtenu {len(idx)}, attendu 25"
    assert len(set(idx.tolist())) == 25, "ECHEC doublons"
    got = (int((y[idx] == 2).sum()), int((y[idx] == 0).sum()), int((y[idx] == 1).sum()))
    assert got == (20, 3, 2), f"ECHEC repartition : obtenu {got}, attendu (20, 3, 2)"


def test_time_shift():
    # frames [0, 1, 2, 3], fill 9: shift +1 -> [9, 0, 1, 2] ; shift -2 -> [2, 3, 9, 9]
    x = torch.tensor([[0.0, 1.0, 2.0, 3.0]] * 2).unsqueeze(-1)
    out = time_shift(x, torch.tensor([1, -2]), torch.tensor([9.0])).squeeze(-1)
    assert out[0].tolist() == [9, 0, 1, 2], f"ECHEC decalage +1 : obtenu {out[0].tolist()}"
    assert out[1].tolist() == [2, 3, 9, 9], f"ECHEC decalage -2 : obtenu {out[1].tolist()}"


def test_normaliser_floor():
    # band with mean -10 and std 2: (log(1e-6) - (-10)) / 2 = (-13.8155 + 10) / 2 = -1.9078
    x = np.array([[[-12.0], [-8.0]]], dtype=np.float32)  # mean -10, std 2
    n = Normaliser.fit(x)
    assert math.isclose(float(n.floor[0]), -1.9078, abs_tol=1e-4), f"ECHEC plancher : obtenu {n.floor[0]}"


def test_confusion():
    m = confusion(np.array([0, 1, 1, 2]), np.array([0, 1, 2, 2]), 3)
    assert m.tolist() == [[1, 0, 0], [0, 1, 1], [0, 0, 1]], f"ECHEC confusion : obtenu {m.tolist()}"
