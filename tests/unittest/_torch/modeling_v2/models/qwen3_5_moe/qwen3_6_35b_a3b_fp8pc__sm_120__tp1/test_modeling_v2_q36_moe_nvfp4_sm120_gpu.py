# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The target's NVFP4 W4A4 routed experts (``kernels/moe_nvfp4.py``) at Qwen3.6-35B-A3B's geometry.

Random BF16 experts are quantized into a compressed-tensors NVFP4 checkpoint's tensors and converted by
``weights.nvfp4_expert_layer``; the MoE is compared with an FP32 reference over the dequantized weights that
quantizes both GEMM inputs to NVFP4 as the kernel does, at a bucket's token count and at one padded up to a bucket
(with dropped expert ids among the real rows); CUDA-graph replay matches eager up to the BF16 atomic top-k sum's
order, and a call at an
uncompiled bucket under capture fails instead of compiling.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.qwen3_5_moe.qwen3_6_35b_a3b_fp8pc__sm_120__tp1.kernels.moe_nvfp4 import (  # noqa: E501
    NvFp4Moe,
    token_buckets,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5_moe.qwen3_6_35b_a3b_fp8pc__sm_120__tp1.weights import (  # noqa: E501
    nvfp4_expert_layer,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="needs an SM12x GPU",
)

E, H, INTER, K = 256, 2048, 512, 8
CFG = SimpleNamespace(
    hidden_size=H, moe_intermediate_size=INTER, num_experts=E, num_experts_per_tok=K
)
BUCKETS = [64, 256]
_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
_MAX = 6.0 * 448.0


def _e2m1_codes(x: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest-even E2M1 codes (sign in bit 3) of ``x`` in [-6, 6]."""
    lut = _E2M1.to(x.device)
    mid = (lut[1:] + lut[:-1]) / 2
    a = x.abs()
    idx = torch.bucketize(a, mid)  # ties go down here; ties to odd codes are moved up below
    tie = (idx < 7) & (a == mid[idx.clamp(max=6)]) & (idx % 2 == 1)
    idx = idx + tie.long()
    return (idx | ((x < 0).long() << 3)).to(torch.uint8)


def _e2m1_values(codes: torch.Tensor) -> torch.Tensor:
    v = _E2M1.to(codes.device)[(codes & 7).long()]
    return torch.where((codes & 8) != 0, -v, v)


def _fake_quant(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """NVFP4 quantize-dequantize of rows of ``x`` with 16-element E4M3 block scales under global multiplier ``g``."""
    b = x.float().reshape(*x.shape[:-1], -1, 16)
    s = (b.abs().amax(-1, keepdim=True) * g / 6).clamp(max=448).to(torch.float8_e4m3fn).float()
    q = _e2m1_values(_e2m1_codes(torch.where(s > 0, b * g / s, torch.zeros_like(b))))
    return (q * s / g).reshape(x.shape)


def _checkpoint(seed: int):
    """Compressed-tensors NVFP4 tensors of random experts, and their dequantized FP32 weights."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    ckpt, deq = {}, {}
    gate_up = torch.randn(E, 2 * INTER, H, generator=gen, device="cuda") * 0.02
    down = torch.randn(E, H, INTER, generator=gen, device="cuda") * 0.02
    for e in range(E):
        for proj, w in (("gu", gate_up[e]), ("down_proj", down[e])):
            g = _MAX / w.abs().amax()
            b = w.reshape(w.shape[0], -1, 16)
            sf = (b.abs().amax(-1) / 6 * g).to(torch.float8_e4m3fn)
            codes = _e2m1_codes(b * g / sf.float().unsqueeze(-1)).reshape(w.shape)
            packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
            deq[(e, proj)] = (
                _e2m1_values(codes).reshape(b.shape) * sf.float().unsqueeze(-1) / g
            ).reshape(w.shape)
            halves = (
                (("gate_proj", slice(0, INTER)), ("up_proj", slice(INTER, None)))
                if proj == "gu"
                else ((proj, slice(None)),)
            )
            for name, rows in halves:
                x = f"mlp.experts.{e}.{name}."
                ckpt[x + "weight_packed"] = packed[rows]
                ckpt[x + "weight_scale"] = sf[rows]
                ckpt[x + "weight_global_scale"] = g.reshape(1)
                ckpt[x + "input_global_scale"] = torch.tensor([_MAX / (8.0 + e / E)], device="cuda")
    w13 = torch.stack([deq[(e, "gu")] for e in range(E)])
    w2 = torch.stack([deq[(e, "down_proj")] for e in range(E)])
    return nvfp4_expert_layer(ckpt.__getitem__, "mlp.", E), w13, w2


def _reference(x, ids, tw, w13, w2, a2_gs):
    xq = _fake_quant(x, _MAX / x.float().abs().amax())
    out = torch.zeros(x.shape[0], H, device="cuda")
    for t in range(x.shape[0]):
        for k in range(K):
            e = int(ids[t, k])
            if not 0 <= e < E:
                continue
            gu = w13[e] @ xq[t]
            h = _fake_quant((F.silu(gu[:INTER]) * gu[INTER:]).bfloat16().float(), a2_gs)
            out[t] += tw[t, k] * (w2[e] @ h)
    return out


@pytest.fixture(scope="module")
def layer():
    return _checkpoint(0)


@pytest.fixture(scope="module")
def moe():
    m = NvFp4Moe(CFG, BUCKETS[-1], "cuda", buckets=BUCKETS)
    return m


def _inputs(T: int, seed: int, drop: bool = False):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(T, H, generator=gen, device="cuda").bfloat16()
    x[3, 17] = 40.0  # one outlier sets the dynamic global scale
    ids = torch.stack([torch.randperm(E, generator=gen, device="cuda")[:K] for _ in range(T)]).int()
    if drop:
        ids[1, 2], ids[5, 0] = -1, E
    tw = torch.softmax(torch.randn(T, K, generator=gen, device="cuda"), -1)
    return x, ids, tw


def test_token_buckets():
    b = token_buckets(16384)
    graph_sizes = [8 * c for c in (1, 2, 4, 8, 16, 24, *range(32, 65, 4))]
    prefill = [256, 512, *range(1024, 16385, 1024)]
    assert set(graph_sizes + prefill) <= set(b) and b[-1] == 16384
    assert token_buckets(5000)[-1] == 5000


@pytest.mark.parametrize("T,drop", [(256, False), (40, True)])
def test_matches_reference(layer, moe, T, drop):
    w, w13, w2 = layer
    moe.precompile(w)
    x, ids, tw = _inputs(T, seed=T, drop=drop)
    out = moe(x, ids, tw, w)
    assert out.shape == (T, H) and out.dtype == torch.bfloat16
    ref = _reference(x, ids, tw, w13, w2, w["a2_gs"])
    err = (out.float() - ref).norm() / ref.norm()
    print(f"T={T} relative L2 error {float(err):.4f}")
    assert err < 0.02, float(err)


def test_graph_replay_and_uncompiled_capture(layer, moe):
    w, _, _ = layer
    moe.precompile(w)
    x, ids, tw = _inputs(256, seed=1)
    eager = moe(x, ids, tw, w).clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = moe(x, ids, tw, w)
    for _ in range(3):
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, eager, rtol=0, atol=8e-3)  # BF16 atomic sum order

    fresh = NvFp4Moe(CFG, 512, "cuda", buckets=[512])
    x5, ids5, tw5 = _inputs(512, seed=2)
    with pytest.raises(RuntimeError, match="compiled"):
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            fresh(x5, ids5, tw5, w)
