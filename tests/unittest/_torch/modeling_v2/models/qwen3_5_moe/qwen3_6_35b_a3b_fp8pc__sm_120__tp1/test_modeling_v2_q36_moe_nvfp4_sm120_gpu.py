# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The target's NVFP4 W4A4 routed experts (``kernels/moe_nvfp4.py``, FlashInfer's B12xMoEWrapper) at Qwen3.6-35B-A3B's
geometry.

Random BF16 experts are quantized into a compressed-tensors NVFP4 checkpoint's tensors and converted by
``weights.nvfp4_expert_layer``. Against an FP32 MoE over the dequantized weights, the kernel's error must be no larger
than that of an NVFP4 emulation that quantizes both GEMM inputs (its block-scale rounding differs from the emulation's
element by element, so it is not compared with the emulation directly), at token counts that take the wrapper's static
and dynamic kernels (with dropped, negative, expert ids among the rows). Two layers share the wrappers' workspaces and
output buffer and each uses its own weights; the FC1 input scale comes from per-token FP8 scales and one kernel writes
it with the folded FC1 alpha, so a prepared layer call launches nothing else besides the MoE kernel(s); a CUDA graph
replayed on new inputs matches eager on them (the scale and fold follow the inputs on replay); a layer not prepared
before capture fails instead of preparing under capture.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.qwen3_5_moe.qwen3_6_35b_a3b_fp8pc__sm_120__tp1.kernels.moe_nvfp4 import (  # noqa: E501
    NvFp4Moe,
    scale_and_fold,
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
BUCKETS = [40, 256, 2048]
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
    s = (b.abs().amax(-1, keepdim=True) * (g / 6)).clamp(max=448).to(torch.float8_e4m3fn).float()
    q = _e2m1_values(_e2m1_codes(b * (g / s.clamp_min(1e-20))))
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


def _reference(x, ids, tw, w13, w2, a2_gs, quantize=True):
    """FP32 MoE over the dequantized weights; with ``quantize``, both GEMM inputs are NVFP4 quantize-dequantized."""
    if not quantize:
        return _moe_fp32(x.float(), ids, tw, w13, w2, lambda h: h)
    return _moe_fp32(
        _fake_quant(x, _MAX / x.float().abs().amax()),
        ids,
        tw,
        w13,
        w2,
        lambda h: _fake_quant(h, a2_gs),
    )


def _moe_fp32(x, ids, tw, w13, w2, quant_h):
    out = torch.zeros(x.shape[0], H, device="cuda")
    for e in range(E):
        tok, k = (ids == e).nonzero(as_tuple=True)
        if tok.numel() == 0:
            continue
        gu = x[tok] @ w13[e].T
        h = quant_h((F.silu(gu[:, :INTER]) * gu[:, INTER:]).bfloat16().float())
        out.index_add_(0, tok, tw[tok, k, None] * (h @ w2[e].T))
    return out


@pytest.fixture(scope="module")
def layers():
    return [_checkpoint(0), _checkpoint(1)]


@pytest.fixture(scope="module")
def moe(layers):
    m = NvFp4Moe(CFG, BUCKETS[-1], "cuda", [w for w, _, _ in layers], buckets=BUCKETS)
    m.precompile()
    return m


def _token_scale(x):
    return (x.float().abs().amax(1) / 448.0).contiguous()


def _inputs(T: int, seed: int, drop: bool = False):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(T, H, generator=gen, device="cuda").bfloat16()
    x[3, 17] = 40.0  # one outlier sets the dynamic global scale
    ids = torch.stack([torch.randperm(E, generator=gen, device="cuda")[:K] for _ in range(T)]).int()
    if drop:
        ids[1, 2], ids[5, 0] = -1, -1
    tw = torch.softmax(torch.randn(T, K, generator=gen, device="cuda"), -1)
    return x, ids, tw


def test_token_buckets():
    b = token_buckets(16384)
    graph_sizes = [8 * c for c in (1, 2, 4, 8, 16, 24, *range(32, 65, 4))]
    prefill = [256, 512, *range(1024, 16385, 1024)]
    assert set(graph_sizes + prefill) <= set(b) and b[-1] == 16384
    assert token_buckets(5000)[-1] == 5000


@pytest.mark.parametrize("layer", [0, 1])
@pytest.mark.parametrize("T,drop", [(40, True), (256, False), (2048, True)])
def test_matches_reference(layers, moe, layer, T, drop):
    w, w13, w2 = layers[layer]
    x, ids, tw = _inputs(T, seed=T + layer, drop=drop)
    out = moe(layer, x, ids, tw, _token_scale(x))
    assert out.shape == (T, H) and out.dtype == torch.bfloat16
    exact = _reference(x, ids, tw, w13, w2, w["a2_gs"], quantize=False)
    emulated = _reference(x, ids, tw, w13, w2, w["a2_gs"])
    err, bound = ((o.float() - exact).norm() / exact.norm() for o in (out, emulated))
    print(
        f"layer {layer} T={T} relative L2 error {float(err):.4f} (NVFP4 emulation {float(bound):.4f})"
    )
    assert err < 1.02 * bound, (float(err), float(bound))


def test_layers_share_buffers(moe):
    a, b = moe.wrappers
    assert (
        a._static_workspace is b._static_workspace and a._dynamic_workspace is b._dynamic_workspace
    )
    assert a._moe_output is b._moe_output


@pytest.mark.parametrize("T", [300, 16384])
def test_scale_and_fold(T):
    x, _, _ = _inputs(T, seed=4)
    alpha = torch.rand(E, device="cuda")
    scale, fold = torch.empty(E, device="cuda"), torch.empty(E, device="cuda")
    scale_and_fold(_token_scale(x), alpha, scale, fold)
    g = x.float().abs().amax() / _MAX
    torch.testing.assert_close(scale, g.expand(E), rtol=1e-6, atol=0)
    torch.testing.assert_close(fold, alpha * g, rtol=1e-6, atol=0)


@pytest.mark.parametrize("T", [40, 2048])
def test_one_fused_launch_per_call(moe, T):
    """A prepared layer call is the scale-and-fold kernel and the wrapper's MoE kernel(s), nothing else."""
    x, ids, tw = _inputs(T, seed=7)
    ts = _token_scale(x)
    moe(1, x, ids, tw, ts)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        moe(1, x, ids, tw, ts)
        torch.cuda.synchronize()
    names = [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    assert names[0] == "_scale_and_fold_kernel" and all("MoE" in n for n in names[1:]), names


def test_graph_replay_on_new_inputs(layers, moe):
    x, ids, tw = _inputs(256, seed=1)
    ts = _token_scale(x)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = moe(0, x, ids, tw, ts)
    for seed, gain in ((5, 3.0), (6, 0.25)):
        x2, ids2, tw2 = _inputs(256, seed=seed)
        x.copy_(x2 * gain)
        ids.copy_(ids2)
        tw.copy_(tw2)
        ts.copy_(_token_scale(x))
        g.replay()
        torch.cuda.synchronize()
        replayed = out.clone()
        eager = moe(0, x, ids, tw, ts).clone()
        torch.testing.assert_close(
            replayed, eager, rtol=0, atol=8e-3 * gain
        )  # BF16 atomic sum order

    fresh = NvFp4Moe(CFG, 256, "cuda", [layers[0][0]], buckets=[256])
    with pytest.raises(RuntimeError):
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            fresh(0, x, ids, tw, ts)
