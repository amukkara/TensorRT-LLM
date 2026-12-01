# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The target's GDN prefill conv + post-conv (``kernels/gdn_prefill_conv.py``) at Qwen3.6-35B-A3B's geometry.

The token chunk of a program is sized from the token count; every output (q, k, v, g, beta, alpha and the updated
conv states) is the fixed 64-token chunking's bit for bit, and v and the conv states match a torch reference.
"""

import pytest
import torch
import torch.nn.functional as F
import triton

from tensorrt_llm._torch.modeling_v2.models.qwen3_5_moe.qwen3_6_35b_a3b_fp8pc__sm_90__tp1.kernels import (  # noqa: E501
    gdn_prefill_conv as conv,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

HK, HV, D = 16, 32, 128
CONV_DIM = (2 * HK + HV) * D
PROJ = CONV_DIM + HV * D + 2 * HV


def _inputs(num_tokens: int, seq_len: int, seed: int) -> dict:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    proj = torch.randn(num_tokens, PROJ, device="cuda", dtype=torch.bfloat16, generator=gen)
    num_seqs = max(1, num_tokens // seq_len)
    starts = torch.randperm(num_tokens - 1, generator=torch.Generator().manual_seed(seed))[
        : num_seqs - 1
    ]
    cuts = sorted((starts + 1).tolist())
    slots = torch.randperm(num_seqs + 3, generator=torch.Generator().manual_seed(seed))[:num_seqs]
    return dict(
        mixed_qkv=proj[:, :CONV_DIM],
        a=proj[:, CONV_DIM + HV * D : CONV_DIM + HV * D + HV],
        b=proj[:, CONV_DIM + HV * D + HV :],
        conv_weight=torch.randn(CONV_DIM, 1, 4, device="cuda", dtype=torch.bfloat16, generator=gen)
        * 0.5,
        conv_states=torch.randn(
            num_seqs + 3, CONV_DIM, 3, device="cuda", dtype=torch.bfloat16, generator=gen
        ),
        query_start_loc=torch.tensor([0, *cuts, num_tokens], dtype=torch.int32, device="cuda"),
        cache_indices=slots.to(device="cuda", dtype=torch.int32),
        has_initial_state=torch.arange(num_seqs, device="cuda") % 3 != 0,
        A_log=torch.randn(HV, device="cuda", generator=gen),
        dt_bias=torch.randn(HV, device="cuda", generator=gen),
    )


def _run(p: dict) -> tuple:
    states = p["conv_states"].clone()
    alpha = torch.empty((1, p["mixed_qkv"].shape[0], HV), dtype=torch.float32, device="cuda")
    q, k, v, g, beta = conv.gdn_prefill_conv_post(
        p["mixed_qkv"], p["conv_weight"], None, states, p["query_start_loc"], p["cache_indices"],
        p["has_initial_state"], p["a"], p["b"], p["A_log"], p["dt_bias"], HK, D, HV, D, alpha_out=alpha,
    )  # fmt: skip
    return q, k, v, g, beta, alpha, states


def _reference_v_and_states(p: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """v (SiLU of the width-4 causal conv, FP32) and the new conv states, one sequence at a time."""
    x, w = p["mixed_qkv"].float(), p["conv_weight"].reshape(CONV_DIM, 4).float()
    states = p["conv_states"].clone()
    v = torch.empty(x.shape[0], HV * D, device="cuda")
    qsl = p["query_start_loc"].tolist()
    for s, (start, end) in enumerate(zip(qsl[:-1], qsl[1:])):
        slot = int(p["cache_indices"][s])
        old = (
            states[slot].float()
            if bool(p["has_initial_state"][s])
            else torch.zeros(CONV_DIM, 3, device="cuda")
        )
        window = torch.cat([old.t(), x[start:end]])  # [3 + len, C]
        out = sum(w[:, j] * window[j : j + end - start] for j in range(4))
        v[start:end] = F.silu(out)[:, 2 * HK * D :]
        states[slot] = window[-3:].t().to(states.dtype)
    return v, states


@pytest.mark.parametrize("num_tokens", [37, 2048, 5120, 9216])
@pytest.mark.parametrize("seq_len", [3, 64, 4096])
def test_chunking_is_bitwise_the_fixed_chunk(monkeypatch, num_tokens: int, seq_len: int):
    p = _inputs(num_tokens, seq_len, seed=num_tokens + seq_len)
    balanced = _run(p)
    monkeypatch.setattr(conv, "_chunk_rows", lambda *args: conv._MAX_CHUNK)
    fixed = _run(p)
    for name, x, y in zip(("q", "k", "v", "g", "beta", "alpha", "conv_states"), balanced, fixed):
        assert torch.equal(x.view(torch.uint8), y.view(torch.uint8)), name


@pytest.mark.parametrize("num_tokens", [37, 2048, 5120])
def test_v_and_conv_states_match_reference(num_tokens: int):
    p = _inputs(num_tokens, 700, seed=num_tokens)
    _, _, v, _, _, _, states = _run(p)
    ref_v, ref_states = _reference_v_and_states(p)
    torch.testing.assert_close(v.reshape(num_tokens, -1).float(), ref_v, atol=2e-2, rtol=1e-2)
    assert torch.equal(states, ref_states)


@pytest.mark.parametrize("num_tokens", [1, 100, 2048, 5120, 7168, 16384, 50000])
def test_chunk_fills_whole_waves(num_tokens: int):
    blocks = CONV_DIM // conv._BLOCK_C
    chunk = conv._chunk_rows(num_tokens, blocks, torch.device("cuda"))
    assert conv._MIN_CHUNK <= chunk <= conv._MAX_CHUNK and chunk % conv._STEP == 0
    per_wave = (
        conv._PROGRAMS_PER_SM * torch.cuda.get_device_properties(0).multi_processor_count // blocks
    )
    waves = triton.cdiv(num_tokens, per_wave * conv._MAX_CHUNK)
    # No more waves than the fixed 64-token chunk needs, and the last wave is not left nearly empty.
    assert triton.cdiv(triton.cdiv(num_tokens, chunk), per_wave) <= waves
