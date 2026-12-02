# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The target's SM90 GQA verify split + merge (``kernels/gqa_verify_cute.py``) at Qwen3.6-35B-A3B's geometry.

``gqa_verify_attention`` with the CuTe workspace (append, CuTe split, merge) is compared with an FP32 reference over
the dequantized cache and with the Triton path, on an FP8 HND pool sliced from a multi-layer buffer as the KV cache
manager slices it, with scattered pages, at the full 8-token verify width and narrower ones (the kernel pads to 8
token slots); CUDA-graph replay matches eager bit for bit.
"""

import math

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5_moe.kernels import gqa_verify_cute
from tensorrt_llm._torch.modeling_v2.models.qwen3_5_moe.qwen3_6_35b_a3b_fp8pc__sm_90__tp1.kernels import (  # noqa: E501
    gqa_verify,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="needs an SM90 GPU",
)

NQ, NKV, D, Q_LEN, TPB, OFFSET_DIV = 16, 2, 256, 8, 32, 2
SM_SCALE = 1.0 / math.sqrt(D)


class _Step:
    """One layer's verify step: qkv, a layer pool (layer 1 of 3), scattered block offsets, lengths."""

    def __init__(self, lens: list, seed: int, q_len: int = Q_LEN, kv_scale: float = 0.75):
        self.q_len = q_len
        gen = torch.Generator(device="cuda").manual_seed(seed)
        self.lens = lens
        rows = len(lens)
        pages = [math.ceil(n / TPB) for n in lens]
        total = sum(pages)
        npool = total + 16
        perm = torch.randperm(npool, generator=torch.Generator().manual_seed(seed))[:total].tolist()
        self.block_offsets = torch.zeros(rows, max(pages) + 1, dtype=torch.int32, device="cuda")
        at = 0
        for r, p in enumerate(pages):
            self.block_offsets[r, :p] = (
                torch.tensor(perm[at : at + p], dtype=torch.int32) * OFFSET_DIV
            )
            at += p
        layers = torch.randn(npool, 3, 2, NKV, TPB, D, generator=gen, device="cuda") * 2
        self.pool = layers.to(torch.float8_e4m3fn)[:, 1]
        self.qkv = torch.randn(rows * q_len, (NQ + 2 * NKV) * D, generator=gen, device="cuda").to(
            torch.bfloat16
        )
        self.kv_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
        self.kv_scale = torch.full((1,), kv_scale, dtype=torch.float32, device="cuda")
        self.rows = rows

    def run(self, out: torch.Tensor, cute: bool) -> None:
        splits = gqa_verify.num_splits(self.rows, NKV, out.device)
        ws = (
            None
            if cute
            else gqa_verify.allocate_workspace(NKV * splits, self.q_len * NQ // NKV, D, out.device)
        )
        cws = (
            gqa_verify_cute.allocate_workspace(
                gqa_verify_cute.num_parts(self.rows, out.device), out.device
            )
            if cute
            else None
        )
        gqa_verify.gqa_verify_attention(
            self.qkv, out, self.pool, self.block_offsets, OFFSET_DIV, self.kv_lens, self.q_len, NQ,
            NKV, SM_SCALE, splits, ws, self.kv_scale, self.kv_scale, cute_workspace=cws,
        )  # fmt: skip

    def reference(self) -> torch.Tensor:
        """FP32 attention over the dequantized cache (after the step's K / V are appended)."""
        t = self.q_len
        out = torch.empty(self.rows * t, NQ * D, dtype=torch.float32, device="cuda")
        scale = self.kv_scale.item()
        for r, n in enumerate(self.lens):
            pages = (self.block_offsets[r, : math.ceil(n / TPB)] // OFFSET_DIV).long()
            kv = self.pool[pages].float() * scale
            k = kv[:, 0].permute(1, 0, 2, 3).reshape(NKV, -1, D)[:, :n]
            v = kv[:, 1].permute(1, 0, 2, 3).reshape(NKV, -1, D)[:, :n]
            q = self.qkv[r * t : (r + 1) * t, : NQ * D].float()
            s = torch.einsum("tkgd,knd->tkgn", q.view(t, NKV, NQ // NKV, D), k) * SM_SCALE
            pos = torch.arange(n, device="cuda")
            qpos = n - t + torch.arange(t, device="cuda")
            s = s.masked_fill(pos[None, None, None, :] > qpos[:, None, None, None], float("-inf"))
            o = torch.einsum("tkgn,knd->tkgd", s.softmax(-1), v)
            out[r * t : (r + 1) * t] = o.reshape(t, NQ * D)
        return out


def _lens(rows: int, seed: int) -> list:
    gen = torch.Generator().manual_seed(seed)
    return (torch.randint(Q_LEN, 6000, (rows,), generator=gen)).tolist()


_EDGES = [8, 9, 31, 33, 127, 128, 129, 130, 136, 256, 257, 4095, 20000]


@pytest.mark.parametrize(
    "lens, q_len",
    [
        pytest.param(_lens(1, 1), 8, id="rows1"),
        pytest.param(_lens(8, 8), 8, id="rows8"),
        pytest.param(_lens(44, 44), 8, id="rows44"),
        pytest.param(_lens(200, 200), 8, id="rows200"),
        pytest.param(_EDGES, 8, id="edges"),
        # narrower verify widths: the kernel's padded token slots and the merge's masked store
        pytest.param(_lens(44, 45), 7, id="rows44_q7"),
        pytest.param(_lens(44, 46), 6, id="rows44_q6"),
        pytest.param(_lens(44, 47), 5, id="rows44_q5"),
        pytest.param(_EDGES, 5, id="edges_q5"),
        pytest.param(_lens(16, 48), 1, id="rows16_q1"),
    ],
)
def test_matches_reference_and_triton(lens, q_len):
    step = _Step(lens, seed=len(lens), q_len=q_len)
    assert gqa_verify_cute.supported(step.pool, q_len, NQ, NKV, OFFSET_DIV, step.rows), (
        "the step should take the CuTe path"
    )
    out_cute = torch.full(
        (step.rows * q_len, NQ * D), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    step.run(out_cute, cute=True)
    ref = step.reference()
    err_cute = (out_cute.float() - ref).abs()
    assert not out_cute.isnan().any()
    if gqa_verify.shape_supported(q_len, NQ, NKV, D):
        # BF16 output rounding bounds both paths; the CuTe path rounds Q and P to FP16 (Triton: BF16)
        out_triton = torch.full_like(out_cute, float("nan"))
        step.run(out_triton, cute=False)
        base, factor = (out_triton.float() - ref).abs(), 1.1
    else:
        # the Triton kernels take only power-of-two query rows: bound by the reference's BF16 rounding
        base, factor = (ref.bfloat16().float() - ref).abs(), 2.0
    assert err_cute.max().item() <= base.max().item() * factor + 1e-3
    assert err_cute.mean().item() <= base.mean().item() * factor + 1e-5


def test_graph_replay_is_bitwise_eager():
    step = _Step(_lens(44, 7), seed=7)
    eager = torch.empty(step.rows * Q_LEN, NQ * D, dtype=torch.bfloat16, device="cuda")
    step.run(eager, cute=True)
    splits = gqa_verify.num_splits(step.rows, NKV, eager.device)
    cws = gqa_verify_cute.allocate_workspace(
        gqa_verify_cute.num_parts(step.rows, eager.device), "cuda"
    )
    out = torch.zeros_like(eager)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gqa_verify.gqa_verify_attention(
            step.qkv, out, step.pool, step.block_offsets, OFFSET_DIV, step.kv_lens, Q_LEN, NQ, NKV,
            SM_SCALE, splits, None, step.kv_scale, step.kv_scale, cute_workspace=cws,
        )  # fmt: skip
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


def test_unsupported_steps_fall_back():
    step = _Step([100, 200], seed=3)
    assert not gqa_verify_cute.supported(step.pool, 9, NQ, NKV, OFFSET_DIV, step.rows)  # q_len 9
    assert not gqa_verify_cute.supported(step.pool, Q_LEN, NQ, NKV, 1, step.rows)  # page = entry
    assert not gqa_verify_cute.supported(
        step.pool.to(torch.bfloat16), Q_LEN, NQ, NKV, OFFSET_DIV, 2
    )
    assert not gqa_verify_cute.supported(
        step.pool, Q_LEN, NQ, NKV, OFFSET_DIV, gqa_verify_cute.NR + 1
    )
