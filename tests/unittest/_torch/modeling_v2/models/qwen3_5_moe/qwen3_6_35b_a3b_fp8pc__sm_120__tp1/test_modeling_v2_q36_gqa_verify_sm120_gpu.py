# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The target's SM120 GQA verify split + merge (``kernels/gqa_verify_sm120.py``) at Qwen3.6-35B-A3B's geometry.

``append_kv`` then ``verify_attention`` is compared with an FP32 reference over the dequantized cache and with the
Triton path, on an FP8 HND pool sliced from a multi-layer buffer as the KV cache manager slices it, with scattered
pages whose unwritten tail rows hold e4m3 NaN; repeated CUDA-graph replay matches eager bit for bit and leaves the
merge's per-segment counters zero.
"""

import math

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5_moe.qwen3_6_35b_a3b_fp8pc__sm_120__tp1.kernels import (  # noqa: E501
    gqa_verify,
    gqa_verify_sm120,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="needs an SM12x GPU",
)

NQ, NKV, D, Q_LEN, TPB, OFFSET_DIV = 16, 2, 256, 8, 32, 2
SM_SCALE = 1.0 / math.sqrt(D)


class _Step:
    """One layer's verify step: qkv, a layer pool (layer 1 of 3), scattered block offsets, lengths."""

    def __init__(self, lens: list, seed: int, kv_scale: float = 0.75):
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
        for r, n in enumerate(lens):  # unwritten rows of each last page: e4m3 NaN
            if n % TPB:
                page = int(self.block_offsets[r, (n - 1) // TPB]) // OFFSET_DIV
                self.pool.view(torch.uint8)[page, :, :, n % TPB :, :] = 0x7F
        self.qkv = torch.randn(rows * Q_LEN, (NQ + 2 * NKV) * D, generator=gen, device="cuda").to(
            torch.bfloat16
        )
        self.kv_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
        self.kv_scale = torch.full((1,), kv_scale, dtype=torch.float32, device="cuda")
        self.rows = rows
        self.workspace = gqa_verify_sm120.allocate_workspace(rows, "cuda")

    def run(self, out: torch.Tensor) -> None:
        gqa_verify.append_kv(
            self.qkv, self.pool, self.block_offsets, OFFSET_DIV, self.kv_lens, Q_LEN, NQ, NKV,
            self.kv_scale, True,
        )  # fmt: skip
        gqa_verify_sm120.verify_attention(
            self.qkv, out, self.pool, self.block_offsets, self.kv_lens, self.kv_scale, SM_SCALE,
            self.workspace, True,
        )  # fmt: skip

    def run_triton(self, out: torch.Tensor) -> None:
        splits = gqa_verify.num_splits(self.rows, NKV, out.device)
        ws = gqa_verify.allocate_workspace(NKV * splits, Q_LEN * NQ // NKV, D, out.device)
        gqa_verify.gqa_verify_attention(
            self.qkv, out, self.pool, self.block_offsets, OFFSET_DIV, self.kv_lens, Q_LEN, NQ, NKV,
            SM_SCALE, splits, ws, self.kv_scale, self.kv_scale,
        )  # fmt: skip

    def reference(self) -> torch.Tensor:
        """FP32 attention over the dequantized cache (after the step's K / V are appended)."""
        t = Q_LEN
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
    "lens",
    [
        pytest.param(_lens(1, 1), id="rows1"),
        pytest.param([8], id="one_page"),
        pytest.param(_lens(8, 8), id="rows8"),
        pytest.param(_lens(44, 44), id="rows44"),
        pytest.param(_lens(200, 200), id="rows200"),
        pytest.param(_EDGES, id="edges"),
    ],
)
def test_matches_reference_and_triton(lens):
    step = _Step(lens, seed=len(lens))
    assert gqa_verify_sm120.supported(step.pool, Q_LEN, NQ, NKV, OFFSET_DIV, step.rows), (
        "the step should take the SM120 path"
    )
    out = torch.full((step.rows * Q_LEN, NQ * D), float("nan"), dtype=torch.bfloat16, device="cuda")
    step.run(out)
    ref = step.reference()
    err = (out.float() - ref).abs()
    assert not out.isnan().any()
    out_triton = torch.full_like(out, float("nan"))
    step.run_triton(out_triton)
    # Triton sits at the output's BF16 rounding; BF16 P operands and BF16 split partials add about one rounding more
    floor = (ref.bfloat16().float() - ref).abs()
    assert err.max().item() <= (out_triton.float() - ref).abs().max().item() * 2.5 + 1e-3
    assert err.mean().item() <= floor.mean().item() * 2.5 + 1e-5


def test_graph_replay_is_bitwise_eager():
    step = _Step(_lens(44, 7), seed=7)
    eager = torch.empty(step.rows * Q_LEN, NQ * D, dtype=torch.bfloat16, device="cuda")
    step.run(eager)
    out = torch.zeros_like(eager)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gqa_verify_sm120.verify_attention(
            step.qkv, out, step.pool, step.block_offsets, step.kv_lens, step.kv_scale, SM_SCALE,
            step.workspace, True,
        )  # fmt: skip
    for _ in range(3):
        out.zero_()
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)
    assert not step.workspace[2].any(), "the merge must leave its per-segment counters zero"


def test_unsupported_steps_fall_back():
    step = _Step([100, 200], seed=3)
    assert not gqa_verify_sm120.supported(step.pool, 7, NQ, NKV, OFFSET_DIV, step.rows)  # q_len 7
    assert not gqa_verify_sm120.supported(step.pool, Q_LEN, NQ, NKV, 1, step.rows)  # page = entry
    assert not gqa_verify_sm120.supported(
        step.pool.to(torch.bfloat16), Q_LEN, NQ, NKV, OFFSET_DIV, 2
    )
    assert not gqa_verify_sm120.supported(
        step.pool, Q_LEN, NQ, NKV, OFFSET_DIV, gqa_verify_sm120.MAX_ROWS + 1
    )
