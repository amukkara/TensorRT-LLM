# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DFlash FP8 drafter attention on SM90 (``speculative/dflash_fp8_attention.py``).

The quantizing paged append must store exactly ``(x * inv_scale).to(e4m3)`` and nothing else. The attention kernel
quantizes Q to FP8 per query row (scale amax / 448); it is compared with an FP32 reference over the dequantized cache
and the same per-row FP8 Q, on a pool sliced from a multi-layer buffer with scattered pages and NaN bytes past each
request's length, for sliding-window and full layers. With Q rows the FP8 quantization keeps exactly, it must match
the reference over the BF16 Q. The in-kernel merge folds the parts of a split request in a fixed order: repeated
launches and CUDA-graph replay of an append -> attend chain match eager bit for bit.
"""

import math

import pytest
import torch

from tensorrt_llm._torch.speculative import dflash_fp8_attention as fp8_attn

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="needs an SM90 GPU",
)

NQ, NKV, D, BLK, PS = 32, 8, 128, 8, 32


class _Cache:
    """A layer pool (layer 1 of 3, as the private arena slices it), scattered pages, block queries."""

    def __init__(self, lens: list, seed: int, scale: float = 0.5):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        self.lens = lens
        rows = len(lens)
        pages = [math.ceil(n / PS) for n in lens]
        npool = sum(pages) + 16
        perm = torch.randperm(npool, generator=torch.Generator().manual_seed(seed)).tolist()
        self.table = torch.zeros(rows, max(pages) + 2, dtype=torch.int32, device="cuda")
        at = 0
        for r, p in enumerate(pages):
            self.table[r, :p] = torch.tensor(perm[at : at + p], dtype=torch.int32)
            at += p
        layers = torch.randn(npool, 3, 2, NKV, PS, D, generator=gen, device="cuda") * 2
        self.pool = layers.to(torch.float8_e4m3fn)[:, 1]
        raw = self.pool.view(torch.uint8)
        for r, n in enumerate(lens):
            if n % PS:  # e4m3 NaN past the length, in the request's last page
                raw[int(self.table[r, n // PS]), :, :, n % PS :] = 0x7F
        q = torch.randn(rows, BLK, NQ, D, generator=gen, device="cuda")
        # per query row ranges, so the per-row FP8 scales differ
        q = q * torch.rand(rows, BLK, NQ, 1, generator=gen, device="cuda") * 4
        self.q = q.to(torch.bfloat16)
        self.kv_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
        self.scale = torch.full((1,), scale, dtype=torch.float32, device="cuda")

    def make_q_exact(self):
        """Q rows of e4m3 values / 64 with amax 448 / 64: the kernel's per-row FP8 quantization keeps them exactly."""
        v = (self.q.float() * 60).to(torch.float8_e4m3fn).float()
        v[..., 0] = 448.0
        self.q = (v / 64).to(torch.bfloat16)

    def reference(self, window: int, fp8_q: bool = True) -> torch.Tensor:
        out = torch.empty(len(self.lens), BLK, NQ, D, dtype=torch.float32, device="cuda")
        for r, n in enumerate(self.lens):
            kv = self.pool[self.table[r, : math.ceil(n / PS)].long()].float() * self.scale.item()
            k = kv[:, 0].permute(1, 0, 2, 3).reshape(NKV, -1, D)[:, :n]
            v = kv[:, 1].permute(1, 0, 2, 3).reshape(NKV, -1, D)[:, :n]
            q = _q_fp8(self.q[r]) if fp8_q else self.q[r].float()
            q = q.view(BLK, NKV, NQ // NKV, D)
            s = torch.einsum("tkgd,knd->tkgn", q, k) * D**-0.5
            if window > 0:
                pos = torch.arange(n, device="cuda")
                lo = n - BLK + torch.arange(BLK, device="cuda") - window + 1
                s = s.masked_fill(pos[None, None, None, :] < lo[:, None, None, None], float("-inf"))
            out[r] = torch.einsum("tkgn,knd->tkgd", s.softmax(-1), v).reshape(BLK, NQ, D)
        return out


def _q_fp8(q: torch.Tensor) -> torch.Tensor:
    """Q as the kernel uses it: each [head_dim] row scaled by 448 / amax, rounded to e4m3, scaled back."""
    amax = q.float().abs().amax(-1, keepdim=True)
    amax = torch.where(amax > 0, amax, torch.ones_like(amax))
    # a correctly rounded 448 / amax, as the kernel computes it (``448.0 / amax`` is reciprocal(amax) * 448, which
    # can differ by an ulp and move e4m3 roundings)
    inv = torch.full_like(amax, 448.0) / amax
    return (q.float() * inv).to(torch.float8_e4m3fn).float() * (amax * (1.0 / 448.0))


def _assert_close(out: torch.Tensor, ref: torch.Tensor):
    """P is rounded to FP16 and the output to BF16: bound by the reference's own BF16 rounding."""
    assert not out.isnan().any()
    err = (out.float() - ref).abs()
    base = (ref.bfloat16().float() - ref).abs()
    assert err.max().item() <= base.max().item() * 2 + 1e-3
    assert err.mean().item() <= base.mean().item() * 2 + 1e-5


def _lens(rows: int, seed: int) -> list:
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(BLK, 9000, (rows,), generator=gen).tolist()


_EDGES = [
    8,
    9,
    31,
    33,
    127,
    128,
    129,
    136,
    256,
    257,
    2047,
    2048,
    2055,
    2056,
    2057,
    4095,
    4096,
    4104,
    8191,
    20000,
]


_WINDOWS = pytest.mark.parametrize("window", [2048, 4096, 0], ids=["w2048", "w4096", "full"])
_LENS = pytest.mark.parametrize(
    "lens",
    [
        pytest.param(_lens(1, 1), id="rows1"),
        pytest.param(_lens(44, 44), id="rows44"),
        pytest.param(_lens(fp8_attn.MAX_ROWS, 9), id="rows_max"),
        pytest.param(_EDGES, id="edges"),
    ],
)


@_WINDOWS
@_LENS
def test_attend_matches_reference(lens, window):
    c = _Cache(lens, seed=len(lens))
    out = torch.full_like(c.q, float("nan"))
    ws = fp8_attn.allocate_workspace(len(lens), c.q.device)
    fp8_attn.attend(c.q, out, c.pool, c.table, c.kv_lens, c.scale, window, ws)
    _assert_close(out, c.reference(window))


@_WINDOWS
@_LENS
def test_attend_exact_q_matches_bf16_q_reference(lens, window):
    c = _Cache(lens, seed=len(lens), scale=0.25)
    c.make_q_exact()
    out = torch.full_like(c.q, float("nan"))
    ws = fp8_attn.allocate_workspace(len(lens), c.q.device)
    fp8_attn.attend(c.q, out, c.pool, c.table, c.kv_lens, c.scale, window, ws)
    _assert_close(out, c.reference(window, fp8_q=False))


def test_repeated_launches_are_bitwise_equal():
    """Many requests split over several CTAs: the merging CTA varies between launches, the output must not."""
    c = _Cache(_lens(fp8_attn.MAX_ROWS, 7), seed=7)
    ws = fp8_attn.allocate_workspace(fp8_attn.MAX_ROWS, c.q.device)
    first = torch.empty_like(c.q)
    fp8_attn.attend(c.q, first, c.pool, c.table, c.kv_lens, c.scale, 0, ws)
    for _ in range(20):
        out = torch.empty_like(c.q)
        fp8_attn.attend(c.q, out, c.pool, c.table, c.kv_lens, c.scale, 0, ws)
        assert torch.equal(out, first)


def _block_rows(c: _Cache, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    rows = len(c.lens)
    # strided [N, nkv, hd] views, as the drafter's fused qkv output gives them
    k = torch.randn(rows * BLK, NKV + 4, D, generator=gen, device="cuda").to(torch.bfloat16)[
        :, 2 : 2 + NKV
    ]
    v = torch.randn(rows * BLK, NKV, D, generator=gen, device="cuda").to(torch.bfloat16)
    row_idx = torch.arange(rows, device="cuda", dtype=torch.int32).repeat_interleave(BLK)
    pos = (
        (c.kv_lens.view(-1, 1) - BLK + torch.arange(BLK, device="cuda")).reshape(-1).to(torch.int32)
    )
    return k, v, row_idx, pos


def test_append_quantizes_exactly():
    c = _Cache(_lens(44, 3), seed=3)
    k, v, rows, pos = _block_rows(c, 3)
    inv = torch.full((1,), 2.0, device="cuda")
    pool = c.pool.clone()
    fp8_attn.append_fp8(k, v, rows, pos, c.table, pool, inv)
    pages = c.table[rows.long(), (pos // PS).long()].long()
    offs = (pos % PS).long()
    assert torch.equal(
        pool[pages, 0, :, offs].float(), (k.float() * 2).to(torch.float8_e4m3fn).float()
    )
    assert torch.equal(
        pool[pages, 1, :, offs].float(), (v.float() * 2).to(torch.float8_e4m3fn).float()
    )
    pool[pages, :, :, offs] = c.pool[pages, :, :, offs]
    assert torch.equal(pool.view(torch.uint8), c.pool.view(torch.uint8))


def test_graph_replay_is_bitwise_eager():
    c = _Cache(_lens(44, 5), seed=5)
    k, v, rows, pos = _block_rows(c, 5)
    ws = fp8_attn.allocate_workspace(44, c.q.device)
    outs = [torch.empty_like(c.q) for _ in range(3)]

    def step():
        for i, window in enumerate((2048, 4096, 0)):
            fp8_attn.append_fp8(k, v, rows, pos, c.table, c.pool, c.scale)
            fp8_attn.attend(c.q, outs[i], c.pool, c.table, c.kv_lens, c.scale, window, ws)

    step()
    torch.cuda.synchronize()
    eager = [o.clone() for o in outs]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for o in outs:
        o.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert all(torch.equal(a, b) for a, b in zip(outs, eager))


def test_supported_geometry():
    assert fp8_attn.supported(NQ, NKV, D, BLK, PS)
    assert not fp8_attn.supported(NQ, NKV, D, 16, PS)
    assert not fp8_attn.supported(NQ, 4, D, BLK, PS)
    assert not fp8_attn.supported(NQ, NKV, D, BLK, 64)
