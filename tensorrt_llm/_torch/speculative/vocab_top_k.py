# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Row-wise top-k of large `[rows, vocab]` 16-bit logits in two Triton launches.

A value becomes a 16-bit key ordered like the value (sign-magnitude flipped, so -0.0 ranks just
below +0.0); an int32 holds the key above the complement of a position, so the largest int32 is
the largest value, ties to the lower position.

* The first launch reads each row once and keeps every `SUB`-element sub-chunk's maximum as such
  a key, the sub-chunk number as its position.
* The second, one program a row, takes the top-k sub-chunk keys. They name k sub-chunks that
  hold the row's top-k: a value above the k-th sub-chunk maximum lies in a sub-chunk whose
  maximum is above it, and of the values equal to it the lowest positions lie in the
  lowest-numbered sub-chunks with that maximum, which the key's tie order picks first. Those
  sub-chunks, gathered in ascending order so that a gathered position orders like the vocab
  index, give the row's top-k in one ``tl.topk`` of ``k * SUB`` keys.

Values come back sorted in descending order, equal values rank the lower index first, and +0.0
ranks above -0.0: FlashInfer's filtered top-k with ``TopKTieBreak.SMALL`` bit for bit, and a
result ``torch.topk`` may return. The input must hold no NaN. No host synchronization, so a call
can be captured in a CUDA graph.
"""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl

SUB = 256
SUBS_PER_PROGRAM = 16
NUM_WARPS = 4
SELECT_NUM_WARPS = 8


@triton.jit
def _order_key(bits):
    """int32 key of 16-bit float bits (int16 widened to int32), ordered like the values."""
    return tl.where(bits < 0, bits ^ 0x7FFF, bits)


@triton.jit
def _sub_max_kernel(
    x_ptr, row_stride, n_cols, keys_ptr, n_subs, SUBS: tl.constexpr, SUB: tl.constexpr
):
    row = tl.program_id(0)
    s = tl.program_id(1) * SUBS + tl.arange(0, SUBS)
    offs = s[:, None] * SUB + tl.arange(0, SUB)[None, :]
    bits = tl.load(x_ptr + row.to(tl.int64) * row_stride + offs, mask=offs < n_cols, other=0)
    key = _order_key(bits.to(tl.int16, bitcast=True).to(tl.int32))
    sub_max = tl.max(tl.where(offs < n_cols, key, -32769), 1)
    tl.store(keys_ptr + row * n_subs + s, (sub_max << 16) | (0xFFFF - s), mask=s < n_subs)


@triton.jit
def _select_kernel(
    x_ptr,
    row_stride,
    n_cols,
    keys_ptr,
    n_subs,
    values_ptr,
    ids_ptr,
    K: tl.constexpr,
    SUB: tl.constexpr,
    SUBS_POW2: tl.constexpr,
):
    row = tl.program_id(0)
    i = tl.arange(0, SUBS_POW2)
    sub_keys = tl.load(keys_ptr + row * n_subs + i, mask=i < n_subs, other=-2147483648)
    subs = tl.sort(0xFFFF - (tl.topk(sub_keys, K) & 0xFFFF))  # ascending sub-chunk numbers
    offs = subs[:, None] * SUB + tl.arange(0, SUB)[None, :]
    row_ptr = x_ptr + row.to(tl.int64) * row_stride
    bits = tl.load(row_ptr + offs, mask=offs < n_cols, other=0)
    pos = tl.arange(0, K)[:, None] * SUB + tl.arange(0, SUB)[None, :]
    key = (_order_key(bits.to(tl.int16, bitcast=True).to(tl.int32)) << 16) | (0xFFFF - pos)
    top = tl.topk(tl.reshape(tl.where(offs < n_cols, key, -2147483648), [K * SUB]), K)
    p = 0xFFFF - (top & 0xFFFF)
    sub_of_p = tl.sum(
        tl.where(tl.arange(0, K)[None, :] == (p // SUB)[:, None], subs[None, :], 0), 1
    )
    ids = sub_of_p * SUB + p % SUB
    j = tl.arange(0, K)
    tl.store(ids_ptr + row * K + j, ids.to(tl.int64))
    tl.store(values_ptr + row * K + j, tl.load(row_ptr + ids))


def _tile_k(k: int) -> int:
    """The kernels' k: a power of two of at least 2 (``tl.topk`` and ``tl.sort`` need a tile)."""
    return max(2, triton.next_power_of_2(k))


def eligible(logits: torch.Tensor, k: int) -> bool:
    """Whether :func:`vocab_top_k` takes `logits` (any shape, top-k over the last dimension)."""
    n = logits.shape[-1] if logits.dim() else 0
    k_pow2 = _tile_k(k)
    return (
        logits.is_cuda
        and logits.dtype in (torch.bfloat16, torch.float16)
        and logits.dim() >= 2
        and logits.stride(-1) == 1
        and logits.numel() > 0
        and 1 <= k
        and k_pow2 * SUB <= 1 << 16
        and k_pow2 <= triton.cdiv(n, SUB) < 1 << 16
    )


def vocab_top_k(logits: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """``torch.topk(logits, k, dim=-1)`` (values, int64 ids) for `eligible` inputs; see the module."""
    n = logits.shape[-1]
    rows_view = logits.reshape(-1, n)
    rows = rows_view.shape[0]
    k_pow2 = _tile_k(k)
    n_subs = triton.cdiv(n, SUB)
    keys = torch.empty((rows, n_subs), dtype=torch.int32, device=logits.device)
    values = torch.empty((rows, k_pow2), dtype=logits.dtype, device=logits.device)
    ids = torch.empty((rows, k_pow2), dtype=torch.int64, device=logits.device)
    _sub_max_kernel[(rows, triton.cdiv(n_subs, SUBS_PER_PROGRAM))](
        rows_view, rows_view.stride(0), n, keys, n_subs,
        SUBS=SUBS_PER_PROGRAM, SUB=SUB, num_warps=NUM_WARPS,
    )  # fmt: skip
    _select_kernel[(rows,)](
        rows_view, rows_view.stride(0), n, keys, n_subs, values, ids,
        K=k_pow2, SUB=SUB, SUBS_POW2=triton.next_power_of_2(n_subs), num_warps=SELECT_NUM_WARPS,
    )  # fmt: skip
    out_shape = (*logits.shape[:-1], k)
    return values[:, :k].reshape(out_shape), ids[:, :k].reshape(out_shape)
