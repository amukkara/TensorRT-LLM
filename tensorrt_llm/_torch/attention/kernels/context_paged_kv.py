# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Context-phase KV append and page list for a paged 16-bit KV cache (HND pages), in one launch.

The first ``num_tokens`` programs copy the K and V of one context token from the packed QKV
input into its page; the next ``num_seqs`` programs write the pages of one sequence, in order,
to a flat page list (the CSR ``indices`` of a paged-attention kernel). Every length and page
comes from device tensors, so nothing waits on the host.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.attention.kernels.gqa_verify_split_kv import _use_pdl
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

MAX_SEQS_POW2 = 64
"""Sequences the in-kernel prefix sums cover without recompiling (a larger batch compiles once
per power of two)."""
PAGE_CHUNK = 256
"""Pages a page-list program writes per iteration."""


@triton.jit(do_not_specialize=["num_tokens", "num_seqs"])
def _append_and_page_list_kernel(
    qkv_ptr,
    qkv_tok_stride,
    pool_ptr,
    pool_page_stride,
    pool_kv_stride,
    pool_head_stride,
    pool_slot_stride,
    offsets_ptr,
    offsets_row_stride,
    q_lens_ptr,
    kv_lens_ptr,
    page_list_ptr,
    num_tokens,
    num_seqs,
    K_COL: tl.constexpr,
    V_COL: tl.constexpr,
    OFFSET_DIV: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_KV_HEADS: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    SEQS_POW2: tl.constexpr,
    PAGE_CHUNK: tl.constexpr,
    PDL: tl.constexpr = False,
):
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        gdc_wait_with_memory_clobber()
    pid = tl.program_id(0)
    seqs = tl.arange(0, SEQS_POW2)
    seq_mask = seqs < num_seqs
    if pid < num_tokens:
        # Token pid belongs to the sequence whose query span [start, start + q_len) contains it.
        q_lens = tl.load(q_lens_ptr + seqs, mask=seq_mask, other=0)
        q_ends = tl.cumsum(q_lens, 0)
        seq = tl.sum((q_ends <= pid).to(tl.int32), 0)
        q_end = tl.sum(tl.where(seqs == seq, q_ends, 0), 0)
        # The new tokens are the last q_len of the sequence's KV.
        pos = tl.load(kv_lens_ptr + seq) - (q_end - pid)
        entry = tl.load(
            offsets_ptr + seq.to(tl.int64) * offsets_row_stride + pos // TOKENS_PER_BLOCK
        )
        page = (entry // OFFSET_DIV).to(tl.int64)
        heads = tl.arange(0, BLOCK_KV_HEADS)
        dims = tl.arange(0, HEAD_DIM)
        mask = heads[:, None] < NUM_KV_HEADS
        src = (
            qkv_ptr + pid.to(tl.int64) * qkv_tok_stride + heads[:, None] * HEAD_DIM + dims[None, :]
        )
        dst = (
            pool_ptr
            + page * pool_page_stride
            + heads[:, None] * pool_head_stride
            + (pos % TOKENS_PER_BLOCK) * pool_slot_stride
            + dims[None, :]
        )
        tl.store(dst, tl.load(src + K_COL, mask=mask), mask=mask)
        tl.store(dst + pool_kv_stride, tl.load(src + V_COL, mask=mask), mask=mask)
    else:
        seq = pid - num_tokens
        kv_lens = tl.load(kv_lens_ptr + seqs, mask=seq_mask, other=0)
        pages = (kv_lens + TOKENS_PER_BLOCK - 1) // TOKENS_PER_BLOCK
        start = tl.sum(tl.where(seqs < seq, pages, 0), 0)
        count = tl.sum(tl.where(seqs == seq, pages, 0), 0)
        chunk = tl.arange(0, PAGE_CHUNK)
        row = offsets_ptr + seq.to(tl.int64) * offsets_row_stride
        for c in range(0, count, PAGE_CHUNK):
            idx = c + chunk
            m = idx < count
            entry = tl.load(row + idx, mask=m, other=0)
            tl.store(page_list_ptr + start + idx, entry // OFFSET_DIV, mask=m)


def append_context_kv_and_page_list(
    qkv: torch.Tensor,
    pool: torch.Tensor,
    block_offsets: torch.Tensor,
    offset_div: int,
    q_lens: torch.Tensor,
    kv_lens: torch.Tensor,
    page_list: torch.Tensor,
    num_tokens: int,
    num_seqs: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> None:
    """Write the context tokens' K / V to their pages and the sequences' pages to ``page_list``.

    Args:
        qkv: Packed QKV of the context tokens, [num_tokens, (num_heads + 2 * num_kv_heads) * head_dim],
            sequences back to back.
        pool: The layer's KV pool, [pages, 2, num_kv_heads, tokens_per_block, head_dim] (HND).
        block_offsets: K entries of the sequences' block tables, [num_seqs, max_blocks]; an entry is
            a page of ``pool`` times ``offset_div``.
        q_lens: New tokens per sequence, [num_seqs] int32 (device).
        kv_lens: KV tokens per sequence after the append, [num_seqs] int32 (device).
        page_list: Output, at least the sequences' total page count of int32.
    """
    tokens_per_block = pool.shape[3]
    pdl = {"PDL": True, "launch_pdl": True} if _use_pdl(qkv.device.index or 0) else {}
    _append_and_page_list_kernel[(num_tokens + num_seqs,)](
        qkv, qkv.stride(0), pool, pool.stride(0), pool.stride(1), pool.stride(2), pool.stride(3),
        block_offsets, block_offsets.stride(0), q_lens, kv_lens, page_list, num_tokens, num_seqs,
        K_COL=num_heads * head_dim, V_COL=(num_heads + num_kv_heads) * head_dim,
        OFFSET_DIV=offset_div, NUM_KV_HEADS=num_kv_heads, HEAD_DIM=head_dim,
        BLOCK_KV_HEADS=triton.next_power_of_2(num_kv_heads), TOKENS_PER_BLOCK=tokens_per_block,
        SEQS_POW2=max(MAX_SEQS_POW2, triton.next_power_of_2(num_seqs)), PAGE_CHUNK=PAGE_CHUNK,
        **pdl,
    )  # fmt: skip
