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
"""Split-KV GQA attention for uniform multi-token generation over a paged BF16 / FP16 or FP8 KV cache.

A generation step of ``q_len`` query tokens per request (linear speculative verification, or
``q_len == 1`` decode) attends the request's cache causally: query token ``j`` sees positions up
to ``kv_len - q_len + j``. Three launches:

* ``_append_kv_kernel`` writes the step's K / V rows into their pages;
* ``_split_attn_kernel``: one program per (KV split, KV head) packs the ``q_len * group`` query
  rows of one request that share the KV head into one tile and streams its split of that
  request's cache;
* ``_merge_kernel`` joins a request's splits by their base-2 log-sum-exp, one program per few
  query rows.

Splits are balanced by length: the batch's KV pages are cut into chunks of one size, about
``target`` of them per KV head, and a request gets as many splits as its pages fill chunks, so a
long request no longer sets the kernel's tail. Each program finds its request and chunk from
``kv_lens`` on the device (a prefix sum over the batch's requests).

Every length and page index is read on the device (``kv_lens`` and the block-offset table), and
the program count depends only on the batch shape, so a step can be captured in a CUDA graph and
needs no host-side planning. The program count and the request count are runtime kernel arguments:
a batch shape the graph warmup did not see (an eager mixed batch) compiles nothing new.

An FP8 (e4m3) pool holds K / V times ``kv_scale_orig_quant``, as TRT-LLM's own kernels write it. The
split kernel widens each K / V tile to the query dtype for the 16-bit MMAs, and folds the shared
dequantization scale ``kv_scale_quant_orig`` into the softmax scale (K) and the partial output (V).
"""

from __future__ import annotations

import functools
from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

from ...kernels.pdl import gdc_wait_with_memory_clobber

LOG2E = 1.4426950408889634

MERGE_BLOCK_M = 4
MERGE_NUM_WARPS = 4
BLOCK_N = 32
NUM_WARPS = 8
NUM_STAGES = {9: 3, 12: 2}
"""Pipeline stages of the split kernel by SM major version; 2 fits SM12x's 100 KB of shared memory
per SM. 16 query / 2 KV heads, head_dim 256, q_len 8, 32-token pages, length-balanced splits:
H100 NVL, 16 requests at 2.7k-13k (mean 5.7k) cached tokens, 87 us (XQA's HMMA spec-dec kernel:
352 us at ~5k tokens); RTX PRO 6000, 32 requests at 2.3k-12.6k (p50 4.5k), 226 us against a 167 us
KV read (TRT-LLM XQA in serving: 409 us)."""
FP8_BLOCK_N = 64
FP8_NUM_STAGES = {9: 2, 12: 3}
"""Split-kernel tile for an FP8 pool: a 64-token tile fills the shared memory a 32-token 16-bit tile
does. Same H100 shapes, graph-replayed append + split + merge at 16 / 32 / 48 / 64 requests: 90 / 124 /
193 / 253 us against 92 / 131 / 201 / 263 us with the BF16 pool (widening the tiles for the 16-bit
MMAs, not the KV read, bounds the FP8 kernel)."""
PROGRAMS_PER_SM = {9: 2, 12: 2}
"""Split programs per SM the split target aims for, by SM major version.

RTX PRO 6000 (SM120), FP8 pool, serving lengths (mean 4.2k-4.9k cached tokens), graph-replayed append + split + merge
at 32 / 48 / 64 requests: 144 / 243 / 306 us with 2 programs per SM, 8 warps and 3 stages of 64-token tiles, against
211 / 386 / 517 us at 1 program per SM, 4 warps and 2 stages (KV read at 1.4 TB/s: 99 / 173 / 216 us)."""
MAX_ROWS_POW2 = 64
"""Requests the in-kernel prefix sum covers without recompiling (a larger batch compiles once per
power of two)."""


@triton.jit
def _append_kv_kernel(
    qkv_ptr,
    qkv_tok_stride,
    pool_ptr,
    pool_page_stride,
    pool_kv_stride,
    pool_head_stride,
    pool_slot_stride,
    offsets_ptr,
    offsets_row_stride,
    kv_lens_ptr,
    kv_scale_orig_quant_ptr,
    q_out_ptr,
    K_COL: tl.constexpr,
    V_COL: tl.constexpr,
    OFFSET_DIV: tl.constexpr,
    Q_LEN: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_KV_HEADS: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    KV_FP8: tl.constexpr = False,
    PDL: tl.constexpr = False,
    BLOCK_Q_HEADS: tl.constexpr = 0,
):
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        gdc_wait_with_memory_clobber()
    # With BLOCK_Q_HEADS > 0, program t also copies token t's K_COL / HEAD_DIM query heads to row t of
    # the contiguous [tokens, K_COL] q_out.
    if BLOCK_Q_HEADS > 0:
        q_heads = tl.arange(0, BLOCK_Q_HEADS)
        q_dims = tl.arange(0, HEAD_DIM)
        q_mask = q_heads[:, None] * HEAD_DIM < K_COL
        q_offs = q_heads[:, None] * HEAD_DIM + q_dims[None, :]
        t_q = tl.program_id(0).to(tl.int64)
        q = tl.load(qkv_ptr + t_q * qkv_tok_stride + q_offs, mask=q_mask)
        tl.store(q_out_ptr + t_q * K_COL + q_offs, q, mask=q_mask)
    # Program t writes token t = row * Q_LEN + j at position kv_len - Q_LEN + j of its row.
    t = tl.program_id(0)
    row = t // Q_LEN
    pos = tl.load(kv_lens_ptr + row) - Q_LEN + t % Q_LEN
    entry = tl.load(offsets_ptr + row.to(tl.int64) * offsets_row_stride + pos // TOKENS_PER_BLOCK)
    page = (entry // OFFSET_DIV).to(tl.int64)
    heads = tl.arange(0, BLOCK_KV_HEADS)
    dims = tl.arange(0, HEAD_DIM)
    mask = heads[:, None] < NUM_KV_HEADS
    src = qkv_ptr + t.to(tl.int64) * qkv_tok_stride + heads[:, None] * HEAD_DIM + dims[None, :]
    dst = (
        pool_ptr
        + page * pool_page_stride
        + heads[:, None] * pool_head_stride
        + (pos % TOKENS_PER_BLOCK) * pool_slot_stride
        + dims[None, :]
    )
    k = tl.load(src + K_COL, mask=mask)
    v = tl.load(src + V_COL, mask=mask)
    if KV_FP8:
        scale = tl.load(kv_scale_orig_quant_ptr)
        k = (k.to(tl.float32) * scale).to(pool_ptr.dtype.element_ty)
        v = (v.to(tl.float32) * scale).to(pool_ptr.dtype.element_ty)
    tl.store(dst, k, mask=mask)
    tl.store(dst + pool_kv_stride, v, mask=mask)


# The split count follows the batch's row count; a constexpr would compile a kernel for every new
# count in the middle of serving (eager mixed batches see counts the graph warmup did not).
@triton.jit
def _locate_split(kv_lens_ptr, rows, target, BLOCK_N: tl.constexpr, ROWS_POW2: tl.constexpr):
    """The batch's split layout: per request (index ``r``) its KV length, its split count and the
    end of its splits in the program order (an inclusive prefix sum), and the chunk size in blocks
    of ``BLOCK_N``. About ``target`` chunks cover the batch; a request has at least one split."""
    r = tl.arange(0, ROWS_POW2)
    lens = tl.load(kv_lens_ptr + r, mask=r < rows, other=0)
    blocks = tl.cdiv(lens, BLOCK_N)
    chunk = tl.maximum(tl.cdiv(tl.sum(blocks), target), 1)
    nsplit = tl.cdiv(blocks, chunk)
    return r, lens, nsplit, tl.cumsum(nsplit, 0), chunk


# The program count follows the batch's row count; a constexpr would compile a kernel for every new
# count in the middle of serving (eager mixed batches see counts the graph warmup did not).
@triton.jit(do_not_specialize=["rows", "target", "splits"])
def _split_attn_kernel(
    qkv_ptr,
    qkv_tok_stride,
    pool_ptr,
    pool_page_stride,
    pool_kv_stride,
    pool_head_stride,
    pool_slot_stride,
    offsets_ptr,
    offsets_row_stride,
    kv_lens_ptr,
    o_part_ptr,
    lse_part_ptr,
    kv_scale_quant_orig_ptr,
    qk_scale_log2,
    rows,
    target,
    splits,
    OFFSET_DIV: tl.constexpr,
    Q_LEN: tl.constexpr,
    GROUP: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROWS_POW2: tl.constexpr,
    KV_FP8: tl.constexpr = False,
    PDL: tl.constexpr = False,
):
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        gdc_wait_with_memory_clobber()
    split = tl.program_id(0)
    kvh = tl.program_id(1)
    M: tl.constexpr = Q_LEN * GROUP

    # This program's request and chunk; programs past the batch's last split exit.
    r, lens, nsplit, split_end, chunk = _locate_split(kv_lens_ptr, rows, target, BLOCK_N, ROWS_POW2)
    row = tl.sum((split_end <= split).to(tl.int32))
    if row >= rows:
        return
    is_row = r == row
    kv_len = tl.sum(tl.where(is_row, lens, 0))
    start = (split - tl.sum(tl.where(is_row, split_end - nsplit, 0))) * chunk * BLOCK_N
    end = tl.minimum(kv_len, start + chunk * BLOCK_N)

    # Row m of the tile is query token m // GROUP of head kvh * GROUP + m % GROUP.
    m_idx = tl.arange(0, M)
    tok = m_idx // GROUP
    dims = tl.arange(0, HEAD_DIM)
    q_offs = (row * Q_LEN + tok)[:, None].to(tl.int64) * qkv_tok_stride + (
        kvh * GROUP + m_idx % GROUP
    )[:, None] * HEAD_DIM
    q = tl.load(qkv_ptr + q_offs + dims[None, :])
    q_pos = kv_len - Q_LEN + tok
    kv_scale = tl.load(kv_scale_quant_orig_ptr) if KV_FP8 else 1.0
    qk_scale = qk_scale_log2 * kv_scale
    # FP8 tiles widen to FP16 in one conversion; BF16 to FP16 is exact over FP16's normal range.
    MMA_DTYPE: tl.constexpr = tl.float16 if KV_FP8 else qkv_ptr.dtype.element_ty
    q = q.to(MMA_DTYPE)

    m_i = tl.full([M], float("-inf"), tl.float32)
    l_i = tl.zeros([M], tl.float32)
    acc = tl.zeros([M, HEAD_DIM], tl.float32)

    n_offs = tl.arange(0, BLOCK_N)
    offsets_row = offsets_ptr + row.to(tl.int64) * offsets_row_stride
    head_base = pool_ptr + kvh.to(tl.int64) * pool_head_stride
    for n0 in range(start, end, BLOCK_N):
        n = n0 + n_offs
        valid = n < end
        entry = tl.load(offsets_row + n // TOKENS_PER_BLOCK, mask=valid, other=0)
        kv_off = (entry // OFFSET_DIV).to(tl.int64) * pool_page_stride + (
            n % TOKENS_PER_BLOCK
        ) * pool_slot_stride
        k = tl.load(head_base + kv_off[:, None] + dims[None, :], mask=valid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k.to(MMA_DTYPE))) * qk_scale
        s = tl.where(valid[None, :] & (n[None, :] <= q_pos[:, None]), s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            head_base + pool_kv_stride + kv_off[:, None] + dims[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(MMA_DTYPE), v.to(MMA_DTYPE))
        m_i = m_new

    # Normalized partial output and base-2 LSE; an empty split has LSE -inf.
    part = kvh * splits + split
    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    o_offs = part.to(tl.int64) * M * HEAD_DIM + m_idx[:, None] * HEAD_DIM + dims[None, :]
    tl.store(o_part_ptr + o_offs, acc * (kv_scale / l_safe)[:, None])
    tl.store(
        lse_part_ptr + part * M + m_idx, tl.where(l_i == 0.0, float("-inf"), m_i + tl.log2(l_safe))
    )


@triton.jit(do_not_specialize=["rows", "target", "splits"])
def _merge_kernel(
    o_part_ptr,
    lse_part_ptr,
    out_ptr,
    out_tok_stride,
    kv_lens_ptr,
    rows,
    target,
    splits,
    Q_LEN: tl.constexpr,
    GROUP: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROWS_POW2: tl.constexpr,
    PDL: tl.constexpr = False,
):
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        gdc_wait_with_memory_clobber()
    # One program per (KV head, request, BLOCK_M of its Q_LEN * GROUP output rows).
    kvh = tl.program_id(0)
    row = tl.program_id(1)
    M: tl.constexpr = Q_LEN * GROUP
    m_idx = tl.program_id(2) * BLOCK_M + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, HEAD_DIM)
    r, lens, nsplit, split_end, chunk = _locate_split(kv_lens_ptr, rows, target, BLOCK_N, ROWS_POW2)
    count = tl.sum(tl.where(r == row, nsplit, 0))
    base = kvh * splits + tl.sum(tl.where(r == row, split_end, 0)) - count
    lse_max = tl.full([BLOCK_M], float("-inf"), tl.float32)
    for s in range(count):
        lse_max = tl.maximum(lse_max, tl.load(lse_part_ptr + (base + s) * M + m_idx))
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    wsum = tl.zeros([BLOCK_M], tl.float32)
    for s in range(count):
        w = tl.exp2(tl.load(lse_part_ptr + (base + s) * M + m_idx) - lse_max)
        o_offs = (base + s).to(tl.int64) * M * HEAD_DIM + m_idx[:, None] * HEAD_DIM + dims[None, :]
        acc += w[:, None] * tl.load(o_part_ptr + o_offs)
        wsum += w
    tok = m_idx // GROUP
    out_offs = (row * Q_LEN + tok)[:, None].to(tl.int64) * out_tok_stride + (
        kvh * GROUP + m_idx % GROUP
    )[:, None] * HEAD_DIM
    wsum = tl.where(wsum == 0.0, 1.0, wsum)
    tl.store(out_ptr + out_offs + dims[None, :], (acc / wsum[:, None]).to(out_ptr.dtype.element_ty))


@functools.lru_cache(maxsize=8)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@functools.lru_cache(maxsize=8)
def _sm_major(device_index: int) -> int:
    return torch.cuda.get_device_capability(device_index)[0]


def _sm90_or_newer(device_index: int) -> bool:
    return _sm_major(device_index) >= 9


def _use_pdl(device_index: int) -> bool:
    return get_env_enable_pdl() and _sm90_or_newer(device_index)


def _split_target(rows: int, num_kv_heads: int, device_index: int) -> int:
    """Chunks per KV head the batch's cache is cut into: with the up to ``rows`` extra splits that
    rounding each request up to whole chunks adds (half of that on average), the programs fill
    ``PROGRAMS_PER_SM`` per SM."""
    per_sm = PROGRAMS_PER_SM[_sm_major(device_index)]
    return max(1, per_sm * _num_sms(device_index) // num_kv_heads - rows // 2)


def num_splits(rows: int, num_kv_heads: int, device: torch.device) -> int:
    """Split programs per KV head for a batch shape: at most this many splits cover the requests."""
    return _split_target(rows, num_kv_heads, device.index or 0) + rows


def shape_supported(q_len: int, num_heads: int, num_kv_heads: int, head_dim: int) -> bool:
    """Whether the kernels take this head geometry (power-of-two tiles, up to 128 query rows)."""
    if num_kv_heads <= 0 or num_heads % num_kv_heads:
        return False
    rows = q_len * (num_heads // num_kv_heads)
    pow2 = lambda x: x > 0 and x & (x - 1) == 0  # noqa: E731
    return pow2(rows) and 16 <= rows <= 128 and pow2(head_dim) and 64 <= head_dim <= 256


def allocate_workspace(n: int, m: int, head_dim: int, device) -> tuple:
    """Partial outputs and LSEs ``(o_part, lse_part)`` for ``n >= num_kv_heads * splits`` partial
    states of ``m = q_len * group`` rows."""
    with torch.inference_mode(False):
        return (
            torch.empty((n, m, head_dim), dtype=torch.float32, device=device),
            torch.empty((n, m), dtype=torch.float32, device=device),
        )


def append_kv(
    qkv: torch.Tensor,
    pool: torch.Tensor,
    block_offsets: torch.Tensor,
    offset_div: int,
    kv_lens: torch.Tensor,
    q_len: int,
    num_heads: int,
    num_kv_heads: int,
    kv_scale_orig_quant: torch.Tensor,
    pdl: bool,
    q_out: Optional[torch.Tensor] = None,
) -> None:
    """Write the step's K / V rows of ``qkv`` into their pages (arguments as in
    ``gqa_verify_attention``; ``kv_scale_orig_quant`` is read only for an FP8 pool). With ``q_out``,
    a contiguous [rows * q_len, num_heads * head_dim] tensor, also copy the step's Q into it."""
    head_dim = pool.shape[-1]
    rows = qkv.shape[0] // q_len
    pool_strides = (pool.stride(0), pool.stride(1), pool.stride(2), pool.stride(3))
    extra = {"PDL": True, "launch_pdl": True} if pdl else {}
    if q_out is not None:
        assert q_out.is_contiguous() and q_out.shape == (qkv.shape[0], num_heads * head_dim)
        extra["BLOCK_Q_HEADS"] = triton.next_power_of_2(num_heads)
    _append_kv_kernel[(rows * q_len,)](
        qkv, qkv.stride(0), pool, *pool_strides, block_offsets, block_offsets.stride(0), kv_lens,
        kv_scale_orig_quant, qkv if q_out is None else q_out, K_COL=num_heads * head_dim,
        V_COL=(num_heads + num_kv_heads) * head_dim, OFFSET_DIV=offset_div, Q_LEN=q_len,
        NUM_KV_HEADS=num_kv_heads, HEAD_DIM=head_dim,
        BLOCK_KV_HEADS=triton.next_power_of_2(num_kv_heads), TOKENS_PER_BLOCK=pool.shape[3],
        KV_FP8=pool.dtype == torch.float8_e4m3fn, **extra,
    )  # fmt: skip


def gqa_verify_attention(
    qkv: torch.Tensor,
    out: torch.Tensor,
    pool: torch.Tensor,
    block_offsets: torch.Tensor,
    offset_div: int,
    kv_lens: torch.Tensor,
    q_len: int,
    num_heads: int,
    num_kv_heads: int,
    sm_scale: float,
    splits: int,
    workspace: tuple,
    kv_scale_orig_quant: Optional[torch.Tensor] = None,
    kv_scale_quant_orig: Optional[torch.Tensor] = None,
) -> None:
    """Append the step's K / V and attend every request's cache.

    Args:
        qkv: [rows * q_len, (num_heads + 2 * num_kv_heads) * head_dim] packed Q, K, V (QK-norm and
            rotary embedding applied).
        out: [rows * q_len, num_heads * head_dim] output.
        pool: [pages, 2, num_kv_heads, tokens_per_block, head_dim] layer pool (HND), BF16 / FP16 or
            FP8 e4m3.
        block_offsets: [rows, max_blocks] block-offset entries of the requests' K pages; a pool
            page is ``entry // offset_div``.
        kv_lens: [rows] int32 device KV lengths including the step's ``q_len`` tokens.
        splits: ``num_splits(rows, num_kv_heads, device)``.
        workspace: ``allocate_workspace(n, m, head_dim, ...)`` with ``n >= num_kv_heads * splits``.
        kv_scale_orig_quant: [1] float32 device scale K / V are multiplied by before the FP8 store;
            required with an FP8 pool.
        kv_scale_quant_orig: [1] float32 device scale an FP8 pool entry is multiplied by to recover
            K / V; required with an FP8 pool.
    """
    kv_fp8 = pool.dtype == torch.float8_e4m3fn
    if kv_fp8 and (kv_scale_orig_quant is None or kv_scale_quant_orig is None):
        raise ValueError("An FP8 KV pool needs kv_scale_orig_quant and kv_scale_quant_orig.")
    if not kv_fp8:
        # Never read: the kernels load the scales only for an FP8 pool.
        kv_scale_orig_quant = kv_scale_quant_orig = kv_lens
    head_dim = pool.shape[-1]
    tokens_per_block = pool.shape[3]
    # Programmatic dependent launch: each kernel lets the next one launch at its entry and waits for
    # the previous one before it touches memory.
    pdl = {"PDL": True, "launch_pdl": True} if _use_pdl(qkv.device.index or 0) else {}
    rows = qkv.shape[0] // q_len
    group = num_heads // num_kv_heads
    pool_strides = (pool.stride(0), pool.stride(1), pool.stride(2), pool.stride(3))
    append_kv(
        qkv, pool, block_offsets, offset_div, kv_lens, q_len, num_heads, num_kv_heads,
        kv_scale_orig_quant, pdl=bool(pdl),
    )  # fmt: skip
    o_part, lse_part = workspace
    sm_major = _sm_major(qkv.device.index or 0)
    # The split layout depends on block_n, so the merge must use the split kernel's.
    block_n = FP8_BLOCK_N if kv_fp8 else BLOCK_N
    num_stages = (FP8_NUM_STAGES if kv_fp8 else NUM_STAGES)[sm_major]
    target = splits - rows
    assert target >= 1, "splits must come from num_splits"
    rows_pow2 = max(MAX_ROWS_POW2, triton.next_power_of_2(rows))
    _split_attn_kernel[(splits, num_kv_heads)](
        qkv, qkv.stride(0), pool, *pool_strides, block_offsets, block_offsets.stride(0), kv_lens,
        o_part, lse_part, kv_scale_quant_orig, sm_scale * LOG2E, rows, target,
        splits, OFFSET_DIV=offset_div, Q_LEN=q_len, GROUP=group, NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim, TOKENS_PER_BLOCK=tokens_per_block, BLOCK_N=block_n, ROWS_POW2=rows_pow2,
        KV_FP8=kv_fp8, num_warps=NUM_WARPS, num_stages=num_stages, **pdl,
    )  # fmt: skip
    merge_block_m = min(q_len * group, MERGE_BLOCK_M)
    _merge_kernel[(num_kv_heads, rows, q_len * group // merge_block_m)](
        o_part, lse_part, out, out.stride(0), kv_lens, rows, target, splits,
        Q_LEN=q_len, GROUP=group, NUM_KV_HEADS=num_kv_heads, HEAD_DIM=head_dim,
        BLOCK_M=merge_block_m, BLOCK_N=block_n, ROWS_POW2=rows_pow2, num_warps=MERGE_NUM_WARPS,
        **pdl,
    )  # fmt: skip
