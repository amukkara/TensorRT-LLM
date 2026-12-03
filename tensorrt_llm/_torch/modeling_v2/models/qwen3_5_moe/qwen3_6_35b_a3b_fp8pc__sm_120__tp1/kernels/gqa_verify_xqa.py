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
"""Linear speculative verification on SM12x with XQA (TensorRT-LLM's ``mha.cu``, built and launched by
FlashInfer's ``xqa``).

A step of ``q_len`` query tokens per request attends the request's paged cache causally, as in
``gqa_verify``. Two launches: ``gqa_verify.append_kv`` writes the step's K / V into their pages and copies
the step's Q to a contiguous buffer, then XQA's spec-dec kernel attends with a causal ``q_len x q_len``
mask. On SM12x XQA runs its generic HMMA kernel: Q stays BF16 / FP16 and an FP8 pool is widened in
registers before the MMAs.

The pool and the block-offset table are read in place. TRT-LLM's block-offset entry of a K page is
``2 * page`` and of its V page ``2 * page + 1``; viewing the pool as half pages, XQA's K cache starts at
the pool and its V cache one half page later, so the K entry indexes both. A request's row of the
``[rows, 2, max_blocks]`` block-offset table is read as one ``2 * max_blocks`` page list whose first
``max_blocks`` entries are the K entries.

XQA splits each request's cache into ``min(sm_count / (rows * num_kv_heads), max_seq_len / 256)`` parts;
``SM_COUNT_PER_SM`` sets the ``sm_count`` passed. Every length and page index is read on the device and
the launch depends only on the batch shape, so a step can be captured in a CUDA graph.
"""

from __future__ import annotations

import functools
import math
from typing import Optional

import torch

from . import gqa_verify

SM_COUNT_PER_SM = 3
"""XQA's split count follows the ``sm_count`` it is given. RTX PRO 6000 (SM120), 16 query / 2 KV heads,
head_dim 256, q_len 8, FP8 pool of 32-token pages, serving lengths (mean 4.2k-4.9k cached tokens),
graph-replayed attention at 32 / 48 / 64 requests: 130 / 218 / 283 us with 3 x the SM count, 143 / 345 /
418 us with the SM count (Triton split + merge: 147 / 250 / 315 us; KV read at 1.4 TB/s: 99 / 173 /
216 us)."""
MAX_ROWS = 256
"""Requests the mask buffer covers."""
WORKSPACE_BYTES = 32 << 20
"""Scratch for XQA's partial outputs (``scratch_bytes`` at most ~19 MB for this target's geometry)."""
SEMAPHORES = 1 << 16
"""Per-(request, KV head, token block) split counters; XQA leaves them zero after each launch."""


@functools.lru_cache(maxsize=1)
def _xqa():
    try:
        from flashinfer.xqa import xqa
    except ImportError:
        return None
    return xqa


@functools.lru_cache(maxsize=8)
def _sm_count(device_index: int) -> int:
    return SM_COUNT_PER_SM * torch.cuda.get_device_properties(device_index).multi_processor_count


def scratch_bytes(
    rows: int, q_len: int, num_heads: int, num_kv_heads: int, head_dim: int, sm_count: int
) -> int:
    """Bytes of XQA's multi-block scratch: per split, a 32-row FP16 partial output and its row max / sum,
    for (rows x KV heads x 32-row query tiles) sequences of at most ``max(1, sm_count / (rows x KV heads))``
    splits each."""
    tiles = -(-q_len * (num_heads // num_kv_heads) // 32)
    splits = max(1, sm_count // (rows * num_kv_heads))
    return splits * rows * num_kv_heads * tiles * (32 * head_dim * 2 + 2 * 32 * 4 * 4)


def supported(
    pool: torch.Tensor, q_len: int, num_heads: int, num_kv_heads: int, offset_div: int
) -> bool:
    """Whether XQA takes this verify step: SM12x, FlashInfer's XQA importable, an FP8 / BF16 / FP16 pool of
    16-128-token pages laid out as [pages, 2 (K, V), heads, tokens, head_dim], head_dim a multiple of 16
    up to 256, at most 32 query heads per KV head and at most 32 query tokens."""
    if pool.device.type != "cuda" or torch.cuda.get_device_capability(pool.device)[0] != 12:
        return False
    if _xqa() is None:
        return False
    if pool.dtype not in (torch.float8_e4m3fn, torch.bfloat16, torch.float16):
        return False
    if pool.dim() != 5 or pool.shape[1] != 2 or offset_div != 2:
        return False
    if pool.stride(0) != 2 * pool.stride(1) or pool.stride(-1) != 1:
        return False
    head_dim, tokens_per_block = pool.shape[-1], pool.shape[3]
    if head_dim % 16 or head_dim > 256 or tokens_per_block not in (16, 32, 64, 128):
        return False
    if num_kv_heads <= 0 or num_heads % num_kv_heads or num_heads // num_kv_heads > 32:
        return False
    return 1 < q_len <= 32


class Workspace:
    """XQA's scratch and semaphores, the causal mask and the contiguous Q buffer."""

    def __init__(self, q_len: int, q_cols: int, max_tokens: int, dtype, device):
        with torch.inference_mode(False):
            self.scratch = torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=device)
            self.semaphores = torch.zeros(SEMAPHORES, dtype=torch.uint32, device=device)
            words = (q_len + 31) // 32
            bits = torch.tril(torch.ones(q_len, words * 32, dtype=torch.int64))
            packed = (bits.view(q_len, words, 32) << torch.arange(32)).sum(-1).to(torch.int64)
            packed = torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)
            self.mask = (
                packed.to(device).view(1, q_len, words).expand(MAX_ROWS, q_len, words).contiguous()
            ).view(torch.uint16)
            self.q = torch.empty(max_tokens, q_cols, dtype=dtype, device=device)
        self.q_len, self.q_cols, self.dtype = q_len, q_cols, dtype

    def fits(self, q_len: int, q_cols: int, tokens: int, dtype) -> bool:
        return (q_len, q_cols, dtype) == (
            self.q_len,
            self.q_cols,
            self.dtype,
        ) and tokens <= self.q.shape[0]


def verify_attention(
    qkv: torch.Tensor,
    out: torch.Tensor,
    pool: torch.Tensor,
    block_offsets: torch.Tensor,
    kv_lens: torch.Tensor,
    q_len: int,
    num_heads: int,
    num_kv_heads: int,
    sm_scale: float,
    workspace: Workspace,
    kv_scale_orig_quant: Optional[torch.Tensor] = None,
    kv_scale_quant_orig: Optional[torch.Tensor] = None,
    pdl: bool = False,
) -> None:
    """Append the step's K / V and attend every request's cache with XQA.

    Args:
        qkv: [rows * q_len, (num_heads + 2 * num_kv_heads) * head_dim] packed Q, K, V (QK-norm and rotary
            embedding applied).
        out: [rows * q_len, num_heads * head_dim] contiguous output.
        pool: the layer's HND pool, ``supported`` by this module.
        block_offsets: [rows, 2, max_blocks] contiguous block-offset entries of the requests (K row, then
            V row), as TRT-LLM's ``kv_cache_block_offsets[pool_index, first:last]``.
        kv_lens: [rows] int32 device KV lengths including the step's ``q_len`` tokens.
        workspace: a ``Workspace`` that ``fits`` the step.
        kv_scale_orig_quant / kv_scale_quant_orig: [1] float32 device FP8 scales; required with an FP8 pool.
    """
    rows, head_dim = kv_lens.shape[0], pool.shape[-1]
    kv_fp8 = pool.dtype == torch.float8_e4m3fn
    if kv_fp8 and (kv_scale_orig_quant is None or kv_scale_quant_orig is None):
        raise ValueError("An FP8 KV pool needs kv_scale_orig_quant and kv_scale_quant_orig.")
    assert rows <= MAX_ROWS and out.is_contiguous() and block_offsets.is_contiguous()
    sm_count = _sm_count(pool.device.index or 0)
    assert (
        scratch_bytes(rows, q_len, num_heads, num_kv_heads, head_dim, sm_count) <= WORKSPACE_BYTES
    )
    tokens = rows * q_len
    q = workspace.q[:tokens]
    gqa_verify.append_kv(
        qkv, pool, block_offsets[:, 0], 2, kv_lens, q_len, num_heads, num_kv_heads,
        kv_scale_orig_quant if kv_fp8 else kv_lens, pdl, q_out=q,
    )  # fmt: skip
    half = pool.stride(1)
    halves = 2 * pool.shape[0]
    shape = (halves - 1, pool.shape[2], pool.shape[3], head_dim)
    strides = (half, pool.stride(2), pool.stride(3), 1)
    k_cache = torch.as_strided(pool, shape, strides, pool.storage_offset())
    v_cache = torch.as_strided(pool, shape, strides, pool.storage_offset() + half)
    _xqa()(
        q.view(rows, 1, q_len, num_heads, head_dim),
        k_cache,
        v_cache,
        block_offsets.view(rows, -1),
        kv_lens.view(torch.uint32).view(rows, 1),
        out.view(rows, 1, q_len, num_heads, head_dim),
        workspace.scratch,
        workspace.semaphores,
        num_kv_heads,
        pool.shape[3],
        q_scale=sm_scale * math.sqrt(head_dim),
        kv_scale=kv_scale_quant_orig if kv_fp8 else 1.0,
        kv_layout="HND",
        sm_count=sm_count,
        enable_pdl=pdl,
        q_seq_len=q_len,
        mask=workspace.mask[:rows],
    )
