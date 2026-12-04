# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
#
# The FP8 per-channel MoE GEMM kernels are adapted from vLLM (Apache-2.0):
# https://github.com/vllm-project/vllm/blob/77a2c1512c0d6287dbd6d3280f9168268f564b66/vllm/model_executor/layers/fused_moe/fused_moe.py
"""Triton MoE forward for FP8 weights with per-output-channel scales and
FP8 activations with dynamic per-token scales (``FP8_PER_CHANNEL_PER_TOKEN``).

The GEMM is the per-channel branch of the vLLM ``fused_moe_kernel``:
the FP8 dot products accumulate unscaled in FP32 and the per-token activation
scale and the per-channel weight scale are applied once, after the K loop.
``swap_ab`` (computing ``B^T A^T``) lets small row tiles use the full Hopper
MMA M dimension. On SM90+ the small-row tiles load the weights through a TMA
tensor descriptor.

The routing alignment and the top-k reduction are shared with
:mod:`.fused_moe_triton_fp8_block_scale`.
"""

import functools
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from triton.tools.tensor_descriptor import TensorDescriptor

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

from ...kernels.pdl import gdc_wait_with_memory_clobber


@triton.jit
def _moe_histogram_kernel(
    flat_ids_ptr,
    counts_ptr,
    N,
    BLOCK_N: tl.constexpr,
):
    """Build a histogram of selected experts."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N
    ids = tl.load(flat_ids_ptr + offs, mask=mask, other=0).to(tl.int32)
    ones = tl.full([BLOCK_N], 1, dtype=tl.int32)
    tl.atomic_add(counts_ptr + ids, ones, mask=mask)


@triton.jit
def _int32_add(a, b):
    return a + b


@triton.jit
def _moe_prefix_kernel(
    counts_ptr,
    out_off_ptr,
    num_post_pad_ptr,
    BLOCK_SIZE: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_EXPERTS_POW2: tl.constexpr,
):
    """Compute exclusive offsets from padded expert counts."""
    # tl.arange needs a power-of-2 range; lanes >= NUM_EXPERTS load a count of 0 and are not stored.
    e = tl.arange(0, NUM_EXPERTS_POW2)
    mask = e < NUM_EXPERTS
    counts = tl.load(counts_ptr + e, mask=mask, other=0).to(tl.int32)
    padded = ((counts + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
    # Inclusive scan; subtract self for exclusive prefix.
    inc = tl.associative_scan(padded, 0, _int32_add)
    out_off = inc - padded
    tl.store(out_off_ptr + e, out_off, mask=mask)
    tl.store(num_post_pad_ptr, tl.sum(padded).to(tl.int32))


@triton.jit
def _moe_expert_ids_kernel(
    counts_ptr,
    out_off_ptr,
    expert_ids_ptr,
    num_experts,
    BLOCK_SIZE: tl.constexpr,
):
    """Fill the expert id for each padded token block."""
    e = tl.program_id(0)
    if e >= num_experts:
        return
    cnt = tl.load(counts_ptr + e).to(tl.int32)
    off = tl.load(out_off_ptr + e).to(tl.int32)
    padded = ((cnt + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
    start_blk = off // BLOCK_SIZE
    n_blk = padded // BLOCK_SIZE
    for i in range(n_blk):
        tl.store(expert_ids_ptr + start_blk + i, e)


@triton.jit
def _moe_scatter_kernel(
    flat_ids_ptr,
    counters_ptr,
    sorted_token_ids_ptr,
    N,
    BLOCK_N: tl.constexpr,
):
    """Scatter token indices into their expert ranges."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N
    ids = tl.load(flat_ids_ptr + offs, mask=mask, other=0).to(tl.int32)
    ones = tl.full([BLOCK_N], 1, dtype=tl.int32)
    # Atomic add returns the slot reserved for this token.
    pos = tl.atomic_add(counters_ptr + ids, ones, mask=mask)
    tl.store(sorted_token_ids_ptr + pos, offs.to(tl.int32), mask=mask)


def moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sort token-expert pairs by expert and pad each expert's row-count to
    a multiple of block_size.

    The implementation is CUDA-graph compatible: all buffer sizes are Python
    integers and there are no GPU-to-CPU synchronizations.

    Args:
        topk_ids: (num_tokens, top_k) int64 expert IDs.
        block_size: BLOCK_SIZE_M used in the GEMM kernel.
        num_experts: Total number of experts.

    Returns:
        Tuple of sorted token IDs, block expert IDs, and the padded token count.
    """
    device = topk_ids.device
    flat_ids = topk_ids.reshape(-1).to(torch.int32)
    N = flat_ids.shape[0]  # Python int, no GPU sync

    max_tokens_static = N + num_experts * block_size
    num_m_blocks_static = N // block_size + num_experts

    counts = torch.zeros(num_experts, dtype=torch.int32, device=device)
    out_offsets = torch.empty(num_experts, dtype=torch.int32, device=device)
    sorted_token_ids = torch.full((max_tokens_static,), N, dtype=torch.int32, device=device)
    # `expert_ids_out` does not need to be zero-initialized: _moe_expert_ids_kernel
    # writes positions [0, total_n_blocks) exhaustively (per-expert ranges are
    # back-to-back via the prefix scan). The allocated tail is never read.
    expert_ids_out = torch.empty((num_m_blocks_static,), dtype=torch.int32, device=device)
    num_post_pad = torch.empty(1, dtype=torch.int32, device=device)

    _BLOCK_N = 32

    if N > 0:
        _moe_histogram_kernel[triton.cdiv(N, _BLOCK_N),](flat_ids, counts, N, BLOCK_N=_BLOCK_N)

    _moe_prefix_kernel[1,](
        counts,
        out_offsets,
        num_post_pad,
        BLOCK_SIZE=block_size,
        NUM_EXPERTS=num_experts,
        NUM_EXPERTS_POW2=triton.next_power_of_2(num_experts),
    )

    _moe_expert_ids_kernel[num_experts,](
        counts,
        out_offsets,
        expert_ids_out,
        num_experts=num_experts,
        BLOCK_SIZE=block_size,
    )

    if N > 0:
        counters = out_offsets.clone()
        _moe_scatter_kernel[triton.cdiv(N, _BLOCK_N),](
            flat_ids, counters, sorted_token_ids, N, BLOCK_N=_BLOCK_N
        )

    return sorted_token_ids, expert_ids_out, num_post_pad


_FP8_E4M3_MAX = torch.finfo(torch.float8_e4m3fn).max


_SMALL_ALIGN_MAX_PAIRS = 128


@triton.jit
def _silu_ieee(x):
    """``x / (1 + expf(-x))`` as the CUTLASS SiLU computes it: accurate ``expf``
    and a correctly rounded division, where ``tl.sigmoid`` approximates both."""
    return x * tl.math.div_rn(1.0, 1.0 + libdevice.exp(-x))


@triton.jit(do_not_specialize=["num_pairs", "num_slots"])
def _moe_align_small_kernel(
    flat_ids_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_post_pad_ptr,
    expert_offsets_ptr,
    num_pairs,
    num_slots,
    NUM_PAIRS_POW2: tl.constexpr,
    NUM_SLOTS_POW2: tl.constexpr,
    NUM_EXPERTS_POW2: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """moe_align_block_size in one program for small batches.

    A pair's slot is its expert's padded offset (staged in ``expert_offsets``)
    plus the number of earlier pairs routed to the same expert, so the pairwise
    comparison replaces the atomic scatter of the multi-kernel version.
    """
    i = tl.arange(0, NUM_PAIRS_POW2)
    valid = i < num_pairs
    # Padding pairs go to the last bin, which no real expert uses.
    ids = tl.load(flat_ids_ptr + i, mask=valid, other=NUM_EXPERTS_POW2 - 1).to(tl.int32)
    e = tl.arange(0, NUM_EXPERTS_POW2)
    counts = tl.histogram(ids, NUM_EXPERTS_POW2)
    padded = ((counts + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
    padded = tl.where(e == NUM_EXPERTS_POW2 - 1, 0, padded)
    tl.store(expert_offsets_ptr + e, tl.cumsum(padded, axis=0) - padded)
    tl.debug_barrier()
    pair_offset = tl.load(expert_offsets_ptr + ids)
    earlier = (ids[None, :] == ids[:, None]) & (i[None, :] < i[:, None]) & valid[None, :]
    slot = pair_offset + tl.sum(earlier.to(tl.int32), axis=1)

    pad = tl.arange(0, NUM_SLOTS_POW2)
    tl.store(
        sorted_token_ids_ptr + pad,
        tl.full([NUM_SLOTS_POW2], 0, tl.int32) + num_pairs,
        mask=pad < num_slots,
    )
    tl.debug_barrier()
    tl.store(sorted_token_ids_ptr + slot, i, mask=valid)
    tl.store(expert_ids_ptr + slot // BLOCK_SIZE, ids, mask=valid)
    tl.store(num_post_pad_ptr, tl.sum(padded))


def _moe_align_small(
    topk_ids: torch.Tensor, block_size: int, num_experts: int, num_m_blocks: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Same outputs as :func:`moe_align_block_size` for the first ``num_m_blocks`` blocks."""
    device = topk_ids.device
    flat_ids = topk_ids.reshape(-1)
    num_pairs = flat_ids.shape[0]
    num_slots = num_m_blocks * block_size
    sorted_token_ids = torch.empty((num_slots,), dtype=torch.int32, device=device)
    expert_ids = torch.empty((num_m_blocks,), dtype=torch.int32, device=device)
    num_post_pad = torch.empty(1, dtype=torch.int32, device=device)
    num_experts_pow2 = triton.next_power_of_2(num_experts + 1)
    expert_offsets = torch.empty((num_experts_pow2,), dtype=torch.int32, device=device)
    _moe_align_small_kernel[(1,)](
        flat_ids,
        sorted_token_ids,
        expert_ids,
        num_post_pad,
        expert_offsets,
        num_pairs,
        num_slots,
        NUM_PAIRS_POW2=triton.next_power_of_2(max(num_pairs, 2)),
        NUM_SLOTS_POW2=triton.next_power_of_2(max(num_slots, 2)),
        NUM_EXPERTS_POW2=num_experts_pow2,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return sorted_token_ids, expert_ids, num_post_pad


@triton.jit
def _moe_topk_sum_kernel(
    in_ptr,
    weights_ptr,
    out_ptr,
    hidden,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
    PDL: tl.constexpr = False,
):
    """out[t, :] = sum_k weights[t, k] * in[t * TOP_K + k, :] in FP32.

    As in the CUTLASS MoE finalize, the routing weights scale the BF16 expert
    outputs rather than the FC2 accumulators. ``PDL``: launched with
    programmatic dependent launch (waits for the preceding kernel first).
    """
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        gdc_wait_with_memory_clobber()
    t = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < hidden
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        weight = tl.load(weights_ptr + t * TOP_K + k).to(tl.float32)
        row = tl.load(in_ptr + (t * TOP_K + k) * hidden + offs, mask=mask, other=0.0)
        acc += weight * row.to(tl.float32)
    tl.store(out_ptr + t * hidden + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


class Fp8PerChannelMoeTile(NamedTuple):
    """One GEMM launch configuration."""

    block_m: int
    block_n: int
    block_k: int
    group_m: int
    num_warps: int
    num_stages: int
    swap_ab: bool
    # Load the weights through a TMA tensor descriptor (SM90+, swap_ab tiles).
    tma: bool = False


class Fp8PerChannelMoeTiles(NamedTuple):
    """The FC1 and FC2 launch configurations of one batch; both share ``block_m``.

    ``fc1_swiglu``: FC1 applies the SwiGLU in its epilogue, and its ``block_n`` counts the columns of
    the SwiGLU output (``block_n`` up and ``block_n`` gate columns per program).
    """

    fc1: Fp8PerChannelMoeTile
    fc2: Fp8PerChannelMoeTile
    fc1_swiglu: bool = False


def _same_tile(tile: Fp8PerChannelMoeTile) -> Fp8PerChannelMoeTiles:
    return Fp8PerChannelMoeTiles(tile, tile)


# FC1 / FC2 tiles by the number of (token, expert) pairs, tuned on H100 NVL for
# the FC1 (N = 2 * intermediate = 1024, K = hidden = 2048) and FC2 (N = 2048,
# K = 512) GEMMs of a 256-expert top-8 MoE. Keys are the largest pair count a
# tile pair serves.
_T = Fp8PerChannelMoeTile
_DEFAULT_TILES: tuple[tuple[int, Fp8PerChannelMoeTiles], ...] = (
    (128, Fp8PerChannelMoeTiles(_T(16, 64, 128, 1, 4, 3, True), _T(16, 64, 64, 1, 4, 4, True))),
    (256, Fp8PerChannelMoeTiles(_T(16, 64, 128, 8, 4, 3, True), _T(16, 128, 128, 8, 8, 3, True))),
    (512, Fp8PerChannelMoeTiles(_T(16, 128, 256, 8, 8, 3, True), _T(16, 128, 64, 1, 4, 5, True))),
    (1024, Fp8PerChannelMoeTiles(_T(16, 128, 128, 8, 8, 3, True), _T(16, 64, 128, 8, 4, 3, True))),
    (2048, Fp8PerChannelMoeTiles(_T(16, 64, 256, 8, 4, 3, True), _T(16, 64, 128, 8, 4, 3, True))),
    (8192, Fp8PerChannelMoeTiles(_T(32, 64, 256, 8, 4, 3, True), _T(32, 64, 128, 8, 4, 3, True))),
    (1 << 62, _same_tile(_T(128, 128, 128, 8, 8, 4, False))),
)
del _T


# With TMA weight loads (SM90+), up to this many pairs: FC1 and FC2 read the weights 3-4% and 6-9%
# faster than the best pointer-load tiles at 512-2048 pairs (H100 NVL, the shapes above).
_TMA_TILES = Fp8PerChannelMoeTiles(
    Fp8PerChannelMoeTile(16, 64, 256, 1, 4, 5, True, tma=True),
    Fp8PerChannelMoeTile(16, 128, 128, 1, 4, 3, True, tma=True),
)
_TMA_TILES_MAX_PAIRS = 2048

# SM90 (H100) tiles up to 8192 pairs: 16-row tiles to 1536 pairs, 32-row tiles above.
_T = Fp8PerChannelMoeTile
_SM90_TMA_TILES: tuple[tuple[int, Fp8PerChannelMoeTiles], ...] = (
    (
        1536,
        Fp8PerChannelMoeTiles(
            _T(16, 64, 256, 8, 4, 3, True, tma=True), _T(16, 128, 128, 8, 4, 3, True, tma=True)
        ),
    ),
    (
        8192,
        Fp8PerChannelMoeTiles(
            _T(32, 64, 256, 8, 4, 3, True, tma=True), _T(32, 256, 128, 8, 4, 3, True, tma=True)
        ),
    ),
)
del _T

# SM12x (~100 KB of shared memory per SM) above 8192 pairs, replacing the H100 128x128x128 tile:
# FC1 + FC2 1.18x at 65536 pairs and 1.28x at 131072 (RTX PRO 6000, the shapes above); below
# 8192 pairs the H100 tiles are as fast. FC1 applies the SwiGLU in its epilogue on the same tile with
# half the output columns, which stores half the bytes: FC1 + SwiGLU + quantization 1.05-1.10x at
# 65536-131072 pairs, bit for bit the separate SwiGLU's output.
_T = Fp8PerChannelMoeTile
_SM12X_LARGE_TILES: tuple[tuple[int, Fp8PerChannelMoeTiles], ...] = (
    (
        81920,
        Fp8PerChannelMoeTiles(
            _T(64, 64, 128, 8, 4, 3, False), _T(64, 128, 128, 8, 4, 3, False), fc1_swiglu=True
        ),
    ),
    (
        1 << 62,
        Fp8PerChannelMoeTiles(
            _T(128, 64, 64, 8, 4, 4, False), _T(128, 128, 64, 8, 4, 4, False), fc1_swiglu=True
        ),
    ),
)
_SM12X_LARGE_TILES_MIN_PAIRS = 8193
del _T


@functools.cache
def _device_capability(device_index: int) -> tuple[int, int]:
    return torch.cuda.get_device_capability(device_index)


def select_tile(num_pairs: int, device_index: int) -> Fp8PerChannelMoeTiles:
    """The FC1 / FC2 tiles for a batch of ``num_pairs`` (token, expert) pairs on device ``device_index``."""
    capability = _device_capability(device_index)
    if capability == (9, 0) and num_pairs > 128:
        for max_pairs, tiles in _SM90_TMA_TILES:
            if num_pairs <= max_pairs:
                return tiles
    # TMA weight loads need SM90+.
    if capability[0] >= 9 and 128 < num_pairs <= _TMA_TILES_MAX_PAIRS:
        return _TMA_TILES
    if capability[0] == 12 and num_pairs >= _SM12X_LARGE_TILES_MIN_PAIRS:
        for max_pairs, tiles in _SM12X_LARGE_TILES:
            if num_pairs <= max_pairs:
                return tiles
    for max_pairs, tiles in _DEFAULT_TILES:
        if num_pairs <= max_pairs:
            return tiles
    return _DEFAULT_TILES[-1][1]


@functools.lru_cache(maxsize=1024)
def _weight_descriptor(
    weight: torch.Tensor, data_ptr: int, block_n: int, block_k: int
) -> TensorDescriptor:
    """TMA descriptor of the (E, N, K) weights viewed as (E * N, K) rows, cached per weight tensor
    (``data_ptr`` keys the cache: the descriptor encodes the address)."""
    num_experts, n, k = weight.shape
    return TensorDescriptor.from_tensor(weight.view(num_experts * n, k), [block_n, block_k])


def _pdl_kwargs(device: torch.device) -> dict:
    """Launch arguments for programmatic dependent launch on SM90+: each kernel of the chain
    (align + quantization, FC1, SwiGLU, FC2, top-k sum) lets the next one launch at its entry, and
    waits for the previous one before it touches memory."""
    if get_env_enable_pdl() and torch.cuda.get_device_capability(device)[0] >= 9:
        return {"PDL": True, "launch_pdl": True}
    return {}


@triton.jit
def _per_token_quant_fp8_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    K,
    stride_xm,
    stride_qm,
    BLOCK_K: tl.constexpr,
    FP8_MAX: tl.constexpr,
    PDL: tl.constexpr = False,
):
    """Quantize one row to FP8 with one scale: ``q = x * FP8_MAX / amax``."""
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        gdc_wait_with_memory_clobber()
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
    quant_scale = tl.math.div_rn(FP8_MAX, tl.maximum(tl.max(tl.abs(x)), 1e-10))
    tl.store(q_ptr + row * stride_qm + offs, (x * quant_scale).to(tl.float8e4nv), mask=mask)
    tl.store(s_ptr + row, tl.math.div_rn(1.0, quant_scale))


@triton.jit
def _swiglu_per_token_quant_fp8_kernel(
    ic1_ptr,
    q_ptr,
    s_ptr,
    INTER,
    stride_im,
    stride_qm,
    limit,
    HAS_LIMIT: tl.constexpr,
    CLAMP_AFTER_SILU: tl.constexpr,
    BLOCK_I: tl.constexpr,
    FP8_MAX: tl.constexpr,
    PDL: tl.constexpr = False,
):
    """SwiGLU over one (up | gate) FC1 row, then FP8 quantization with one scale per row.

    Same SiLU, clamp and BF16 rounding as the block-scale path's
    ``_swiglu_quant_fp8_kernel``; only the quantization group is the whole row.
    """
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        gdc_wait_with_memory_clobber()
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_I)
    mask = offs < INTER
    up = tl.load(ic1_ptr + row * stride_im + offs, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(ic1_ptr + row * stride_im + INTER + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_LIMIT:
        up = tl.minimum(tl.maximum(up, -limit), limit)
        if CLAMP_AFTER_SILU:
            act = tl.minimum(_silu_ieee(gate), limit)
        else:
            act = _silu_ieee(tl.minimum(gate, limit))
    else:
        act = _silu_ieee(gate)
    y = (act * up).to(tl.bfloat16).to(tl.float32)
    y = tl.where(mask, y, 0.0)
    quant_scale = tl.math.div_rn(FP8_MAX, tl.maximum(tl.max(tl.abs(y)), 1e-10))
    tl.store(q_ptr + row * stride_qm + offs, (y * quant_scale).to(tl.float8e4nv), mask=mask)
    tl.store(s_ptr + row, tl.math.div_rn(1.0, quant_scale))


@triton.jit
def _align_quant_kernel(
    flat_ids_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_post_pad_ptr,
    expert_cursor_ptr,
    x_ptr,
    q_ptr,
    s_ptr,
    num_pairs,
    num_slots,
    K,
    stride_xm,
    stride_qm,
    NUM_PAIRS_POW2: tl.constexpr,
    NUM_EXPERTS_POW2: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    FILL_BLOCK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    FP8_MAX: tl.constexpr,
    PDL: tl.constexpr = False,
):
    """Program 0 sorts the (token, expert) pairs into ``BLOCK_SIZE``-row expert blocks
    (``moe_align_block_size``); program ``1 + t`` quantizes token row ``t`` to FP8 with one scale
    (``_per_token_quant_fp8_kernel``). One launch instead of the six of the multi-kernel align
    and the quantization's own.

    A pair's slot is its expert's padded offset plus a per-expert atomic cursor, so pairs of one
    expert may land in any order within its blocks: every GEMM row is computed on its own and
    written to its pair's row, so the order does not change any output.
    """
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        gdc_wait_with_memory_clobber()
    pid = tl.program_id(0)
    if pid > 0:
        row = (pid - 1).to(tl.int64)
        offs = tl.arange(0, BLOCK_K)
        mask = offs < K
        x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
        quant_scale = tl.math.div_rn(FP8_MAX, tl.maximum(tl.max(tl.abs(x)), 1e-10))
        tl.store(q_ptr + row * stride_qm + offs, (x * quant_scale).to(tl.float8e4nv), mask=mask)
        tl.store(s_ptr + row, tl.math.div_rn(1.0, quant_scale))
    else:
        i = tl.arange(0, NUM_PAIRS_POW2)
        valid = i < num_pairs
        # Padding pairs go to the last bin, which no real expert uses.
        ids = tl.load(flat_ids_ptr + i, mask=valid, other=NUM_EXPERTS_POW2 - 1).to(tl.int32)
        e = tl.arange(0, NUM_EXPERTS_POW2)
        counts = tl.histogram(ids, NUM_EXPERTS_POW2)
        padded = ((counts + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
        padded = tl.where(e == NUM_EXPERTS_POW2 - 1, 0, padded)
        tl.store(expert_cursor_ptr + e, tl.cumsum(padded, axis=0) - padded)
        for start in range(0, num_slots, FILL_BLOCK):
            fill = start + tl.arange(0, FILL_BLOCK)
            tl.store(
                sorted_token_ids_ptr + fill,
                tl.full([FILL_BLOCK], 0, tl.int32) + num_pairs,
                mask=fill < num_slots,
            )
        tl.debug_barrier()
        slot = tl.atomic_add(expert_cursor_ptr + ids, 1, mask=valid, sem="relaxed", scope="cta")
        tl.store(sorted_token_ids_ptr + slot, i, mask=valid)
        tl.store(expert_ids_ptr + slot // BLOCK_SIZE, ids, mask=valid)
        tl.store(num_post_pad_ptr, tl.sum(padded))


# ``num_valid_tokens`` changes with the batch and only bounds a mask; left
# specialized, every new value that is 1 or not a multiple of 16 would compile
# another kernel in the middle of serving.
@triton.jit(do_not_specialize=["num_valid_tokens"])
def _fused_moe_fp8_per_channel_kernel(
    a_ptr,
    a_scale_ptr,
    b_ptr,
    b_scale_ptr,
    c_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N,
    K,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bn,
    stride_bk,
    stride_bse,
    stride_bsn,
    stride_cm,
    stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    top_k: tl.constexpr,
    EVEN_K: tl.constexpr,
    SWAP_AB: tl.constexpr,
    PDL: tl.constexpr = False,
    swiglu_limit=0.0,
    SWIGLU: tl.constexpr = False,
    HAS_LIMIT: tl.constexpr = False,
    CLAMP_AFTER_SILU: tl.constexpr = False,
    route_w_ptr=None,
    SUM_TOP_K: tl.constexpr = 0,
):
    """C[r, n] = (sum_k A_fp8[r // top_k, k] * B_fp8[e(r), n, k]) * a_scale[r // top_k] * b_scale[e(r), n].

    One program per (block of BLOCK_SIZE_M sorted (token, expert) slots,
    BLOCK_SIZE_N output columns). C row ``r`` holds slot ``r``.

    ``SWIGLU``: B holds (up | gate) rows, 2 * N of them, and C[r, n] is the SwiGLU of the up and gate
    outputs of column n, each first rounded to C's dtype, as ``_swiglu_per_token_quant_fp8_kernel``
    computes it from a stored FC1 output.

    ``SUM_TOP_K`` > 0: C holds one row per token and slot ``r``'s output, times ``route_w[r]``, is
    added atomically into row ``r // SUM_TOP_K`` (C must start zeroed; the summation order varies).
    """
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        gdc_wait_with_memory_clobber()

    if pid_m * BLOCK_SIZE_M >= tl.load(num_tokens_post_padded_ptr):
        return

    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens
    off_expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_row = offs_token // top_k
    a_ptrs = a_ptr + a_row[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = (
        b_ptr + off_expert * stride_be + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn
    )

    if SWIGLU:
        gate_acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    if SWAP_AB:
        accumulator = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)
    else:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k_start in range(0, K, BLOCK_SIZE_K):
        if EVEN_K:
            a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
            b = tl.load(b_ptrs)
            if SWIGLU:
                b_gate = tl.load(b_ptrs + N * stride_bn)
        else:
            k_mask = offs_k < K - k_start
            a = tl.load(a_ptrs, mask=token_mask[:, None] & k_mask[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)
            if SWIGLU:
                b_gate = tl.load(b_ptrs + N * stride_bn, mask=k_mask[:, None], other=0.0)
        if SWAP_AB:
            accumulator = tl.dot(tl.trans(b, (1, 0)), tl.trans(a, (1, 0)), acc=accumulator)
        else:
            accumulator = tl.dot(a, b, acc=accumulator)
        if SWIGLU:
            gate_acc = tl.dot(a, b_gate, acc=gate_acc)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk
    if SWAP_AB:
        accumulator = tl.trans(accumulator, (1, 0))

    a_scale = tl.load(a_scale_ptr + a_row, mask=token_mask, other=0.0)
    b_scale = tl.load(b_scale_ptr + off_expert * stride_bse + offs_bn * stride_bsn)
    accumulator *= a_scale[:, None] * b_scale[None, :]
    if SWIGLU:
        gate_scale = tl.load(b_scale_ptr + off_expert * stride_bse + (N + offs_bn) * stride_bsn)
        gate_acc *= a_scale[:, None] * gate_scale[None, :]
        up = accumulator.to(c_ptr.dtype.element_ty).to(tl.float32)
        gate = gate_acc.to(c_ptr.dtype.element_ty).to(tl.float32)
        if HAS_LIMIT:
            up = tl.minimum(tl.maximum(up, -swiglu_limit), swiglu_limit)
            if CLAMP_AFTER_SILU:
                act = tl.minimum(_silu_ieee(gate), swiglu_limit)
            else:
                act = _silu_ieee(tl.minimum(gate, swiglu_limit))
        else:
            act = _silu_ieee(gate)
        accumulator = act * up

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    if SUM_TOP_K > 0:
        route_w = tl.load(route_w_ptr + offs_token, mask=token_mask, other=0.0)
        accumulator *= route_w[:, None]
        c_ptrs = (
            c_ptr + stride_cm * (offs_token // SUM_TOP_K)[:, None] + stride_cn * offs_cn[None, :]
        )
        tl.atomic_add(c_ptrs, accumulator.to(c_ptr.dtype.element_ty), mask=c_mask, sem="relaxed")
    else:
        c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
        tl.store(c_ptrs, accumulator.to(c_ptr.dtype.element_ty), mask=c_mask)


@triton.jit
def _fused_moe_fp8_per_channel_tma_kernel(
    a_ptr,
    a_scale_ptr,
    b_desc,
    b_scale_ptr,
    c_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N,
    K,
    EM,
    num_valid_tokens,
    stride_am,
    stride_bse,
    stride_cm,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    top_k: tl.constexpr,
    PDL: tl.constexpr = False,
    route_w_ptr=None,
    SUM_TOP_K: tl.constexpr = 0,
):
    """``_fused_moe_fp8_per_channel_kernel`` (swap_ab, ``SUM_TOP_K`` included) with the weight tile loaded
    through the TMA descriptor ``b_desc`` of the (E * N, K) weight rows. Requires N % BLOCK_SIZE_N == 0 and
    K % BLOCK_SIZE_K == 0, so a tile never spans two experts."""
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        gdc_wait_with_memory_clobber()

    if pid_m * BLOCK_SIZE_M >= tl.load(num_tokens_post_padded_ptr):
        return

    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens
    off_expert = tl.load(expert_ids_ptr + pid_m)

    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_row = offs_token // top_k
    a_ptrs = a_ptr + a_row[:, None] * stride_am + offs_k[None, :]
    b_row = off_expert * N + pid_n * BLOCK_SIZE_N
    accumulator = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)
    for k_start in tl.range(0, K, BLOCK_SIZE_K, num_stages=NUM_STAGES):
        a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
        b = b_desc.load([b_row, k_start])
        accumulator = tl.dot(b, tl.trans(a, (1, 0)), acc=accumulator)
        a_ptrs += BLOCK_SIZE_K
    accumulator = tl.trans(accumulator, (1, 0))

    offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    a_scale = tl.load(a_scale_ptr + a_row, mask=token_mask, other=0.0)
    b_scale = tl.load(b_scale_ptr + off_expert.to(tl.int64) * stride_bse + offs_bn)
    accumulator *= a_scale[:, None] * b_scale[None, :]
    if SUM_TOP_K > 0:
        route_w = tl.load(route_w_ptr + offs_token, mask=token_mask, other=0.0)
        accumulator *= route_w[:, None]
        c_ptrs = c_ptr + stride_cm * (offs_token // SUM_TOP_K)[:, None] + offs_bn[None, :]
        tl.atomic_add(
            c_ptrs, accumulator.to(c_ptr.dtype.element_ty), mask=token_mask[:, None], sem="relaxed"
        )
    else:
        c_ptrs = c_ptr + stride_cm * offs_token[:, None] + offs_bn[None, :]
        tl.store(c_ptrs, accumulator.to(c_ptr.dtype.element_ty), mask=token_mask[:, None])


def per_token_quant_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(M, K) BF16 -> (M, K) FP8 and (M,) FP32 per-row dequantization scales."""
    M, K = x.shape
    q = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((M,), dtype=torch.float32, device=x.device)
    if M > 0:
        block_k = triton.next_power_of_2(K)
        _per_token_quant_fp8_kernel[(M,)](
            x,
            q,
            scales,
            K,
            x.stride(0),
            q.stride(0),
            BLOCK_K=block_k,
            FP8_MAX=_FP8_E4M3_MAX,
            num_warps=8 if block_k >= 4096 else 4,
        )
    return q, scales


def _invoke_gemm(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    c: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_valid_tokens: int,
    top_k: int,
    tile: Fp8PerChannelMoeTile,
    pdl: dict,
    swiglu: bool = False,
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
    route_w: torch.Tensor | None = None,
    sum_top_k: int = 0,
) -> None:
    """b: (E, N, K) FP8, b_scale: (E, N) FP32, c: (num_valid_tokens, N).

    ``sum_top_k`` > 0: c is a zeroed (num_valid_tokens / sum_top_k, N) tensor that receives the
    ``route_w``-weighted sum of each token's ``sum_top_k`` slot outputs.

    ``swiglu``: b holds (up | gate) rows and c, (num_valid_tokens, N / 2), receives their SwiGLU
    (``_fused_moe_fp8_per_channel_kernel``'s ``SWIGLU``).
    """
    N, K = b.shape[1], b.shape[2]
    if swiglu:
        N //= 2
    em = sorted_token_ids.shape[0]
    grid = (triton.cdiv(em, tile.block_m) * triton.cdiv(N, tile.block_n),)
    if (
        not swiglu
        and tile.tma
        and tile.swap_ab
        and b.is_contiguous()
        and N % tile.block_n == 0
        and K % tile.block_k == 0
        and a.stride(1) == 1
        and b_scale.stride(1) == 1
        and c.stride(1) == 1
    ):
        _fused_moe_fp8_per_channel_tma_kernel[grid](
            a,
            a_scale,
            _weight_descriptor(b, b.data_ptr(), tile.block_n, tile.block_k),
            b_scale,
            c,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            N,
            K,
            em,
            num_valid_tokens,
            a.stride(0),
            b_scale.stride(0),
            c.stride(0),
            BLOCK_SIZE_M=tile.block_m,
            BLOCK_SIZE_N=tile.block_n,
            BLOCK_SIZE_K=tile.block_k,
            GROUP_SIZE_M=tile.group_m,
            NUM_STAGES=tile.num_stages,
            top_k=top_k,
            num_warps=tile.num_warps,
            route_w_ptr=route_w,
            SUM_TOP_K=sum_top_k,
            **pdl,
        )
        return
    _fused_moe_fp8_per_channel_kernel[grid](
        a,
        a_scale,
        b,
        b_scale,
        c,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        N,
        K,
        em,
        num_valid_tokens,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        b_scale.stride(0),
        b_scale.stride(1),
        c.stride(0),
        c.stride(1),
        BLOCK_SIZE_M=tile.block_m,
        BLOCK_SIZE_N=tile.block_n,
        BLOCK_SIZE_K=tile.block_k,
        GROUP_SIZE_M=tile.group_m,
        top_k=top_k,
        EVEN_K=K % tile.block_k == 0,
        SWAP_AB=tile.swap_ab,
        num_warps=tile.num_warps,
        num_stages=tile.num_stages,
        swiglu_limit=float(swiglu_limit) if swiglu_limit is not None else 0.0,
        SWIGLU=swiglu,
        HAS_LIMIT=swiglu_limit is not None,
        CLAMP_AFTER_SILU=swiglu_clamp_after_silu,
        route_w_ptr=route_w,
        SUM_TOP_K=sum_top_k,
        **pdl,
    )


def _align(
    token_selected_experts: torch.Tensor, block_m: int, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sort (token, expert) pairs by expert into ``block_m``-row expert blocks.

    The returned ``sorted_token_ids`` has a length fixed by the batch shape,
    so the GEMM grid is the same on every call with that shape (CUDA-graph
    safe); blocks past ``num_tokens_post_padded`` exit at once.
    """
    num_pairs = token_selected_experts.numel()
    if num_pairs <= _SMALL_ALIGN_MAX_PAIRS:
        num_m_blocks = min(num_pairs, num_pairs // block_m + num_experts)
        return _moe_align_small(token_selected_experts, block_m, num_experts, num_m_blocks)
    return moe_align_block_size(token_selected_experts, block_m, num_experts)


# Largest (token, expert) pair count aligned by the one-launch align + quantization kernel.
_ALIGN_QUANT_MAX_PAIRS = 4096


def _align_and_quant(
    token_selected_experts: torch.Tensor, x: torch.Tensor, block_m: int, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``_align`` and ``per_token_quant_fp8`` of ``x``; one launch up to
    ``_ALIGN_QUANT_MAX_PAIRS`` pairs."""
    flat_ids = token_selected_experts.reshape(-1)
    num_pairs = flat_ids.shape[0]
    if num_pairs <= _SMALL_ALIGN_MAX_PAIRS or num_pairs > _ALIGN_QUANT_MAX_PAIRS:
        return (*_align(token_selected_experts, block_m, num_experts), *per_token_quant_fp8(x))
    device = x.device
    num_tokens, hidden = x.shape
    num_m_blocks = min(num_pairs, num_pairs // block_m + num_experts)
    num_slots = num_m_blocks * block_m
    sorted_token_ids = torch.empty((num_slots,), dtype=torch.int32, device=device)
    expert_ids = torch.empty((num_m_blocks,), dtype=torch.int32, device=device)
    num_post_pad = torch.empty(1, dtype=torch.int32, device=device)
    num_experts_pow2 = triton.next_power_of_2(num_experts + 1)
    expert_cursor = torch.empty((num_experts_pow2,), dtype=torch.int32, device=device)
    x_q = torch.empty((num_tokens, hidden), dtype=torch.float8_e4m3fn, device=device)
    x_scales = torch.empty((num_tokens,), dtype=torch.float32, device=device)
    _align_quant_kernel[(1 + num_tokens,)](
        flat_ids,
        sorted_token_ids,
        expert_ids,
        num_post_pad,
        expert_cursor,
        x,
        x_q,
        x_scales,
        num_pairs,
        num_slots,
        hidden,
        x.stride(0),
        x_q.stride(0),
        NUM_PAIRS_POW2=triton.next_power_of_2(num_pairs),
        NUM_EXPERTS_POW2=num_experts_pow2,
        BLOCK_SIZE=block_m,
        FILL_BLOCK=1024,
        BLOCK_K=triton.next_power_of_2(hidden),
        FP8_MAX=_FP8_E4M3_MAX,
        num_warps=8,
        **_pdl_kwargs(device),
    )
    return sorted_token_ids, expert_ids, num_post_pad, x_q, x_scales


def run_triton_fp8_per_channel_moe(
    x: torch.Tensor,
    token_selected_experts: torch.Tensor,
    token_final_scales: torch.Tensor,
    w3_w1: torch.Tensor,
    w3_w1_scales: torch.Tensor,
    w2: torch.Tensor,
    w2_scales: torch.Tensor,
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
    output_dtype: torch.dtype | None = None,
    unreduced: bool = False,
    fused_sum: bool = False,
) -> torch.Tensor:
    """SwiGLU MoE forward, FP8 weights with per-channel scales, FP8 per-token activations.

    ``fused_sum``: FC2 adds each pair's weighted output into the (T, H) result atomically (no
    unreduced rows; the summation order, so the rounding, varies run to run).

    ``unreduced``: return ``(rows, None, weights)`` -- the FC2 output of pair ``(t, k)`` in row ``t * K + k`` and the
    routing weights -- for the caller to reduce, instead of the weighted top-k sum.

    Args:
        x: (T, H) BF16 input activations.
        token_selected_experts: (T, K) expert IDs local to ``w3_w1``.
        token_final_scales: (T, K) F32 routing weights.
        w3_w1: (E, 2I, H) FP8 (up | gate) projection weights.
        w3_w1_scales: (E, 2I) F32 per-output-channel scales.
        w2: (E, H, I) FP8 down-projection weights.
        w2_scales: (E, H) F32 per-output-channel scales.
        swiglu_limit: Optional SwiGLU clamp.
        swiglu_clamp_after_silu: Clamp the SiLU output instead of the gate.
        output_dtype: Optional output dtype (default BF16).

    Returns:
        (T, H) output tensor.
    """
    num_tokens, hidden = x.shape
    num_experts, gate_up_size, _ = w3_w1.shape
    intermediate = gate_up_size // 2
    top_k = token_selected_experts.shape[1]
    num_pairs = num_tokens * top_k
    device = x.device
    tiles = select_tile(num_pairs, device.index)
    assert tiles.fc1.block_m == tiles.fc2.block_m
    pdl = _pdl_kwargs(device)

    sorted_token_ids, expert_ids, num_tokens_post_padded, x_q, x_scales = _align_and_quant(
        token_selected_experts, x.contiguous(), tiles.fc1.block_m, num_experts
    )
    ic1 = torch.empty(
        (num_pairs, intermediate if tiles.fc1_swiglu else gate_up_size),
        dtype=torch.bfloat16,
        device=device,
    )
    _invoke_gemm(
        x_q,
        x_scales,
        w3_w1,
        w3_w1_scales,
        ic1,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        num_pairs,
        top_k,
        tiles.fc1,
        pdl,
        swiglu=tiles.fc1_swiglu,
        swiglu_limit=swiglu_limit,
        swiglu_clamp_after_silu=swiglu_clamp_after_silu,
    )

    act_q = torch.empty((num_pairs, intermediate), dtype=torch.float8_e4m3fn, device=device)
    act_scales = torch.empty((num_pairs,), dtype=torch.float32, device=device)
    if num_pairs > 0 and tiles.fc1_swiglu:
        _per_token_quant_fp8_kernel[(num_pairs,)](
            ic1,
            act_q,
            act_scales,
            intermediate,
            ic1.stride(0),
            act_q.stride(0),
            BLOCK_K=triton.next_power_of_2(intermediate),
            FP8_MAX=_FP8_E4M3_MAX,
            num_warps=4,
            **pdl,
        )
    elif num_pairs > 0:
        block_i = triton.next_power_of_2(intermediate)
        _swiglu_per_token_quant_fp8_kernel[(num_pairs,)](
            ic1,
            act_q,
            act_scales,
            intermediate,
            ic1.stride(0),
            act_q.stride(0),
            float(swiglu_limit) if swiglu_limit is not None else 0.0,
            HAS_LIMIT=swiglu_limit is not None,
            CLAMP_AFTER_SILU=swiglu_clamp_after_silu,
            BLOCK_I=block_i,
            FP8_MAX=_FP8_E4M3_MAX,
            num_warps=4,
            **pdl,
        )

    if fused_sum and not unreduced:
        output = torch.zeros(
            (num_tokens, hidden), dtype=output_dtype or torch.bfloat16, device=device
        )
        _invoke_gemm(
            act_q,
            act_scales,
            w2,
            w2_scales,
            output,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            num_pairs,
            1,
            tiles.fc2,
            pdl,
            route_w=token_final_scales.reshape(-1).contiguous().float(),
            sum_top_k=top_k,
        )
        return output
    ic2 = torch.empty((num_pairs, hidden), dtype=torch.bfloat16, device=device)
    _invoke_gemm(
        act_q,
        act_scales,
        w2,
        w2_scales,
        ic2,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        num_pairs,
        1,
        tiles.fc2,
        pdl,
    )
    if unreduced:
        return ic2, None, token_final_scales.contiguous()
    output = torch.empty((num_tokens, hidden), dtype=output_dtype or torch.bfloat16, device=device)
    if num_tokens > 0:
        block_h = 1024
        _moe_topk_sum_kernel[(num_tokens, triton.cdiv(hidden, block_h))](
            ic2,
            token_final_scales.contiguous(),
            output,
            hidden,
            TOP_K=top_k,
            BLOCK_H=block_h,
            **pdl,
        )
    return output


def reference_fp8_per_channel_moe(
    x: torch.Tensor,
    token_selected_experts: torch.Tensor,
    token_final_scales: torch.Tensor,
    w3_w1: torch.Tensor,
    w3_w1_scales: torch.Tensor,
    w2: torch.Tensor,
    w2_scales: torch.Tensor,
    quantize_activations: bool = True,
) -> torch.Tensor:
    """PyTorch reference for tests.

    With ``quantize_activations`` it takes the kernel's quantization steps;
    without, the activations stay in FP32 (the weights stay FP8).
    """
    intermediate = w3_w1.shape[1] // 2
    if quantize_activations:
        x_q, x_s = per_token_quant_fp8(x.contiguous())
        xd = x_q.float() * x_s[:, None]
    else:
        xd = x.float()
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for t in range(x.shape[0]):
        for k in range(token_selected_experts.shape[1]):
            e = int(token_selected_experts[t, k])
            w31 = w3_w1[e].float() * w3_w1_scales[e].float()[:, None]
            h = (xd[t] @ w31.T).to(torch.bfloat16).float()
            up, gate = h[:intermediate], h[intermediate:]
            y = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16).float()
            if quantize_activations:
                amax = y.abs().max().clamp_min(1e-10)
                y = (y * (_FP8_E4M3_MAX / amax)).to(torch.float8_e4m3fn).float() * (
                    amax / _FP8_E4M3_MAX
                )
            w2d = w2[e].float() * w2_scales[e].float()[:, None]
            o = (y @ w2d.T).to(torch.bfloat16).float()
            out[t] += token_final_scales[t, k].float() * o
    return out.to(x.dtype)
