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
"""MoE forward on vLLM's SM90 CUTLASS 3.x grouped GEMM with per-token / per-channel FP8 scales.

The GEMM and the routing-data kernels are compiled on first use as a torch
extension (``csrc/``); the per-token quantization (which writes each token to
its pairs' expert-sorted rows), the SwiGLU and the weighted unpermute are
Triton kernels.
"""

import functools
import os
from pathlib import Path

import torch
import triton
import triton.language as tl

from ..moe_triton import _FP8_E4M3_MAX, _swiglu_per_token_quant_fp8_kernel

_CSRC = Path(__file__).resolve().parent / "csrc"
_REPO_ROOT = Path(__file__).resolve().parents[8]


def _cutlass_root() -> Path:
    """CUTLASS headers: ``TRTLLM_CUTLASS_DIR``, else the C++ build's copy, else 3rdparty."""
    env = os.environ.get("TRTLLM_CUTLASS_DIR")
    candidates = [Path(env)] if env else []
    candidates += [
        _REPO_ROOT / "cpp" / "build" / "_deps" / "cutlass-src",
        _REPO_ROOT / "3rdparty" / "cutlass",
    ]
    for root in candidates:
        if (root / "include" / "cutlass" / "cutlass.h").exists():
            return root
    raise RuntimeError(f"CUTLASS headers not found in {[str(c) for c in candidates]}")


@functools.cache
def load_extension():
    """Compile (once per build directory) and import the CUDA extension."""
    from torch.utils.cpp_extension import load

    cutlass = _cutlass_root()
    return load(
        name="qwen3_5_moe_sm90_cutlass_fp8_pc_moe",
        sources=[str(_CSRC / "grouped_mm_c3x_sm90.cu")],
        extra_include_paths=[
            str(_CSRC),
            str(cutlass / "include"),
            str(cutlass / "tools" / "util" / "include"),
        ],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-gencode=arch=compute_90a,code=sm_90a",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "-DCUTLASS_ENABLE_GDC_FOR_SM90=1",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        ],
        verbose=bool(os.environ.get("TRTLLM_VLLM_CUTLASS_VERBOSE_BUILD")),
    )


@triton.jit
def _quant_scatter_rows_kernel(
    x_ptr,
    perm_ptr,
    q_ptr,
    s_ptr,
    K,
    num_rows,
    stride_x,
    stride_q,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    """Quantizes token t's row to FP8 as ``_per_token_quant_fp8_kernel`` does and writes it, with its dequantization
    scale, to the permuted rows ``perm[t * TOP_K + k]`` of its pairs (pairs at ``num_rows`` have no row)."""
    t = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    x = tl.load(x_ptr + t * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    quant_scale = tl.math.div_rn(FP8_MAX, tl.maximum(tl.max(tl.abs(x)), 1e-10))
    q = (x * quant_scale).to(tl.float8e4nv)
    scale = tl.math.div_rn(1.0, quant_scale)
    for k in tl.static_range(TOP_K):
        row = tl.load(perm_ptr + t * TOP_K + k).to(tl.int64)
        if row < num_rows:
            tl.store(q_ptr + row * stride_q + offs, q, mask=mask)
            tl.store(s_ptr + row, scale)


@triton.jit
def _unpermute_topk_sum_kernel(
    in_ptr,
    perm_ptr,
    weights_ptr,
    out_ptr,
    hidden,
    num_rows,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """out[t, :] = sum_k weights[t, k] * in[perm[t * TOP_K + k], :] in FP32."""
    t = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < hidden
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        row = tl.load(perm_ptr + t * TOP_K + k).to(tl.int64)
        valid = row < num_rows
        weight = tl.load(weights_ptr + t * TOP_K + k).to(tl.float32)
        x = tl.load(in_ptr + row * hidden + offs, mask=mask & valid, other=0.0)
        acc += weight * x.to(tl.float32)
    tl.store(out_ptr + t * hidden + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


@functools.lru_cache(maxsize=None)
def _strides(num_experts: int, value: int, device: torch.device) -> torch.Tensor:
    """One stride per expert; cached, so graph replays read a tensor filled once, outside any capture."""
    return torch.full((num_experts,), value, dtype=torch.int64, device=device)


def run_vllm_cutlass_fp8_per_channel_moe(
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
) -> torch.Tensor:
    """Same contract as ``run_triton_fp8_per_channel_moe``, on the vLLM CUTLASS grouped GEMM; ``unreduced`` returns
    ``(rows, perm, weights)``, pair ``(t, k)`` in row ``perm[t * K + k]``.

    Args:
        x: (T, H) BF16 input activations.
        token_selected_experts: (T, K) expert IDs local to ``w3_w1``.
        token_final_scales: (T, K) F32 routing weights.
        w3_w1: (E, 2I, H) FP8 (up | gate) projection weights.
        w3_w1_scales: (E, 2I) F32 per-output-channel scales.
        w2: (E, H, I) FP8 down-projection weights.
        w2_scales: (E, H) F32 per-output-channel scales.
    """
    ext = load_extension()
    num_tokens, hidden = x.shape
    num_experts, gate_up_size, _ = w3_w1.shape
    intermediate = gate_up_size // 2
    top_k = token_selected_experts.shape[1]
    num_rows = num_tokens * top_k
    device = x.device
    if num_tokens == 0:
        return torch.empty((0, hidden), dtype=output_dtype or torch.bfloat16, device=device)

    topk_ids = token_selected_experts.to(torch.int32).contiguous()
    expert_offsets, ps1, ps2, _, output_perm = ext.get_moe_mm_data(
        topk_ids, num_experts, intermediate, hidden
    )
    expert_offsets = expert_offsets[:-1]

    # Rows of pairs routed outside [0, num_experts) belong to no expert group and stay unwritten.
    x = x.contiguous()
    a1 = torch.empty((num_rows, hidden), dtype=torch.float8_e4m3fn, device=device)
    a1_scales = torch.empty((num_rows,), dtype=torch.float32, device=device)
    block_k = triton.next_power_of_2(hidden)
    _quant_scatter_rows_kernel[(num_tokens,)](
        x,
        output_perm,
        a1,
        a1_scales,
        hidden,
        num_rows,
        x.stride(0),
        a1.stride(0),
        TOP_K=top_k,
        BLOCK_K=block_k,
        FP8_MAX=_FP8_E4M3_MAX,
        num_warps=8 if block_k >= 4096 else 4,
    )

    ic1 = torch.empty((num_rows, gate_up_size), dtype=torch.bfloat16, device=device)
    ext.moe_mm(
        ic1,
        a1,
        w3_w1,
        a1_scales,
        w3_w1_scales,
        expert_offsets,
        ps1,
        _strides(num_experts, hidden, device),
        _strides(num_experts, hidden, device),
        _strides(num_experts, gate_up_size, device),
        True,
        True,
    )

    a2 = torch.empty((num_rows, intermediate), dtype=torch.float8_e4m3fn, device=device)
    a2_scales = torch.empty((num_rows,), dtype=torch.float32, device=device)
    # One row per program, one warp per 512 columns of the padded row, clamped to [2, 8] warps.
    block_i = triton.next_power_of_2(intermediate)
    _swiglu_per_token_quant_fp8_kernel[(num_rows,)](
        ic1,
        a2,
        a2_scales,
        intermediate,
        ic1.stride(0),
        a2.stride(0),
        float(swiglu_limit) if swiglu_limit is not None else 0.0,
        HAS_LIMIT=swiglu_limit is not None,
        CLAMP_AFTER_SILU=swiglu_clamp_after_silu,
        BLOCK_I=block_i,
        FP8_MAX=_FP8_E4M3_MAX,
        num_warps=min(8, max(2, block_i // 512)),
    )

    ic2 = torch.empty((num_rows, hidden), dtype=torch.bfloat16, device=device)
    ext.moe_mm(
        ic2,
        a2,
        w2,
        a2_scales,
        w2_scales,
        expert_offsets,
        ps2,
        _strides(num_experts, intermediate, device),
        _strides(num_experts, intermediate, device),
        _strides(num_experts, hidden, device),
        True,
        True,
    )

    if unreduced:
        return ic2, output_perm, token_final_scales.contiguous()
    output = torch.empty((num_tokens, hidden), dtype=output_dtype or torch.bfloat16, device=device)
    block_h = 1024
    _unpermute_topk_sum_kernel[(num_tokens, triton.cdiv(hidden, block_h))](
        ic2,
        output_perm,
        token_final_scales.contiguous(),
        output,
        hidden,
        num_rows,
        TOP_K=top_k,
        BLOCK_H=block_h,
    )
    return output
