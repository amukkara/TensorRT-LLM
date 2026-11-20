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
extension (``csrc/``); the per-token quantization, the SwiGLU and the weighted
unpermute are Triton kernels.
"""

import functools
import os
from pathlib import Path

import torch
import triton
import triton.language as tl

from ..fused_moe_triton_fp8_block_scale import _FP8_E4M3_MAX
from ..fused_moe_triton_fp8_per_channel import (
    _swiglu_per_token_quant_fp8_kernel,
    per_token_quant_fp8,
)

_CSRC = Path(__file__).resolve().parent / "csrc"
_REPO_ROOT = Path(__file__).resolve().parents[5]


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
        name="trtllm_vllm_cutlass_fp8_pc_moe",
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
def _gather_rows_kernel(
    src_ptr,
    src_scale_ptr,
    dst_ptr,
    dst_scale_ptr,
    perm_ptr,
    K,
    stride_src,
    stride_dst,
    BLOCK_K: tl.constexpr,
):
    """dst[r] = src[perm[r]], dst_scale[r] = src_scale[perm[r]] (zero for perm < 0)."""
    r = tl.program_id(0).to(tl.int64)
    src_row = tl.load(perm_ptr + r).to(tl.int64)
    valid = src_row >= 0
    src_row = tl.where(valid, src_row, 0)
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        x = tl.load(src_ptr + src_row * stride_src + offs, mask=mask & valid, other=0.0)
        tl.store(dst_ptr + r * stride_dst + offs, x, mask=mask)
    s = tl.load(src_scale_ptr + src_row)
    tl.store(dst_scale_ptr + r, tl.where(valid, s, 0.0))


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


def _strides(num_experts: int, value: int, device: torch.device) -> torch.Tensor:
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
) -> torch.Tensor:
    """Same contract as ``run_triton_fp8_per_channel_moe``, on the vLLM CUTLASS grouped GEMM.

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
    output = torch.empty((num_tokens, hidden), dtype=output_dtype or torch.bfloat16, device=device)
    if num_tokens == 0:
        return output

    topk_ids = token_selected_experts.to(torch.int32).contiguous()
    expert_offsets, ps1, ps2, input_perm, output_perm = ext.get_moe_mm_data(
        topk_ids, num_experts, intermediate, hidden
    )
    expert_offsets = expert_offsets[:-1]

    x_q, x_scales = per_token_quant_fp8(x.contiguous())
    a1 = torch.empty((num_rows, hidden), dtype=torch.float8_e4m3fn, device=device)
    a1_scales = torch.empty((num_rows,), dtype=torch.float32, device=device)
    _gather_rows_kernel[(num_rows,)](
        x_q, x_scales, a1, a1_scales, input_perm, hidden, x_q.stride(0), a1.stride(0), BLOCK_K=1024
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
        BLOCK_I=triton.next_power_of_2(intermediate),
        FP8_MAX=_FP8_E4M3_MAX,
        num_warps=4,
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
