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
"""SwiGLU followed by per-token FP8 quantization, in one launch.

Produces the input an FP8 rowwise (per-token activation scale) ``down_proj`` consumes: the
``silu_and_mul`` output rounded to the activation dtype, then quantized as
``rms_norm_fp8_per_token._quantize_fp8_per_token`` does, so the codes and scales are bit for bit
those of ``silu_and_mul`` followed by ``vectorized_per_token_fp8_quant``.
"""

from typing import Tuple

import torch
import triton
import triton.language as tl

from ..flashinfer_utils import get_env_enable_pdl
from .fla.op import gdc_wait_with_memory_clobber
from .rms_norm_fp8_per_token import FP8_MIN_SCALE, _quantize_fp8_per_token


@triton.jit
def _round(x, dtype: tl.constexpr):
    """``x`` (fp32) rounded to nearest-even ``dtype`` and widened back. An opaque conversion: the
    compiler would otherwise fold an ``x.to(dtype).to(tl.float32)`` round trip away."""
    if dtype == tl.bfloat16:
        y = tl.inline_asm_elementwise(
            "cvt.rn.bf16.f32 $0, $1;", "=h,r", [x], dtype=tl.bfloat16, is_pure=True, pack=1
        )
    else:
        y = tl.inline_asm_elementwise(
            "cvt.rn.f16.f32 $0, $1;", "=h,r", [x], dtype=tl.float16, is_pure=True, pack=1
        )
    return y.to(tl.float32)


@triton.jit
def _silu_and_mul_fp8_per_token_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    d,
    stride_x,
    stride_q,
    swiglu_alpha: tl.constexpr,
    swiglu_beta: tl.constexpr,
    BLOCK: tl.constexpr,
    MIN_SCALE: tl.constexpr,
    PDL: tl.constexpr = False,
):
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        gdc_wait_with_memory_clobber()
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < d
    a = tl.load(x_ptr + row * stride_x + offsets, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(x_ptr + row * stride_x + d + offsets, mask=mask, other=0.0).to(tl.float32)
    # The expression of swiglu.silu_and_mul_kernel, rounded as its output store rounds.
    y = _round(a * tl.sigmoid(swiglu_alpha * a) * (b + swiglu_beta), x_ptr.dtype.element_ty)
    q, scale = _quantize_fp8_per_token(tl.where(mask, y, 0.0), MIN_SCALE)
    tl.store(q_ptr + row * stride_q + offsets, q.to(q_ptr.dtype.element_ty), mask=mask)
    tl.store(s_ptr + row, scale)


@torch.library.custom_op("trtllm::silu_and_mul_fp8_per_token", mutates_args=())
def silu_and_mul_fp8_per_token(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``silu(x[:, :d]) * x[:, d:]`` quantized to FP8 E4M3 with one fp32 scale per row.

    Args:
        x: ``[M, 2 * d]`` bf16 / fp16, unit stride in the last dimension.

    Returns:
        ``(q [M, d] float8_e4m3fn, scale [M, 1] fp32)`` with ``y ~= q * scale``.
    """
    M, n = x.shape
    d = n // 2
    assert n % 2 == 0 and x.stride(-1) == 1 and x.dtype in (torch.bfloat16, torch.float16)
    q = torch.empty((M, d), dtype=torch.float8_e4m3fn, device=x.device)
    scale = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    if M == 0:
        return q, scale
    pdl = get_env_enable_pdl() and torch.cuda.get_device_capability(x.device)[0] >= 9
    with torch.cuda.device(x.device.index):
        _silu_and_mul_fp8_per_token_kernel[(M,)](
            x,
            q,
            scale,
            d,
            x.stride(0),
            q.stride(0),
            swiglu_alpha=1.0,
            swiglu_beta=0.0,
            BLOCK=triton.next_power_of_2(d),
            MIN_SCALE=FP8_MIN_SCALE,
            num_warps=4 if d <= 2048 else 8,
            PDL=pdl,
            launch_pdl=pdl,
        )
    return q, scale


@silu_and_mul_fp8_per_token.register_fake
def _(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    M, n = x.shape
    return (
        x.new_empty((M, n // 2), dtype=torch.float8_e4m3fn),
        x.new_empty((M, 1), dtype=torch.float32),
    )
