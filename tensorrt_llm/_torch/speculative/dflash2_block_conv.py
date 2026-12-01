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
"""DFlash 2 block-local grouped convolution in one Triton launch.

``Conv(x)_t = sum_i (base[i] + delta[t, i]) * x_{t-i}`` over the taps that stay inside ``t``'s
drafted block (``modeling_dflash.dflash2_grouped_conv``). The kernel rounds every intermediate to
the activation dtype in the order of that function's elementwise ops, so its output is bit for bit
the same.
"""

import torch
import triton
import triton.language as tl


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
def _dflash2_grouped_conv_kernel(
    x_ptr,
    delta_ptr,
    base_ptr,
    out_ptr,
    stride_x,
    stride_delta_t,
    stride_delta_tap,
    stride_base,
    stride_out,
    HIDDEN: tl.constexpr,
    TAPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < HIDDEN
    groups = cols // GROUP_SIZE
    position = t % BLOCK_SIZE
    dtype = out_ptr.dtype.element_ty

    # Each product and sum is taken in fp32 and rounded to the activation dtype, as the separate
    # bf16 / fp16 elementwise ops round theirs.
    base = tl.load(base_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    delta = tl.load(delta_ptr + t * stride_delta_t + groups, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + t * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    out = _round(_round(base + delta, dtype) * x, dtype)
    for tap in tl.static_range(1, TAPS):
        base = tl.load(base_ptr + tap * stride_base + cols, mask=mask, other=0.0).to(tl.float32)
        delta = tl.load(
            delta_ptr + t * stride_delta_t + tap * stride_delta_tap + groups, mask=mask, other=0.0
        ).to(tl.float32)
        shifted = tl.load(
            x_ptr + (t - tap) * stride_x + cols, mask=mask & (t >= tap), other=0.0
        ).to(tl.float32)
        term = _round(_round(base + delta, dtype) * shifted, dtype)
        term = _round(term * tl.where(position >= tap, 1.0, 0.0), dtype)
        out = _round(out + term, dtype)
    tl.store(out_ptr + t * stride_out + cols, out.to(dtype), mask=mask)


def dflash2_grouped_conv_fused(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base_kernel: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    """``dflash2_grouped_conv`` in one launch; same arguments and output.

    Args:
        hidden_states: ``[B * block_size, hidden_size]``, request-major, contiguous rows.
        delta: ``[B * block_size, taps, hidden_size // group_size]``, unit stride in the last dim.
        base_kernel: ``[taps, hidden_size]``.
    """
    num_tokens, hidden = hidden_states.shape
    taps = base_kernel.shape[0]
    assert hidden_states.dtype in (torch.bfloat16, torch.float16)
    assert delta.dtype == base_kernel.dtype == hidden_states.dtype
    assert hidden_states.stride(-1) == 1 and delta.stride(-1) == 1 and base_kernel.stride(-1) == 1
    out = torch.empty_like(hidden_states)
    if num_tokens == 0:
        return out
    block_h = min(triton.next_power_of_2(hidden), 4096)
    _dflash2_grouped_conv_kernel[(num_tokens, triton.cdiv(hidden, block_h))](
        hidden_states,
        delta,
        base_kernel,
        out,
        hidden_states.stride(0),
        delta.stride(0),
        delta.stride(1),
        base_kernel.stride(0),
        out.stride(0),
        HIDDEN=hidden,
        TAPS=taps,
        GROUP_SIZE=group_size,
        BLOCK_SIZE=block_size,
        BLOCK_H=block_h,
        num_warps=4,
    )
    return out
