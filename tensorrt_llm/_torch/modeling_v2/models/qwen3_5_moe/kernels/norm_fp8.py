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
"""(Add +) or gated RMSNorm fused with dynamic per-token FP8 quantization, and a MoE block's
shared-expert gate fused into the add + RMSNorm (with or without that quantization).

The quantization matches ``vectorized_per_token_fp8_quant`` on the normed output.
"""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

FP8_E4M3_MAX = 448.0
FP8_MIN_SCALE = 1.0 / (FP8_E4M3_MAX * 512.0)


@triton.jit
def _quantize_fp8_per_token(y, MIN_SCALE: tl.constexpr):
    """y: fp32 values of one token (any shape). Returns (fp8 codes as fp32, scale)."""
    amax = tl.max(tl.abs(y))
    scale = tl.maximum(tl.math.div_rn(amax, 448.0), MIN_SCALE)
    q = tl.clamp(tl.math.div_rn(y, scale), -448.0, 448.0)
    return q, scale


@triton.jit
def _add_rms_norm_fp8_per_token_kernel(
    X,
    R,
    W,
    Y,
    Q,
    S,
    stride_x,
    stride_r,
    stride_y,
    stride_q,
    N,
    eps,
    SH,
    GL,
    stride_sh,
    C,
    stride_c,
    BLOCK_N: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    WEIGHT_IS_DELTA: tl.constexpr,
    MIN_SCALE: tl.constexpr,
    HAS_GATE: tl.constexpr = False,
    QUANT: tl.constexpr = True,
    HAS_RESIDUAL_COPY: tl.constexpr = False,
    TW=None,
    PERM=None,
    num_pairs=0,
    TOP_K: tl.constexpr = 0,
    HAS_PERM: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    if TOP_K > 0:
        # x = sum_k TW[row, k] * X[pair row], rounded to the activation dtype as the MoE's own top-k sum stores it.
        x = tl.zeros([BLOCK_N], dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            pair = row * TOP_K + k
            if HAS_PERM:
                pair = tl.load(PERM + pair).to(tl.int64)
            w_k = tl.load(TW + row * TOP_K + k)
            x_k = tl.load(X + pair * stride_x + cols, mask=mask & (pair < num_pairs), other=0.0)
            x += w_k * x_k.to(tl.float32)
        x = x.to(X.dtype.element_ty).to(tl.float32)
    else:
        x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_GATE:
        # x + sigmoid(gate logit) * shared, rounded to the activation dtype as a separate
        # fused_sigmoid_gate_mul_add would store it.
        g = tl.sigmoid(tl.load(GL + row).to(tl.float32))
        sh = tl.load(SH + row * stride_sh + cols, mask=mask, other=0.0).to(tl.float32)
        x = (x + g * sh).to(X.dtype.element_ty).to(tl.float32)
    if HAS_RESIDUAL:
        x += tl.load(R + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(R + row * stride_r + cols, x.to(R.dtype.element_ty), mask=mask)
        if HAS_RESIDUAL_COPY:
            tl.store(C + row * stride_c + cols, x.to(R.dtype.element_ty), mask=mask)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / N + eps)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    if WEIGHT_IS_DELTA:
        w += 1.0
    y = (x * rstd * w).to(Y.dtype.element_ty)
    tl.store(Y + row * stride_y + cols, y, mask=mask)
    if QUANT:
        q, scale = _quantize_fp8_per_token(tl.where(mask, y.to(tl.float32), 0.0), MIN_SCALE)
        tl.store(Q + row * stride_q + cols, q.to(Q.dtype.element_ty), mask=mask)
        tl.store(S + row, scale)


def add_rms_norm_fp8_per_token(
    x: torch.Tensor,
    residual: Optional[torch.Tensor],
    weight: torch.Tensor,
    eps: float,
    weight_is_delta: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (y, fp8(y), fp32 scale [M, 1]) for y = rmsnorm(x [+ residual]).

    Updates ``residual`` in place; ``weight_is_delta`` scales by (1 + weight).
    """
    M, N = x.shape
    assert x.stride(-1) == 1 and (residual is None or residual.stride(-1) == 1)
    y = torch.empty_like(x)
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scale = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    if M == 0:
        return y, q, scale
    block_n = triton.next_power_of_2(N)
    with torch.cuda.device(x.device.index):
        _add_rms_norm_fp8_per_token_kernel[(M,)](
            x,
            residual,
            weight,
            y,
            q,
            scale,
            x.stride(0),
            residual.stride(0) if residual is not None else 0,
            y.stride(0),
            q.stride(0),
            N,
            eps,
            x,
            x,
            0,
            x,
            0,
            BLOCK_N=block_n,
            HAS_RESIDUAL=residual is not None,
            WEIGHT_IS_DELTA=weight_is_delta,
            MIN_SCALE=FP8_MIN_SCALE,
            # Wide CTAs while the grid is small; narrower ones past ~2k rows.
            num_warps=16 if M <= 2048 else 4,
        )
    return y, q, scale


def _launch_gate_add_rms_norm(
    x, shared, gate_logits, residual, weight, eps, weight_is_delta, y, q, scale, residual_copy=None
):
    # x: the routed output [M, N], or a MoE's unreduced (pair rows, perm or None, weights [M, K]).
    rows, perm, tw = x if isinstance(x, tuple) else (x, None, None)
    M, N = residual.shape
    x = rows
    assert x.stride(-1) == 1 and residual.stride(-1) == 1 and shared.stride(-1) == 1
    assert shared.shape == residual.shape and gate_logits.numel() == M
    if residual_copy is not None:
        assert residual_copy.shape == residual.shape and residual_copy.stride(-1) == 1
        assert residual_copy.dtype == residual.dtype
    if M == 0:
        return
    gate_flat = gate_logits.reshape(M)
    if gate_flat.stride(0) != 1:
        gate_flat = gate_flat.contiguous()
    quant = q is not None
    with torch.cuda.device(x.device.index):
        _add_rms_norm_fp8_per_token_kernel[(M,)](
            x,
            residual,
            weight,
            y,
            q if quant else y,
            scale if quant else y,
            x.stride(0),
            residual.stride(0),
            y.stride(0),
            q.stride(0) if quant else 0,
            N,
            eps,
            shared,
            gate_flat,
            shared.stride(0),
            residual_copy if residual_copy is not None else residual,
            residual_copy.stride(0) if residual_copy is not None else 0,
            BLOCK_N=triton.next_power_of_2(N),
            HAS_RESIDUAL=True,
            WEIGHT_IS_DELTA=weight_is_delta,
            MIN_SCALE=FP8_MIN_SCALE,
            HAS_GATE=True,
            QUANT=quant,
            HAS_RESIDUAL_COPY=residual_copy is not None,
            TW=tw,
            PERM=perm,
            num_pairs=x.shape[0],
            TOP_K=tw.shape[1] if tw is not None else 0,
            HAS_PERM=perm is not None,
            num_warps=16 if M <= 2048 else 4,
        )


def gate_add_rms_norm_fp8_per_token(
    x: torch.Tensor,
    shared: torch.Tensor,
    gate_logits: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    weight_is_delta: bool,
    residual_copy: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``add_rms_norm_fp8_per_token`` of ``x + sigmoid(gate_logits) * shared``: a MoE block's routed
    output, its shared expert's output and per-token gate logits, then the residual add, RMSNorm and
    per-token FP8 quantization, bit for bit the separate gate kernel followed by that op. ``x`` may also be a MoE's
    unreduced ``(rows, perm, weights)``: its weighted top-k sum is then taken here, bit for bit the MoE's own.
    ``residual_copy``, when given, also receives the updated residual (any row stride).
    """
    y = torch.empty_like(residual)
    q = torch.empty_like(residual, dtype=torch.float8_e4m3fn)
    scale = torch.empty((residual.shape[0], 1), dtype=torch.float32, device=residual.device)
    _launch_gate_add_rms_norm(
        x, shared, gate_logits, residual, weight, eps, weight_is_delta, y, q, scale, residual_copy
    )
    return y, q, scale


def gate_add_rms_norm(
    x: torch.Tensor,
    shared: torch.Tensor,
    gate_logits: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    weight_is_delta: bool,
    residual_copy: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``gate_add_rms_norm_fp8_per_token`` without the quantization: returns the normed output."""
    y = torch.empty_like(residual)
    _launch_gate_add_rms_norm(
        x, shared, gate_logits, residual, weight, eps, weight_is_delta, y, None, None, residual_copy
    )
    return y


@triton.jit
def _gated_rms_norm_fp8_per_token_kernel(
    X,
    Z,
    W,
    Q,
    S,
    stride_x,
    stride_z,
    stride_q,
    eps,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    MIN_SCALE: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, HEADS)[:, None] * D + tl.arange(0, D)[None, :]
    x = tl.load(X + tok * stride_x + offs).to(tl.float32)
    z = tl.load(Z + tok * stride_z + offs).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / D + eps)
    w = tl.load(W + tl.arange(0, D)).to(tl.float32)
    y = x * rstd[:, None] * w[None, :] * (z * tl.sigmoid(z))
    y = y.to(X.dtype.element_ty).to(tl.float32)
    q, scale = _quantize_fp8_per_token(y, MIN_SCALE)
    tl.store(Q + tok * stride_q + offs, q.to(Q.dtype.element_ty))
    tl.store(S + tok, scale)


def gated_rms_norm_fp8_per_token(
    x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-head RMSNorm of ``x`` ``[T, heads, D]`` gated by ``z * sigmoid(z)`` (``z`` ``[T, heads, D]``, any token
    stride), then dynamic per-token FP8 quantization over ``heads * D``: returns (fp8 ``[T, heads * D]``, fp32 scale
    ``[T, 1]``), bit for bit ``rms_norm_gated_token_major`` followed by ``vectorized_per_token_fp8_quant``."""
    T, heads, d = x.shape
    assert z.shape == x.shape and x.stride()[1:] == (d, 1) and z.stride()[1:] == (d, 1)
    q = torch.empty((T, heads * d), dtype=torch.float8_e4m3fn, device=x.device)
    scale = torch.empty((T, 1), dtype=torch.float32, device=x.device)
    if T == 0:
        return q, scale
    with torch.cuda.device(x.device.index):
        _gated_rms_norm_fp8_per_token_kernel[(T,)](
            x, z, weight, q, scale, x.stride(0), z.stride(0), q.stride(0), eps,
            HEADS=heads, D=d, MIN_SCALE=FP8_MIN_SCALE, num_warps=8,
        )  # fmt: skip
    return q, scale
