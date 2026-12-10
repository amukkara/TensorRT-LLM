# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routed experts on FlashInfer's SM12x NVFP4 W4A4 MoE (``B12xMoEWrapper``, which picks its micro, static or
dynamic kernel per call from the routed row count).

The experts are an NVFP4 checkpoint's as stored (see weights.py): packed E2M1 weights with the up rows before the
gate rows, and 128x4-swizzled E4M3 block scales, viewed in the kernel's MMA layout without a copy. The wrapper's
``input_global_scale`` lets ``w1_alpha`` be the per-expert weight dequantization scale itself, so the block scales
keep the checkpoint's normalization; FC2's alpha is the weight dequantization scale times the FC2 input scale.
Activation global scales are dequantization scales (``amax / (6 * 448)``): FC1's is taken on each call from the
per-token FP8 scales the preceding norm already wrote, FC2's is the layer's calibrated one (the smallest of the
layer's per-expert scales).

One wrapper per layer (each caches its weight views and its FC1 alpha folded with the input scale) shares one set
of workspaces and one output buffer, since the layers run one after another on one stream; the routed output is a
view of that buffer, valid until the next layer's call. One small kernel per call (`scale_and_fold`) writes the FC1
input scale and the layer's folded FC1 alpha in place, into the buffers the wrapper prepared: the wrapper keys its
fold on those ordinary tensors' versions, which a kernel's writes leave unchanged, so it neither refolds nor
launches anything besides its MoE kernel. The wrapper compiles its kernels on first use
and refuses to under graph capture, so `NvFp4Moe.precompile` runs every token bucket (`token_buckets`: each decode
graph size and breakable prefill bucket of the target's configs) and prepares every layer before warmup.
"""

from __future__ import annotations

import time

import torch
import triton
import triton.language as tl
from flashinfer import B12xMoEWrapper
from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout

from tensorrt_llm.logger import logger

# E2M1 max * E4M3 max: an NVFP4 global dequantization scale is amax / _FP4_E4M3_MAX.
_FP4_E4M3_MAX = 6.0 * 448.0


@triton.jit
def _scale_and_fold_kernel(
    s_ptr,
    alpha_ptr,
    scale_ptr,
    fold_ptr,
    n,
    E: tl.constexpr,
    MUL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """``g = MUL * max(s)`` over ``n`` positive FP32 values; ``scale[:E] = g`` and ``fold[:E] = alpha[:E] * g``."""
    e = tl.arange(0, E)
    alpha = tl.load(alpha_ptr + e)  # issued before the reduction so the two loads overlap
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        acc = tl.maximum(acc, tl.load(s_ptr + offs, mask=offs < n, other=0.0))
    g = MUL * tl.maximum(tl.max(acc), 1e-30)
    tl.store(scale_ptr + e, tl.zeros([E], dtype=tl.float32) + g)
    tl.store(fold_ptr + e, alpha * g)


def scale_and_fold(
    token_scale: torch.Tensor, alpha: torch.Tensor, scale: torch.Tensor, fold: torch.Tensor
) -> None:
    """FC1's NVFP4 input dequantization scale ``amax / (6 * 448)``, from per-token FP8 scales ``amax_t / 448``, into
    every element of ``scale`` (one per expert), and the per-expert ``alpha`` times it into ``fold``."""
    block = min(4096, max(128, triton.next_power_of_2(token_scale.numel())))
    _scale_and_fold_kernel[(1,)](
        token_scale,
        alpha,
        scale,
        fold,
        token_scale.numel(),
        E=scale.numel(),
        MUL=448.0 / _FP4_E4M3_MAX,
        BLOCK=block,
        num_warps=8 if block > 1024 else 4,
    )


def token_buckets(max_num_tokens: int) -> list[int]:
    """1-16 in powers of two, 32-512 in steps of 32, then steps of 1024 up to ``max_num_tokens``."""
    buckets = [1, 2, 4, 8, 16, *range(32, 513, 32), *range(1024, max_num_tokens + 1, 1024)]
    return sorted({b for b in buckets if b <= max_num_tokens} | {max_num_tokens})


class NvFp4Moe:
    """Per-layer ``B12xMoEWrapper`` calls over each layer's ``w13 / w13_sf / w13_gs / w2 / w2_sf / w2_gs / a2_gs``
    (weights.nvfp4_expert_layer)."""

    def __init__(
        self, cfg, max_num_tokens: int, device, layers: list[dict], buckets: list[int] | None = None
    ):
        self.H, self.I = cfg.hidden_size, cfg.moe_intermediate_size
        self.E, self.K = cfg.num_experts, cfg.num_experts_per_tok
        self.buckets = sorted(buckets) if buckets else token_buckets(max_num_tokens)
        self.max_num_tokens = max(max_num_tokens, self.buckets[-1])
        self.device = device
        # Ordinary (not inference) tensors, so the wrapper folds them once, when it prepares a layer.
        with torch.inference_mode(False):
            self.fc1_scale = torch.ones(self.E, dtype=torch.float32, device=device)
        self._unprepared_fold = torch.empty(self.E, dtype=torch.float32, device=device)
        self.wrappers, self.weights, self.w1_alpha = [], [], []
        self.folded: list[torch.Tensor | None] = [None] * len(layers)
        for w in layers:
            first = self.wrappers[0] if self.wrappers else None
            self.wrappers.append(
                B12xMoEWrapper(
                    num_experts=self.E,
                    top_k=self.K,
                    hidden_size=self.H,
                    intermediate_size=self.I,
                    use_cuda_graph=True,
                    max_num_tokens=self.max_num_tokens,
                    device=device,
                    activation="silu",
                    quant_mode="nvfp4",
                    shared_static_workspace=first and first._static_workspace,
                    shared_dynamic_workspace=first and first._dynamic_workspace,
                    shared_output=first and first._moe_output,
                )
            )
            fc2_scale = (1.0 / w["a2_gs"].float()).expand(self.E).contiguous()
            with torch.inference_mode(False):
                self.w1_alpha.append(w["w13_gs"].detach().float().clone())
            self.weights.append(
                dict(
                    w1_weight=w["w13"],
                    w1_weight_sf=convert_sf_to_mma_layout(
                        w["w13_sf"], m=2 * self.I, k=self.H, num_groups=self.E
                    ),
                    w1_alpha=self.w1_alpha[-1],
                    w2_weight=w["w2"],
                    w2_weight_sf=convert_sf_to_mma_layout(
                        w["w2_sf"], m=self.H, k=self.I, num_groups=self.E
                    ),
                    w2_alpha=(w["w2_gs"] * fc2_scale).contiguous(),
                    fc2_input_scale=fc2_scale,
                    input_global_scale=self.fc1_scale,
                )
            )

    def precompile(self) -> None:
        """Compile every bucket's kernels (on layer 0) and prepare every layer's weight views and alpha fold."""
        dev = self.device
        t0 = time.perf_counter()
        for i, t in [(0, t) for t in self.buckets] + [
            (i, self.buckets[0]) for i in range(1, len(self.wrappers))
        ]:
            x = torch.zeros(t, self.H, dtype=torch.bfloat16, device=dev)
            ids = torch.randint(0, self.E, (t, self.K), dtype=torch.int32, device=dev)
            tw = torch.full((t, self.K), 1.0 / self.K, dtype=torch.float32, device=dev)
            self(i, x, ids, tw, torch.ones(t, dtype=torch.float32, device=dev))
        torch.cuda.synchronize(dev)
        logger.info(
            f"NVFP4 MoE: compiled {len(self.buckets)} token buckets ({self.buckets[0]}..{self.buckets[-1]}) and "
            f"prepared {len(self.wrappers)} layers in {time.perf_counter() - t0:.1f} s"
        )

    def __call__(self, layer: int, x, ids, weights, token_scale) -> torch.Tensor:
        """``(T, H)`` BF16 router-weighted sum of the top-k experts of layer ``layer`` on BF16 ``x``; ``ids`` int32
        and ``weights`` FP32 ``(T, K)``: negative ids are dropped, the others must be < E (the wrapper does not check
        them); ``token_scale`` is ``x``'s FP32 per-token ``amax / 448``. A view of the shared output buffer, valid
        until the next call."""
        wrapper, fold = self.wrappers[layer], self.folded[layer]
        if fold is None:  # first call: the wrapper prepares the layer and folds the alpha itself
            scale_and_fold(token_scale, self.w1_alpha[layer], self.fc1_scale, self._unprepared_fold)
            out = wrapper.run(
                x=x, token_selected_experts=ids, token_final_scales=weights, **self.weights[layer]
            )
            self.folded[layer] = wrapper._folded_w1_alpha
            return out
        scale_and_fold(token_scale, self.w1_alpha[layer], self.fc1_scale, fold)
        return wrapper.run(
            x=x, token_selected_experts=ids, token_final_scales=weights, **self.weights[layer]
        )
