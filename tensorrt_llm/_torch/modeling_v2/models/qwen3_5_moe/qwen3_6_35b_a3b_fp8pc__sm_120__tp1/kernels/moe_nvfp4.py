# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routed experts on FlashInfer's SM12x W4A4 NVFP4 MoE (``run_moe_w4a4``).

NVFP4 expert weights with per-expert global scales; the kernel quantizes its inputs to NVFP4 with 16-element E4M3
block scales under a per-layer global scale. The GEMM1 input's global scale is taken from the input's amax on each
call; the GEMM2 input's (the SwiGLU output, which never leaves the kernel) is a calibrated per-layer constant.

The kernel is compiled per token count and cannot compile under CUDA graph capture, so every call runs at one of a
fixed set of token buckets (`token_buckets`), all compiled by `NvFp4Moe.precompile` before any warmup or capture.
The buckets hold every decode graph size (8 tokens a request) and every breakable prefill bucket of the target's
configs; a call at another count is padded with rows whose expert ids are out of range, which the kernel drops.
"""

from __future__ import annotations

import bisect
import time

import torch
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_nvfp4_w4a4 as _w4a4

from tensorrt_llm.logger import logger

# E2M1 max * E4M3 max: the global scale that maps a tensor's amax to the largest block scale.
_FP4_E4M3_MAX = 6.0 * 448.0
_ALIGN = 256


def token_buckets(max_num_tokens: int) -> list[int]:
    """1-16 in powers of two, 32-512 in steps of 32, then steps of 1024 up to ``max_num_tokens``."""
    buckets = [1, 2, 4, 8, 16, *range(32, 513, 32), *range(1024, max_num_tokens + 1, 1024)]
    buckets = sorted({b for b in buckets if b <= max_num_tokens} | {max_num_tokens})
    return buckets


class NvFp4Moe:
    """Token buckets and one workspace arena shared by every bucket and layer (the calls run in stream order)."""

    def __init__(self, cfg, max_num_tokens: int, device, buckets: list[int] | None = None):
        self.H, self.I = cfg.hidden_size, cfg.moe_intermediate_size
        self.E, self.K = cfg.num_experts, cfg.num_experts_per_tok
        self.buckets = sorted(buckets) if buckets else token_buckets(max_num_tokens)
        self.device = device
        specs = {}
        for t in self.buckets:
            ws = _w4a4.allocate_workspace(t, self.H, self.I, self.E, self.K, True, device)
            specs[t] = [(tuple(x.shape), x.dtype) for x in ws]
            del ws
        nbytes = lambda s, d: -(-torch.Size(s).numel() * d.itemsize // _ALIGN) * _ALIGN  # noqa: E731
        size = max(sum(nbytes(s, d) for s, d in spec) for spec in specs.values())
        self.arena = torch.empty(size, dtype=torch.uint8, device=device)
        self.workspaces = {}
        for t, spec in specs.items():
            views, off = [], 0
            for s, d in spec:
                n = torch.Size(s).numel() * d.itemsize
                views.append(self.arena[off : off + n].view(d).view(s))
                off += nbytes(s, d)
            self.workspaces[t] = views

    def bucket(self, num_tokens: int) -> int:
        i = bisect.bisect_left(self.buckets, num_tokens)
        if i == len(self.buckets):
            raise ValueError(
                f"{num_tokens} tokens exceed the largest MoE bucket {self.buckets[-1]}"
            )
        return self.buckets[i]

    def precompile(self, w: dict) -> None:
        """Compile every bucket (one call each on layer ``w``'s weights)."""
        dev = self.device
        t0 = time.perf_counter()
        for t in self.buckets:
            x = torch.zeros(t, self.H, dtype=torch.bfloat16, device=dev)
            ids = torch.randint(0, self.E, (t, self.K), dtype=torch.int32, device=dev)
            tw = torch.full((t, self.K), 1.0 / self.K, dtype=torch.float32, device=dev)
            self(x, ids, tw, w)
            entry = _w4a4._entry(t, self.H, self.I, 2 * self.I, self.E, self.K, x.device)
            assert entry[2] is not None, f"W4A4 MoE bucket {t} did not compile"
        torch.cuda.synchronize(dev)
        logger.info(
            f"NVFP4 MoE: compiled {len(self.buckets)} token buckets ({self.buckets[0]}..{self.buckets[-1]}) "
            f"in {time.perf_counter() - t0:.1f} s"
        )

    def __call__(self, x, ids, weights, w: dict) -> torch.Tensor:
        """``(T, H)`` BF16 router-weighted sum of the top-k experts of BF16 ``x``; ``ids`` int32 and ``weights``
        FP32 ``(T, K)``."""
        T = x.shape[0]
        a13_gs = (
            _FP4_E4M3_MAX
            / torch.linalg.vector_norm(x, float("inf"), dtype=torch.float32).clamp_min(1e-6)
        ).reshape(1)
        b = self.bucket(T)
        if b != T:
            pad = b - T
            x = torch.cat((x, x.new_zeros(pad, x.shape[1])))
            ids = torch.cat((ids, ids.new_full((pad, ids.shape[1]), -1)))
            weights = torch.cat((weights, weights.new_zeros(pad, weights.shape[1])))
        out = torch.empty(b, self.H, dtype=torch.bfloat16, device=x.device)
        _w4a4.run_moe_w4a4(
            x,
            ids,
            weights,
            w["w13"],
            w["w13_sf"],
            w["w13_gs"],
            w["w2"],
            w["w2_sf"],
            w["w2_gs"],
            a13_gs=a13_gs,
            a2_gs=w["a2_gs"],
            out=out,
            workspace=self.workspaces[b],
        )
        return out[:T]
