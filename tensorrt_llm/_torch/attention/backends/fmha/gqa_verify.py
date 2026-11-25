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
"""Linear speculative verification with a 16-bit or FP8 KV cache on SM90 and SM12x: split-KV GQA Triton kernels.

With a BF16/FP16 KV cache, XQA serves a multi-token (linear spec-dec) generation step with its
HMMA kernel, one CTA per (KV head, 16-row query tile, request) streaming the whole cache: with 16
query / 2 KV heads and head_dim 256 it takes ~350 us per layer on H100 for 16 requests x 8 tokens
at ~5k cached tokens (KV read ~42 us), and ~410 us on RTX PRO 6000 for 32 requests x 8 tokens
(KV read ~170 us). This library runs the step on the split-KV kernels of
``attention/kernels/gqa_verify_split_kv.py`` (~83 us and ~226 us for those shapes): every length
and page index comes from device tensors and the split count only from the batch shape, so the
step needs no host planning and stays inside the captured CUDA graph.

An FP8 cache (e4m3, per-tensor scale) runs on the same kernels, which widen each K / V tile for
16-bit MMAs: Q stays in the activation dtype.

Generation phase only; context rows of a mixed batch run on ``flashinfer_fa2_context`` where it is
enabled and takes them, else on the regular library. Disable with
``TLLM_FMHA_LIBS=-gqa_verify``. ``TLLM_GQA_VERIFY_CHECK=N`` compares the first N eager
calls with the regular kernel and logs the largest difference.
"""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING, Dict, List, Optional

import torch

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    PredefinedAttentionMask,
)
from tensorrt_llm._utils import get_sm_version, is_sm_120f
from tensorrt_llm.functional import PositionEmbeddingType
from tensorrt_llm.logger import logger
from tensorrt_llm.quantization.mode import QuantMode

from .fallback import FallbackFmha
from .flashinfer_fa2_context import FlashInferFa2ContextFmha
from .interface import FmhaPhase
from .phased import FmhaParams, PhasedFmha

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import (
        TrtllmAttention,
        TrtllmAttentionMetadata,
    )

LIB_NAME = "gqa_verify"
CHECK_ENV = "TLLM_GQA_VERIFY_CHECK"

# Partial-state buffers by (device, query rows per KV head, head_dim), shared by the layers of a
# forward (they run one after another on one stream). A buffer only grows; a replaced one stays
# referenced because CUDA graphs captured earlier keep its address.
_WORKSPACES: Dict[tuple, tuple] = {}
_RETIRED_WORKSPACES: List[tuple] = []


def _workspace(kernels, rows, splits, q_len, num_heads, num_kv_heads, head_dim, device) -> tuple:
    m = q_len * (num_heads // num_kv_heads)
    key = (device, m, head_dim)
    need = num_kv_heads * splits
    workspace = _WORKSPACES.get(key)
    if workspace is not None and workspace[0].shape[0] >= need:
        return workspace
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"{LIB_NAME}: workspace for {rows} rows requested during CUDA graph capture; "
            "the capture warmup must run this shape first."
        )
    # Splits keep num_kv_heads * splits near two programs per SM plus the batch's requests.
    capacity = max(
        need,
        2 * torch.cuda.get_device_properties(device).multi_processor_count
        + num_kv_heads * kernels.MAX_ROWS_POW2,
    )
    if workspace is not None:
        _RETIRED_WORKSPACES.append(workspace)
    workspace = kernels.allocate_workspace(capacity, m, head_dim, device)
    _WORKSPACES[key] = workspace
    return workspace


def _kernels():
    from tensorrt_llm._torch.attention.kernels import gqa_verify_split_kv

    return gqa_verify_split_kv


class GqaVerifyFmha(PhasedFmha):
    """Generation-phase library for linear spec-dec verification; see the module docstring."""

    supports_workspace_reclamation = False

    def __init__(self, attn: "TrtllmAttention"):
        super().__init__(attn)
        self._context_impl = FallbackFmha(attn)
        from .registry import is_fmha_lib_enabled

        self._fa2_context: Optional[FlashInferFa2ContextFmha] = None
        if is_fmha_lib_enabled("flashinfer_fa2_context") and FlashInferFa2ContextFmha.is_available(
            attn
        ):
            self._fa2_context = FlashInferFa2ContextFmha(attn)
        self._fa2_context_call = False
        self._pool: Optional[torch.Tensor] = None
        self._pool_manager: Optional[object] = None
        self._pool_index = 0
        self._offset_div = 1
        self._checks_left = int(os.environ.get(CHECK_ENV, "0") or 0)

    @classmethod
    def _is_available(cls, attn: "TrtllmAttention") -> bool:
        if not torch.cuda.is_available():
            return False
        sm = get_sm_version()
        if sm != 90 and not is_sm_120f(sm):
            return False
        if (
            getattr(attn, "is_mla_enable", False)
            or getattr(attn, "sparse_params", None) is not None
        ):
            return False
        if getattr(attn, "attention_chunk_size", None):
            return False
        quant_mode = QuantMode(getattr(attn, "quant_mode", 0))
        # A 16-bit or an FP8 (e4m3, per-tensor scale) KV cache.
        if quant_mode.has_kv_cache_quant() and not (
            quant_mode.has_fp8_kv_cache() and not quant_mode.has_fp4_kv_cache()
        ):
            return False
        # The module applies its position embedding itself (QK-norm + RoPE fused upstream).
        if (
            PositionEmbeddingType(getattr(attn, "position_embedding_type", 0))
            != PositionEmbeddingType.learned_absolute
        ):
            return False
        num_heads = getattr(attn, "num_heads", 0)
        num_kv_heads = getattr(attn, "num_kv_heads", 0) or 0
        head_dim = getattr(attn, "head_dim", 0)
        # Smallest supported step: 2 tokens; the per-step check below settles the actual q_len.
        return num_kv_heads > 0 and num_heads % num_kv_heads == 0 and head_dim in (64, 128, 256)

    def _is_supported(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
        *,
        phase: Optional[FmhaPhase] = None,
    ) -> bool:
        if phase == FmhaPhase.CONTEXT:
            return False
        # A mixed batch is claimed whole (phase None): its context rows run on the regular library
        # inside this one (run_context), as the manager returns the first library that takes the
        # whole batch and would otherwise hand the generation rows to the regular kernel too.
        if metadata.num_generations <= 0:
            return False
        if forward_args.attention_input_type == AttentionInputType.context_only:
            return False
        if not (metadata.is_spec_decoding_enabled and metadata.use_spec_decoding):
            return False
        if metadata.is_spec_dec_tree or metadata.is_cross or metadata.beam_width != 1:
            return False
        if not (forward_args.is_fused_qkv and k is None and v is None):
            return False
        if not forward_args.update_kv_cache:
            return False
        if forward_args.attention_mask != PredefinedAttentionMask.CAUSAL:
            return False
        if forward_args.attention_mask_data is not None or forward_args.attention_sinks is not None:
            return False
        if forward_args.relative_attention_bias is not None:
            return False
        if forward_args.out_scale is not None or forward_args.output_sf is not None:
            return False
        if q.dtype not in (torch.bfloat16, torch.float16):
            return False
        window = forward_args.attention_window_size
        if window is not None and (metadata.max_seq_len is None or window < metadata.max_seq_len):
            return False
        num_gen_tokens = q.shape[0] - metadata.num_ctx_tokens
        if num_gen_tokens % metadata.num_generations:
            return False
        q_len = num_gen_tokens // metadata.num_generations
        attn = self.attn
        return _kernels().shape_supported(q_len, attn.num_heads, attn.num_kv_heads, attn.head_dim)

    def prepare_workspace(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
        workspace: torch.Tensor,
    ) -> None:
        self._fa2_context_call = (
            self._fa2_context is not None
            and self._fa2_context.supports_context(q, metadata, forward_args)
        )
        self._context_impl.prepare_workspace(q, k, v, metadata, forward_args, workspace)

    def run_context(self, params: FmhaParams) -> None:
        if self._fa2_context_call:
            self._fa2_context.run_context(params)
        else:
            self._context_impl.run_context(params)

    def _layer_pool(self, metadata: "TrtllmAttentionMetadata") -> torch.Tensor:
        """This layer's KV pool (HND) and how block offsets map to its pages, per manager."""
        manager = metadata.kv_cache_manager
        if self._pool is None or self._pool_manager is not manager:
            layer_idx = self.attn.layer_idx
            pool = manager.get_buffers(layer_idx, kv_layout="HND")
            if pool is None or pool.dim() != 5 or pool.shape[1] != 2:
                raise RuntimeError(f"{LIB_NAME}: layer {layer_idx} has no separate K/V pool.")
            self._pool = pool
            self._pool_manager = manager
            self._pool_index = int(
                manager.layer_to_pool_mapping_dict[manager.layer_offsets[layer_idx]]
            )
            # A K entry of kv_cache_block_offsets is a base page index times kv_factor.
            self._offset_div = int(manager.kv_factor)
        return self._pool

    def run_generation(self, params: FmhaParams) -> None:
        attn = params.attn
        metadata = params.meta
        qkv = params.qkv_input
        if qkv is None:
            raise RuntimeError(f"{LIB_NAME} requires packed QKV input.")
        kernels = _kernels()
        rows = params.batch_size
        q_len = params.input_seq_length
        num_heads, num_kv_heads, head_dim = attn.num_heads, attn.num_kv_heads, attn.head_dim
        pool = self._layer_pool(metadata)
        seq_offset = params.seq_offset
        block_offsets = metadata.kv_cache_block_offsets[
            self._pool_index, seq_offset : seq_offset + rows, 0, :
        ]
        kv_lens = params.sequence_lengths[:rows]
        splits = kernels.num_splits(rows, num_kv_heads, qkv.device)
        workspace = _workspace(
            kernels, rows, splits, q_len, num_heads, num_kv_heads, head_dim, qkv.device
        )
        out = params.output.view(rows * q_len, num_heads * head_dim)
        sm_scale = 1.0 / (math.sqrt(head_dim) * attn.q_scaling)
        kernels.gqa_verify_attention(
            qkv.view(rows * q_len, -1),
            out,
            pool,
            block_offsets,
            self._offset_div,
            kv_lens,
            q_len,
            num_heads,
            num_kv_heads,
            sm_scale,
            splits,
            workspace,
            attn.kv_scale_orig_quant,
            attn.kv_scale_quant_orig,
        )
        if self._checks_left > 0 and not torch.cuda.is_current_stream_capturing():
            self._check(params, out)

    def _check(self, params: FmhaParams, out: torch.Tensor) -> None:
        """Compare with the regular kernel (which rewrites the same K / V)."""
        self._checks_left -= 1
        ours = out.clone()
        self._context_impl.run_generation(params)
        ref = out.float()
        diff = (ours.float() - ref).abs().max().item()
        logger.info(
            f"{LIB_NAME} check layer {self.attn.layer_idx}: rows={params.batch_size} "
            f"q_len={params.input_seq_length} max|diff|={diff:.3e} max|ref|={ref.abs().max().item():.3e}"
        )
        out.copy_(ours)
