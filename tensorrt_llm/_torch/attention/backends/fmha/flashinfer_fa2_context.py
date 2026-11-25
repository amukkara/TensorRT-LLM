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
"""Causal context attention with a 16-bit KV cache on SM12x: FlashInfer's FA2 paged prefill.

On RTX PRO 6000 the fmha_v2 paged-context kernel for 16 query / 2 KV heads at head_dim 256 runs at
~230 TFLOP/s on prompts of 2k-8k tokens; FlashInfer's FA2 prefill reads the same 32-token pages at
~295-305 TFLOP/s (1.28x), with outputs within BF16 rounding.

The library appends the context tokens' K / V to their pages and builds the page list in one Triton
launch, then runs the prefill over the layer's HND pool in place. The prefill is planned on the host
from the step's context lengths, once per distinct set of lengths: the layers of a forward share one
plan. Context runs eagerly (breakable prefill graphs break at attention), so the plan never meets a
capture.

Context phase only; a mixed batch's generation rows run on another library (gqa_verify hands its
context rows here). Disable with ``TLLM_FMHA_LIBS=-flashinfer_fa2_context``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, Optional

import torch

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    PredefinedAttentionMask,
)
from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE
from tensorrt_llm._utils import get_sm_version, is_sm_120f
from tensorrt_llm.functional import PositionEmbeddingType
from tensorrt_llm.quantization.mode import QuantMode

from .interface import FmhaPhase
from .phased import FmhaParams, PhasedFmha

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import (
        TrtllmAttention,
        TrtllmAttentionMetadata,
    )

LIB_NAME = "flashinfer_fa2_context"
FLOAT_WORKSPACE_BYTES = 128 << 20
SUPPORTED_HEAD_DIMS = (64, 128, 256)


class _DeviceState:
    """The prefill wrapper, its plan and the page-list buffer of one device, shared by all layers.

    ``plan_key`` names what the plan was made from: the lengths, the head geometry and the page-list
    buffer it binds. Re-planning writes the wrapper's pinned staging buffer that the previous plan's
    asynchronous copy reads, so it first waits for that copy (``planned``), which the GPU has
    normally passed long before.
    """

    def __init__(self, device: torch.device):
        import flashinfer

        self.wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            torch.empty(FLOAT_WORKSPACE_BYTES, dtype=torch.uint8, device=device), "HND",
            backend="fa2")  # fmt: skip
        self.page_list = torch.empty(0, dtype=torch.int32, device=device)
        self.plan_key: Optional[tuple] = None
        self.planned: Optional[torch.cuda.Event] = None


_STATES: Dict[torch.device, _DeviceState] = {}


def _state(device: torch.device) -> _DeviceState:
    state = _STATES.get(device)
    if state is None:
        state = _STATES[device] = _DeviceState(device)
    return state


class FlashInferFa2ContextFmha(PhasedFmha):
    """Context-phase library on FlashInfer's FA2 paged prefill; see the module docstring."""

    supports_workspace_reclamation = True

    def __init__(self, attn: "TrtllmAttention"):
        super().__init__(attn)
        self._pool: Optional[torch.Tensor] = None
        self._pool_manager: Optional[object] = None
        self._pool_index = 0
        self._offset_div = 1

    @classmethod
    def _is_available(cls, attn: "TrtllmAttention") -> bool:
        if not IS_FLASHINFER_AVAILABLE or not torch.cuda.is_available():
            return False
        if not is_sm_120f(get_sm_version()):
            return False
        if (
            getattr(attn, "is_mla_enable", False)
            or getattr(attn, "sparse_params", None) is not None
        ):
            return False
        if getattr(attn, "attention_chunk_size", None):
            return False
        if QuantMode(getattr(attn, "quant_mode", 0)).has_kv_cache_quant():
            return False
        # The module applies its position embedding itself (QK-norm + RoPE fused upstream).
        if (
            PositionEmbeddingType(getattr(attn, "position_embedding_type", 0))
            != PositionEmbeddingType.learned_absolute
        ):
            return False
        num_heads = getattr(attn, "num_heads", 0)
        num_kv_heads = getattr(attn, "num_kv_heads", 0) or 0
        return (
            num_kv_heads > 0
            and num_heads % num_kv_heads == 0
            and getattr(attn, "head_dim", 0) in SUPPORTED_HEAD_DIMS
        )

    def supports_context(
        self,
        q: torch.Tensor,
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
    ) -> bool:
        """Whether the context phase of the call can run here (also asked by gqa_verify)."""
        if metadata.num_contexts <= 0:
            return False
        if forward_args.attention_input_type == AttentionInputType.generation_only:
            return False
        if metadata.is_cross or metadata.beam_width != 1:
            return False
        if metadata.kv_cache_block_offsets is None or metadata.kv_lens_runtime is None:
            return False
        # The layer's pool and its index in the block-offset table come from KV cache manager V2.
        manager = metadata.kv_cache_manager
        if not all(
            hasattr(manager, attr)
            for attr in ("get_buffers", "layer_to_pool_mapping_dict", "layer_offsets", "kv_factor")
        ):
            return False
        if metadata.helix_position_offsets is not None or metadata.enable_flash_mla:
            return False
        if metadata.max_context_q_len_override is not None:
            return False
        if not (forward_args.is_fused_qkv and forward_args.update_kv_cache):
            return False
        if forward_args.attention_mask != PredefinedAttentionMask.CAUSAL:
            return False
        if forward_args.attention_mask_data is not None or forward_args.attention_sinks is not None:
            return False
        if forward_args.relative_attention_bias is not None:
            return False
        if forward_args.out_scale is not None or forward_args.output_sf is not None:
            return False
        if forward_args.enable_dsv4_epilogue_fusion:
            return False
        if q.dtype not in (torch.bfloat16, torch.float16):
            return False
        window = forward_args.attention_window_size
        if window is not None and (metadata.max_seq_len is None or window < metadata.max_seq_len):
            return False
        return True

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
        if phase == FmhaPhase.GENERATION:
            return False
        if phase is None and metadata.num_generations > 0:
            if forward_args.attention_input_type != AttentionInputType.context_only:
                return False
        if k is not None or v is not None:
            return False
        return self.supports_context(q, metadata, forward_args)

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

    def run_context(self, params: FmhaParams) -> None:
        from tensorrt_llm._torch.attention.kernels.context_paged_kv import (
            append_context_kv_and_page_list,
        )

        attn = params.attn
        metadata = params.meta
        qkv = params.qkv_input
        if qkv is None:
            raise RuntimeError(f"{LIB_NAME} requires packed QKV input.")
        num_seqs = params.batch_size
        num_tokens = params.num_tokens
        num_heads, num_kv_heads, head_dim = attn.num_heads, attn.num_kv_heads, attn.head_dim
        pool = self._layer_pool(metadata)
        page_size = pool.shape[3]
        state = _state(qkv.device)

        q_lens_host = metadata.prompt_lens_cpu_runtime[:num_seqs]
        kv_lens_host = metadata.kv_lens_runtime[:num_seqs]
        pages_host = (kv_lens_host + page_size - 1) // page_size
        total_pages = int(pages_host.sum())
        if state.page_list.numel() < total_pages:
            state.page_list = torch.empty(
                max(total_pages, 2 * state.page_list.numel()), dtype=torch.int32, device=qkv.device
            )
        page_list = state.page_list[:total_pages]

        block_offsets = metadata.kv_cache_block_offsets[self._pool_index, :num_seqs, 0, :]
        append_context_kv_and_page_list(
            qkv, pool, block_offsets, self._offset_div, params.context_lengths[:num_seqs],
            params.sequence_lengths[:num_seqs], page_list, num_tokens, num_seqs, num_heads,
            num_kv_heads, head_dim)  # fmt: skip

        sm_scale = 1.0 / (math.sqrt(head_dim) * attn.q_scaling)
        key = (
            tuple(q_lens_host.tolist()),
            tuple(kv_lens_host.tolist()),
            num_heads,
            num_kv_heads,
            head_dim,
            page_size,
            sm_scale,
            qkv.dtype,
            page_list.data_ptr(),
        )
        if key != state.plan_key:
            if state.planned is not None:
                state.planned.synchronize()
            zero = torch.zeros(1, dtype=torch.int32)
            qo_indptr = torch.cat([zero, torch.cumsum(q_lens_host, 0, dtype=torch.int32)])
            kv_indptr = torch.cat([zero, torch.cumsum(pages_host, 0, dtype=torch.int32)])
            last_page_len = (kv_lens_host - (pages_host - 1) * page_size).to(torch.int32)
            state.wrapper.plan(
                qo_indptr, kv_indptr, page_list, last_page_len, num_heads, num_kv_heads, head_dim,
                page_size, causal=True, sm_scale=sm_scale, q_data_type=qkv.dtype,
                kv_data_type=pool.dtype)  # fmt: skip
            state.planned = torch.cuda.Event()
            state.planned.record()
            state.plan_key = key

        q = qkv[:num_tokens, : num_heads * head_dim].view(num_tokens, num_heads, head_dim)
        out = params.output.view(-1, num_heads, head_dim)[:num_tokens]
        state.wrapper.run(q, pool, out=out)
