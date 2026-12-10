# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: Qwen3.6-35B-A3B FP8 per-channel / sm_120 / tp1, speculating with DFlash.

One straight-line forward over the hybrid stack (three Gated DeltaNet layers, then one gated full-attention layer),
every layer followed by a top-8-of-256 MoE with a gated shared expert:

* The residual adds and RMSNorms are fused with what is around them: the post-mixer norm emits the MoE input in BF16
  (router, routed experts) and per-token FP8 (shared expert); the shared expert's sigmoid gate, the routed + shared
  sum, the residual add and the next layer's input norm (BF16 and per-token FP8 outputs) are one kernel, which
  also writes a DFlash tap straight into the drafter's capture buffer.
* GDN: FP8 rowwise ``[qkv | z]`` projection and BF16 ``[b | a]``, the fused prefill conv + FlashInfer chunked scan for
  context rows, the conv update + cached replay (CuTe on partitioned batches) for verify rows, gated RMSNorm with
  per-token FP8 output, FP8 rowwise out_proj.
* Attention: FP8 rowwise qkv_proj, one kernel for the per-head q/k Gemma RMSNorm, partial NeoX RoPE and the output
  gate split, then the split-KV GQA verify kernels for verify-only steps and the TRT-LLM attention op otherwise, and
  one kernel for sigmoid(gate) * out with per-token FP8 for the FP8 rowwise o_proj.
* MoE: BF16 router GEMM, renormalized top-8, the Triton FP8 per-channel experts; the shared expert runs on an
  auxiliary stream. ``TRTLLM_QWEN36_NVFP4_MOE=<NVFP4 checkpoint>`` runs the routed experts in NVFP4 W4A4 on
  FlashInfer's SM12x MoE (kernels/moe_nvfp4) instead, with that checkpoint's expert weights (see weights.py); its
  token buckets are compiled at load.

``TRTLLM_QWEN36_FP8_DRAFT_LM_HEAD=1`` gives the DFlash drafter an FP8 copy of the LM head (per-row weight scales,
per-token activation scales, cuBLASLt rowwise GEMM); the target keeps the BF16 head, so verification still samples
from the target's own distribution and only the acceptance can change.

The attention and GDN cores are breaks of a breakable prefill CUDA graph: they read the step's metadata from the
model's extra attrs, so a replay runs them on the live batch.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.attention.backends.fmha.phased import get_spec_decoding_position_offsets
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import disable_v2_by_default
from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import (
    QM_FP8_KV_CACHE,
    thop_attention,
)
from tensorrt_llm._torch.models.modeling_speculative import SpecDecOneEngineForCausalLM
from tensorrt_llm._torch.models.modeling_utils import DecoderModel
from tensorrt_llm._torch.modules.fla.cached_replay import (
    fused_recurrent_gated_delta_rule_cached_replay_update,
)
from tensorrt_llm._torch.modules.fla.flashinfer_chunk import chunk_gated_delta_rule
from tensorrt_llm._torch.modules.fla.gdn_metadata import GDNMambaMetadata, gdn_metadata_for_batch
from tensorrt_llm._torch.modules.mamba.causal_conv1d_triton import causal_conv1d_update
from tensorrt_llm._torch.modules.mamba.fuse_elementwise_ops import pack_gdn_decode_qkv
from tensorrt_llm._torch.modules.mamba.gdn_inforward_split import (
    gather_tail_tokens,
    scatter_tail,
    split_conv_states,
    split_conv_states_ok,
    split_core_ok,
    split_state_rows,
)
from tensorrt_llm._torch.modules.mamba.recurrent_state_cache import reset_recurrent_state_rows
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import eager_on_graph
from tensorrt_llm._torch.utils import get_model_extra_attrs
from tensorrt_llm.functional import RopeEmbeddingUtils
from tensorrt_llm.logger import logger
from tensorrt_llm.quantization.mode import QuantAlgo

from ..kernels import gdn_replay_cute
from ..kernels.attn_prologue import (
    fused_qkv_gemma_rmsnorm_rope_gate,
    fused_sigmoid_mul_fp8_per_token,
)
from ..kernels.gdn_prefill_conv import gdn_prefill_conv_post
from ..kernels.norm_fp8 import (
    add_rms_norm_fp8_per_token,
    gate_add_rms_norm,
    gate_add_rms_norm_fp8_per_token,
    gated_rms_norm_fp8_per_token,
)
from ..kernels.swiglu_fp8 import silu_and_mul_fp8_per_token
from . import weights as _weights
from .kernels import gqa_verify, gqa_verify_sm120
from .kernels.moe_nvfp4 import NvFp4Moe
from .kernels.moe_triton import run_triton_fp8_per_channel_moe

_BF16 = torch.bfloat16
# Context tokens up to which the GDN scan pins FlashInfer's plain chunked kernel (one launch, indexed state I/O).
_GDN_PLAIN_SCAN_MAX_TOKENS = 4096
# Bound on each of the two FP32 state buffers of the FlashInfer prefill scan.
_GDN_STATE_WORKSPACE_BYTES = 32 * 2**20
_CUTE_REPLAY_CONFIG = dict(early_acc=False, smem_tiles=False)
# Verify steps run on kernels/gqa_verify_sm120 where it takes them, else on the Triton split (kernels/gqa_verify).
# From this many tokens FC2 adds the weighted top-k sum atomically; smaller (decode) batches keep the
# deterministic unreduced rows, where the fused sum saves nothing.
_FUSED_SUM_MIN_TOKENS = 512
# From this many tokens the FP8 per-token x per-channel GEMMs run on cuBLASLt (torch._scaled_mm), faster than the
# TRT-LLM rowwise GEMM's best tactic at prefill sizes; smaller batches keep the autotuned TRT-LLM GEMM.
_SCALED_MM_MIN_TOKENS = 4096


def _fp8_gemm(a8, a_s, w8, w_s):
    """BF16 ``(a8 * a_s) @ (w8 * w_s).T`` for per-token ``a_s`` ``[M, 1]`` and per-row ``w_s`` ``[N]``."""
    if a8.shape[0] >= _SCALED_MM_MIN_TOKENS:
        return torch._scaled_mm(a8, w8.t(), scale_a=a_s, scale_b=w_s.view(1, -1), out_dtype=_BF16)
    return torch.ops.trtllm.fp8_rowwise_gemm(a8, w8, a_s, w_s, _BF16)


class _Fp8DraftLmHead(nn.Module):
    """The drafter's FP8 copy of a BF16 LM head: ``x @ W.T`` with per-row FP8 ``W`` and per-token FP8 ``x``."""

    def __init__(self, lm_head: nn.Module):
        super().__init__()
        w8, ws = [], []
        for rows in lm_head.weight.data.split(16384):  # bounds the FP32 temporaries
            q, s = _weights.quantize_per_row(rows)
            w8.append(q)
            ws.append(s)
        self.register_buffer("w8", torch.cat(w8), persistent=False)
        self.register_buffer("ws", torch.cat(ws).view(1, -1), persistent=False)
        self.__dict__["source"] = lm_head  # a reference, not a submodule

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, s = torch.ops.trtllm.tunable_fp8_per_token_quant(x)
        return torch._scaled_mm(q, self.w8.t(), scale_a=s, scale_b=self.ws, out_dtype=_BF16)


def _replay_launch(ctas: int, device) -> dict:
    """The CuTe replay's warps / prefetch / CTAs an SM for a grid of `ctas`: 2 warps at 4 CTAs an SM when the grid
    fits one wave at 4 but not at 3, else 4 warps with one tile prefetched at 3 (faster on one wave, and on a
    second wave at either)."""
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    if 3 * sms < ctas <= 4 * sms:
        return dict(warps=2, pf=0, minb=4)
    return dict(warps=4, pf=1, minb=3)


_THOP_CONSTANTS = dict(
    k=None,
    v=None,
    output_sf=None,
    is_fused_qkv=True,
    update_kv_cache=True,
    predicted_tokens_per_seq=1,
    attention_input_type=0,
    is_mla_enable=False,
    mask_type=1,
    q_scaling=1.0,
    position_embedding_type=0,
    rotary_inv_freq=None,
    rotary_cos_sin=None,
    rope_dim=0,
    rope_base=10000.0,
    rope_scale_type=0,
    rope_scale=1.0,
    rope_short_m_scale=1.0,
    rope_long_m_scale=1.0,
    rope_max_positions=1024,
    rope_original_max_positions=1024,
    out_scale=None,
    latent_cache=None,
    q_pe=None,
    q_lora_rank=None,
    kv_lora_rank=None,
    qk_nope_head_dim=None,
    qk_rope_head_dim=None,
    v_head_dim=None,
    rope_append=None,
    chunked_prefill_buffer_batch_size=1,
    attention_chunk_size=None,
    softmax_stats_tensor=None,
    sparse_kv_indices=None,
    sparse_kv_offsets=None,
    sparse_attn_indices=None,
    sparse_attn_offsets=None,
    sparse_attn_indices_block_size=0,
    mrope_rotary_cos_sin=None,
    mrope_position_deltas=None,
    helix_position_offsets=None,
    helix_is_inactive_rank=None,
    cross_kv=None,
    relative_attention_bias=None,
    relative_attention_max_distance=0,
    kv_norm_weight=None,
    kv_norm_eps=1e-6,
    skip_correction_threshold=0.0,
    attention_sinks=None,
)

#: thop_attention's attention_input_type for a call that holds only the step's context rows.
_CONTEXT_ONLY = 1


def _thop_step_args(md) -> dict:
    """The prepared metadata as thop_attention's explicit batch state."""
    return dict(
        sequence_length=md.kv_lens_cuda_runtime,
        host_past_key_value_lengths=md.kv_lens_runtime,
        host_total_kv_lens=md.host_total_kv_lens,
        context_lengths=md.prompt_lens_cuda_runtime,
        host_context_lengths=md.prompt_lens_cpu_runtime,
        host_request_types=md.host_request_types_runtime,
        kv_cache_block_offsets=md.kv_cache_block_offsets,
        host_kv_cache_pool_pointers=md.host_kv_cache_pool_pointers,
        host_kv_cache_pool_mapping=md.host_kv_cache_pool_mapping,
        workspace=md.effective_workspace,
        tokens_per_block=md.tokens_per_block,
        max_num_requests=md.max_num_requests,
        max_context_length=md.max_context_length,
        max_seq_len=md.max_seq_len,
        attention_window_size=md.max_seq_len,
        num_contexts=md.num_contexts,
        num_ctx_tokens=md.num_ctx_tokens,
        trtllm_gen_jit_warmup=md.trtllm_gen_jit_warmup,
        use_paged_context_fmha=md.use_paged_context_fmha,
        beam_width=md.effective_beam_width,
        cache_indirection=md.cache_indirection,
        block_ids_per_seq=md.block_ids_per_seq,
        max_context_q_len_override=md.max_context_q_len_override,
        is_cross=md.is_cross,
        is_spec_decoding_enabled=md.is_spec_decoding_enabled,
        use_spec_decoding=md.use_spec_decoding,
        is_spec_dec_tree=md.is_spec_dec_tree,
        spec_decoding_generation_lengths=md.spec_decoding_generation_lengths,
        spec_decoding_position_offsets=get_spec_decoding_position_offsets(md),
        spec_decoding_packed_mask=md.spec_decoding_packed_mask,
        spec_decoding_bl_tree_mask_offset=md.spec_decoding_bl_tree_mask_offset,
        spec_decoding_bl_tree_mask=md.spec_decoding_bl_tree_mask,
        spec_decoding_target_max_draft_tokens=md.max_total_draft_tokens,
        spec_bl_tree_first_sparse_mask_offset_kv=md.spec_bl_tree_first_sparse_mask_offset_kv,
        num_sparse_topk=md.num_sparse_topk,
        flash_mla_tile_scheduler_metadata=md.flash_mla_tile_scheduler_metadata,
        flash_mla_num_splits=md.flash_mla_num_splits,
        max_num_sequences=md.max_num_sequences,
        force_prepare_spec_dec_tree_mask=md.force_prepare_spec_dec_tree_mask,
    )


def _rope_table(max_positions: int, rotary_dim: int, theta: float, device) -> torch.Tensor:
    """``[max_positions, 2, rotary_dim // 2]`` FP32 NeoX cos / sin table."""
    _, cos_sin = RopeEmbeddingUtils.create_sinusoidal_positions_for_attention_plugin(
        max_positions, rotary_dim, theta
    )
    cos_sin = cos_sin.reshape(max_positions, -1, 2)[:, : rotary_dim // 2, :].transpose(0, 2, 1)
    return torch.tensor(cos_sin.copy(), dtype=torch.float32, device=device)


class Qwen36Sm120Core(DecoderModel):
    """The text decoder: embedding, the hybrid layer stack and the final norm."""

    def __init__(self, model_config: ModelConfig):
        super().__init__(model_config)
        pc = model_config.pretrained_config
        cfg = getattr(pc, "text_config", None) or pc
        if cfg.torch_dtype is None:
            cfg.torch_dtype = model_config.torch_dtype
        assert cfg.torch_dtype == _BF16, cfg.torch_dtype
        self.cfg = cfg
        self.is_attention = [t == "full_attention" for t in cfg.layer_types]
        self.kv_fp8 = model_config.quant_config.kv_cache_quant_algo == QuantAlgo.FP8
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=_BF16)
        self.nvfp4_moe = _weights.nvfp4_moe_checkpoint() is not None
        self.max_num_tokens = model_config.max_num_tokens
        self.w = _weights.declare(cfg, self.is_attention, self.nvfp4_moe)
        self.conv_dim, _, self.a_col = _weights.gdn_columns(cfg)
        assert (cfg.linear_num_key_heads, cfg.linear_num_value_heads) in gdn_replay_cute.GEOMETRIES
        self._attn_break = eager_on_graph(self._attention_core)
        self._gdn_break = eager_on_graph(self._gdn_core)
        self._step = (None, None)
        self._pools: dict = {}
        self._gqa_workspace = None
        self._sm120_workspace = None
        self._gdn_workspace = None

    def post_load_weights(self) -> None:
        """Per-layer views, the RoPE table, the auxiliary stream and the constant KV scales."""
        cfg, w = self.cfg, self.w
        names = {k.split("_", 1)[1] for k in w.keys() if k.startswith("l")}
        self.layers_w = [
            {n: w[f"l{i}_{n}"] for n in names if f"l{i}_{n}" in w}
            for i in range(len(self.is_attention))
        ]
        device = w["final_norm"].device
        self.rotary_dim = int(cfg.head_dim * cfg.partial_rotary_factor)
        rope = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None) or {}
        self.cos_sin = _rope_table(
            cfg.max_position_embeddings,
            self.rotary_dim,
            float(rope.get("rope_theta", cfg.rope_theta)),
            device,
        )
        self.kv_scale = torch.ones(1, dtype=torch.float32, device=device) if self.kv_fp8 else None
        self.aux = torch.cuda.Stream(device)
        self.ev_fork, self.ev_join = torch.cuda.Event(), torch.cuda.Event()
        self.routed_nvfp4 = None
        if self.nvfp4_moe:
            self.routed_nvfp4 = NvFp4Moe(cfg, self.max_num_tokens, device, self.layers_w)
            self.routed_nvfp4.precompile()

    def _live(self):
        """The step's attention and speculative metadata: the extra attrs' (a breakable graph replay re-runs the
        breaks without a forward), else the forward's."""
        attrs = get_model_extra_attrs()
        if attrs is not None and attrs.get("attention_metadata") is not None:
            return attrs["attention_metadata"](), attrs.get("spec_metadata")
        return self._step

    def forward(
        self,
        attn_metadata,
        input_ids=None,
        position_ids=None,
        inputs_embeds=None,
        spec_metadata=None,
        **kw,
    ):
        eps = self.cfg.rms_norm_eps
        self._step = (attn_metadata, spec_metadata)
        gdn_metadata_for_batch(attn_metadata)
        h = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds.clone()
        T = h.shape[0]
        positions = position_ids.reshape(-1)[
            -T:
        ]  # text-only MRoPE rows are equal: plain RoPE on the last
        num_layers = len(self.is_attention)
        residual = h
        y, q, s = add_rms_norm_fp8_per_token(h, None, self.layers_w[0]["in_norm"], eps, True)
        for i, attention in enumerate(self.is_attention):
            L = self.layers_w[i]
            o = (
                self._attention(L, i, q, s, positions, T)
                if attention
                else self._gdn(L, i, y, q, s, T)
            )
            y, q, s = add_rms_norm_fp8_per_token(o, residual, L["post_norm"], eps, True)
            routed, shared, gate_logits = self._moe(L, i, y, q, s, T)
            last = i + 1 == num_layers
            next_w = self.w["final_norm"] if last else self.layers_w[i + 1]["in_norm"]
            tap = spec_metadata is not None and spec_metadata.is_layer_capture(i)
            dst = spec_metadata.capture_destination(i, T) if tap else None
            args = (routed, shared, gate_logits, residual, next_w, eps, True, dst)
            if not last:
                y, q, s = gate_add_rms_norm_fp8_per_token(*args)
            else:
                y, q, s = gate_add_rms_norm(*args), None, None
            if tap and dst is None:
                spec_metadata.maybe_capture_hidden_states(i, residual)
        return y

    # MoE -------------------------------------------------------------------------------------------------------

    def _moe(self, L, i, y, q, s, T):
        """(routed output, shared-expert output, shared-expert gate logits); the shared expert on the aux stream.
        From ``_FUSED_SUM_MIN_TOKENS`` tokens the routed output is the top-k sum, added atomically by FC2 (its
        rounding varies run to run); below, it is the unreduced rows and the next norm takes the sum."""
        self.ev_fork.record()
        with torch.cuda.stream(self.aux):
            self.ev_fork.wait()
            gu = _fp8_gemm(q, s, L["sh_gu"], L["sh_gu_s"])
            q2, s2 = silu_and_mul_fp8_per_token(gu)
            shared = _fp8_gemm(q2, s2, L["sh_down"], L["sh_down_s"])
            gate_logits = F.linear(y, L["sh_gate"])
            self.ev_join.record()
        logits = torch.ops.trtllm.cublas_mm(y, L["router"].t(), bias=None, out_dtype=_BF16)
        ids, weights = torch.ops.trtllm.renorm_moe_routing_op(
            logits, self.cfg.num_experts_per_tok, torch.float32
        )
        if self.routed_nvfp4 is not None:
            routed = self.routed_nvfp4(i, y, ids, weights, s)
        else:
            routed = run_triton_fp8_per_channel_moe(
                y,
                ids,
                weights,
                L["w13"],
                L["w13_s"],
                L["w2"],
                L["w2_s"],
                output_dtype=_BF16,
                unreduced=T < _FUSED_SUM_MIN_TOKENS,
                fused_sum=T >= _FUSED_SUM_MIN_TOKENS,
            )
        self.ev_join.wait()
        return routed, shared, gate_logits

    # Attention -------------------------------------------------------------------------------------------------

    def _attention(self, L, i, q8, s8, positions, T):
        cfg = self.cfg
        nq, nkv, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        qkv = _fp8_gemm(q8, s8, L["qkv"], L["qkv_s"])
        qkv, gate = fused_qkv_gemma_rmsnorm_rope_gate(
            qkv,
            L["q_norm"],
            L["k_norm"],
            self.cos_sin,
            positions,
            cfg.rms_norm_eps,
            nq,
            nkv,
            d,
            self.rotary_dim,
        )
        out = torch.empty((T, nq * d), dtype=_BF16, device=qkv.device)
        self._attn_break(qkv, out, i)
        a8, a_s = fused_sigmoid_mul_fp8_per_token(out, gate)
        return _fp8_gemm(a8, a_s, L["o"], L["o_s"])

    def _attention_core(self, qkv, out, i):
        """Append the step's K / V and attend: the verify rows on GQA verify, the context rows (or a step GQA
        verify cannot take) on the TRT-LLM op."""
        md, _ = self._live()
        cfg = self.cfg
        nq, nkv, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        n, c, ct = md.num_tokens, md.num_contexts, md.num_ctx_tokens
        rows = md.seq_lens.shape[0] - c
        q_len = (n - ct) // rows if rows else 0
        verify = (
            rows > 0
            and md.is_spec_decoding_enabled
            and md.use_spec_decoding
            and q_len * rows == n - ct
        )
        sm120 = False
        if verify:
            pool, pool_index, offset_div = self._pool(md.kv_cache_manager, i)
            sm120 = gqa_verify_sm120.supported(pool, q_len, nq, nkv, offset_div, rows)
            # the Triton split takes power-of-two query rows only
            verify = sm120 or gqa_verify.shape_supported(q_len, nq, nkv, d)
        if sm120:
            block_offsets = md.kv_cache_block_offsets[pool_index, c : c + rows, 0, :]
            kv_lens = md.kv_lens_cuda_runtime[c : c + rows]
            pdl = gqa_verify._use_pdl(qkv.device.index or 0)
            gqa_verify.append_kv(
                qkv[ct:n],
                pool,
                block_offsets,
                offset_div,
                kv_lens,
                q_len,
                nq,
                nkv,
                self.kv_scale,
                pdl,
            )
            gqa_verify_sm120.verify_attention(
                qkv[ct:n],
                out[ct:n],
                pool,
                block_offsets,
                kv_lens,
                self.kv_scale,
                1.0 / math.sqrt(d),
                self._sm120_ws(rows, qkv.device),
                pdl,
            )
        elif verify:
            splits = gqa_verify.num_splits(rows, nkv, qkv.device)
            gqa_verify.gqa_verify_attention(
                qkv[ct:n],
                out[ct:n],
                pool,
                md.kv_cache_block_offsets[pool_index, c : c + rows, 0, :],
                offset_div,
                md.kv_lens_cuda_runtime[c : c + rows],
                q_len,
                nq,
                nkv,
                1.0 / math.sqrt(d),
                splits,
                self._gqa_ws(nkv * splits, q_len * (nq // nkv), qkv.device),
                self.kv_scale,
                self.kv_scale,
            )
        if verify:
            # the verify rows are done; the TRT-LLM op attends the context rows only
            if c == 0:
                return
            n = ct
        thop_attention(
            q=qkv[:n],
            output=out[:n],
            local_layer_idx=md.kv_cache_manager.layer_offsets[i],
            num_heads=nq,
            num_kv_heads=nkv,
            head_size=d,
            quant_mode=QM_FP8_KV_CACHE if self.kv_fp8 else 0,
            kv_scale_orig_quant=self.kv_scale,
            kv_scale_quant_orig=self.kv_scale,
            **_thop_step_args(md),
            **{**_THOP_CONSTANTS, "attention_input_type": _CONTEXT_ONLY if verify else 0},
        )

    def _pool(self, manager, i):
        """This layer's HND KV pool, its block-offset pool index and offset divisor."""
        key = (id(manager), i)
        if key not in self._pools:
            pool = manager.get_buffers(i, kv_layout="HND")
            index = int(manager.layer_to_pool_mapping_dict[manager.layer_offsets[i]])
            self._pools[key] = (pool, index, int(manager.kv_factor))
        return self._pools[key]

    def _gqa_ws(self, need: int, m: int, device):
        ws = self._gqa_workspace
        if ws is None or ws[0].shape[0] < need or ws[0].shape[1] != m:
            assert not torch.cuda.is_current_stream_capturing(), (
                "GQA verify workspace grown during capture"
            )
            sms = torch.cuda.get_device_properties(device).multi_processor_count
            capacity = max(need, 2 * sms + self.cfg.num_key_value_heads * gqa_verify.MAX_ROWS_POW2)
            ws = self._gqa_workspace = gqa_verify.allocate_workspace(
                capacity, m, self.cfg.head_dim, device
            )
        return ws

    def _sm120_ws(self, rows: int, device):
        ws = self._sm120_workspace
        if ws is None or ws[0].shape[0] < gqa_verify_sm120.num_slots(rows, device):
            assert not torch.cuda.is_current_stream_capturing(), (
                "GQA verify workspace grown during capture"
            )
            ws = self._sm120_workspace = gqa_verify_sm120.allocate_workspace(max(rows, 64), device)
        return ws

    # Gated DeltaNet --------------------------------------------------------------------------------------------

    def _gdn(self, L, i, y, q8, s8, T):
        cfg = self.cfg
        hv, dv = cfg.linear_num_value_heads, cfg.linear_value_head_dim
        qkvz = _fp8_gemm(q8, s8, L["in_qkvz"], L["in_qkvz_s"])
        ba = F.linear(y, L["in_ba"])
        mixed = qkvz[:, : self.conv_dim]
        z = qkvz[:, self.conv_dim :].view(T, hv, dv)
        b, a = ba[:, :hv], ba[:, self.a_col : self.a_col + hv]
        out = torch.empty((T, hv, dv), dtype=_BF16, device=y.device)
        self._gdn_break(mixed, a, b, out, i)
        o8, o_s = gated_rms_norm_fp8_per_token(out, z, L["gnorm"], cfg.rms_norm_eps)
        return _fp8_gemm(o8, o_s, L["out_proj"], L["out_proj_s"])

    def _gdn_core(self, mixed, a, b, out, i):
        """Conv, gating and the delta rule of the live step's rows: context rows first, then verify rows."""
        md, _ = self._live()
        mm = md.mamba_metadata
        cache = md.kv_cache_manager.mamba_layer_cache(i)
        L = self.layers_w[i]
        n, npf, ntp = md.num_tokens, md.num_contexts, md.num_ctx_tokens
        bs = md.seq_lens.shape[0]
        state_indices = mm.state_indices[:bs]
        if npf:
            rows = (mixed[:ntp], a[:ntp], b[:ntp], out[:ntp], state_indices[:npf])
            self._gdn_context(md, mm, cache, L, i, *rows, bs > npf)
        if bs > npf:
            rows = (mixed[ntp:n], a[ntp:n], b[ntp:n], out[ntp:n], state_indices[npf:])
            self._gdn_verify(md, mm, cache, L, *rows, npf)

    def _gdn_context(self, md, mm, cache, L, i, mixed, a, b, out, slots, mixed_step):
        cfg = self.cfg
        hk, dk = cfg.linear_num_key_heads, cfg.linear_key_head_dim
        hv, dv = cfg.linear_num_value_heads, cfg.linear_value_head_dim
        npf, T, dev = md.num_contexts, mixed.shape[0], mixed.device
        has_initial = mm.has_initial_states[:npf]
        if torch.cuda.is_current_stream_capturing() or getattr(
            mm, "prefill_needs_state_reset", True
        ):
            reset_recurrent_state_rows(cache.temporal, slots, has_initial, cache.conv)
        q = torch.empty((1, T, hk, dk), dtype=_BF16, device=dev)
        k = torch.empty_like(q)
        v = torch.empty((1, T, hv, dv), dtype=_BF16, device=dev)
        alpha, log_g = (torch.empty((1, T, hv), dtype=torch.float32, device=dev) for _ in range(2))
        beta = torch.empty((1, T, hv), dtype=_BF16 if mixed_step else torch.float32, device=dev)
        gdn_prefill_conv_post(
            mixed, L["conv"], None, cache.conv, mm.query_start_loc[: npf + 1], slots, has_initial, a, b,
            L["A_log"], L["dt_bias"], hk, dk, hv, dv, activation="silu", alpha_out=alpha, out=(q, k, v, log_g, beta),
        )  # fmt: skip
        out = out.unsqueeze(0)
        split = getattr(mm, "inforward_split", None)
        if split is not None:
            assert not mixed_step, "in-forward Mamba snapshots need a context-only step"
            stage_ssm, stage_conv = md.kv_cache_manager.inforward_snapshot_stage_views(i)
            assert split_conv_states_ok(cache.conv, mixed, stage_conv)
            split_conv_states(cache.conv, mixed, split, stage_conv)
            _split_scan(q, k, v, alpha, beta, cache.temporal, split, stage_ssm, out)
            return
        workspace = self._gdn_ws(md, cache.temporal)
        cu_cpu = None
        if npf > workspace[0].shape[0]:
            cu_cpu = torch.zeros(npf + 1, dtype=torch.int64)
            cu_cpu[1:] = torch.cumsum(md.seq_lens[:npf], 0)
        chunk_gated_delta_rule(
            q=q, k=k, v=v, g=alpha, beta=beta, initial_state=cache.temporal, initial_state_indices=slots,
            inplace_indexed_state_update=True, output_final_state=False, cu_seqlens=mm.query_start_loc_long[: npf + 1],
            head_first=False, use_qk_l2norm_in_kernel=False, output=out, state_workspace=workspace,
            cu_seqlens_cpu=cu_cpu, use_cp=False if T <= _GDN_PLAIN_SCAN_MAX_TOKENS else "auto", g_is_linear=True,
        )  # fmt: skip

    def _gdn_ws(self, md, ssm):
        state_bytes = math.prod(ssm.shape[1:]) * 4
        capacity = min(
            md.max_num_sequences or md.max_num_requests,
            md.max_num_tokens,
            max(1, _GDN_STATE_WORKSPACE_BYTES // state_bytes),
        )
        ws = self._gdn_workspace
        if ws is None or ws[0].shape[0] < capacity:
            state = torch.empty((capacity, *ssm.shape[1:]), dtype=torch.float32, device=ssm.device)
            ws = self._gdn_workspace = (state, torch.empty_like(state))
        return ws

    def _gdn_verify(self, md, mm, cache, L, mixed, a, b, out, slots, npf):
        cfg = self.cfg
        hk, dk = cfg.linear_num_key_heads, cfg.linear_key_head_dim
        hv, dv = cfg.linear_num_value_heads, cfg.linear_value_head_dim
        km = md.kv_cache_manager
        nd = md.seq_lens.shape[0] - npf
        tq = mixed.shape[0] // nd
        verify_only = npf == 0
        x = causal_conv1d_update(
            mixed.reshape(nd, tq, -1).transpose(1, 2), cache.conv, L["conv"], None, "silu",
            conv_state_indices=slots, intermediate_conv_window=cache.intermediate_conv_window,
            intermediate_state_indices=km.intermediate_state_indices[:nd], launch_dependent_kernels=True,
            launch_with_pdl_wait=verify_only, hoist_x=True,
        ).transpose(1, 2).reshape(nd * tq, -1)  # fmt: skip
        if verify_only:
            q, k, v, packed = x[:, : hk * dk], x[:, hk * dk : 2 * hk * dk], x[:, 2 * hk * dk :], x
        else:
            (q, k, v), packed = pack_gdn_decode_qkv(x, hk, dk, hv, dv), None
        q, k, v = q.reshape(nd, tq, hk, dk), k.reshape(nd, tq, hk, dk), v.reshape(nd, tq, hv, dv)
        replay = km.get_replay_state_update_metadata()
        assert replay is not None and cache.cache_base is None, (
            "the target runs the cached GDN replay"
        )
        partitioned = km.gdn_replay_partitioned(nd)
        all_layer_commit = partitioned and getattr(
            km, "use_gdn_cached_replay_all_layer_commit", False
        )
        common = dict(
            q=q, k=k, v=v, g=a.reshape(nd, tq, -1), beta=b.reshape(nd, tq, -1), A_log=L["A_log"],
            dt_bias=L["dt_bias"], launch_with_pdl=True, ssm_states=cache.temporal, state_indices=slots,
            old_u=cache.old_x, old_k=cache.old_B, old_G=cache.old_dt, cache_buf_idx=cache.cache_buf_idx,
            prev_num_accepted_tokens=cache.prev_num_accepted_tokens, history_size=replay.replay_history_size,
            replay_work_items=mm.replay_work_items[:nd] if partitioned else None,
            n_writes=mm.replay_n_writes if partitioned else None, use_qk_l2norm_in_kernel=True,
            packed_qkv=packed, use_all_layer_commit=all_layer_commit, output=out.view(nd, tq, hv, dv),
            replay_indices=getattr(mm, "replay_state_indices", mm.state_indices)[npf : npf + nd],
        )  # fmt: skip
        if all_layer_commit and replay.replay_history_size == 16 and cache.temporal.dtype == _BF16:
            gdn_replay_cute.cached_replay_update(
                **common,
                old_beta=None,
                config=dict(
                    _CUTE_REPLAY_CONFIG, tpc=8 * (hv // hk), **_replay_launch(nd * hk, x.device)
                ),
            )
        else:
            fused_recurrent_gated_delta_rule_cached_replay_update(
                **common, old_beta=cache.old_dA_cumsum
            )


def _split_scan(q, k, v, g, beta, ssm, split, stage_ssm, out) -> None:
    """Chunked scan of a context-only step with in-forward Mamba snapshots at P: one scan of every sequence gives
    each one's final state (the state at P for the split ones, written to the live slots), then the split
    sequences' tails are rescanned from the state at P; their outputs replace the first scan's and their final
    states go to the staging rows the cache manager restores the live slots from after committing the snapshot."""
    initial = ssm.index_select(0, split.gather)
    scan = dict(
        head_first=False, use_qk_l2norm_in_kernel=False, output_final_state=True, g_is_linear=True
    )
    core_out, final = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial,
        cu_seqlens=split.cu,
        output=out,
        **scan,
    )
    final = final.to(ssm.dtype)
    assert split_core_ok(q, k, v, g, beta, final, ssm, stage_ssm, core_out)
    tail_initial = split_state_rows(final, ssm, split)
    tq, tk, tv, tg, tbeta = gather_tail_tokens(q, k, v, g, beta, split)
    tail_out, tail_final = chunk_gated_delta_rule(
        q=tq,
        k=tk,
        v=tv,
        g=tg,
        beta=tbeta,
        initial_state=tail_initial,
        cu_seqlens=split.cu_tail,
        **scan,
    )
    tail_final, tail_out = tail_final.to(stage_ssm.dtype), tail_out.to(core_out.dtype)
    if not scatter_tail(tail_final, stage_ssm, tail_out, core_out, split):
        stage_ssm.index_copy_(0, split.stage_rows, tail_final)
        core_out[0].index_copy_(0, split.tail_tok, tail_out[0])


@disable_v2_by_default
class ModelingV2Qwen36A3bFp8pcSm120Tp1(
    SpecDecOneEngineForCausalLM[Qwen36Sm120Core, PretrainedConfig]
):
    mamba_metadata_cls = GDNMambaMetadata

    def __init__(self, model_config: ModelConfig):
        # The engine sizes and selects the hybrid KV cache manager from the text decoder's config.
        text_config = getattr(model_config.pretrained_config, "text_config", None)
        if text_config is not None:
            text_config.architectures = ["Qwen3_5MoeForCausalLM"]
            model_config.pretrained_config = text_config
        core = Qwen36Sm120Core(model_config)
        super().__init__(
            core, model_config, hidden_size=core.cfg.hidden_size, vocab_size=core.cfg.vocab_size
        )

    @classmethod
    def get_model_defaults(cls, llm_args) -> dict:
        return {"kv_cache_config": {"enable_block_reuse": False}}

    @classmethod
    def get_preferred_kv_cache_manager_version(cls, pretrained_config=None) -> str:
        return "V2"

    @classmethod
    def get_preferred_transceiver_runtime(cls, pretrained_config=None) -> str:
        return "PYTHON"

    @classmethod
    def get_recurrent_state_spec(cls, pretrained_config, *, quant_config=None):
        """The GDN conv and recurrent state of the linear-attention layers, from ``text_config``."""
        from tensorrt_llm._torch.modules.fla.cache_manager import get_gdn_cache_params
        from tensorrt_llm._torch.recurrent_state_spec import recurrent_state_spec_from_mamba_params

        text_config = getattr(pretrained_config, "text_config", None) or pretrained_config
        params = get_gdn_cache_params(text_config, quant_config=quant_config)
        return recurrent_state_spec_from_mamba_params(params, conv_sections="q_k_v")

    def load_weights(self, weights, *args, **kwargs):
        _weights.load(self, weights)

    def cache_derived_state(self):
        """With ``TRTLLM_QWEN36_FP8_DRAFT_LM_HEAD=1``, point the drafter (which took over the target's head when
        it loaded) at an FP8 copy of it, rebuilt when the target's head changes."""
        draft = self.draft_model
        if os.environ.get("TRTLLM_QWEN36_FP8_DRAFT_LM_HEAD") == "1" and draft is not None:
            head = draft.lm_head
            if not (isinstance(head, _Fp8DraftLmHead) and head.source is self.lm_head):
                head = _Fp8DraftLmHead(self.lm_head)
                logger.info(
                    f"DFlash drafter LM head: FP8 copy {tuple(head.w8.shape)} of the target's BF16 head"
                )
            draft.lm_head = head
            if getattr(draft, "draft_model_full", None) is not None:
                draft.draft_model_full.lm_head = head
        super().cache_derived_state()

    def post_load_weights(self):
        super().post_load_weights()
        self.model.post_load_weights()
