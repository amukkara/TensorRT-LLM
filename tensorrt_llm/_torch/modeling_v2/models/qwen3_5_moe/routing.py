# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where a Qwen3_5MoeForConditionalGeneration config lands.

Qwen3.5 / 3.6 MoE text decoding with FP8 per-channel weights and per-token FP8 activations on one SM90 GPU,
speculating with a standalone DFlash drafter, lands on `qwen3_6_35b_a3b_fp8pc__sm_90__tp1`, and on one SM120 GPU on
`qwen3_6_35b_a3b_fp8pc__sm_120__tp1`. Everything else raises
``NoTarget``: under ``auto`` the engine then runs Modeling V1.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

from tensorrt_llm.quantization.mode import QuantAlgo

from ..._router_index import NoTarget, engine_kv_cache_quant_algo, routes

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs


@routes("Qwen3_5MoeForConditionalGeneration")
def route(
    model_config: ModelConfig, llm_args: TorchLlmArgs, compute_capability: Tuple[int, int]
) -> type:
    """Return the target class for this deployment, or raise ``NoTarget`` saying why none fits."""
    mapping, spec = model_config.mapping, model_config.spec_config
    quant = getattr(model_config.quant_config, "quant_algo", None)
    kv = engine_kv_cache_quant_algo(model_config, llm_args)
    one_gpu = mapping.world_size == 1 and not mapping.enable_attention_dp
    dflash = spec is not None and spec.spec_dec_mode.is_dflash()
    if not (
        compute_capability in ((9, 0), (12, 0))
        and one_gpu
        and quant == QuantAlgo.FP8_PER_CHANNEL_PER_TOKEN
        and kv in (None, QuantAlgo.FP8)
        and dflash
    ):
        raise NoTarget(
            f"compute capability {compute_capability}, world_size={mapping.world_size} "
            f"(attention_dp={mapping.enable_attention_dp}), weights {quant}, KV cache {kv or 'bf16'}, "
            f"speculative decoding {spec.spec_dec_mode.name if spec is not None else 'off'}; the qwen3_5_moe "
            "target is an FP8_PER_CHANNEL_PER_TOKEN checkpoint on one SM90 or SM120 GPU with a BF16 or FP8 KV cache, "
            "speculating with DFlash"
        )
    if compute_capability == (12, 0):
        from .qwen3_6_35b_a3b_fp8pc__sm_120__tp1.modeling import ModelingV2Qwen36A3bFp8pcSm120Tp1

        return ModelingV2Qwen36A3bFp8pcSm120Tp1
    from .qwen3_6_35b_a3b_fp8pc__sm_90__tp1.modeling import ModelingV2Qwen36A3bFp8pcSm90Tp1

    return ModelingV2Qwen36A3bFp8pcSm90Tp1
