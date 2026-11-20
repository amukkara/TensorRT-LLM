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
"""``trtllm.triton.grouped_gemm.fp8_per_channel_per_token``."""

import os

import torch

from tensorrt_llm._utils import get_sm_version

from ....utils import ActivationType
from ..activation import ActivationParamShape, MoEActivationSupport
from ..fused_moe_triton_fp8_per_channel import run_triton_fp8_per_channel_moe
from ..impl_contract import (
    MoEDeployment,
    MoEEligibility,
    MoEProblem,
    MoERunContext,
    check_activation_support,
    require_comm_plan,
)
from ..impl_identity import register_moe_impl
from ..quantization import FP8PerChannelFusedMoEMethod
from ..vllm_cutlass_fp8_pc import run_vllm_cutlass_fp8_per_channel_moe
from .base import CutlassFusedMoEBase
from .eligibility import BF16_ONLY, SmSupport, check_cutlass_leaf
from .identity import TECHNIQUE_TRITON, cutlass_descriptor


@register_moe_impl
class TrtllmTritonFp8PerChannelPerTokenImpl(CutlassFusedMoEBase):
    """``trtllm.triton.grouped_gemm.fp8_per_channel_per_token``.

    FP8 weights with per-output-channel scales and FP8 activations quantized
    per token at run time. Batches of at most ``cutlass_min_tokens - 1`` tokens
    run in ``run_triton_fp8_per_channel_moe``; larger batches on SM90 run on
    the CUTLASS 3.x grouped GEMM in ``run_vllm_cutlass_fp8_per_channel_moe``,
    which is faster once most experts see a full M tile.
    """

    #: Smallest token count routed to the SM90 CUTLASS grouped GEMM; 0 disables it.
    cutlass_min_tokens = int(os.environ.get("TRTLLM_FP8_PC_MOE_CUTLASS_MIN_TOKENS", "1024"))

    descriptor = cutlass_descriptor(
        "fp8_per_channel_per_token",
        "Triton FP8 grouped GEMM, per-channel weight and per-token activation scales, SM89+.",
        technique=TECHNIQUE_TRITON,
        # run_triton_fp8_per_channel_moe takes no bias operands.
        supports_expert_bias=False,
    )
    sm_support = SmSupport(minimum=89)
    #: The Triton kernels are instantiated for BF16 activations only.
    supported_dtypes = BF16_ONLY
    # SwiGLU only; the clamp is taken by value.
    activation_support = MoEActivationSupport(
        kinds=frozenset({ActivationType.Swiglu}),
        limit=ActivationParamShape.UNIFORM_SCALAR,
    )
    issues_fused_moe_op = False

    @classmethod
    def can_implement(cls, p: MoEProblem, d: MoEDeployment) -> MoEEligibility:
        return check_cutlass_leaf(cls, p, d, check_activation_support(cls, p))

    def _get_quant_method(self) -> object:
        return FP8PerChannelFusedMoEMethod()

    def supports_moe_output_in_alltoall_workspace(self) -> bool:
        # run_moe returns the kernel's own tensor.
        return False

    def run_moe(self, ctx: MoERunContext, *, workspace: dict | None = None) -> torch.Tensor:
        del workspace  # The Triton kernels allocate their own intermediates.
        require_comm_plan(self, ctx)

        # The scheduler leaves token_final_scales as None when the router
        # weights were already folded into x.
        token_final_scales = ctx.token_final_scales
        if token_final_scales is None:
            token_final_scales = torch.ones_like(ctx.token_selected_experts, dtype=torch.float32)
        if self.ep_size == 1:
            local_ids, local_scales = ctx.token_selected_experts, token_final_scales
        else:
            # The kernel indexes local experts; zero the scale of every pair
            # this rank does not own.
            local_ids, offsets = self._local_slot_ids(ctx.token_selected_experts)
            local_scales = token_final_scales * (local_ids == offsets).to(token_final_scales.dtype)

        use_cutlass = (
            self.cutlass_min_tokens > 0
            and ctx.x.shape[0] >= self.cutlass_min_tokens
            and get_sm_version() == 90
        )
        run = (
            run_vllm_cutlass_fp8_per_channel_moe if use_cutlass else run_triton_fp8_per_channel_moe
        )
        return run(
            ctx.x,
            local_ids,
            local_scales,
            self.w3_w1_weight,
            self.quant_scales.fc31_weight_scale,
            self.w2_weight,
            self.quant_scales.fc2_weight_scale,
            swiglu_limit=self.act_clamp,
            output_dtype=ctx.output_dtype,
        )
