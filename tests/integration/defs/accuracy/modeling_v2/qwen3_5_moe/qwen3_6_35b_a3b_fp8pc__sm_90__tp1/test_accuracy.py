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
"""Whole-model gate for the qwen3_6_35b_a3b_fp8pc__sm_90__tp1 target: GSM8K and DFlash2 acceptance length."""

import os

import pytest

from tensorrt_llm import LLM
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.llmapi import CudaGraphConfig, DFlashDecodingConfig, KvCacheConfig
from tensorrt_llm.quantization import QuantAlgo

from .....conftest import llm_models_root
from ....accuracy_core import (
    GSM8K,
    LlmapiAccuracyTestHarness,
    assert_acceptance_length,
    compute_acceptance_length,
)
from ..._env import scoped_env_overrides

skip_not_sm90 = pytest.mark.skipif(
    get_sm_version() != 90, reason="the target is certified on sm_90 only"
)


class TestModelingV2Qwen36A3bFp8pcSm90Tp1(LlmapiAccuracyTestHarness):
    """Requires modeling_v2, so a missed route fails rather than scoring the built-in."""

    # References are keyed by this name plus the resolved quantization (FP8_PER_CHANNEL_PER_TOKEN, DFlash).
    MODEL_NAME = "Qwen/Qwen3.6-35B-A3B"
    MODEL_PATH = f"{llm_models_root()}/Qwen3.6-35B-A3B-FP8-dynamic"
    DFLASH_PATH = f"{llm_models_root()}/Qwen3.6-35B-A3B-DFlash2"
    EXTRA_EVALUATOR_KWARGS = dict(
        apply_chat_template=True,
        fewshot_as_multiturn=True,
        chat_template_kwargs=dict(enable_thinking=False),
    )
    GSM8K_MAX_OUTPUT_LEN = 512

    # The built-in implementation's floor, so the gate is not self-referential.
    ACCEPTANCE_KEY = "TestQwen3_6_35B_A3B::test_fp8_dflash2"

    MAX_NUM_TOKENS = 8192

    @skip_not_sm90
    def test_dflash2_gsm8k(self, mocker):
        """Up to 64 requests with chunked prefill and breakable prefill CUDA graphs.

        Steps that mix context and generation requests run the drafter's context store and generation path in the
        same step. Rejection sampling keeps the score of a miscomputed draft, so the acceptance length is gated too.
        """
        if not os.path.exists(self.MODEL_PATH) or not os.path.exists(self.DFLASH_PATH):
            pytest.skip(
                "Qwen3.6-35B-A3B FP8 target or DFlash2 draft model directory does not exist"
            )
        with (
            scoped_env_overrides({}) as rank_env,
            LLM(
                self.MODEL_PATH,
                env_overrides=rank_env,
                trust_remote_code=True,
                max_seq_len=4096,
                max_batch_size=64,
                max_num_tokens=self.MAX_NUM_TOKENS,
                enable_chunked_prefill=True,
                disable_mm_encoder=True,
                modeling_v2="require",
                prefill_cuda_graph_backend="breakable",
                prefill_capture_num_tokens=[
                    256,
                    512,
                    1024,
                    2048,
                    3072,
                    4096,
                    6144,
                    self.MAX_NUM_TOKENS,
                ],
                kv_cache_config=KvCacheConfig(
                    free_gpu_memory_fraction=0.8,
                    enable_block_reuse=False,
                    mamba_ssm_cache_dtype="bfloat16",
                ),
                cuda_graph_config=CudaGraphConfig(
                    enable_padding=True, batch_sizes=[1, 2, 4, 8, 16, 24, 32, 48, 64]
                ),
                speculative_config=DFlashDecodingConfig(
                    max_draft_len=7, speculative_model=self.DFLASH_PATH, attention_backend="FA4"
                ),
                max_stats_len=-1,
                enable_iter_perf_stats=True,
            ) as llm,
        ):
            assert llm.args.quant_config.quant_algo == QuantAlgo.FP8_PER_CHANNEL_PER_TOKEN
            mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", self.GSM8K_MAX_OUTPUT_LEN)
            GSM8K(self.MODEL_NAME).evaluate(llm, extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            acceptance_length = compute_acceptance_length(llm)
            print(f"[AL] dflash2 acceptance_length = {acceptance_length:.3f}")
            assert_acceptance_length(self.ACCEPTANCE_KEY, acceptance_length)
