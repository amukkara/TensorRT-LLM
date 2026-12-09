# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The target's CuTe GDN cached replay (``kernels/gdn_replay_cute.py``) on SM120 at Qwen3.6-35B-A3B's geometry, with
the launch the target picks for each batch (``modeling._replay_launch``).

Consecutive verify steps of the partitioned (all-layer-commit) path are driven through the Triton cached-replay
entry's test harness (``_Bench``: bf16 state, work items, the all-layer commit, random acceptance). Every call is held
to the entry's reference on its own inputs (output and the four state buffers, the harness's bands), and after the
commit to the reference that commits in-kernel. CUDA-graph replay matches eager bit for bit.
"""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5_moe.kernels import gdn_replay_cute
from tensorrt_llm._torch.modeling_v2.models.qwen3_5_moe.qwen3_6_35b_a3b_fp8pc__sm_120__tp1 import (
    modeling,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="needs an SM12x GPU",
)

_MV2_TESTS = Path(__file__).resolve().parents[3]
if str(_MV2_TESTS) not in sys.path:
    sys.path.insert(0, str(_MV2_TESTS))
_spec = importlib.util.spec_from_file_location(
    "cached_replay_harness",
    _MV2_TESTS
    / "models/qwen4_exp/ops/ssm"
    / "test_modeling_v2_fused_recurrent_gated_delta_rule_cached_replay_update.py",
)
trep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(trep)

H, HV, T = 16, 32, 8


def _bench(n: int, steps: int, layers: int = 2) -> "trep._Bench":
    spec = dict(path="all_layer", n=n, t=T, H=H, HV=HV, state_dtype=torch.bfloat16, layers=layers,
                slots=n + 8, steps=steps)  # fmt: skip
    return trep._Bench(spec, seed=n, exact=False)


def _call(kw: dict, n: int) -> torch.Tensor:
    config = dict(
        modeling._CUTE_REPLAY_CONFIG, tpc=8 * (HV // H), **modeling._replay_launch(n * H, "cuda")
    )
    return gdn_replay_cute.cached_replay_update(
        **dict(kw, old_beta=None, launch_with_pdl=True), config=config
    )


# 16 and 32 requests fit one wave at 3 CTAs an SM (4 warps), 40 needs 4 (2 warps), 48 and 64 take two waves (4 warps).
@pytest.mark.parametrize("n", [16, 32, 40, 48, 64])
def test_steps_match_reference(n: int) -> None:
    bench = _bench(n, steps=4)
    wraps = 0
    try:
        for _ in range(bench.steps):
            wraps += bench.writes()[1].numel()
            bench.prepare()
            results = []
            for layer in range(bench.layers):
                kw = bench.kwargs(layer, bench.inputs())
                ref = bench.reference(kw)
                committed = bench.reference(
                    dict(kw, replay_work_items=None, n_writes=None, use_all_layer_commit=False)
                )
                got = _call(kw, n)
                trep._compare((got, *bench.observed(layer)), ref)
                results.append((got, committed))
            bench.commit()
            for layer, (got, committed) in enumerate(results):
                trep._compare((got, *bench.observed(layer)), committed)
            bench.accept(bench.draw_acceptance())
    finally:
        bench.close()
    assert wraps > 0, "no step wrapped the history"


@pytest.mark.parametrize("n", [40, 48])
def test_cuda_graph_matches_eager(n: int) -> None:
    bench = _bench(n, steps=1, layers=1)
    try:
        bench.prepare()
        kw = bench.kwargs(0, bench.inputs())
        out = torch.empty(n, T, HV, 128, dtype=torch.bfloat16, device="cuda")
        _call(dict(kw, output=out), n)
        eager = out.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _call(dict(kw, output=out), n)
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, eager)
    finally:
        bench.close()
