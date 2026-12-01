# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint -> parameters of the target.

Every weight is declared (`declare`) in the layout its kernel reads, and filled from the checkpoint (`load`):

* GDN: one BF16 input projection ``[q k v | z | b | a]``, with ``b`` and ``a`` at 32-byte-aligned rows (the replay
  and the conv read them as row slices of one output); the conv weight squeezed to ``[conv_dim, width]``; ``A_log``
  and ``dt_bias`` in FP32.
* Attention: one FP8 ``[q_proj (per-head q / gate interleave) | k | v]`` weight with FP32 per-row scales.
* MoE: the expert stacks ``w3_w1 [E, 2I, H]`` (up rows, then gate rows) and ``w2 [E, H, I]`` with FP32 per-row
  scales; the shared expert's ``[gate | up]`` and down projections, FP8 with FP32 per-row scales.

Checkpoint scales are BF16 ``[rows, 1]``; the kernels take FP32 ``[rows]``.
"""

from __future__ import annotations

import torch
from torch import nn

FP8 = torch.float8_e4m3fn
_ALIGN = 16  # BF16 rows per 32 bytes


def _up(x: int) -> int:
    return -(-x // _ALIGN) * _ALIGN


def gdn_columns(cfg) -> tuple[int, int, int, int]:
    """``(conv_dim, b_col, a_col, rows)`` of the fused GDN input projection."""
    key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    value_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    conv_dim = 2 * key_dim + value_dim
    b_col = _up(conv_dim + value_dim)
    a_col = b_col + _up(cfg.linear_num_value_heads)
    return conv_dim, b_col, a_col, a_col + _up(cfg.linear_num_value_heads)


def _shapes(cfg, attention: bool) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    H, bf16 = cfg.hidden_size, cfg.torch_dtype
    E, inter, Is = cfg.num_experts, cfg.moe_intermediate_size, cfg.shared_expert_intermediate_size
    shapes = {
        "in_norm": ((H,), bf16),
        "post_norm": ((H,), bf16),
        "router": ((E, H), bf16),
        "w13": ((E, 2 * inter, H), FP8),
        "w13_s": ((E, 2 * inter), torch.float32),
        "w2": ((E, H, inter), FP8),
        "w2_s": ((E, H), torch.float32),
        "sh_gu": ((2 * Is, H), FP8),
        "sh_gu_s": ((2 * Is,), torch.float32),
        "sh_down": ((H, Is), FP8),
        "sh_down_s": ((H,), torch.float32),
        "sh_gate": ((1, H), bf16),
    }
    if attention:
        nq, nkv, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        rows = 2 * nq * d + 2 * nkv * d
        shapes.update(
            qkv=((rows, H), FP8),
            qkv_s=((rows,), torch.float32),
            q_norm=((d,), bf16),
            k_norm=((d,), bf16),
            o=((H, nq * d), FP8),
            o_s=((H,), torch.float32),
        )
    else:
        conv_dim, _, _, rows = gdn_columns(cfg)
        hv, dv = cfg.linear_num_value_heads, cfg.linear_value_head_dim
        shapes.update(
            in_proj=((rows, H), bf16),
            conv=((conv_dim, cfg.linear_conv_kernel_dim), bf16),
            A_log=((hv,), torch.float32),
            dt_bias=((hv,), torch.float32),
            gnorm=((dv,), bf16),
            out_proj=((H, hv * dv), bf16),
        )
    return shapes


def declare(cfg, is_attention: list[bool]) -> nn.ParameterDict:
    """Every per-layer weight, ``l{i}_{name}``, plus the final norm (meta-init intercepts the allocations)."""
    w = nn.ParameterDict()
    for i, attention in enumerate(is_attention):
        for name, (shape, dtype) in _shapes(cfg, attention).items():
            w[f"l{i}_{name}"] = nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
    w["final_norm"] = nn.Parameter(
        torch.empty(cfg.hidden_size, dtype=cfg.torch_dtype), requires_grad=False
    )
    return w


def load(model, weights) -> None:
    """Fill the core's parameters, the embedding and lm_head from the checkpoint's language-model tensors."""
    core = model.model
    cfg, w = core.cfg, core.w
    E = cfg.num_experts
    conv_dim, b_col, a_col, _ = gdn_columns(cfg)
    zdim = cfg.linear_num_value_heads * cfg.linear_value_head_dim

    def get(key: str) -> torch.Tensor:
        return weights[key][:].to("cuda", non_blocking=True)

    def put(dst: torch.Tensor, src: torch.Tensor) -> None:
        assert dst.shape == src.shape, (tuple(dst.shape), tuple(src.shape))
        dst.copy_(src, non_blocking=True)

    def scale(key: str) -> torch.Tensor:
        return get(key).reshape(-1).float()

    put(core.embed_tokens.weight.data, get("model.language_model.embed_tokens.weight"))
    put(model.lm_head.weight.data, get("lm_head.weight"))
    put(w["final_norm"].data, get("model.language_model.norm.weight"))
    for i, attention in enumerate(core.is_attention):
        p = f"model.language_model.layers.{i}."

        def lw(name: str) -> torch.Tensor:
            return w[f"l{i}_{name}"].data

        put(lw("in_norm"), get(p + "input_layernorm.weight"))
        put(lw("post_norm"), get(p + "post_attention_layernorm.weight"))
        if attention:
            a = p + "self_attn."
            put(lw("qkv"), torch.cat([get(a + f"{x}_proj.weight") for x in "qkv"]))
            put(lw("qkv_s"), torch.cat([scale(a + f"{x}_proj.weight_scale") for x in "qkv"]))
            put(lw("q_norm"), get(a + "q_norm.weight"))
            put(lw("k_norm"), get(a + "k_norm.weight"))
            put(lw("o"), get(a + "o_proj.weight"))
            put(lw("o_s"), scale(a + "o_proj.weight_scale"))
        else:
            g = p + "linear_attn."
            in_proj = lw("in_proj")
            in_proj.zero_()
            put(in_proj[:conv_dim], get(g + "in_proj_qkv.weight"))
            put(in_proj[conv_dim : conv_dim + zdim], get(g + "in_proj_z.weight"))
            put(in_proj[b_col : b_col + cfg.linear_num_value_heads], get(g + "in_proj_b.weight"))
            put(in_proj[a_col : a_col + cfg.linear_num_value_heads], get(g + "in_proj_a.weight"))
            put(lw("conv"), get(g + "conv1d.weight").reshape(conv_dim, -1))
            put(lw("A_log"), get(g + "A_log").float())
            put(lw("dt_bias"), get(g + "dt_bias").float())
            put(lw("gnorm"), get(g + "norm.weight"))
            put(lw("out_proj"), get(g + "out_proj.weight"))
        m = p + "mlp."
        put(lw("router"), get(m + "gate.weight"))
        inter = cfg.moe_intermediate_size
        for e in range(E):
            x = f"{m}experts.{e}."
            put(lw("w13")[e, :inter], get(x + "up_proj.weight"))
            put(lw("w13")[e, inter:], get(x + "gate_proj.weight"))
            put(lw("w13_s")[e, :inter], scale(x + "up_proj.weight_scale"))
            put(lw("w13_s")[e, inter:], scale(x + "gate_proj.weight_scale"))
            put(lw("w2")[e], get(x + "down_proj.weight"))
            put(lw("w2_s")[e], scale(x + "down_proj.weight_scale"))
        s = m + "shared_expert."
        put(lw("sh_gu"), torch.cat([get(s + "gate_proj.weight"), get(s + "up_proj.weight")]))
        put(
            lw("sh_gu_s"),
            torch.cat([scale(s + "gate_proj.weight_scale"), scale(s + "up_proj.weight_scale")]),
        )
        put(lw("sh_down"), get(s + "down_proj.weight"))
        put(lw("sh_down_s"), scale(s + "down_proj.weight_scale"))
        put(lw("sh_gate"), get(m + "shared_expert_gate.weight"))
    torch.cuda.synchronize()
