# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint -> parameters of the target.

Every weight is declared (`declare`) in the layout its kernel reads, and filled from the checkpoint (`load`):

* GDN: one FP8 input projection ``[q k v | z]`` and an FP8 ``out_proj``, each with FP32 per-row scales; ``b`` and
  ``a`` in one BF16 projection ``[b | a]`` with ``a`` at a 32-byte-aligned row; the conv weight squeezed to
  ``[conv_dim, width]``; ``A_log`` and ``dt_bias`` in FP32. A checkpoint that keeps these projections in BF16 is
  quantized per output channel at load.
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


def gdn_columns(cfg) -> tuple[int, int, int]:
    """``(conv_dim, value_dim, a_col)``: the ``[q k v | z]`` split and the ``a`` row of ``[b | a]``."""
    key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    value_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    return 2 * key_dim + value_dim, value_dim, _up(cfg.linear_num_value_heads)


def quantize_per_row(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 codes and FP32 per-row scales ``amax / 448`` of a BF16 weight."""
    amax = w.float().abs().amax(dim=1, keepdim=True)
    s = torch.clamp(amax / torch.tensor(448.0, device=w.device), min=1e-12)
    q = torch.clamp(w.float() / s, -448.0, 448.0).to(FP8)
    return q, s.reshape(-1)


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
        conv_dim, value_dim, a_col = gdn_columns(cfg)
        hv, dv = cfg.linear_num_value_heads, cfg.linear_value_head_dim
        shapes.update(
            in_qkvz=((conv_dim + value_dim, H), FP8),
            in_qkvz_s=((conv_dim + value_dim,), torch.float32),
            in_ba=((2 * a_col, H), bf16),
            conv=((conv_dim, cfg.linear_conv_kernel_dim), bf16),
            A_log=((hv,), torch.float32),
            dt_bias=((hv,), torch.float32),
            gnorm=((dv,), bf16),
            out_proj=((H, hv * dv), FP8),
            out_proj_s=((H,), torch.float32),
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
    conv_dim, _, a_col = gdn_columns(cfg)
    hv = cfg.linear_num_value_heads

    def get(key: str) -> torch.Tensor:
        return weights[key][:].to("cuda", non_blocking=True)

    def put(dst: torch.Tensor, src: torch.Tensor) -> None:
        assert dst.shape == src.shape, (tuple(dst.shape), tuple(src.shape))
        dst.copy_(src, non_blocking=True)

    def scale(key: str) -> torch.Tensor:
        return get(key).reshape(-1).float()

    def fp8(key: str) -> tuple[torch.Tensor, torch.Tensor]:
        """A projection's FP8 weight and per-row scales: the checkpoint's, or its BF16 weight quantized."""
        x = get(key + ".weight")
        if x.dtype == FP8:
            return x, scale(key + ".weight_scale")
        return quantize_per_row(x)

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
            for rows, name in (
                (slice(0, conv_dim), "in_proj_qkv"),
                (slice(conv_dim, None), "in_proj_z"),
            ):
                q8, s8 = fp8(g + name)
                put(lw("in_qkvz")[rows], q8)
                put(lw("in_qkvz_s")[rows], s8)
            in_ba = lw("in_ba")
            in_ba.zero_()
            put(in_ba[:hv], get(g + "in_proj_b.weight"))
            put(in_ba[a_col : a_col + hv], get(g + "in_proj_a.weight"))
            put(lw("conv"), get(g + "conv1d.weight").reshape(conv_dim, -1))
            put(lw("A_log"), get(g + "A_log").float())
            put(lw("dt_bias"), get(g + "dt_bias").float())
            put(lw("gnorm"), get(g + "norm.weight"))
            q8, s8 = fp8(g + "out_proj")
            put(lw("out_proj"), q8)
            put(lw("out_proj_s"), s8)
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
