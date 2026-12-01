# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PDL wait shared by the target's Triton kernels."""

import triton
import triton.language as tl


@triton.jit
def gdc_wait_with_memory_clobber():
    """griddepcontrol.wait with a memory clobber: dependent loads cannot be hoisted above it."""
    tl.inline_asm_elementwise(
        "griddepcontrol.wait; // dummy $0",
        "=r,~{memory}",
        [],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
