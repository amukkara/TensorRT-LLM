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
"""Inline-PTX building blocks for hand-scheduled SM120 CuTe DSL kernels, on top of the SM90 set in
``cute_dsl_kernels.hopper.ptx`` (re-exported here): warp-level mma.sync (BF16 m16n8k16, E4M3 m16n8k32), e4m3 ->
bf16 widening, packing, warp shuffles / votes, mbarrier arrive, 128-bit global stores and gpu-scope
release / acquire counters."""

import cutlass
from cutlass.cutlass_dsl import T as _ty
from cutlass.cutlass_dsl import dsl_user_op

from ..hopper.ptx import *  # noqa: F401,F403
from ..hopper.ptx import _asm, _ir, _struct, _unpack

I32, I64, F32 = cutlass.Int32, cutlass.Int64, cutlass.Float32


def _make_mma(name, text):
    @dsl_user_op
    def _mma(acc, a, b, *, loc=None, ip=None):
        args = (
            [_ir(x, F32, loc, ip) for x in acc]
            + [_ir(x, I32, loc, ip) for x in a]
            + [_ir(x, I32, loc, ip) for x in b]
        )
        res = _asm(
            _struct(4, _ty.f32()),
            args,
            text + " {$0, $1, $2, $3}, {$8, $9, $10, $11}, {$12, $13}, {$4, $5, $6, $7};",
            "=f,=f,=f,=f,0,1,2,3,r,r,r,r,r,r",
            loc,
            ip,
        )
        return _unpack(res, 4, F32, loc, ip)

    _mma.__name__ = name
    return _mma


mma_bf16_16816 = _make_mma("mma_bf16_16816", "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32")
"""D[16x8 f32] = A[16x16 bf16] * B[16x8 bf16] + C. acc: 4 F32, a: 4 I32, b: 2 I32; returns 4 F32."""
mma_e4m3_16832 = _make_mma("mma_e4m3_16832", "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32")
"""D[16x8 f32] = A[16x32 e4m3] * B[32x8 e4m3] + C. acc: 4 F32, a: 4 I32, b: 2 I32; returns 4 F32."""


@dsl_user_op
def e4m3x4_to_bf16x2x2(w, *, loc=None, ip=None):
    """A word of 4 e4m3 bytes -> (bf16x2(b0, b1), bf16x2(b2, b3)), exact (one cvt per pair; PTX 9.2, sm_120a/f)."""
    res = _asm(
        _struct(2, _ty.i32()),
        [_ir(w, I32, loc, ip)],
        "{ .reg .b16 l, h; mov.b32 {l, h}, $2; cvt.rn.bf16x2.e4m3x2 $0, l; cvt.rn.bf16x2.e4m3x2 $1, h; }",
        "=r,=r,r",
        loc,
        ip,
    )
    return _unpack(res, 2, I32, loc, ip)


@dsl_user_op
def e4m3_rows_to_bf16x2x4(x, y, *, loc=None, ip=None):
    """Words x, y of 4 e4m3 bytes each (two rows) -> bf16x2(x.e, y.e) for e = 0..3, exact: prmt pairs the bytes
    across rows, one cvt per pair."""
    res = _asm(
        _struct(4, _ty.i32()),
        [_ir(x, I32, loc, ip), _ir(y, I32, loc, ip)],
        "{ .reg .b32 a, b; .reg .b16 a0, a1, b0, b1; prmt.b32 a, $4, $5, 0x5140; prmt.b32 b, $4, $5, 0x7362; "
        "mov.b32 {a0, a1}, a; mov.b32 {b0, b1}, b; cvt.rn.bf16x2.e4m3x2 $0, a0; cvt.rn.bf16x2.e4m3x2 $1, a1; "
        "cvt.rn.bf16x2.e4m3x2 $2, b0; cvt.rn.bf16x2.e4m3x2 $3, b1; }",
        "=r,=r,=r,=r,r,r",
        loc,
        ip,
    )
    return _unpack(res, 4, I32, loc, ip)


@dsl_user_op
def bf16_lo(w, *, loc=None, ip=None):
    return F32(_asm(_ty.f32(), [_ir(w, I32, loc, ip)], "shl.b32 $0, $1, 16;", "=f,r", loc, ip))


@dsl_user_op
def bf16_hi(w, *, loc=None, ip=None):
    return F32(
        _asm(_ty.f32(), [_ir(w, I32, loc, ip)], "and.b32 $0, $1, 0xffff0000;", "=f,r", loc, ip)
    )


@dsl_user_op
def f32x2_to_bf16x2(lo, hi, *, loc=None, ip=None):
    return I32(
        _asm(
            _ty.i32(),
            [_ir(hi, F32, loc, ip), _ir(lo, F32, loc, ip)],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def f32x4_to_e4m3x4(a, b, c, d, *, loc=None, ip=None):
    """Four floats -> four e4m3 bytes (a in byte 0), round to nearest, saturating."""
    return I32(
        _asm(
            _ty.i32(),
            [_ir(x, F32, loc, ip) for x in (a, b, c, d)],
            "{ .reg .b16 l, h; cvt.rn.satfinite.e4m3x2.f32 l, $2, $1; cvt.rn.satfinite.e4m3x2.f32 h, $4, $3; "
            "mov.b32 $0, {l, h}; }",
            "=r,f,f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def shfl_idx_i32(x, src, *, loc=None, ip=None):
    return I32(
        _asm(
            _ty.i32(),
            [_ir(x, I32, loc, ip), _ir(src, I32, loc, ip)],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def shfl_bfly_i32(x, mask, *, loc=None, ip=None):
    return I32(
        _asm(
            _ty.i32(),
            [_ir(x, I32, loc, ip), _ir(mask, I32, loc, ip)],
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def vote_any(pred, *, loc=None, ip=None):
    """1 if pred != 0 in any lane of the warp."""
    return I32(
        _asm(
            _ty.i32(),
            [_ir(pred, I32, loc, ip)],
            "{ .reg .pred p, q; setp.ne.s32 p, $1, 0; vote.sync.any.pred q, p, 0xffffffff; selp.u32 $0, 1, 0, q; }",
            "=r,r",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def warp_sync(*, loc=None, ip=None):
    _asm(_ty.i32(), [], "{ bar.warp.sync 0xffffffff; mov.u32 $0, 0; }", "=r", loc, ip, side=True)


@dsl_user_op
def mbar_arrive(mbar, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(mbar, I32, loc, ip)],
        "{ mbarrier.arrive.shared::cta.b64 _, [$1]; mov.u32 $0, 0; }",
        "=r,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def stg128(gaddr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(gaddr, I64, loc, ip)] + [_ir(x, I32, loc, ip) for x in (a, b, c, d)],
        "{ st.global.v4.b32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0; }",
        "=r,l,r,r,r,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def ldg_f32x2(gaddr, *, loc=None, ip=None):
    res = _asm(
        _struct(2, _ty.f32()),
        [_ir(gaddr, I64, loc, ip)],
        "ld.global.nc.v2.f32 {$0, $1}, [$2];",
        "=f,=f,l",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 2, F32, loc, ip)


@dsl_user_op
def transpose_bytes4x4(r0, r1, r2, r3, *, loc=None, ip=None):
    """Four words (rows) of 4 bytes -> four words o[e] = (r0.e, r1.e, r2.e, r3.e), r0's byte lowest."""
    res = _asm(
        _struct(4, _ty.i32()),
        [_ir(x, I32, loc, ip) for x in (r0, r1, r2, r3)],
        "{ .reg .b32 a, b, c, d; prmt.b32 a, $4, $5, 0x5140; prmt.b32 b, $4, $5, 0x7362; "
        "prmt.b32 c, $6, $7, 0x5140; prmt.b32 d, $6, $7, 0x7362; prmt.b32 $0, a, c, 0x5410; "
        "prmt.b32 $1, a, c, 0x7632; prmt.b32 $2, b, d, 0x5410; prmt.b32 $3, b, d, 0x7632; }",
        "=r,=r,=r,=r,r,r,r,r",
        loc,
        ip,
    )
    return _unpack(res, 4, I32, loc, ip)


@dsl_user_op
def fence_acq_rel_gpu(*, loc=None, ip=None):
    _asm(_ty.i32(), [], "{ fence.acq_rel.gpu; mov.u32 $0, 0; }", "=r", loc, ip, side=True)


@dsl_user_op
def red_add_release_gpu(gaddr, v, *, loc=None, ip=None):
    """Release-ordered atomic add of v to the int32 at gaddr (no result)."""
    _asm(
        _ty.i32(),
        [_ir(gaddr, I64, loc, ip), _ir(v, I32, loc, ip)],
        "{ red.release.gpu.global.add.s32 [$1], $2; mov.u32 $0, 0; }",
        "=r,l,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def atom_add_acq_rel_gpu(gaddr, v, *, loc=None, ip=None):
    """Atomic add of v to the int32 at gaddr; returns the old value."""
    return I32(
        _asm(
            _ty.i32(),
            [_ir(gaddr, I64, loc, ip), _ir(v, I32, loc, ip)],
            "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;",
            "=r,l,r",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def wait_geq_acquire_gpu(gaddr, target, *, loc=None, ip=None):
    """Spin (with nanosleep) until the int32 at gaddr, loaded with acquire semantics, is >= target."""
    _asm(
        _ty.i32(),
        [_ir(gaddr, I64, loc, ip), _ir(target, I32, loc, ip)],
        "{ .reg .pred P1; .reg .b32 v; LAB_WAIT: ld.acquire.gpu.global.b32 v, [$1]; setp.ge.s32 P1, v, $2; "
        "@P1 bra DONE; nanosleep.u32 64; bra LAB_WAIT; DONE: mov.u32 $0, 0; }",
        "=r,l,r",
        loc,
        ip,
        side=True,
    )
