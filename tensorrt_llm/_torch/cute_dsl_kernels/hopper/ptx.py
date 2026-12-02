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
"""Inline-PTX building blocks for hand-scheduled SM90 CuTe DSL kernels.

Shared-memory and global loads / stores and cp.async by raw address, TMA loads and mbarriers, named barriers, PDL
grid-dependency control, FP8 / BF16 / FP32 -> FP16 conversions, shuffles and selects, and register-A (RS) FP16
wgmma with its fence / commit / wait. Addresses are I32 shared-memory or I64 global addresses; each op is a
``dsl_user_op`` usable inside ``cute.jit`` / ``cute.kernel`` code.
"""

import cutlass
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T as _ty
from cutlass.cutlass_dsl import dsl_user_op

I32, I64, F32 = cutlass.Int32, cutlass.Int64, cutlass.Float32


def _ir(x, cls, loc, ip):
    return cls(x).ir_value(loc=loc, ip=ip)


def _asm(ret, args, text, cons, loc, ip, side=False):
    return llvm.inline_asm(
        ret,
        args,
        text,
        cons,
        has_side_effects=side,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _unpack(res, n, ty, loc, ip):
    ir_ty = _ty.i32() if ty is I32 else _ty.f32()
    return [ty(llvm.extractvalue(ir_ty, res, [i], loc=loc, ip=ip)) for i in range(n)]


def _struct(n, ty):
    return llvm.StructType.get_literal([ty] * n)


@dsl_user_op
def lds128(saddr, *, loc=None, ip=None):
    res = _asm(
        _struct(4, _ty.i32()),
        [_ir(saddr, I32, loc, ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, I32, loc, ip)


@dsl_user_op
def lds32(saddr, *, loc=None, ip=None):
    return I32(
        _asm(
            _ty.i32(),
            [_ir(saddr, I32, loc, ip)],
            "ld.shared.b32 $0, [$1];",
            "=r,r",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def lds_f32(saddr, *, loc=None, ip=None):
    return F32(
        _asm(
            _ty.f32(),
            [_ir(saddr, I32, loc, ip)],
            "ld.shared.f32 $0, [$1];",
            "=f,r",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def sts32(saddr, v, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(saddr, I32, loc, ip), _ir(v, I32, loc, ip)],
        "{ st.shared.b32 [$1], $2; mov.u32 $0, 0; }",
        "=r,r,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def sts_f32(saddr, v, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(saddr, I32, loc, ip), _ir(v, F32, loc, ip)],
        "{ st.shared.f32 [$1], $2; mov.u32 $0, 0; }",
        "=r,r,f",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def sts_zero128(saddr, *, loc=None, ip=None):
    """16 zero bytes to smem."""
    _asm(
        _ty.i32(),
        [_ir(saddr, I32, loc, ip)],
        "{ .reg .b32 z; mov.b32 z, 0; st.shared.v4.b32 [$1], {z, z, z, z}; mov.u32 $0, 0; }",
        "=r,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def ldg128(gaddr, *, loc=None, ip=None):
    res = _asm(
        _struct(4, _ty.i32()),
        [_ir(gaddr, I64, loc, ip)],
        "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, I32, loc, ip)


@dsl_user_op
def ldg_i32(gaddr, *, loc=None, ip=None):
    return I32(
        _asm(
            _ty.i32(),
            [_ir(gaddr, I64, loc, ip)],
            "ld.global.nc.b32 $0, [$1];",
            "=r,l",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def ldg_f32(gaddr, *, loc=None, ip=None):
    return F32(
        _asm(
            _ty.f32(),
            [_ir(gaddr, I64, loc, ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def stg2_f32(gaddr, a, b, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(gaddr, I64, loc, ip), _ir(a, F32, loc, ip), _ir(b, F32, loc, ip)],
        "{ st.global.v2.f32 [$1], {$2, $3}; mov.u32 $0, 0; }",
        "=r,l,f,f",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def stg4_f32(gaddr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(gaddr, I64, loc, ip)] + [_ir(x, F32, loc, ip) for x in (a, b, c, d)],
        "{ st.global.v4.f32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0; }",
        "=r,l,f,f,f,f",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def cp_async4(saddr, gaddr, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(saddr, I32, loc, ip), _ir(gaddr, I64, loc, ip)],
        "{ cp.async.ca.shared.global [$1], [$2], 4; mov.u32 $0, 0; }",
        "=r,r,l",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def cp_async_wait_all(*, loc=None, ip=None):
    _asm(_ty.i32(), [], "{ cp.async.wait_all; mov.u32 $0, 0; }", "=r", loc, ip, side=True)


@dsl_user_op
def prefetch_l2(gaddr, nbytes, *, loc=None, ip=None):
    """Bulk prefetch of [gaddr, gaddr + nbytes) into L2 (16-byte aligned, size a multiple of 16)."""
    _asm(
        _ty.i32(),
        [_ir(gaddr, I64, loc, ip), _ir(nbytes, I32, loc, ip)],
        "{ cp.async.bulk.prefetch.L2.global [$1], $2; mov.u32 $0, 0; }",
        "=r,l,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def policy_evict_first(*, loc=None, ip=None):
    return I64(
        _asm(
            _ty.i64(),
            [],
            "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;",
            "=l",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def tma_load_2d(saddr, tmap, c0, c1, mbar, policy, *, loc=None, ip=None):
    """cp.async.bulk.tensor 2D tile load (tensor map at generic address `tmap`, coordinates (c0 inner, c1)) into smem,
    completing on mbarrier `mbar`, with an L2 cache-policy hint."""
    _asm(
        _ty.i32(),
        [
            _ir(saddr, I32, loc, ip),
            _ir(tmap, I64, loc, ip),
            _ir(c0, I32, loc, ip),
            _ir(c1, I32, loc, ip),
            _ir(mbar, I32, loc, ip),
            _ir(policy, I64, loc, ip),
        ],
        "{ cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[$1], [$2, {$3, $4}], [$5], $6; mov.u32 $0, 0; }",
        "=r,r,l,r,r,r,l",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def mbar_init(saddr, count, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(saddr, I32, loc, ip), _ir(count, I32, loc, ip)],
        "{ mbarrier.init.shared::cta.b64 [$1], $2; mov.u32 $0, 0; }",
        "=r,r,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def fence_mbar_init(*, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [],
        "{ fence.mbarrier_init.release.cluster; mov.u32 $0, 0; }",
        "=r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def mbar_expect_tx(mbar, nbytes, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(mbar, I32, loc, ip), _ir(nbytes, I32, loc, ip)],
        "{ mbarrier.arrive.expect_tx.shared::cta.b64 _, [$1], $2; mov.u32 $0, 0; }",
        "=r,r,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def mbar_wait(mbar, phase, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(mbar, I32, loc, ip), _ir(phase, I32, loc, ip)],
        "{ .reg .pred P1; LAB_WAIT: mbarrier.try_wait.parity.shared::cta.b64 P1, [$1], $2; "
        "@P1 bra DONE; bra LAB_WAIT; DONE: mov.u32 $0, 0; }",
        "=r,r,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def bar_sync(bar_id, nthreads, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(bar_id, I32, loc, ip), _ir(nthreads, I32, loc, ip)],
        "{ bar.sync $1, $2; mov.u32 $0, 0; }",
        "=r,r,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def bar_red_or(bar_id, nthreads, pred, *, loc=None, ip=None):
    """bar.red.or.pred over `nthreads`: returns 1 if any thread's pred != 0."""
    return I32(
        _asm(
            _ty.i32(),
            [_ir(bar_id, I32, loc, ip), _ir(nthreads, I32, loc, ip), _ir(pred, I32, loc, ip)],
            "{ .reg .pred p, q; setp.ne.s32 p, $3, 0; bar.red.or.pred q, $1, $2, p; selp.u32 $0, 1, 0, q; }",
            "=r,r,r,r",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def fence_proxy_async(*, loc=None, ip=None):
    _asm(
        _ty.i32(), [], "{ fence.proxy.async.shared::cta; mov.u32 $0, 0; }", "=r", loc, ip, side=True
    )


@dsl_user_op
def griddep_launch(*, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [],
        "{ griddepcontrol.launch_dependents; mov.u32 $0, 0; }",
        "=r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def griddep_wait(*, loc=None, ip=None):
    _asm(_ty.i32(), [], "{ griddepcontrol.wait; mov.u32 $0, 0; }", "=r", loc, ip, side=True)


@dsl_user_op
def e4m3x4_to_f16x2x2(w, *, loc=None, ip=None):
    """A word of 4 e4m3 bytes -> (half2(b0, b1), half2(b2, b3)), exact."""
    res = _asm(
        _struct(2, _ty.i32()),
        [_ir(w, I32, loc, ip)],
        "{ .reg .b16 lo, hi; mov.b32 {lo, hi}, $2; cvt.rn.f16x2.e4m3x2 $0, lo; cvt.rn.f16x2.e4m3x2 $1, hi; }",
        "=r,=r,r",
        loc,
        ip,
    )
    return _unpack(res, 2, I32, loc, ip)


@dsl_user_op
def bf16x2_to_f16x2(w, *, loc=None, ip=None):
    """bf16x2 word -> f16x2 word (round to nearest)."""
    return I32(
        _asm(
            _ty.i32(),
            [_ir(w, I32, loc, ip)],
            "{ .reg .b32 lo, hi; shl.b32 lo, $1, 16; and.b32 hi, $1, 0xffff0000; "
            "cvt.rn.f16x2.f32 $0, hi, lo; }",
            "=r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def f32x2_to_f16x2(lo, hi, *, loc=None, ip=None):
    return I32(
        _asm(
            _ty.i32(),
            [_ir(hi, F32, loc, ip), _ir(lo, F32, loc, ip)],
            "cvt.rn.f16x2.f32 $0, $1, $2;",
            "=r,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def prmt(a, b, sel, *, loc=None, ip=None):
    return I32(
        _asm(
            _ty.i32(),
            [_ir(a, I32, loc, ip), _ir(b, I32, loc, ip), _ir(sel, I32, loc, ip)],
            "prmt.b32 $0, $1, $2, $3;",
            "=r,r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def sel_i32(p, a, b, *, loc=None, ip=None):
    """p != 0 ? a : b"""
    return I32(
        _asm(
            _ty.i32(),
            [_ir(p, I32, loc, ip), _ir(a, I32, loc, ip), _ir(b, I32, loc, ip)],
            "{ .reg .pred q; setp.ne.s32 q, $1, 0; selp.b32 $0, $2, $3, q; }",
            "=r,r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def sel_f32(p, a, b, *, loc=None, ip=None):
    return F32(
        _asm(
            _ty.f32(),
            [_ir(p, I32, loc, ip), _ir(a, F32, loc, ip), _ir(b, F32, loc, ip)],
            "{ .reg .pred q; setp.ne.s32 q, $1, 0; selp.f32 $0, $2, $3, q; }",
            "=f,r,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def ex2(x, *, loc=None, ip=None):
    return F32(
        _asm(_ty.f32(), [_ir(x, F32, loc, ip)], "ex2.approx.ftz.f32 $0, $1;", "=f,f", loc, ip)
    )


@dsl_user_op
def ffma(a, b, c, *, loc=None, ip=None):
    """a * b + c, one fma.rn.f32."""
    return F32(
        _asm(
            _ty.f32(),
            [_ir(a, F32, loc, ip), _ir(b, F32, loc, ip), _ir(c, F32, loc, ip)],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def pack64(lo, hi, *, loc=None, ip=None):
    """(hi << 32) | lo as one 64-bit register pair (no arithmetic)."""
    return I64(
        _asm(
            _ty.i64(),
            [_ir(lo, I32, loc, ip), _ir(hi, I32, loc, ip)],
            "mov.b64 $0, {$1, $2};",
            "=l,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def shfl_bfly_f32(x, mask, *, loc=None, ip=None):
    return F32(
        _asm(
            _ty.f32(),
            [_ir(x, F32, loc, ip), _ir(mask, I32, loc, ip)],
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=f,f,r",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def shfl_up_i32(x, d, *, loc=None, ip=None):
    return I32(
        _asm(
            _ty.i32(),
            [_ir(x, I32, loc, ip), _ir(d, I32, loc, ip)],
            "shfl.sync.up.b32 $0, $1, $2, 0, 0xffffffff;",
            "=r,r,r",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def wgmma_fence(*, loc=None, ip=None):
    _asm(_ty.i32(), [], "{ wgmma.fence.sync.aligned; mov.u32 $0, 0; }", "=r", loc, ip, side=True)


@dsl_user_op
def wgmma_commit(*, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [],
        "{ wgmma.commit_group.sync.aligned; mov.u32 $0, 0; }",
        "=r",
        loc,
        ip,
        side=True,
    )


def _make_wgmma_wait(n):
    @dsl_user_op
    def _wait(*, loc=None, ip=None):
        _asm(
            _ty.i32(),
            [],
            f"{{ wgmma.wait_group.sync.aligned {n}; mov.u32 $0, 0; }}",
            "=r",
            loc,
            ip,
            side=True,
        )

    return _wait


def _make_wgmma_m64nk16_rs(n_cols):
    n = n_cols // 2

    @dsl_user_op
    def _mma(acc, a, desc_b, scale_d, *, loc=None, ip=None):
        outs = ",".join(f"${i}" for i in range(n))
        a_ops = [f"${2 * n + i}" for i in range(4)]
        d_op = f"${2 * n + 4}"
        s_op = f"${2 * n + 5}"
        text = (
            "{ .reg .pred p; setp.ne.s32 p, " + s_op + ", 0; "
            f"wgmma.mma_async.sync.aligned.m64n{n_cols}k16.f32.f16.f16 {{"
            + outs
            + "}, {"
            + ",".join(a_ops)
            + "}, "
            + d_op
            + ", p, 1, 1, 0; }"
        )
        cons = ",".join(["=f"] * n) + "," + ",".join(str(i) for i in range(n)) + ",r,r,r,r,l,r"
        args = (
            [_ir(x, F32, loc, ip) for x in acc]
            + [_ir(x, I32, loc, ip) for x in a]
            + [_ir(desc_b, I64, loc, ip), _ir(scale_d, I32, loc, ip)]
        )
        res = _asm(_struct(n, _ty.f32()), args, text, cons, loc, ip, side=True)
        return _unpack(res, n, F32, loc, ip)

    _mma.__doc__ = (
        f"D[64x{n_cols} f32] (+)= A[64x16 f16, registers] * B[16x{n_cols} f16, smem K-major, desc]. acc: {n} F32; "
        "a: 4 I32 (half2); scale_d: I32 (0 -> D = A*B). Returns the accumulator."
    )
    return _mma


@dsl_user_op
def fence_regs(vals, *, loc=None, ip=None):
    """Pin register values at this point (empty volatile asm with tied operands, as CUTLASS warpgroup_fence_operand),
    so their definitions cannot sink past a following wgmma.fence. vals: list of I32 or of F32."""
    n = len(vals)
    cls = I32 if isinstance(vals[0], I32) else F32
    c = "r" if cls is I32 else "f"
    ty = _ty.i32() if cls is I32 else _ty.f32()
    res = _asm(
        _struct(n, ty),
        [_ir(v, cls, loc, ip) for v in vals],
        "",
        ",".join([f"={c}"] * n) + "," + ",".join(str(i) for i in range(n)),
        loc,
        ip,
        side=True,
    )
    return _unpack(res, n, cls, loc, ip)


wgmma_wait0 = _make_wgmma_wait(0)
wgmma_wait1 = _make_wgmma_wait(1)
wgmma_m64n32k16_rs = _make_wgmma_m64nk16_rs(32)
wgmma_m64n64k16_rs = _make_wgmma_m64nk16_rs(64)


@dsl_user_op
def stg_i32(gaddr, v, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(gaddr, I64, loc, ip), _ir(v, I32, loc, ip)],
        "{ st.global.b32 [$1], $2; mov.u32 $0, 0; }",
        "=r,l,r",
        loc,
        ip,
        side=True,
    )
