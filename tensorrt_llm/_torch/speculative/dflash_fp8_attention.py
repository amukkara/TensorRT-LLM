# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DFlash drafter block attention over an FP8 paged context cache on SM90 (CuTe DSL kernel), and the quantizing
paged append that fills that cache.

Geometry: 32 query / 8 KV heads, head_dim 128, an 8-token non-causal block, 32-token pages of an HND FP8 pool
[pages, 2, 8, 32, 128] (page = table entry), optionally a sliding window. A KV head's 4 query heads x 8 block tokens
are the M = 32 query rows (n = 4 tok + head in group).

Work split: virtual row vr = request * 8 + kv head covers tokens [st, kv_len), st = the page holding the window's
first key (kv_len - 8 - W + 1, or 0 without a window); cost SEG_COST + ceil((kv_len - st) / 128); one cost range per
CTA, two one-warpgroup CTAs per SM that run independently. Per 128-token tile: QK S^T[2 x 64 tok][32] (wgmma
m64n32k32 e4m3: K FP8 from the pool, Q quantized to FP8 per query row with scale amax / 448), lazily rescaled softmax,
PV of the previous tile interleaved (O^T[2 x 64 dims][32] += V^T P^T, m64n32k16, V widened FP8 -> FP16 in registers,
one k-step per P column).

A virtual row split over several CTAs is merged in the kernel: each part takes an arrival ticket a few tiles before
its end; the parts that are not last store (O, max, sum) and release a done counter; the last part waits for the
others and folds all parts in CTA order (so the output does not depend on which CTA merges). Both counters reset
themselves for the next launch.
"""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
import triton
import triton.language as tl
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T as _ty
from cutlass.cutlass_dsl import dsl_user_op

from tensorrt_llm._torch.cute_dsl_kernels.hopper import ptx
from tensorrt_llm._torch.cute_dsl_kernels.hopper.ptx import _asm, _ir, _struct, _unpack

I32, I64, F32 = cutlass.Int32, cutlass.Int64, cutlass.Float32


@dsl_user_op
def _wgmma_e4m3_ss(acc, desc_a, desc_b, scale_d, *, loc=None, ip=None):
    """D[64x32 f32] (+)= A[64x32 e4m3, smem desc] * B[32x32 e4m3, smem desc], both K-major."""
    n = 16
    outs = ",".join(f"${i}" for i in range(n))
    text = (
        "{ .reg .pred p; setp.ne.s32 p, %d, 0; "
        "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%s}, $%d, $%d, p, 1, 1; }"
        % (int(scale_d), outs, 2 * n, 2 * n + 1)
    )
    cons = ",".join(["=f"] * n) + "," + ",".join(str(i) for i in range(n)) + ",l,l"
    args = [_ir(x, F32, loc, ip) for x in acc] + [
        _ir(desc_a, I64, loc, ip),
        _ir(desc_b, I64, loc, ip),
    ]
    res = _asm(_struct(n, _ty.f32()), args, text, cons, loc, ip, side=True)
    return _unpack(res, n, F32, loc, ip)


@dsl_user_op
def _ldcg2_f32(gaddr, *, loc=None, ip=None):
    res = _asm(
        _struct(2, _ty.f32()),
        [_ir(gaddr, I64, loc, ip)],
        "ld.global.cg.v2.f32 {$0, $1}, [$2];",
        "=f,=f,l",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 2, F32, loc, ip)


@dsl_user_op
def _atom_add_relaxed(gaddr, v, *, loc=None, ip=None):
    return I32(
        _asm(
            _ty.i32(),
            [_ir(gaddr, I64, loc, ip), _ir(v, I32, loc, ip)],
            "atom.global.relaxed.gpu.add.u32 $0, [$1], $2;",
            "=r,l,r",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def _ldcg4_f32(gaddr, *, loc=None, ip=None):
    res = _asm(
        _struct(4, _ty.f32()),
        [_ir(gaddr, I64, loc, ip)],
        "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, F32, loc, ip)


@dsl_user_op
def _red_add_release(gaddr, v, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(gaddr, I64, loc, ip), _ir(v, I32, loc, ip)],
        "{ red.release.gpu.global.add.u32 [$1], $2; mov.u32 $0, 0; }",
        "=r,l,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _spin_until(gaddr, target, *, loc=None, ip=None):
    """Spin until the u32 at gaddr (acquire, gpu scope) reaches target."""
    _asm(
        _ty.i32(),
        [_ir(gaddr, I64, loc, ip), _ir(target, I32, loc, ip)],
        "{ .reg .pred P1; .reg .u32 v; SPIN: ld.acquire.gpu.global.u32 v, [$1]; setp.ge.u32 P1, v, $2; "
        "@!P1 bra SPIN; mov.u32 $0, v; }",
        "=r,l,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _fence_gpu(*, loc=None, ip=None):
    _asm(_ty.i32(), [], "{ fence.acq_rel.gpu; mov.u32 $0, 0; }", "=r", loc, ip, side=True)


@dsl_user_op
def _f32x2_to_bf16x2(lo, hi, *, loc=None, ip=None):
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
def _stmatrix_x4_trans(saddr, r0, r1, r2, r3, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(saddr, I32, loc, ip)] + [_ir(r, I32, loc, ip) for r in (r0, r1, r2, r3)],
        "{ stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0; }",
        "=r,r,r,r,r,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _bf16x2_to_f32x2(w, *, loc=None, ip=None):
    res = _asm(
        _struct(2, _ty.f32()),
        [_ir(w, I32, loc, ip)],
        "{ .reg .b32 t; shl.b32 t, $2, 16; mov.b32 $0, t; and.b32 t, $2, 0xffff0000; mov.b32 $1, t; }",
        "=f,=f,r",
        loc,
        ip,
    )
    return _unpack(res, 2, F32, loc, ip)


@dsl_user_op
def _f32x4_to_e4m3x4(a, b, c, d, *, loc=None, ip=None):
    """Bytes (a, b, c, d) low to high, round to nearest, saturating."""
    return I32(
        _asm(
            _ty.i32(),
            [_ir(x, F32, loc, ip) for x in (a, b, c, d)],
            "{ .reg .b16 l, h; cvt.rn.satfinite.e4m3x2.f32 l, $2, $1; "
            "cvt.rn.satfinite.e4m3x2.f32 h, $4, $3; mov.b32 $0, {l, h}; }",
            "=r,f,f,f,f",
            loc,
            ip,
        )
    )


LOG2E = 1.4426950408889634


NQH, NKV, D, BLK, TPB = 32, 8, 128, 8, 32
G = NQH // NKV  # query heads per KV head
M = BLK * G  # query rows per KV head
BLOCK_N = 128
NPG = BLOCK_N // TPB
NT = 128
H = 2  # token halves of a tile (QK) / dim halves of the head (PV) per thread
CTAS_PER_SM = 2
NW = NT // 32
STAGES = 2
MAX_ROWS = 128
NR = MAX_ROWS * NKV  # max virtual rows
KST = BLOCK_N * D  # K bytes per stage (FP8)
VST = BLOCK_N * D
LBO_Q = (M // 8) * 128  # k-core stride of Q^T / P^T (K-major, no swizzle)
O_K = 0
O_V = O_K + STAGES * KST
O_Q = O_V + STAGES * VST
O_P = O_Q + M * D
PB = BLOCK_N * M * 2
O_X = O_P + 2 * PB
O_PRE = O_X + NW * M * 4
O_LEN = O_PRE + (NR + 4) * 4
O_ST = O_LEN + NR * 4
ENT_RING = 128
ENT_REFILL = ENT_RING // 2
ENT_B = 32  # ring slot: NPG page entries, then the head's row offset
O_ENT = O_ST + NR * 4
O_HIT = O_ENT + ENT_RING * ENT_B
O_MB = O_HIT + 16
O_QS = O_MB + 8 * STAGES  # per query row Q dequant scale, M f32
SMEM = O_QS + M * 4
TK_AHEAD = 2  # a split row's part takes its merge ticket this many tiles before its end
NEG_INF = float("-inf")
RESCALE_THRESHOLD = 8.0
SEG_COST = 2  # per-segment overhead in tile units
NO_WINDOW_LO = -(1 << 30)
assert O_ENT % 16 == 0 and O_Q % 1024 == 0 and O_P % 1024 == 0 and O_QS % 16 == 0
SW128_HI = 64 | (1 << 30)  # SBO 1024 B, 128B swizzle


@cute.jit
def block_scan(v: I32, lane: I32, w: I32, s_scr: I32):
    x = v
    for i in cutlass.range_constexpr(5):
        y = ptx.shfl_up_i32(x, I32(1 << i))
        x = x + ptx.sel_i32(I32(lane >= (1 << i)), y, I32(0))
    if lane == 31:
        ptx.sts32(s_scr + w * 4, x)
    ptx.bar_sync(I32(1), I32(NT))
    off = I32(0)
    tot = I32(0)
    for ww in cutlass.range_constexpr(NW):
        t = ptx.lds32(s_scr + ww * 4)
        off = off + ptx.sel_i32(I32(w > ww), t, I32(0))
        tot = tot + t
    ptx.bar_sync(I32(1), I32(NT))
    return x + off, tot


def seg_vr(r_lo, nseg, seg):
    """Virtual row of the CTA's seg-th segment: the last row first (it is shared with the next CTA, which runs it
    second), then the first .. second to last."""
    return ptx.sel_i32(I32(seg == 0), r_lo + nseg - 1, r_lo + seg - 1)


@cute.jit
def fill_entries(
    sb: I32,
    off_ptr: I64,
    off_rs: I64,
    hs_r: I32,
    x_lo: I32,
    x_hi: I32,
    seg_cost: I32,
    r_lo: I32,
    nseg: I32,
    t_lo: I32,
    t_hi: I32,
    tidx: I32,
):
    """Thread tidx cp.asyncs the page entries of CTA tile t_lo + tidx (if below t_hi) into its ring slot, -1 past
    the row's length, and stores the tile's head row offset."""
    ti = t_lo + tidx
    if ti < t_hi:
        base = I32(0)
        vr = I32(0)
        kk = I32(0)
        for seg in cutlass.range(nseg):
            r = seg_vr(r_lo, nseg, seg)
            p0 = ptx.lds32(sb + O_PRE + r * 4) + seg_cost
            p1 = ptx.lds32(sb + O_PRE + (r + 1) * 4)
            k_lo = ptx.sel_i32(I32(x_lo > p0), x_lo - p0, I32(0))
            k_hi = ptx.sel_i32(I32(x_hi < p1), x_hi - p0, p1 - p0)
            nt = k_hi - k_lo
            if (ti >= base) & (ti < base + nt):
                vr = r
                kk = k_lo + ti - base
            base = base + nt
        ln = ptx.lds32(sb + O_LEN + vr * 4)
        st = ptx.lds32(sb + O_ST + vr * 4)
        slot = sb + O_ENT + (ti % ENT_RING) * ENT_B
        src = off_ptr + (I64(vr // NKV) * off_rs + I64(st // TPB + NPG * kk)) * 4
        ptx.cp_async4(slot, src)
        for p in cutlass.range_constexpr(1, NPG):
            if st + kk * BLOCK_N + p * TPB < ln:
                ptx.cp_async4(slot + 4 * p, src + 4 * p)
            else:
                ptx.sts32(slot + 4 * p, I32(-1))
        ptx.sts32(slot + 16, (vr % NKV) * hs_r)


@cute.jit
def issue(sb: I32, tmap: I64, ps_r: I32, ks_r: I32, ti: I32, stage: I32, n_cta: I32):
    """One thread: TMA K of CTA tile ti (if ti < n_cta) and V of tile ti - 1 (if ti >= 1) into slot `stage`; one
    128B-swizzled [32 token][128 B] box per page."""
    mb = sb + O_MB + 8 * stage
    dk = sb + O_K + stage * KST
    dv = sb + O_V + stage * VST
    hk = I32(ti < n_cta)
    hv = I32((ti >= 1) & (ti <= n_cta))
    sk = sb + O_ENT + (ti % ENT_RING) * ENT_B
    sv = sb + O_ENT + ((ti + ENT_RING - 1) % ENT_RING) * ENT_B
    ek = ptx.lds128(sk)
    ev = ptx.lds128(sv)
    hk_r = ptx.lds32(sk + 16)
    hv_r = ptx.lds32(sv + 16)
    nb = I32(0)
    for p in cutlass.range_constexpr(NPG):
        nb = (
            nb
            + ptx.sel_i32(I32(ek[p] >= 0) & hk, I32(1), I32(0))
            + ptx.sel_i32(I32(ev[p] >= 0) & hv, I32(1), I32(0))
        )
    ptx.mbar_expect_tx(mb, nb * (TPB * D))
    pol = ptx.policy_evict_first()
    for p in cutlass.range_constexpr(NPG):
        if (ek[p] >= 0) & (hk != 0):
            ptx.tma_load_2d(dk + p * 4096, tmap, I32(0), ek[p] * ps_r + hk_r, mb, pol)
        if (ev[p] >= 0) & (hv != 0):
            ptx.tma_load_2d(dv + p * 4096, tmap, I32(0), ev[p] * ps_r + hv_r + ks_r, mb, pol)


@cute.jit
def load_q(q_ptr: I64, q_bs: I64, q_ts: I64, q_hs: I64, vr: I32, tidx: I32):
    """Virtual thread vt = tidx + NT p (row n = vt // 8, 16-dim chunk c = vt % 8) loads its 16 dims (BF16)."""
    qw = []
    for p in cutlass.range_constexpr(H):
        vt = tidx + NT * p
        n = vt // 8
        c = vt % 8
        src = (
            q_ptr
            + (
                I64(vr // NKV) * q_bs
                + I64(n // G) * q_ts
                + I64((vr % NKV) * G + n % G) * q_hs
                + I64(16 * c)
            )
            * 2
        )
        qw += [ptx.ldg128(src), ptx.ldg128(src + 16)]
    return qw


@cute.jit
def store_q(sb: I32, qw, tidx: I32):
    """Q rows to smem as FP8 e4m3, K-major with 128B swizzle (row n: 128 bytes), each row scaled by 448 / amax;
    the dequant scale amax / 448 to O_QS[n]. Row n's 8 16-dim chunks are on 8 adjacent lanes."""
    for p in cutlass.range_constexpr(H):
        vt = tidx + NT * p
        n = vt // 8
        c = vt % 8
        f = []
        for w8 in cutlass.range_constexpr(8):
            lo, hi = _bf16x2_to_f32x2(qw[2 * p + w8 // 4][w8 % 4])
            f += [lo, hi]
        amax = F32(0.0)
        for v in f:
            amax = cute.arch.fmax(amax, cute.arch.fmax(v, -v))
        for msk in cutlass.range_constexpr(3):
            amax = cute.arch.fmax(amax, ptx.shfl_bfly_f32(amax, I32(1 << msk)))
        amax = ptx.sel_f32(I32(amax > F32(0.0)), amax, F32(1.0))
        inv = F32(448.0) / amax
        dst = sb + O_Q + n * 128 + ((c ^ (n % 8)) * 16)
        for k in cutlass.range_constexpr(4):
            ptx.sts32(
                dst + 4 * k,
                _f32x4_to_e4m3x4(
                    f[4 * k] * inv, f[4 * k + 1] * inv, f[4 * k + 2] * inv, f[4 * k + 3] * inv
                ),
            )
        if c == 0:
            ptx.sts_f32(sb + O_QS + n * 4, amax * F32(1.0 / 448.0))


@cute.jit
def write_out(
    o,
    lt,
    kv_scale: F32,
    out_ptr: I64,
    out_bs: I64,
    out_ts: I64,
    out_hs: I64,
    vr: I32,
    w: I32,
    g: I32,
    q: I32,
):
    """out[row, tok, head, d] = o / l * kv_scale (BF16); this thread's O^T elements: dims 64 h + 16 w + 2 g (+1),
    columns n = 8 jj + 2 q + e (token n // G, head (vr % NKV) G + n % G)."""
    base = out_ptr + I64(vr // NKV) * out_bs * 2
    for c in cutlass.range_constexpr(8):
        jj, e = c // 2, c % 2
        n = 8 * jj + 2 * q + e
        sc = ptx.sel_f32(I32(lt[c] == F32(0.0)), F32(0.0), kv_scale / lt[c])
        row = base + (I64(n // G) * out_ts + I64((vr % NKV) * G + n % G) * out_hs) * 2
        for h in cutlass.range_constexpr(H):
            d0 = 64 * h + 16 * w + 2 * g
            ptx.stg_i32(
                row + I64(d0) * 2,
                _f32x2_to_bf16x2(o[h][4 * jj + e] * sc, o[h][4 * jj + 2 + e] * sc),
            )


@cute.jit
def put_part(
    o, m, lt, part: I32, opart_ptr: I64, stat_ptr: I64, wa: I32, g: I32, q: I32, tidx: I32
):
    """Partial of a split virtual row: O^T as 8 coalesced chunks [8][NT][4] (chunk 4 h + jj = o[h][4 jj .. 4 jj + 3]),
    then (column max, column sum) [2][M]."""
    obase = opart_ptr + I64(part) * (M * D * 4)
    for h in cutlass.range_constexpr(H):
        for jj in cutlass.range_constexpr(4):
            ptx.stg4_f32(
                obase + I64(((4 * h + jj) * NT + tidx) * 16),
                o[h][4 * jj],
                o[h][4 * jj + 1],
                o[h][4 * jj + 2],
                o[h][4 * jj + 3],
            )
    if (wa == 0) & (g == 0):
        sbase = stat_ptr + I64(part) * (2 * M * 4)
        for jj in cutlass.range_constexpr(4):
            col = 8 * jj + 2 * q
            ptx.stg2_f32(sbase + I64(col) * 4, m[2 * jj], m[2 * jj + 1])
            ptx.stg2_f32(sbase + I64(M + col) * 4, lt[2 * jj], lt[2 * jj + 1])


@cute.jit
def merge_out(
    o,
    m,
    lt,
    opart_ptr: I64,
    stat_ptr: I64,
    c_first: I32,
    c_last: I32,
    total: I32,
    ctas: I32,
    cta: I32,
    vr: I32,
    kv_scale: F32,
    out_ptr: I64,
    out_bs: I64,
    out_ts: I64,
    out_hs: I64,
    w: I32,
    g: I32,
    q: I32,
    tidx: I32,
):
    """Join the other CTAs' partials of the virtual row into this CTA's (o, m, lt) and write the output."""
    ninf = F32(NEG_INF)
    own_m = list(m)
    own_l = list(lt)
    own_o = [list(oh) for oh in o]
    mx = [ninf] * 8
    lt = [F32(0.0)] * 8
    o = [[F32(0.0)] * 16 for _ in range(H)]
    for c in cutlass.range(c_first, c_last + 1):
        if c * total // ctas < (c + 1) * total // ctas:
            mine = I32(c == cta)
            part = c + vr
            sbase = stat_ptr + I64(part) * (2 * M * 4)
            obase = opart_ptr + I64(part) * (M * D * 4)
            mp = []
            lp = []
            for jj in cutlass.range_constexpr(4):
                col = 8 * jj + 2 * q
                a0, a1 = _ldcg2_f32(sbase + I64(col) * 4)
                b0, b1 = _ldcg2_f32(sbase + I64(M + col) * 4)
                mp += [a0, a1]
                lp += [b0, b1]
            op = []
            for h in cutlass.range_constexpr(H):
                oh = []
                for jj in cutlass.range_constexpr(4):
                    oh += _ldcg4_f32(obase + I64(((4 * h + jj) * NT + tidx) * 16))
                op.append(oh)
            mp = [ptx.sel_f32(mine, own_m[cc], mp[cc]) for cc in range(8)]
            lp = [ptx.sel_f32(mine, own_l[cc], lp[cc]) for cc in range(8)]
            op = [[ptx.sel_f32(mine, own_o[h][i], op[h][i]) for i in range(16)] for h in range(H)]
            for cc in cutlass.range_constexpr(8):
                mn = cute.arch.fmax(mx[cc], mp[cc])
                ms = ptx.sel_f32(I32(mn == ninf), F32(0.0), mn)
                al = ptx.ex2(mx[cc] - ms)
                be = ptx.ex2(mp[cc] - ms)
                lt[cc] = lt[cc] * al + lp[cc] * be
                mx[cc] = mn
                jj, e = cc // 2, cc % 2
                for h in cutlass.range_constexpr(H):
                    for r in cutlass.range_constexpr(2):
                        i = 4 * jj + 2 * r + e
                        o[h][i] = o[h][i] * al + op[h][i] * be
    write_out(o, lt, kv_scale, out_ptr, out_bs, out_ts, out_hs, vr, w, g, q)


def pv_words(s_v, vx, ks):
    """V words of k-step ks for both dim halves: tile tokens 16 ks + 2 q + {0, 1, 8, 9} (page ks // 2), the word
    holding the half's dims d0, d0 + 1. vx[h] = (chunk offset for even rows, for odd rows)."""
    return [
        [
            ptx.lds32(s_v + (ks // 2) * 4096 + (16 * (ks % 2) + off) * 128 + vx[h][off % 2])
            for off in (0, 1, 8, 9)
        ]
        for h in range(H)
    ]


def pv_frag(vw, selb):
    a0, a1 = ptx.e4m3x4_to_f16x2x2(ptx.prmt(vw[0], vw[1], selb))
    a2, a3 = ptx.e4m3x4_to_f16x2x2(ptx.prmt(vw[2], vw[3], selb))
    return [a0, a1, a2, a3]


def pv_step(o, vw, selb, p_dlo_b, ks):
    av = ptx.fence_regs(pv_frag(vw[0], selb) + pv_frag(vw[1], selb))
    ptx.wgmma_fence()
    desc = ptx.pack64(p_dlo_b + ks * (2 * LBO_Q >> 4), I32(128 >> 4))
    o = [ptx.wgmma_m64n32k16_rs(o[h], av[4 * h : 4 * h + 4], desc, I32(1)) for h in range(H)]
    ptx.wgmma_commit()
    ptx.wgmma_wait1()
    return o


def p_col(x, nms, lsum, qks, c):
    """Column c (n = 8 jj + 2 q + e): P = exp2(x qks + nms) for rows g, g + 8 of both token halves."""
    jj, e = c // 2, c % 2
    acc = lsum
    vals = []
    for h in range(H):
        p_lo = ptx.ex2(ptx.ffma(x[h][4 * jj + e], qks, nms))
        p_hi = ptx.ex2(ptx.ffma(x[h][4 * jj + 2 + e], qks, nms))
        acc = acc + (p_lo + p_hi)
        vals.append((p_lo, p_hi))
    return acc, vals


def p_stmatrix(pbase, pv, jp, w, lane):
    """Columns 16 jp .. 16 jp + 15 (jj = 2 jp, 2 jp + 1) of both token halves to P^T (K-major, no swizzle): one
    stmatrix.x4.trans per half; pv[c][h] = (row g, row g + 8)."""
    m = lane // 8
    i = lane % 8
    jjm = 2 * jp + m // 2
    rhm = m % 2
    for h in range(H):
        regs = []
        for jj in (2 * jp, 2 * jp + 1):
            for rh in range(2):
                regs.append(ptx.f32x2_to_f16x2(pv[2 * jj][h][rh], pv[2 * jj + 1][h][rh]))
        kb = 8 * h + 2 * w + rhm
        _stmatrix_x4_trans(pbase + (kb * (M // 8) + jjm) * 128 + i * 16, *regs)


def p_store(pbase, x, nms, lsum, qks, w, lane):
    out, pv = [], []
    for c in range(8):
        a, v = p_col(x, nms[c], lsum[c], qks[c], c)
        out.append(a)
        pv.append(v)
    p_stmatrix(pbase, pv, 0, w, lane)
    p_stmatrix(pbase, pv, 1, w, lane)
    return out


def p_store_pv(pbase, x, nms, lsum, qks, w, lane, o, s_v, vx, selb, p_dlo_b):
    """p_store with the previous tile's 8 PV k-steps interleaved, one per column; the last is left in flight."""
    lsum_new, pv = [], []
    o = [ptx.fence_regs(oh) for oh in o]
    vw = pv_words(s_v, vx, 0)
    for c in range(8):
        a, v = p_col(x, nms[c], lsum[c], qks[c], c)
        lsum_new.append(a)
        pv.append(v)
        if c == 3:
            p_stmatrix(pbase, pv, 0, w, lane)
        if c == 7:
            p_stmatrix(pbase, pv, 1, w, lane)
        vw_cur = vw
        if c < 7:
            vw = pv_words(s_v, vx, c + 1)
        o = pv_step(o, vw_cur, selb, p_dlo_b, c)
    return lsum_new, o


def pv_issue(o, vraw, selb, p_dlo_b):
    o = [ptx.fence_regs(oh) for oh in o]
    for ks in range(8):
        av = ptx.fence_regs(pv_frag(vraw[ks][0], selb) + pv_frag(vraw[ks][1], selb))
        ptx.wgmma_fence()
        desc = ptx.pack64(p_dlo_b + ks * (2 * LBO_Q >> 4), I32(128 >> 4))
        o = [ptx.wgmma_m64n32k16_rs(o[h], av[4 * h : 4 * h + 4], desc, I32(1)) for h in range(H)]
    ptx.wgmma_commit()
    return o


class _DraftSplit:
    @cute.jit
    def __call__(
        self,
        dummy: cute.Tensor,
        q_ptr: I64,
        q_bs: I64,
        q_ts: I64,
        q_hs: I64,
        pool_ptr: I64,
        pool_ps: I64,
        pool_ks: I64,
        pool_hs: I64,
        off_ptr: I64,
        off_rs: I64,
        lens_ptr: I64,
        opart_ptr: I64,
        stat_ptr: I64,
        cnt_ptr: I64,
        out_ptr: I64,
        out_bs: I64,
        out_ts: I64,
        out_hs: I64,
        kvs_ptr: I64,
        qk_scale_log2: F32,
        rows: I32,
        ctas: I32,
        window: I32,
        seg_cost: I32,
        stream,
    ):
        self.kernel(
            dummy.iterator.toint(),
            q_ptr,
            q_bs,
            q_ts,
            q_hs,
            pool_ptr,
            pool_ps,
            pool_ks,
            pool_hs,
            off_ptr,
            off_rs,
            lens_ptr,
            opart_ptr,
            stat_ptr,
            cnt_ptr,
            out_ptr,
            out_bs,
            out_ts,
            out_hs,
            kvs_ptr,
            qk_scale_log2,
            rows,
            ctas,
            window,
            seg_cost,
        ).launch(
            grid=[ctas, 1, 1],
            block=[NT, 1, 1],
            smem=SMEM,
            stream=stream,
            min_blocks_per_mp=CTAS_PER_SM,
        )

    @cute.kernel
    def kernel(
        self,
        d0: I64,
        q_ptr: I64,
        q_bs: I64,
        q_ts: I64,
        q_hs: I64,
        pool_ptr: I64,
        pool_ps: I64,
        pool_ks: I64,
        pool_hs: I64,
        off_ptr: I64,
        off_rs: I64,
        lens_ptr: I64,
        opart_ptr: I64,
        stat_ptr: I64,
        cnt_ptr: I64,
        out_ptr: I64,
        out_bs: I64,
        out_ts: I64,
        out_hs: I64,
        kvs_ptr: I64,
        qk_scale_log2: F32,
        rows: I32,
        ctas: I32,
        window: I32,
        seg_cost: I32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        wa = tidx // 32
        w = wa % 4
        lane = tidx % 32
        g = lane // 4
        q = lane % 4
        smem = cutlass.utils.SmemAllocator()
        base_t = smem.allocate_tensor(
            cutlass.Int8, cute.make_layout((SMEM,), stride=(1,)), byte_alignment=1024
        )
        sb = I32(base_t.iterator.toint())
        s_x = sb + O_X
        vrows = rows * NKV

        if tidx == 0:
            for st in cutlass.range_constexpr(STAGES):
                ptx.mbar_init(sb + O_MB + 8 * st, I32(1))
            ptx.fence_mbar_init()
            ptx.sts32(sb + O_HIT, I32(0))
            ptx.sts32(sb + O_HIT + 4, I32(-1))
        # plan over requests (rows <= NT): a request's 8 virtual rows share its cost
        r = tidx
        ln = I32(0)
        st = I32(0)
        cost = I32(0)
        if r < rows:
            ln = ptx.ldg_i32(lens_ptr + I64(r) * 4)
            lo = ln - BLK - window + 1
            lo = ptx.sel_i32(I32((window > 0) & (lo > 0)), lo, I32(0))
            st = (lo // TPB) * TPB
            cost = seg_cost + (ln - st + (BLOCK_N - 1)) // BLOCK_N
        incl, tot = block_scan(cost, lane, wa, s_x)
        base = (incl - cost) * NKV
        if r < rows:
            for h in cutlass.range_constexpr(NKV):
                ptx.sts32(sb + O_LEN + (r * NKV + h) * 4, ln)
                ptx.sts32(sb + O_ST + (r * NKV + h) * 4, st)
                ptx.sts32(sb + O_PRE + (r * NKV + h) * 4, base + h * cost)
        total = tot * NKV
        if tidx == 0:
            ptx.sts32(sb + O_PRE + vrows * 4, total)
        x_lo = cta * total // ctas
        x_hi = (cta + 1) * total // ctas
        nt_r = I32(0)
        if r < rows:
            for h in cutlass.range_constexpr(NKV):
                vr = r * NKV + h
                c0 = base + h * cost
                p0 = c0 + seg_cost
                p1 = c0 + cost
                lo = ptx.sel_i32(I32(p0 > x_lo), p0, x_lo)
                hi = ptx.sel_i32(I32(p1 < x_hi), p1, x_hi)
                if lo < hi:
                    nt_r = nt_r + hi - lo
                    prev_in = (vr > 0) & (c0 > x_lo)
                    next_in = (vr + 1 < vrows) & (p1 + seg_cost < x_hi)
                    if I32(prev_in) == 0:
                        ptx.sts32(sb + O_HIT, vr)
                    if I32(next_in) == 0:
                        ptx.sts32(sb + O_HIT + 4, vr)
        _, n_cta = block_scan(nt_r, lane, wa, s_x)
        r_lo = ptx.lds32(sb + O_HIT)
        r_hi = ptx.lds32(sb + O_HIT + 4)
        hs_r = I32(pool_hs >> 7)
        nseg = r_hi - r_lo + 1
        fill_entries(
            sb,
            off_ptr,
            off_rs,
            hs_r,
            x_lo,
            x_hi,
            seg_cost,
            r_lo,
            nseg,
            I32(0),
            ptx.sel_i32(I32(n_cta < ENT_RING), n_cta, I32(ENT_RING)),
            tidx,
        )
        qw = load_q(
            q_ptr, q_bs, q_ts, q_hs, ptx.sel_i32(I32(nseg > 0), r_lo + nseg - 1, I32(0)), tidx
        )
        kv_scale = ptx.ldg_f32(kvs_ptr)
        ptx.cp_async_wait_all()
        ptx.bar_sync(I32(1), I32(NT))
        if n_cta > 0:
            qk_scale = qk_scale_log2 * kv_scale
            tmap = pool_ptr
            ps_r = I32(pool_ps >> 7)
            ks_r = I32(pool_ks >> 7)
            if tidx == 0:
                for st0 in cutlass.range_constexpr(STAGES):
                    if st0 <= n_cta:
                        issue(sb, tmap, ps_r, ks_r, I32(st0), I32(st0), n_cta)
            for z in cutlass.range_constexpr(VST // (16 * NT)):
                ptx.sts_zero128(sb + O_V + (z * NT + tidx) * 16)
            for z in cutlass.range_constexpr(PB // (16 * NT)):
                ptx.sts_zero128(sb + O_P + PB + (z * NT + tidx) * 16)
            store_q(sb, qw, tidx)
            ptx.fence_proxy_async()
            ptx.bar_sync(I32(1), I32(NT))

            zf = F32(0.0)
            ninf = F32(NEG_INF)
            p_dlo = ((sb + O_P) >> 4) | ((LBO_Q >> 4) << 16)
            # S^T rows g, g + 8 of token half h are tokens tok0[h], tok0[h] + 8
            tok0 = [64 * h + 16 * w + g for h in range(H)]
            # V, dim half h: this thread's dims d0 = 64 h + 2 (8 w + g), d0 + 1: chunk 4 h + w, word g // 2,
            # bytes 2 (g % 2) + {0, 1}
            v_off = 2 * q * 128
            vx = [
                (
                    (((4 * h + w) ^ (2 * q)) * 16 + (g // 2) * 4),
                    (((4 * h + w) ^ (2 * q + 1)) * 16 + (g // 2) * 4),
                )
                for h in range(H)
            ]
            bsel = 2 * (g % 2)
            selb = I32(bsel | ((4 + bsel) << 4) | ((bsel + 1) << 8) | ((5 + bsel) << 12))
            tile = I32(0)
            for seg in cutlass.range(nseg):
                vr = seg_vr(r_lo, nseg, seg)
                p0 = ptx.lds32(sb + O_PRE + vr * 4) + seg_cost
                p1 = ptx.lds32(sb + O_PRE + (vr + 1) * 4)
                kv_len = ptx.lds32(sb + O_LEN + vr * 4)
                st = ptx.lds32(sb + O_ST + vr * 4)
                k_lo = ptx.sel_i32(I32(x_lo > p0), x_lo - p0, I32(0))
                k_hi = ptx.sel_i32(I32(x_hi < p1), x_hi - p0, p1 - p0)
                start = st + k_lo * BLOCK_N
                wlo = ptx.sel_i32(I32(window > 0), kv_len - BLK - window + 1, I32(NO_WINDOW_LO))
                wlo_hi = wlo + BLK - 1
                nt = k_hi - k_lo
                # the virtual row's parts: CTAs c_first .. c_last with non-empty ranges
                a_t = ptx.lds32(sb + O_PRE + vr * 4) + seg_cost
                b_t = ptx.lds32(sb + O_PRE + (vr + 1) * 4)
                c_first = ((a_t + 1) * ctas + total - 1) // total - 1
                c_last = (b_t * ctas + total - 1) // total - 1
                nparts = I32(0)
                for c in cutlass.range(c_first, c_last + 1):
                    nparts = nparts + ptx.sel_i32(
                        I32(c * total // ctas < (c + 1) * total // ctas), I32(1), I32(0)
                    )
                j_tk = ptx.sel_i32(I32(nt > TK_AHEAD), nt - TK_AHEAD, I32(0))
                tk = I32(0)
                qks = []
                for c in cutlass.range_constexpr(8):
                    qks.append(
                        qk_scale * ptx.lds_f32(sb + O_QS + (8 * (c // 2) + 2 * q + c % 2) * 4)
                    )
                inv_qks = [F32(1.0) / v for v in qks]
                o = [[zf] * 16 for _ in range(H)]
                lsum = [zf] * 8
                nms = [zf] * 8
                thr = [ninf] * 8
                for j in cutlass.range(nt):
                    if (j == j_tk) & (tidx == 0) & (nparts > 1):
                        tk = _atom_add_relaxed(cnt_ptr + I64(vr) * 4, I32(1))
                    if (tile % ENT_REFILL == 0) & (tile > 0) & (tile + ENT_REFILL < n_cta):
                        t_hi = tile + 2 * ENT_REFILL
                        fill_entries(
                            sb,
                            off_ptr,
                            off_rs,
                            hs_r,
                            x_lo,
                            x_hi,
                            seg_cost,
                            r_lo,
                            nseg,
                            tile + ENT_REFILL,
                            ptx.sel_i32(I32(n_cta < t_hi), n_cta, t_hi),
                            tidx,
                        )
                    if tile % ENT_REFILL == ENT_REFILL // 2:
                        ptx.cp_async_wait_all()
                    stage = tile % STAGES
                    t0 = start + j * BLOCK_N
                    ptx.mbar_wait(sb + O_MB + 8 * stage, (tile // STAGES) % 2)
                    s_v = sb + O_V + stage * VST + v_off

                    s = [[zf] * 16 for _ in range(H)]
                    ptx.wgmma_fence()
                    for h in cutlass.range_constexpr(H):
                        a_lo = ((sb + O_K + stage * KST + h * 8192) >> 4) | (1 << 16)
                        b_lo = ((sb + O_Q) >> 4) | (1 << 16)
                        for kk in cutlass.range_constexpr(4):
                            s[h] = _wgmma_e4m3_ss(
                                s[h],
                                ptx.pack64(a_lo + 2 * kk, I32(SW128_HI)),
                                ptx.pack64(b_lo + 2 * kk, I32(SW128_HI)),
                                0 if kk == 0 else 1,
                            )
                    ptx.wgmma_commit()
                    ptx.wgmma_wait0()
                    s = [ptx.fence_regs(sh) for sh in s]

                    masked = (t0 + BLOCK_N > kv_len) | (t0 < wlo_hi)
                    x = s
                    if masked:
                        x = [
                            [
                                ptx.sel_f32(
                                    I32(
                                        (t0 + tok0[h] + 8 * ((i % 4) // 2) < kv_len)
                                        & (
                                            t0 + tok0[h] + 8 * ((i % 4) // 2)
                                            >= wlo + 2 * (i // 4) + q // 2
                                        )
                                    ),
                                    x[h][i],
                                    ninf,
                                )
                                for i in range(16)
                            ]
                            for h in range(H)
                        ]
                    colmax = []
                    flag = I32(0)
                    for c in cutlass.range_constexpr(8):
                        jj, e = c // 2, c % 2
                        hi = cute.arch.fmax(
                            cute.arch.fmax(x[0][4 * jj + e], x[0][4 * jj + 2 + e]),
                            cute.arch.fmax(x[1][4 * jj + e], x[1][4 * jj + 2 + e]),
                        )
                        colmax.append(hi)
                        flag = flag | ptx.sel_i32(I32(hi > thr[c]), I32(1), I32(0))
                    lsum_prev = lsum
                    pbase = sb + O_P + (tile % 2) * PB
                    lsum, o = p_store_pv(
                        pbase,
                        x,
                        nms,
                        lsum,
                        qks,
                        w,
                        lane,
                        o,
                        s_v,
                        vx,
                        selb,
                        p_dlo + ((tile + 1) % 2) * (PB >> 4),
                    )
                    ptx.fence_proxy_async()
                    anyf = ptx.bar_red_or(I32(2), I32(NT), flag)
                    if (tidx == 0) & (tile + STAGES <= n_cta):
                        issue(sb, tmap, ps_r, ks_r, tile + STAGES, stage, n_cta)
                    if anyf != 0:
                        ptx.wgmma_wait0()
                        o = [ptx.fence_regs(oh) for oh in o]
                        cm = []
                        for c in cutlass.range_constexpr(8):
                            v = colmax[c] * qks[c]
                            v = cute.arch.fmax(v, ptx.shfl_bfly_f32(v, I32(4)))
                            v = cute.arch.fmax(v, ptx.shfl_bfly_f32(v, I32(8)))
                            v = cute.arch.fmax(v, ptx.shfl_bfly_f32(v, I32(16)))
                            cm.append(v)
                        if g == 0:
                            for c in cutlass.range_constexpr(8):
                                ptx.sts_f32(
                                    s_x + (wa * M + 8 * (c // 2) + 2 * q + c % 2) * 4, cm[c]
                                )
                        ptx.bar_sync(I32(1), I32(NT))
                        alpha = []
                        nms_new = []
                        thr_new = []
                        for c in cutlass.range_constexpr(8):
                            col = 8 * (c // 2) + 2 * q + c % 2
                            m_old = ptx.sel_f32(I32(thr[c] == ninf), ninf, -nms[c])
                            mx = m_old
                            for ww in cutlass.range_constexpr(NW):
                                mx = cute.arch.fmax(mx, ptx.lds_f32(s_x + (ww * M + col) * 4))
                            msafe_new = ptx.sel_f32(I32(mx == ninf), zf, mx)
                            al = ptx.sel_f32(
                                I32(m_old == ninf), F32(1.0), ptx.ex2(m_old - msafe_new)
                            )
                            alpha.append(al)
                            nms_new.append(-msafe_new)
                            thr_new.append(
                                ptx.sel_f32(
                                    I32(mx == ninf), ninf, (mx + RESCALE_THRESHOLD) * inv_qks[c]
                                )
                            )
                        nms = nms_new
                        thr = thr_new
                        o = [
                            [o[h][i] * alpha[2 * (i // 4) + i % 2] for i in range(16)]
                            for h in range(H)
                        ]
                        lsum = p_store(
                            pbase,
                            x,
                            nms,
                            [lsum_prev[c] * alpha[c] for c in range(8)],
                            qks,
                            w,
                            lane,
                        )
                        ptx.fence_proxy_async()
                        ptx.bar_sync(I32(1), I32(NT))
                    ptx.wgmma_wait0()
                    o = [ptx.fence_regs(oh) for oh in o]
                    tile = tile + 1
                # drain: PV of the segment's last tile
                stage = tile % STAGES
                ptx.mbar_wait(sb + O_MB + 8 * stage, (tile // STAGES) % 2)
                s_v = sb + O_V + stage * VST + v_off
                vraw = [pv_words(s_v, vx, ks) for ks in range(8)]
                t0 = start + (nt - 1) * BLOCK_N
                if t0 + BLOCK_N > kv_len:
                    vcnt = kv_len - t0
                    vraw = [
                        [
                            [
                                ptx.sel_i32(
                                    I32(16 * ks + 2 * q + (0, 1, 8, 9)[i] < vcnt),
                                    vraw[ks][h][i],
                                    I32(0),
                                )
                                for i in range(4)
                            ]
                            for h in range(H)
                        ]
                        for ks in range(8)
                    ]
                o = pv_issue(o, vraw, selb, p_dlo + ((tile + 1) % 2) * (PB >> 4))
                ptx.wgmma_wait0()
                if seg + 1 < nseg:
                    ptx.bar_sync(I32(1), I32(NT))
                    for z in cutlass.range_constexpr(VST // (16 * NT)):
                        ptx.sts_zero128(sb + O_V + stage * VST + (z * NT + tidx) * 16)
                    for z in cutlass.range_constexpr(PB // (16 * NT)):
                        ptx.sts_zero128(sb + O_P + ((tile + 1) % 2) * PB + (z * NT + tidx) * 16)
                o = [ptx.fence_regs(oh) for oh in o]
                m = [ptx.sel_f32(I32(thr[c] == ninf), ninf, -nms[c]) for c in range(8)]
                qn = qw
                if seg + 1 < nseg:
                    qn = load_q(q_ptr, q_bs, q_ts, q_hs, seg_vr(r_lo, nseg, seg + 1), tidx)
                # this part's column sums over the CTA's warps
                lw = []
                for c in cutlass.range_constexpr(8):
                    v = lsum[c]
                    v = v + ptx.shfl_bfly_f32(v, I32(4))
                    v = v + ptx.shfl_bfly_f32(v, I32(8))
                    v = v + ptx.shfl_bfly_f32(v, I32(16))
                    lw.append(v)
                if g == 0:
                    for c in cutlass.range_constexpr(8):
                        ptx.sts_f32(s_x + (wa * M + 8 * (c // 2) + 2 * q + c % 2) * 4, lw[c])
                ptx.bar_sync(I32(1), I32(NT))
                lt = []
                for c in cutlass.range_constexpr(8):
                    col = 8 * (c // 2) + 2 * q + c % 2
                    t = F32(0.0)
                    for ww in cutlass.range_constexpr(NW):
                        t = t + ptx.lds_f32(s_x + (ww * M + col) * 4)
                    lt.append(t)
                if nparts == 1:
                    write_out(o, lt, kv_scale, out_ptr, out_bs, out_ts, out_hs, vr, w, g, q)
                else:
                    if tidx == 0:
                        ptx.sts32(sb + O_HIT + 8, tk)
                    ptx.bar_sync(I32(1), I32(NT))
                    if ptx.lds32(sb + O_HIT + 8) < nparts - 1:
                        put_part(o, m, lt, cta + vr, opart_ptr, stat_ptr, wa, g, q, tidx)
                        _fence_gpu()
                        ptx.bar_sync(I32(1), I32(NT))
                        if tidx == 0:
                            _red_add_release(cnt_ptr + I64(NR + vr) * 4, I32(1))
                    else:
                        if tidx == 0:
                            _spin_until(cnt_ptr + I64(NR + vr) * 4, nparts - 1)
                            ptx.stg_i32(cnt_ptr + I64(vr) * 4, I32(0))
                            ptx.stg_i32(cnt_ptr + I64(NR + vr) * 4, I32(0))
                        ptx.bar_sync(I32(1), I32(NT))
                        _fence_gpu()
                        merge_out(
                            o,
                            m,
                            lt,
                            opart_ptr,
                            stat_ptr,
                            c_first,
                            c_last,
                            total,
                            ctas,
                            cta,
                            vr,
                            kv_scale,
                            out_ptr,
                            out_bs,
                            out_ts,
                            out_hs,
                            w,
                            g,
                            q,
                            tidx,
                        )
                ptx.bar_sync(I32(1), I32(NT))
                if seg + 1 < nseg:
                    store_q(sb, qn, tidx)
                    ptx.fence_proxy_async()
                    ptx.bar_sync(I32(1), I32(NT))


# -- host -------------------------------------------------------------------------------------------------------------

_TENSOR_MAPS: dict = {}


def pool_tensor_map(pool: torch.Tensor) -> torch.Tensor:
    """TMA descriptor of a [pages, 2, 8, 32, 128] FP8 pool view as a 2D UINT8 tensor of 128-byte rows."""
    key = (pool.data_ptr(), tuple(pool.shape), tuple(pool.stride()))
    t = _TENSOR_MAPS.get(key)
    if t is not None:
        return t
    assert not torch.cuda.is_current_stream_capturing(), (
        "DFlash FP8 pool tensor map built during capture"
    )
    last = sum((n - 1) * s for n, s in zip(pool.shape[:4], pool.stride()[:4]))
    nrows = last // D + 1
    err, tmap = cuda.cuTensorMapEncodeTiled(
        cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8,
        2,
        pool.data_ptr(),
        [cuda.cuuint64_t(D), cuda.cuuint64_t(nrows)],
        [cuda.cuuint64_t(D)],
        [cuda.cuuint32_t(128), cuda.cuuint32_t(TPB)],
        [cuda.cuuint32_t(1), cuda.cuuint32_t(1)],
        cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
        cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    )
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuTensorMapEncodeTiled failed: {err}")
    raw = b"".join(int(w).to_bytes(8, "little") for w in tmap.opaque)
    t = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(pool.device)
    _TENSOR_MAPS[key] = t
    return t


@functools.cache
def _compiled():
    dummy = torch.zeros(4, dtype=torch.int64, device="cuda")
    return cute.compile(
        _DraftSplit(),
        from_dlpack(dummy, assumed_align=4).mark_layout_dynamic(leading_dim=0),
        *([I64(0)] * 19),
        F32(1.0),
        I32(1),
        I32(1),
        I32(1),
        I32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def num_ctas(device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count * CTAS_PER_SM


def allocate_workspace(rows: int, device) -> tuple:
    parts = num_ctas(device) + rows * NKV
    return (
        torch.empty((parts, M, D), dtype=torch.float32, device=device),
        torch.empty((parts, 2, M), dtype=torch.float32, device=device),
        torch.zeros(
            (2 * NR,), dtype=torch.int32, device=device
        ),  # per virtual row arrivals, done; self-resetting
    )


_DUMMY: dict = {}


def supported(
    num_heads: int, num_kv_heads: int, head_dim: int, block_size: int, page_size: int
) -> bool:
    """Whether the kernels take this drafter geometry (SM90)."""
    return torch.cuda.get_device_capability() == (9, 0) and (
        num_heads,
        num_kv_heads,
        head_dim,
        block_size,
        page_size,
    ) == (NQH, NKV, D, BLK, TPB)


def attend(q, out, pool, table, kv_lens, kv_scale, window, workspace, sm_scale=None):
    """q: [B, 8, 32, 128] BF16 (any strides, unit last); out: [B, 8, 32, 128] BF16; pool: [pages, 2, 8, 32, 128] FP8;
    table: [B, max_pages] int32 page indices; kv_lens: [B] int32 (block included); kv_scale: [1] f32; window: W (<= 0:
    none)."""
    rows = kv_lens.shape[0]
    if rows > MAX_ROWS:
        raise ValueError(
            f"DFlash FP8 drafter attention takes at most {MAX_ROWS} requests, got {rows}"
        )
    ctas = num_ctas(q.device)
    o_part, stat, cnt = workspace
    dummy = _DUMMY.get(q.device)
    if dummy is None:
        dummy = _DUMMY[q.device] = torch.zeros(4, dtype=torch.int64, device=q.device)
    sm_scale = D**-0.5 if sm_scale is None else sm_scale
    _compiled()(
        dummy,
        q.data_ptr(),
        q.stride(0),
        q.stride(1),
        q.stride(2),
        pool_tensor_map(pool).data_ptr(),
        pool.stride(0),
        pool.stride(1),
        pool.stride(2),
        table.data_ptr(),
        table.stride(0),
        kv_lens.data_ptr(),
        o_part.data_ptr(),
        stat.data_ptr(),
        cnt.data_ptr(),
        out.data_ptr(),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        kv_scale.data_ptr(),
        sm_scale * LOG2E,
        rows,
        ctas,
        int(window),
        SEG_COST,
    )


# -- quantizing paged append ------------------------------------------------------------------------------------------


@triton.jit
def _append_fp8_kernel(
    k_ptr,
    v_ptr,
    k_rs,
    k_hs,
    v_rs,
    v_hs,
    rows_ptr,
    pos_ptr,
    table_ptr,
    table_rs,
    cache_ptr,
    cache_ps,
    cache_ks,
    cache_hs,
    inv_scale_ptr,
    NUM_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE: tl.constexpr,
):
    """Token i's K / V rows ([NUM_KV, HEAD_DIM], any row / head strides) x inv_scale -> FP8 e4m3 at
    cache[table[rows[i], pos // PAGE], 0 / 1, :, pos % PAGE, :]."""
    i = tl.program_id(0)
    h = tl.arange(0, NUM_KV)[:, None]
    d = tl.arange(0, HEAD_DIM)[None, :]
    row = tl.load(rows_ptr + i).to(tl.int64)
    pos = tl.load(pos_ptr + i)
    page = tl.load(table_ptr + row * table_rs + pos // PAGE).to(tl.int64)
    inv = tl.load(inv_scale_ptr)
    dst = cache_ptr + page * cache_ps + h * cache_hs + (pos % PAGE) * HEAD_DIM + d
    k = tl.load(k_ptr + i.to(tl.int64) * k_rs + h * k_hs + d).to(tl.float32) * inv
    v = tl.load(v_ptr + i.to(tl.int64) * v_rs + h * v_hs + d).to(tl.float32) * inv
    tl.store(dst, tl.clamp(k, -448.0, 448.0).to(tl.float8e4nv))
    tl.store(dst + cache_ks, tl.clamp(v, -448.0, 448.0).to(tl.float8e4nv))


def append_fp8(key, value, rows, positions, table, cache, inv_scale):
    """Quantize and store K / V rows into an FP8 HND page pool.

    key / value: [N, nkv, hd] (unit last stride); rows / positions: [N] int32 (row of ``table``, token position);
    table: [R, pages] int32 page indices; cache: [pages, 2, nkv, page, hd] float8_e4m3fn; inv_scale: [1] float32
    (K and V are stored as value * inv_scale)."""
    n = key.shape[0]
    if n == 0:
        return
    _append_fp8_kernel[(n,)](
        key,
        value,
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        rows,
        positions,
        table,
        table.stride(0),
        cache,
        cache.stride(0),
        cache.stride(1),
        cache.stride(2),
        inv_scale,
        NUM_KV=cache.shape[2],
        HEAD_DIM=cache.shape[4],
        PAGE=cache.shape[3],
        num_warps=4,
    )
