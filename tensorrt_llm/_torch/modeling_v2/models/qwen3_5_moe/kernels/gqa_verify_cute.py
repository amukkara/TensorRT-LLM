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
"""SM90 split + merge of GQA verify attention over an FP8 paged KV cache (CuTe DSL split kernel, Triton merge).

Geometry: 16 query / 2 KV heads, head_dim 256 and 32-token pages of an HND FP8 (e4m3) pool whose page is
``entry // 2`` (compile-time); ``q_len`` 1 to 8 (runtime). A KV head's 8 query heads x 8 token slots are the M = 64
query rows of one tile; with ``q_len < 8`` the slots past ``q_len`` repeat the last token's query (in bounds, no extra
rescales) and the merge stores only the real tokens.

Work split: request ``r`` costs ``SEG_COST + ceil(kv_len / 128)`` units; the batch's units are cut into
``SMs / 2`` equal ranges per KV head and CTA ``c`` (one per SM) streams range ``c``: the 128-token tiles of one or
more requests (segments). Each (CTA, request) writes an unnormalized partial (output, running max, row sums) and
``_merge_kernel`` joins a request's partials. Lengths, page entries and the ranges are all read or computed on the
device, so a step is CUDA-graph capturable and needs no host planning.

Per 128-token tile, the CTA's two warpgroups (wg = 0, 1):

* QK: ``S^T[tokens 64 wg .. +63][64 q] = K . Q^T`` (16 wgmma m64n64k16, A = K widened FP8 -> FP16 in registers,
  B = Q^T in shared memory as FP16);
* softmax over the tile with a lazily raised running max shared by both warpgroups (a tile rescales only when a
  score exceeds the max by more than 2^8; the flags are ORed by the barrier that publishes P), ``P^T`` (FP16) to a
  double-buffered shared tile;
* PV of the previous tile, interleaved with this tile's softmax: ``O^T[dims 128 wg .. +127][64 q] += V^T . P^T``
  (2 x 8 wgmma, A = V^T widened in registers), one k-step per two P columns with at most two in flight, so the
  tensor pipe works through the softmax. Pipeline slot ``s`` holds K of tile ``t`` and V of tile ``t - 1``; the
  first tile of a segment runs this PV on a zeroed P buffer and V slot, and the last tile's PV drains after the
  loop.

K and V arrive by TMA (two 128B-swizzled [32 token][128 B] boxes per page and head, L2 evict-first) into two
64 KB slots; the token-to-row maps make the K and V shared-memory reads conflict-free.

Numerics: FP8 K / V widen to FP16 exactly; Q is converted from BF16 to FP16 (exact within FP16's normal range);
QK and PV accumulate in FP32; P is FP16; the partials, statistics and the merge are FP32. The KV dequantization
scale is folded into the softmax scale (K) and the merge (V).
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

from tensorrt_llm._torch.cute_dsl_kernels.hopper import ptx

from .pdl import gdc_wait_with_memory_clobber

I32, I64, F32 = cutlass.Int32, cutlass.Int64, cutlass.Float32
LOG2E = 1.4426950408889634

# -- split kernel -----------------------------------------------------------------------------------------------------

NQ, NKV, D, Q_LEN, TPB = 16, 2, 256, 8, 32  # Q_LEN: token slots of a tile (max q_len)
BLOCK_N = 128  # tokens per tile (4 pages)
NPG = BLOCK_N // TPB
NT = 256  # threads per CTA (2 warpgroups)
NW = NT // 32
M = 64  # query rows per KV head
VP = 256  # V row pitch in smem
STAGES = 2
NR = 256  # max rows (the caller falls back above it)
KST = BLOCK_N * 256  # K bytes per stage
VST = BLOCK_N * VP
O_K = 0
O_V = O_K + STAGES * KST
O_Q = O_V + STAGES * VST
O_P = O_Q + M * D * 2
PB = BLOCK_N * M * 2  # bytes per P buffer
O_X = O_P + 2 * PB  # cross-warp exchange, NW x 64 f32
O_PRE = O_X + NW * 64 * 4  # exclusive cost prefix per row, rows + 1 entries
O_LEN = O_PRE + (NR + 4) * 4  # KV length per row
ENT_RING = 128  # CTA tiles whose block-table entries are held in smem
ENT_REFILL = ENT_RING // 2
O_ENT = (
    O_LEN + NR * 4
)  # block-table entries of CTA tile ti at slot ti % ENT_RING: NPG pages, -1 past the length
O_HIT = O_ENT + ENT_RING * 4 * NPG  # first and last row of the CTA
O_MB = O_HIT + 16
SMEM = O_MB + 8 * STAGES
NEG_INF = float("-inf")
RESCALE_THRESHOLD = 8.0
SEG_COST = 2  # default per-segment overhead in tile units (a kernel argument)
Q_PREFETCH_AHEAD = 2  # tiles before a segment's end at which the next row's Q is prefetched to L2
ODIV = 2  # block-table entry / page divisor


@cute.jit
def block_scan(v: I32, lane: I32, w: I32, s_scr: I32):
    """Inclusive sum scan of v over the NT threads; returns (scan, total). Uses NW words of smem at s_scr."""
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


@cute.jit
def fill_entries(
    sb: I32,
    off_ptr: I64,
    off_rs: I64,
    x_lo: I32,
    x_hi: I32,
    seg_cost: I32,
    r_lo: I32,
    nseg: I32,
    t_lo: I32,
    t_hi: I32,
    tidx: I32,
):
    """Thread tidx cp.asyncs the block-table entries of CTA tile t_lo + tidx (if below t_hi) into its ring slot;
    pages past the row's length get -1. t_hi - t_lo <= ENT_RING."""
    ti = t_lo + tidx
    if ti < t_hi:
        base = I32(0)
        row = I32(0)
        kk = I32(0)
        ln = I32(0)
        for seg in cutlass.range(nseg):
            r = r_lo + seg
            p0 = ptx.lds32(sb + O_PRE + r * 4) + seg_cost
            p1 = ptx.lds32(sb + O_PRE + (r + 1) * 4)
            k_lo = ptx.sel_i32(I32(x_lo > p0), x_lo - p0, I32(0))
            k_hi = ptx.sel_i32(I32(x_hi < p1), x_hi - p0, p1 - p0)
            nt = k_hi - k_lo
            if (ti >= base) & (ti < base + nt):
                row = r
                kk = k_lo + ti - base
                ln = ptx.lds32(sb + O_LEN + r * 4)
            base = base + nt
        slot = sb + O_ENT + (ti % ENT_RING) * (4 * NPG)
        src = off_ptr + (I64(row) * off_rs + I64(NPG * kk)) * 4
        ptx.cp_async4(slot, src)
        for p in cutlass.range_constexpr(1, NPG):
            if kk * BLOCK_N + p * TPB < ln:
                ptx.cp_async4(slot + 4 * p, src + 4 * p)
            else:
                ptx.sts32(slot + 4 * p, I32(-1))


@cute.jit
def issue(sb: I32, tmap: I64, hrow: I32, ps_r: I32, ks_r: I32, ti: I32, stage: I32, n_cta: I32):
    """One thread: TMA copies into slot `stage` of K of CTA tile ti (if ti < n_cta) and V of tile ti - 1 (if ti >= 1),
    L2 evict-first. Each page's K / V lands as two [32 token][128 B] boxes (dims 0-127, 128-255), 128B-swizzled:
    16-byte chunk c of token t at c ^ (t % 8). The pool is a 2D tensor of 256-byte rows; page e, head h starts at row
    (e / ODIV) ps_r + hrow."""
    mb = sb + O_MB + 8 * stage
    dk = sb + O_K + stage * KST
    dv = sb + O_V + stage * VST
    hk = I32(ti < n_cta)
    hv = I32(ti >= 1)
    ek = ptx.lds128(sb + O_ENT + (ti % ENT_RING) * (4 * NPG))
    ev = ptx.lds128(sb + O_ENT + ((ti + ENT_RING - 1) % ENT_RING) * (4 * NPG))
    nb = I32(0)
    for p in cutlass.range_constexpr(NPG):
        nb = (
            nb
            + ptx.sel_i32(I32(ek[p] >= 0) & hk, I32(1), I32(0))
            + ptx.sel_i32(I32(ev[p] >= 0) & hv, I32(1), I32(0))
        )
    ptx.mbar_expect_tx(mb, nb * (TPB * 256))
    pol = ptx.policy_evict_first()
    for p in cutlass.range_constexpr(NPG):
        if (ek[p] >= 0) & (hk != 0):
            row = (ek[p] // ODIV) * ps_r + hrow
            for h in cutlass.range_constexpr(2):
                ptx.tma_load_2d(dk + p * 8192 + h * 4096, tmap, I32(128 * h), row, mb, pol)
        if (ev[p] >= 0) & (hv != 0):
            row = (ev[p] // ODIV) * ps_r + hrow + ks_r
            for h in cutlass.range_constexpr(2):
                ptx.tma_load_2d(dv + p * 8192 + h * 4096, tmap, I32(128 * h), row, mb, pol)


@cute.jit
def load_q(qkv_ptr: I64, qkv_ts: I64, row: I32, kvh: I32, tidx: I32, q_len: I32):
    """Thread (query n = tidx // 4, quarter = tidx % 4) loads dims 64 quarter .. +63 of its query (bf16); token slots
    past q_len load the last token."""
    n_q = tidx // 4
    tok = ptx.sel_i32(I32(n_q // 8 < q_len), n_q // 8, q_len - 1)
    q_src = (
        qkv_ptr
        + (I64(row * q_len + tok) * qkv_ts + I64((kvh * 8 + n_q % 8) * D + 64 * (tidx % 4))) * 2
    )
    return [ptx.ldg128(q_src + 16 * j) for j in range(8)]


@cute.jit
def store_q(sb: I32, qw, tidx: I32):
    """Q^T to smem (K-major no-swizzle core matrices, FP16). Logical k is permuted so a thread quad reads 4
    consecutive K bytes; dims p, p + 1 (p even) are logical k, k + 1, so each pair is one 32-bit store."""
    n_q = tidx // 4
    qr = tidx % 4
    q_dst = sb + O_Q + (qr // 2) * 16384 + (n_q // 8) * 128 + (n_q % 8) * 16 + (qr % 2) * 8192
    for j in cutlass.range_constexpr(8):
        for e in cutlass.range_constexpr(4):
            p = 8 * j + 2 * e  # dim within the 64-dim quarter; the half's dims 64 (qr % 2) + p
            k = 16 * ((p % 16) // 4) + 2 * ((p % 64) // 16) + 8 * ((p % 4) // 2)
            ptx.sts32(q_dst + (k // 8) * 1024 + (k % 8) * 2, ptx.bf16x2_to_f16x2(qw[j][e]))


@cute.jit
def store_o(obase: I64, o0, o1, tidx: I32):
    """Thread-natural o_part layout [16 c][NT tid][4]: thread (wg, w, g, q) chunk c = 2 jj + e holds query
    8 jj + 2 q + e, dims 4 (32 wg + 8 w + g) .. +3; a warp's 16-byte stores fill 512 contiguous bytes."""
    for jj in cutlass.range_constexpr(8):
        for e in cutlass.range_constexpr(2):
            ptx.stg4_f32(
                obase + I64(((2 * jj + e) * NT + tidx) * 16),
                o0[4 * jj + e],
                o0[4 * jj + 2 + e],
                o1[4 * jj + e],
                o1[4 * jj + 2 + e],
            )


@cute.jit
def epilogue(
    o0, o1, lsum, m, part: I32, opart_ptr: I64, stat_ptr: I64, wa: I32, g: I32, q: I32, tidx: I32
):
    """Segment epilogue, normalization left to the merge: stat[part] = (running max m, the NW warps' row sums of P)
    as [1 + NW][M] and the unnormalized output o_part[part] (unscaled by the KV scale). No barrier."""
    lr = []
    for c in cutlass.range_constexpr(16):
        v = lsum[c]
        v = v + ptx.shfl_bfly_f32(v, I32(4))
        v = v + ptx.shfl_bfly_f32(v, I32(8))
        v = v + ptx.shfl_bfly_f32(v, I32(16))
        lr.append(v)
    sbase = stat_ptr + I64(part) * ((1 + NW) * M * 4)
    if g == 0:
        for jj in cutlass.range_constexpr(8):
            col = 8 * jj + 2 * q
            ptx.stg2_f32(sbase + I64((1 + wa) * M + col) * 4, lr[2 * jj], lr[2 * jj + 1])
            if wa == 0:
                ptx.stg2_f32(sbase + I64(col) * 4, m[2 * jj], m[2 * jj + 1])
    store_o(opart_ptr + I64(part) * (M * D * 4), o0, o1, tidx)


def p_store(pbase, x, nms, lsum, qk_scale, kp, q):
    """P = exp2(x qk_scale + nms) (nms = -m, 0 while m = -inf) as P^T (FP16) to smem at logical k
    kp, kp + 1 (the thread's two tokens); returns l + row sums."""
    lsum_new = []
    for c in range(16):
        jj, e = c // 2, c % 2
        p_lo = ptx.ex2(ptx.ffma(x[4 * jj + e], qk_scale, nms[c]))
        p_hi = ptx.ex2(ptx.ffma(x[4 * jj + 2 + e], qk_scale, nms[c]))
        lsum_new.append(lsum[c] + (p_lo + p_hi))
        n = 8 * jj + 2 * q + e
        k = kp
        off = ((k // 8) * 8 + n // 8) * 128 + (n % 8) * 16 + (k % 8) * 2
        ptx.sts32(pbase + off, ptx.f32x2_to_f16x2(p_lo, p_hi))
    return lsum_new


def pv_words(s_v, vx0, vx1, ks):
    """V words of k-step ks: tokens 16 ks + 2 q + {0, 1, 8, 9}, the thread's 4 dims."""
    return [
        ptx.lds32(s_v + (ks // 2) * 8192 + (16 * (ks % 2) + off) * 128 + (vx1 if off % 2 else vx0))
        for off in (0, 1, 8, 9)
    ]


def pv_step(o0, o1, vw, p_dlo_b, ks):
    """One PV k-step (2 wgmma) as its own commit group; then wait until at most one group is pending."""
    av = []
    for mt in range(2):
        b = 2 * mt
        selb = b | ((4 + b) << 4) | ((b + 1) << 8) | ((5 + b) << 12)
        a0, a1 = ptx.e4m3x4_to_f16x2x2(ptx.prmt(vw[0], vw[1], I32(selb)))
        a2, a3 = ptx.e4m3x4_to_f16x2x2(ptx.prmt(vw[2], vw[3], I32(selb)))
        av += [a0, a1, a2, a3]
    av = ptx.fence_regs(av)
    ptx.wgmma_fence()
    desc = ptx.pack64(p_dlo_b + ks * 128, I32(128 >> 4))
    o0 = ptx.wgmma_m64n64k16_rs(o0, av[0:4], desc, I32(1))
    o1 = ptx.wgmma_m64n64k16_rs(o1, av[4:8], desc, I32(1))
    ptx.wgmma_commit()
    ptx.wgmma_wait1()
    return o0, o1


def p_store_pv(pbase, x, nms, lsum, qk_scale, kp, q, o0, o1, s_v, vx0, vx1, p_dlo_b):
    """p_store with the previous tile's PV k-steps interleaved (one per 2 columns); the last step is left in flight."""
    lsum_new = []
    o0 = ptx.fence_regs(o0)
    o1 = ptx.fence_regs(o1)
    vw = pv_words(s_v, vx0, vx1, 0)
    for c in range(16):
        jj, e = c // 2, c % 2
        p_lo = ptx.ex2(ptx.ffma(x[4 * jj + e], qk_scale, nms[c]))
        p_hi = ptx.ex2(ptx.ffma(x[4 * jj + 2 + e], qk_scale, nms[c]))
        lsum_new.append(lsum[c] + (p_lo + p_hi))
        n = 8 * jj + 2 * q + e
        k = kp
        off = ((k // 8) * 8 + n // 8) * 128 + (n % 8) * 16 + (k % 8) * 2
        ptx.sts32(pbase + off, ptx.f32x2_to_f16x2(p_lo, p_hi))
        if c % 2 == 1:
            ks = c // 2
            vw_cur = vw
            if ks < 7:
                vw = pv_words(s_v, vx0, vx1, ks + 1)
            o0, o1 = pv_step(o0, o1, vw_cur, p_dlo_b, ks)
    return lsum_new, o0, o1


def v_load(s_v, vx0, vx1):
    """V words of one tile (4 dims x 32 tokens per thread): k-step ks tokens 16 ks + 2 q + {0, 1, 8, 9}."""
    vraw = []
    for ks in range(8):
        for tt in range(4):
            off = (0, 1, 8, 9)[tt]
            vraw.append(
                ptx.lds32(
                    s_v + (ks // 2) * 8192 + (16 * (ks % 2) + off) * 128 + (vx1 if off % 2 else vx0)
                )
            )
    return vraw


def pv_issue(o0, o1, vraw, p_dlo_b):
    """O^T += V^T . P^T (thread dims 128 wg + 4 (8 w + g) + 2 mt + {0, 1}) as one commit group, left in flight."""
    o0 = ptx.fence_regs(o0)
    o1 = ptx.fence_regs(o1)
    for ks in range(8):
        vw = vraw[4 * ks : 4 * ks + 4]
        av = []
        for mt in range(2):
            b = 2 * mt
            selb = b | ((4 + b) << 4) | ((b + 1) << 8) | ((5 + b) << 12)
            a0, a1 = ptx.e4m3x4_to_f16x2x2(ptx.prmt(vw[0], vw[1], I32(selb)))
            a2, a3 = ptx.e4m3x4_to_f16x2x2(ptx.prmt(vw[2], vw[3], I32(selb)))
            av += [a0, a1, a2, a3]
        av = ptx.fence_regs(av)
        ptx.wgmma_fence()
        desc = ptx.pack64(p_dlo_b + ks * 128, I32(128 >> 4))
        o0 = ptx.wgmma_m64n64k16_rs(o0, av[0:4], desc, I32(1))
        o1 = ptx.wgmma_m64n64k16_rs(o1, av[4:8], desc, I32(1))
    ptx.wgmma_commit()
    return o0, o1


class _VerifySplit:
    """The split kernel; `pdl`: launched as a programmatic dependent of the KV append."""

    def __init__(self, pdl: bool):
        self.pdl = pdl

    @cute.jit
    def __call__(
        self,
        dummy: cute.Tensor,
        qkv_ptr: I64,
        qkv_ts: I64,
        pool_ptr: I64,
        pool_ps: I64,
        pool_ks: I64,
        pool_hs: I64,
        off_ptr: I64,
        off_rs: I64,
        lens_ptr: I64,
        opart_ptr: I64,
        lse_ptr: I64,
        kvs_ptr: I64,
        qk_scale_log2: F32,
        rows: I32,
        ctas: I32,
        q_len: I32,
        seg_cost: I32,
        stream,
    ):
        self.kernel(
            dummy.iterator.toint(),
            qkv_ptr,
            qkv_ts,
            pool_ptr,
            pool_ps,
            pool_ks,
            pool_hs,
            off_ptr,
            off_rs,
            lens_ptr,
            opart_ptr,
            lse_ptr,
            kvs_ptr,
            qk_scale_log2,
            rows,
            ctas,
            q_len,
            seg_cost,
        ).launch(
            grid=[ctas, NKV, 1],
            block=[NT, 1, 1],
            smem=SMEM,
            stream=stream,
            use_pdl=self.pdl,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        d0: I64,
        qkv_ptr: I64,
        qkv_ts: I64,
        pool_ptr: I64,
        pool_ps: I64,
        pool_ks: I64,
        pool_hs: I64,
        off_ptr: I64,
        off_rs: I64,
        lens_ptr: I64,
        opart_ptr: I64,
        lse_ptr: I64,
        kvs_ptr: I64,
        qk_scale_log2: F32,
        rows: I32,
        ctas: I32,
        q_len: I32,
        seg_cost: I32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        cta, kvh, _ = cute.arch.block_idx()
        wa = tidx // 32  # warp in the CTA
        wg = wa // 4
        w = wa % 4  # warp in the warpgroup
        lane = tidx % 32
        g = lane // 4
        q = lane % 4
        if cutlass.const_expr(self.pdl):
            ptx.griddep_launch()
            ptx.griddep_wait()
        smem = cutlass.utils.SmemAllocator()
        base_t = smem.allocate_tensor(
            cutlass.Int8, cute.make_layout((SMEM,), stride=(1,)), byte_alignment=1024
        )
        sb = I32(base_t.iterator.toint())
        s_x = sb + O_X

        # ---- cost prefix over the rows (block scans over NT-row chunks), this CTA's cost range, rows and tiles ----
        if tidx == 0:
            for st in cutlass.range_constexpr(STAGES):
                ptx.mbar_init(sb + O_MB + 8 * st, I32(1))
            ptx.fence_mbar_init()
            ptx.sts32(sb + O_HIT, I32(0))
            ptx.sts32(sb + O_HIT + 4, I32(-1))
        nchunks = (rows + NT - 1) // NT
        carry = I32(0)
        for ci in cutlass.range(nchunks):
            r = ci * NT + tidx
            ln = I32(0)
            cost = I32(0)
            if r < rows:
                ln = ptx.ldg_i32(lens_ptr + I64(r) * 4)
                cost = seg_cost + (ln + (BLOCK_N - 1)) // BLOCK_N
            incl, t = block_scan(cost, lane, wa, s_x)
            if r < rows:
                ptx.sts32(sb + O_LEN + r * 4, ln)
                ptx.sts32(sb + O_PRE + r * 4, carry + incl - cost)
            carry = carry + t
        total = carry
        if tidx == 0:
            ptx.sts32(sb + O_PRE + rows * 4, total)
        x_lo = cta * total // ctas
        x_hi = (cta + 1) * total // ctas
        ptx.bar_sync(I32(1), I32(NT))
        n_cta = I32(0)
        for ci in cutlass.range(nchunks):
            r = ci * NT + tidx
            nt_r = I32(0)
            if r < rows:
                p0 = ptx.lds32(sb + O_PRE + r * 4) + seg_cost
                p1 = ptx.lds32(sb + O_PRE + (r + 1) * 4)
                lo = ptx.sel_i32(I32(p0 > x_lo), p0, x_lo)
                hi = ptx.sel_i32(I32(p1 < x_hi), p1, x_hi)
                if lo < hi:
                    nt_r = hi - lo
                    prev_in = (r > 0) & (ptx.lds32(sb + O_PRE + r * 4) > x_lo)
                    next_in = (r + 1 < rows) & (p1 + seg_cost < x_hi)
                    if I32(prev_in) == 0:
                        ptx.sts32(sb + O_HIT, r)
                    if I32(next_in) == 0:
                        ptx.sts32(sb + O_HIT + 4, r)
            _, t = block_scan(nt_r, lane, wa, s_x)
            n_cta = n_cta + t
        if n_cta > 0:
            r_lo = ptx.lds32(sb + O_HIT)
            r_hi = ptx.lds32(sb + O_HIT + 4)
            kv_scale = ptx.ldg_f32(kvs_ptr)
            qk_scale = qk_scale_log2 * kv_scale
            inv_qk_scale = F32(1.0) / qk_scale
            tmap = pool_ptr  # tensor map of the pool (2D, 256-byte rows)
            ps_r = I32(pool_ps >> 8)
            ks_r = I32(pool_ks >> 8)
            hrow = kvh * I32(pool_hs >> 8)
            qw = load_q(qkv_ptr, qkv_ts, r_lo, kvh, tidx, q_len)
            nseg = r_hi - r_lo + 1
            fill_entries(
                sb,
                off_ptr,
                off_rs,
                x_lo,
                x_hi,
                seg_cost,
                r_lo,
                nseg,
                I32(0),
                ptx.sel_i32(I32(n_cta < ENT_RING), n_cta, I32(ENT_RING)),
                tidx,
            )
            ptx.cp_async_wait_all()
            ptx.bar_sync(I32(1), I32(NT))
            if tidx == 0:
                issue(sb, tmap, hrow, ps_r, ks_r, I32(0), I32(0), n_cta)
                issue(sb, tmap, hrow, ps_r, ks_r, I32(1), I32(1), n_cta)
            for z in cutlass.range_constexpr(VST // (16 * NT)):
                ptx.sts_zero128(sb + O_V + (z * NT + tidx) * 16)
            for z in cutlass.range_constexpr(PB // (16 * NT)):
                ptx.sts_zero128(sb + O_P + PB + (z * NT + tidx) * 16)
            store_q(sb, qw, tidx)
            ptx.fence_proxy_async()
            ptx.bar_sync(I32(1), I32(NT))

            zf = F32(0.0)
            ninf = F32(NEG_INF)
            # wgmma descriptors (no swizzle, LBO 1024, SBO 128) by their 32-bit halves; k-steps 2048 B apart add 128
            q_dlo = ((sb + O_Q) >> 4) | ((1024 >> 4) << 16)
            p_dlo = ((sb + O_P) >> 4) | ((1024 >> 4) << 16)
            # S^T rows g, g + 8 of this thread are tokens tok0, tok0 + 1 (P^T k = token), tau(g) = 0 4 2 6 8 12 10 14,
            # so the 8 lanes of each K LDS.128 phase hit 8 distinct swizzled chunks
            tau = 2 * ((g & 4) | ((g & 1) << 1) | ((g >> 1) & 1))
            tok0 = 64 * wg + 16 * w + tau
            kp = tok0
            k_off = (tok0 // 32) * 8192 + (
                tok0 % 32
            ) * 128  # token tok0's row within a stage (box h = 0)
            kx = tau % 8  # swizzle key of tok0 (tok0 + 1: kx + 1)
            # V: this thread's dims 128 wg + 4 (8 w + g) .. +3 = half wg, chunk vc, word g % 4; tokens of k-step ks are
            # 16 ks + 2 q + {0, 1, 8, 9} (P^T k = token)
            vc = 2 * w + g // 4
            v_off = wg * 4096 + 2 * q * 128 + (g % 4) * 4
            vx0 = (vc ^ (2 * q)) * 16
            vx1 = (vc ^ (2 * q + 1)) * 16
            tile = I32(0)  # CTA tile counter (pipeline stage and phase)
            for seg in cutlass.range(nseg):
                row = r_lo + seg
                p0 = ptx.lds32(sb + O_PRE + row * 4) + seg_cost
                p1 = ptx.lds32(sb + O_PRE + (row + 1) * 4)
                kv_len = ptx.lds32(sb + O_LEN + row * 4)
                k_lo = ptx.sel_i32(I32(x_lo > p0), x_lo - p0, I32(0))
                k_hi = ptx.sel_i32(I32(x_hi < p1), x_hi - p0, p1 - p0)
                start = k_lo * BLOCK_N
                end = k_hi * BLOCK_N
                end = ptx.sel_i32(I32(end < kv_len), end, kv_len)
                qpos_base = kv_len - q_len
                nt = k_hi - k_lo
                pf_j = ptx.sel_i32(I32(nt > Q_PREFETCH_AHEAD), nt - Q_PREFETCH_AHEAD, I32(0))
                o0 = [zf] * 32
                o1 = [zf] * 32
                lsum = [zf] * 16
                # per column: nms = -m (0 while m = -inf) and the rescale threshold on raw scores
                # thr = (m + RESCALE_THRESHOLD) / qk_scale (-inf: any score triggers); m itself is rebuilt from them
                nms = [zf] * 16
                thr = [ninf] * 16
                for j in cutlass.range(nt):
                    if (tidx == 0) & (j == pf_j) & (seg + 1 < nseg):
                        q_next = qkv_ptr + (I64((row + 1) * q_len) * qkv_ts + I64(kvh * 8 * D)) * 2
                        for tq in cutlass.range_constexpr(Q_LEN):
                            if tq < q_len:
                                ptx.prefetch_l2(q_next + I64(tq) * qkv_ts * 2, I32(8 * D * 2))
                    if (tile % ENT_REFILL == 0) & (tile > 0) & (tile + ENT_REFILL < n_cta):
                        t_hi = tile + 2 * ENT_REFILL
                        fill_entries(
                            sb,
                            off_ptr,
                            off_rs,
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
                    s_k = sb + O_K + stage * KST + k_off
                    s_v = sb + O_V + stage * VST + v_off

                    s = [zf] * 32
                    wn0 = ptx.lds128(s_k + (q ^ kx) * 16)
                    wn1 = ptx.lds128(s_k + 128 + (q ^ (kx + 1)) * 16)
                    for i in cutlass.range_constexpr(4):
                        w0 = wn0
                        w1 = wn1
                        if cutlass.const_expr(i < 3):
                            wn0 = ptx.lds128(
                                s_k + ((i + 1) // 2) * 4096 + ((4 * ((i + 1) % 2) + q) ^ kx) * 16
                            )
                            wn1 = ptx.lds128(
                                s_k
                                + 128
                                + ((i + 1) // 2) * 4096
                                + ((4 * ((i + 1) % 2) + q) ^ (kx + 1)) * 16
                            )
                        if i >= 1:
                            ptx.wgmma_wait1()
                        av = []
                        for jj in cutlass.range_constexpr(4):
                            a0, a2 = ptx.e4m3x4_to_f16x2x2(w0[jj])
                            a1, a3 = ptx.e4m3x4_to_f16x2x2(w1[jj])
                            av += [a0, a1, a2, a3]
                        av = ptx.fence_regs(av)
                        if i == 0:
                            s = ptx.fence_regs(s)
                        ptx.wgmma_fence()
                        for jj in cutlass.range_constexpr(4):
                            s = ptx.wgmma_m64n64k16_rs(
                                s,
                                av[4 * jj : 4 * jj + 4],
                                ptx.pack64(q_dlo + (4 * i + jj) * 128, I32(128 >> 4)),
                                I32(0 if (i == 0 and jj == 0) else 1),
                            )
                        ptx.wgmma_commit()
                    ptx.wgmma_wait0()
                    s = ptx.fence_regs(s)

                    masked = (t0 + BLOCK_N > end) | (t0 + BLOCK_N - 1 > qpos_base)
                    x = s
                    if masked:
                        x = [
                            ptx.sel_f32(
                                I32(
                                    (t0 + tok0 + (i % 4) // 2 < end)
                                    & (
                                        t0 + tok0 + (i % 4) // 2
                                        <= qpos_base + (8 * (i // 4) + 2 * q + i % 2) // 8
                                    )
                                ),
                                x[i],
                                ninf,
                            )
                            for i in range(32)
                        ]
                    flag = I32(0)
                    for c in cutlass.range_constexpr(16):
                        jj, e = c // 2, c % 2
                        hi = cute.arch.fmax(x[4 * jj + e], x[4 * jj + 2 + e])
                        flag = flag | ptx.sel_i32(I32(hi > thr[c]), I32(1), I32(0))
                    # P with the current running max; the P barrier also ORs the rescale flags, and a flagged
                    # tile (rare) redoes P after the shared max is raised
                    lsum_prev = lsum
                    pbase = sb + O_P + (tile % 2) * PB
                    lsum, o0, o1 = p_store_pv(
                        pbase,
                        x,
                        nms,
                        lsum,
                        qk_scale,
                        kp,
                        q,
                        o0,
                        o1,
                        s_v,
                        vx0,
                        vx1,
                        p_dlo + ((tile + 1) % 2) * (PB >> 4),
                    )
                    ptx.fence_proxy_async()
                    anyf = ptx.bar_red_or(I32(2), I32(NT), flag)
                    # every warp has read this stage's K and V: refill it with tile + 2
                    if (tidx == 0) & (tile + 2 <= n_cta):
                        issue(sb, tmap, hrow, ps_r, ks_r, tile + 2, stage, n_cta)
                    if anyf != 0:
                        ptx.wgmma_wait0()
                        o0 = ptx.fence_regs(o0)
                        o1 = ptx.fence_regs(o1)
                        cm = []
                        for c in cutlass.range_constexpr(16):
                            jj, e = c // 2, c % 2
                            v = cute.arch.fmax(x[4 * jj + e], x[4 * jj + 2 + e]) * qk_scale
                            v = cute.arch.fmax(v, ptx.shfl_bfly_f32(v, I32(4)))
                            v = cute.arch.fmax(v, ptx.shfl_bfly_f32(v, I32(8)))
                            v = cute.arch.fmax(v, ptx.shfl_bfly_f32(v, I32(16)))
                            cm.append(v)
                        if g == 0:
                            for c in cutlass.range_constexpr(16):
                                ptx.sts_f32(
                                    s_x + (wa * 64 + 8 * (c // 2) + 2 * q + c % 2) * 4, cm[c]
                                )
                        ptx.bar_sync(I32(1), I32(NT))
                        alpha = []
                        nms_new = []
                        thr_new = []
                        for c in cutlass.range_constexpr(16):
                            col = 8 * (c // 2) + 2 * q + c % 2
                            m_old = ptx.sel_f32(I32(thr[c] == ninf), ninf, -nms[c])
                            mx = m_old
                            for ww in cutlass.range_constexpr(NW):
                                mx = cute.arch.fmax(mx, ptx.lds_f32(s_x + (ww * 64 + col) * 4))
                            msafe_new = ptx.sel_f32(I32(mx == ninf), zf, mx)
                            al = ptx.sel_f32(
                                I32(m_old == ninf), F32(1.0), ptx.ex2(m_old - msafe_new)
                            )
                            alpha.append(al)
                            nms_new.append(-msafe_new)
                            thr_new.append(
                                ptx.sel_f32(
                                    I32(mx == ninf), ninf, (mx + RESCALE_THRESHOLD) * inv_qk_scale
                                )
                            )
                        nms = nms_new
                        thr = thr_new
                        o0 = [o0[i] * alpha[2 * (i // 4) + i % 2] for i in range(32)]
                        o1 = [o1[i] * alpha[2 * (i // 4) + i % 2] for i in range(32)]
                        lsum = p_store(
                            pbase,
                            x,
                            nms,
                            [lsum_prev[c] * alpha[c] for c in range(16)],
                            qk_scale,
                            kp,
                            q,
                        )
                        ptx.fence_proxy_async()
                        ptx.bar_sync(I32(1), I32(NT))

                    ptx.wgmma_wait0()
                    o0 = ptx.fence_regs(o0)
                    o1 = ptx.fence_regs(o1)
                    tile = tile + 1
                # drain: PV of the segment's last tile (its V is in slot tile % 2, beside K of the next tile)
                stage = tile % STAGES
                ptx.mbar_wait(sb + O_MB + 8 * stage, (tile // STAGES) % 2)
                vraw = v_load(sb + O_V + stage * VST + v_off, vx0, vx1)
                t0 = start + (nt - 1) * BLOCK_N
                if t0 + BLOCK_N > end:
                    vcnt = end - t0
                    vraw = [
                        ptx.sel_i32(
                            I32(16 * (i // 4) + 2 * q + (0, 1, 8, 9)[i % 4] < vcnt), vraw[i], I32(0)
                        )
                        for i in range(32)
                    ]
                o0, o1 = pv_issue(o0, o1, vraw, p_dlo + ((tile + 1) % 2) * (PB >> 4))
                ptx.wgmma_wait0()
                if seg + 1 < nseg:
                    # the next segment's first tile runs PV on this P buffer and V slot: zero them
                    ptx.bar_sync(I32(1), I32(NT))
                    for z in cutlass.range_constexpr(VST // (16 * NT)):
                        ptx.sts_zero128(sb + O_V + stage * VST + (z * NT + tidx) * 16)
                    for z in cutlass.range_constexpr(PB // (16 * NT)):
                        ptx.sts_zero128(sb + O_P + ((tile + 1) % 2) * PB + (z * NT + tidx) * 16)
                o0 = ptx.fence_regs(o0)
                o1 = ptx.fence_regs(o1)
                m = [ptx.sel_f32(I32(thr[c] == ninf), ninf, -nms[c]) for c in range(16)]
                part = kvh * (ctas + rows) + cta + row
                if seg + 1 < nseg:
                    qn = load_q(qkv_ptr, qkv_ts, row + 1, kvh, tidx, q_len)
                    epilogue(o0, o1, lsum, m, part, opart_ptr, lse_ptr, wa, g, q, tidx)
                    store_q(sb, qn, tidx)
                    ptx.fence_proxy_async()
                    ptx.bar_sync(I32(1), I32(NT))
                else:
                    epilogue(o0, o1, lsum, m, part, opart_ptr, lse_ptr, wa, g, q, tidx)


# -- merge -------------------------------------------------------------------------------------------------------------

MERGE_BLOCK_D = 64
MERGE_BLOCK_M = 16
MERGE_NC = 4  # partials loaded per merge step
MERGE_NUM_WARPS = 2
MAX_ROWS_POW2 = 64
"""Requests the merge's in-kernel prefix sum covers without recompiling (a larger batch compiles once per power of
two)."""


@triton.jit
def _merge_kernel(
    o_part_ptr,
    stat_ptr,
    out_ptr,
    out_tok_stride,
    kv_lens_ptr,
    kv_scale_ptr,
    rows,
    ctas,
    seg_cost,
    q_len,
    Q_LEN: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NC: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROWS_POW2: tl.constexpr,
    NL: tl.constexpr,
    NTH: tl.constexpr,
    PDL: tl.constexpr,
):
    """Join request `row`'s partials for KV head `kvh`, BLOCK_M query rows x BLOCK_D dims a program. A partial's
    output is thread-natural ([16 c][NTH thread][4]: query m, 4-dim group d4 at chunk c NTH + 4 d4 + (m % 8) // 2,
    c = 2 (m // 8) + m % 2), its statistics [1 + NL][M] (running max, then NL warps' row sums)."""
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        gdc_wait_with_memory_clobber()
    kvh = tl.program_id(0)
    row = tl.program_id(1)
    M: tl.constexpr = Q_LEN * GROUP
    ND: tl.constexpr = HEAD_DIM // BLOCK_D
    D4: tl.constexpr = BLOCK_D // 4
    m_idx = (tl.program_id(2) // ND) * BLOCK_M + tl.arange(0, BLOCK_M)
    d4 = (tl.program_id(2) % ND) * D4 + tl.arange(0, D4)
    i4 = tl.arange(0, 4)
    # the CTAs whose cost range overlaps this request's tiles, as the split kernel cuts them
    r = tl.arange(0, ROWS_POW2)
    cost = tl.where(
        r < rows, seg_cost + tl.cdiv(tl.load(kv_lens_ptr + r, mask=r < rows, other=0), BLOCK_N), 0
    )
    total = tl.sum(cost)
    p_row = tl.sum(tl.where(r < row, cost, 0))
    p_next = p_row + tl.sum(tl.where(r == row, cost, 0))
    c_first = ((p_row + seg_cost + 1) * ctas + total - 1) // total - 1
    c_last = (p_next * ctas + total - 1) // total - 1
    base = kvh * (ctas + rows) + row
    cq = 2 * (m_idx // 8) + m_idx % 2
    tq = (m_idx % 8) // 2
    chunk = cq[:, None] * NTH + tq[:, None] + (4 * d4)[None, :]
    inner = chunk[:, :, None] * 4 + i4[None, None, :]
    ci = tl.arange(0, NC)
    li = tl.arange(0, NL)
    mx = tl.full([BLOCK_M], float("-inf"), tl.float32)
    acc = tl.zeros([BLOCK_M, D4, 4], tl.float32)
    wsum = tl.zeros([BLOCK_M], tl.float32)
    for c0 in range(c_first, c_last + 1, NC):
        c = c0 + ci
        ok = (c <= c_last) & (c * total // ctas < (c + 1) * total // ctas)
        part = (base + c).to(tl.int64)
        sp = stat_ptr + part[:, None] * (1 + NL) * M + m_idx[None, :]
        mc = tl.load(sp, mask=ok[:, None], other=float("-inf"))
        lc = tl.sum(
            tl.load(
                sp[:, None, :] + (1 + li)[None, :, None] * M, mask=ok[:, None, None], other=0.0
            ),
            1,
        )
        oc = tl.load(
            o_part_ptr + part[:, None, None, None] * (M * HEAD_DIM) + inner[None, :, :, :],
            mask=ok[:, None, None, None],
            other=0.0,
        )
        mn = tl.maximum(mx, tl.max(mc, 0))
        ms = tl.where(mn == float("-inf"), 0.0, mn)
        alpha = tl.exp2(mx - ms)
        wc = tl.exp2(mc - ms[None, :])
        acc = acc * alpha[:, None, None] + tl.sum(wc[:, :, None, None] * oc, 0)
        wsum = wsum * alpha + tl.sum(wc * lc, 0)
        mx = mn
    tok = m_idx // GROUP
    out_row = (row * q_len + tok).to(tl.int64) * out_tok_stride + (
        kvh * GROUP + m_idx % GROUP
    ) * HEAD_DIM
    scale = tl.load(kv_scale_ptr) / tl.where(wsum == 0.0, 1.0, wsum)
    tl.store(
        out_ptr + out_row[:, None, None] + (d4 * 4)[None, :, None] + i4[None, None, :],
        (acc * scale[:, None, None]).to(out_ptr.dtype.element_ty),
        mask=(tok < q_len)[:, None, None],
    )


# -- host --------------------------------------------------------------------------------------------------------------

_COMPILED: dict = {}
_TENSOR_MAPS: dict = {}
_DUMMY: dict = {}


@functools.lru_cache(maxsize=8)
def ctas_per_kv_head(device_index: int) -> int:
    """Split CTAs per KV head: one CTA per SM."""
    return torch.cuda.get_device_properties(device_index).multi_processor_count // NKV


def num_parts(rows: int, device: torch.device) -> int:
    """Partial states a batch of `rows` requests writes (an upper bound: a request gets one per CTA it spans)."""
    return NKV * (ctas_per_kv_head(device.index or 0) + rows)


def supported(
    pool: torch.Tensor, q_len: int, num_heads: int, num_kv_heads: int, offset_div: int, rows: int
) -> bool:
    """Whether the kernels take this step: SM90, the compiled geometry, an FP8 HND pool whose token rows are 256
    contiguous bytes at 256-byte aligned page / K-V / head strides, and at most `NR` requests."""
    if not pool.is_cuda or torch.cuda.get_device_capability(pool.device) != (9, 0):
        return False
    return (
        pool.dtype == torch.float8_e4m3fn
        and pool.dim() == 5
        and tuple(pool.shape[1:]) == (2, NKV, TPB, D)
        and pool.stride(4) == 1
        and pool.stride(3) == D
        and all(pool.stride(i) % 256 == 0 for i in range(3))
        and pool.data_ptr() % 16 == 0
        and 1 <= q_len <= Q_LEN
        and (num_heads, num_kv_heads, offset_div) == (NQ, NKV, ODIV)
        and 0 < rows <= NR
    )


def allocate_workspace(parts: int, device) -> tuple:
    """Partial outputs and statistics ``(o_part [parts, M, D], stat [parts, 1 + NW, M])`` (FP32) for
    ``parts >= num_parts(rows, device)``."""
    with torch.inference_mode(False):
        return (
            torch.empty((parts, M, D), dtype=torch.float32, device=device),
            torch.empty((parts, 1 + NW, M), dtype=torch.float32, device=device),
        )


def pool_tensor_map(pool: torch.Tensor) -> torch.Tensor:
    """The pool's TMA descriptor (a 128-byte device tensor, built once per pool view): the memory from the pool's
    first byte to its last as a 2D UINT8 tensor of 256-byte rows, [32 row][128 B] boxes, 128B swizzle."""
    key = (pool.data_ptr(), tuple(pool.shape), tuple(pool.stride()))
    t = _TENSOR_MAPS.get(key)
    if t is not None:
        return t
    assert not torch.cuda.is_current_stream_capturing(), (
        "GQA verify tensor map built during capture"
    )
    last = sum((n - 1) * s for n, s in zip(pool.shape[:4], pool.stride()[:4]))
    nrows = last // D + 1
    err, tmap = cuda.cuTensorMapEncodeTiled(
        cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, pool.data_ptr(),
        [cuda.cuuint64_t(D), cuda.cuuint64_t(nrows)], [cuda.cuuint64_t(D)],
        [cuda.cuuint32_t(128), cuda.cuuint32_t(TPB)], [cuda.cuuint32_t(1), cuda.cuuint32_t(1)],
        cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
        cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    )  # fmt: skip
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuTensorMapEncodeTiled failed: {err}")
    raw = b"".join(int(w).to_bytes(8, "little") for w in tmap.opaque)
    t = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(pool.device)
    _TENSOR_MAPS[key] = t
    return t


def _compiled(pdl: bool):
    fn = _COMPILED.get(pdl)
    if fn is None:
        dummy = torch.zeros(4, dtype=torch.int32, device="cuda")
        fn = cute.compile(
            _VerifySplit(pdl), from_dlpack(dummy, assumed_align=4).mark_layout_dynamic(leading_dim=0),
            *([I64(0)] * 12), F32(1.0), I32(1), I32(1), I32(1), I32(1),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True), options="--opt-level 2 --enable-tvm-ffi",
        )  # fmt: skip
        _COMPILED[pdl] = fn
    return fn


def split_merge(
    qkv: torch.Tensor,
    out: torch.Tensor,
    pool: torch.Tensor,
    block_offsets: torch.Tensor,
    kv_lens: torch.Tensor,
    kv_scale_quant_orig: torch.Tensor,
    sm_scale: float,
    workspace: tuple,
    pdl: bool,
) -> None:
    """Attend every request's cache (the step's K / V already appended) and write ``out``.

    Args:
        qkv: [rows * q_len, (16 + 2 * 2) * 256] BF16 packed Q, K, V (QK-norm and rotary embedding applied),
            1 <= q_len <= 8.
        out: [rows * q_len, 16 * 256] BF16 output.
        pool: [pages, 2, 2, 32, 256] FP8 layer pool (HND); `supported` must accept it.
        block_offsets: [rows, max_blocks] int32 block-offset entries of the requests' K pages (page = entry // 2).
        kv_lens: [rows] int32 device KV lengths including the step's q_len tokens.
        kv_scale_quant_orig: [1] float32 device scale a pool entry is multiplied by to recover K / V.
        workspace: ``allocate_workspace(parts, ...)`` with ``parts >= num_parts(rows, ...)``.
        pdl: launch both kernels as programmatic dependents of the previous kernel.
    """
    q_len = qkv.shape[0] // kv_lens.shape[0]
    rows = kv_lens.shape[0]
    device_index = qkv.device.index or 0
    ctas = ctas_per_kv_head(device_index)
    o_part, stat = workspace
    assert o_part.shape[0] >= NKV * (ctas + rows) and stat.shape[0] >= NKV * (ctas + rows)
    dummy = _DUMMY.get(device_index)
    if dummy is None:
        dummy = _DUMMY[device_index] = torch.zeros(4, dtype=torch.int32, device=qkv.device)
    _compiled(pdl)(
        dummy, qkv.data_ptr(), qkv.stride(0), pool_tensor_map(pool).data_ptr(), pool.stride(0), pool.stride(1),
        pool.stride(2), block_offsets.data_ptr(), block_offsets.stride(0), kv_lens.data_ptr(), o_part.data_ptr(),
        stat.data_ptr(), kv_scale_quant_orig.data_ptr(), sm_scale * LOG2E, rows, ctas, q_len, SEG_COST,
    )  # fmt: skip
    m_blocks = triton.cdiv(q_len * (NQ // NKV), MERGE_BLOCK_M)  # only blocks holding real tokens
    _merge_kernel[(NKV, rows, (D // MERGE_BLOCK_D) * m_blocks)](
        o_part, stat, out, out.stride(0), kv_lens, kv_scale_quant_orig, rows, ctas, SEG_COST, q_len, Q_LEN=Q_LEN,
        GROUP=NQ // NKV, HEAD_DIM=D, BLOCK_D=MERGE_BLOCK_D, NC=MERGE_NC, BLOCK_M=MERGE_BLOCK_M, BLOCK_N=BLOCK_N,
        ROWS_POW2=max(MAX_ROWS_POW2, triton.next_power_of_2(rows)), NL=NW, NTH=NT, PDL=pdl,
        num_warps=MERGE_NUM_WARPS, **({"launch_pdl": True} if pdl else {}),
    )  # fmt: skip
