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
"""DFlash drafter block attention over an FP8 context cache on SM12x (CuTe DSL): FP8 e4m3 mma.sync m16n8k32 with
FP32 accumulation, split by equal page ranges, merged by a second kernel.

Same arguments and arena as :mod:`dflash_fp8_attention`'s ``attend``: each request's 8 block queries x 32 heads
attend its FP8 e4m3 pages ``[pages, 2, 8, 32, 128]`` (page = table entry), non-causally, over the keys
``[lo + j, kv_len)`` for block query j, with ``lo = kv_len - 8 - W + 1`` under a sliding window ``W > 0`` (else
``lo + j`` is 0). ``kv_len`` counts the block, which :func:`dflash_fp8_attention.append_fp8` stored first.

Work split: the (request, KV head, visible page) list, flattened request-major, is cut into ``G`` equal contiguous
ranges, ``G = min(grid, pages / MIN_PAGES)``, one per single-warp CTA (3 per SM). The warp owns all 32 query rows of
a (request, KV head) segment (8 tokens x 4 heads, two m-tiles), so each page is read once and every B fragment feeds
both m-tiles. Where a CTA's range covers a whole segment it writes the output, else a normalized partial (o / l in
BF16, running max m and row sum l) to slot ``segment + CTA``, which ``_Merge`` combines. Lengths and pages are read
on the device: a step can be captured in a CUDA graph.

Per page and KV head, TMA brings K and V as one [32 token][128 B] box each (128B swizzle: 16-byte chunk c of token
row k at c ^ (k % 8)) into a 3-stage ring. QK: lane (g, t) reads chunks 2t and 2t + 1 of K row nt * 8 + g; k-step ks
covers d = 32t + 8ks + (0..3 | 4..7), the map of its Q A-fragments. PV: the k index 4t + i of a P A-fragment is key
8 (i / 2) + 2t + (i % 2) (+16 for the second register), so P A-fragments are pairs of S C-fragments; V B-fragments
(4 consecutive keys per register) are a 4 x 4 byte transpose of four key rows. n-tile jj column n is d = 16n + jj.

Numerics: Q is quantized to e4m3 per row (row amax / 448; the row scale folds into the softmax scale). P is e4m3
``exp2(s - m + 8)`` with m the running max, raised whenever a block max exceeds it by more than 0.5, so P <= 2^8.5 <
448 and probabilities down to ~2^-17 of the max stay normal.
"""

from __future__ import annotations

import functools

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack

from tensorrt_llm._torch.cute_dsl_kernels.sm120 import ptx

from .dflash_fp8_attention import pool_tensor_map

I32, I64, F32 = cutlass.Int32, cutlass.Int64, cutlass.Float32
LOG2E = 1.4426950408889634

NQH, NKV, D, BLK, TPB = 32, 8, 128, 8, 32
GRP = NQH // NKV
ROWS = BLK * GRP  # query rows of a (request, KV head) segment
HP = TPB * D  # one K or V head page (bytes)
STAGES = 3
STAGE_BYTES = 2 * HP
O_MB = STAGES * STAGE_BYTES
SMEM = O_MB + 8 * STAGES
CTAS_PER_SM = 3
MIN_PAGES = 4
RESCALE = 0.5
P_OFF = 8.0
NEG_INF = float("-inf")
MAX_ROWS = 128


@cute.jit
def _key_lo(n: I32, window: I32):
    """The first key block query 0 sees (query j sees from key_lo + j when the window is open)."""
    lo = n - (BLK - 1) - window
    lo = ptx.sel_i32(I32(lo < 0), I32(0), lo)
    return ptx.sel_i32(I32(window > 0), lo, I32(0))


@cute.jit
def _span(n: I32, window: I32):
    """(first page, visible pages) of a request of length n."""
    p0 = _key_lo(n, window) // TPB
    return p0, (n + (TPB - 1)) // TPB - p0


@cute.jit
def _used_ctas(total: I32, grid: I32):
    g = total // MIN_PAGES
    g = ptx.sel_i32(I32(g < 1), I32(1), g)
    return ptx.sel_i32(I32(g < grid), g, grid)


@cute.jit
def _scan(lens_ptr: I64, rows: I32, window: I32, x: I32, row_q: I32, lane: I32):
    """Warp-uniform: total flattened length T, the request holding flattened index x and its segment base, and the
    flattened start of request row_q."""
    run = I32(0)
    row_x = I32(0)
    base_x = I32(0)
    pre_q = I32(0)
    for r0 in cutlass.range(0, rows, 32):
        r = r0 + lane
        v = I32(0)
        if r < rows:
            _, np_ = _span(ptx.ldg_i32(lens_ptr + I64(r) * 4), window)
            v = NKV * np_
        inc = v
        for i in cutlass.range_constexpr(5):
            u = ptx.shfl_up_i32(inc, I32(1 << i))
            inc = inc + ptx.sel_i32(I32(lane >= (1 << i)), u, I32(0))
        excl = run + inc - v
        hit = I32(r < rows) & I32(excl <= x) & I32(x < excl + v)
        hr = ptx.sel_i32(hit, r, I32(0))
        hb = ptx.sel_i32(hit, excl, I32(0))
        hq = ptx.sel_i32(I32(r < row_q), v, I32(0))
        for i in cutlass.range_constexpr(5):
            hr = hr + ptx.shfl_bfly_i32(hr, I32(1 << i))
            hb = hb + ptx.shfl_bfly_i32(hb, I32(1 << i))
            hq = hq + ptx.shfl_bfly_i32(hq, I32(1 << i))
        row_x = row_x + hr
        base_x = base_x + hb
        pre_q = pre_q + hq
        run = run + ptx.shfl_idx_i32(inc, I32(31))
    return run, row_x, base_x, pre_q


@cute.jit
def _issue(
    sb: I32, tmap: I64, ps_r: I32, ks_r: I32, hs_r: I32, page: I32, h: I32, stage: I32, pol: I64
):
    """One thread: TMA of page `page`, KV head h (K and V boxes) into `stage`."""
    mb = sb + O_MB + 8 * stage
    dst = sb + stage * STAGE_BYTES
    rk = page * ps_r + h * hs_r
    ptx.mbar_expect_tx(mb, I32(STAGE_BYTES))
    ptx.tma_load_2d(dst, tmap, I32(0), rk, mb, pol)
    ptx.tma_load_2d(dst + HP, tmap, I32(0), rk + ks_r, mb, pol)


@cute.jit
def _advance(pr: I32, ph: I32, ppg: I32, pP: I32, pp0: I32, lens_ptr: I64, rows: I32, window: I32):
    """The producer cursor (request, head, page, visible pages, first page) after one page."""
    ppg = ppg + 1
    if ppg == pP:
        ppg = I32(0)
        ph = ph + 1
        if ph == NKV:
            ph = I32(0)
            pr = pr + 1
            if pr < rows:
                pp0, pP = _span(ptx.ldg_i32(lens_ptr + I64(pr) * 4), window)
    return pr, ph, ppg, pP, pp0


class _Attend:
    """The split kernel; `pdl`: launched as a programmatic dependent of the KV append."""

    def __init__(self, pdl: bool):
        self.pdl = pdl

    @cute.jit
    def __call__(
        self,
        dummy: cute.Tensor,
        q_ptr: I64,
        q_s0: I64,
        q_s1: I64,
        q_s2: I64,
        tmap: I64,
        ps_r: I32,
        ks_r: I32,
        hs_r: I32,
        tab_ptr: I64,
        tab_rs: I64,
        lens_ptr: I64,
        out_ptr: I64,
        o_s0: I64,
        o_s1: I64,
        o_s2: I64,
        po_ptr: I64,
        ml_ptr: I64,
        kvs_ptr: I64,
        sm_scale_log2: F32,
        rows: I32,
        window: I32,
        grid: I32,
        stream,
    ):
        self.kernel(
            dummy.iterator.toint(), q_ptr, q_s0, q_s1, q_s2, tmap, ps_r, ks_r, hs_r, tab_ptr, tab_rs, lens_ptr,
            out_ptr, o_s0, o_s1, o_s2, po_ptr, ml_ptr, kvs_ptr, sm_scale_log2, rows, window, grid,
        ).launch(
            grid=[grid, 1, 1], block=[32, 1, 1], smem=SMEM, stream=stream, use_pdl=self.pdl,
            min_blocks_per_mp=CTAS_PER_SM,
        )  # fmt: skip

    @cute.kernel
    def kernel(
        self,
        d0: I64,
        q_ptr: I64,
        q_s0: I64,
        q_s1: I64,
        q_s2: I64,
        tmap: I64,
        ps_r: I32,
        ks_r: I32,
        hs_r: I32,
        tab_ptr: I64,
        tab_rs: I64,
        lens_ptr: I64,
        out_ptr: I64,
        o_s0: I64,
        o_s1: I64,
        o_s2: I64,
        po_ptr: I64,
        ml_ptr: I64,
        kvs_ptr: I64,
        sm_scale_log2: F32,
        rows: I32,
        window: I32,
        grid: I32,
    ):
        lane, _, _ = cute.arch.thread_idx()
        c, _, _ = cute.arch.block_idx()
        g = lane // 4
        t = lane % 4
        smem = cutlass.utils.SmemAllocator()
        base_t = smem.allocate_tensor(
            cutlass.Int8, cute.make_layout((SMEM,), stride=(1,)), byte_alignment=1024
        )
        sb = I32(base_t.iterator.toint())

        total, _, _, _ = _scan(lens_ptr, rows, window, I32(-1), I32(0), lane)
        G = _used_ctas(total, grid)
        lo = I32(0)
        hi = I32(0)
        if c < G:
            lo = I32(I64(c) * I64(total) // I64(G))
            hi = I32(I64(c + 1) * I64(total) // I64(G))
        if cutlass.const_expr(self.pdl):
            ptx.griddep_launch()
        if lo < hi:
            _, row0, base0, _ = _scan(lens_ptr, rows, window, lo, I32(0), lane)
            _, rowe, basee, _ = _scan(lens_ptr, rows, window, hi - 1, I32(0), lane)
            pf0, P0 = _span(ptx.ldg_i32(lens_ptr + I64(row0) * 4), window)
            h0 = (lo - base0) // P0
            _, Pe = _span(ptx.ldg_i32(lens_ptr + I64(rowe) * 4), window)
            he = (hi - 1 - basee) // Pe
            nseg = rowe * NKV + he - (row0 * NKV + h0) + 1
            if lane == 0:
                for s in cutlass.range_constexpr(STAGES):
                    ptx.mbar_init(sb + O_MB + 8 * s, I32(1))
                ptx.fence_mbar_init()
            ptx.warp_sync()
            n_it = hi - lo
            pol = ptx.policy_evict_first()

            # producer cursor, tracked by every lane (lane 0 issues)
            pr = row0
            ph = h0
            ppg = lo - base0 - h0 * P0
            pP = P0
            pp0 = pf0
            pnext = ptx.ldg_i32(tab_ptr + (I64(pr) * tab_rs + I64(pp0 + ppg)) * 4)
            if cutlass.const_expr(self.pdl):
                ptx.griddep_wait()  # q and the appended block come from the preceding kernels
            for i in cutlass.range_constexpr(STAGES):
                if i < n_it:
                    if lane == 0:
                        _issue(sb, tmap, ps_r, ks_r, hs_r, pnext, ph, I32(i), pol)
                    pr, ph, ppg, pP, pp0 = _advance(pr, ph, ppg, pP, pp0, lens_ptr, rows, window)
                    if i + 1 < n_it:
                        pnext = ptx.ldg_i32(tab_ptr + (I64(pr) * tab_rs + I64(pp0 + ppg)) * 4)

            kvs = ptx.ldg_f32(kvs_ptr)
            c_base = kvs * sm_scale_log2
            zf = F32(0.0)
            ninf = F32(NEG_INF)

            r = row0
            h = h0
            P = P0
            p0 = pf0
            A = base0 + h0 * P0
            it = I32(0)
            for si in cutlass.range(nseg):
                n = ptx.ldg_i32(lens_ptr + I64(r) * 4)
                # query j sees keys from wlo + j (unclamped; far below 0 without a window)
                wlo = ptx.sel_i32(I32(window > 0), n - (BLK - 1) - window, I32(-(1 << 30)))
                B = A + P
                x0 = ptx.sel_i32(I32(A > lo), A, lo)
                x1 = ptx.sel_i32(I32(B < hi), B, hi)
                seg = r * NKV + h

                # ---- Q: e4m3 per row. m-tile mt row g: token 4 mt + g / 4, head 4 h + g % 4; row g + 8: token + 2
                qa = [I32(0)] * 32  # [mt][ks][4]
                cs = [zf] * 4  # [mt][hr]
                for mt in cutlass.range_constexpr(2):
                    for hr in cutlass.range_constexpr(2):
                        tok = 4 * mt + g // 4 + 2 * hr
                        src = (
                            q_ptr
                            + (I64(r) * q_s0 + I64(tok) * q_s1 + I64(h * GRP + g % 4) * q_s2) * 2
                        )
                        src = src + I64(64 * t)
                        v = []
                        for i in cutlass.range_constexpr(4):
                            u = ptx.ldg128(src + I64(16 * i))
                            for k in cutlass.range_constexpr(4):
                                v += [ptx.bf16_lo(u[k]), ptx.bf16_hi(u[k])]
                        amax = zf
                        for i in cutlass.range_constexpr(32):
                            amax = cute.arch.fmax(amax, cute.arch.fmax(v[i], -v[i]))
                        for o in cutlass.range_constexpr(2):
                            amax = cute.arch.fmax(amax, ptx.shfl_bfly_f32(amax, I32(1 << o)))
                        qs = ptx.sel_f32(I32(amax > zf), amax / F32(448.0), F32(1.0))
                        inv = F32(1.0) / qs
                        cs[2 * mt + hr] = qs * c_base
                        for ks in cutlass.range_constexpr(4):
                            qv = [x * inv for x in v[8 * ks : 8 * ks + 8]]
                            qa[16 * mt + 4 * ks + hr] = ptx.f32x4_to_e4m3x4(
                                qv[0], qv[1], qv[2], qv[3]
                            )
                            qa[16 * mt + 4 * ks + 2 + hr] = ptx.f32x4_to_e4m3x4(
                                qv[4], qv[5], qv[6], qv[7]
                            )
                acc = [zf] * 128  # [mt][jj][4]
                m = [ninf] * 4
                lsum = [zf] * 4

                for jx in cutlass.range(x1 - x0):
                    pg = x0 + jx - A
                    stage = it % STAGES
                    ptx.mbar_wait(sb + O_MB + 8 * stage, (it // STAGES) % 2)
                    kb = sb + stage * STAGE_BYTES
                    vb = kb + HP
                    tok0 = (p0 + pg) * TPB

                    # ---- S = Q K^T ----
                    sc = [zf] * 32  # [mt][nt][4]
                    for nt in cutlass.range_constexpr(4):
                        rb = kb + (nt * 8 + g) * 128
                        w0 = ptx.lds128(rb + (((2 * t) ^ g) << 4))
                        w1 = ptx.lds128(rb + (((2 * t + 1) ^ g) << 4))
                        kw = w0 + w1
                        for ks in cutlass.range_constexpr(4):
                            for mt in cutlass.range_constexpr(2):
                                a_i = 16 * mt + 4 * nt
                                sc[a_i : a_i + 4] = ptx.mma_e4m3_16832(
                                    sc[a_i : a_i + 4],
                                    qa[16 * mt + 4 * ks : 16 * mt + 4 * ks + 4],
                                    kw[2 * ks : 2 * ks + 2],
                                )
                    # ---- keys outside [wlo + token, n) ----
                    if (tok0 < wlo + (BLK - 1)) | (tok0 + TPB > n):
                        for mt in cutlass.range_constexpr(2):
                            for hr in cutlass.range_constexpr(2):
                                lim = wlo + 4 * mt + g // 4 + 2 * hr
                                for nt in cutlass.range_constexpr(4):
                                    for ee in cutlass.range_constexpr(2):
                                        k = tok0 + nt * 8 + 2 * t + ee
                                        a_i = 16 * mt + 4 * nt + 2 * hr + ee
                                        sc[a_i] = ptx.sel_f32(
                                            I32(k < lim) | I32(k >= n), ninf, sc[a_i]
                                        )
                    # ---- online softmax per row (mt, hr), log2 domain ----
                    mx = [ninf] * 4
                    for mt in cutlass.range_constexpr(2):
                        for hr in cutlass.range_constexpr(2):
                            vm = ninf
                            for nt in cutlass.range_constexpr(4):
                                a_i = 16 * mt + 4 * nt + 2 * hr
                                vm = cute.arch.fmax(vm, cute.arch.fmax(sc[a_i], sc[a_i + 1]))
                            for o in cutlass.range_constexpr(2):
                                vm = cute.arch.fmax(vm, ptx.shfl_bfly_f32(vm, I32(1 << o)))
                            mx[2 * mt + hr] = vm * cs[2 * mt + hr]
                    need = I32(0)
                    for i in cutlass.range_constexpr(4):
                        need = need | I32(mx[i] > m[i] + F32(RESCALE))
                    if ptx.vote_any(need) != 0:
                        al = [zf] * 4
                        for i in cutlass.range_constexpr(4):
                            nm = cute.arch.fmax(m[i], mx[i])
                            al[i] = ptx.sel_f32(I32(nm == ninf), F32(1.0), ptx.ex2(m[i] - nm))
                            m[i] = nm
                            lsum[i] = lsum[i] * al[i]
                        acc = [acc[i] * al[2 * (i // 64) + (i % 4) // 2] for i in range(128)]
                    pa = [I32(0)] * 8  # [mt][4]
                    for mt in cutlass.range_constexpr(2):
                        pv = [zf] * 16  # [hr][nt][2]
                        for hr in cutlass.range_constexpr(2):
                            mi = m[2 * mt + hr]
                            nb = F32(P_OFF) - ptx.sel_f32(I32(mi == ninf), zf, mi)
                            ssum = zf
                            for nt in cutlass.range_constexpr(4):
                                for e in cutlass.range_constexpr(2):
                                    pe = ptx.ex2(
                                        ptx.ffma(
                                            sc[16 * mt + 4 * nt + 2 * hr + e], cs[2 * mt + hr], nb
                                        )
                                    )
                                    pv[8 * hr + 2 * nt + e] = pe
                                    ssum = ssum + pe
                            lsum[2 * mt + hr] = lsum[2 * mt + hr] + ssum
                        pa[4 * mt + 0] = ptx.f32x4_to_e4m3x4(pv[0], pv[1], pv[2], pv[3])
                        pa[4 * mt + 1] = ptx.f32x4_to_e4m3x4(pv[8], pv[9], pv[10], pv[11])
                        pa[4 * mt + 2] = ptx.f32x4_to_e4m3x4(pv[4], pv[5], pv[6], pv[7])
                        pa[4 * mt + 3] = ptx.f32x4_to_e4m3x4(pv[12], pv[13], pv[14], pv[15])
                    # ---- O += P V ----
                    RA = []
                    RB = []
                    for q in cutlass.range_constexpr(4):
                        ra = 8 * (q >> 1) + 2 * t + (q & 1)
                        sw = (g ^ ((2 * t + (q & 1)) & 7)) << 4
                        RA.append(ptx.lds128(vb + ra * 128 + sw))
                        RB.append(ptx.lds128(vb + (ra + 16) * 128 + sw))
                    nvalid = n - tok0
                    if nvalid < TPB:  # last page: unwritten key rows may hold NaN bytes
                        for q in cutlass.range_constexpr(4):
                            ra = 8 * (q >> 1) + 2 * t + (q & 1)
                            RA[q] = [
                                ptx.sel_i32(I32(ra >= nvalid), I32(0), RA[q][ix]) for ix in range(4)
                            ]
                            RB[q] = [
                                ptx.sel_i32(I32(ra + 16 >= nvalid), I32(0), RB[q][ix])
                                for ix in range(4)
                            ]
                    for i in cutlass.range_constexpr(4):
                        b0 = ptx.transpose_bytes4x4(RA[0][i], RA[1][i], RA[2][i], RA[3][i])
                        b1 = ptx.transpose_bytes4x4(RB[0][i], RB[1][i], RB[2][i], RB[3][i])
                        for e in cutlass.range_constexpr(4):
                            for mt in cutlass.range_constexpr(2):
                                a_i = 64 * mt + 4 * (4 * i + e)
                                acc[a_i : a_i + 4] = ptx.mma_e4m3_16832(
                                    acc[a_i : a_i + 4], pa[4 * mt : 4 * mt + 4], [b0[e], b1[e]]
                                )
                    ptx.warp_sync()
                    if it + STAGES < n_it:
                        if lane == 0:
                            _issue(sb, tmap, ps_r, ks_r, hs_r, pnext, ph, stage, pol)
                        pr, ph, ppg, pP, pp0 = _advance(
                            pr, ph, ppg, pP, pp0, lens_ptr, rows, window
                        )
                        if it + STAGES + 1 < n_it:
                            pnext = ptx.ldg_i32(tab_ptr + (I64(pr) * tab_rs + I64(pp0 + ppg)) * 4)
                    it = it + 1

                # ---- epilogue ----
                direct = I32(A >= lo) & I32(B <= hi)
                slot = I64(seg + c)
                for mt in cutlass.range_constexpr(2):
                    for hr in cutlass.range_constexpr(2):
                        lt = lsum[2 * mt + hr]
                        for o in cutlass.range_constexpr(2):
                            lt = lt + ptx.shfl_bfly_f32(lt, I32(1 << o))
                        inv = ptx.sel_f32(I32(lt > zf), kvs / lt, zf)
                        mrow = 16 * mt + g + 8 * hr
                        tok = 4 * mt + g // 4 + 2 * hr
                        dst = (
                            out_ptr
                            + (I64(r) * o_s0 + I64(tok) * o_s1 + I64(h * GRP + g % 4) * o_s2) * 2
                        )
                        if direct == 0:
                            dst = po_ptr + (slot * ROWS + I64(mrow)) * (D * 2)
                            if t == 0:
                                ptx.stg2_f32(
                                    ml_ptr + (slot * ROWS + I64(mrow)) * 8, m[2 * mt + hr], lt
                                )
                        for cc in cutlass.range_constexpr(2):
                            w = []
                            for jj in cutlass.range_constexpr(0, 16, 2):
                                a_i = 64 * mt + 4 * jj + 2 * hr + cc
                                w.append(ptx.f32x2_to_bf16x2(acc[a_i] * inv, acc[a_i + 4] * inv))
                            dd = I64(32 * t + 16 * cc) * 2
                            ptx.stg128(dst + dd, w[0], w[1], w[2], w[3])
                            ptx.stg128(dst + dd + 16, w[4], w[5], w[6], w[7])

                # ---- next segment ----
                A = B
                h = h + 1
                if h == NKV:
                    h = I32(0)
                    r = r + 1
                    if r < rows:
                        p0, P = _span(ptx.ldg_i32(lens_ptr + I64(r) * 4), window)


class _Merge:
    """Grid (segments, ROWS / 16): 16 query rows x 16 chunks of 8 dims per block; segments one CTA covered were
    written by the split kernel."""

    def __init__(self, pdl: bool):
        self.pdl = pdl

    @cute.jit
    def __call__(
        self,
        dummy: cute.Tensor,
        lens_ptr: I64,
        out_ptr: I64,
        o_s0: I64,
        o_s1: I64,
        o_s2: I64,
        po_ptr: I64,
        ml_ptr: I64,
        rows: I32,
        window: I32,
        grid: I32,
        stream,
    ):
        self.kernel(
            dummy.iterator.toint(),
            lens_ptr,
            out_ptr,
            o_s0,
            o_s1,
            o_s2,
            po_ptr,
            ml_ptr,
            rows,
            window,
            grid,
        ).launch(
            grid=[rows * NKV, ROWS // 16, 1], block=[256, 1, 1], stream=stream, use_pdl=self.pdl
        )

    @cute.kernel
    def kernel(
        self,
        d0: I64,
        lens_ptr: I64,
        out_ptr: I64,
        o_s0: I64,
        o_s1: I64,
        o_s2: I64,
        po_ptr: I64,
        ml_ptr: I64,
        rows: I32,
        window: I32,
        grid: I32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        seg, yb, _ = cute.arch.block_idx()
        r = seg // NKV
        h = seg % NKV
        lane = tidx % 32
        T, _, _, pre = _scan(lens_ptr, rows, window, I32(-1), r, lane)
        _, P = _span(ptx.ldg_i32(lens_ptr + I64(r) * 4), window)
        A = pre + h * P
        B = A + P
        G = _used_ctas(T, grid)
        c_lo = I32((I64(A + 1) * I64(G) - 1) // I64(T))
        c_hi = I32((I64(B) * I64(G) - 1) // I64(T))
        if cutlass.const_expr(self.pdl):
            ptx.griddep_launch()
            ptx.griddep_wait()
        if c_lo != c_hi:
            np_ = c_hi - c_lo + 1
            mrow = yb * 16 + tidx // 16
            ch = tidx % 16
            s0 = I64(seg + c_lo)
            mlb = ml_ptr + (s0 * ROWS + I64(mrow)) * 8
            pob = po_ptr + ((s0 * ROWS + I64(mrow)) * D + I64(ch * 8)) * 2
            M = F32(NEG_INF)
            for i in cutlass.range(np_, unroll=4):
                mlv = ptx.ldg_f32x2(mlb + I64(i) * (ROWS * 8))
                M = cute.arch.fmax(M, mlv[0])
            den = F32(0.0)
            o = [F32(0.0)] * 8
            for i in cutlass.range(np_, unroll=4):
                mlv = ptx.ldg_f32x2(mlb + I64(i) * (ROWS * 8))
                u = ptx.ldg128(pob + I64(i) * (ROWS * D * 2))
                wt = ptx.sel_f32(I32(mlv[1] > F32(0.0)), mlv[1] * ptx.ex2(mlv[0] - M), F32(0.0))
                den = den + wt
                for k in cutlass.range_constexpr(4):
                    o[2 * k] = o[2 * k] + wt * ptx.bf16_lo(u[k])
                    o[2 * k + 1] = o[2 * k + 1] + wt * ptx.bf16_hi(u[k])
            inv = F32(1.0) / den
            tok = mrow // 16 * 4 + (mrow % 8) // 4 + 2 * ((mrow % 16) // 8)
            head = h * GRP + mrow % 4
            dst = out_ptr + (I64(r) * o_s0 + I64(tok) * o_s1 + I64(head) * o_s2 + I64(ch * 8)) * 2
            ptx.stg128(
                dst,
                ptx.f32x2_to_bf16x2(o[0] * inv, o[1] * inv),
                ptx.f32x2_to_bf16x2(o[2] * inv, o[3] * inv),
                ptx.f32x2_to_bf16x2(o[4] * inv, o[5] * inv),
                ptx.f32x2_to_bf16x2(o[6] * inv, o[7] * inv),
            )


# -- host --------------------------------------------------------------------------------------------------------------

_COMPILED: dict = {}
_DUMMY: dict = {}


@functools.lru_cache(maxsize=8)
def grid_size(device_index: int) -> int:
    return CTAS_PER_SM * torch.cuda.get_device_properties(device_index).multi_processor_count


def supported(
    num_heads: int, num_kv_heads: int, head_dim: int, block_size: int, page_size: int
) -> bool:
    """Whether the kernels take this drafter geometry (SM12x)."""
    return torch.cuda.get_device_capability()[0] == 12 and (
        num_heads,
        num_kv_heads,
        head_dim,
        block_size,
        page_size,
    ) == (NQH, NKV, D, BLK, TPB)


def allocate_workspace(rows: int, device) -> tuple:
    """BF16 partial outputs [slots, 32, 128] and FP32 (m, l) [slots, 32, 2] for up to ``rows`` requests: one slot
    per (request, KV head) segment plus one per CTA."""
    device = torch.device(device)
    slots = rows * NKV + grid_size(device.index or 0)
    with torch.inference_mode(False):
        return (
            torch.empty((slots, ROWS, D), dtype=torch.bfloat16, device=device),
            torch.empty((slots, ROWS, 2), dtype=torch.float32, device=device),
        )


def _compiled(pdl: bool):
    fn = _COMPILED.get(pdl)
    if fn is None:
        dummy = torch.zeros(4, dtype=torch.int32, device="cuda")
        fd = from_dlpack(dummy, assumed_align=4).mark_layout_dynamic(leading_dim=0)
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        opts = "--opt-level 2 --enable-tvm-ffi"
        attend_k = cute.compile(
            _Attend(pdl), fd, I64(0), I64(0), I64(0), I64(0), I64(0), I32(0), I32(0), I32(0), I64(0), I64(0),
            I64(0), I64(0), I64(0), I64(0), I64(0), I64(0), I64(0), I64(0), F32(1.0), I32(1), I32(0), I32(1),
            stream, options=opts,
        )  # fmt: skip
        merge_k = cute.compile(
            _Merge(pdl), fd, I64(0), I64(0), I64(0), I64(0), I64(0), I64(0), I64(0), I32(1), I32(0), I32(1),
            stream, options=opts,
        )  # fmt: skip
        fn = _COMPILED[pdl] = (attend_k, merge_k)
    return fn


def attend(q, out, pool, table, kv_lens, kv_scale, window, workspace, sm_scale=None, pdl=None):
    """q: [B, 8, 32, 128] BF16 (unit last stride, 16-byte aligned heads); out: [B, 8, 32, 128] BF16 (same);
    pool: [pages, 2, 8, 32, 128] FP8 (1024-byte aligned, 128-byte aligned page / K-V / head strides);
    table: [B, max_pages] int32 page indices; kv_lens: [B] int32 (block included); kv_scale: [1] f32;
    window: W (<= 0: none); workspace: ``allocate_workspace(n, ...)`` with ``n >= B``;
    pdl: launch as programmatic dependents of the previous kernel (default: ``TRTLLM_ENABLE_PDL``)."""
    rows = kv_lens.shape[0]
    if rows > MAX_ROWS:
        raise ValueError(
            f"DFlash FP8 drafter attention takes at most {MAX_ROWS} requests, got {rows}"
        )
    if pdl is None:
        from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

        pdl = get_env_enable_pdl()
    device_index = q.device.index or 0
    grid = grid_size(device_index)
    po, ml = workspace
    assert po.shape[0] >= rows * NKV + grid, "workspace too small for this batch"
    dummy = _DUMMY.get(device_index)
    if dummy is None:
        dummy = _DUMMY[device_index] = torch.zeros(4, dtype=torch.int32, device=q.device)
    sm_scale = D**-0.5 if sm_scale is None else sm_scale
    window = max(int(window), 0)
    attend_k, merge_k = _compiled(bool(pdl))
    attend_k(
        dummy, q.data_ptr(), q.stride(0), q.stride(1), q.stride(2), pool_tensor_map(pool).data_ptr(),
        pool.stride(0) // D, pool.stride(1) // D, pool.stride(2) // D, table.data_ptr(), table.stride(0),
        kv_lens.data_ptr(), out.data_ptr(), out.stride(0), out.stride(1), out.stride(2), po.data_ptr(),
        ml.data_ptr(), kv_scale.data_ptr(), sm_scale * LOG2E, rows, window, grid,
    )  # fmt: skip
    merge_k(
        dummy, kv_lens.data_ptr(), out.data_ptr(), out.stride(0), out.stride(1), out.stride(2), po.data_ptr(),
        ml.data_ptr(), rows, window, grid,
    )  # fmt: skip
