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
"""SM120 GQA verify attention over an FP8 paged KV cache (CuTe DSL): BF16 mma.sync, split by cost-balanced page
ranges, merged by a second kernel.

Geometry: 16 query / 2 KV heads, head_dim 256, q_len 8 (causal over the step's 8 keys), 32-token pages of an HND
FP8 (e4m3) pool whose page is ``entry // 2``. A KV head's 8 tokens x 8 query heads are the 64 rows of a segment.

Work split: the (request, KV head, page) list, flattened request-major, is cut into ``G`` equal contiguous ranges,
``G = min(grid, pages / MIN_PAGES)``, one per CTA (4 warps, 2 CTAs per SM). A CTA walks its range page by page;
where the range covers a whole (request, head) segment it writes the output, else a normalized partial
(o / l in BF16, running max m and row sum l) to slot ``segment + CTA``, which ``_Merge`` combines. Warp w owns rows
(token 2w, heads 0..7) and (token 2w + 1, heads 0..7), so the softmax is warp-local. Lengths and page entries are
read on the device: a step can be captured in a CUDA graph.

Merge: only a range's first and last segments can be split. A CTA publishes their pieces when it finishes (one
release-ordered add per split segment to a workspace counter), and each merge block waits for its segment's count
instead of the whole split grid, so merges run in the split kernel's tail; the last merge block of a segment clears
its counters. The split kernel releases the merge only after its own dependency wait (the previous merge has cleared
the counters by then), and the merge waits on the split grid before it completes, so kernels that wait on the merge
see every output row.

Per page and head (K and V, 8 KB each): TMA brings two [32 token][128 B] boxes of each (128B swizzle: 16-byte chunk
c of token row t at c ^ (t % 8)) into a 3-stage ring; thread 0 refills a stage once all four warps released it.
QK: lane (g, t) of a warp reads chunk 2t + h2 of K row nt * 8 + g (one LDS.128 = four k-steps; d = 128 b +
16 (2t + h2) + 4j + e, the same map as its Q A-fragments). PV: n-tile (box, jj) column n is d = 128 box + 16 n + jj;
lane (g, t) reads chunk g of key rows 2t, 2t + 1, 2t + 8, 2t + 9 and pairs bytes across rows with prmt.

Numerics: e4m3 is widened to BF16 exactly by the hardware convert (cvt.rn.bf16x2.e4m3x2, two values per
instruction); the KV scale is folded into the softmax and output scales. The running max is raised lazily (only when
a score exceeds it by more than 2^8). Accumulation is FP32; P and the partials are BF16.
"""

from __future__ import annotations

import functools

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack

from tensorrt_llm._torch.cute_dsl_kernels.sm120 import ptx

from ...kernels.gqa_verify_cute import pool_tensor_map

I32, I64, F32 = cutlass.Int32, cutlass.Int64, cutlass.Float32
LOG2E = 1.4426950408889634

NQ, NKV, D, QL, GRP, TPB = 16, 2, 256, 8, 8, 32
ROWS = QL * GRP  # query rows of a (request, KV head) segment
WARPS = 4
NT = 32 * WARPS
STAGES = 3
BOX = TPB * 128  # one [32 token][128 B] TMA box
STAGE_BYTES = 4 * BOX  # K and V of one page and head
O_MB = STAGES * STAGE_BYTES  # full barriers, then empty barriers
SMEM = O_MB + 16 * STAGES
ODIV = 2  # block-offset entry / page
MIN_PAGES = 4
CTAS_PER_SM = 2
RESCALE = 8.0
NEG_INF = float("-inf")
MAX_ROWS = 512


@cute.jit
def _pages(n: I32):
    return (n + (TPB - 1)) // TPB


@cute.jit
def _used_ctas(total: I32, grid: I32, min_pages: I32):
    g = total // min_pages
    g = ptx.sel_i32(I32(g < 1), I32(1), g)
    return ptx.sel_i32(I32(g < grid), g, grid)


@cute.jit
def _scan(lens_ptr: I64, rows: I32, x: I32, row_q: I32, lane: I32):
    """Warp-uniform: total flattened length T, the request holding flattened index x and its segment base, and the
    flattened start of request row_q (2 * its pages prefix)."""
    run = I32(0)
    row_x = I32(0)
    base_x = I32(0)
    pre_q = I32(0)
    for r0 in cutlass.range(0, rows, 32):
        r = r0 + lane
        v = I32(0)
        if r < rows:
            v = NKV * _pages(ptx.ldg_i32(lens_ptr + I64(r) * 4))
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
    """One thread: TMA of page `page`, KV head h (K and V, two 128-byte boxes each) into `stage`."""
    mb = sb + O_MB + 8 * stage
    dst = sb + stage * STAGE_BYTES
    rk = page * ps_r + h * hs_r
    rv = rk + ks_r
    ptx.mbar_expect_tx(mb, I32(STAGE_BYTES))
    ptx.tma_load_2d(dst, tmap, I32(0), rk, mb, pol)
    ptx.tma_load_2d(dst + BOX, tmap, I32(128), rk, mb, pol)
    ptx.tma_load_2d(dst + 2 * BOX, tmap, I32(0), rv, mb, pol)
    ptx.tma_load_2d(dst + 3 * BOX, tmap, I32(128), rv, mb, pol)


@cute.jit
def _advance(pr: I32, ph: I32, ppg: I32, pP: I32, lens_ptr: I64, rows: I32):
    """The producer cursor (request, head, page, pages of the request) after one page."""
    ppg = ppg + 1
    if ppg == pP:
        ppg = I32(0)
        ph = ph + 1
        if ph == NKV:
            ph = I32(0)
            pr = pr + 1
            if pr < rows:
                pP = _pages(ptx.ldg_i32(lens_ptr + I64(pr) * 4))
    return pr, ph, ppg, pP


class _Attend:
    """The split kernel; `pdl`: launched as a programmatic dependent of the KV append."""

    def __init__(self, pdl: bool):
        self.pdl = pdl

    @cute.jit
    def __call__(
        self,
        dummy: cute.Tensor,
        qkv_ptr: I64,
        qkv_ts: I64,
        tmap: I64,
        ps_r: I32,
        ks_r: I32,
        hs_r: I32,
        bo_ptr: I64,
        bo_rs: I64,
        lens_ptr: I64,
        out_ptr: I64,
        out_ts: I64,
        po_ptr: I64,
        ml_ptr: I64,
        flags_ptr: I64,
        kvs_ptr: I64,
        sm_scale_log2: F32,
        rows: I32,
        grid: I32,
        stream,
    ):
        self.kernel(
            dummy.iterator.toint(), qkv_ptr, qkv_ts, tmap, ps_r, ks_r, hs_r, bo_ptr, bo_rs, lens_ptr, out_ptr,
            out_ts, po_ptr, ml_ptr, flags_ptr, kvs_ptr, sm_scale_log2, rows, grid,
        ).launch(
            grid=[grid, 1, 1], block=[NT, 1, 1], smem=SMEM, stream=stream, use_pdl=self.pdl,
            min_blocks_per_mp=CTAS_PER_SM,
        )  # fmt: skip

    @cute.kernel
    def kernel(
        self,
        d0: I64,
        qkv_ptr: I64,
        qkv_ts: I64,
        tmap: I64,
        ps_r: I32,
        ks_r: I32,
        hs_r: I32,
        bo_ptr: I64,
        bo_rs: I64,
        lens_ptr: I64,
        out_ptr: I64,
        out_ts: I64,
        po_ptr: I64,
        ml_ptr: I64,
        flags_ptr: I64,
        kvs_ptr: I64,
        sm_scale_log2: F32,
        rows: I32,
        grid: I32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        c, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        g = lane // 4
        t = lane % 4
        smem = cutlass.utils.SmemAllocator()
        base_t = smem.allocate_tensor(
            cutlass.Int8, cute.make_layout((SMEM,), stride=(1,)), byte_alignment=1024
        )
        sb = I32(base_t.iterator.toint())

        total, _, _, _ = _scan(lens_ptr, rows, I32(-1), I32(0), lane)
        G = _used_ctas(total, grid, I32(MIN_PAGES))
        lo = I32(0)
        hi = I32(0)
        if c < G:
            lo = I32(I64(c) * I64(total) // I64(G))
            hi = I32(I64(c + 1) * I64(total) // I64(G))
        if lo < hi:
            _, row0, base0, _ = _scan(lens_ptr, rows, lo, I32(0), lane)
            _, rowe, basee, _ = _scan(lens_ptr, rows, hi - 1, I32(0), lane)
            P0 = _pages(ptx.ldg_i32(lens_ptr + I64(row0) * 4))
            h0 = (lo - base0) // P0
            Pe = _pages(ptx.ldg_i32(lens_ptr + I64(rowe) * 4))
            he = (hi - 1 - basee) // Pe
            nseg = rowe * NKV + he - (row0 * NKV + h0) + 1
            if tidx == 0:
                for s in cutlass.range_constexpr(2 * STAGES):
                    ptx.mbar_init(sb + O_MB + 8 * s, I32(1 if s < STAGES else WARPS))
                ptx.fence_mbar_init()
            ptx.bar_sync(I32(1), I32(NT))
            n_it = hi - lo
            pol = ptx.policy_evict_first()

            # producer cursor, tracked by every thread (thread 0 issues)
            pr = row0
            ph = h0
            ppg = lo - base0 - h0 * P0
            pP = P0
            pnext = ptx.ldg_i32(bo_ptr + (I64(pr) * bo_rs + I64(ppg)) * 4) // ODIV
            if cutlass.const_expr(self.pdl):
                ptx.griddep_wait()  # qkv and the appended K / V come from the preceding kernels
                # after the wait: the merge this releases must not see the previous merge's segment counts
                ptx.griddep_launch()
            for i in cutlass.range_constexpr(STAGES):
                if i < n_it:
                    if tidx == 0:
                        _issue(sb, tmap, ps_r, ks_r, hs_r, pnext, ph, I32(i), pol)
                    pr, ph, ppg, pP = _advance(pr, ph, ppg, pP, lens_ptr, rows)
                    if i + 1 < n_it:
                        pnext = ptx.ldg_i32(bo_ptr + (I64(pr) * bo_rs + I64(ppg)) * 4) // ODIV

            kvs = ptx.ldg_f32(kvs_ptr)
            qk_c = sm_scale_log2 * kvs
            vfac = kvs
            zf = F32(0.0)
            ninf = F32(NEG_INF)

            r = row0
            h = h0
            P = P0
            A = base0 + h0 * P0
            it = I32(0)
            sf = I32(-1)
            sl = I32(-1)
            for si in cutlass.range(nseg):
                n = ptx.ldg_i32(lens_ptr + I64(r) * 4)
                B = A + P
                x0 = ptx.sel_i32(I32(A > lo), A, lo)
                x1 = ptx.sel_i32(I32(B < hi), B, hi)
                seg = r * NKV + h

                # Q A-fragments: rows g (token 2w) and g + 8 (token 2w + 1), head 8h + g
                q0 = qkv_ptr + (I64(r * QL + 2 * warp) * qkv_ts + I64((h * GRP + g) * D)) * 2
                qa = []
                for b in cutlass.range_constexpr(2):
                    for h2 in cutlass.range_constexpr(2):
                        # 32-bit loads let each fragment land in the 4 consecutive registers its MMA reads
                        for j in cutlass.range_constexpr(4):
                            d0q = 128 * b + 32 * t + 16 * h2 + 4 * j
                            qa += [
                                ptx.ldg_i32(q0 + I64(d0q) * 2),
                                ptx.ldg_i32(q0 + (qkv_ts + I64(d0q)) * 2),
                                ptx.ldg_i32(q0 + I64(d0q + 2) * 2),
                                ptx.ldg_i32(q0 + (qkv_ts + I64(d0q + 2)) * 2),
                            ]
                acc = [zf] * 128
                m0 = ninf
                m1 = ninf
                l0 = zf
                l1 = zf
                lim0 = n - QL + 2 * warp
                lim1 = lim0 + 1

                for jx in cutlass.range(x1 - x0):
                    pg = x0 + jx - A
                    stage = it % STAGES
                    if (it >= 1) & (it - 1 + STAGES < n_it):
                        ps = (it - 1) % STAGES
                        if tidx == 0:
                            ptx.mbar_wait(sb + O_MB + 8 * (STAGES + ps), ((it - 1) // STAGES) % 2)
                            _issue(sb, tmap, ps_r, ks_r, hs_r, pnext, ph, ps, pol)
                        pr, ph, ppg, pP = _advance(pr, ph, ppg, pP, lens_ptr, rows)
                        if it + STAGES < n_it:
                            pnext = ptx.ldg_i32(bo_ptr + (I64(pr) * bo_rs + I64(ppg)) * 4) // ODIV
                    ptx.mbar_wait(sb + O_MB + 8 * stage, (it // STAGES) % 2)
                    kb = sb + stage * STAGE_BYTES
                    vb = kb + 2 * BOX
                    tok0 = pg * TPB

                    # ---- S = Q K^T: 16 rows x 32 keys per warp ----
                    sc = [zf] * 16
                    for b in cutlass.range_constexpr(2):
                        for h2 in cutlass.range_constexpr(2):
                            kw = []
                            for nt in cutlass.range_constexpr(4):
                                kw.append(
                                    ptx.lds128(
                                        kb
                                        + b * BOX
                                        + (nt * 8 + g) * 128
                                        + (((2 * t + h2) ^ g) << 4)
                                    )
                                )
                            for j in cutlass.range_constexpr(4):
                                for nt in cutlass.range_constexpr(4):
                                    b0, b1 = ptx.e4m3x4_to_bf16x2x2(kw[nt][j])
                                    ks = (b * 2 + h2) * 4 + j
                                    sc[4 * nt : 4 * nt + 4] = ptx.mma_bf16_16816(
                                        sc[4 * nt : 4 * nt + 4], qa[4 * ks : 4 * ks + 4], [b0, b1]
                                    )
                    # ---- causal mask on the last keys ----
                    if tok0 + TPB - 1 > lim0:
                        for nt in cutlass.range_constexpr(4):
                            for e in cutlass.range_constexpr(2):
                                k = tok0 + nt * 8 + 2 * t + e
                                sc[4 * nt + e] = ptx.sel_f32(I32(k > lim0), ninf, sc[4 * nt + e])
                                sc[4 * nt + 2 + e] = ptx.sel_f32(
                                    I32(k > lim1), ninf, sc[4 * nt + 2 + e]
                                )
                    # ---- online softmax (log2 domain, lazy rescale) ----
                    mx0 = ninf
                    mx1 = ninf
                    for nt in cutlass.range_constexpr(4):
                        mx0 = cute.arch.fmax(mx0, cute.arch.fmax(sc[4 * nt], sc[4 * nt + 1]))
                        mx1 = cute.arch.fmax(mx1, cute.arch.fmax(sc[4 * nt + 2], sc[4 * nt + 3]))
                    for o in cutlass.range_constexpr(2):
                        mx0 = cute.arch.fmax(mx0, ptx.shfl_bfly_f32(mx0, I32(1 << o)))
                        mx1 = cute.arch.fmax(mx1, ptx.shfl_bfly_f32(mx1, I32(1 << o)))
                    mx0 = mx0 * qk_c
                    mx1 = mx1 * qk_c
                    need = I32(mx0 > m0 + F32(RESCALE)) | I32(mx1 > m1 + F32(RESCALE))
                    if ptx.vote_any(need) != 0:
                        n0 = cute.arch.fmax(m0, mx0)
                        n1 = cute.arch.fmax(m1, mx1)
                        a0 = ptx.sel_f32(I32(n0 == ninf), F32(1.0), ptx.ex2(m0 - n0))
                        a1 = ptx.sel_f32(I32(n1 == ninf), F32(1.0), ptx.ex2(m1 - n1))
                        m0 = n0
                        m1 = n1
                        l0 = l0 * a0
                        l1 = l1 * a1
                        acc = [acc[i] * (a0 if i % 4 < 2 else a1) for i in range(128)]
                    nb0 = zf - ptx.sel_f32(I32(m0 == ninf), zf, m0)
                    nb1 = zf - ptx.sel_f32(I32(m1 == ninf), zf, m1)
                    pa = []
                    pw = []
                    for nt in cutlass.range_constexpr(4):
                        p0 = ptx.ex2(ptx.ffma(sc[4 * nt], qk_c, nb0))
                        p1 = ptx.ex2(ptx.ffma(sc[4 * nt + 1], qk_c, nb0))
                        p2 = ptx.ex2(ptx.ffma(sc[4 * nt + 2], qk_c, nb1))
                        p3 = ptx.ex2(ptx.ffma(sc[4 * nt + 3], qk_c, nb1))
                        l0 = l0 + p0 + p1
                        l1 = l1 + p2 + p3
                        pw += [ptx.f32x2_to_bf16x2(p0, p1), ptx.f32x2_to_bf16x2(p2, p3)]
                    # A-fragment of k-step kk: (nt 2kk, row g), (2kk, g + 8), (2kk + 1, g), (2kk + 1, g + 8)
                    for kk in cutlass.range_constexpr(2):
                        pa += [pw[4 * kk], pw[4 * kk + 1], pw[4 * kk + 2], pw[4 * kk + 3]]
                    # ---- O += P V ----
                    nvalid = n - tok0
                    for kk in cutlass.range_constexpr(2):
                        for box in cutlass.range_constexpr(2):
                            W = []
                            for q in cutlass.range_constexpr(4):
                                rw = 16 * kk + 2 * t + (q & 1) + 8 * (q >> 1)
                                W.append(
                                    ptx.lds128(vb + box * BOX + rw * 128 + ((g ^ (rw & 7)) << 4))
                                )
                            if nvalid < TPB:  # last page: unwritten key rows may hold NaN bytes
                                for q in cutlass.range_constexpr(4):
                                    rw = 16 * kk + 2 * t + (q & 1) + 8 * (q >> 1)
                                    W[q] = [
                                        ptx.sel_i32(I32(rw >= nvalid), I32(0), W[q][e])
                                        for e in range(4)
                                    ]
                            for i in cutlass.range_constexpr(4):
                                lo4 = ptx.e4m3_rows_to_bf16x2x4(W[0][i], W[1][i])
                                hi4 = ptx.e4m3_rows_to_bf16x2x4(W[2][i], W[3][i])
                                for e in cutlass.range_constexpr(4):
                                    a_i = 4 * (box * 16 + 4 * i + e)
                                    acc[a_i : a_i + 4] = ptx.mma_bf16_16816(
                                        acc[a_i : a_i + 4],
                                        pa[4 * kk : 4 * kk + 4],
                                        [lo4[e], hi4[e]],
                                    )
                    ptx.warp_sync()
                    if lane == 0:
                        ptx.mbar_arrive(sb + O_MB + 8 * (STAGES + stage))
                    it = it + 1

                # ---- epilogue ----
                for o in cutlass.range_constexpr(2):
                    l0 = l0 + ptx.shfl_bfly_f32(l0, I32(1 << o))
                    l1 = l1 + ptx.shfl_bfly_f32(l1, I32(1 << o))
                i0 = ptx.sel_f32(I32(l0 > zf), vfac / l0, zf)
                i1 = ptx.sel_f32(I32(l1 > zf), vfac / l1, zf)
                direct = I32(A >= lo) & I32(B <= hi)
                slot = I64(seg + c)
                dst0 = out_ptr + (I64(r * QL + 2 * warp) * out_ts + I64((h * GRP + g) * D)) * 2
                dst1 = dst0 + out_ts * 2
                if direct == 0:
                    dst0 = po_ptr + ((slot * ROWS + I64(2 * warp * GRP + g)) * D) * 2
                    dst1 = dst0 + GRP * D * 2
                    if t == 0:
                        ptx.stg2_f32(ml_ptr + (slot * ROWS + I64(2 * warp * GRP + g)) * 8, m0, l0)
                        ptx.stg2_f32(
                            ml_ptr + (slot * ROWS + I64((2 * warp + 1) * GRP + g)) * 8, m1, l1
                        )
                for box in cutlass.range_constexpr(2):
                    for cc in cutlass.range_constexpr(2):
                        v0 = []
                        v1 = []
                        for jj in cutlass.range_constexpr(0, 16, 2):
                            a_i = 4 * (box * 16 + jj)
                            v0.append(
                                ptx.f32x2_to_bf16x2(acc[a_i + cc] * i0, acc[a_i + 4 + cc] * i0)
                            )
                            v1.append(
                                ptx.f32x2_to_bf16x2(acc[a_i + 2 + cc] * i1, acc[a_i + 6 + cc] * i1)
                            )
                        dd = I64(128 * box + 32 * t + 16 * cc) * 2
                        ptx.stg128(dst0 + dd, v0[0], v0[1], v0[2], v0[3])
                        ptx.stg128(dst0 + dd + 16, v0[4], v0[5], v0[6], v0[7])
                        ptx.stg128(dst1 + dd, v1[0], v1[1], v1[2], v1[3])
                        ptx.stg128(dst1 + dd + 16, v1[4], v1[5], v1[6], v1[7])
                # only a range's first and last segments can be split; their pieces are published at the end
                sf = ptx.sel_i32(I32(si == 0) & (I32(1) - direct), seg, sf)
                sl = ptx.sel_i32(I32(si == nseg - 1) & (I32(1) - direct), seg, sl)

                # ---- next segment ----
                A = B
                h = h + 1
                if h == NKV:
                    h = I32(0)
                    r = r + 1
                    if r < rows:
                        P = _pages(ptx.ldg_i32(lens_ptr + I64(r) * 4))

            # publish the split pieces (barrier, then one cumulative release): the merge counts each segment's pieces
            ptx.bar_sync(I32(2), I32(NT))
            if tidx == 0:
                ptx.fence_acq_rel_gpu()
                if sf >= 0:
                    ptx.red_add_release_gpu(flags_ptr + I64(sf) * 4, I32(1))
                if (sl >= 0) & (sl != sf):
                    ptx.red_add_release_gpu(flags_ptr + I64(sl) * 4, I32(1))


class _Merge:
    """Grid (segments, ROWS / 8): 8 query rows x 32 chunks of 8 dims per block; segments one CTA covered were
    written by the split kernel. A block of a split segment starts once the segment's pieces are all published."""

    def __init__(self, pdl: bool):
        self.pdl = pdl

    @cute.jit
    def __call__(
        self,
        dummy: cute.Tensor,
        lens_ptr: I64,
        out_ptr: I64,
        out_ts: I64,
        po_ptr: I64,
        ml_ptr: I64,
        flags_ptr: I64,
        done_ptr: I64,
        rows: I32,
        grid: I32,
        stream,
    ):
        self.kernel(
            dummy.iterator.toint(),
            lens_ptr,
            out_ptr,
            out_ts,
            po_ptr,
            ml_ptr,
            flags_ptr,
            done_ptr,
            rows,
            grid,
        ).launch(
            grid=[rows * NKV, ROWS // 8, 1], block=[256, 1, 1], stream=stream, use_pdl=self.pdl
        )

    @cute.kernel
    def kernel(
        self,
        d0: I64,
        lens_ptr: I64,
        out_ptr: I64,
        out_ts: I64,
        po_ptr: I64,
        ml_ptr: I64,
        flags_ptr: I64,
        done_ptr: I64,
        rows: I32,
        grid: I32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        seg, yb, _ = cute.arch.block_idx()
        r = seg // NKV
        h = seg % NKV
        lane = tidx % 32
        T, _, _, pre = _scan(lens_ptr, rows, I32(-1), r, lane)
        P = _pages(ptx.ldg_i32(lens_ptr + I64(r) * 4))
        A = pre + h * P
        B = A + P
        G = _used_ctas(T, grid, I32(MIN_PAGES))
        c_lo = I32((I64(A + 1) * I64(G) - 1) // I64(T))
        c_hi = I32((I64(B) * I64(G) - 1) // I64(T))
        if cutlass.const_expr(self.pdl):
            ptx.griddep_launch()
        if c_lo != c_hi:
            np_ = c_hi - c_lo + 1
            # wait for this segment's pieces only, not the whole split grid: merges overlap its tail
            if tidx == 0:
                ptx.wait_geq_acquire_gpu(flags_ptr + I64(seg) * 4, np_)
            ptx.bar_sync(I32(1), I32(256))
            ptx.fence_acq_rel_gpu()
            row = yb * 8 + tidx // 32
            ch = tidx % 32
            s0 = I64(seg + c_lo)
            mlb = ml_ptr + (s0 * ROWS + I64(row)) * 8
            pob = po_ptr + ((s0 * ROWS + I64(row)) * D + I64(ch * 8)) * 2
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
            tok = row // GRP
            gq = row % GRP
            dst = out_ptr + (I64(r * QL + tok) * out_ts + I64((h * GRP + gq) * D + ch * 8)) * 2
            ptx.stg128(
                dst,
                ptx.f32x2_to_bf16x2(o[0] * inv, o[1] * inv),
                ptx.f32x2_to_bf16x2(o[2] * inv, o[3] * inv),
                ptx.f32x2_to_bf16x2(o[4] * inv, o[5] * inv),
                ptx.f32x2_to_bf16x2(o[6] * inv, o[7] * inv),
            )
            # the last of the segment's ROWS / 8 blocks to finish reading clears its counters for the next call
            ptx.bar_sync(I32(1), I32(256))
            if tidx == 0:
                done = done_ptr + I64(seg) * 4
                if ptx.atom_add_acq_rel_gpu(done, I32(1)) == ROWS // 8 - 1:
                    ptx.stg_i32(flags_ptr + I64(seg) * 4, I32(0))
                    ptx.stg_i32(done, I32(0))
        if cutlass.const_expr(self.pdl):
            # completing only after the split grid has: kernels that wait on this one may read every output row
            ptx.griddep_wait()


# -- host --------------------------------------------------------------------------------------------------------------

_COMPILED: dict = {}
_DUMMY: dict = {}


@functools.lru_cache(maxsize=8)
def grid_size(device_index: int) -> int:
    return CTAS_PER_SM * torch.cuda.get_device_properties(device_index).multi_processor_count


def num_slots(rows: int, device: torch.device) -> int:
    """Partial slots a batch of `rows` requests may write: one per segment plus one per CTA."""
    return rows * NKV + grid_size(device.index or 0)


def supported(
    pool: torch.Tensor, q_len: int, num_heads: int, num_kv_heads: int, offset_div: int, rows: int
) -> bool:
    """Whether the kernels take this step: SM12x, the compiled geometry, an FP8 HND pool whose token rows are 256
    contiguous bytes at 256-byte aligned page / K-V / head strides, and at most `MAX_ROWS` requests."""
    if not pool.is_cuda or torch.cuda.get_device_capability(pool.device)[0] != 12:
        return False
    return (
        pool.dtype == torch.float8_e4m3fn
        and pool.dim() == 5
        and tuple(pool.shape[1:]) == (2, NKV, TPB, D)
        and pool.stride(4) == 1
        and pool.stride(3) == D
        and all(pool.stride(i) % 256 == 0 for i in range(3))
        and pool.data_ptr() % 1024 == 0
        and q_len == QL
        and (num_heads, num_kv_heads, offset_div) == (NQ, NKV, ODIV)
        and 0 < rows <= MAX_ROWS
    )


def allocate_workspace(rows: int, device) -> tuple:
    """BF16 partial outputs [slots, 64, 256], FP32 (m, l) [slots, 64, 2] and zeroed int32 per-segment counters
    (pieces written, merge blocks done) [2, rows * 2] for up to `rows` requests; the kernels leave the counters zero."""
    slots = num_slots(rows, torch.device(device))
    with torch.inference_mode(False):
        return (
            torch.empty((slots, ROWS, D), dtype=torch.bfloat16, device=device),
            torch.empty((slots, ROWS, 2), dtype=torch.float32, device=device),
            torch.zeros((2, rows * NKV), dtype=torch.int32, device=device),
        )


def _compiled(pdl: bool):
    fn = _COMPILED.get(pdl)
    if fn is None:
        dummy = torch.zeros(4, dtype=torch.int32, device="cuda")
        fd = from_dlpack(dummy, assumed_align=4).mark_layout_dynamic(leading_dim=0)
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        opts = "--opt-level 2 --enable-tvm-ffi"
        attend = cute.compile(
            _Attend(pdl), fd, I64(0), I64(0), I64(0), I32(0), I32(0), I32(0), I64(0), I64(0), I64(0), I64(0),
            I64(0), I64(0), I64(0), I64(0), I64(0), F32(1.0), I32(1), I32(1), stream, options=opts,
        )  # fmt: skip
        merge = cute.compile(
            _Merge(pdl),
            fd,
            I64(0),
            I64(0),
            I64(0),
            I64(0),
            I64(0),
            I64(0),
            I64(0),
            I32(1),
            I32(1),
            stream,
            options=opts,
        )
        fn = _COMPILED[pdl] = (attend, merge)
    return fn


def verify_attention(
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
        qkv: [rows * 8, (16 + 2 * 2) * 256] BF16 packed Q, K, V (QK-norm and rotary embedding applied).
        out: [rows * 8, 16 * 256] BF16 output (unit last stride, 16-byte aligned rows).
        pool: [pages, 2, 2, 32, 256] FP8 layer pool (HND); `supported` must accept it.
        block_offsets: [rows, max_blocks] int32 block-offset entries of the requests' K pages (page = entry // 2).
        kv_lens: [rows] int32 device KV lengths including the step's 8 tokens.
        kv_scale_quant_orig: [1] float32 device scale a pool entry is multiplied by to recover K / V.
        sm_scale: softmax scale.
        workspace: ``allocate_workspace(n, ...)`` with ``n >= rows``.
        pdl: launch both kernels as programmatic dependents of the previous kernel.
    """
    rows = kv_lens.shape[0]
    device_index = qkv.device.index or 0
    grid = grid_size(device_index)
    po, ml, flags = workspace
    assert po.shape[0] >= rows * NKV + grid and flags.shape[1] >= rows * NKV, (
        "workspace too small for this batch"
    )
    dummy = _DUMMY.get(device_index)
    if dummy is None:
        dummy = _DUMMY[device_index] = torch.zeros(4, dtype=torch.int32, device=qkv.device)
    attend, merge = _compiled(pdl)
    attend(
        dummy, qkv.data_ptr(), qkv.stride(0), pool_tensor_map(pool).data_ptr(), pool.stride(0) // 256,
        pool.stride(1) // 256, pool.stride(2) // 256, block_offsets.data_ptr(), block_offsets.stride(0),
        kv_lens.data_ptr(), out.data_ptr(), out.stride(0), po.data_ptr(), ml.data_ptr(), flags[0].data_ptr(),
        kv_scale_quant_orig.data_ptr(), sm_scale * LOG2E, rows, grid,
    )  # fmt: skip
    merge(
        dummy,
        kv_lens.data_ptr(),
        out.data_ptr(),
        out.stride(0),
        po.data_ptr(),
        ml.data_ptr(),
        flags[0].data_ptr(),
        flags[1].data_ptr(),
        rows,
        grid,
    )
