/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Adapted from vLLM (Apache-2.0) at commit 77a2c1512c0d6287dbd6d3280f9168268f564b66:
 *   csrc/quantization/w8a8/cutlass/moe/grouped_mm_c3x.cuh
 *   csrc/quantization/w8a8/cutlass/moe/grouped_mm_c3x_sm90.cu
 *   csrc/quantization/w8a8/cutlass/moe/get_group_starts.cuh
 *   csrc/quantization/w8a8/cutlass/moe/moe_data.cu
 * ported from the torch stable ABI to ATen.
 *
 * SM90 CUTLASS 3.x pointer-array grouped GEMM for MoE with FP8 operands and an
 * epilogue applying a per-row (token) scale of A and a per-column (output
 * channel) scale of B. Small problems run B^T A^T (swap_ab) so the token count
 * maps to the MMA N dimension.
 */

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cub/block/block_scan.cuh>

#include "cutlass/bfloat16.h"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/float8.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"

#include "cutlass_extensions/epilogue/scaled_mm_epilogues_c3x.hpp"

using namespace cute;

#define CUTLASS_CHECK(status)                                                                                          \
    {                                                                                                                  \
        cutlass::Status error = status;                                                                                \
        TORCH_CHECK(error == cutlass::Status::kSuccess, cutlassGetStatusString(error));                                \
    }

// Wrapper that compiles the kernel body only for SM90+.
template <typename Kernel>
struct enable_sm90_or_later : Kernel
{
    template <typename... Args>
    CUTLASS_DEVICE void operator()(Args&&... args)
    {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 900
        Kernel::operator()(std::forward<Args>(args)...);
#endif
    }
};

namespace trtllm_vllm_moe
{

// Token-count threshold at or below which both the problem sizes and the GEMM
// configuration use swap_ab. Must agree between get_moe_mm_data and moe_mm.
constexpr int kSwapAbThreshold = 64;
// Rows (token-expert pairs) and K from which the grouped GEMM takes sm90_fp8_config_large_m.
constexpr uint32_t kLargeMRows = 32768;
constexpr uint32_t kLargeMMinK = 1024;

using ProblemShape = cutlass::gemm::GroupProblemShape<cute::Shape<int, int, int>>;
using OperatorClass = cutlass::arch::OpClassTensorOp;
using LayoutA = cutlass::layout::RowMajor;
using LayoutA_Transpose = typename cutlass::layout::LayoutTranspose<LayoutA>::type;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutB_Transpose = typename cutlass::layout::LayoutTranspose<LayoutB>::type;
using LayoutD = cutlass::layout::RowMajor;
using LayoutD_Transpose = typename cutlass::layout::LayoutTranspose<LayoutD>::type;
using LayoutC = LayoutD;
using LayoutC_Transpose = LayoutD_Transpose;

template <typename ElementAB_, typename ElementC_, typename ArchTag_,
    template <typename, typename, typename> typename Epilogue_, typename TileShape, typename ClusterShape,
    typename KernelSchedule, typename EpilogueSchedule, bool swap_ab_ = false>
struct cutlass_3x_group_gemm
{
    static constexpr bool swap_ab = swap_ab_;
    using ElementAB = ElementAB_;
    using ElementC = void;
    using ElementD = ElementC_;
    using ElementAccumulator = float;
    using ArchTag = ArchTag_;

    using Epilogue = Epilogue_<ElementAccumulator, ElementD, TileShape>;

    static constexpr int AlignmentAB = 128 / cutlass::sizeof_bits<ElementAB>::value;
    static constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementD>::value;

    using EVTCompute = typename Epilogue::EVTCompute;

    using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<ArchTag, OperatorClass,
        TileShape, ClusterShape, cutlass::epilogue::collective::EpilogueTileAuto, ElementAccumulator,
        ElementAccumulator, ElementC, conditional_t<swap_ab, LayoutC_Transpose*, LayoutC*>, AlignmentC, ElementD,
        conditional_t<swap_ab, LayoutD_Transpose*, LayoutD*>, AlignmentC, EpilogueSchedule, EVTCompute>::CollectiveOp;

    static constexpr size_t CEStorageSize = sizeof(typename CollectiveEpilogue::SharedStorage);
    using Stages = typename cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(CEStorageSize)>;

    using CollectiveMainloop = conditional_t<swap_ab,
        typename cutlass::gemm::collective::CollectiveBuilder<ArchTag, OperatorClass, ElementAB, LayoutB_Transpose*,
            AlignmentAB, ElementAB, LayoutA_Transpose*, AlignmentAB, ElementAccumulator, TileShape, ClusterShape,
            Stages, KernelSchedule>::CollectiveOp,
        typename cutlass::gemm::collective::CollectiveBuilder<ArchTag, OperatorClass, ElementAB, LayoutA*, AlignmentAB,
            ElementAB, LayoutB*, AlignmentAB, ElementAccumulator, TileShape, ClusterShape, Stages,
            KernelSchedule>::CollectiveOp>;

    using KernelType = enable_sm90_or_later<
        cutlass::gemm::kernel::GemmUniversal<ProblemShape, CollectiveMainloop, CollectiveEpilogue>>;

    struct GemmKernel : public KernelType
    {
    };
};

template <typename ElementAB, typename ElementC, typename ElementAccumulator>
__global__ void get_group_gemm_starts(int64_t const* expert_offsets, ElementAB** a_offsets, ElementAB** b_offsets,
    ElementC** out_offsets, ElementAccumulator** a_scales_offsets, ElementAccumulator** b_scales_offsets,
    ElementAB* a_base, ElementAB* b_base, ElementC* out_base, ElementAccumulator* a_scales_base,
    ElementAccumulator* b_scales_base, int64_t n, int64_t k, bool per_act_token, bool per_out_ch)
{
    int expert_id = threadIdx.x;
    int64_t expert_offset = expert_offsets[expert_id];
    a_offsets[expert_id] = a_base + expert_offset * k;
    b_offsets[expert_id] = b_base + expert_id * k * n;
    out_offsets[expert_id] = out_base + expert_offset * n;
    a_scales_offsets[expert_id] = a_scales_base + (per_act_token ? expert_offset : 0);
    b_scales_offsets[expert_id] = b_scales_base + (per_out_ch ? n * expert_id : expert_id);
}

template <typename Gemm>
void cutlass_group_gemm_caller(at::Tensor& out_tensors, at::Tensor const& a_tensors, at::Tensor const& b_tensors,
    at::Tensor const& a_scales, at::Tensor const& b_scales, at::Tensor const& expert_offsets,
    at::Tensor const& problem_sizes, at::Tensor const& a_strides, at::Tensor const& b_strides,
    at::Tensor const& c_strides, bool per_act_token, bool per_out_ch)
{
    static constexpr bool swap_ab = Gemm::swap_ab;
    using ElementAB = typename Gemm::ElementAB;
    using ElementD = typename Gemm::ElementD;
    using ElementAccumulator = float;

    int num_experts = static_cast<int>(expert_offsets.size(0));
    auto stream = at::cuda::getCurrentCUDAStream(a_tensors.get_device());
    auto i64 = a_tensors.options().dtype(at::kLong);

    // One allocation for the five pointer arrays.
    at::Tensor ptrs = at::empty({5, num_experts}, i64);
    at::Tensor a_ptrs = ptrs[0], b_ptrs = ptrs[1], out_ptrs = ptrs[2], a_scales_ptrs = ptrs[3], b_scales_ptrs = ptrs[4];

    get_group_gemm_starts<ElementAB, ElementD, ElementAccumulator><<<1, num_experts, 0, stream>>>(
        expert_offsets.data_ptr<int64_t>(), static_cast<ElementAB**>(a_ptrs.data_ptr()),
        static_cast<ElementAB**>(b_ptrs.data_ptr()), static_cast<ElementD**>(out_ptrs.data_ptr()),
        static_cast<ElementAccumulator**>(a_scales_ptrs.data_ptr()),
        static_cast<ElementAccumulator**>(b_scales_ptrs.data_ptr()), static_cast<ElementAB*>(a_tensors.data_ptr()),
        static_cast<ElementAB*>(b_tensors.data_ptr()), static_cast<ElementD*>(out_tensors.data_ptr()),
        static_cast<ElementAccumulator*>(a_scales.data_ptr()), static_cast<ElementAccumulator*>(b_scales.data_ptr()),
        out_tensors.size(1), a_tensors.size(1), per_act_token, per_out_ch);

    using GemmKernel = typename Gemm::GemmKernel;
    using StrideA = Stride<int64_t, Int<1>, Int<0>>;
    using StrideB = Stride<int64_t, Int<1>, Int<0>>;
    using StrideC = typename GemmKernel::InternalStrideC;

    auto* problem_sizes_as_shapes = static_cast<ProblemShape::UnderlyingProblemShape*>(problem_sizes.data_ptr());
    ProblemShape prob_shape{num_experts, problem_sizes_as_shapes, nullptr};

    typename GemmKernel::MainloopArguments mainloop_args;
    if constexpr (swap_ab)
    {
        mainloop_args = typename GemmKernel::MainloopArguments{static_cast<ElementAB const**>(b_ptrs.data_ptr()),
            static_cast<StrideB*>(b_strides.data_ptr()), static_cast<ElementAB const**>(a_ptrs.data_ptr()),
            static_cast<StrideA*>(a_strides.data_ptr())};
    }
    else
    {
        mainloop_args = typename GemmKernel::MainloopArguments{static_cast<ElementAB const**>(a_ptrs.data_ptr()),
            static_cast<StrideA*>(a_strides.data_ptr()), static_cast<ElementAB const**>(b_ptrs.data_ptr()),
            static_cast<StrideB*>(b_strides.data_ptr())};
    }

    typename GemmKernel::EpilogueArguments epilogue_args{
        Gemm::Epilogue::prepare_args(swap_ab ? static_cast<ElementAccumulator const**>(b_scales_ptrs.data_ptr())
                                             : static_cast<ElementAccumulator const**>(a_scales_ptrs.data_ptr()),
            swap_ab ? static_cast<ElementAccumulator const**>(a_scales_ptrs.data_ptr())
                    : static_cast<ElementAccumulator const**>(b_scales_ptrs.data_ptr()),
            swap_ab ? per_out_ch : per_act_token, swap_ab ? per_act_token : per_out_ch),
        nullptr, static_cast<StrideC*>(c_strides.data_ptr()), static_cast<ElementD**>(out_ptrs.data_ptr()),
        static_cast<StrideC*>(c_strides.data_ptr())};

    int device_id = a_tensors.get_device();
    static const cutlass::KernelHardwareInfo hw_info{
        device_id, cutlass::KernelHardwareInfo::query_device_multiprocessor_count(device_id)};

    typename GemmKernel::Arguments args{
        cutlass::gemm::GemmUniversalMode::kGrouped, prob_shape, mainloop_args, epilogue_args, hw_info};

    using GemmOp = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
    GemmOp gemm_op;
    CUTLASS_CHECK(gemm_op.can_implement(args));

    size_t workspace_size = gemm_op.get_workspace_size(args);
    at::Tensor workspace = at::empty({static_cast<int64_t>(workspace_size)}, a_tensors.options().dtype(at::kByte));
    CUTLASS_CHECK(gemm_op.run(args, workspace.data_ptr(), stream));
}

// Tile configurations, as vLLM selects them on SM90.
template <typename InType, typename OutType, template <typename, typename, typename> typename Epilogue>
struct sm90_fp8_config_default
{
    // M in (64, inf)
    using KernelSchedule = cutlass::gemm::KernelPtrArrayTmaWarpSpecializedPingpongFP8FastAccum;
    using EpilogueSchedule = cutlass::epilogue::PtrArrayTmaWarpSpecializedPingpong;
    using TileShape = cute::Shape<cute::_64, cute::_256, cute::_128>;
    using ClusterShape = cute::Shape<cute::_1, cute::_2, cute::_1>;
    using Cutlass3xGemm = cutlass_3x_group_gemm<InType, OutType, cutlass::arch::Sm90, Epilogue, TileShape, ClusterShape,
        KernelSchedule, EpilogueSchedule>;
};

template <typename InType, typename OutType, template <typename, typename, typename> typename Epilogue>
struct sm90_fp8_config_M4
{
    // M in [1, 4]
    using KernelSchedule = cutlass::gemm::KernelPtrArrayTmaWarpSpecializedPingpongFP8FastAccum;
    using EpilogueSchedule = cutlass::epilogue::PtrArrayTmaWarpSpecializedPingpong;
    using TileShape = cute::Shape<cute::_128, cute::_16, cute::_128>;
    using ClusterShape = cute::Shape<cute::_1, cute::_1, cute::_1>;
    using Cutlass3xGemm = cutlass_3x_group_gemm<InType, OutType, cutlass::arch::Sm90, Epilogue, TileShape, ClusterShape,
        KernelSchedule, EpilogueSchedule, true>;
};

template <typename InType, typename OutType, template <typename, typename, typename> typename Epilogue>
struct sm90_fp8_config_M64
{
    // M in (4, 64]
    using KernelSchedule = cutlass::gemm::KernelPtrArrayTmaWarpSpecializedPingpongFP8FastAccum;
    using EpilogueSchedule = cutlass::epilogue::PtrArrayTmaWarpSpecializedPingpong;
    using TileShape = cute::Shape<cute::_128, cute::_16, cute::_256>;
    using ClusterShape = cute::Shape<cute::_2, cute::_1, cute::_1>;
    using Cutlass3xGemm = cutlass_3x_group_gemm<InType, OutType, cutlass::arch::Sm90, Epilogue, TileShape, ClusterShape,
        KernelSchedule, EpilogueSchedule, true>;
};

// Large prefill batches with a deep K: a 128 x 256 cooperative tile, which keeps more of the mainloop in flight per
// output tile than the default 64 x 256 pingpong once most experts fill several M tiles.
template <typename InType, typename OutType, template <typename, typename, typename> typename Epilogue>
struct sm90_fp8_config_large_m
{
    using KernelSchedule = cutlass::gemm::KernelPtrArrayTmaWarpSpecializedCooperativeFP8FastAccum;
    using EpilogueSchedule = cutlass::epilogue::PtrArrayTmaWarpSpecializedCooperative;
    using TileShape = cute::Shape<cute::_128, cute::_256, cute::_128>;
    using ClusterShape = cute::Shape<cute::_1, cute::_1, cute::_1>;
    using Cutlass3xGemm = cutlass_3x_group_gemm<InType, OutType, cutlass::arch::Sm90, Epilogue, TileShape, ClusterShape,
        KernelSchedule, EpilogueSchedule>;
};

template <typename InType, typename OutType, template <typename, typename, typename> typename Epilogue>
struct sm90_fp8_config_K8192
{
    // K in [8192, inf)
    using KernelSchedule = cutlass::gemm::KernelPtrArrayTmaWarpSpecializedPingpongFP8FastAccum;
    using EpilogueSchedule = cutlass::epilogue::PtrArrayTmaWarpSpecializedPingpong;
    using TileShape = cute::Shape<cute::_128, cute::_128, cute::_128>;
    using ClusterShape = cute::Shape<cute::_1, cute::_8, cute::_1>;
    using Cutlass3xGemm = cutlass_3x_group_gemm<InType, OutType, cutlass::arch::Sm90, Epilogue, TileShape, ClusterShape,
        KernelSchedule, EpilogueSchedule>;
};

template <typename InType, typename OutType, template <typename, typename, typename> typename Epilogue>
struct sm90_fp8_config_N8192
{
    // N in [8192, inf)
    using KernelSchedule = cutlass::gemm::KernelPtrArrayTmaWarpSpecializedPingpongFP8FastAccum;
    using EpilogueSchedule = cutlass::epilogue::PtrArrayTmaWarpSpecializedPingpong;
    using TileShape = cute::Shape<cute::_64, cute::_128, cute::_256>;
    using ClusterShape = cute::Shape<cute::_1, cute::_8, cute::_1>;
    using Cutlass3xGemm = cutlass_3x_group_gemm<InType, OutType, cutlass::arch::Sm90, Epilogue, TileShape, ClusterShape,
        KernelSchedule, EpilogueSchedule>;
};

template <typename InType, typename OutType>
void run_cutlass_moe_mm_sm90(at::Tensor& out_tensors, at::Tensor const& a_tensors, at::Tensor const& b_tensors,
    at::Tensor const& a_scales, at::Tensor const& b_scales, at::Tensor const& expert_offsets,
    at::Tensor const& problem_sizes, at::Tensor const& a_strides, at::Tensor const& b_strides,
    at::Tensor const& c_strides, bool per_act_token, bool per_out_ch)
{
    using GemmN8192 = typename sm90_fp8_config_N8192<InType, OutType, vllm::c3x::ScaledEpilogueArray>::Cutlass3xGemm;
    using GemmK8192 = typename sm90_fp8_config_K8192<InType, OutType, vllm::c3x::ScaledEpilogueArray>::Cutlass3xGemm;
    using GemmM4 = typename sm90_fp8_config_M4<InType, OutType, vllm::c3x::ScaledEpilogueArray>::Cutlass3xGemm;
    using GemmM64 = typename sm90_fp8_config_M64<InType, OutType, vllm::c3x::ScaledEpilogueArray>::Cutlass3xGemm;
    using GemmDefault =
        typename sm90_fp8_config_default<InType, OutType, vllm::c3x::ScaledEpilogueArray>::Cutlass3xGemm;
    using GemmLargeM = typename sm90_fp8_config_large_m<InType, OutType, vllm::c3x::ScaledEpilogueArray>::Cutlass3xGemm;

    uint32_t const m = a_tensors.size(0);
    uint32_t const n = out_tensors.size(1);
    uint32_t const k = a_tensors.size(1);

    if (m <= 4)
    {
        cutlass_group_gemm_caller<GemmM4>(out_tensors, a_tensors, b_tensors, a_scales, b_scales, expert_offsets,
            problem_sizes, a_strides, b_strides, c_strides, per_act_token, per_out_ch);
    }
    else if (m <= kSwapAbThreshold)
    {
        cutlass_group_gemm_caller<GemmM64>(out_tensors, a_tensors, b_tensors, a_scales, b_scales, expert_offsets,
            problem_sizes, a_strides, b_strides, c_strides, per_act_token, per_out_ch);
    }
    else if (m >= kLargeMRows && k >= kLargeMMinK && n < 8192)
    {
        cutlass_group_gemm_caller<GemmLargeM>(out_tensors, a_tensors, b_tensors, a_scales, b_scales, expert_offsets,
            problem_sizes, a_strides, b_strides, c_strides, per_act_token, per_out_ch);
    }
    else if (n >= 8192)
    {
        cutlass_group_gemm_caller<GemmN8192>(out_tensors, a_tensors, b_tensors, a_scales, b_scales, expert_offsets,
            problem_sizes, a_strides, b_strides, c_strides, per_act_token, per_out_ch);
    }
    else if (k >= 8192)
    {
        cutlass_group_gemm_caller<GemmK8192>(out_tensors, a_tensors, b_tensors, a_scales, b_scales, expert_offsets,
            problem_sizes, a_strides, b_strides, c_strides, per_act_token, per_out_ch);
    }
    else
    {
        cutlass_group_gemm_caller<GemmDefault>(out_tensors, a_tensors, b_tensors, a_scales, b_scales, expert_offsets,
            problem_sizes, a_strides, b_strides, c_strides, per_act_token, per_out_ch);
    }
}

// ---------------------------------------------------------------------------
// Routing data: per-expert problem sizes, expert offsets and permutations.
// ---------------------------------------------------------------------------

// Counting sort of the token-expert pairs by expert. Each block takes kRouteChunk consecutive pairs; a pair whose
// id is outside [0, num_experts) goes to slot num_experts, after every expert group.
constexpr int kRouteThreads = 256;
constexpr int kRouteItems = 8;
constexpr int kRouteChunk = kRouteThreads * kRouteItems;

__device__ __forceinline__ int route_slot(int32_t id, int num_experts)
{
    return (id < 0 || id >= num_experts) ? num_experts : id;
}

// counts[slot] += pairs of the block in slot (one global atomic per block and non-empty slot).
__global__ void count_expert_pairs(
    int32_t const* __restrict__ topk_ids, int32_t* __restrict__ counts, int const topk_length, int const num_experts)
{
    extern __shared__ int32_t s_hist[];
    for (int e = threadIdx.x; e <= num_experts; e += blockDim.x)
    {
        s_hist[e] = 0;
    }
    __syncthreads();
    int64_t const first = static_cast<int64_t>(blockIdx.x) * kRouteChunk + threadIdx.x;
#pragma unroll
    for (int j = 0; j < kRouteItems; ++j)
    {
        int64_t const i = first + j * kRouteThreads;
        if (i < topk_length)
        {
            atomicAdd(&s_hist[route_slot(topk_ids[i], num_experts)], 1);
        }
    }
    __syncthreads();
    for (int e = threadIdx.x; e <= num_experts; e += blockDim.x)
    {
        if (s_hist[e] > 0)
        {
            atomicAdd(&counts[e], s_hist[e]);
        }
    }
}

// Places each pair of the block in its slot's group: the group starts at the exclusive prefix of counts, and each
// block reserves one range per non-empty slot from fill. Block 0 also writes expert_offsets and the problem sizes.
template <bool SWAP_AB>
__global__ void scatter_expert_pairs(int32_t const* __restrict__ topk_ids, int32_t const* __restrict__ counts,
    int32_t* __restrict__ fill, int64_t* __restrict__ expert_offsets, int32_t* __restrict__ problem_sizes1,
    int32_t* __restrict__ problem_sizes2, int32_t* __restrict__ input_permutation,
    int32_t* __restrict__ output_permutation, int const topk_length, int const topk, int const num_experts, int const n,
    int const k)
{
    using BlockScan = cub::BlockScan<int32_t, kRouteThreads>;
    __shared__ typename BlockScan::TempStorage scan_storage;
    extern __shared__ int32_t smem[];
    int const slots = num_experts + 1;
    int32_t* s_off = smem;
    int32_t* s_hist = s_off + slots;
    int32_t* s_base = s_hist + slots;

    // Exclusive prefix of counts over the slots, each thread owning a run of consecutive slots.
    int const per_thread = (slots + kRouteThreads - 1) / kRouteThreads;
    int const lo = min(static_cast<int>(threadIdx.x) * per_thread, slots);
    int const hi = min(lo + per_thread, slots);
    int32_t run = 0;
    for (int e = lo; e < hi; ++e)
    {
        run += counts[e];
    }
    int32_t prefix;
    BlockScan(scan_storage).ExclusiveSum(run, prefix);
    for (int e = lo; e < hi; ++e)
    {
        s_off[e] = prefix;
        prefix += counts[e];
        s_hist[e] = 0;
    }
    __syncthreads();

    if (blockIdx.x == 0)
    {
        int const n1 = 2 * n;
        for (int e = threadIdx.x; e < slots; e += blockDim.x)
        {
            expert_offsets[e] = s_off[e];
            if (e == num_experts)
            {
                continue;
            }
            int32_t const rows = counts[e];
            int32_t* p1 = problem_sizes1 + e * 3;
            int32_t* p2 = problem_sizes2 + e * 3;
            if constexpr (!SWAP_AB)
            {
                p1[0] = rows;
                p1[1] = n1;
                p1[2] = k;
                p2[0] = rows;
                p2[1] = k;
                p2[2] = n;
            }
            else
            {
                p1[0] = n1;
                p1[1] = rows;
                p1[2] = k;
                p2[0] = k;
                p2[1] = rows;
                p2[2] = n;
            }
        }
    }

    int64_t const first = static_cast<int64_t>(blockIdx.x) * kRouteChunk + threadIdx.x;
    int slot[kRouteItems];
    int rank[kRouteItems];
#pragma unroll
    for (int j = 0; j < kRouteItems; ++j)
    {
        int64_t const i = first + j * kRouteThreads;
        slot[j] = i < topk_length ? route_slot(topk_ids[i], num_experts) : -1;
        rank[j] = slot[j] >= 0 ? atomicAdd(&s_hist[slot[j]], 1) : 0;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < slots; e += blockDim.x)
    {
        if (s_hist[e] > 0)
        {
            s_base[e] = s_off[e] + atomicAdd(&fill[e], s_hist[e]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < kRouteItems; ++j)
    {
        if (slot[j] < 0)
        {
            continue;
        }
        int64_t const i = first + j * kRouteThreads;
        int32_t const pos = s_base[slot[j]] + rank[j];
        bool const valid = slot[j] < num_experts;
        input_permutation[pos] = valid ? static_cast<int32_t>(i / topk) : -1;
        output_permutation[i] = valid ? pos : topk_length;
    }
}

} // namespace trtllm_vllm_moe

using namespace trtllm_vllm_moe;

// Returns (expert_offsets int64 [E + 1], problem_sizes1 int32 [E, 3], problem_sizes2 int32 [E, 3],
// input_permutation int32 [T*K], output_permutation int32 [T*K]). Permuted row r of the expert-sorted
// layout holds token input_permutation[r]; output_permutation[t*K + k] is the permuted row of pair (t, k).
std::vector<at::Tensor> get_moe_mm_data(at::Tensor const& topk_ids, int64_t num_experts, int64_t n, int64_t k)
{
    TORCH_CHECK(topk_ids.scalar_type() == at::kInt && topk_ids.is_contiguous() && topk_ids.dim() == 2);
    c10::cuda::CUDAGuard guard(topk_ids.device());
    auto stream = at::cuda::getCurrentCUDAStream(topk_ids.get_device());
    auto i32 = topk_ids.options();
    int64_t const topk_length = topk_ids.numel();

    // counts [E + 1] then fill [E + 1], zeroed in one launch.
    at::Tensor counters = at::zeros({2 * (num_experts + 1)}, i32);
    int32_t* counts = counters.data_ptr<int32_t>();
    int32_t* fill = counts + num_experts + 1;
    at::Tensor expert_offsets = at::empty({num_experts + 1}, i32.dtype(at::kLong));
    at::Tensor problem_sizes = at::empty({2, num_experts, 3}, i32);
    at::Tensor problem_sizes1 = problem_sizes[0];
    at::Tensor problem_sizes2 = problem_sizes[1];
    at::Tensor input_permutation = at::empty({topk_length}, i32);
    at::Tensor output_permutation = at::empty({topk_length}, i32);

    bool const swap_ab = topk_length <= kSwapAbThreshold;
    int const blocks = static_cast<int>(std::max<int64_t>((topk_length + kRouteChunk - 1) / kRouteChunk, 1));
    size_t const slots = static_cast<size_t>(num_experts + 1);
    count_expert_pairs<<<blocks, kRouteThreads, slots * sizeof(int32_t), stream>>>(
        topk_ids.data_ptr<int32_t>(), counts, static_cast<int>(topk_length), static_cast<int>(num_experts));
    auto scatter = swap_ab ? scatter_expert_pairs<true> : scatter_expert_pairs<false>;
    scatter<<<blocks, kRouteThreads, 3 * slots * sizeof(int32_t), stream>>>(topk_ids.data_ptr<int32_t>(), counts, fill,
        expert_offsets.data_ptr<int64_t>(), problem_sizes1.data_ptr<int32_t>(), problem_sizes2.data_ptr<int32_t>(),
        input_permutation.data_ptr<int32_t>(), output_permutation.data_ptr<int32_t>(), static_cast<int>(topk_length),
        static_cast<int>(topk_ids.size(1)), static_cast<int>(num_experts), static_cast<int>(n), static_cast<int>(k));
    return {expert_offsets, problem_sizes1, problem_sizes2, input_permutation, output_permutation};
}

// out[r, :] = (a[r, :] . b[e(r)]^T) * a_scales[r] * b_scales[e(r), :] for the rows r of each expert group.
// a: [M, K] FP8, b: [E, N, K] FP8, a_scales: [M] or [1] FP32, b_scales: [E, N] or [E] FP32, out: [M, N] BF16.
void moe_mm(at::Tensor& out, at::Tensor const& a, at::Tensor const& b, at::Tensor const& a_scales,
    at::Tensor const& b_scales, at::Tensor const& expert_offsets, at::Tensor const& problem_sizes,
    at::Tensor const& a_strides, at::Tensor const& b_strides, at::Tensor const& c_strides, bool per_act_token,
    bool per_out_ch)
{
    TORCH_CHECK(a.scalar_type() == at::kFloat8_e4m3fn && b.scalar_type() == at::kFloat8_e4m3fn);
    TORCH_CHECK(a_scales.scalar_type() == at::kFloat && b_scales.scalar_type() == at::kFloat);
    TORCH_CHECK(expert_offsets.scalar_type() == at::kLong);
    TORCH_CHECK(a.size(0) > 0, "No input rows.");
    c10::cuda::CUDAGuard guard(a.device());
    if (out.scalar_type() == at::kBFloat16)
    {
        run_cutlass_moe_mm_sm90<cutlass::float_e4m3_t, cutlass::bfloat16_t>(out, a, b, a_scales, b_scales,
            expert_offsets, problem_sizes, a_strides, b_strides, c_strides, per_act_token, per_out_ch);
    }
    else
    {
        TORCH_CHECK(out.scalar_type() == at::kHalf, "out must be bfloat16 or float16");
        run_cutlass_moe_mm_sm90<cutlass::float_e4m3_t, cutlass::half_t>(out, a, b, a_scales, b_scales, expert_offsets,
            problem_sizes, a_strides, b_strides, c_strides, per_act_token, per_out_ch);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("get_moe_mm_data", &get_moe_mm_data, "Per-expert problem sizes, offsets and permutations");
    m.def("moe_mm", &moe_mm, "SM90 FP8 grouped GEMM with per-token / per-channel scales");
}
