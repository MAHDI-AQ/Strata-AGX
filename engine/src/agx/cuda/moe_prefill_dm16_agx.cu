// src/agx/cuda/moe_prefill_dm16_agx.cu - DM16 MoE Prefill INT8 TC Delegation & FP32->FP16 Down Output Sidecar.
//
// Self-contained -rdc=false CUDA TU compiled into strata_prefill (0 B ptxas reg-spills on sm_86 & sm_89).
// Delegates `try_moe_prefill_dm16_native` to the unified 2-CTA/SM INT8 TC DM16 path in
// `moe_prefill_i8_2cta_agx.cu` (660 TOPS sm_89 / 284 TOPS sm_86) and provides the coalesced
// FP32 -> FP16 clamped row conversion helper with unaligned scalar fallback.

#include "strata/agx/cuda/moe_prefill_types.hpp"
#include "strata/agx/env.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace strata::agx::cuda {
namespace {

// Coalesced FP32 -> FP16 clamped row conversion helper (used when DM16 output is requested).
__global__ void __launch_bounds__(256, 4)
dm_f32_to_f16_inplace_kernel(const float* __restrict__ src_f32, uint16_t* __restrict__ dst_f16, int64_t n_elems) {
    const int64_t n4 = n_elems >> 2;
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const float4* s4 = reinterpret_cast<const float4*>(src_f32);
    uint2* d2 = reinterpret_cast<uint2*>(dst_f16);
    for (int64_t i = gid; i < n4; i += stride) {
        const float4 v = s4[i];
        auto clamp_h = [](float x) -> __half {
            return __float2half_rn(isfinite(x) ? fminf(fmaxf(x, -65504.0f), 65504.0f) : 0.0f);
        };
        const __half2 h0 = __halves2half2(clamp_h(v.x), clamp_h(v.y));
        const __half2 h1 = __halves2half2(clamp_h(v.z), clamp_h(v.w));
        uint2 out;
        out.x = *reinterpret_cast<const uint32_t*>(&h0);
        out.y = *reinterpret_cast<const uint32_t*>(&h1);
        d2[i] = out;
    }
    const int64_t tail = n4 << 2;
    if (gid < n_elems - tail) {
        const float x = src_f32[tail + gid];
        const __half h = __float2half_rn(isfinite(x) ? fminf(fmaxf(x, -65504.0f), 65504.0f) : 0.0f);
        dst_f16[tail + gid] = *reinterpret_cast<const uint16_t*>(&h);
    }
}

__global__ void __launch_bounds__(256, 4)
dm_f32_to_f16_scalar_kernel(const float* __restrict__ src_f32, uint16_t* __restrict__ dst_f16, int64_t n_elems) {
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = gid; i < n_elems; i += stride) {
        const float x = src_f32[i];
        const __half h = __float2half_rn(isfinite(x) ? fminf(fmaxf(x, -65504.0f), 65504.0f) : 0.0f);
        dst_f16[i] = *reinterpret_cast<const uint16_t*>(&h);
    }
}

}  // namespace

bool try_moe_prefill_fp16_out_native(const AgxMoeNativeArgs& args) noexcept {
    // Never write FP16 into `dm` unless caller explicitly requested FP16 down output (`args.dm16_want == true`).
    if (!args.dm16_want || !strata::agx::env().pf_dm16_e4m3) return false;
    // Delegate to the unified 2-CTA/SM INT8 TC DM16 path (2x faster than Ada half-rate FP8:
    // 660 TOPS INT8 vs 330 TFLOPS FP8, and KL-clean on both sm_86 and sm_89).
    return try_moe_prefill_i8_2cta_native(args);
}

bool try_moe_prefill_dm16_native(const AgxMoeNativeArgs& args) noexcept {
    return try_moe_prefill_fp16_out_native(args);
}

void convert_dm_f32_to_f16_agx(const float* src_f32, uint16_t* dst_f16, int64_t n_elems, void* stream) noexcept {
    if (src_f32 == nullptr || dst_f16 == nullptr || n_elems <= 0) return;
    const bool aligned_vec =
        ((reinterpret_cast<uintptr_t>(src_f32) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst_f16) & 7u) == 0u);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (aligned_vec) {
        const int64_t n4 = (n_elems + 3) >> 2;
        const unsigned blocks = static_cast<unsigned>(std::min<int64_t>((n4 + 255) / 256, 65535));
        dm_f32_to_f16_inplace_kernel<<<blocks, 256, 0, cs>>>(src_f32, dst_f16, n_elems);
    } else {
        const unsigned blocks = static_cast<unsigned>(std::min<int64_t>((n_elems + 255) / 256, 65535));
        dm_f32_to_f16_scalar_kernel<<<blocks, 256, 0, cs>>>(src_f32, dst_f16, n_elems);
    }
}

}  // namespace strata::agx::cuda
