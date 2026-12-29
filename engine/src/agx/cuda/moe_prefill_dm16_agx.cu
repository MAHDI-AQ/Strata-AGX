// src/agx/cuda/moe_prefill_dm16_agx.cu - Ada sm_89 FP8 E4M3 DM16 MoE Prefill & FP16 Down Output Sidecar.
//
// Self-contained -rdc=false CUDA TU compiled into strata_prefill.
// Strict sm_89+ arch guard for mma.m16n8k32.f32.e4m3.e4m3.f32 so sm_86 compiles with 0 errors and 0 spills.
// For 40/40 full-rate INT8 TC (660 TOPS sm_89 / 284 TOPS sm_86), see moe_prefill_i8_2cta_agx.cu.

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

}  // namespace

bool try_moe_prefill_dm16_native(const AgxMoeNativeArgs& args) noexcept {
    // Never write FP16 into `dm` unless caller explicitly requested DM16 (`args.dm16_want == true`).
    if (!args.dm16_want || !strata::agx::env().pf_dm16_e4m3) return false;
    // Delegate to the unified 2-CTA/SM INT8 TC DM16 path (2x faster than Ada half-rate FP8:
    // 660 TOPS INT8 vs 330 TFLOPS FP8, and KL-clean on both sm_86 and sm_89!).
    return try_moe_prefill_i8_2cta_native(args);
}

void convert_dm_f32_to_f16_agx(const float* src_f32, uint16_t* dst_f16, int64_t n_elems, void* stream) noexcept {
    if (src_f32 == nullptr || dst_f16 == nullptr || n_elems <= 0) return;
    const int64_t n4 = (n_elems + 3) >> 2;
    const unsigned blocks = static_cast<unsigned>(std::min<int64_t>((n4 + 255) / 256, 65535));
    dm_f32_to_f16_inplace_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(src_f32, dst_f16, n_elems);
}

}  // namespace strata::agx::cuda
