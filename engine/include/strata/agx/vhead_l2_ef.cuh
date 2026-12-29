#pragma once
// include/strata/agx/vhead_l2_ef.cuh - Streaming L2::evict_first read-only weight loads for vhead_bitplane.cu.
//
// Uses legal sm_80+ PTX `createpolicy.fractional.L2::evict_first.b64` + `ld.global.nc.L2::cache_hint`
// (strictly regular `ld.global.nc`, ZERO `cp.async` cache_hint, ZERO `.L1::no_allocate`, 0.0-ULP)
// so streaming ~290 MB bit-plane LM-head weights do not evict hot decode weights/KV from GPU L2.

#include <cstdint>

namespace strata::agx {

__device__ __forceinline__ uint64_t vhead_l2_ef_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(__HIPCC__)
    uint64_t pol = 0ull;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint2 vhead_ldg_ef_u2(const uint2* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(__HIPCC__)
    uint2 v;
    asm volatile("ld.global.nc.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
#else
    (void) pol;
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint16_t vhead_ldg_ef_u16(const uint16_t* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(__HIPCC__)
    uint16_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;"
                 : "=h"(v) : "l"(p), "l"(pol));
    return v;
#else
    (void) pol;
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint4 vhead_ldg_ef_u4(const uint4* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(__HIPCC__)
    uint4 v;
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
#else
    (void) pol;
    return __ldg(p);
#endif
}

}  // namespace strata::agx
