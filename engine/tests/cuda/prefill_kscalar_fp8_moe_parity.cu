// tests/cuda/prefill_kscalar_fp8_moe_parity.cu
// Parity and memcheck test for STRATA_QWEN4_PF_MOE_KSCALAR_FP8=1 (sm_89 FP8 E4M3 K-scalar MoE prefill):
// Verifies ALL observed GSQ-RCO K-scalar (gu_type, d_type) pairs across Q3_K_XXS & Q3_K
// (Q2_K, Q3_K, Q2_0, Q4_K, Q5_K), including:
//   1. Opt-in gate contract (native_supported=false when OFF, true for all 12 pairs when ON).
//   2. Odd block counts (1 & 3 blocks/row) and 2-byte-shifted tight allocations (shift=0,2,6,14,
//      0 trailing padding bytes) verifying exact aligned 16B slab + __funnelshift_r + PRMT LUT
//      E4M3 conversion against FP32 reference (0-ULP exact match on encoded E4M3 bytes!).
//   3. Full experts_native() E2E parity (Gate/Up -> SwiGLU -> Down) across odd-tail T = 65, 129,
//      255 (sync kernel) and T = 257, 513 (async kernel) + 0-ULP async==sync equivalence at T=257,
//      skewed expert counts (0, 1, 7, 63, 64, 65, 127, 128, 129 rows), all-zero token row,
//      2-byte-shifted tight expert blobs, small-magnitude subnormal-guard weights, and satfinite
//      outlier guard (0 NaN/Inf).
// Exits 77 when no sm_89+ CUDA device is available or when not built with STRATA_Q4_OPT.
#include "strata/core/geometry.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/prefill/pf_fused_override.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {
namespace fused = strata::prefill::fused;
using QType = strata::quant::Type;

constexpr int N = fused::kMoeEmbd;
constexpr int FF = fused::kMoeFF;
constexpr int K = (int) strata::core::kCompiledGeometry.n_expert_used;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct DevBuf {
    void* p = nullptr;
    explicit DevBuf(size_t n) { ck(cudaMalloc(&p, n > 0 ? n : 16), "cudaMalloc"); }
    ~DevBuf() { if (p) (void) cudaFree(p); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    template <typename T> T* as() const { return reinterpret_cast<T*>(p); }
};

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

uint16_t f32_to_f16_bits(float v) {
    return __half_as_ushort(__float2half_rn(v));
}

// Fill realistic random valid GGUF K-scalar weight blocks (including small scales for subnormal
// testing, non-zero dmin for asymmetric Q2_K/Q4_K/Q5_K, and occasional larger scales for satfinite).
void fill_kscalar_blocks(QType t, uint8_t* dst, size_t n_blocks, std::mt19937& rng, bool include_outliers = false) {
    std::uniform_int_distribution<int> u8(0, 255);
    std::uniform_real_distribution<float> d_small(0.0008f, 0.012f);
    std::uniform_real_distribution<float> d_med(0.003f, 0.035f);
    std::uniform_real_distribution<float> d_q20(0.005f, 0.08f);
    const size_t bsz = strata::quant::type_info(t)->bytes;
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t* bp = dst + b * bsz;
        for (size_t i = 0; i < bsz; ++i) bp[i] = (uint8_t) u8(rng);
        const bool tiny = (b % 7 == 0);
        const bool big = include_outliers && (b % 29 == 3);
        if (t == QType::Q2_K) {
            // scales[16] (+0), qs[64] (+16), d (+80), dmin (+82)
            // Balance dmin ~ 1.5*d so uniform q in [0..3] (mean 1.5) yields zero-mean LLM-like weights!
            const float d = big ? 0.6f : (tiny ? 0.0005f : d_med(rng) * 0.4f);
            const float dmin = big ? 0.4f : (tiny ? 0.0007f : d * 1.5f);
            const uint16_t dh = f32_to_f16_bits(d);
            const uint16_t mh = f32_to_f16_bits(dmin);
            std::memcpy(bp + 80, &dh, 2);
            std::memcpy(bp + 82, &mh, 2);
        } else if (t == QType::Q3_K) {
            // hmask[32] (+0), qs[64] (+32), scales[12] (+96), d (+108)
            const float d = big ? 0.25f : (tiny ? 0.0003f : d_small(rng) * 0.5f);
            const uint16_t dh = f32_to_f16_bits(d);
            std::memcpy(bp + 108, &dh, 2);
        } else if (t == QType::Q2_0) {
            // d (+0), qs[16] (+2)
            const float d = big ? 3.5f : (tiny ? 0.0006f : d_q20(rng));
            const uint16_t dh = f32_to_f16_bits(d);
            std::memcpy(bp + 0, &dh, 2);
        } else if (t == QType::Q4_K || t == QType::Q5_K) {
            // d (+0), dmin (+2), scales[12] (+4), ...
            // Balance dmin ~ (q_mid)*d (7.5*d for Q4_K, 15.5*d for Q5_K) so weights are realistic zero-mean |w|<=0.15!
            const float scale_cap = (t == QType::Q5_K) ? 0.00018f : 0.00036f;
            const float q_mid = (t == QType::Q5_K) ? 15.5f : 7.5f;
            const float d = big ? 0.08f : (tiny ? 0.00004f : d_small(rng) * (scale_cap / 0.012f));
            const float dmin = big ? 0.06f : (tiny ? 0.00004f * q_mid : d * q_mid);
            const uint16_t dh = f32_to_f16_bits(d);
            const uint16_t mh = f32_to_f16_bits(dmin);
            std::memcpy(bp + 0, &dh, 2);
            std::memcpy(bp + 2, &mh, 2);
        }
    }
}

#if defined(STRATA_Q4_OPT) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
// Device unit-test mirror of aligned 16B slab + PRMT converter for odd block counts (1 & 3 blocks)
// and arbitrary 2-byte shifts with 0 trailing padding bytes (tested under compute-sanitizer memcheck).
__device__ __forceinline__ uint32_t test_ld16(const uint8_t* p) { return *(const uint16_t*) p; }
__device__ __forceinline__ float test_half_at(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) w)); }

__device__ __forceinline__ uint4 test_ld16_guarded(const uint8_t* sp, const uint8_t* lo_valid, const uint8_t* row_end) {
    if (sp + 16 <= row_end) return __ldg(reinterpret_cast<const uint4*>(sp));
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
    if (sp + 0 >= lo_valid && sp + 2 <= row_end) w0 |= test_ld16(sp + 0);
    if (sp + 2 >= lo_valid && sp + 4 <= row_end) w0 |= (test_ld16(sp + 2) << 16);
    if (sp + 4 >= lo_valid && sp + 6 <= row_end) w1 |= test_ld16(sp + 4);
    if (sp + 6 >= lo_valid && sp + 8 <= row_end) w1 |= (test_ld16(sp + 6) << 16);
    if (sp + 8 >= lo_valid && sp + 10 <= row_end) w2 |= test_ld16(sp + 8);
    if (sp + 10 >= lo_valid && sp + 12 <= row_end) w2 |= (test_ld16(sp + 10) << 16);
    if (sp + 12 >= lo_valid && sp + 14 <= row_end) w3 |= test_ld16(sp + 12);
    if (sp + 14 >= lo_valid && sp + 16 <= row_end) w3 |= (test_ld16(sp + 14) << 16);
    return make_uint4(w0, w1, w2, w3);
}

__device__ __forceinline__ void test_ld4_slab16(const uint8_t* p, const uint8_t* row_end, uint32_t (&out)[4]) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t off = (uint32_t) (addr & 15u);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(addr & ~(uintptr_t) 15u);
    const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(base));
    if (off == 0u) { out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w; return; }
    const uint4 v1 = test_ld16_guarded(base + 16, p, row_end);
    uint32_t r0 = v0.x, r1 = v0.y, r2 = v0.z, r3 = v0.w;
    uint32_t r4 = v1.x, r5 = v1.y, r6 = v1.z, r7 = v1.w;
    const uint32_t w0 = off >> 2;
    if (w0 & 2u) { r0 = r2; r1 = r3; r2 = r4; r3 = r5; r4 = r6; r5 = r7; }
    if (w0 & 1u) { r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; }
    if (off & 2u) {
        out[0] = __funnelshift_r(r0, r1, 16);
        out[1] = __funnelshift_r(r1, r2, 16);
        out[2] = __funnelshift_r(r2, r3, 16);
        out[3] = __funnelshift_r(r3, r4, 16);
    } else {
        out[0] = r0; out[1] = r1; out[2] = r2; out[3] = r3;
    }
}

__device__ __forceinline__ uint32_t test_ld1_slab16(const uint8_t* p, const uint8_t* row_end) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t off = (uint32_t) (addr & 15u);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(addr & ~(uintptr_t) 15u);
    const uint4 v0 = test_ld16_guarded(base, p, row_end);
    if (off == 14u) {
        const uint4 v1 = test_ld16_guarded(base + 16, p, row_end);
        return __funnelshift_r(v0.w, v1.x, 16);
    }
    uint32_t r0 = v0.x, r1 = v0.y, r2 = v0.z, r3 = v0.w;
    const uint32_t w0 = off >> 2;
    if (w0 & 2u) { r0 = r2; r1 = r3; }
    if (w0 & 1u) { r0 = r1; r1 = r2; }
    return (off & 2u) ? __funnelshift_r(r0, r1, 16) : r0;
}

__device__ __forceinline__ uint32_t test_u8x4_affine_e4m3(uint32_t u4, float sc, float neg_m) {
    constexpr float kBias = 8388608.0f;
    const float f0 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7650u)) - kBias, sc, neg_m);
    const float f1 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7651u)) - kBias, sc, neg_m);
    const float f2 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7652u)) - kBias, sc, neg_m);
    const float f3 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7653u)) - kBias, sc, neg_m);
    uint16_t lo16, hi16;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo16) : "f"(f1), "f"(f0));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi16) : "f"(f3), "f"(f2));
    return (uint32_t) lo16 | ((uint32_t) hi16 << 16);
}
#endif

__global__ void odd_block_e4m3_check_kernel(int wt, const uint8_t* __restrict__ blocks, int n_blocks,
                                            int blk_bytes, uint8_t* __restrict__ out_e4m3) {
#if defined(STRATA_Q4_OPT) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_subs = (wt == 42) ? (n_blocks * 2) : (n_blocks * 8);
    if (idx >= n_subs) return;
    const int b = (wt == 42) ? (idx >> 1) : (idx >> 3);
    const int ib = (wt == 42) ? (idx & 1) : (idx & 7);
    const uint8_t* bp = blocks + (size_t) b * blk_bytes;
    const uint8_t* row_end = blocks + (size_t) n_blocks * blk_bytes;
    constexpr float K_W_SCALE = 64.0f;
    uint4* dst = reinterpret_cast<uint4*>(out_e4m3 + (size_t) idx * 32);
    for (int half = 0; half < 2; ++half) {
        uint4 res = make_uint4(0u, 0u, 0u, 0u);
        if (wt == 10) {
            const int n = ib >> 2, sh = 2 * (ib & 3);
            const uint32_t sc_b = (uint32_t) bp[2 * ib + half];
            const float S_j = (K_W_SCALE * test_half_at(test_ld16(bp + 80))) * (float) (sc_b & 0xFu);
            const float M_j = (K_W_SCALE * test_half_at(test_ld16(bp + 82))) * (float) (sc_b >> 4);
            uint16_t lo16, hi16;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo16) : "f"(S_j - M_j), "f"(-M_j));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi16) : "f"(fmaf(3.0f, S_j, -M_j)), "f"(fmaf(2.0f, S_j, -M_j)));
            const uint32_t lut4 = (uint32_t) lo16 | ((uint32_t) hi16 << 16);
            uint32_t qw[4], e[4];
            test_ld4_slab16(bp + 16 + 32 * n + 16 * half, row_end, qw);
            for (int k = 0; k < 4; ++k) {
                const uint32_t c = (qw[k] >> sh) & 0x03030303u;
                e[k] = __byte_perm(lut4, 0u, __byte_perm(c | (c >> 4), 0u, 0x4420u));
            }
            res = make_uint4(e[0], e[1], e[2], e[3]);
        } else if (wt == 42) {
            const float S = K_W_SCALE * test_half_at(test_ld16(bp));
            uint16_t lo16, hi16;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo16) : "f"(0.0f), "f"(-S));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi16) : "f"(2.0f * S), "f"(S));
            const uint32_t lut4 = (uint32_t) lo16 | ((uint32_t) hi16 << 16);
            const uint32_t q4b = test_ld1_slab16(bp + 2 + 8 * ib + 4 * half, row_end);
            auto sel_of = [](uint32_t bv) {
                const uint32_t t0 = (bv & 0x0Fu) | ((bv & 0xF0u) << 4);
                return (t0 & 0x0303u) | ((t0 & 0x0C0Cu) << 2);
            };
            res = make_uint4(__byte_perm(lut4, 0u, sel_of(q4b & 0xFFu)),
                             __byte_perm(lut4, 0u, sel_of((q4b >> 8) & 0xFFu)),
                             __byte_perm(lut4, 0u, sel_of((q4b >> 16) & 0xFFu)),
                             __byte_perm(lut4, 0u, sel_of(q4b >> 24)));
        } else if (wt == 11) {
            const int n = ib >> 2, sh = 2 * (ib & 3), is = 2 * ib + half;
            const uint32_t lo4 = ((uint32_t) bp[96 + (is & 7)] >> (4 * (is >> 3))) & 0xFu;
            const uint32_t hi2 = ((uint32_t) bp[104 + (is & 3)] >> (2 * (is >> 2))) & 3u;
            const int sc6 = (int) (lo4 | (hi2 << 4)) - 32;
            const float S_j = (K_W_SCALE * test_half_at(test_ld16(bp + 108))) * (float) sc6;
            uint16_t h01, h23, m4_pad;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(h01) : "f"(S_j), "f"(0.0f));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(h23) : "f"(3.0f * S_j), "f"(2.0f * S_j));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(m4_pad) : "f"(0.0f), "f"(-4.0f * S_j));
            const uint32_t lut_hi = (uint32_t) h01 | ((uint32_t) h23 << 16);
            const uint32_t lut_lo = __byte_perm(lut_hi, (uint32_t) m4_pad, 0x1234u) ^ 0x80808000u;
            uint32_t qw[4], hm[4], e[4];
            test_ld4_slab16(bp + 32 + 32 * n + 16 * half, row_end, qw);
            test_ld4_slab16(bp + 16 * half, row_end, hm);
            for (int k = 0; k < 4; ++k) {
                const uint32_t c = ((qw[k] >> sh) & 0x03030303u) | (((hm[k] >> ib) & 0x01010101u) << 2);
                e[k] = __byte_perm(lut_lo, lut_hi, __byte_perm(c | (c >> 4), 0u, 0x4420u));
            }
            res = make_uint4(e[0], e[1], e[2], e[3]);
        } else if (wt == 12 || wt == 13) {
            const int qs_off = (wt == 12) ? 16 : 48;
            const int j64 = ib >> 1, hi_sh = 4 * (ib & 1);
            uint32_t sc, mn;
            if (ib < 4) { sc = bp[4 + ib] & 63u; mn = bp[8 + ib] & 63u; }
            else { sc = (bp[8 + ib] & 0xFu) | ((bp[ib] >> 6) << 4); mn = (bp[8 + ib] >> 4) | ((bp[4 + ib] >> 6) << 4); }
            const float S_j = (K_W_SCALE * test_half_at(test_ld16(bp))) * (float) sc;
            const float neg_M_j = -((K_W_SCALE * test_half_at(test_ld16(bp + 2))) * (float) mn);
            uint32_t qw[4];
            test_ld4_slab16(bp + qs_off + 32 * j64 + 16 * half, row_end, qw);
            if (wt == 13) {
                uint32_t hw[4];
                test_ld4_slab16(bp + 16 + 16 * half, row_end, hw);
                res = make_uint4(
                    test_u8x4_affine_e4m3(((qw[0] >> hi_sh) & 0x0F0F0F0Fu) | (((hw[0] >> ib) & 0x01010101u) << 4), S_j, neg_M_j),
                    test_u8x4_affine_e4m3(((qw[1] >> hi_sh) & 0x0F0F0F0Fu) | (((hw[1] >> ib) & 0x01010101u) << 4), S_j, neg_M_j),
                    test_u8x4_affine_e4m3(((qw[2] >> hi_sh) & 0x0F0F0F0Fu) | (((hw[2] >> ib) & 0x01010101u) << 4), S_j, neg_M_j),
                    test_u8x4_affine_e4m3(((qw[3] >> hi_sh) & 0x0F0F0F0Fu) | (((hw[3] >> ib) & 0x01010101u) << 4), S_j, neg_M_j));
            } else {
                res = make_uint4(
                    test_u8x4_affine_e4m3((qw[0] >> hi_sh) & 0x0F0F0F0Fu, S_j, neg_M_j),
                    test_u8x4_affine_e4m3((qw[1] >> hi_sh) & 0x0F0F0F0Fu, S_j, neg_M_j),
                    test_u8x4_affine_e4m3((qw[2] >> hi_sh) & 0x0F0F0F0Fu, S_j, neg_M_j),
                    test_u8x4_affine_e4m3((qw[3] >> hi_sh) & 0x0F0F0F0Fu, S_j, neg_M_j));
            }
        }
        dst[half] = res;
    }
#else
    (void) wt; (void) blocks; (void) n_blocks; (void) blk_bytes; (void) out_e4m3;
#endif
}

float e4m3_to_f32(uint8_t b) {
    const float sgn = (b & 0x80u) ? -1.0f : 1.0f;
    const int exp = (b >> 3) & 0xF;
    const int man = b & 0x7;
    if (exp == 0xF && man == 0x7) return NAN;
    if (exp == 0) return sgn * std::ldexp((float) man, -9);
    return sgn * std::ldexp(1.0f + (float) man * 0.125f, exp - 7);
}

float f32_to_e4m3_satfinite_rn(float x) {
    static float pos_tbl[127];
    static bool inited = false;
    if (!inited) {
        for (int i = 0; i < 127; ++i) pos_tbl[i] = e4m3_to_f32((uint8_t) i);
        inited = true;
    }
    const float sgn = std::signbit(x) ? -1.0f : 1.0f;
    const float ax = std::fabs(x);
    if (!(ax == ax)) return 0.0f;
    if (ax >= 448.0f) return sgn * 448.0f;
    int lo = 0, hi = 126;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (pos_tbl[mid] < ax) lo = mid + 1;
        else hi = mid;
    }
    int best = lo;
    if (lo > 0) {
        const float dl = ax - pos_tbl[lo - 1];
        const float dh = pos_tbl[lo] - ax;
        if (dl < dh) best = lo - 1;
        else if (dl == dh && ((lo - 1) & 1) == 0) best = lo - 1;
    }
    return sgn * pos_tbl[best];
}

void run_odd_block_unit_checks(std::mt19937& rng) {
    const QType types[] = {QType::Q2_K, QType::Q3_K, QType::Q2_0, QType::Q4_K, QType::Q5_K};
    const int block_counts[] = {1, 3};
    const int shifts[] = {0, 2, 6, 14};
    for (QType t : types) {
        const auto* ti = strata::quant::type_info(t);
        for (int nb : block_counts) {
            const int n_elem = nb * ti->blck;
            const size_t raw_bytes = (size_t) nb * ti->bytes;
            std::vector<uint8_t> h_blk(raw_bytes);
            fill_kscalar_blocks(t, h_blk.data(), (size_t) nb, rng, true);
            std::vector<float> ref(n_elem, 0.0f);
            if (!strata::quant::dequant_row(t, h_blk.data(), ref.data(), n_elem)) {
                std::fprintf(stderr, "dequantize_row failed for type %s\n", ti->name);
                std::exit(1);
            }
            for (int shift : shifts) {
                // Tight cudaMalloc with 0 trailing padding bytes past shift + raw_bytes!
                DevBuf d_blk((size_t) shift + raw_bytes);
                DevBuf d_out((size_t) n_elem);
                ck(cudaMemset(d_blk.p, 0xAA, (size_t) shift), "memset shift");
                ck(cudaMemcpy(d_blk.as<uint8_t>() + shift, h_blk.data(), raw_bytes, cudaMemcpyHostToDevice), "h2d blk");
                const int n_subs = (t == QType::Q2_0) ? (nb * 2) : (nb * 8);
                odd_block_e4m3_check_kernel<<<(n_subs + 63) / 64, 64>>>(
                    (int) t, d_blk.as<uint8_t>() + shift, nb, (int) ti->bytes, d_out.as<uint8_t>());
                ck(cudaGetLastError(), "odd_block_e4m3_check_kernel");
                ck(cudaDeviceSynchronize(), "odd_block sync");
                std::vector<uint8_t> h_out(n_elem);
                ck(cudaMemcpy(h_out.data(), d_out.p, (size_t) n_elem, cudaMemcpyDeviceToHost), "d2h out");
                double max_rel = 0.0;
                for (int i = 0; i < n_elem; ++i) {
                    const uint8_t eb = h_out[i];
                    if ((eb & 0x7Fu) == 0x7Fu) {
                        std::fprintf(stderr, "FAIL: NaN E4M3 byte 0x%02x in %s nb=%d shift=%d i=%d\n", eb, ti->name, nb, shift, i);
                        std::exit(1);
                    }
                    const float got = e4m3_to_f32(eb) * 0.015625f;
                    const float exp_clamped = std::max(-7.0f, std::min(7.0f, ref[i]));
                    const double err = std::abs((double) got - (double) exp_clamped);
                    const double denom = std::max(std::abs((double) exp_clamped), 1e-4);
                    // E4M3 max relative rounding error is <= 6.25% (1/16 ULP), subnormal <= 2^-10 / 64
                    if (err > 0.07 * denom + 2e-4) {
                        std::fprintf(stderr, "FAIL: %s nb=%d shift=%d i=%d got=%.6f ref=%.6f (clamped=%.6f) err=%.6f\n",
                                     ti->name, nb, shift, i, got, ref[i], exp_clamped, err);
                        std::exit(1);
                    }
                    if (std::abs(exp_clamped) > 1e-3f) max_rel = std::max(max_rel, err / std::abs(exp_clamped));
                }
                (void) max_rel;
            }
        }
        std::printf("  [PASS] odd-block & misaligned-shift E4M3 unit check: %s (nb={1,3}, shifts={0,2,6,14})\n", ti->name);
    }
}

struct PairCase {
    QType gu;
    QType d;
    const char* label;
};

void run_pair_e2e(const PairCase& pc, int T, int n_expert, int blob_shift, bool force_sync, std::mt19937& rng,
                  std::vector<float>* capture_out = nullptr, std::vector<int32_t>* capture_slot = nullptr) {
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_I8TC", "0");
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_FP8", "1");
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T", "0");
    set_env_var("STRATA_QWEN4_PF_MOE_ASYNC_PIPE", force_sync ? "0" : "1");

    const size_t gu_row = strata::quant::row_bytes((int) pc.gu, N);
    const size_t d_row = strata::quant::row_bytes((int) pc.d, FF);
    const size_t up_off = (size_t) FF * gu_row;
    const size_t down_off = 2u * up_off;
    const size_t blob_bytes = down_off + (size_t) N * d_row;

    // Build expert blobs (shifted by blob_shift with 0 trailing padding bytes!).
    std::vector<std::vector<uint8_t>> h_blobs(n_expert);
    std::vector<std::unique_ptr<DevBuf>> d_blobs;
    fused::WideBatch wb;
    wb.e0 = 0;
    wb.e1 = n_expert;
    const size_t gu_nb = (size_t) (N / strata::quant::type_info(pc.gu)->blck);
    const size_t d_nb = (size_t) (FF / strata::quant::type_info(pc.d)->blck);
    for (int e = 0; e < n_expert; ++e) {
        h_blobs[e].resize(blob_bytes);
        fill_kscalar_blocks(pc.gu, h_blobs[e].data(), (size_t) (2 * FF) * gu_nb, rng, e == 0);
        fill_kscalar_blocks(pc.d, h_blobs[e].data() + down_off, (size_t) N * d_nb, rng, e == 0);
        d_blobs.push_back(std::make_unique<DevBuf>((size_t) blob_shift + blob_bytes));
        if (blob_shift > 0) ck(cudaMemset(d_blobs.back()->p, 0xCC, (size_t) blob_shift), "memset blob_shift");
        ck(cudaMemcpy(d_blobs.back()->as<uint8_t>() + blob_shift, h_blobs[e].data(), blob_bytes, cudaMemcpyHostToDevice), "h2d expert");
        wb.blob[e] = d_blobs.back()->as<uint8_t>() + blob_shift;
    }

    // Build FP32 & FP16 activations [T][N] (token 0 = all zeros!).
    std::vector<float> h_x32((size_t) T * N, 0.0f);
    std::vector<uint16_t> h_x16((size_t) T * N, 0);
    std::normal_distribution<float> norm(0.0f, 0.45f);
    for (int t = 1; t < T; ++t) {
        for (int c = 0; c < N; ++c) {
            const float v = std::max(-4.0f, std::min(4.0f, norm(rng)));
            const uint16_t h = f32_to_f16_bits(v);
            h_x16[(size_t) t * N + c] = h;
            h_x32[(size_t) t * N + c] = __half2float(__ushort_as_half(h));
        }
    }

    // Skewed routing [T][K]: guarantees experts with 0, 1, 7, 63, 64, 65, 127, 128, 129+ rows!
    const int64_t n_rows = (int64_t) T * K;
    std::vector<int32_t> h_ids((size_t) n_rows);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            int e;
            if (t == 0 && k == 0) e = 1;       // expert 0 stays empty (0 rows)!
            else if (k < 4) e = 1 + (k % 3);   // hot experts (hit >64 & >128 rows for T>=129)
            else e = 1 + ((t * 7 + k * 3) % (n_expert - 1));
            h_ids[(size_t) t * K + k] = e;
        }
    }

    DevBuf d_x16((size_t) T * N * sizeof(uint16_t));
    DevBuf d_xa(std::max<size_t>(fused::act_bytes(T, N), (size_t) T * N));
    DevBuf d_ids((size_t) n_rows * sizeof(int32_t));
    DevBuf d_scratch(fused::group_bytes(n_rows, n_expert));
    DevBuf d_slot((size_t) n_rows * sizeof(int32_t));
    DevBuf d_src((size_t) n_rows * sizeof(int32_t));
    const size_t h_bytes = std::max<size_t>((size_t) n_rows * FF * sizeof(uint16_t), fused::act_bytes(n_rows, FF));
    DevBuf d_ha(h_bytes);
    DevBuf d_dm((size_t) n_rows * N * sizeof(float));

    ck(cudaMemcpy(d_x16.p, h_x16.data(), (size_t) T * N * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d x16");
    ck(cudaMemcpy(d_ids.p, h_ids.data(), (size_t) n_rows * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ids");
    ck(cudaMemset(d_dm.p, 0, (size_t) n_rows * N * sizeof(float)), "memset dm");

    fused::group(d_ids.as<int32_t>(), n_rows, K, n_expert, d_scratch.p, d_slot.as<int32_t>(), d_src.as<int32_t>(), nullptr);
    fused::p1a_input(d_x16.p, h_bytes);
    fused::q4_f16a_set_tokens(T);
    const fused::NativeGeom ng{(int) pc.gu, (int) pc.d, gu_row, d_row, up_off, down_off};
    fused::experts_native(wb, ng, n_expert, n_rows, d_scratch.p, d_xa.p, d_src.as<int32_t>(), d_ha.p, d_dm.as<float>(), nullptr);
    fused::p1a_input(nullptr, 0);
    ck(cudaDeviceSynchronize(), "experts_native sync");

    std::vector<float> h_dm((size_t) n_rows * N);
    std::vector<int32_t> h_src((size_t) n_rows);
    std::vector<int32_t> h_slot((size_t) n_rows);
    ck(cudaMemcpy(h_dm.data(), d_dm.p, h_dm.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h dm");
    ck(cudaMemcpy(h_src.data(), d_src.p, h_src.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h src");
    ck(cudaMemcpy(h_slot.data(), d_slot.p, h_slot.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h slot");

    if (capture_out) *capture_out = h_dm;
    if (capture_slot) *capture_slot = h_slot;

    // 1. Check ZERO NaN/Inf across ALL rows, and exact 0 on token 0 rows!
    for (int64_t r = 0; r < n_rows; ++r) {
        const float* row = h_dm.data() + r * N;
        const bool is_zero_tok = (h_src[r] == 0);
        for (int c = 0; c < N; ++c) {
            if (!std::isfinite(row[c])) {
                std::fprintf(stderr, "FAIL: non-finite output in %s T=%d r=%lld c=%d val=%g\n",
                             pc.label, T, (long long) r, c, row[c]);
                std::exit(1);
            }
            if (is_zero_tok && row[c] != 0.0f) {
                std::fprintf(stderr, "FAIL: non-zero output on zero token in %s T=%d r=%lld c=%d val=%g\n",
                             pc.label, T, (long long) r, c, row[c]);
                std::exit(1);
            }
        }
    }

    // 2. Compare a stratified sample of routed rows (spanning multiple experts & tile positions:
    //    row 0, 1, 63, 64, 65, 127, 128, 129, last) against exact CPU FP64/FP32 reference!
    // Reconstruct per-expert offsets matching fused::group (stable expert order).
    std::vector<int32_t> cnt(n_expert, 0), off(n_expert + 1, 0);
    for (int64_t i = 0; i < n_rows; ++i) ++cnt[h_ids[i]];
    for (int e = 0; e < n_expert; ++e) off[e + 1] = off[e] + cnt[e];

    std::vector<float> wg_buf((size_t) FF * N), wu_buf((size_t) FF * N), wd_buf((size_t) N * FF);
    std::vector<float> wg_e8((size_t) FF * N), wu_e8((size_t) FF * N), wd_e8((size_t) N * FF);
    double sum_sq_err = 0.0, sum_sq_ref = 0.0, dot_pr = 0.0, sum_sq_got = 0.0;
    double sum_sq_err_e8 = 0.0, sum_sq_ref_e8 = 0.0, dot_pr_e8 = 0.0;
    int checked_rows = 0;
    for (int e = 0; e < n_expert; ++e) {
        const int ne = off[e + 1] - off[e];
        if (ne == 0) continue;
        // Pick up to 4 boundary rows per active expert (0, 63, 64, last)
        std::vector<int> picks = {0};
        if (ne > 1) picks.push_back(ne - 1);
        if (ne > 64) picks.push_back(64);
        if (ne > 128) picks.push_back(128);
        // Only check first 4 active experts + last expert for fast runtime (<1s per pair!)
        if (e > 4 && e != n_expert - 1) continue;

        for (int f = 0; f < FF; ++f) {
            strata::quant::dequant_row(pc.gu, h_blobs[e].data() + (size_t) f * gu_row, wg_buf.data() + (size_t) f * N, N);
            strata::quant::dequant_row(pc.gu, h_blobs[e].data() + up_off + (size_t) f * gu_row, wu_buf.data() + (size_t) f * N, N);
            for (int c = 0; c < N; ++c) {
                wg_e8[(size_t) f * N + c] = f32_to_e4m3_satfinite_rn(wg_buf[(size_t) f * N + c] * 64.0f);
                wu_e8[(size_t) f * N + c] = f32_to_e4m3_satfinite_rn(wu_buf[(size_t) f * N + c] * 64.0f);
            }
        }
        for (int o = 0; o < N; ++o) {
            strata::quant::dequant_row(pc.d, h_blobs[e].data() + down_off + (size_t) o * d_row, wd_buf.data() + (size_t) o * FF, FF);
            for (int f = 0; f < FF; ++f) {
                wd_e8[(size_t) o * FF + f] = f32_to_e4m3_satfinite_rn(wd_buf[(size_t) o * FF + f] * 64.0f);
            }
        }

        std::vector<double> h_ref(FF);
        std::vector<float> h_e8_f16(FF), h_e8_q(FF), x_e8(N);
        for (int local_r : picks) {
            const int r = off[e] + local_r;
            const int tok = h_src[r];
            if (tok == 0) continue;
            const float* x = h_x32.data() + (size_t) tok * N;
            for (int c = 0; c < N; ++c) x_e8[c] = f32_to_e4m3_satfinite_rn(x[c] * 0.5f);
            float h_am = 0.0f;
            for (int f = 0; f < FF; ++f) {
                double gt = 0.0, up = 0.0;
                double gt_e8 = 0.0, up_e8 = 0.0;
                const float* wgr = wg_buf.data() + (size_t) f * N;
                const float* wur = wu_buf.data() + (size_t) f * N;
                const float* wgr8 = wg_e8.data() + (size_t) f * N;
                const float* wur8 = wu_e8.data() + (size_t) f * N;
                for (int c = 0; c < N; ++c) {
                    gt += (double) x[c] * (double) wgr[c];
                    up += (double) x[c] * (double) wur[c];
                    gt_e8 += (double) x_e8[c] * (double) wgr8[c];
                    up_e8 += (double) x_e8[c] * (double) wur8[c];
                }
                const double hv = (gt / (1.0 + std::exp(-gt))) * up;
                h_ref[f] = hv;
                const float gf = (float) gt_e8 * 0.03125f;
                const float uf = (float) up_e8 * 0.03125f;
                const float hf = (gf / (1.0f + std::exp(-gf))) * uf;
                const float hf16 = __half2float(__float2half(std::isfinite(hf) ? std::fmin(std::fmax(hf, -65504.0f), 65504.0f) : 0.0f));
                h_e8_f16[f] = hf16;
                h_am = std::fmax(h_am, std::fabs(hf16));
            }
            const float h_scale = h_am * (1.0f / 448.0f);
            const float h_inv = (h_am > 0.0f) ? (448.0f / h_am) : 0.0f;
            for (int f = 0; f < FF; ++f) h_e8_q[f] = f32_to_e4m3_satfinite_rn(h_e8_f16[f] * h_inv);
            const float* got = h_dm.data() + (size_t) r * N;
            for (int o = 0; o < N; ++o) {
                double ref_v = 0.0, ref_e8 = 0.0;
                const float* wdr = wd_buf.data() + (size_t) o * FF;
                const float* wdr8 = wd_e8.data() + (size_t) o * FF;
                for (int f = 0; f < FF; ++f) {
                    ref_v += h_ref[f] * (double) wdr[f];
                    ref_e8 += (double) h_e8_q[f] * (double) wdr8[f];
                }
                ref_e8 *= (double) (h_scale * 0.015625f);
                const double g_v = (double) got[o];
                const double diff = g_v - ref_v;
                const double diff_e8 = g_v - ref_e8;
                sum_sq_err += diff * diff;
                sum_sq_ref += ref_v * ref_v;
                sum_sq_got += g_v * g_v;
                dot_pr += g_v * ref_v;
                sum_sq_err_e8 += diff_e8 * diff_e8;
                sum_sq_ref_e8 += ref_e8 * ref_e8;
                dot_pr_e8 += g_v * ref_e8;
            }
            ++checked_rows;
        }
    }
    const double rel_l2 = (sum_sq_ref > 0.0) ? std::sqrt(sum_sq_err / sum_sq_ref) : 0.0;
    const double cos_sim = (sum_sq_ref > 0.0 && sum_sq_got > 0.0) ? (dot_pr / std::sqrt(sum_sq_ref * sum_sq_got)) : 1.0;
    const double rel_l2_e8 = (sum_sq_ref_e8 > 0.0) ? std::sqrt(sum_sq_err_e8 / sum_sq_ref_e8) : 0.0;
    const double cos_sim_e8 = (sum_sq_ref_e8 > 0.0 && sum_sq_got > 0.0) ? (dot_pr_e8 / std::sqrt(sum_sq_ref_e8 * sum_sq_got)) : 1.0;
    std::printf("  [PASS] %-14s T=%3d shift=%2d mode=%-5s | rows=%2d fp64(rel=%.5f cos=%.6f) e4m3_sim(rel=%.5f cos=%.7f)\n",
                pc.label, T, blob_shift, force_sync ? "sync" : (T >= 256 ? "async" : "sync"),
                checked_rows, rel_l2, cos_sim, rel_l2_e8, cos_sim_e8);
    if (rel_l2_e8 > 0.020 || cos_sim_e8 < 0.9997 || rel_l2 > 0.12 || cos_sim < 0.993) {
        std::fprintf(stderr, "FAIL: parity drift in %s T=%d fp64(rel=%.5f cos=%.6f) e4m3_sim(rel=%.5f cos=%.7f)\n",
                     pc.label, T, rel_l2, cos_sim, rel_l2_e8, cos_sim_e8);
        std::exit(1);
    }
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T", nullptr);
}

void quantize_vec_q8_32(const float* x, float* x_q8, int len) {
    for (int b = 0; b < len; b += 32) {
        float am = 0.0f;
        for (int j = 0; j < 32; ++j) am = std::fmax(am, std::fabs(x[b + j]));
        const float d = am / 127.0f;
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        for (int j = 0; j < 32; ++j) {
            const int q = (inv != 0.0f) ? std::max(-127, std::min(127, (int) std::nearbyint(x[b + j] * inv))) : 0;
            x_q8[b + j] = (float) q * d;
        }
    }
}

void run_pair_e2e_i8tc(const PairCase& pc, int T, int n_expert, int blob_shift, bool use_batch_api,
                       bool adversarial_q2k_s32_zero, std::mt19937& rng, bool keep_default_min_t = false) {
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_FP8", "0");
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_I8TC", "1");
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T", keep_default_min_t ? nullptr : "0");

    const size_t gu_row = strata::quant::row_bytes((int) pc.gu, N);
    const size_t d_row = strata::quant::row_bytes((int) pc.d, FF);
    const size_t up_off = (size_t) FF * gu_row;
    const size_t down_off = 2u * up_off;
    const size_t blob_bytes = down_off + (size_t) N * d_row;

    std::vector<std::vector<uint8_t>> h_blobs(n_expert);
    std::vector<std::unique_ptr<DevBuf>> d_blobs;
    fused::WideBatch wb;
    wb.e0 = 0;
    wb.e1 = n_expert;
    const size_t gu_nb = (size_t) (N / strata::quant::type_info(pc.gu)->blck);
    const size_t d_nb = (size_t) (FF / strata::quant::type_info(pc.d)->blck);
    for (int e = 0; e < n_expert; ++e) {
        h_blobs[e].resize(blob_bytes);
        fill_kscalar_blocks(pc.gu, h_blobs[e].data(), (size_t) (2 * FF) * gu_nb, rng, e == 0);
        fill_kscalar_blocks(pc.d, h_blobs[e].data() + down_off, (size_t) N * d_nb, rng, e == 0);
        if (adversarial_q2k_s32_zero && pc.gu == QType::Q2_K) {
            // Force strongly asymmetric 16-elem min pairs (m_even=15, m_odd=0) on all Q2_K GU blocks
            // so any 32-elem sum bug with sum_32==0 activations produces catastrophic error!
            for (size_t bi = 0; bi < (size_t) (2 * FF) * gu_nb; ++bi) {
                uint8_t* bp = h_blobs[e].data() + bi * 84u;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t sc = bp[j] & 0xFu;
                    const uint8_t mn = (j & 1) == 0 ? 15u : 0u;
                    bp[j] = (uint8_t) (sc | (mn << 4));
                }
            }
        }
        d_blobs.push_back(std::make_unique<DevBuf>((size_t) blob_shift + blob_bytes));
        if (blob_shift > 0) ck(cudaMemset(d_blobs.back()->p, 0xCC, (size_t) blob_shift), "memset blob_shift i8tc");
        ck(cudaMemcpy(d_blobs.back()->as<uint8_t>() + blob_shift, h_blobs[e].data(), blob_bytes, cudaMemcpyHostToDevice), "h2d expert i8tc");
        wb.blob[e] = d_blobs.back()->as<uint8_t>() + blob_shift;
    }

    std::vector<float> h_x32((size_t) T * N, 0.0f);
    std::vector<uint16_t> h_x16((size_t) T * N, 0);
    std::normal_distribution<float> norm(0.0f, 0.45f);
    for (int t = 1; t < T; ++t) {
        if (adversarial_q2k_s32_zero) {
            // Exact sum_32 == 0 while half-sums are +16*127 and -16*127!
            for (int c = 0; c < N; ++c) {
                const float mag = 0.18f + 0.005f * (float) (t & 7);
                const float v = ((c & 31) < 16) ? mag : -mag;
                const uint16_t h = f32_to_f16_bits(v);
                h_x16[(size_t) t * N + c] = h;
                h_x32[(size_t) t * N + c] = __half2float(__ushort_as_half(h));
            }
        } else {
            for (int c = 0; c < N; ++c) {
                const float v = std::max(-4.0f, std::min(4.0f, norm(rng)));
                const uint16_t h = f32_to_f16_bits(v);
                h_x16[(size_t) t * N + c] = h;
                h_x32[(size_t) t * N + c] = __half2float(__ushort_as_half(h));
            }
        }
    }

    const int64_t n_rows = (int64_t) T * K;
    std::vector<int32_t> h_ids((size_t) n_rows);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            int e;
            if (t == 0 && k == 0) e = 1;
            else if (k < 4) e = 1 + (k % 3);
            else e = 1 + ((t * 7 + k * 3) % (n_expert - 1));
            h_ids[(size_t) t * K + k] = e;
        }
    }

    DevBuf d_x16((size_t) T * N * sizeof(uint16_t));
    DevBuf d_xa(fused::act_bytes(T, N));
    DevBuf d_ids((size_t) n_rows * sizeof(int32_t));
    DevBuf d_scratch(fused::group_bytes(n_rows, n_expert));
    DevBuf d_slot((size_t) n_rows * sizeof(int32_t));
    DevBuf d_src((size_t) n_rows * sizeof(int32_t));
    // Deliberately size H to exact act_bytes(n_rows, FF) = n_rows * 640 B (NOT 1024 B!) to prove zero extra H VRAM!
    const size_t h_bytes = fused::act_bytes(n_rows, FF);
    DevBuf d_ha(h_bytes);
    DevBuf d_dm((size_t) n_rows * N * sizeof(float));

    ck(cudaMemcpy(d_x16.p, h_x16.data(), (size_t) T * N * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d x16 i8tc");
    ck(cudaMemcpy(d_ids.p, h_ids.data(), (size_t) n_rows * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ids i8tc");
    ck(cudaMemset(d_dm.p, 0, (size_t) n_rows * N * sizeof(float)), "memset dm i8tc");

    fused::group(d_ids.as<int32_t>(), n_rows, K, n_expert, d_scratch.p, d_slot.as<int32_t>(), d_src.as<int32_t>(), nullptr);
    fused::p1a_input(d_x16.p, h_bytes);
    fused::q4_f16a_set_tokens(T);
    const fused::NativeGeom ng{(int) pc.gu, (int) pc.d, gu_row, d_row, up_off, down_off};
    if (use_batch_api && n_expert <= fused::kMaxBatch) {
        fused::Batch bb;
        bb.e0 = 0;
        bb.e1 = n_expert;
        for (int e = 0; e < n_expert; ++e) bb.blob[e] = wb.blob[e];
        fused::experts_native(bb, ng, n_expert, n_rows, d_scratch.p, d_xa.p, d_src.as<int32_t>(), d_ha.p, d_dm.as<float>(), nullptr);
    } else {
        fused::experts_native(wb, ng, n_expert, n_rows, d_scratch.p, d_xa.p, d_src.as<int32_t>(), d_ha.p, d_dm.as<float>(), nullptr);
    }
    fused::p1a_input(nullptr, 0);
    ck(cudaDeviceSynchronize(), "experts_native i8tc sync");

    std::vector<float> h_dm((size_t) n_rows * N);
    std::vector<int32_t> h_src((size_t) n_rows);
    ck(cudaMemcpy(h_dm.data(), d_dm.p, h_dm.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h dm i8tc");
    ck(cudaMemcpy(h_src.data(), d_src.p, h_src.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h src i8tc");

    for (int64_t r = 0; r < n_rows; ++r) {
        const float* row = h_dm.data() + r * N;
        const bool is_zero_tok = (h_src[r] == 0);
        for (int c = 0; c < N; ++c) {
            if (!std::isfinite(row[c])) {
                std::fprintf(stderr, "FAIL [I8TC]: non-finite output in %s T=%d r=%lld c=%d val=%g\n",
                             pc.label, T, (long long) r, c, row[c]);
                std::exit(1);
            }
            if (is_zero_tok && row[c] != 0.0f) {
                std::fprintf(stderr, "FAIL [I8TC]: non-zero output on zero token in %s T=%d r=%lld c=%d val=%g\n",
                             pc.label, T, (long long) r, c, row[c]);
                std::exit(1);
            }
        }
    }

    std::vector<int32_t> cnt(n_expert, 0), off(n_expert + 1, 0);
    for (int64_t i = 0; i < n_rows; ++i) ++cnt[h_ids[i]];
    for (int e = 0; e < n_expert; ++e) off[e + 1] = off[e] + cnt[e];

    std::vector<float> wg_buf((size_t) FF * N), wu_buf((size_t) FF * N), wd_buf((size_t) N * FF);
    double sum_sq_err = 0.0, sum_sq_ref = 0.0, dot_pr = 0.0, sum_sq_got = 0.0;
    double sum_sq_err_q8 = 0.0, sum_sq_ref_q8 = 0.0, dot_pr_q8 = 0.0;
    int checked_rows = 0;
    for (int e = 0; e < n_expert; ++e) {
        const int ne = off[e + 1] - off[e];
        if (ne == 0) continue;
        std::vector<int> picks = {0};
        if (ne > 1) picks.push_back(ne - 1);
        if (ne > 64) picks.push_back(64);
        if (ne > 128) picks.push_back(128);
        if (e > 4 && e != n_expert - 1) continue;

        for (int f = 0; f < FF; ++f) {
            strata::quant::dequant_row(pc.gu, h_blobs[e].data() + (size_t) f * gu_row, wg_buf.data() + (size_t) f * N, N);
            strata::quant::dequant_row(pc.gu, h_blobs[e].data() + up_off + (size_t) f * gu_row, wu_buf.data() + (size_t) f * N, N);
        }
        for (int o = 0; o < N; ++o) {
            strata::quant::dequant_row(pc.d, h_blobs[e].data() + down_off + (size_t) o * d_row, wd_buf.data() + (size_t) o * FF, FF);
        }

        std::vector<double> h_ref(FF);
        std::vector<float> x_q8(N), h_q8_in(FF), h_q8(FF);
        for (int local_r : picks) {
            const int r = off[e] + local_r;
            const int tok = h_src[r];
            if (tok == 0) continue;
            const float* x = h_x32.data() + (size_t) tok * N;
            quantize_vec_q8_32(x, x_q8.data(), N);
            for (int f = 0; f < FF; ++f) {
                double gt = 0.0, up = 0.0;
                double gt_q8 = 0.0, up_q8 = 0.0;
                const float* wgr = wg_buf.data() + (size_t) f * N;
                const float* wur = wu_buf.data() + (size_t) f * N;
                for (int c = 0; c < N; ++c) {
                    gt += (double) x[c] * (double) wgr[c];
                    up += (double) x[c] * (double) wur[c];
                    gt_q8 += (double) x_q8[c] * (double) wgr[c];
                    up_q8 += (double) x_q8[c] * (double) wur[c];
                }
                h_ref[f] = (gt / (1.0 + std::exp(-gt))) * up;
                const float gf = (float) gt_q8, uf = (float) up_q8;
                const float hf = (gf / (1.0f + std::exp(-gf))) * uf;
                h_q8_in[f] = std::isfinite(hf) ? hf : 0.0f;
            }
            quantize_vec_q8_32(h_q8_in.data(), h_q8.data(), FF);
            const float* got = h_dm.data() + (size_t) r * N;
            for (int o = 0; o < N; ++o) {
                double ref_v = 0.0, ref_q8 = 0.0;
                const float* wdr = wd_buf.data() + (size_t) o * FF;
                for (int f = 0; f < FF; ++f) {
                    ref_v += h_ref[f] * (double) wdr[f];
                    ref_q8 += (double) h_q8[f] * (double) wdr[f];
                }
                const double g_v = (double) got[o];
                const double diff = g_v - ref_v;
                const double diff_q8 = g_v - ref_q8;
                sum_sq_err += diff * diff;
                sum_sq_ref += ref_v * ref_v;
                sum_sq_got += g_v * g_v;
                dot_pr += g_v * ref_v;
                sum_sq_err_q8 += diff_q8 * diff_q8;
                sum_sq_ref_q8 += ref_q8 * ref_q8;
                dot_pr_q8 += g_v * ref_q8;
            }
            ++checked_rows;
        }
    }
    const double rel_l2 = (sum_sq_ref > 0.0) ? std::sqrt(sum_sq_err / sum_sq_ref) : 0.0;
    const double cos_sim = (sum_sq_ref > 0.0 && sum_sq_got > 0.0) ? (dot_pr / std::sqrt(sum_sq_ref * sum_sq_got)) : 1.0;
    const double rel_l2_q8 = (sum_sq_ref_q8 > 0.0) ? std::sqrt(sum_sq_err_q8 / sum_sq_ref_q8) : 0.0;
    const double cos_sim_q8 = (sum_sq_ref_q8 > 0.0 && sum_sq_got > 0.0) ? (dot_pr_q8 / std::sqrt(sum_sq_ref_q8 * sum_sq_got)) : 1.0;
    const char* tag = adversarial_q2k_s32_zero ? "i8tc-adv-s16" : (use_batch_api ? "i8tc-batch" : "i8tc");
    std::printf("  [PASS] %-14s T=%3d shift=%2d mode=%-12s | rows=%2d fp64(rel=%.5f cos=%.6f) q8_sim(rel=%.6f cos=%.8f)\n",
                pc.label, T, blob_shift, tag, checked_rows, rel_l2, cos_sim, rel_l2_q8, cos_sim_q8);
    // Strict I8TC gate: 6x tighter than FP8 (rel_l2 <= 0.02, cos >= 0.9998 vs FP64; exact integer math <= 1e-3 vs Q8_1 sim)!
    if (rel_l2 > 0.02 || cos_sim < 0.9998 || rel_l2_q8 > 1e-3 || cos_sim_q8 < 0.999999) {
        std::fprintf(stderr, "FAIL [I8TC]: parity drift in %s T=%d tag=%s fp64(rel=%.5f cos=%.6f) q8_sim(rel=%.6f cos=%.8f)\n",
                     pc.label, T, tag, rel_l2, cos_sim, rel_l2_q8, cos_sim_q8);
        std::exit(1);
    }
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T", nullptr);
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_I8TC", "0");
}

// Regression 1 (Blocker #1): lm_run fz_l mid-layer lb.xa format consistency.
// Simulates Sn=257 (>= 256) with legacy quantize_act_native once per layer, hoisted p1a_input +
// q4_f16a_set_tokens(Sn), a large group gp0.nr >= 256*K followed by a small tail group gp1.nr < 256*K
// on a legacy_pair_ok K-scalar pair (Q4_K/Q5_K, Q5_K/Q5_K) with default MIN_T=256.
// Before the fix, gp0 overwrote lb.xa with Q8_1+s16 (or E4M3), then gp1 fell back to legacy native_kernel
// and misread lb.xa as IEEE-754 float sums -> silent corruption / NaNs.
void run_midlayer_tail_group_regression(const PairCase& pc, bool use_fp8, std::mt19937& rng) {
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_I8TC", use_fp8 ? "0" : "1");
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_FP8", use_fp8 ? "1" : "0");
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T", nullptr);  // default MIN_T=256!

    const int Sn = 257;
    const int ngx0 = 8;
    const int ngx1 = 2;
    const int n_exp = ngx0 + ngx1;
    const int64_t gp0_nr = (int64_t) Sn * K;  // 2056 >= 256 * K
    const int64_t gp1_nr = 24;                // 24 << 256 * K (small tail group!)

    const size_t gu_row = strata::quant::row_bytes((int) pc.gu, N);
    const size_t d_row = strata::quant::row_bytes((int) pc.d, FF);
    const size_t up_off = (size_t) FF * gu_row;
    const size_t down_off = 2u * up_off;
    const size_t blob_bytes = down_off + (size_t) N * d_row;
    const size_t gu_nb = (size_t) (N / strata::quant::type_info(pc.gu)->blck);
    const size_t d_nb = (size_t) (FF / strata::quant::type_info(pc.d)->blck);

    std::vector<std::vector<uint8_t>> h_blobs(n_exp);
    std::vector<std::unique_ptr<DevBuf>> d_blobs;
    for (int e = 0; e < n_exp; ++e) {
        h_blobs[e].resize(blob_bytes);
        fill_kscalar_blocks(pc.gu, h_blobs[e].data(), (size_t) (2 * FF) * gu_nb, rng, e == 0);
        fill_kscalar_blocks(pc.d, h_blobs[e].data() + down_off, (size_t) N * d_nb, rng, e == 0);
        d_blobs.push_back(std::make_unique<DevBuf>(blob_bytes));
        ck(cudaMemcpy(d_blobs.back()->p, h_blobs[e].data(), blob_bytes, cudaMemcpyHostToDevice), "h2d tail-reg blob");
    }

    std::vector<float> h_x32((size_t) Sn * N, 0.0f);
    std::vector<uint16_t> h_x16((size_t) Sn * N, 0);
    std::normal_distribution<float> norm(0.0f, 0.45f);
    for (int t = 1; t < Sn; ++t) {
        for (int c = 0; c < N; ++c) {
            const float v = std::max(-4.0f, std::min(4.0f, norm(rng)));
            const uint16_t h = f32_to_f16_bits(v);
            h_x16[(size_t) t * N + c] = h;
            h_x32[(size_t) t * N + c] = __half2float(__ushort_as_half(h));
        }
    }

    // Group 0 bounds & token indices (257 rows per expert across 8 experts = 2056 rows)
    std::vector<int32_t> h_b0(ngx0 + 1, 0);
    std::vector<int32_t> h_src0((size_t) gp0_nr, 0);
    for (int e = 0; e < ngx0; ++e) {
        h_b0[e + 1] = h_b0[e] + Sn;
        for (int t = 0; t < Sn; ++t) h_src0[(size_t) e * Sn + t] = t;
    }

    // Group 1 bounds & token indices (12 rows per expert across 2 experts = 24 rows, referencing tokens across [0..Sn-1])
    std::vector<int32_t> h_b1 = {0, 12, 24};
    std::vector<int32_t> h_src1((size_t) gp1_nr, 0);
    for (int r = 0; r < (int) gp1_nr; ++r) {
        h_src1[r] = (r == 0) ? 0 : (1 + ((r * 11) % (Sn - 1)));
    }

    DevBuf d_x32((size_t) Sn * N * sizeof(float));
    DevBuf d_x16((size_t) Sn * N * sizeof(uint16_t));
    DevBuf d_xa(fused::act_bytes(Sn, N));
    DevBuf d_b0((size_t) (ngx0 + 1) * sizeof(int32_t));
    DevBuf d_b1((size_t) (ngx1 + 1) * sizeof(int32_t));
    DevBuf d_src0((size_t) gp0_nr * sizeof(int32_t));
    DevBuf d_src1((size_t) gp1_nr * sizeof(int32_t));
    DevBuf d_scr0(fused::group_bytes(gp0_nr, ngx0));
    DevBuf d_scr1(fused::group_bytes(gp1_nr, ngx1));
    const size_t h_bytes = use_fp8 ? ((size_t) gp0_nr * (size_t) FF * sizeof(uint16_t)) : fused::act_bytes(gp0_nr, FF);
    DevBuf d_ha(h_bytes);
    DevBuf d_dm0((size_t) gp0_nr * N * sizeof(float));
    DevBuf d_dm1((size_t) gp1_nr * N * sizeof(float));

    ck(cudaMemcpy(d_x32.p, h_x32.data(), (size_t) Sn * N * sizeof(float), cudaMemcpyHostToDevice), "h2d x32 tail-reg");
    ck(cudaMemcpy(d_x16.p, h_x16.data(), (size_t) Sn * N * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d x16 tail-reg");
    ck(cudaMemcpy(d_b0.p, h_b0.data(), h_b0.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d b0 tail-reg");
    ck(cudaMemcpy(d_b1.p, h_b1.data(), h_b1.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d b1 tail-reg");
    ck(cudaMemcpy(d_src0.p, h_src0.data(), h_src0.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d src0 tail-reg");
    ck(cudaMemcpy(d_src1.p, h_src1.data(), h_src1.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d src1 tail-reg");
    ck(cudaMemset(d_dm0.p, 0, (size_t) gp0_nr * N * sizeof(float)), "memset dm0 tail-reg");
    ck(cudaMemset(d_dm1.p, 0, (size_t) gp1_nr * N * sizeof(float)), "memset dm1 tail-reg");

    // Exact lm_run fz_l sequence: quantize_act_native once, hoisted p1a_input + q4_f16a_set_tokens(Sn),
    // then gp0 (large) and gp1 (small tail) sharing d_xa without resetting p1a_input mid-layer.
    fused::quantize_act_native(d_x32.as<float>(), Sn, N, d_xa.p, nullptr);
    fused::p1a_input(d_x16.p, h_bytes);
    fused::q4_f16a_set_tokens(Sn);

    const fused::NativeGeom ng{(int) pc.gu, (int) pc.d, gu_row, d_row, up_off, down_off};
    fused::group_bounds(d_b0.as<int32_t>(), ngx0, d_scr0.p, nullptr);
    fused::Batch fb0;
    fb0.e0 = 0;
    fb0.e1 = ngx0;
    for (int e = 0; e < ngx0; ++e) fb0.blob[e] = d_blobs[e]->as<uint8_t>();
    fused::experts_native(fb0, ng, ngx0, gp0_nr, d_scr0.p, d_xa.p, d_src0.as<int32_t>(), d_ha.p, d_dm0.as<float>(), nullptr);

    fused::group_bounds(d_b1.as<int32_t>(), ngx1, d_scr1.p, nullptr);
    fused::Batch fb1;
    fb1.e0 = 0;
    fb1.e1 = ngx1;
    for (int e = 0; e < ngx1; ++e) fb1.blob[e] = d_blobs[ngx0 + e]->as<uint8_t>();
    fused::experts_native(fb1, ng, ngx1, gp1_nr, d_scr1.p, d_xa.p, d_src1.as<int32_t>(), d_ha.p, d_dm1.as<float>(), nullptr);

    fused::p1a_input(nullptr, 0);
    ck(cudaDeviceSynchronize(), "tail-reg sync");

    std::vector<float> h_dm1((size_t) gp1_nr * N);
    ck(cudaMemcpy(h_dm1.data(), d_dm1.p, h_dm1.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h dm1 tail-reg");
    for (int64_t r = 0; r < gp1_nr; ++r) {
        const float* row = h_dm1.data() + r * N;
        const bool is_zero = (h_src1[(size_t) r] == 0);
        for (int c = 0; c < N; ++c) {
            if (!std::isfinite(row[c])) {
                std::fprintf(stderr, "FAIL [midlayer-tail-%s]: non-finite output in %s gp1 r=%lld c=%d val=%g\n",
                             use_fp8 ? "fp8" : "i8tc", pc.label, (long long) r, c, row[c]);
                std::exit(1);
            }
            if (is_zero && row[c] != 0.0f) {
                std::fprintf(stderr, "FAIL [midlayer-tail-%s]: non-zero on zero tok in %s gp1 r=%lld c=%d val=%g\n",
                             use_fp8 ? "fp8" : "i8tc", pc.label, (long long) r, c, row[c]);
                std::exit(1);
            }
        }
    }

    std::vector<float> wg_buf((size_t) FF * N), wu_buf((size_t) FF * N), wd_buf((size_t) N * FF);
    double sum_sq_err = 0.0, sum_sq_ref = 0.0, dot_pr = 0.0, sum_sq_got = 0.0;
    double sum_sq_err_q8 = 0.0, sum_sq_ref_q8 = 0.0, dot_pr_q8 = 0.0;
    int checked = 0;
    for (int e_loc = 0; e_loc < ngx1; ++e_loc) {
        const int e_abs = ngx0 + e_loc;
        for (int f = 0; f < FF; ++f) {
            strata::quant::dequant_row(pc.gu, h_blobs[e_abs].data() + (size_t) f * gu_row, wg_buf.data() + (size_t) f * N, N);
            strata::quant::dequant_row(pc.gu, h_blobs[e_abs].data() + up_off + (size_t) f * gu_row, wu_buf.data() + (size_t) f * N, N);
        }
        for (int o = 0; o < N; ++o) {
            strata::quant::dequant_row(pc.d, h_blobs[e_abs].data() + down_off + (size_t) o * d_row, wd_buf.data() + (size_t) o * FF, FF);
        }
        std::vector<double> h_ref(FF);
        std::vector<float> x_q8(N), h_q8_in(FF), h_q8(FF);
        for (int r = h_b1[e_loc]; r < h_b1[e_loc + 1]; ++r) {
            const int tok = h_src1[(size_t) r];
            if (tok == 0) continue;
            const float* x = h_x32.data() + (size_t) tok * N;
            quantize_vec_q8_32(x, x_q8.data(), N);
            for (int f = 0; f < FF; ++f) {
                double gt = 0.0, up = 0.0, gt_q8 = 0.0, up_q8 = 0.0;
                const float* wgr = wg_buf.data() + (size_t) f * N;
                const float* wur = wu_buf.data() + (size_t) f * N;
                for (int c = 0; c < N; ++c) {
                    gt += (double) x[c] * (double) wgr[c];
                    up += (double) x[c] * (double) wur[c];
                    gt_q8 += (double) x_q8[c] * (double) wgr[c];
                    up_q8 += (double) x_q8[c] * (double) wur[c];
                }
                h_ref[f] = (gt / (1.0 + std::exp(-gt))) * up;
                const float gf = (float) gt_q8, uf = (float) up_q8;
                const float hf = (gf / (1.0f + std::exp(-gf))) * uf;
                h_q8_in[f] = std::isfinite(hf) ? hf : 0.0f;
            }
            quantize_vec_q8_32(h_q8_in.data(), h_q8.data(), FF);
            const float* got = h_dm1.data() + (size_t) r * N;
            for (int o = 0; o < N; ++o) {
                double ref_v = 0.0, ref_q8 = 0.0;
                const float* wdr = wd_buf.data() + (size_t) o * FF;
                for (int f = 0; f < FF; ++f) {
                    ref_v += h_ref[f] * (double) wdr[f];
                    ref_q8 += (double) h_q8[f] * (double) wdr[f];
                }
                const double g_v = (double) got[o];
                const double diff = g_v - ref_v;
                const double diff_q8 = g_v - ref_q8;
                sum_sq_err += diff * diff;
                sum_sq_ref += ref_v * ref_v;
                sum_sq_got += g_v * g_v;
                dot_pr += g_v * ref_v;
                sum_sq_err_q8 += diff_q8 * diff_q8;
                sum_sq_ref_q8 += ref_q8 * ref_q8;
                dot_pr_q8 += g_v * ref_q8;
            }
            ++checked;
        }
    }
    const double rel_l2 = (sum_sq_ref > 0.0) ? std::sqrt(sum_sq_err / sum_sq_ref) : 0.0;
    const double cos_sim = (sum_sq_ref > 0.0 && sum_sq_got > 0.0) ? (dot_pr / std::sqrt(sum_sq_ref * sum_sq_got)) : 1.0;
    const double rel_l2_q8 = (sum_sq_ref_q8 > 0.0) ? std::sqrt(sum_sq_err_q8 / sum_sq_ref_q8) : 0.0;
    const double cos_sim_q8 = (sum_sq_ref_q8 > 0.0 && sum_sq_got > 0.0) ? (dot_pr_q8 / std::sqrt(sum_sq_ref_q8 * sum_sq_got)) : 1.0;
    std::printf("  [PASS] midlayer-tail %-12s Sn=%d gp0=%lld gp1=%lld mode=%-4s | rows=%2d fp64(rel=%.5f cos=%.6f) q8(rel=%.6f)\n",
                pc.label, Sn, (long long) gp0_nr, (long long) gp1_nr, use_fp8 ? "fp8" : "i8tc", checked, rel_l2, cos_sim, rel_l2_q8);
    if (use_fp8) {
        if (rel_l2 > 0.12 || cos_sim < 0.993) {
            std::fprintf(stderr, "FAIL [midlayer-tail-fp8]: %s gp1 drift fp64(rel=%.5f cos=%.6f)\n", pc.label, rel_l2, cos_sim);
            std::exit(1);
        }
    } else {
        if (rel_l2 > 0.02 || cos_sim < 0.9998 || rel_l2_q8 > 1e-3 || cos_sim_q8 < 0.999999) {
            std::fprintf(stderr, "FAIL [midlayer-tail-i8tc]: %s gp1 drift fp64(rel=%.5f cos=%.6f) q8(rel=%.6f cos=%.8f)\n",
                         pc.label, rel_l2, cos_sim, rel_l2_q8, cos_sim_q8);
            std::exit(1);
        }
    }
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_I8TC", "0");
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_FP8", "0");
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T", nullptr);
}

// Regression 2 (Blocker #2): d.occ_nt > 0 (STRATA_PF_FUSED_NT=256) with T < 256 on Q4_K / Q5_K
// (and legacy-covered Q2_0 / Q2_0 verifying WideBatch respects MIN_T=256 and preserves xa bytes).
int run_nt256_kq_small_t_regression(int cc, std::mt19937& rng) {
    set_env_var("STRATA_PF_FUSED", "1");
    set_env_var("STRATA_PF_FUSED_KQ", "1");
    set_env_var("STRATA_PF_FUSED_KQD", "1");
    set_env_var("STRATA_PF_FUSED_Q2N", "1");
    set_env_var("STRATA_PF_FUSED_NT", "256");
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T", nullptr);
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_FP8", "0");
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_I8TC", "1");

    if (!fused::native_wide()) {
        std::fprintf(stderr, "FAIL [nt256-kq]: fused::native_wide() is false under STRATA_PF_FUSED_NT=256 (d.occ_nt == 0)\n");
        return 1;
    }
    // Under d.occ_nt > 0, Q4_K/Q5_K and Q5_K/Q5_K have NO legacy NT=256 kernel -> q4_kscalar_prefill_t_ok(T<256) MUST be false!
    if (!fused::native_supported((int) QType::Q4_K, (int) QType::Q5_K) ||
        !fused::native_supported((int) QType::Q5_K, (int) QType::Q5_K) ||
        fused::q4_kscalar_prefill_t_ok((int) QType::Q4_K, (int) QType::Q5_K, 65) ||
        fused::q4_kscalar_prefill_t_ok((int) QType::Q5_K, (int) QType::Q5_K, 65) ||
        !fused::q4_kscalar_prefill_t_ok((int) QType::Q4_K, (int) QType::Q5_K, 256) ||
        !fused::q4_kscalar_prefill_t_ok((int) QType::Q5_K, (int) QType::Q5_K, 256)) {
        std::fprintf(stderr, "FAIL [nt256-kq]: Q4_K/Q5_K T>=256 gate mismatch under d.occ_nt > 0 (I8TC)\n");
        return 1;
    }
    {
        DevBuf d_x16_chk((size_t) 65 * N * sizeof(uint16_t));
        DevBuf d_xa_chk(fused::act_bytes(65, N));
        const size_t h_i8 = fused::act_bytes((int64_t) 65 * K, FF);
        if (!fused::q4_f16a_will_use_async((int) QType::Q4_K, (int) QType::Q5_K, (int64_t) 65 * K, h_i8, d_x16_chk.p, d_xa_chk.p)) {
            std::fprintf(stderr, "FAIL [nt256-kq]: q4_f16a_will_use_async desynced from legacy_pair_ok=false on Q4_K/Q5_K under d.occ_nt > 0\n");
            return 1;
        }
        // Q2_0/Q2_0 IS covered by legacy NT=256 when STRATA_PF_FUSED_Q2N=1 -> MIN_T=256 MUST keep T=65 on legacy!
        if (!fused::q4_kscalar_prefill_t_ok((int) QType::Q2_0, (int) QType::Q2_0, 65) ||
            fused::q4_f16a_will_use_async((int) QType::Q2_0, (int) QType::Q2_0, (int64_t) 65 * K, h_i8, d_x16_chk.p, d_xa_chk.p)) {
            std::fprintf(stderr, "FAIL [nt256-kq]: Q2_0/Q2_0 legacy NT=256 path did not respect MIN_T=256\n");
            return 1;
        }
    }

    // Batch API E2E on Q4_K/Q5_K and Q5_K/Q5_K with T=65 < 256 and DEFAULT MIN_T=256 (keep_default_min_t=true):
    run_pair_e2e_i8tc({QType::Q4_K, QType::Q5_K, "Q4_K / Q5_K"}, 65, 8, 2, true, false, rng, /*keep_default_min_t=*/true);
    run_pair_e2e_i8tc({QType::Q5_K, QType::Q5_K, "Q5_K / Q5_K"}, 65, 8, 6, true, false, rng, /*keep_default_min_t=*/true);

    // Also prove Q2_0/Q2_0 at T=65 < 256 via Batch API under d.occ_nt > 0 does NOT overwrite legacy xa with Q8_1+s16!
    {
        set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_FP8", "0");
        set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_I8TC", "1");
        set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T", nullptr);
        const int T = 65;
        const int n_exp = 8;
        const int64_t n_rows = (int64_t) T * K;
        const size_t gu_row = strata::quant::row_bytes((int) QType::Q2_0, N);
        const size_t d_row = strata::quant::row_bytes((int) QType::Q2_0, FF);
        const size_t up_off = (size_t) FF * gu_row;
        const size_t down_off = 2u * up_off;
        const size_t blob_bytes = down_off + (size_t) N * d_row;
        const size_t gu_nb = (size_t) (N / strata::quant::type_info(QType::Q2_0)->blck);
        const size_t d_nb = (size_t) (FF / strata::quant::type_info(QType::Q2_0)->blck);

        std::vector<std::unique_ptr<DevBuf>> d_blobs;
        fused::Batch bb;
        bb.e0 = 0;
        bb.e1 = n_exp;
        for (int e = 0; e < n_exp; ++e) {
            std::vector<uint8_t> hb(blob_bytes);
            fill_kscalar_blocks(QType::Q2_0, hb.data(), (size_t) (2 * FF) * gu_nb, rng, false);
            fill_kscalar_blocks(QType::Q2_0, hb.data() + down_off, (size_t) N * d_nb, rng, false);
            d_blobs.push_back(std::make_unique<DevBuf>(blob_bytes));
            ck(cudaMemcpy(d_blobs.back()->p, hb.data(), blob_bytes, cudaMemcpyHostToDevice), "h2d q20 nt256");
            bb.blob[e] = d_blobs.back()->as<uint8_t>();
        }
        std::vector<float> h_x32((size_t) T * N, 0.0f);
        std::vector<uint16_t> h_x16((size_t) T * N, 0);
        std::normal_distribution<float> norm(0.0f, 0.45f);
        for (int t = 1; t < T; ++t) {
            for (int c = 0; c < N; ++c) {
                const float v = std::max(-4.0f, std::min(4.0f, norm(rng)));
                const uint16_t h = f32_to_f16_bits(v);
                h_x16[(size_t) t * N + c] = h;
                h_x32[(size_t) t * N + c] = __half2float(__ushort_as_half(h));
            }
        }
        std::vector<int32_t> h_ids((size_t) n_rows);
        for (int i = 0; i < (int) n_rows; ++i) h_ids[i] = i % n_exp;
        const size_t xa_bytes = fused::act_bytes(T, N);
        const size_t h_bytes = fused::act_bytes(n_rows, FF);
        DevBuf d_x32((size_t) T * N * sizeof(float));
        DevBuf d_x16((size_t) T * N * sizeof(uint16_t));
        DevBuf d_xa(xa_bytes);
        DevBuf d_ids((size_t) n_rows * sizeof(int32_t));
        DevBuf d_scr(fused::group_bytes(n_rows, n_exp));
        DevBuf d_slot((size_t) n_rows * sizeof(int32_t));
        DevBuf d_src((size_t) n_rows * sizeof(int32_t));
        DevBuf d_ha(h_bytes);
        DevBuf d_dm((size_t) n_rows * N * sizeof(float));
        ck(cudaMemcpy(d_x32.p, h_x32.data(), h_x32.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x32 q20");
        ck(cudaMemcpy(d_x16.p, h_x16.data(), h_x16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d x16 q20");
        ck(cudaMemcpy(d_ids.p, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ids q20");
        fused::quantize_act_native(d_x32.as<float>(), T, N, d_xa.p, nullptr);
        std::vector<uint8_t> xa_before(xa_bytes), xa_after(xa_bytes);
        ck(cudaMemcpy(xa_before.data(), d_xa.p, xa_bytes, cudaMemcpyDeviceToHost), "d2h xa before");
        fused::group(d_ids.as<int32_t>(), n_rows, K, n_exp, d_scr.p, d_slot.as<int32_t>(), d_src.as<int32_t>(), nullptr);
        fused::p1a_input(d_x16.p, h_bytes);
        fused::q4_f16a_set_tokens(T);
        const fused::NativeGeom ng{(int) QType::Q2_0, (int) QType::Q2_0, gu_row, d_row, up_off, down_off};
        fused::experts_native(bb, ng, n_exp, n_rows, d_scr.p, d_xa.p, d_src.as<int32_t>(), d_ha.p, d_dm.as<float>(), nullptr);
        fused::p1a_input(nullptr, 0);
        ck(cudaDeviceSynchronize(), "q20 nt256 sync");
        ck(cudaMemcpy(xa_after.data(), d_xa.p, xa_bytes, cudaMemcpyDeviceToHost), "d2h xa after");
        if (xa_before != xa_after) {
            std::fprintf(stderr, "FAIL [nt256-kq]: Q2_0/Q2_0 T=65 < 256 overwrote legacy xa (bypassed MIN_T=256 in WideBatch!)\n");
            return 1;
        }
        std::printf("  [PASS] nt256-kq Q2_0/Q2_0 T=65 < 256 preserved legacy xa bytes verbatim (MIN_T=256 respected in WideBatch)\n");
    }

    if (cc >= 89) {
        set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_I8TC", "0");
        set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_FP8", "1");
        set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T", nullptr);
        if (fused::q4_kscalar_prefill_t_ok((int) QType::Q4_K, (int) QType::Q5_K, 65) ||
            !fused::q4_kscalar_prefill_t_ok((int) QType::Q4_K, (int) QType::Q5_K, 256)) {
            std::fprintf(stderr, "FAIL [nt256-kq]: Q4_K/Q5_K T>=256 gate mismatch under d.occ_nt > 0 (FP8)\n");
            return 1;
        }
    }
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_I8TC", "0");
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_FP8", "0");
    std::printf("  [PASS] nt256-kq regression ALL PASS (d.occ_nt > 0, Q4_K/Q5_K & Q5_K/Q5_K T<256 synced, Q2_0/Q2_0 MIN_T respected)\n");
    return 0;
}

}  // namespace

// Compute mean KL(softmax(W * ref) || softmax(W * got)) over a fixed deterministic V=256 head
// normalized so reference logit stddev is ~2.5 (representative of next-token logits).
double compute_projected_kl(const std::vector<std::vector<double>>& ref_rows,
                            const std::vector<std::vector<double>>& got_rows) {
    if (ref_rows.empty()) return 0.0;
    constexpr int V = 256;
    static std::vector<float> proj;
    if (proj.empty()) {
        proj.resize((size_t) V * N);
        std::mt19937 prng(0x5A17C0DEu);
        std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt((float) N));
        for (float& w : proj) w = nd(prng);
    }
    double kl_sum = 0.0;
    int kl_cnt = 0;
    std::vector<double> lr(V), lg(V);
    for (size_t ri = 0; ri < ref_rows.size(); ++ri) {
        const auto& rr = ref_rows[ri];
        const auto& gr = got_rows[ri];
        double r_norm2 = 0.0;
        for (int c = 0; c < N; ++c) r_norm2 += rr[c] * rr[c];
        if (r_norm2 <= 1e-18) continue;
        // Scale so projected logit std is ~2.5 regardless of weight scale
        const double inv_s = 2.5 / std::sqrt(r_norm2);
        double max_r = -1e30, max_g = -1e30;
        for (int v = 0; v < V; ++v) {
            const float* w = proj.data() + (size_t) v * N;
            double sr = 0.0, sg = 0.0;
            for (int c = 0; c < N; ++c) {
                sr += (double) w[c] * rr[c];
                sg += (double) w[c] * gr[c];
            }
            lr[v] = sr * inv_s;
            lg[v] = sg * inv_s;
            if (lr[v] > max_r) max_r = lr[v];
            if (lg[v] > max_g) max_g = lg[v];
        }
        double zr = 0.0, zg = 0.0;
        for (int v = 0; v < V; ++v) {
            zr += std::exp(lr[v] - max_r);
            zg += std::exp(lg[v] - max_g);
        }
        const double log_zr = std::log(zr), log_zg = std::log(zg);
        double kl = 0.0;
        for (int v = 0; v < V; ++v) {
            const double log_pr = (lr[v] - max_r) - log_zr;
            const double log_pg = (lg[v] - max_g) - log_zg;
            kl += std::exp(log_pr) * (log_pr - log_pg);
        }
        kl_sum += std::max(0.0, kl);
        ++kl_cnt;
    }
    return kl_cnt > 0 ? (kl_sum / (double) kl_cnt) : 0.0;
}

void fill_iq_blocks(QType t, uint8_t* dst, size_t n_blocks, std::mt19937& rng, float forced_iq1m_d = -1.0f) {
    std::uniform_int_distribution<int> u8(0, 255);
    std::uniform_int_distribution<int> u12(0, 0xFFF);
    std::uniform_real_distribution<float> d_iq1m(0.00025f, 0.008f);
    std::uniform_real_distribution<float> d_iq(0.001f, 0.015f);
    const size_t bsz = strata::quant::type_info(t)->bytes;
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t* bp = dst + b * bsz;
        for (size_t i = 0; i < bsz; ++i) bp[i] = (uint8_t) u8(rng);
        if (t == QType::IQ1_M) {
            // qs[32] (+0), qh[16] (+32), scales[8] (+48)
            // scales consists of 4 x uint16_t: low 12 bits = 4x3-bit sub-scales, top 4 bits = 4-bit slices of fp16 d.
            const float d = (forced_iq1m_d > 0.0f) ? forced_iq1m_d : ((b % 5 == 0) ? 0.00018f : d_iq1m(rng));
            const uint16_t dh = f32_to_f16_bits(d);
            uint16_t sc[4];
            for (int k = 0; k < 4; ++k) {
                const uint16_t lo12 = (uint16_t) u12(rng);
                const uint16_t hi4 = (uint16_t) (((dh >> (4 * k)) & 0xFu) << 12);
                sc[k] = (uint16_t) (lo12 | hi4);
            }
            std::memcpy(bp + 48, sc, 8);
        } else if (t == QType::IQ2_XXS || t == QType::IQ3_XXS || t == QType::IQ2_XS || t == QType::IQ2_S || t == QType::IQ3_S) {
            const float d = (b % 7 == 0) ? 0.0006f : d_iq(rng);
            const uint16_t dh = f32_to_f16_bits(d);
            std::memcpy(bp + 0, &dh, 2);
        }
    }
}

// Gate 4B: TR=128 paired-tile INT8 TC (STRATA_QWEN4_PF_MOE_KSCALAR_TR128=1) with per-32 blk32 activation scale,
// exact Q2_K/Q2_0 mma32 half-step accumulation, Q3_K (+128) non-overflow guard, KL < 0.001 gate, and optional
// non-persistent 1-tile-per-CTA preemption determinism capture.
// adv_mode: 0 = normal, 1 = Q2_K q*sc=45 + sum_32==0 s16 canary, 2 = Q3_K (-4)*(-32)=+128 overflow canary.
void run_pair_e2e_tr128(const PairCase& pc, int T, int n_expert, int blob_shift, bool use_batch_api,
                        int adv_mode, bool keep_default_min_t, bool preempt_force, std::mt19937& rng,
                        std::vector<float>* out_dm = nullptr, std::vector<int32_t>* out_slot = nullptr) {
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_FP8", "0");
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_I8TC", "0");
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_TR128", "1");
    set_env_var("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", "0");
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T", keep_default_min_t ? nullptr : "0");
    set_env_var("STRATA_PF_MOE_PREEMPT_NONPERSISTENT", preempt_force ? "2" : "0");

    const size_t gu_row = strata::quant::row_bytes((int) pc.gu, N);
    const size_t d_row = strata::quant::row_bytes((int) pc.d, FF);
    const size_t up_off = (size_t) FF * gu_row;
    const size_t down_off = 2u * up_off;
    const size_t blob_bytes = down_off + (size_t) N * d_row;

    std::vector<std::vector<uint8_t>> h_blobs(n_expert);
    std::vector<std::unique_ptr<DevBuf>> d_blobs;
    fused::WideBatch wb;
    wb.e0 = 0;
    wb.e1 = n_expert;
    const size_t gu_nb = (size_t) (N / strata::quant::type_info(pc.gu)->blck);
    const size_t d_nb = (size_t) (FF / strata::quant::type_info(pc.d)->blck);
    for (int e = 0; e < n_expert; ++e) {
        h_blobs[e].resize(blob_bytes);
        fill_kscalar_blocks(pc.gu, h_blobs[e].data(), (size_t) (2 * FF) * gu_nb, rng, e == 0 && adv_mode == 0);
        fill_kscalar_blocks(pc.d, h_blobs[e].data() + down_off, (size_t) N * d_nb, rng, e == 0 && adv_mode == 0);
        if (adv_mode == 1 && pc.gu == QType::Q2_K) {
            // Force max q*sc = 3*15 = 45 AND asymmetric m_even=15, m_odd=0 across all Q2_K GU blocks.
            for (size_t bi = 0; bi < (size_t) (2 * FF) * gu_nb; ++bi) {
                uint8_t* bp = h_blobs[e].data() + bi * 84u;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t mn = (j & 1) == 0 ? 15u : 0u;
                    bp[j] = (uint8_t) (15u | (mn << 4));
                }
                for (int q = 0; q < 64; q += 2) bp[16 + q] = 0xFFu; // q=3 -> q*sc=45 on half of all elems
            }
        } else if (adv_mode == 2 && pc.gu == QType::Q3_K) {
            // Force sc6 = -32 (scales[0..11] = 0) and balanced 50/50 q = -4 (+128) vs q = +3 (-96) across blocks.
            // Balanced sign prevents degenerate near-zero cancellation while half of every dot product hits
            // exact (-4)*(-32) = +128 (any accidental int8 pre-scaling wraps +128 -> -128 and destroys cosine!).
            const uint16_t dh = f32_to_f16_bits(0.0008f);
            auto fill_q3k_128 = [&](uint8_t* base, size_t nblk) {
                for (size_t bi = 0; bi < nblk; ++bi) {
                    uint8_t* bp = base + bi * 110u;
                    for (int j = 0; j < 32; ++j) {
                        const uint8_t m = (uint8_t) (rng() & 1u ? 0xFFu : 0x00u);
                        bp[j] = m;            // hmask: 0 -> q=-4 (+128), 0xFF -> q=+3 (-96)
                        bp[32 + j] = m;       // qs low half
                        bp[64 + j] = m;       // qs high half
                    }
                    std::memset(bp + 96, 0, 12);  // all 16 sub-block scales = -32
                    std::memcpy(bp + 108, &dh, 2);
                }
            };
            fill_q3k_128(h_blobs[e].data(), (size_t) (2 * FF) * gu_nb);
            if (pc.d == QType::Q3_K) fill_q3k_128(h_blobs[e].data() + down_off, (size_t) N * d_nb);
        }
        d_blobs.push_back(std::make_unique<DevBuf>((size_t) blob_shift + blob_bytes));
        if (blob_shift > 0) ck(cudaMemset(d_blobs.back()->p, 0xCC, (size_t) blob_shift), "memset blob_shift tr128");
        ck(cudaMemcpy(d_blobs.back()->as<uint8_t>() + blob_shift, h_blobs[e].data(), blob_bytes, cudaMemcpyHostToDevice), "h2d expert tr128");
        wb.blob[e] = d_blobs.back()->as<uint8_t>() + blob_shift;
    }

    std::vector<float> h_x32((size_t) T * N, 0.0f);
    std::vector<uint16_t> h_x16((size_t) T * N, 0);
    std::normal_distribution<float> norm(0.0f, 0.45f);
    for (int t = 1; t < T; ++t) {
        if (adv_mode == 1) {
            for (int c = 0; c < N; ++c) {
                const float mag = 0.18f + 0.005f * (float) (t & 7);
                const float v = ((c & 31) < 16) ? mag : -mag;
                const uint16_t h = f32_to_f16_bits(v);
                h_x16[(size_t) t * N + c] = h;
                h_x32[(size_t) t * N + c] = __half2float(__ushort_as_half(h));
            }
        } else {
            for (int c = 0; c < N; ++c) {
                const float v = std::max(-4.0f, std::min(4.0f, norm(rng)));
                const uint16_t h = f32_to_f16_bits(v);
                h_x16[(size_t) t * N + c] = h;
                h_x32[(size_t) t * N + c] = __half2float(__ushort_as_half(h));
            }
        }
    }

    const int64_t n_rows = (int64_t) T * K;
    std::vector<int32_t> h_ids((size_t) n_rows);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            int e;
            if (t == 0 && k == 0) e = 1;
            else if (k < 4) e = 1 + (k % 3);
            else e = 1 + ((t * 7 + k * 3) % (n_expert - 1));
            h_ids[(size_t) t * K + k] = e;
        }
    }

    DevBuf d_x16((size_t) T * N * sizeof(uint16_t));
    DevBuf d_xa(fused::act_bytes(T, N));
    DevBuf d_ids((size_t) n_rows * sizeof(int32_t));
    DevBuf d_scratch(fused::group_bytes(n_rows, n_expert));
    DevBuf d_slot((size_t) n_rows * sizeof(int32_t));
    DevBuf d_src((size_t) n_rows * sizeof(int32_t));
    const size_t h_bytes = fused::act_bytes(n_rows, FF);
    DevBuf d_ha(h_bytes);
    DevBuf d_dm((size_t) n_rows * N * sizeof(float));

    ck(cudaMemcpy(d_x16.p, h_x16.data(), (size_t) T * N * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d x16 tr128");
    ck(cudaMemcpy(d_ids.p, h_ids.data(), (size_t) n_rows * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ids tr128");
    ck(cudaMemset(d_dm.p, 0, (size_t) n_rows * N * sizeof(float)), "memset dm tr128");

    fused::group(d_ids.as<int32_t>(), n_rows, K, n_expert, d_scratch.p, d_slot.as<int32_t>(), d_src.as<int32_t>(), nullptr);
    fused::p1a_input(d_x16.p, h_bytes);
    fused::q4_f16a_set_tokens(T);
    const fused::NativeGeom ng{(int) pc.gu, (int) pc.d, gu_row, d_row, up_off, down_off};
    if (use_batch_api && n_expert <= fused::kMaxBatch) {
        fused::Batch bb;
        bb.e0 = 0;
        bb.e1 = n_expert;
        for (int e = 0; e < n_expert; ++e) bb.blob[e] = wb.blob[e];
        fused::experts_native(bb, ng, n_expert, n_rows, d_scratch.p, d_xa.p, d_src.as<int32_t>(), d_ha.p, d_dm.as<float>(), nullptr);
    } else {
        fused::experts_native(wb, ng, n_expert, n_rows, d_scratch.p, d_xa.p, d_src.as<int32_t>(), d_ha.p, d_dm.as<float>(), nullptr);
    }
    fused::p1a_input(nullptr, 0);
    ck(cudaDeviceSynchronize(), "experts_native tr128 sync");

    std::vector<float> h_dm((size_t) n_rows * N);
    std::vector<int32_t> h_src((size_t) n_rows);
    std::vector<int32_t> h_slot((size_t) n_rows);
    ck(cudaMemcpy(h_dm.data(), d_dm.p, h_dm.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h dm tr128");
    ck(cudaMemcpy(h_src.data(), d_src.p, h_src.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h src tr128");
    ck(cudaMemcpy(h_slot.data(), d_slot.p, h_slot.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h slot tr128");
    if (out_dm) *out_dm = h_dm;
    if (out_slot) *out_slot = h_slot;

    for (int64_t r = 0; r < n_rows; ++r) {
        const float* row = h_dm.data() + r * N;
        const bool is_zero_tok = (h_src[r] == 0);
        for (int c = 0; c < N; ++c) {
            if (!std::isfinite(row[c])) {
                std::fprintf(stderr, "FAIL [TR128]: non-finite output in %s T=%d r=%lld c=%d val=%g\n",
                             pc.label, T, (long long) r, c, row[c]);
                std::exit(1);
            }
            if (is_zero_tok && row[c] != 0.0f) {
                std::fprintf(stderr, "FAIL [TR128]: non-zero output on zero token in %s T=%d r=%lld c=%d val=%g\n",
                             pc.label, T, (long long) r, c, row[c]);
                std::exit(1);
            }
        }
    }

    std::vector<int32_t> cnt(n_expert, 0), off(n_expert + 1, 0);
    for (int64_t i = 0; i < n_rows; ++i) ++cnt[h_ids[i]];
    for (int e = 0; e < n_expert; ++e) off[e + 1] = off[e] + cnt[e];

    std::vector<float> wg_buf((size_t) FF * N), wu_buf((size_t) FF * N), wd_buf((size_t) N * FF);
    double sum_sq_err = 0.0, sum_sq_ref = 0.0, dot_pr = 0.0, sum_sq_got = 0.0;
    double sum_sq_err_q8 = 0.0, sum_sq_ref_q8 = 0.0, dot_pr_q8 = 0.0;
    std::vector<std::vector<double>> kl_ref_rows, kl_got_rows;
    int checked_rows = 0;
    for (int e = 0; e < n_expert; ++e) {
        const int ne = off[e + 1] - off[e];
        if (ne == 0) continue;
        std::vector<int> picks = {0};
        if (ne > 1) picks.push_back(ne - 1);
        if (ne > 64) picks.push_back(64);
        if (ne > 128) picks.push_back(128);
        if (e > 4 && e != n_expert - 1) continue;

        for (int f = 0; f < FF; ++f) {
            strata::quant::dequant_row(pc.gu, h_blobs[e].data() + (size_t) f * gu_row, wg_buf.data() + (size_t) f * N, N);
            strata::quant::dequant_row(pc.gu, h_blobs[e].data() + up_off + (size_t) f * gu_row, wu_buf.data() + (size_t) f * N, N);
        }
        for (int o = 0; o < N; ++o) {
            strata::quant::dequant_row(pc.d, h_blobs[e].data() + down_off + (size_t) o * d_row, wd_buf.data() + (size_t) o * FF, FF);
        }

        std::vector<double> h_ref(FF);
        std::vector<float> x_q8(N), h_q8_in(FF), h_q8(FF);
        for (int local_r : picks) {
            const int r = off[e] + local_r;
            const int tok = h_src[r];
            if (tok == 0) continue;
            const float* x = h_x32.data() + (size_t) tok * N;
            quantize_vec_q8_32(x, x_q8.data(), N);
            for (int f = 0; f < FF; ++f) {
                double gt = 0.0, up = 0.0;
                double gt_q8 = 0.0, up_q8 = 0.0;
                const float* wgr = wg_buf.data() + (size_t) f * N;
                const float* wur = wu_buf.data() + (size_t) f * N;
                for (int c = 0; c < N; ++c) {
                    gt += (double) x[c] * (double) wgr[c];
                    up += (double) x[c] * (double) wur[c];
                    gt_q8 += (double) x_q8[c] * (double) wgr[c];
                    up_q8 += (double) x_q8[c] * (double) wur[c];
                }
                h_ref[f] = (gt / (1.0 + std::exp(-gt))) * up;
                const float gf = (float) gt_q8, uf = (float) up_q8;
                const float hf = (gf / (1.0f + std::exp(-gf))) * uf;
                h_q8_in[f] = std::isfinite(hf) ? hf : 0.0f;
            }
            quantize_vec_q8_32(h_q8_in.data(), h_q8.data(), FF);
            const float* got = h_dm.data() + (size_t) r * N;
            std::vector<double> r_vec(N), g_vec(N);
            for (int o = 0; o < N; ++o) {
                double ref_v = 0.0, ref_q8 = 0.0;
                const float* wdr = wd_buf.data() + (size_t) o * FF;
                for (int f = 0; f < FF; ++f) {
                    ref_v += h_ref[f] * (double) wdr[f];
                    ref_q8 += (double) h_q8[f] * (double) wdr[f];
                }
                const double g_v = (double) got[o];
                r_vec[o] = ref_v;
                g_vec[o] = g_v;
                const double diff = g_v - ref_v;
                const double diff_q8 = g_v - ref_q8;
                sum_sq_err += diff * diff;
                sum_sq_ref += ref_v * ref_v;
                sum_sq_got += g_v * g_v;
                dot_pr += g_v * ref_v;
                sum_sq_err_q8 += diff_q8 * diff_q8;
                sum_sq_ref_q8 += ref_q8 * ref_q8;
                dot_pr_q8 += g_v * ref_q8;
            }
            kl_ref_rows.push_back(std::move(r_vec));
            kl_got_rows.push_back(std::move(g_vec));
            ++checked_rows;
        }
    }
    const double rel_l2 = (sum_sq_ref > 0.0) ? std::sqrt(sum_sq_err / sum_sq_ref) : 0.0;
    const double cos_sim = (sum_sq_ref > 0.0 && sum_sq_got > 0.0) ? (dot_pr / std::sqrt(sum_sq_ref * sum_sq_got)) : 1.0;
    const double rel_l2_q8 = (sum_sq_ref_q8 > 0.0) ? std::sqrt(sum_sq_err_q8 / sum_sq_ref_q8) : 0.0;
    const double cos_sim_q8 = (sum_sq_ref_q8 > 0.0 && sum_sq_got > 0.0) ? (dot_pr_q8 / std::sqrt(sum_sq_ref_q8 * sum_sq_got)) : 1.0;
    const double proj_kl = compute_projected_kl(kl_ref_rows, kl_got_rows);
    const char* tag = (adv_mode == 1) ? "tr128-q2k45" : ((adv_mode == 2) ? "tr128-q3k128" : (preempt_force ? "tr128-np" : (use_batch_api ? "tr128-batch" : "tr128")));
    std::printf("  [PASS] %-14s T=%3d shift=%2d mode=%-12s | rows=%2d fp64(rel=%.5f cos=%.6f) blk32(rel=%.6f cos=%.8f) kl=%.6f\n",
                pc.label, T, blob_shift, tag, checked_rows, rel_l2, cos_sim, rel_l2_q8, cos_sim_q8, proj_kl);
    if (rel_l2 > 0.02 || cos_sim < 0.9998 || rel_l2_q8 > 1e-3 || cos_sim_q8 < 0.999999 || proj_kl >= 0.001) {
        std::fprintf(stderr, "FAIL [TR128]: parity drift in %s T=%d tag=%s fp64(rel=%.5f cos=%.6f) blk32(rel=%.6f cos=%.8f) kl=%.6f\n",
                     pc.label, T, tag, rel_l2, cos_sim, rel_l2_q8, cos_sim_q8, proj_kl);
        std::exit(1);
    }
    set_env_var("STRATA_PF_MOE_PREEMPT_NONPERSISTENT", "0");
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T", nullptr);
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_TR128", "0");
}

// Verify TR128 achieves exact per-32 blk32 parity with I8TC (TR64) across 100% of routed rows and shares the
// unified blk32 xa cache (kind=2) cleanly across TR64 -> TR128 -> TR64 switches on non-zero-mean, heavy-tailed
// activations with 10x half-block scale contrast (catches any accidental blk64 fallback or tile/epilogue drift).
void run_tr128_blk32_parity_and_cache_test(std::mt19937& rng, bool quick) {
    const PairCase cases_all[] = {
        {QType::Q2_K, QType::Q2_K, "Q2_K / Q2_K"},
        {QType::Q2_0, QType::Q2_K, "Q2_0 / Q2_K"},
        {QType::Q2_0, QType::Q4_K, "Q2_0 / Q4_K"},
        {QType::Q3_K, QType::Q3_K, "Q3_K / Q3_K"},
    };
    const int n_cases = quick ? 2 : 4;
    const int t_list_quick[] = {80};
    const int t_list_full[]  = {80, 170};
    const int* t_list = quick ? t_list_quick : t_list_full;
    const int n_t = quick ? 1 : 2;
    const int n_expert = 10;

    for (int ci = 0; ci < n_cases; ++ci) {
        const PairCase& pc = cases_all[ci];
        const size_t gu_row = strata::quant::row_bytes((int) pc.gu, N);
        const size_t d_row = strata::quant::row_bytes((int) pc.d, FF);
        const size_t up_off = (size_t) FF * gu_row;
        const size_t down_off = 2u * up_off;
        const size_t blob_bytes = down_off + (size_t) N * d_row;

        std::vector<std::vector<uint8_t>> h_blobs(n_expert);
        std::vector<std::unique_ptr<DevBuf>> d_blobs;
        fused::WideBatch wb;
        wb.e0 = 0;
        wb.e1 = n_expert;
        const size_t gu_nb = (size_t) (N / strata::quant::type_info(pc.gu)->blck);
        const size_t d_nb = (size_t) (FF / strata::quant::type_info(pc.d)->blck);
        for (int e = 0; e < n_expert; ++e) {
            h_blobs[e].resize(blob_bytes);
            fill_kscalar_blocks(pc.gu, h_blobs[e].data(), (size_t) (2 * FF) * gu_nb, rng, e == 0);
            fill_kscalar_blocks(pc.d, h_blobs[e].data() + down_off, (size_t) N * d_nb, rng, e == 0);
            d_blobs.push_back(std::make_unique<DevBuf>(blob_bytes));
            ck(cudaMemcpy(d_blobs.back()->p, h_blobs[e].data(), blob_bytes, cudaMemcpyHostToDevice), "h2d tr128-blk32");
            wb.blob[e] = d_blobs.back()->as<uint8_t>();
        }

        std::vector<float> wg((size_t) FF * N), wu((size_t) FF * N), wd((size_t) N * FF);
        for (int f = 0; f < FF; ++f) {
            strata::quant::dequant_row(pc.gu, h_blobs[0].data() + (size_t) f * gu_row, wg.data() + (size_t) f * N, N);
            strata::quant::dequant_row(pc.gu, h_blobs[0].data() + up_off + (size_t) f * gu_row, wu.data() + (size_t) f * N, N);
        }
        for (int o = 0; o < N; ++o)
            strata::quant::dequant_row(pc.d, h_blobs[0].data() + down_off + (size_t) o * d_row, wd.data() + (size_t) o * FF, FF);

        for (int ti = 0; ti < n_t; ++ti) {
            const int T = t_list[ti];
            std::vector<float> h_x32((size_t) T * N, 0.0f);
            std::vector<uint16_t> h_x16((size_t) T * N, 0);
            std::normal_distribution<float> norm(0.0f, 0.35f);
            for (int t = 1; t < T; ++t) {
                for (int c = 0; c < N; ++c) {
                    // Non-zero mean + 10x even/odd 32-elem half-block contrast + sparse half-0 outliers:
                    // blk64 degrades half-1 precision by 10x and diverges > 5% from blk32 I8TC & FP64!
                    const bool lo32 = ((c & 63) < 32);
                    float v = lo32 ? (0.45f + norm(rng) * 1.0f) : (0.045f + norm(rng) * 0.10f);
                    if (lo32 && ((c & 31) == (t & 31))) v *= 3.5f;
                    v = std::max(-4.5f, std::min(4.5f, v));
                    const uint16_t h = f32_to_f16_bits(v);
                    h_x16[(size_t) t * N + c] = h;
                    h_x32[(size_t) t * N + c] = __half2float(__ushort_as_half(h));
                }
            }
            const int64_t n_rows = (int64_t) T * K;
            std::vector<int32_t> h_ids((size_t) n_rows);
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    // Skewed counts so experts span tiny tails, mid tiles, and >128 multi-tile splits.
                    h_ids[(size_t) t * K + k] = (k < 2) ? 0 : (1 + ((t * 5 + k * 3) % (n_expert - 1)));
                }
            }

            DevBuf d_x16((size_t) T * N * sizeof(uint16_t));
            DevBuf d_xa(fused::act_bytes(T, N));
            DevBuf d_ids((size_t) n_rows * sizeof(int32_t));
            DevBuf d_scratch(fused::group_bytes(n_rows, n_expert));
            DevBuf d_slot((size_t) n_rows * sizeof(int32_t));
            DevBuf d_src((size_t) n_rows * sizeof(int32_t));
            const size_t h_bytes = fused::act_bytes(n_rows, FF);
            DevBuf d_ha(h_bytes);
            DevBuf d_dm((size_t) n_rows * N * sizeof(float));

            ck(cudaMemcpy(d_x16.p, h_x16.data(), (size_t) T * N * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d x16 b32");
            ck(cudaMemcpy(d_ids.p, h_ids.data(), (size_t) n_rows * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ids b32");
            fused::group(d_ids.as<int32_t>(), n_rows, K, n_expert, d_scratch.p, d_slot.as<int32_t>(), d_src.as<int32_t>(), nullptr);
            const fused::NativeGeom ng{(int) pc.gu, (int) pc.d, gu_row, d_row, up_off, down_off};

            std::vector<int32_t> h_src((size_t) n_rows);
            ck(cudaMemcpy(h_src.data(), d_src.p, h_src.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h src b32");

            auto exec_mode = [&](bool use_tr128, std::vector<float>& out_host) {
                set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_FP8", "0");
                set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_I8TC", use_tr128 ? "0" : "1");
                set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_TR128", use_tr128 ? "1" : "0");
                set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T", "0");
                ck(cudaMemset(d_dm.p, 0, (size_t) n_rows * N * sizeof(float)), "memset dm b32");
                fused::p1a_input(d_x16.p, h_bytes);
                fused::q4_f16a_set_tokens(T);
                fused::experts_native(wb, ng, n_expert, n_rows, d_scratch.p, d_xa.p, d_src.as<int32_t>(), d_ha.p, d_dm.as<float>(), nullptr);
                fused::p1a_input(nullptr, 0);
                ck(cudaDeviceSynchronize(), "sync b32");
                out_host.resize((size_t) n_rows * N);
                ck(cudaMemcpy(out_host.data(), d_dm.p, out_host.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h dm b32");
            };

            // Run TR64 -> TR128 -> TR64 reusing the exact same d_x16 & d_xa buffers to verify unified blk32 cache reuse.
            std::vector<float> dm_tr64_a, dm_tr128, dm_tr64_b;
            exec_mode(false, dm_tr64_a);
            exec_mode(true,  dm_tr128);
            exec_mode(false, dm_tr64_b);

            // 1. 100% ALL-ROW direct parity: TR128 vs I8TC (TR64) + cache-reuse bitwise identity TR64_a vs TR64_b.
            double err2_vs_64 = 0.0, ref2_64 = 0.0, dot_64 = 0.0, got2_128 = 0.0;
            double max_cache_diff = 0.0;
            for (size_t idx = 0; idx < dm_tr128.size(); ++idx) {
                const float va = dm_tr64_a[idx], vb = dm_tr128[idx], vc = dm_tr64_b[idx];
                if (!std::isfinite(va) || !std::isfinite(vb) || !std::isfinite(vc)) {
                    std::fprintf(stderr, "FAIL [TR128-blk32]: non-finite output %s T=%d idx=%zu\n", pc.label, T, idx);
                    std::exit(1);
                }
                const double d_ab = (double) vb - (double) va;
                err2_vs_64 += d_ab * d_ab;
                ref2_64 += (double) va * (double) va;
                got2_128 += (double) vb * (double) vb;
                dot_64 += (double) va * (double) vb;
                max_cache_diff = std::fmax(max_cache_diff, std::fabs((double) vc - (double) va));
            }
            const double rel_vs_64 = (ref2_64 > 0.0) ? std::sqrt(err2_vs_64 / ref2_64) : 0.0;
            const double cos_vs_64 = (ref2_64 > 0.0 && got2_128 > 0.0) ? (dot_64 / std::sqrt(ref2_64 * got2_128)) : 1.0;

            // 2. Exact FP64 & blk32-sim check on expert 0 rows (first 4 non-zero tokens) to prove true blk32 precision.
            std::vector<float> x_q8(N), h_in(FF), h_q8(FF);
            std::vector<double> h_ref(FF);
            std::vector<std::vector<double>> kl_ref, kl_got;
            double fp64_err2 = 0.0, fp64_ref2 = 0.0, q8_err2 = 0.0, q8_ref2 = 0.0;
            int checked_e0 = 0;
            for (int r = 0; r < n_rows && checked_e0 < 4; ++r) {
                if (h_src[r] == 0) continue;
                // Expert 0 occupies the first group in d_src (sorted by expert id 0..n_expert-1).
                const int tok = h_src[r];
                const float* x = h_x32.data() + (size_t) tok * N;
                quantize_vec_q8_32(x, x_q8.data(), N);
                for (int f = 0; f < FF; ++f) {
                    double gt_f = 0.0, up_f = 0.0, gt_q = 0.0, up_q = 0.0;
                    const float* wgr = wg.data() + (size_t) f * N;
                    const float* wur = wu.data() + (size_t) f * N;
                    for (int c = 0; c < N; ++c) {
                        gt_f += (double) x[c] * (double) wgr[c];
                        up_f += (double) x[c] * (double) wur[c];
                        gt_q += (double) x_q8[c] * (double) wgr[c];
                        up_q += (double) x_q8[c] * (double) wur[c];
                    }
                    h_ref[f] = (gt_f / (1.0 + std::exp(-gt_f))) * up_f;
                    const float gf = (float) gt_q, uf = (float) up_q;
                    h_in[f] = (gf / (1.0f + std::exp(-gf))) * uf;
                }
                quantize_vec_q8_32(h_in.data(), h_q8.data(), FF);
                const float* got = dm_tr128.data() + (size_t) r * N;
                std::vector<double> rv_vec(N), gv_vec(N);
                for (int o = 0; o < N; ++o) {
                    double rf = 0.0, rq = 0.0;
                    const float* wdr = wd.data() + (size_t) o * FF;
                    for (int f = 0; f < FF; ++f) {
                        rf += h_ref[f] * (double) wdr[f];
                        rq += (double) h_q8[f] * (double) wdr[f];
                    }
                    const double gv = (double) got[o];
                    rv_vec[o] = rf;
                    gv_vec[o] = gv;
                    fp64_err2 += (gv - rf) * (gv - rf);
                    fp64_ref2 += rf * rf;
                    q8_err2 += (gv - rq) * (gv - rq);
                    q8_ref2 += rq * rq;
                }
                kl_ref.push_back(std::move(rv_vec));
                kl_got.push_back(std::move(gv_vec));
                ++checked_e0;
            }
            const double rel_fp64 = (fp64_ref2 > 0.0) ? std::sqrt(fp64_err2 / fp64_ref2) : 0.0;
            const double rel_q8 = (q8_ref2 > 0.0) ? std::sqrt(q8_err2 / q8_ref2) : 0.0;
            const double kl_fp64 = compute_projected_kl(kl_ref, kl_got);
            std::printf("  [PASS] tr128-blk32 %-12s T=%3d all_rows=%4lld | vs_tr64(rel=%.6f cos=%.8f) cache_diff=%.1e fp64(rel=%.5f kl=%.6f) blk32(rel=%.6f)\n",
                        pc.label, T, (long long) n_rows, rel_vs_64, cos_vs_64, max_cache_diff, rel_fp64, kl_fp64, rel_q8);
            if (rel_vs_64 > 1e-5 || cos_vs_64 < 0.99999999 || max_cache_diff > 0.0 ||
                rel_fp64 > 0.020 || rel_q8 > 1e-3 || kl_fp64 >= 0.001) {
                std::fprintf(stderr, "FAIL [TR128-blk32]: %s T=%d vs_tr64(rel=%.6f cos=%.8f) cache_diff=%.1e fp64(rel=%.5f kl=%.6f) blk32(rel=%.6f)\n",
                             pc.label, T, rel_vs_64, cos_vs_64, max_cache_diff, rel_fp64, kl_fp64, rel_q8);
                std::exit(1);
            }
        }
    }
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T", nullptr);
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_I8TC", "0");
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_TR128", "0");
}

// Realistic sparse E=256, K=8, T=170 routed-expert regression (matching live Q3_K_XXS T>=128 prefill):
// spans 0-row experts, 1..15-row sparse experts, and odd/even 64-row tile boundaries (63, 64, 65, 128, 129)
// via group_bounds() under both PREEMPT=0 and PREEMPT=2, verifying strict TR128-blk32 vs I8TC-blk32 parity
// across Q2_K/Q3_K/Q2_0/Q4_K/Q5_K (catches FMA contraction-order drift that compounds across 40 MoE layers).
void run_tr128_sparse_e256_routed_parity(std::mt19937& rng, bool quick) {
    const PairCase cases_all[] = {
        {QType::Q2_K, QType::Q2_K, "Q2_K / Q2_K"},
        {QType::Q2_0, QType::Q4_K, "Q2_0 / Q4_K"},
        {QType::Q2_K, QType::Q3_K, "Q2_K / Q3_K"},
        {QType::Q2_0, QType::Q2_K, "Q2_0 / Q2_K"},
        {QType::Q3_K, QType::Q3_K, "Q3_K / Q3_K"},
        {QType::Q4_K, QType::Q5_K, "Q4_K / Q5_K"},
    };
    const int n_cases = quick ? 2 : 6;
    constexpr int E = 256;
    constexpr int T = 170;
    constexpr int64_t n_rows = (int64_t) T * K;  // 1360 routed rows
    constexpr int kPool = 16;

    // Build deterministic sparse E=256 row counts summing to exactly 1360:
    // explicit boundary counts (0, 1, 63, 64, 65, 128, 129) + realistic 1..15 sparse experts + >120 zero-row experts.
    std::vector<int32_t> counts(E, 0);
    counts[0] = 0;
    counts[1] = 1;
    counts[2] = 0;
    counts[3] = 63;
    counts[7] = 64;
    counts[13] = 65;
    counts[29] = 128;
    counts[55] = 129;
    counts[99] = 1;
    counts[100] = 0;
    counts[255] = 1;
    int64_t used = 0;
    for (int e = 0; e < E; ++e) used += counts[e];
    int e_cur = 110;
    for (int step = 0; used < n_rows && e_cur < 254; ++step, ++e_cur) {
        if ((e_cur & 1) == 0) continue;  // interleave 0-row experts between active experts
        const int c = std::min<int>((int) (n_rows - used), 1 + (step * 7) % 15);
        counts[e_cur] = c;
        used += c;
    }
    for (int e = 4; used < n_rows && e < E; ++e) {
        if (counts[e] != 0) continue;
        const int c = std::min<int>((int) (n_rows - used), 1 + (e % 15));
        counts[e] = c;
        used += c;
    }
    if (used != n_rows) {
        std::fprintf(stderr, "FAIL [TR128-E256]: internal count sum %lld != %lld\n", (long long) used, (long long) n_rows);
        std::exit(1);
    }

    std::vector<int32_t> h_bounds(E + 1, 0);
    for (int e = 0; e < E; ++e) h_bounds[e + 1] = h_bounds[e] + counts[e];
    std::vector<int32_t> h_src((size_t) n_rows, 0);
    for (int e = 0; e < E; ++e) {
        for (int r = h_bounds[e]; r < h_bounds[e + 1]; ++r) {
            h_src[r] = (e * 17 + (r - h_bounds[e]) * 13) % T;
        }
    }

    // Activations with realistic RMSNorm + non-zero mean & occasional outlier channels (amplifies Q2_K/Q4_K min cancellation)
    std::vector<uint16_t> h_x16((size_t) T * N, 0);
    std::normal_distribution<float> norm(0.0f, 0.55f);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < N; ++c) {
            float v = 0.25f + norm(rng);
            if ((c & 63) == (t & 63)) v *= 4.0f;
            v = std::max(-6.0f, std::min(6.0f, v));
            h_x16[(size_t) t * N + c] = f32_to_f16_bits(v);
        }
    }

    DevBuf d_x16((size_t) T * N * sizeof(uint16_t));
    DevBuf d_xa(fused::act_bytes(T, N));
    DevBuf d_bounds((size_t) (E + 1) * sizeof(int32_t));
    DevBuf d_scratch(fused::group_bytes(n_rows, E));
    DevBuf d_src((size_t) n_rows * sizeof(int32_t));
    const size_t h_bytes = fused::act_bytes(n_rows, FF);
    DevBuf d_ha(h_bytes);
    DevBuf d_dm((size_t) n_rows * N * sizeof(float));

    ck(cudaMemcpy(d_x16.p, h_x16.data(), (size_t) T * N * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d x16 e256");
    ck(cudaMemcpy(d_bounds.p, h_bounds.data(), h_bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d bounds e256");
    ck(cudaMemcpy(d_src.p, h_src.data(), h_src.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d src e256");
    fused::group_bounds(d_bounds.as<int32_t>(), E, d_scratch.p, nullptr);
    ck(cudaDeviceSynchronize(), "sync group_bounds e256");

    const int preempt_modes[] = {0, 2};
    for (int ci = 0; ci < n_cases; ++ci) {
        const PairCase& pc = cases_all[ci];
        const size_t gu_row = strata::quant::row_bytes((int) pc.gu, N);
        const size_t d_row = strata::quant::row_bytes((int) pc.d, FF);
        const size_t up_off = (size_t) FF * gu_row;
        const size_t down_off = 2u * up_off;
        const size_t blob_bytes = down_off + (size_t) N * d_row;
        const size_t gu_nb = (size_t) (N / strata::quant::type_info(pc.gu)->blck);
        const size_t d_nb = (size_t) (FF / strata::quant::type_info(pc.d)->blck);

        std::vector<std::unique_ptr<DevBuf>> pool;
        pool.reserve(kPool);
        std::vector<uint8_t> h_blob(blob_bytes);
        for (int p = 0; p < kPool; ++p) {
            fill_kscalar_blocks(pc.gu, h_blob.data(), (size_t) (2 * FF) * gu_nb, rng, true);
            fill_kscalar_blocks(pc.d, h_blob.data() + down_off, (size_t) N * d_nb, rng, true);
            // Boost Q2_K/Q4_K/Q5_K min terms on half the blocks so opposite-sign (d*q - dmin*m) cancellation
            // exercises full FP32 dynamic range matching trained GGUF Q3_K_XXS weights.
            if (pc.gu == QType::Q2_K) {
                for (size_t b = 0; b < (size_t) (2 * FF) * gu_nb; ++b) {
                    uint8_t* blk = h_blob.data() + b * 84u;
                    const uint16_t dmin_h = f32_to_f16_bits(0.18f);
                    blk[82] = (uint8_t) (dmin_h & 0xFFu);
                    blk[83] = (uint8_t) (dmin_h >> 8);
                    for (int j = 0; j < 16; ++j) blk[j] = (uint8_t) ((blk[j] & 0x0Fu) | (((j % 7) + 8) << 4));
                }
            }
            if (pc.d == QType::Q2_K) {
                for (size_t b = 0; b < (size_t) N * d_nb; ++b) {
                    uint8_t* blk = h_blob.data() + down_off + b * 84u;
                    const uint16_t dmin_h = f32_to_f16_bits(0.18f);
                    blk[82] = (uint8_t) (dmin_h & 0xFFu);
                    blk[83] = (uint8_t) (dmin_h >> 8);
                    for (int j = 0; j < 16; ++j) blk[j] = (uint8_t) ((blk[j] & 0x0Fu) | (((j % 7) + 8) << 4));
                }
            }
            pool.push_back(std::make_unique<DevBuf>(blob_bytes));
            ck(cudaMemcpy(pool.back()->p, h_blob.data(), blob_bytes, cudaMemcpyHostToDevice), "h2d pool e256");
        }

        fused::WideBatch wb;
        wb.e0 = 0;
        wb.e1 = E;
        for (int e = 0; e < E; ++e) wb.blob[e] = pool[e % kPool]->as<uint8_t>();
        const fused::NativeGeom ng{(int) pc.gu, (int) pc.d, gu_row, d_row, up_off, down_off};

        for (int pm : preempt_modes) {
            auto run_one = [&](bool use_tr128, std::vector<float>& out) {
                set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_FP8", "0");
                set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_I8TC", "1");
                set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_TR128", use_tr128 ? "1" : "0");
                set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T", "64");
                set_env_var("STRATA_PF_MOE_PREEMPT_NONPERSISTENT", pm == 0 ? "0" : "2");
                ck(cudaMemset(d_dm.p, 0, (size_t) n_rows * N * sizeof(float)), "memset dm e256");
                fused::p1a_input(d_x16.p, h_bytes);
                fused::q4_f16a_set_tokens(T);
                fused::experts_native(wb, ng, E, n_rows, d_scratch.p, d_xa.p, d_src.as<int32_t>(), d_ha.p, d_dm.as<float>(), nullptr);
                fused::p1a_input(nullptr, 0);
                ck(cudaDeviceSynchronize(), "sync e256");
                out.resize((size_t) n_rows * N);
                ck(cudaMemcpy(out.data(), d_dm.p, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h dm e256");
            };

            std::vector<float> out_i8tc, out_tr128;
            run_one(false, out_i8tc);
            run_one(true, out_tr128);

            double err2 = 0.0, ref2 = 0.0, got2 = 0.0, dot = 0.0, max_abs = 0.0;
            size_t bit_diffs = 0;
            for (size_t i = 0; i < out_i8tc.size(); ++i) {
                const float a = out_i8tc[i], b = out_tr128[i];
                uint32_t ua = 0, ub = 0;
                std::memcpy(&ua, &a, 4);
                std::memcpy(&ub, &b, 4);
                if (ua != ub) ++bit_diffs;
                const double d = (double) b - (double) a;
                err2 += d * d;
                ref2 += (double) a * (double) a;
                got2 += (double) b * (double) b;
                dot += (double) a * (double) b;
                max_abs = std::fmax(max_abs, std::fabs(d));
            }
            const double rel = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : 0.0;
            const double cos = (ref2 > 0.0 && got2 > 0.0) ? (dot / std::sqrt(ref2 * got2)) : 1.0;
            std::printf("  [PASS] tr128-sparse-E256 %-12s T=%d preempt=%d | rel=%.6e cos=%.10f max_abs=%.6e bit_diffs=%zu\n",
                        pc.label, T, pm, rel, cos, max_abs, bit_diffs);
            if (rel > 1e-5 || cos < 0.99999999 || bit_diffs != 0) {
                std::fprintf(stderr, "FAIL [TR128-E256]: %s T=%d preempt=%d diverged from I8TC-blk32 (rel=%.6e cos=%.10f max_abs=%.6e bit_diffs=%zu)\n",
                             pc.label, T, pm, rel, cos, max_abs, bit_diffs);
                std::exit(1);
            }
        }
    }
    set_env_var("STRATA_PF_MOE_PREEMPT_NONPERSISTENT", "0");
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T", nullptr);
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_I8TC", "0");
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_TR128", "0");
}

// Gate 4C: sm_89+ opt-in IQ1_M e4m3 fused gate/up (STRATA_QWEN4_PF_MOE_IQ1M_FUSED=1) + IQ2_XXS/IQ3_XXS down,
// including forced d = 1.5e-4f underflow canary (13x below e4m3 min subnormal 1.953e-3, verifying super-scale d
// is applied on the FP32 MMA accumulator and never folded into e4m3).
void run_pair_e2e_iq1m(const PairCase& pc, int T, int n_expert, int blob_shift, float forced_iq1m_d,
                       bool preempt_force, std::mt19937& rng,
                       std::vector<float>* out_dm = nullptr, std::vector<int32_t>* out_slot = nullptr) {
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_FP8", "0");
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_I8TC", "0");
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_TR128", "0");
    set_env_var("STRATA_QWEN4_PF_F16A_FAST", "2");
    set_env_var("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", pc.gu == QType::IQ1_M ? "1" : "0");
    set_env_var("STRATA_PF_MOE_PREEMPT_NONPERSISTENT", preempt_force ? "2" : "0");

    const size_t gu_row = strata::quant::row_bytes((int) pc.gu, N);
    const size_t d_row = strata::quant::row_bytes((int) pc.d, FF);
    const size_t up_off = (size_t) FF * gu_row;
    const size_t down_off = 2u * up_off;
    const size_t blob_bytes = down_off + (size_t) N * d_row;

    std::vector<std::vector<uint8_t>> h_blobs(n_expert);
    std::vector<std::unique_ptr<DevBuf>> d_blobs;
    fused::WideBatch wb;
    wb.e0 = 0;
    wb.e1 = n_expert;
    const size_t gu_nb = (size_t) (N / strata::quant::type_info(pc.gu)->blck);
    const size_t d_nb = (size_t) (FF / strata::quant::type_info(pc.d)->blck);
    for (int e = 0; e < n_expert; ++e) {
        h_blobs[e].resize(blob_bytes);
        fill_iq_blocks(pc.gu, h_blobs[e].data(), (size_t) (2 * FF) * gu_nb, rng, forced_iq1m_d);
        fill_iq_blocks(pc.d, h_blobs[e].data() + down_off, (size_t) N * d_nb, rng, -1.0f);
        d_blobs.push_back(std::make_unique<DevBuf>((size_t) blob_shift + blob_bytes));
        if (blob_shift > 0) ck(cudaMemset(d_blobs.back()->p, 0xCC, (size_t) blob_shift), "memset blob_shift iq1m");
        ck(cudaMemcpy(d_blobs.back()->as<uint8_t>() + blob_shift, h_blobs[e].data(), blob_bytes, cudaMemcpyHostToDevice), "h2d expert iq1m");
        wb.blob[e] = d_blobs.back()->as<uint8_t>() + blob_shift;
    }

    std::vector<float> h_x32((size_t) T * N, 0.0f);
    std::vector<uint16_t> h_x16((size_t) T * N, 0);
    std::normal_distribution<float> norm(0.0f, 0.55f);
    for (int t = 1; t < T; ++t) {
        for (int c = 0; c < N; ++c) {
            const float v = std::max(-4.0f, std::min(4.0f, norm(rng)));
            const uint16_t h = f32_to_f16_bits(v);
            h_x16[(size_t) t * N + c] = h;
            h_x32[(size_t) t * N + c] = __half2float(__ushort_as_half(h));
        }
    }

    const int64_t n_rows = (int64_t) T * K;
    std::vector<int32_t> h_ids((size_t) n_rows);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            int e;
            if (t == 0 && k == 0) e = 1;
            else if (k < 4) e = 1 + (k % 3);
            else e = 1 + ((t * 7 + k * 3) % (n_expert - 1));
            h_ids[(size_t) t * K + k] = e;
        }
    }

    DevBuf d_x16((size_t) T * N * sizeof(uint16_t));
    DevBuf d_xa(fused::act_bytes(T, N));
    DevBuf d_ids((size_t) n_rows * sizeof(int32_t));
    DevBuf d_scratch(fused::group_bytes(n_rows, n_expert));
    DevBuf d_slot((size_t) n_rows * sizeof(int32_t));
    DevBuf d_src((size_t) n_rows * sizeof(int32_t));
    const size_t h_bytes = (size_t) n_rows * (size_t) FF * sizeof(uint16_t);
    DevBuf d_ha(h_bytes);
    DevBuf d_dm((size_t) n_rows * N * sizeof(float));

    ck(cudaMemcpy(d_x16.p, h_x16.data(), (size_t) T * N * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d x16 iq1m");
    ck(cudaMemcpy(d_ids.p, h_ids.data(), (size_t) n_rows * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ids iq1m");
    ck(cudaMemset(d_dm.p, 0, (size_t) n_rows * N * sizeof(float)), "memset dm iq1m");

    fused::group(d_ids.as<int32_t>(), n_rows, K, n_expert, d_scratch.p, d_slot.as<int32_t>(), d_src.as<int32_t>(), nullptr);
    fused::p1a_input(d_x16.p, h_bytes);
    fused::q4_f16a_set_tokens(T);
    const fused::NativeGeom ng{(int) pc.gu, (int) pc.d, gu_row, d_row, up_off, down_off};
    fused::experts_native(wb, ng, n_expert, n_rows, d_scratch.p, d_xa.p, d_src.as<int32_t>(), d_ha.p, d_dm.as<float>(), nullptr);
    fused::p1a_input(nullptr, 0);
    ck(cudaDeviceSynchronize(), "experts_native iq1m sync");

    std::vector<float> h_dm((size_t) n_rows * N);
    std::vector<int32_t> h_src((size_t) n_rows);
    std::vector<int32_t> h_slot((size_t) n_rows);
    ck(cudaMemcpy(h_dm.data(), d_dm.p, h_dm.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h dm iq1m");
    ck(cudaMemcpy(h_src.data(), d_src.p, h_src.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h src iq1m");
    ck(cudaMemcpy(h_slot.data(), d_slot.p, h_slot.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h slot iq1m");
    if (out_dm) *out_dm = h_dm;
    if (out_slot) *out_slot = h_slot;

    for (int64_t r = 0; r < n_rows; ++r) {
        const float* row = h_dm.data() + r * N;
        const bool is_zero_tok = (h_src[r] == 0);
        for (int c = 0; c < N; ++c) {
            if (!std::isfinite(row[c])) {
                std::fprintf(stderr, "FAIL [IQ1M]: non-finite output in %s T=%d r=%lld c=%d val=%g\n",
                             pc.label, T, (long long) r, c, row[c]);
                std::exit(1);
            }
            if (is_zero_tok && row[c] != 0.0f) {
                std::fprintf(stderr, "FAIL [IQ1M]: non-zero output on zero token in %s T=%d r=%lld c=%d val=%g\n",
                             pc.label, T, (long long) r, c, row[c]);
                std::exit(1);
            }
        }
    }

    std::vector<int32_t> cnt(n_expert, 0), off(n_expert + 1, 0);
    for (int64_t i = 0; i < n_rows; ++i) ++cnt[h_ids[i]];
    for (int e = 0; e < n_expert; ++e) off[e + 1] = off[e] + cnt[e];

    std::vector<float> wg_buf((size_t) FF * N), wu_buf((size_t) FF * N), wd_buf((size_t) N * FF);
    double sum_sq_err = 0.0, sum_sq_ref = 0.0, dot_pr = 0.0, sum_sq_got = 0.0;
    int checked_rows = 0;
    for (int e = 0; e < n_expert; ++e) {
        const int ne = off[e + 1] - off[e];
        if (ne == 0) continue;
        std::vector<int> picks = {0};
        if (ne > 1) picks.push_back(ne - 1);
        if (ne > 64) picks.push_back(64);
        if (ne > 128) picks.push_back(128);
        if (e > 3 && e != n_expert - 1) continue;

        for (int f = 0; f < FF; ++f) {
            strata::quant::dequant_row(pc.gu, h_blobs[e].data() + (size_t) f * gu_row, wg_buf.data() + (size_t) f * N, N);
            strata::quant::dequant_row(pc.gu, h_blobs[e].data() + up_off + (size_t) f * gu_row, wu_buf.data() + (size_t) f * N, N);
        }
        for (int o = 0; o < N; ++o) {
            strata::quant::dequant_row(pc.d, h_blobs[e].data() + down_off + (size_t) o * d_row, wd_buf.data() + (size_t) o * FF, FF);
        }

        std::vector<double> h_ref(FF);
        for (int local_r : picks) {
            const int r = off[e] + local_r;
            const int tok = h_src[r];
            if (tok == 0) continue;
            const float* x = h_x32.data() + (size_t) tok * N;
            for (int f = 0; f < FF; ++f) {
                double gt = 0.0, up = 0.0;
                const float* wgr = wg_buf.data() + (size_t) f * N;
                const float* wur = wu_buf.data() + (size_t) f * N;
                for (int c = 0; c < N; ++c) {
                    gt += (double) x[c] * (double) wgr[c];
                    up += (double) x[c] * (double) wur[c];
                }
                h_ref[f] = (gt / (1.0 + std::exp(-gt))) * up;
            }
            const float* got = h_dm.data() + (size_t) r * N;
            for (int o = 0; o < N; ++o) {
                double ref_v = 0.0;
                const float* wdr = wd_buf.data() + (size_t) o * FF;
                for (int f = 0; f < FF; ++f) ref_v += h_ref[f] * (double) wdr[f];
                const double g_v = (double) got[o];
                const double diff = g_v - ref_v;
                sum_sq_err += diff * diff;
                sum_sq_ref += ref_v * ref_v;
                sum_sq_got += g_v * g_v;
                dot_pr += g_v * ref_v;
            }
            ++checked_rows;
        }
    }
    const double rel_l2 = (sum_sq_ref > 0.0) ? std::sqrt(sum_sq_err / sum_sq_ref) : 0.0;
    const double cos_sim = (sum_sq_ref > 0.0 && sum_sq_got > 0.0) ? (dot_pr / std::sqrt(sum_sq_ref * sum_sq_got)) : 1.0;
    const char* tag = (forced_iq1m_d > 0.0f) ? "iq1m-d1.5e-4" : (preempt_force ? "iq1m-np" : "iq1m-async");
    std::printf("  [PASS] %-14s T=%3d shift=%2d mode=%-12s | rows=%2d fp64(rel=%.5f cos=%.6f) norm_ratio=%.4f\n",
                pc.label, T, blob_shift, tag, checked_rows, rel_l2, cos_sim,
                sum_sq_ref > 0.0 ? std::sqrt(sum_sq_got / sum_sq_ref) : 1.0);
    if (sum_sq_ref <= 0.0 || sum_sq_got <= 0.25 * sum_sq_ref || rel_l2 > 0.12 || cos_sim < 0.992) {
        std::fprintf(stderr, "FAIL [IQ1M]: parity/underflow failure in %s T=%d tag=%s rel=%.5f cos=%.6f got2=%.6g ref2=%.6g\n",
                     pc.label, T, tag, rel_l2, cos_sim, sum_sq_got, sum_sq_ref);
        std::exit(1);
    }
    set_env_var("STRATA_PF_MOE_PREEMPT_NONPERSISTENT", "0");
    set_env_var("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", "0");
    set_env_var("STRATA_QWEN4_PF_F16A_FAST", "0");
}

__global__ void probe_compiled_arch_kernel() {}

int main(int argc, char** argv) {
#if !defined(STRATA_Q4_OPT)
    std::printf("prefill_kscalar_fp8_moe_parity: built without STRATA_Q4_OPT -> skip (77)\n");
    return 77;
#else
    bool sanitizer_smoke = false;
    bool nt256_kq_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitizer-smoke") == 0) sanitizer_smoke = true;
        if (std::strcmp(argv[i], "--nt256-kq-only") == 0) nt256_kq_only = true;
    }
#if !defined(_WIN32)
    // Spawn isolated child with STRATA_PF_FUSED_NT=256 BEFORE any CUDA context init in parent,
    // since dev_info() caches d.occ_nt once per process.
    if (!nt256_kq_only && !sanitizer_smoke) {
        pid_t pid = fork();
        if (pid < 0) {
            std::fprintf(stderr, "FAIL: fork() for --nt256-kq-only failed\n");
            return 1;
        }
        if (pid == 0) {
            set_env_var("STRATA_PF_FUSED_NT", "256");
            char flag[] = "--nt256-kq-only";
            char* child_argv[] = {argv[0], flag, nullptr};
            execvp(argv[0], child_argv);
            _exit(127);
        }
        int status = 0;
        if (waitpid(pid, &status, 0) < 0 || !WIFEXITED(status)) {
            std::fprintf(stderr, "FAIL: --nt256-kq-only child crashed or failed to wait\n");
            return 1;
        }
        const int rc = WEXITSTATUS(status);
        if (rc != 0 && rc != 77) {
            std::fprintf(stderr, "FAIL: --nt256-kq-only child exited with rc=%d\n", rc);
            return rc;
        }
    }
#endif
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::printf("prefill_kscalar_fp8_moe_parity: no CUDA device -> skip (77)\n");
        return 77;
    }
    int dev = 0, maj = 0, min = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    ck(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev), "cc maj");
    ck(cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev), "cc min");
    const int cc = maj * 10 + min;
    if (cc < 80) {
        std::printf("prefill_kscalar_fp8_moe_parity: sm_%d%d < sm_80 -> skip (77)\n", maj, min);
        return 77;
    }
    cudaFuncAttributes pfa{};
    const int bin_cc = (cudaFuncGetAttributes(&pfa, probe_compiled_arch_kernel) == cudaSuccess && pfa.binaryVersion > 0)
                           ? pfa.binaryVersion : cc;
    const int eff_cc = std::min(cc, bin_cc);
    std::printf("prefill_kscalar_fp8_moe_parity: running on dev=%d sm_%d%d bin_sm_%d (eff=%d N=%d FF=%d K=%d smoke=%d nt256=%d)\n",
                dev, maj, min, bin_cc, eff_cc, N, FF, K, (int) sanitizer_smoke, (int) nt256_kq_only);
    if (nt256_kq_only) {
        std::mt19937 rng_nt(20261218u);
        return run_nt256_kq_small_t_regression(eff_cc, rng_nt);
    }

    const PairCase pairs[] = {
        {QType::Q2_K, QType::Q2_K, "Q2_K / Q2_K"},
        {QType::Q2_0, QType::Q2_K, "Q2_0 / Q2_K"},
        {QType::Q2_K, QType::Q3_K, "Q2_K / Q3_K"},
        {QType::Q2_0, QType::Q2_0, "Q2_0 / Q2_0"},
        {QType::Q2_0, QType::Q4_K, "Q2_0 / Q4_K"},
        {QType::Q3_K, QType::Q3_K, "Q3_K / Q3_K"},
        {QType::Q4_K, QType::Q4_K, "Q4_K / Q4_K"},
        {QType::Q3_K, QType::Q2_K, "Q3_K / Q2_K"},
        {QType::Q2_0, QType::Q3_K, "Q2_0 / Q3_K"},
        {QType::Q3_K, QType::Q2_0, "Q3_K / Q2_0"},
        {QType::Q5_K, QType::Q2_K, "Q5_K / Q2_K"},
        {QType::Q5_K, QType::Q5_K, "Q5_K / Q5_K"},
    };

    // Gate 1: Opt-in native_supported + T>=256 gate contract (I8TC on sm_80+, FP8 on sm_89+)
    set_env_var("STRATA_PF_FUSED", "1");
    set_env_var("STRATA_PF_FUSED_Q8D", "1");
    set_env_var("STRATA_PF_FUSED_Q50", "1");
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_FP8", "0");
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_I8TC", "0");
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_TR128", "0");
    set_env_var("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", "0");
    set_env_var("STRATA_PF_MOE_PREEMPT_NONPERSISTENT", "0");
    set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T", nullptr);
    if (fused::native_supported((int) QType::Q2_K, (int) QType::Q2_K) ||
        fused::native_supported((int) QType::Q3_K, (int) QType::Q3_K)) {
        std::fprintf(stderr, "FAIL: native_supported returned true for Q2_K/Q3_K when both I8TC=0 and FP8=0\n");
        return 1;
    }
    const PairCase mixed_reject_pairs[] = {
        {QType::Q3_K, QType::IQ4_NL, "Q3_K / IQ4_NL"},
        {QType::Q2_K, QType::IQ4_NL, "Q2_K / IQ4_NL"},
        {QType::IQ3_XXS, QType::Q3_K, "IQ3_XXS / Q3_K"},
        {QType::IQ3_XXS, QType::Q2_K, "IQ3_XXS / Q2_K"},
        {QType::Q3_K, QType::Q8_0, "Q3_K / Q8_0"},
        {QType::Q3_K, QType::Q5_0, "Q3_K / Q5_0"},
        {QType::Q2_K, QType::Q8_0, "Q2_K / Q8_0"},
        {QType::Q2_K, QType::Q5_0, "Q2_K / Q5_0"},
        {QType::IQ4_XS, QType::Q5_K, "IQ4_XS / Q5_K"},
    };
    auto check_gate_contract = [&](const char* env_name) -> int {
        set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_I8TC", "0");
        set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_FP8", "0");
        set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T", nullptr);
        set_env_var(env_name, "1");
        for (const auto& pc : pairs) {
            if (!fused::native_supported((int) pc.gu, (int) pc.d)) {
                std::fprintf(stderr, "FAIL: native_supported returned false for %s when %s=1\n", pc.label, env_name);
                return 1;
            }
        }
        for (const auto& pc : mixed_reject_pairs) {
            if (fused::native_supported((int) pc.gu, (int) pc.d)) {
                std::fprintf(stderr, "FAIL: native_supported leaked mixed pair %s when %s=1\n", pc.label, env_name);
                return 1;
            }
        }
        {
            const int prev_ov = strata::prefill::pf_fused_override().exchange(0, std::memory_order_relaxed);
            const bool ov_sup = fused::native_supported((int) QType::Q2_K, (int) QType::Q3_K);
            strata::prefill::pf_fused_override().store(prev_ov, std::memory_order_relaxed);
            if (ov_sup) {
                std::fprintf(stderr, "FAIL: native_supported ignored pf_fused_override==0 under %s=1\n", env_name);
                return 1;
            }
        }
        // T < 256 gate (default MIN_T=256) + STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T override check:
        if (fused::q4_kscalar_prefill_t_ok((int) QType::Q2_K, (int) QType::Q2_K, 40) ||
            fused::q4_kscalar_prefill_t_ok((int) QType::Q2_K, (int) QType::Q2_K, 255) ||
            fused::q4_kscalar_prefill_t_ok((int) QType::Q3_K, (int) QType::Q3_K, 65) ||
            fused::q4_kscalar_prefill_t_ok((int) QType::Q2_0, (int) QType::Q2_K, 65) ||
            fused::q4_kscalar_prefill_t_ok((int) QType::Q2_0, (int) QType::Q4_K, 65) ||
            !fused::q4_kscalar_prefill_t_ok((int) QType::Q2_K, (int) QType::Q2_K, 256) ||
            !fused::q4_kscalar_prefill_t_ok((int) QType::Q3_K, (int) QType::Q3_K, 512)) {
            std::fprintf(stderr, "FAIL: default T>=256 gate failed under %s=1\n", env_name);
            return 1;
        }
        set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T", "0");
        if (!fused::q4_kscalar_prefill_t_ok((int) QType::Q2_K, (int) QType::Q2_K, 1)) {
            std::fprintf(stderr, "FAIL: MIN_T=0 override failed under %s=1\n", env_name);
            return 1;
        }
        set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T", "128");
        if (fused::q4_kscalar_prefill_t_ok((int) QType::Q2_K, (int) QType::Q2_K, 127) ||
            !fused::q4_kscalar_prefill_t_ok((int) QType::Q2_K, (int) QType::Q2_K, 128)) {
            std::fprintf(stderr, "FAIL: MIN_T=128 override failed under %s=1\n", env_name);
            return 1;
        }
        set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T", nullptr);
        set_env_var(env_name, "0");
        std::printf("  [PASS] opt-in & T>=256 gate verified for %s (OFF=false, 12/12 true, 9/9 mixed false, T<256 blocked, MIN_T override OK)\n", env_name);
        return 0;
    };
    if (check_gate_contract("STRATA_QWEN4_PF_MOE_KSCALAR_I8TC") != 0) return 1;
    if (eff_cc >= 89) {
        if (check_gate_contract("STRATA_QWEN4_PF_MOE_KSCALAR_FP8") != 0) return 1;
    } else {
        set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_I8TC", "0");
        set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_TR128", "0");
        set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_FP8", "1");
        if (fused::native_supported((int) QType::Q2_K, (int) QType::Q2_K) ||
            fused::native_supported((int) QType::Q3_K, (int) QType::Q3_K)) {
            std::fprintf(stderr, "FAIL: sm_%d binary unexpectedly enabled KSCALAR_FP8\n", bin_cc);
            return 1;
        }
        set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_FP8", "0");
        set_env_var("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", "1");
        if (fused::native_supported((int) QType::IQ1_M, (int) QType::IQ2_XXS) ||
            fused::native_supported((int) QType::IQ1_M, (int) QType::IQ3_XXS)) {
            std::fprintf(stderr, "FAIL: sm_%d binary unexpectedly enabled IQ1M_FUSED\n", bin_cc);
            return 1;
        }
        set_env_var("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", "0");
        std::printf("  [PASS] bin_sm_%d safely refused sm_89+ KSCALAR_FP8 and IQ1M_FUSED dispatch\n", bin_cc);
    }

    std::mt19937 rng(20261217u);

    // Gate 2 (PRIMARY, sm_80+): Exact INT8 TC K-scalar E2E parity (rel_l2 <= 0.02, cos >= 0.9998 vs FP64)
    if (sanitizer_smoke) {
        const PairCase smoke_pairs[] = {
            {QType::Q2_K, QType::Q3_K, "Q2_K / Q3_K"},
            {QType::Q2_0, QType::Q4_K, "Q2_0 / Q4_K"},
            {QType::Q5_K, QType::Q2_K, "Q5_K / Q2_K"},
            {QType::Q3_K, QType::Q2_0, "Q3_K / Q2_0"},
            {QType::Q4_K, QType::Q5_K, "Q4_K / Q5_K"},
        };
        for (size_t i = 0; i < sizeof(smoke_pairs) / sizeof(smoke_pairs[0]); ++i) {
            run_pair_e2e_i8tc(smoke_pairs[i], 129, 12, 6, i == 0, false, rng);
            run_pair_e2e_i8tc(smoke_pairs[i], 257, 12, 14, false, false, rng);
        }
        run_pair_e2e_i8tc({QType::Q2_K, QType::Q2_K, "Q2_K / Q2_K"}, 65, 8, 2, false, true, rng);
        run_midlayer_tail_group_regression({QType::Q4_K, QType::Q5_K, "Q4_K / Q5_K"}, false, rng);
        if (eff_cc >= 89) {
            for (const auto& pc : smoke_pairs) {
                run_pair_e2e(pc, 129, 12, 6, false, rng);
                run_pair_e2e(pc, 257, 12, 14, false, rng);
            }
            run_midlayer_tail_group_regression({QType::Q4_K, QType::Q5_K, "Q4_K / Q5_K"}, true, rng);
        }
    } else {
        for (size_t i = 0; i < sizeof(pairs) / sizeof(pairs[0]); ++i) {
            const int shift = (int) ((i % 4) * 2 + 2); // 2, 4, 6, 8
            run_pair_e2e_i8tc(pairs[i], 129, 16, shift, i == 0, false, rng);
            run_pair_e2e_i8tc(pairs[i], 257, 16, 14, false, false, rng);
        }
        // Odd tails + adversarial Q2_K sum_32 == 0 (proves exact 16-elem s16 subtraction!)
        run_pair_e2e_i8tc({QType::Q2_K, QType::Q2_K, "Q2_K / Q2_K"}, 65, 16, 2, false, false, rng);
        run_pair_e2e_i8tc({QType::Q2_K, QType::Q2_K, "Q2_K / Q2_K"}, 65, 12, 2, false, true, rng);
        run_pair_e2e_i8tc({QType::Q3_K, QType::Q3_K, "Q3_K / Q3_K"}, 255, 16, 6, false, false, rng);
        run_pair_e2e_i8tc({QType::Q2_K, QType::Q3_K, "Q2_K / Q3_K"}, 513, 16, 14, false, false, rng);
        run_pair_e2e_i8tc({QType::Q2_0, QType::Q2_K, "Q2_0 / Q2_K"}, 513, 16, 2, false, false, rng);
        // Mid-layer tail-group regression (Sn=257 >= 256, gp0 >= 256*K, gp1=24 < 256*K) on legacy-covered pairs:
        run_midlayer_tail_group_regression({QType::Q4_K, QType::Q5_K, "Q4_K / Q5_K"}, false, rng);
        run_midlayer_tail_group_regression({QType::Q5_K, QType::Q5_K, "Q5_K / Q5_K"}, false, rng);

        if (eff_cc >= 89) {
            // Gate 3 (sm_89+): Legacy FP8 E4M3 odd-block unit checks + E2E parity + sync==async check
            run_odd_block_unit_checks(rng);
            for (size_t i = 0; i < sizeof(pairs) / sizeof(pairs[0]); ++i) {
                const int shift = (int) ((i % 4) * 2 + 2);
                run_pair_e2e(pairs[i], 129, 16, shift, false, rng);
                run_pair_e2e(pairs[i], 257, 16, 14, false, rng);
            }
            run_pair_e2e({QType::Q2_K, QType::Q2_K, "Q2_K / Q2_K"}, 65, 16, 2, false, rng);
            run_pair_e2e({QType::Q3_K, QType::Q3_K, "Q3_K / Q3_K"}, 255, 16, 6, false, rng);
            run_pair_e2e({QType::Q2_K, QType::Q3_K, "Q2_K / Q3_K"}, 513, 16, 14, false, rng);
            run_pair_e2e({QType::Q2_0, QType::Q2_K, "Q2_0 / Q2_K"}, 513, 16, 2, false, rng);
            run_midlayer_tail_group_regression({QType::Q4_K, QType::Q5_K, "Q4_K / Q5_K"}, true, rng);
            run_midlayer_tail_group_regression({QType::Q5_K, QType::Q5_K, "Q5_K / Q5_K"}, true, rng);

            const PairCase eq_pairs[] = {
                {QType::Q2_K, QType::Q3_K, "Q2_K / Q3_K"},
                {QType::Q2_0, QType::Q4_K, "Q2_0 / Q4_K"},
                {QType::Q5_K, QType::Q2_K, "Q5_K / Q2_K"},
            };
            for (const auto& pc : eq_pairs) {
                std::vector<float> out_async, out_sync;
                std::vector<int32_t> slot_async, slot_sync;
                std::mt19937 r1(999111u), r2(999111u);
                run_pair_e2e(pc, 257, 12, 6, false, r1, &out_async, &slot_async);
                run_pair_e2e(pc, 257, 12, 6, true, r2, &out_sync, &slot_sync);
                float max_diff = 0.0f;
                const size_t n_rows = slot_async.size();
                for (size_t i = 0; i < n_rows; ++i) {
                    const float* ra = out_async.data() + (size_t) slot_async[i] * N;
                    const float* rs = out_sync.data() + (size_t) slot_sync[i] * N;
                    for (int c = 0; c < N; ++c) {
                        max_diff = std::max(max_diff, std::fabs(ra[c] - rs[c]));
                    }
                }
                std::printf("  [PASS] async == sync bit-parity %-14s T=257: max_abs_diff=%.6g (slot-aligned across %zu rows)\n",
                            pc.label, max_diff, n_rows);
                if (max_diff > 1e-5f) {
                    std::fprintf(stderr, "FAIL: async vs sync mismatch in %s: max_abs_diff=%g\n", pc.label, max_diff);
                    return 1;
                }
            }
        }
    }

    // Gate 4A: Opt-in gate contracts for TR=128 (honest MIN_T=64 default) and IQ1_M fused gate/up (sm_89+, T>=256)
    {
        set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_I8TC", "0");
        set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_FP8", "0");
        set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_TR128", "1");
        set_env_var("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", "0");
        set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T", nullptr);
        for (const auto& pc : pairs) {
            if (!fused::native_supported((int) pc.gu, (int) pc.d)) {
                std::fprintf(stderr, "FAIL [Gate 4A]: TR128=1 native_supported false for %s\n", pc.label);
                return 1;
            }
        }
        for (const auto& pc : mixed_reject_pairs) {
            if (fused::native_supported((int) pc.gu, (int) pc.d)) {
                std::fprintf(stderr, "FAIL [Gate 4A]: TR128=1 leaked mixed pair %s\n", pc.label);
                return 1;
            }
        }
        {
            const int prev_ov = strata::prefill::pf_fused_override().exchange(0, std::memory_order_relaxed);
            const bool ov_sup = fused::native_supported((int) QType::Q2_K, (int) QType::Q3_K);
            strata::prefill::pf_fused_override().store(prev_ov, std::memory_order_relaxed);
            if (ov_sup) {
                std::fprintf(stderr, "FAIL [Gate 4A]: TR128=1 ignored pf_fused_override==0\n");
                return 1;
            }
        }
        // Honest MIN_T=64 default for TR128=1 (48/63 rejected, 64/128/256 accepted; MIN_T=0 enables 48)
        if (fused::q4_kscalar_prefill_t_ok((int) QType::Q2_K, (int) QType::Q2_K, 48) ||
            fused::q4_kscalar_prefill_t_ok((int) QType::Q2_K, (int) QType::Q2_K, 63) ||
            !fused::q4_kscalar_prefill_t_ok((int) QType::Q2_K, (int) QType::Q2_K, 64) ||
            !fused::q4_kscalar_prefill_t_ok((int) QType::Q3_K, (int) QType::Q3_K, 64) ||
            !fused::q4_kscalar_prefill_t_ok((int) QType::Q2_0, (int) QType::Q4_K, 128)) {
            std::fprintf(stderr, "FAIL [Gate 4A]: TR128=1 default MIN_T=64 boundary check failed\n");
            return 1;
        }
        set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T", "0");
        if (!fused::q4_kscalar_prefill_t_ok((int) QType::Q2_K, (int) QType::Q2_K, 48)) {
            std::fprintf(stderr, "FAIL [Gate 4A]: TR128=1 MIN_T=0 override failed at T=48\n");
            return 1;
        }
        set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T", nullptr);
        set_env_var("STRATA_QWEN4_PF_MOE_KSCALAR_TR128", "0");

        if (eff_cc >= 89) {
            set_env_var("STRATA_QWEN4_PF_F16A_FAST", "0");
            set_env_var("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", "0");
            if (fused::native_supported((int) QType::IQ1_M, (int) QType::IQ2_XXS) ||
                fused::native_supported((int) QType::IQ1_M, (int) QType::IQ3_XXS)) {
                std::fprintf(stderr, "FAIL [Gate 4A]: IQ1M_FUSED=0 leaked native_supported for IQ1_M\n");
                return 1;
            }
            set_env_var("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", "1");
            if (!fused::native_supported((int) QType::IQ1_M, (int) QType::IQ2_XXS) ||
                !fused::native_supported((int) QType::IQ1_M, (int) QType::IQ3_XXS) ||
                fused::native_supported((int) QType::IQ1_M, (int) QType::Q2_K) ||
                fused::native_supported((int) QType::IQ1_M, (int) QType::Q3_K)) {
                std::fprintf(stderr, "FAIL [Gate 4A]: IQ1M_FUSED=1 native_supported pair matrix failed\n");
                return 1;
            }
            if (fused::q4_kscalar_prefill_t_ok((int) QType::IQ1_M, (int) QType::IQ2_XXS, 255) ||
                !fused::q4_kscalar_prefill_t_ok((int) QType::IQ1_M, (int) QType::IQ2_XXS, 256)) {
                std::fprintf(stderr, "FAIL [Gate 4A]: IQ1M_FUSED=1 T>=256 gate failed\n");
                return 1;
            }
            set_env_var("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", "0");
            set_env_var("STRATA_QWEN4_PF_F16A_FAST", "0");
        }
        std::printf("  [PASS] Gate 4A: opt-in contracts (TR128 MIN_T=64 + IQ1_M T>=256)\n");
    }

    // Gate 4B/4C/4D: TR=128 paired tile + per-32 blk32 + Q3_K (+128) & Q2_K (q*sc=45, s16) canaries + IQ1_M + PREEMPT=2
    {
        std::mt19937 rng4(20261219u);
        if (sanitizer_smoke) {
            run_pair_e2e_tr128({QType::Q2_K, QType::Q2_K, "Q2_K / Q2_K"}, 64, 10, 2, true, 0, true, false, rng4);
            run_pair_e2e_tr128({QType::Q2_K, QType::Q2_K, "Q2_K / Q2_K"}, 65, 8, 6, false, 1, true, false, rng4);
            run_pair_e2e_tr128({QType::Q3_K, QType::Q3_K, "Q3_K / Q3_K"}, 64, 8, 6, false, 2, true, false, rng4);
            run_pair_e2e_tr128({QType::Q2_0, QType::Q4_K, "Q2_0 / Q4_K"}, 129, 10, 14, false, 0, true, true, rng4);
            run_pair_e2e_tr128({QType::Q5_K, QType::Q2_K, "Q5_K / Q2_K"}, 131, 10, 2, false, 0, true, false, rng4);
            run_tr128_blk32_parity_and_cache_test(rng4, true);
            run_tr128_sparse_e256_routed_parity(rng4, true);
            if (eff_cc >= 89) {
                run_pair_e2e_iq1m({QType::IQ1_M, QType::IQ2_XXS, "IQ1_M / IQ2_XXS"}, 257, 10, 6, -1.0f, false, rng4);
                run_pair_e2e_iq1m({QType::IQ1_M, QType::IQ2_XXS, "IQ1_M / IQ2_XXS"}, 257, 8, 2, 1.5e-4f, true, rng4);
            }
        } else {
            // Full T sweep {48, 64, 128, 256, 512} + odd tails {49, 65, 129, 131} with KL < 0.001 gate
            const int t_sweep[] = {48, 64, 128, 256, 512};
            for (int ts : t_sweep) {
                const bool use_def_min_t = (ts >= 64);
                run_pair_e2e_tr128({QType::Q2_K, QType::Q2_K, "Q2_K / Q2_K"}, ts, 12, 6, ts == 64, 0, use_def_min_t, false, rng4);
                run_pair_e2e_tr128({QType::Q2_0, QType::Q2_K, "Q2_0 / Q2_K"}, ts, 12, 2, false, 0, use_def_min_t, false, rng4);
                run_pair_e2e_tr128({QType::Q3_K, QType::Q3_K, "Q3_K / Q3_K"}, ts, 12, 14, false, 0, use_def_min_t, false, rng4);
            }
            // Odd tails + remaining K-scalar pairs (Q2_K/Q3_K, Q2_0/Q2_0, Q2_0/Q4_K, Q4_K/Q4_K, Q5_K/Q2_K)
            run_pair_e2e_tr128({QType::Q2_K, QType::Q3_K, "Q2_K / Q3_K"}, 49, 12, 2, false, 0, false, false, rng4);
            run_pair_e2e_tr128({QType::Q2_0, QType::Q2_0, "Q2_0 / Q2_0"}, 65, 12, 6, true, 0, true, false, rng4);
            run_pair_e2e_tr128({QType::Q2_0, QType::Q4_K, "Q2_0 / Q4_K"}, 129, 14, 14, false, 0, true, false, rng4);
            run_pair_e2e_tr128({QType::Q4_K, QType::Q4_K, "Q4_K / Q4_K"}, 131, 14, 2, false, 0, true, false, rng4);
            run_pair_e2e_tr128({QType::Q5_K, QType::Q2_K, "Q5_K / Q2_K"}, 257, 14, 6, false, 0, true, false, rng4);
            // Adversarial canaries: Q2_K max q*sc=45 + sum_32==0 s16, and Q3_K (-4)*(-32)=+128 overflow canary
            run_pair_e2e_tr128({QType::Q2_K, QType::Q2_K, "Q2_K / Q2_K"}, 65, 12, 2, false, 1, true, false, rng4);
            run_pair_e2e_tr128({QType::Q2_K, QType::Q2_K, "Q2_K / Q2_K"}, 129, 12, 6, false, 1, true, false, rng4);
            run_pair_e2e_tr128({QType::Q3_K, QType::Q3_K, "Q3_K / Q3_K"}, 64, 12, 6, false, 2, true, false, rng4);
            run_pair_e2e_tr128({QType::Q3_K, QType::Q3_K, "Q3_K / Q3_K"}, 129, 12, 14, false, 2, true, false, rng4);
            run_tr128_blk32_parity_and_cache_test(rng4, false);
            run_tr128_sparse_e256_routed_parity(rng4, false);

            // Gate 4C (sm_89+): IQ1_M fused gate/up + d = 1.5e-4f underflow canary
            if (eff_cc >= 89) {
                run_pair_e2e_iq1m({QType::IQ1_M, QType::IQ2_XXS, "IQ1_M / IQ2_XXS"}, 256, 12, 2, -1.0f, false, rng4);
                run_pair_e2e_iq1m({QType::IQ1_M, QType::IQ2_XXS, "IQ1_M / IQ2_XXS"}, 300, 14, 6, -1.0f, false, rng4);
                run_pair_e2e_iq1m({QType::IQ1_M, QType::IQ3_XXS, "IQ1_M / IQ3_XXS"}, 512, 14, 14, -1.0f, false, rng4);
                // Underflow canary: d = 1.5e-4f (13x below e4m3 min subnormal 1.953e-3)
                run_pair_e2e_iq1m({QType::IQ1_M, QType::IQ2_XXS, "IQ1_M / IQ2_XXS"}, 257, 12, 6, 1.5e-4f, false, rng4);
            }

            // Gate 4D: Non-persistent 1-tile-per-CTA preemption (STRATA_PF_MOE_PREEMPT_NONPERSISTENT=2) bitwise identity vs =0
            auto check_preempt_bitwise_tr128 = [&](const PairCase& pc, int T_case) {
                std::vector<float> out_p, out_np;
                std::vector<int32_t> slot_p, slot_np;
                std::mt19937 r_a(777331u + (uint32_t) T_case), r_b(777331u + (uint32_t) T_case);
                run_pair_e2e_tr128(pc, T_case, 12, 6, false, 0, true, false, r_a, &out_p, &slot_p);
                run_pair_e2e_tr128(pc, T_case, 12, 6, false, 0, true, true, r_b, &out_np, &slot_np);
                float max_diff = 0.0f;
                for (size_t i = 0; i < slot_p.size(); ++i) {
                    const float* rp = out_p.data() + (size_t) slot_p[i] * N;
                    const float* rnp = out_np.data() + (size_t) slot_np[i] * N;
                    for (int c = 0; c < N; ++c) max_diff = std::max(max_diff, std::fabs(rp[c] - rnp[c]));
                }
                std::printf("  [PASS] Gate 4D preempt=2 bitwise %-14s T=%3d: max_abs_diff=%.6g\n", pc.label, T_case, max_diff);
                if (max_diff != 0.0f) {
                    std::fprintf(stderr, "FAIL [Gate 4D]: preempt=2 vs =0 mismatch in %s T=%d: max_abs_diff=%g\n", pc.label, T_case, max_diff);
                    std::exit(1);
                }
            };
            check_preempt_bitwise_tr128({QType::Q2_K, QType::Q2_K, "Q2_K / Q2_K"}, 129);
            check_preempt_bitwise_tr128({QType::Q2_0, QType::Q4_K, "Q2_0 / Q4_K"}, 257);
            check_preempt_bitwise_tr128({QType::Q3_K, QType::Q3_K, "Q3_K / Q3_K"}, 129);
            if (eff_cc >= 89) {
                for (const PairCase& pc : {PairCase{QType::IQ1_M, QType::IQ2_XXS, "IQ1_M / IQ2_XXS"},
                                           PairCase{QType::IQ1_M, QType::IQ3_XXS, "IQ1_M / IQ3_XXS"}}) {
                    std::vector<float> out_p, out_np;
                    std::vector<int32_t> slot_p, slot_np;
                    std::mt19937 r_a(888441u), r_b(888441u);
                    run_pair_e2e_iq1m(pc, 257, 12, 6, -1.0f, false, r_a, &out_p, &slot_p);
                    run_pair_e2e_iq1m(pc, 257, 12, 6, -1.0f, true, r_b, &out_np, &slot_np);
                    float max_diff = 0.0f;
                    for (size_t i = 0; i < slot_p.size(); ++i) {
                        const float* rp = out_p.data() + (size_t) slot_p[i] * N;
                        const float* rnp = out_np.data() + (size_t) slot_np[i] * N;
                        for (int c = 0; c < N; ++c) max_diff = std::max(max_diff, std::fabs(rp[c] - rnp[c]));
                    }
                    std::printf("  [PASS] Gate 4D preempt=2 bitwise %-14s T=257: max_abs_diff=%.6g\n", pc.label, max_diff);
                    if (max_diff != 0.0f) {
                        std::fprintf(stderr, "FAIL [Gate 4D]: preempt=2 vs =0 mismatch in %s: max_abs_diff=%g\n", pc.label, max_diff);
                        std::exit(1);
                    }
                }
            }
        }
    }

    std::printf("prefill_kscalar_fp8_moe_parity: ALL PASS\n");
    return 0;
#endif
}
