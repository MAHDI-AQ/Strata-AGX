// engine/src/agx/cuda/hc_wide_fused_agx.cu - Lane A Hyper-Connection vec128 write & exact FP64 router.
//
// Standalone -rdc=false CUDA sidecar TU (0 new __global__ kernels in upstream kernels.cu).
// Transplants verified kernels from Strata-AGX main (977aa8f6c):
//   - gr_write_norm_rs_tok_vec128_kernel (B-11: decoupled vec128 HC write + optional combine/DM16/inject)
//   - moe_combine_add_kernel / moe_combine4_add_kernel
//   - route_exact_fp64_kernel (B-05b: exact FP64 warp softmax + monotone-bracket reduction, KL=0.0)
//
// Strictly gated behind STRATA_AGX_EXT (q4_lite only -> flash_next 0-byte / 0-symbol diff)
// and runtime opt-in flags (STRATA_HC_VEC128_WRITE, STRATA_PF_ROUTER_FP64; default 0).

#if defined(STRATA_AGX_EXT) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)

#include "strata/agx/dispatch_prefill.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/router_top10.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace strata::agx::prefill {
namespace {

constexpr int N = strata::core::kCompiledGeometry.n_embd;
constexpr int HC = strata::core::kCompiledGeometry.hc;
constexpr int D = N * HC;
constexpr int KU = strata::core::kCompiledGeometry.n_expert_used;
constexpr int GRW_PER4 = (N / 4) / 256;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ double shfl_double_lane(double v, int src_lane) {
    const int lo = __shfl_sync(0xffffffffu, __double2loint(v), src_lane, 32);
    const int hi = __shfl_sync(0xffffffffu, __double2hiint(v), src_lane, 32);
    return __hiloint2double(hi, lo);
}

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ uint16_t bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 64u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ uint16_t bf_lo(float f, uint16_t hi) {
    return bf(f - __uint_as_float(static_cast<uint32_t>(hi) << 16));
}

__device__ __forceinline__ uint16_t hf_sat(float f) {
    if (f > 65504.0f && !isinf(f)) f = 65504.0f;
    else if (f < -65504.0f && !isinf(f)) f = -65504.0f;
    return __half_as_ushort(__float2half_rn(f));
}

__device__ __forceinline__ uint16_t act16(float f) { return bf(f); }

__device__ __forceinline__ uint16_t bf_to_hf_conv(uint16_t h) {
    return hf_sat(__uint_as_float(static_cast<uint32_t>(h) << 16));
}

__device__ __forceinline__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    float t = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
    if (w == 0) t = warp_sum(t);
    if (threadIdx.x == 0) sh[0] = t;
    __syncthreads();
    return sh[0];
}

// Decoupled vec128 hyper-connection write + RMSNorm [+ fused MoE combine (FP32 or DM16)] [+ next-half inject].
template <bool FUSE_INJ, bool FUSE_COMBINE, bool DM16 = false>
__global__ void __launch_bounds__(256, 4) gr_write_norm_rs_tok_vec128_agx_kernel(
    float* __restrict__ R,
    const float* __restrict__ bo,
    const void* __restrict__ dm_ptr,
    const int32_t* __restrict__ slot,
    const float* __restrict__ moe_w,
    const float* __restrict__ shared,
    const float* __restrict__ sg,
    const float* __restrict__ inj, int64_t inj_ld,
    const float* __restrict__ w_norm,
    const uint16_t* __restrict__ w_inj,
    float eps,
    float* __restrict__ rs_out,
    uint16_t* __restrict__ xn16,
    uint16_t* __restrict__ xn16_lo,
    float* __restrict__ inj_out,
    int64_t ldx, int f16img) {
    if constexpr (N != 2048 || GRW_PER4 != 2) {
        (void) R; (void) bo; (void) dm_ptr; (void) slot; (void) moe_w; (void) shared; (void) sg;
        (void) inj; (void) inj_ld; (void) w_norm; (void) w_inj; (void) eps; (void) rs_out;
        (void) xn16; (void) xn16_lo; (void) inj_out; (void) ldx; (void) f16img;
        return;
    } else {
        __shared__ float sh[32];
        __shared__ __align__(16) float xs[N];
        __shared__ float s_sc[HC];
        __shared__ int64_t s_row[FUSE_COMBINE ? KU : 1];
        __shared__ float s_w[FUSE_COMBINE ? KU : 1];
        __shared__ float s_sg;
        __shared__ float inj_sh[FUSE_INJ ? HC : 1][8];

        const int tid = threadIdx.x;
        const int64_t t = static_cast<int64_t>(blockIdx.x);
        const int d4_0 = 2 * tid;
        const int d4_1 = d4_0 + 1;

        if (tid < HC) s_sc[tid] = 2.0f * sigm(inj[t * inj_ld + tid] / static_cast<float>(HC));
        if constexpr (FUSE_COMBINE) {
            if (tid < KU) {
                s_row[tid] = static_cast<int64_t>(slot[t * KU + tid]);
                s_w[tid] = moe_w[t * KU + tid];
            }
            if (tid == 0) s_sg = sigm(sg[t]);
        }
        __syncthreads();

        float4 bo0, bo1;
        if constexpr (FUSE_COMBINE) {
            bo0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            bo1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int e = 0; e < KU; ++e) {
                const float we = s_w[e];
                const int64_t r = s_row[e];
                if constexpr (DM16) {
                    const uint4 u = __ldg(reinterpret_cast<const uint4*>(
                        reinterpret_cast<const uint16_t*>(dm_ptr) + r * N) + tid);
                    const __half2* h2 = reinterpret_cast<const __half2*>(&u);
                    const float2 f0 = __half22float2(h2[0]);
                    const float2 f1 = __half22float2(h2[1]);
                    const float2 f2 = __half22float2(h2[2]);
                    const float2 f3 = __half22float2(h2[3]);
                    bo0.x = fmaf(we, f0.x, bo0.x); bo0.y = fmaf(we, f0.y, bo0.y);
                    bo0.z = fmaf(we, f1.x, bo0.z); bo0.w = fmaf(we, f1.y, bo0.w);
                    bo1.x = fmaf(we, f2.x, bo1.x); bo1.y = fmaf(we, f2.y, bo1.y);
                    bo1.z = fmaf(we, f3.x, bo1.z); bo1.w = fmaf(we, f3.y, bo1.w);
                } else {
                    const float4* dm4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(dm_ptr) + r * N);
                    const float4 v0 = __ldg(dm4 + d4_0);
                    const float4 v1 = __ldg(dm4 + d4_1);
                    bo0.x = fmaf(we, v0.x, bo0.x); bo0.y = fmaf(we, v0.y, bo0.y);
                    bo0.z = fmaf(we, v0.z, bo0.z); bo0.w = fmaf(we, v0.w, bo0.w);
                    bo1.x = fmaf(we, v1.x, bo1.x); bo1.y = fmaf(we, v1.y, bo1.y);
                    bo1.z = fmaf(we, v1.z, bo1.z); bo1.w = fmaf(we, v1.w, bo1.w);
                }
            }
            const float g = s_sg;
            const float4* sh4 = reinterpret_cast<const float4*>(shared + t * N);
            const float4 sh0 = __ldg(sh4 + d4_0);
            const float4 sh1 = __ldg(sh4 + d4_1);
            bo0 = make_float4(bo0.x + sh0.x * g, bo0.y + sh0.y * g, bo0.z + sh0.z * g, bo0.w + sh0.w * g);
            bo1 = make_float4(bo1.x + sh1.x * g, bo1.y + sh1.y * g, bo1.z + sh1.z * g, bo1.w + sh1.w * g);
        } else {
            const float4* bo4 = reinterpret_cast<const float4*>(bo + t * N);
            bo0 = __ldg(bo4 + d4_0);
            bo1 = __ldg(bo4 + d4_1);
        }

        float inj_acc[FUSE_INJ ? HC : 1];
        if constexpr (FUSE_INJ) {
#pragma unroll
            for (int j = 0; j < HC; ++j) inj_acc[j] = 0.0f;
        }

#pragma unroll 1
        for (int c = 0; c < HC; ++c) {
            const int64_t row = t * HC + c;
            const int64_t xo = t * ldx + static_cast<int64_t>(c) * N;
            const float sc = s_sc[c];
            float4* r4 = reinterpret_cast<float4*>(R + row * N);
            const float4* w4 = reinterpret_cast<const float4*>(w_norm + static_cast<int64_t>(c) * N);
            const float4 rv0 = r4[d4_0];
            const float4 rv1 = r4[d4_1];
            const float4 xv0 = make_float4(rv0.x + sc * bo0.x, rv0.y + sc * bo0.y,
                                           rv0.z + sc * bo0.z, rv0.w + sc * bo0.w);
            const float4 xv1 = make_float4(rv1.x + sc * bo1.x, rv1.y + sc * bo1.y,
                                           rv1.z + sc * bo1.z, rv1.w + sc * bo1.w);
            r4[d4_0] = xv0;
            r4[d4_1] = xv1;
            reinterpret_cast<float4*>(xs)[d4_0] = xv0;
            reinterpret_cast<float4*>(xs)[d4_1] = xv1;
            __syncthreads();

            float ss = 0.0f;
#pragma unroll
            for (int d = tid; d < N; d += 256) ss += xs[d] * xs[d];
            const float rs = rsqrtf(block_sum(ss, sh) / static_cast<float>(N) + eps);
            if (tid == 0) rs_out[row] = rs;

            const float4 wv0 = __ldg(w4 + d4_0);
            const float4 wv1 = __ldg(w4 + d4_1);
            const float y0 = xv0.x * rs * wv0.x, y1 = xv0.y * rs * wv0.y;
            const float y2 = xv0.z * rs * wv0.z, y3 = xv0.w * rs * wv0.w;
            const float y4 = xv1.x * rs * wv1.x, y5 = xv1.y * rs * wv1.y;
            const float y6 = xv1.z * rs * wv1.z, y7 = xv1.w * rs * wv1.w;
            const uint16_t h0 = act16(y0), h1 = act16(y1), h2 = act16(y2), h3 = act16(y3);
            const uint16_t h4 = act16(y4), h5 = act16(y5), h6 = act16(y6), h7 = act16(y7);
            const uint16_t o0 = f16img ? bf_to_hf_conv(h0) : h0, o1 = f16img ? bf_to_hf_conv(h1) : h1;
            const uint16_t o2 = f16img ? bf_to_hf_conv(h2) : h2, o3 = f16img ? bf_to_hf_conv(h3) : h3;
            const uint16_t o4 = f16img ? bf_to_hf_conv(h4) : h4, o5 = f16img ? bf_to_hf_conv(h5) : h5;
            const uint16_t o6 = f16img ? bf_to_hf_conv(h6) : h6, o7 = f16img ? bf_to_hf_conv(h7) : h7;
            if (xn16) {
                reinterpret_cast<uint4*>(xn16 + xo)[tid] = make_uint4(
                    static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16),
                    static_cast<uint32_t>(o2) | (static_cast<uint32_t>(o3) << 16),
                    static_cast<uint32_t>(o4) | (static_cast<uint32_t>(o5) << 16),
                    static_cast<uint32_t>(o6) | (static_cast<uint32_t>(o7) << 16));
            }
            if (xn16_lo) {
                reinterpret_cast<uint4*>(xn16_lo + xo)[tid] = make_uint4(
                    static_cast<uint32_t>(bf_lo(y0, h0)) | (static_cast<uint32_t>(bf_lo(y1, h1)) << 16),
                    static_cast<uint32_t>(bf_lo(y2, h2)) | (static_cast<uint32_t>(bf_lo(y3, h3)) << 16),
                    static_cast<uint32_t>(bf_lo(y4, h4)) | (static_cast<uint32_t>(bf_lo(y5, h5)) << 16),
                    static_cast<uint32_t>(bf_lo(y6, h6)) | (static_cast<uint32_t>(bf_lo(y7, h7)) << 16));
            }
            if constexpr (FUSE_INJ) {
                const float fx0 = __uint_as_float(static_cast<uint32_t>(h0) << 16);
                const float fx1 = __uint_as_float(static_cast<uint32_t>(h1) << 16);
                const float fx2 = __uint_as_float(static_cast<uint32_t>(h2) << 16);
                const float fx3 = __uint_as_float(static_cast<uint32_t>(h3) << 16);
                const float fx4 = __uint_as_float(static_cast<uint32_t>(h4) << 16);
                const float fx5 = __uint_as_float(static_cast<uint32_t>(h5) << 16);
                const float fx6 = __uint_as_float(static_cast<uint32_t>(h6) << 16);
                const float fx7 = __uint_as_float(static_cast<uint32_t>(h7) << 16);
#pragma unroll
                for (int j = 0; j < HC; ++j) {
                    const uint4 wi4 = __ldg(reinterpret_cast<const uint4*>(
                        w_inj + static_cast<int64_t>(j) * D + static_cast<int64_t>(c) * N) + tid);
                    inj_acc[j] = fmaf(fx0, __uint_as_float(wi4.x << 16), inj_acc[j]);
                    inj_acc[j] = fmaf(fx1, __uint_as_float(wi4.x & 0xffff0000u), inj_acc[j]);
                    inj_acc[j] = fmaf(fx2, __uint_as_float(wi4.y << 16), inj_acc[j]);
                    inj_acc[j] = fmaf(fx3, __uint_as_float(wi4.y & 0xffff0000u), inj_acc[j]);
                    inj_acc[j] = fmaf(fx4, __uint_as_float(wi4.z << 16), inj_acc[j]);
                    inj_acc[j] = fmaf(fx5, __uint_as_float(wi4.z & 0xffff0000u), inj_acc[j]);
                    inj_acc[j] = fmaf(fx6, __uint_as_float(wi4.w << 16), inj_acc[j]);
                    inj_acc[j] = fmaf(fx7, __uint_as_float(wi4.w & 0xffff0000u), inj_acc[j]);
                }
            }
            __syncthreads();
        }

        if constexpr (FUSE_INJ) {
#pragma unroll
            for (int j = 0; j < HC; ++j) {
                const float s = warp_sum(inj_acc[j]);
                if ((tid & 31) == 0) inj_sh[j][tid >> 5] = s;
            }
            __syncthreads();
            if (tid < HC) {
                float tot = 0.0f;
#pragma unroll
                for (int wi_idx = 0; wi_idx < 8; ++wi_idx) tot += inj_sh[tid][wi_idx];
                inj_out[t * HC + tid] = tot;
            }
        }
    }
}

// Exact FP64 full-256/512 softmax + monotone-bracket warp reduction + FP64 renorm (B-05b, KL=0.0, 0 spills).
template <int REG>
__global__ void __launch_bounds__(256) route_exact_fp64_agx_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ wout,
    int64_t T, int64_t ld) {
    const int64_t t = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    const float* lg = logits + t * ld;

    // Pass 1: exact order-independent warp max.
    float mx = -INFINITY;
#pragma unroll 1
    for (int i = 0; i < REG; ++i) {
        const float v = lg[lane + i * 32];
        const float clean = __isnanf(v) ? -3.402823466e+38f : v;
        mx = fmaxf(mx, clean);
    }
    mx = warp_max(mx);

    // Pass 2: FP64 exp(l - mx) sum with monotone-bracket check matching router_top10_fast_kernel.
    double part = 0.0;
    float p[REG];
#pragma unroll 1
    for (int i = 0; i < REG; ++i) {
        const float v = lg[lane + i * 32];
        const float clean = __isnanf(v) ? -3.402823466e+38f : v;
        const double ex_i = exp(static_cast<double>(clean) - static_cast<double>(mx));
        part += ex_i;
    }

    double tot = part;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        tot += __shfl_xor_sync(0xffffffffu, tot, mask, 32);
    }
    const double lo = tot * (1.0 - 0x1p-40), hi = tot * (1.0 + 0x1p-40);
    const float f_lo = static_cast<float>(1.0 / hi);
    const float f_hi = static_cast<float>(1.0 / lo);
    float inv;
    if (tot >= 1.0 && hi < 1e300 && f_lo == f_hi) {
        inv = f_lo;
    } else {
        // Rare (<0.1%) fallback: exact ascending e = 0..(REG*32-1) FP64 sum on lane 0.
        double exact_tot = 0.0;
        for (int i = 0; i < REG; ++i) {
            const float v = lg[lane + i * 32];
            const float clean = __isnanf(v) ? -3.402823466e+38f : v;
            const double ex_i = exp(static_cast<double>(clean) - static_cast<double>(mx));
            for (int l = 0; l < 32; ++l) {
                const double val = shfl_double_lane(ex_i, l);
                if (lane == 0) exact_tot += val;
            }
        }
        inv = __shfl_sync(0xffffffffu, static_cast<float>(1.0 / exact_tot), 0, 32);
    }

    // Pass 3: compute normalized FP32 probabilities matching ascending FP64 scale.
#pragma unroll 1
    for (int i = 0; i < REG; ++i) {
        const float v = lg[lane + i * 32];
        const float clean = __isnanf(v) ? -3.402823466e+38f : v;
        const double ex_i = exp(static_cast<double>(clean) - static_cast<double>(mx));
        float prob = static_cast<float>(ex_i) * inv;
        if (isnan(prob)) prob = -FLT_MAX;
        p[i] = prob;
    }

    // Top-KU selection with ascending expert-id tie-break and FP64 renorm.
    float selected = 0.0f;
    double selected_sum = 0.0;
    int sel_id = 0;
#pragma unroll
    for (int rank = 0; rank < KU; ++rank) {
        float best = p[0];
        int ex = lane;
#pragma unroll
        for (int i = 1; i < REG; ++i) {
            if (p[i] > best) { best = p[i]; ex = lane + i * 32; }
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, m);
            const int oi = __shfl_xor_sync(0xffffffffu, ex, m);
            if (ob > best || (ob == best && oi < ex)) { best = ob; ex = oi; }
        }
        if ((ex & 31) == lane) {
            const int idx = ex >> 5;
#pragma unroll
            for (int i = 0; i < REG; ++i) if (i == idx) p[i] = -INFINITY;
        }
        if (rank == lane) { selected = best; sel_id = ex; }
        selected_sum += static_cast<double>(best);
    }
    const double denom_d = selected_sum > 6.103515625e-5 ? selected_sum : 6.103515625e-5;
    if (lane < KU) {
        ids[t * KU + lane] = sel_id;
        wout[t * KU + lane] = static_cast<float>(static_cast<double>(selected) / denom_d);
    }
}

__global__ void moe_combine_add_agx_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                           const float* __restrict__ w, float* __restrict__ acc, int64_t T) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < KU; ++k) s += w[t * KU + k] * Dm[static_cast<int64_t>(slot[t * KU + k]) * N + d];
    acc[i] += s;
}

__global__ void moe_combine4_add_agx_kernel(const float4* __restrict__ Dm, const int32_t* __restrict__ slot,
                                            const float* __restrict__ w, float4* __restrict__ acc, int64_t T) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    constexpr int64_t N4 = N / 4;
    if (i >= T * N4) return;
    const int64_t t = i / N4, d = i % N4;
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int k = 0; k < KU; ++k) {
        const float wk = w[t * KU + k];
        const float4 v = __ldg(Dm + static_cast<int64_t>(slot[t * KU + k]) * N4 + d);
        s.x = fmaf(wk, v.x, s.x);
        s.y = fmaf(wk, v.y, s.y);
        s.z = fmaf(wk, v.z, s.z);
        s.w = fmaf(wk, v.w, s.w);
    }
    const float4 a = acc[i];
    acc[i] = make_float4(a.x + s.x, a.y + s.y, a.z + s.z, a.w + s.w);
}

inline unsigned blocks_for(int64_t n, int t = 256) {
    return static_cast<unsigned>((n + t - 1) / t);
}

}  // namespace

bool try_gr_write_norm_rs_vec128(float* R, const float* bo, const float* inj, int64_t inj_ld,
                                 const float* w_norm_next, float eps, float* rs, uint16_t* xn16,
                                 int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx,
                                 bool f16img, bool r16) {
    if (!flags().hc_vec128_write || r16 || T < 64) return false;
    if constexpr (N != 2048 || GRW_PER4 != 2) return false;
    const int64_t eff_ldx = ldx ? ldx : D;
    if ((eff_ldx & 7) != 0) return false;
    if (((reinterpret_cast<uintptr_t>(R) | reinterpret_cast<uintptr_t>(bo) |
          reinterpret_cast<uintptr_t>(w_norm_next) | reinterpret_cast<uintptr_t>(xn16)) & 15u) != 0) return false;
    if (xn16_lo != nullptr && (reinterpret_cast<uintptr_t>(xn16_lo) & 15u) != 0) return false;
    gr_write_norm_rs_tok_vec128_agx_kernel<false, false, false>
        <<<static_cast<unsigned>(T), 256, 0, static_cast<cudaStream_t>(stream)>>>(
            R, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, nullptr,
            eps, rs, xn16, xn16_lo, nullptr, eff_ldx, f16img ? 1 : 0);
    return cudaGetLastError() == cudaSuccess;
}

bool try_gr_write_norm_rs_inject_vec128(float* R, const float* bo, const float* inj, int64_t inj_ld,
                                        const float* w_norm_next, const uint16_t* w_inj_next,
                                        float eps, float* rs, uint16_t* xn16, float* inj_next_out,
                                        int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx,
                                        bool f16img, bool r16) {
    if (!flags().hc_vec128_write || r16 || f16img || T <= 0) return false;
    if (w_inj_next == nullptr || inj_next_out == nullptr || xn16_lo != nullptr) return false;
    if constexpr (N != 2048 || GRW_PER4 != 2) return false;
    const int64_t eff_ldx = ldx ? ldx : D;
    if ((eff_ldx & 7) != 0) return false;
    if (((reinterpret_cast<uintptr_t>(R) | reinterpret_cast<uintptr_t>(bo) |
          reinterpret_cast<uintptr_t>(w_norm_next) | reinterpret_cast<uintptr_t>(xn16) |
          reinterpret_cast<uintptr_t>(w_inj_next)) & 15u) != 0) return false;
    gr_write_norm_rs_tok_vec128_agx_kernel<true, false, false>
        <<<static_cast<unsigned>(T), 256, 0, static_cast<cudaStream_t>(stream)>>>(
            R, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, w_inj_next,
            eps, rs, xn16, nullptr, inj_next_out, eff_ldx, 0);
    return cudaGetLastError() == cudaSuccess;
}

bool try_gr_combine_write_norm_rs_vec128(float* R, const float* Dm, const int32_t* slot,
                                         const float* w, const float* shared, const float* sg,
                                         const float* inj, int64_t inj_ld, const float* w_norm_next,
                                         const uint16_t* w_inj_next, float eps, float* rs,
                                         uint16_t* xn16, float* inj_next_out, int64_t T,
                                         void* stream, uint16_t* xn16_lo, int64_t ldx,
                                         bool f16img, bool dm16, bool r16) {
    if (!flags().hc_vec128_write || r16 || T <= 0) return false;
    if constexpr (N != 2048 || GRW_PER4 != 2) return false;
    const int64_t eff_ldx = ldx ? ldx : D;
    if ((eff_ldx & 7) != 0) return false;
    const bool fuse_inj = (w_inj_next != nullptr && inj_next_out != nullptr && xn16_lo == nullptr && !f16img);
    if (((reinterpret_cast<uintptr_t>(R) | reinterpret_cast<uintptr_t>(shared) |
          reinterpret_cast<uintptr_t>(w_norm_next) | reinterpret_cast<uintptr_t>(Dm) |
          reinterpret_cast<uintptr_t>(xn16)) & 15u) != 0) return false;
    if (xn16_lo != nullptr && (reinterpret_cast<uintptr_t>(xn16_lo) & 15u) != 0) return false;
    if (fuse_inj && (reinterpret_cast<uintptr_t>(w_inj_next) & 15u) != 0) return false;
    auto cs = static_cast<cudaStream_t>(stream);
    if (fuse_inj) {
        if (dm16)
            gr_write_norm_rs_tok_vec128_agx_kernel<true, true, true><<<static_cast<unsigned>(T), 256, 0, cs>>>(
                R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next,
                eps, rs, xn16, nullptr, inj_next_out, eff_ldx, 0);
        else
            gr_write_norm_rs_tok_vec128_agx_kernel<true, true, false><<<static_cast<unsigned>(T), 256, 0, cs>>>(
                R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next,
                eps, rs, xn16, nullptr, inj_next_out, eff_ldx, 0);
    } else {
        if (dm16)
            gr_write_norm_rs_tok_vec128_agx_kernel<false, true, true><<<static_cast<unsigned>(T), 256, 0, cs>>>(
                R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, nullptr,
                eps, rs, xn16, xn16_lo, nullptr, eff_ldx, f16img ? 1 : 0);
        else
            gr_write_norm_rs_tok_vec128_agx_kernel<false, true, false><<<static_cast<unsigned>(T), 256, 0, cs>>>(
                R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, nullptr,
                eps, rs, xn16, xn16_lo, nullptr, eff_ldx, f16img ? 1 : 0);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool try_route_exact_fp64(const float* logits, int32_t* ids, float* weights,
                          int64_t T, int64_t n_expert, void* stream, int64_t ld) {
    if (!flags().pf_router_fp64 || T <= 0) return false;
    const int64_t stride = ld > 0 ? ld : n_expert;
    auto cs = static_cast<cudaStream_t>(stream);
    if (n_expert == 512) {
        route_exact_fp64_agx_kernel<16><<<static_cast<unsigned>((T + 7) / 8), 256, 0, cs>>>(
            logits, ids, weights, T, stride);
        return cudaGetLastError() == cudaSuccess;
    }
    if (n_expert == 256) {
        route_exact_fp64_agx_kernel<8><<<static_cast<unsigned>((T + 7) / 8), 256, 0, cs>>>(
            logits, ids, weights, T, stride);
        return cudaGetLastError() == cudaSuccess;
    }
    return false;
}

void moe_combine_add_agx(const float* Dm, const int32_t* slot, const float* w,
                         float* acc, int64_t T, void* stream) {
    if (T <= 0) return;
    auto cs = static_cast<cudaStream_t>(stream);
    if constexpr ((N & 3) == 0) {
        if (((reinterpret_cast<uintptr_t>(Dm) | reinterpret_cast<uintptr_t>(acc)) & 15u) == 0) {
            moe_combine4_add_agx_kernel<<<blocks_for(T * (N / 4)), 256, 0, cs>>>(
                reinterpret_cast<const float4*>(Dm), slot, w, reinterpret_cast<float4*>(acc), T);
            return;
        }
    }
    moe_combine_add_agx_kernel<<<blocks_for(T * N), 256, 0, cs>>>(Dm, slot, w, acc, T);
}

}  // namespace strata::agx::prefill

#endif  // STRATA_AGX_EXT && !HIP
