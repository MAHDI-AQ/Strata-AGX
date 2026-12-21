// src/kernels/cuda/moe_sh9_q4.cuh - Clean-room MIT 9th-route Q8_0 shared expert folded into q4_lite MoE (N=2048, FF=512, T<=8).
//
// MIT License
// Copyright (c) 2026 Strata contributors
//
// Folds the layer's Q8_0 shared expert (ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp; 40/40 layers on Qwen4-35B-A3B
// UD-Q4_K_XL) into the routed MoE's two PDL launches at blockIdx.y == 0 (Wave 1, zero tail straggler):
//   - Eliminates 4 low-occupancy shared-expert kernel launches (gate 32 CTAs, up 32 CTAs, swiglu_q8_1 16 CTAs,
//     down 128 CTAs) + 1 redundant native_quantize_q8_1 + 2 sh_cs_ cross-stream event syncs per layer (= 200 launches
//     + 80 stream forks/joins per verify step).
//   - Uses __launch_bounds__(512, 2) with early return on blockIdx.y == 0 so Split<8> and Split<TG>/<TD> live ranges
//     are 100% disjoint -> REG <= 64, STACK: 0, full 2 CTAs/SM (340 CTAs = 32 warps/SM) identical to base!
//   - Routed experts (blockIdx.y = 1..ng) execute identical Split<TG>/Split<TD> arithmetic (0-ULP bitwise exact to
//     native_gu_fused_kernel<TG, 512> + native_down_lds_kernel<TD, 512>).
//   - Shared expert (blockIdx.y == 0) reproduces native_small_mmvq_kernel<Q80Block, 8> / native_mmvq_multi_kernel
//     (exact 4-warp FP32 tree + non-FMA partial adds), native_swiglu_quantize_q8_1_kernel (__fdividef + div.full.f32
//     Q8_1), and down (2-half non-FMA __fadd_rn): 0-ULP bitwise identical (memcmp == 0) to shared_expert_multi!
#pragma once

#if defined(STRATA_Q4_OPT) && STRATA_EXP_LAYOUTS && !defined(__HIPCC__)

namespace {

// Match native_mmvq.cu (--use_fast_math) div.full.f32 without changing iq_kernels.cu's IEEE division for routed experts.
__device__ __forceinline__ float sh9_fast_div(float a, float b) {
#if defined(__CUDA_ARCH__)
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#else
    return a / b;
#endif
}

__device__ __forceinline__ int8_t sh9_q8_1_quant_fast(float xi, float d, float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(sh9_fast_div(xi, d));
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

// P0-1 Q2_K 16-vs-32 granularity guard: exact 16-element activation sum pairs (s16.x = sum(qs[0..15]),
// s16.y = sum(qs[16..31])) precomputed once per (token, 32-dim block) in SMEM during staging.
// Avoids reading block_q8_1.s (32-dim sum) and eliminates 8 dp4a/block inside the 64-row loop,
// staying 0-ULP bitwise identical to vec_dot_q2_K_q8_1 / Split<10>::apply.
__device__ __forceinline__ float sh9_q2k_apply_s16(const Split<10>::W& r, const block_q8_1* __restrict__ bq8_1,
                                                   int iqs, short2 s16) {
    const int* u = reinterpret_cast<const int*>(bq8_1[iqs].qs);
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        sumi0 = ggml_cuda_dp4a(r.q[k], u[k], sumi0);
        sumi1 = ggml_cuda_dp4a(r.q[k + 4], u[k + 4], sumi1);
    }
    const int sumi = sumi0 * r.s0 + sumi1 * r.s1;
    const int sumu = (int) s16.x * r.m0 + (int) s16.y * r.m1;
    const float2 dm = __half22float2(r.dm);
    const float d8 = __low2float(bq8_1[iqs].ds);
    return d8 * (dm.x * (float) sumi - dm.y * (float) sumu);
}

// Launch 1: GU + SwiGLU + Q8_1 with 9th-route Q8_0 shared expert at blockIdx.y == 0.
// Split-out parameters (no unused sh_down/sh_out) keep live register pressure <= 64 with STACK: 0!
template<int TG>
__global__ void __launch_bounds__(512, 2) native_gu_fused_sh9_kernel(const unsigned long long* grp_ptr_,
                                                                     const int32_t* grp_start_,
                                                                     const int32_t* n_groups_,
                                                                     const int32_t* ent_tok_,
                                                                     const block_q8_1* xq_,
                                                                     NativeExpertLayout L,
                                                                     block_q8_1* hq_,
                                                                     const uint8_t* sh_gate_,
                                                                     const uint8_t* sh_up_,
                                                                     block_q8_1* sh_hq_,
                                                                     int sh_ntok) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 750)
    pdl_trigger();
    pdl_wait();
    const block_q8_1* STRATA_PDL_RESTRICT xq = xq_;

    constexpr int NT = 512;
    constexpr int kWarps = NT / 32;   // 16
    constexpr int xb = 64;            // 2048 / 32
    constexpr int hb = 16;            //  512 / 32
    __shared__ float res[LDS_NT][64];
    __shared__ short2 s_q2k_sum16[(TG == 10) ? (LDS_NT * 64) : 1];
    extern __shared__ int sx_raw[];
    const block_q8_1* sx = reinterpret_cast<const block_q8_1*>(sx_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    if (blockIdx.y == 0) {
        // 9th-route Q8_0 shared expert (Wave 1 at t=0, early return so Split<8> & Split<TG> live ranges stay disjoint!)
        using F8 = Fmt<8>;
        constexpr int nb8 = 2048 / F8::qk;                       // 64
        constexpr size_t row_bytes8 = nb8 * sizeof(block_q8_0);  // 2176 B
        const uint8_t* STRATA_PDL_RESTRICT w_gate = sh_gate_;
        const uint8_t* STRATA_PDL_RESTRICT w_up = sh_up_;
        block_q8_1* __restrict__ sh_hq = sh_hq_;
        const int r0 = (int) blockIdx.x * 32;
        const int kbx_base = lane >> 2;   // 0..7
        const int iqs = 2 * (lane & 3);   // 0, 2, 4, 6
        for (int c0 = 0; c0 < sh_ntok; c0 += LDS_NT) {
            const int cn = min(LDS_NT, sh_ntok - c0);
            __syncthreads();
            {
                const int* src = reinterpret_cast<const int*>(xq + (size_t) c0 * xb);
                const int total_ints = cn * xb * 9;
                for (int i = tid; i < total_ints; i += NT) sx_raw[i] = src[i];
            }
            __syncthreads();
            for (int p = 0; p < 2; ++p) {
                const int i0 = p * (2 * kWarps) + warp;
                const int i1 = i0 + kWarps;
                const uint8_t* w0 = (i0 < 32 ? w_gate : w_up) + (size_t) (r0 + (i0 & 31)) * row_bytes8;
                const uint8_t* w1 = (i1 < 32 ? w_gate : w_up) + (size_t) (r0 + (i1 & 31)) * row_bytes8;
                auto pass = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s0[NTC], s1[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                    // Exact 4-warp tree of native_small_mmvq_kernel<Q80Block, 8, false> / native_mmvq_multi_kernel:
                    // warp w computes t = (0 + dot(8*w + g)) + dot(8*w + g + 32), then warp 0 sums t0+t1+t2+t3 via FADD.
                    // Sequential w0 then w1 keeps live registers minimal (REG <= 64, STACK: 0 -> full 2 CTAs/SM).
                    for (int w = 0; w < 4; ++w) {
                        const int kbx0 = 8 * w + kbx_base;
                        const int kbx1 = kbx0 + 32;
                        {
                            float t[NTC];
                            const auto rw0a = Split<8>::template load<false>(w0, kbx0, iqs, nullptr);
#pragma unroll
                            for (int j = 0; j < NTC; ++j)
                                t[j] = __fadd_rn(0.0f, Split<8>::apply(rw0a, sx + (size_t) j * xb + kbx0, iqs));
                            const auto rw0b = Split<8>::template load<false>(w0, kbx1, iqs, nullptr);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                t[j] += Split<8>::apply(rw0b, sx + (size_t) j * xb + kbx1, iqs);
                                s0[j] = (w == 0) ? t[j] : __fadd_rn(s0[j], t[j]);
                            }
                        }
                        {
                            float t[NTC];
                            const auto rw1a = Split<8>::template load<false>(w1, kbx0, iqs, nullptr);
#pragma unroll
                            for (int j = 0; j < NTC; ++j)
                                t[j] = __fadd_rn(0.0f, Split<8>::apply(rw1a, sx + (size_t) j * xb + kbx0, iqs));
                            const auto rw1b = Split<8>::template load<false>(w1, kbx1, iqs, nullptr);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                t[j] += Split<8>::apply(rw1b, sx + (size_t) j * xb + kbx1, iqs);
                                s1[j] = (w == 0) ? t[j] : __fadd_rn(s1[j], t[j]);
                            }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const float a = warp_sum(s0[j]);
                        const float b = warp_sum(s1[j]);
                        if (lane == 0) { res[j][i0] = a; res[j][i1] = b; }
                    }
                };
                switch (cn) {
                    case 1: pass(std::integral_constant<int, 1>{}); break;
                    case 2: pass(std::integral_constant<int, 2>{}); break;
                    case 3: pass(std::integral_constant<int, 3>{}); break;
                    default: pass(std::integral_constant<int, 4>{}); break;
                }
            }
            __syncthreads();
            if (warp < cn) {
                // Exact native_swiglu_quantize_q8_1_kernel (--use_fast_math) arithmetic: 0-ULP bitwise identical.
                const float gg = res[warp][lane];
                const float uu = res[warp][32 + lane];
                const float xi = __fmul_rn(__fdividef(gg, __fadd_rn(1.0f, __expf(-gg))), uu);
                float amax = fabsf(xi), sum = xi;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                    sum += __shfl_xor_sync(0xffffffffu, sum, o);
                }
                const float d = q8_1_finite(sh9_fast_div(amax, 127.0f));
                const int8_t q = sh9_q8_1_quant_fast(xi, d, amax);
                block_q8_1* y = sh_hq + (size_t) (c0 + warp) * hb + blockIdx.x;
                y->qs[lane] = q;
                if (lane == 0) y->ds = q8_1_ds(d, sum);
            }
        }
        return;
    }

    // Routed experts: blockIdx.y == 1..ng (100% identical arithmetic to native_gu_fused_kernel<TG, 512>)
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* STRATA_PDL_RESTRICT n_groups = n_groups_;
    const int32_t* STRATA_PDL_RESTRICT ent_tok = ent_tok_;
    block_q8_1* __restrict__ hq = hq_;
    const int g = (int) blockIdx.y - 1;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;
    using F = Fmt<TG>;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const int nb = 2048 / F::qk;
    const int n_items = nb * F::ipb;
    const int r0 = (int) blockIdx.x * 32;
    auto wrow = [&](int i) -> const uint8_t* {
        return blob + (i < 32 ? (size_t) 0 : L.up_off) + (size_t) (r0 + (i & 31)) * L.gu_row;
    };
    for (int c0 = e0; c0 < e1; c0 += LDS_NT) {
        const int cn = min(LDS_NT, e1 - c0);
        __syncthreads();
        for (int j = 0; j < cn; ++j) {
            const int* src = reinterpret_cast<const int*>(xq + (size_t) ent_tok[c0 + j] * xb);
            for (int i = tid; i < xb * 9; i += NT) sx_raw[j * xb * 9 + i] = src[i];
        }
        __syncthreads();
        if constexpr (TG == 10) {
            if (tid < cn * xb) {
                const int* u = reinterpret_cast<const int*>(sx[tid].qs);
                int s0 = ggml_cuda_dp4a(0x01010101, u[0], 0);
                s0 = ggml_cuda_dp4a(0x01010101, u[1], s0);
                s0 = ggml_cuda_dp4a(0x01010101, u[2], s0);
                s0 = ggml_cuda_dp4a(0x01010101, u[3], s0);
                int s1 = ggml_cuda_dp4a(0x01010101, u[4], 0);
                s1 = ggml_cuda_dp4a(0x01010101, u[5], s1);
                s1 = ggml_cuda_dp4a(0x01010101, u[6], s1);
                s1 = ggml_cuda_dp4a(0x01010101, u[7], s1);
                s_q2k_sum16[tid] = make_short2((short) s0, (short) s1);
            }
            __syncthreads();
        }
        for (int p = 0; p < 2; ++p) {
            const int i0 = p * (2 * kWarps) + warp;
            const int i1 = i0 + kWarps;
            const uint8_t* w0 = wrow(i0);
            const uint8_t* w1 = wrow(i1);
            auto pass = [&](auto ntc) {
                constexpr int NTC = decltype(ntc)::value;
                float s0[NTC], s1[NTC];
#pragma unroll
                for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                for (int k = lane; k < n_items; k += 32) {
                    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                    {
                        const auto rw0 = Split<TG>::template load<false>(w0, kbx, iqs, nullptr);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                            if constexpr (TG == 10) {
                                s0[j] += sh9_q2k_apply_s16(rw0, xk, iqs, s_q2k_sum16[j * xb + kbx * 8 + iqs]);
                            } else {
                                s0[j] += Split<TG>::apply(rw0, xk, iqs);
                            }
                        }
                    }
                    {
                        const auto rw1 = Split<TG>::template load<false>(w1, kbx, iqs, nullptr);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                            if constexpr (TG == 10) {
                                s1[j] += sh9_q2k_apply_s16(rw1, xk, iqs, s_q2k_sum16[j * xb + kbx * 8 + iqs]);
                            } else {
                                s1[j] += Split<TG>::apply(rw1, xk, iqs);
                            }
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float a = warp_sum(s0[j]);
                    const float b = warp_sum(s1[j]);
                    if (lane == 0) { res[j][i0] = a; res[j][i1] = b; }
                }
            };
            switch (cn) {
                case 1: pass(std::integral_constant<int, 1>{}); break;
                case 2: pass(std::integral_constant<int, 2>{}); break;
                case 3: pass(std::integral_constant<int, 3>{}); break;
                default: pass(std::integral_constant<int, 4>{}); break;
            }
        }
        __syncthreads();
        if (warp < cn) {
            const float gg = res[warp][lane];
            const float uu = res[warp][32 + lane];
            const float xi = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            const float d = q8_1_finite(amax / 127.0f);
            const int8_t q = q8_1_quant(xi, d, amax);
            block_q8_1* y = hq + (size_t) (c0 + warp) * hb + blockIdx.x;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
#endif
}

// Launch 2: Down projection with 9th-route Q8_0 shared expert at blockIdx.y == 0.
template<int TD>
__global__ void __launch_bounds__(512, 2) native_down_lds_sh9_kernel(const unsigned long long* grp_ptr_,
                                                                     const int32_t* grp_start_,
                                                                     const int32_t* n_groups_,
                                                                     const int32_t* ent_dst_,
                                                                     const block_q8_1* hq_,
                                                                     NativeExpertLayout L,
                                                                     float* out_,
                                                                     const uint8_t* sh_down_,
                                                                     const block_q8_1* sh_hq_,
                                                                     float* sh_out_,
                                                                     int sh_ntok) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 750)
    pdl_trigger();
    pdl_wait();
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* STRATA_PDL_RESTRICT n_groups = n_groups_;
    const int32_t* STRATA_PDL_RESTRICT ent_dst = ent_dst_;
    const block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    float* __restrict__ out = out_;

    constexpr int NT = 512;
    constexpr int kWarps = NT / 32;   // 16
    constexpr int hb = 16;            // 512 / 32
    __shared__ short2 s_q2k_sum16[(TD == 10) ? (LDS_NT * 16) : 1];
    extern __shared__ int sh_raw[];
    const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(sh_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    if (blockIdx.y == 0) {
        using F8 = Fmt<8>;
        constexpr int nb8 = 512 / F8::qk;                        // 16
        constexpr size_t row_bytes8 = nb8 * sizeof(block_q8_0);  // 544 B
        const uint8_t* STRATA_PDL_RESTRICT w_down = sh_down_;
        const block_q8_1* STRATA_PDL_RESTRICT sh_hq = sh_hq_;
        float* __restrict__ sh_out = sh_out_;
        const int kbx0 = lane >> 2;       // 0..7  (warp 0 in native_small_mmvq_kernel)
        const int kbx1 = kbx0 + 8;        // 8..15 (warp 1 in native_small_mmvq_kernel)
        const int iqs = 2 * (lane & 3);   // 0, 2, 4, 6
        for (int c0 = 0; c0 < sh_ntok; c0 += LDS_NT) {
            const int cn = min(LDS_NT, sh_ntok - c0);
            __syncthreads();
            {
                const int* src = reinterpret_cast<const int*>(sh_hq + (size_t) c0 * hb);
                const int total_ints = cn * hb * 9;
                for (int i = tid; i < total_ints; i += NT) sh_raw[i] = src[i];
            }
            __syncthreads();
            for (int p = 0; p < 2; ++p) {
                const int r0 = blockIdx.x * 64 + p * (2 * kWarps) + warp;
                const int r1 = r0 + kWarps;
                const uint8_t* w0 = w_down + (size_t) r0 * row_bytes8;
                const uint8_t* w1 = w_down + (size_t) r1 * row_bytes8;
                auto pass = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s0[NTC], s1[NTC];
                    // Exact 2-warp tree of native_small_mmvq_kernel<Q80Block, 8, true> / native_mmvq_multi_kernel:
                    // warp 0 computes dot(g), warp 1 computes dot(g+8), warp 0 combines via non-FMA __fadd_rn!
                    {
                        const auto rw0 = Split<8>::template load<false>(w0, kbx0, iqs, nullptr);
                        const auto rw1 = Split<8>::template load<false>(w1, kbx0, iqs, nullptr);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = s_hq + (size_t) j * hb + kbx0;
                            s0[j] = __fadd_rn(0.0f, Split<8>::apply(rw0, xk, iqs));
                            s1[j] = __fadd_rn(0.0f, Split<8>::apply(rw1, xk, iqs));
                        }
                    }
                    {
                        const auto rw0 = Split<8>::template load<false>(w0, kbx1, iqs, nullptr);
                        const auto rw1 = Split<8>::template load<false>(w1, kbx1, iqs, nullptr);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = s_hq + (size_t) j * hb + kbx1;
                            const float p0 = __fadd_rn(0.0f, Split<8>::apply(rw0, xk, iqs));
                            const float p1 = __fadd_rn(0.0f, Split<8>::apply(rw1, xk, iqs));
                            s0[j] = __fadd_rn(s0[j], p0);
                            s1[j] = __fadd_rn(s1[j], p1);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const float a = warp_sum(s0[j]);
                        const float b = warp_sum(s1[j]);
                        if (lane == 0) {
                            sh_out[(size_t) (c0 + j) * 2048 + r0] = a;
                            sh_out[(size_t) (c0 + j) * 2048 + r1] = b;
                        }
                    }
                };
                switch (cn) {
                    case 1: pass(std::integral_constant<int, 1>{}); break;
                    case 2: pass(std::integral_constant<int, 2>{}); break;
                    case 3: pass(std::integral_constant<int, 3>{}); break;
                    default: pass(std::integral_constant<int, 4>{}); break;
                }
            }
        }
        return;
    }

    // Routed experts: blockIdx.y == 1..ng (100% identical arithmetic to native_down_lds_kernel<TD, 512>)
    const int g = (int) blockIdx.y - 1;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;
    using F = Fmt<TD>;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const int nb = 512 / F::qk;
    const int n_items = nb * F::ipb;
    for (int c0 = e0; c0 < e1; c0 += LDS_NT) {
        const int cn = min(LDS_NT, e1 - c0);
        __syncthreads();
        {
            const int* src = reinterpret_cast<const int*>(hq + (size_t) c0 * hb);
            const int total_ints = cn * hb * 9;
            for (int i = tid; i < total_ints; i += NT) sh_raw[i] = src[i];
        }
        __syncthreads();
        if constexpr (TD == 10) {
            if (tid < cn * hb) {
                const int* u = reinterpret_cast<const int*>(s_hq[tid].qs);
                int s0 = ggml_cuda_dp4a(0x01010101, u[0], 0);
                s0 = ggml_cuda_dp4a(0x01010101, u[1], s0);
                s0 = ggml_cuda_dp4a(0x01010101, u[2], s0);
                s0 = ggml_cuda_dp4a(0x01010101, u[3], s0);
                int s1 = ggml_cuda_dp4a(0x01010101, u[4], 0);
                s1 = ggml_cuda_dp4a(0x01010101, u[5], s1);
                s1 = ggml_cuda_dp4a(0x01010101, u[6], s1);
                s1 = ggml_cuda_dp4a(0x01010101, u[7], s1);
                s_q2k_sum16[tid] = make_short2((short) s0, (short) s1);
            }
            __syncthreads();
        }
        if constexpr (TD == 11) {
            // Q3_K (Split<11>::W = 11 regs): 1 row per pass (4 passes x 16 warps = 64 rows) halves live
            // accumulators/pointers -> REG <= 64, STACK: 0 on sm_86/sm_89, 0-ULP bitwise exact!
            for (int p = 0; p < 4; ++p) {
                const int r0 = blockIdx.x * 64 + p * kWarps + warp;
                const uint8_t* w0 = blob + L.down_off + (size_t) r0 * L.d_row;
                auto pass1 = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s0[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j) s0[j] = 0.0f;
                    for (int k = lane; k < n_items; k += 32) {
                        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                        const auto rw0 = Split<11>::template load<false>(w0, kbx, iqs, nullptr);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = s_hq + (size_t) j * hb + kbx * (F::qk / 32);
                            s0[j] += Split<11>::apply(rw0, xk, iqs);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const float a = warp_sum(s0[j]);
                        if (lane == 0) out[(size_t) ent_dst[c0 + j] * 2048 + r0] = a;
                    }
                };
                switch (cn) {
                    case 1: pass1(std::integral_constant<int, 1>{}); break;
                    case 2: pass1(std::integral_constant<int, 2>{}); break;
                    case 3: pass1(std::integral_constant<int, 3>{}); break;
                    default: pass1(std::integral_constant<int, 4>{}); break;
                }
            }
        } else {
        for (int p = 0; p < 2; ++p) {
            const int r0 = blockIdx.x * 64 + p * (2 * kWarps) + warp;
            const int r1 = r0 + kWarps;
            const uint8_t* w0 = blob + L.down_off + (size_t) r0 * L.d_row;
            const uint8_t* w1 = blob + L.down_off + (size_t) r1 * L.d_row;
            auto pass = [&](auto ntc) {
                constexpr int NTC = decltype(ntc)::value;
                float s0[NTC], s1[NTC];
#pragma unroll
                for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                for (int k = lane; k < n_items; k += 32) {
                    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                    if constexpr (TD == 10 || TD == 42) {
                        {
                            const auto rw0 = Split<TD>::template load<false>(w0, kbx, iqs, nullptr);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = s_hq + (size_t) j * hb + kbx * (F::qk / 32);
                                if constexpr (TD == 10) {
                                    s0[j] += sh9_q2k_apply_s16(rw0, xk, iqs, s_q2k_sum16[j * hb + kbx * 8 + iqs]);
                                } else {
                                    s0[j] += Split<TD>::apply(rw0, xk, iqs);
                                }
                            }
                        }
                        {
                            const auto rw1 = Split<TD>::template load<false>(w1, kbx, iqs, nullptr);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = s_hq + (size_t) j * hb + kbx * (F::qk / 32);
                                if constexpr (TD == 10) {
                                    s1[j] += sh9_q2k_apply_s16(rw1, xk, iqs, s_q2k_sum16[j * hb + kbx * 8 + iqs]);
                                } else {
                                    s1[j] += Split<TD>::apply(rw1, xk, iqs);
                                }
                            }
                        }
                    } else {
                        const auto rw0 = Split<TD>::template load<false>(w0, kbx, iqs, nullptr);
                        const auto rw1 = Split<TD>::template load<false>(w1, kbx, iqs, nullptr);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = s_hq + (size_t) j * hb + kbx * (F::qk / 32);
                            s0[j] += Split<TD>::apply(rw0, xk, iqs);
                            s1[j] += Split<TD>::apply(rw1, xk, iqs);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float a = warp_sum(s0[j]);
                    const float b = warp_sum(s1[j]);
                    if (lane == 0) {
                        const size_t dst = (size_t) ent_dst[c0 + j] * 2048;
                        out[dst + r0] = a;
                        out[dst + r1] = b;
                    }
                }
            };
            switch (cn) {
                case 1: pass(std::integral_constant<int, 1>{}); break;
                case 2: pass(std::integral_constant<int, 2>{}); break;
                case 3: pass(std::integral_constant<int, 3>{}); break;
                default: pass(std::integral_constant<int, 4>{}); break;
            }
        }
        }
    }
#endif
}

inline bool moe_sh9_iq3s_enabled() {
    const char* v = std::getenv("STRATA_SH9_IQ3S");
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}

inline bool moe_sh9_type_ok(int ty, bool iq3s = false) {
    return ty == 12 || ty == 13
#ifdef STRATA_Q6K_EXPERTS
        || ty == 14
#endif
        || ty == 8
        || (iq3s && (ty == 21 || ty == 22));
}

inline bool moe_sh9_iq_type_ok(int ty) {
    return ty == 18 || ty == 21 || ty == 22 || ty == 23;
}

inline bool moe_sh9_kscalar_enabled() {
    const char* v = std::getenv("STRATA_QWEN4_DECODE_MOE_KSCALAR");
    return strata::core::q4_opt_enabled() && v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}

inline bool moe_sh9_kscalar_type_ok(int ty) {
    return ty == 10 || ty == 11 || ty == 42 || ty == 12 || ty == 13
#ifdef STRATA_Q6K_EXPERTS
        || ty == 14
#endif
        || ty == 8;
}

template<int TY, int NT>
__device__ __forceinline__ void sh9_stage_iq_grid(uint32_t* sgrid, int tid) {
    if constexpr (TY == 18) {
        if (tid < 256) sgrid[tid] = iq3xxs_grid[tid];
        stage_iq3xxs_masks(sgrid, tid, NT);
    } else if constexpr (TY == 21) {
        for (int i = tid; i < 512; i += NT) sgrid[i] = iq3s_grid[i];
        if (tid < 256) {
            sgrid[512 + tid] = (uint32_t) nib_mask((uint32_t) tid);
            sgrid[768 + tid] = (uint32_t) nib_mask((uint32_t) tid >> 4);
        }
    } else if constexpr (TY == 22) {
        stage_iq2_split<1024>(sgrid, iq2s_grid, tid, NT);
    } else {
        (void) sgrid;
        (void) tid;
    }
}

// Opt-in IQ3_S(21) / IQ3_XXS(18) / IQ2_S(22) / IQ4_XS(23) NT=512 GU kernel (STRATA_IQ3_SH9=1).
// WITH_SH9=true folds the Q8_0 shared expert into blockIdx.y == 0 (0-ULP memcmp == 0 vs shared_expert_multi).
// WITH_SH9=false accelerates routed-only layers (0-ULP memcmp == 0 vs native_gu_fused_kernel<TG, 256>).
// Uses __launch_bounds__(512) and disjoint rw0/rw1 scopes -> STACK:0 LOCAL:0 on sm_86 and sm_120.
template<int TG, bool WITH_SH9>
__global__ void __launch_bounds__(512) native_gu_fused_iq_sh9_kernel(const unsigned long long* grp_ptr_,
                                                                     const int32_t* grp_start_,
                                                                     const int32_t* n_groups_,
                                                                     const int32_t* ent_tok_,
                                                                     const block_q8_1* xq_,
                                                                     NativeExpertLayout L,
                                                                     block_q8_1* hq_,
                                                                     const uint8_t* sh_gate_,
                                                                     const uint8_t* sh_up_,
                                                                     block_q8_1* sh_hq_,
                                                                     int sh_ntok) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 750)
    pdl_wait();
    pdl_trigger();   // REVIEW-NV S4: wait before trigger
    const block_q8_1* STRATA_PDL_RESTRICT xq = xq_;

    constexpr int NT = 512;
    constexpr int kWarps = NT / 32;   // 16
    constexpr int xb = 64;            // 2048 / 32
    constexpr int hb = 16;            //  512 / 32
    constexpr bool kStageSplit = (TG == 18 || TG == 21 || TG == 22);
    constexpr int kGridN = (TG == 22) ? 2048 : (TG == 21) ? 1024 : (TG == 18) ? 512 : 1;
    __shared__ uint32_t sgrid[kGridN];
    __shared__ float res[LDS_NT][64];
    extern __shared__ int sx_raw[];
    const block_q8_1* sx = reinterpret_cast<const block_q8_1*>(sx_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    if constexpr (WITH_SH9) {
        if (blockIdx.y == 0) {
            using F8 = Fmt<8>;
            constexpr int nb8 = 2048 / F8::qk;                       // 64
            constexpr size_t row_bytes8 = nb8 * sizeof(block_q8_0);  // 2176 B
            const uint8_t* STRATA_PDL_RESTRICT w_gate = sh_gate_;
            const uint8_t* STRATA_PDL_RESTRICT w_up = sh_up_;
            block_q8_1* __restrict__ sh_hq = sh_hq_;
            const int r0 = (int) blockIdx.x * 32;
            const int kbx_base = lane >> 2;   // 0..7
            const int iqs = 2 * (lane & 3);   // 0, 2, 4, 6
            for (int c0 = 0; c0 < sh_ntok; c0 += LDS_NT) {
                const int cn = min(LDS_NT, sh_ntok - c0);
                __syncthreads();
                {
                    const int* src = reinterpret_cast<const int*>(xq + (size_t) c0 * xb);
                    const int total_ints = cn * xb * 9;
                    for (int i = tid; i < total_ints; i += NT) sx_raw[i] = src[i];
                }
                __syncthreads();
                for (int p = 0; p < 2; ++p) {
                    const int i0 = p * (2 * kWarps) + warp;
                    const int i1 = i0 + kWarps;
                    const uint8_t* w0 = (i0 < 32 ? w_gate : w_up) + (size_t) (r0 + (i0 & 31)) * row_bytes8;
                    const uint8_t* w1 = (i1 < 32 ? w_gate : w_up) + (size_t) (r0 + (i1 & 31)) * row_bytes8;
                    auto pass = [&](auto ntc) {
                        constexpr int NTC = decltype(ntc)::value;
                        float s0[NTC], s1[NTC];
#pragma unroll
                        for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                        for (int w = 0; w < 4; ++w) {
                            const int kbx0 = 8 * w + kbx_base;
                            const int kbx1 = kbx0 + 32;
                            {
                                float t[NTC];
                                const auto rw0a = Split<8>::template load<false>(w0, kbx0, iqs, nullptr);
#pragma unroll
                                for (int j = 0; j < NTC; ++j)
                                    t[j] = __fadd_rn(0.0f, Split<8>::apply(rw0a, sx + (size_t) j * xb + kbx0, iqs));
                                const auto rw0b = Split<8>::template load<false>(w0, kbx1, iqs, nullptr);
#pragma unroll
                                for (int j = 0; j < NTC; ++j) {
                                    t[j] += Split<8>::apply(rw0b, sx + (size_t) j * xb + kbx1, iqs);
                                    s0[j] = (w == 0) ? t[j] : __fadd_rn(s0[j], t[j]);
                                }
                            }
                            {
                                float t[NTC];
                                const auto rw1a = Split<8>::template load<false>(w1, kbx0, iqs, nullptr);
#pragma unroll
                                for (int j = 0; j < NTC; ++j)
                                    t[j] = __fadd_rn(0.0f, Split<8>::apply(rw1a, sx + (size_t) j * xb + kbx0, iqs));
                                const auto rw1b = Split<8>::template load<false>(w1, kbx1, iqs, nullptr);
#pragma unroll
                                for (int j = 0; j < NTC; ++j) {
                                    t[j] += Split<8>::apply(rw1b, sx + (size_t) j * xb + kbx1, iqs);
                                    s1[j] = (w == 0) ? t[j] : __fadd_rn(s1[j], t[j]);
                                }
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const float a = warp_sum(s0[j]);
                            const float b = warp_sum(s1[j]);
                            if (lane == 0) { res[j][i0] = a; res[j][i1] = b; }
                        }
                    };
                    switch (cn) {
                        case 1: pass(std::integral_constant<int, 1>{}); break;
                        case 2: pass(std::integral_constant<int, 2>{}); break;
                        case 3: pass(std::integral_constant<int, 3>{}); break;
                        default: pass(std::integral_constant<int, 4>{}); break;
                    }
                }
                __syncthreads();
                if (warp < cn) {
                    const float gg = res[warp][lane];
                    const float uu = res[warp][32 + lane];
                    const float xi = __fmul_rn(__fdividef(gg, __fadd_rn(1.0f, __expf(-gg))), uu);
                    float amax = fabsf(xi), sum = xi;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                        sum += __shfl_xor_sync(0xffffffffu, sum, o);
                    }
                    const float d = q8_1_finite(sh9_fast_div(amax, 127.0f));
                    const int8_t q = sh9_q8_1_quant_fast(xi, d, amax);
                    block_q8_1* y = sh_hq + (size_t) (c0 + warp) * hb + blockIdx.x;
                    y->qs[lane] = q;
                    if (lane == 0) y->ds = q8_1_ds(d, sum);
                }
            }
            return;
        }
    } else {
        (void) sh_gate_;
        (void) sh_up_;
        (void) sh_hq_;
        (void) sh_ntok;
    }

    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* STRATA_PDL_RESTRICT n_groups = n_groups_;
    const int32_t* STRATA_PDL_RESTRICT ent_tok = ent_tok_;
    block_q8_1* __restrict__ hq = hq_;
    const int g = WITH_SH9 ? ((int) blockIdx.y - 1) : (int) blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;

    sh9_stage_iq_grid<TG, NT>(sgrid, tid);
    const uint32_t* sg_ptr = kStageSplit ? (const uint32_t*) sgrid : nullptr;

    using F = Fmt<TG>;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    constexpr int nb = 2048 / F::qk;       // 8
    constexpr int n_items = nb * F::ipb;   // 64
    const int r0 = (int) blockIdx.x * 32;
    auto wrow = [&](int i) -> const uint8_t* {
        return blob + (i < 32 ? (size_t) 0 : L.up_off) + (size_t) (r0 + (i & 31)) * L.gu_row;
    };
    for (int c0 = e0; c0 < e1; c0 += LDS_NT) {
        const int cn = min(LDS_NT, e1 - c0);
        __syncthreads();
        for (int j = 0; j < cn; ++j) {
            const int* src = reinterpret_cast<const int*>(xq + (size_t) ent_tok[c0 + j] * xb);
            for (int i = tid; i < xb * 9; i += NT) sx_raw[j * xb * 9 + i] = src[i];
        }
        __syncthreads();
        for (int p = 0; p < 2; ++p) {
            const int i0 = p * (2 * kWarps) + warp;
            const int i1 = i0 + kWarps;
            const uint8_t* w0 = wrow(i0);
            const uint8_t* w1 = wrow(i1);
            auto pass = [&](auto ntc) {
                constexpr int NTC = decltype(ntc)::value;
                float s0[NTC], s1[NTC];
#pragma unroll
                for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                for (int k = lane; k < n_items; k += 32) {
                    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                    {
                        const auto rw0 = Split<TG>::template load<kStageSplit>(w0, kbx, iqs, sg_ptr);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                            s0[j] += Split<TG>::apply(rw0, xk, iqs);
                        }
                    }
                    {
                        const auto rw1 = Split<TG>::template load<kStageSplit>(w1, kbx, iqs, sg_ptr);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                            s1[j] += Split<TG>::apply(rw1, xk, iqs);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float a = warp_sum(s0[j]);
                    const float b = warp_sum(s1[j]);
                    if (lane == 0) { res[j][i0] = a; res[j][i1] = b; }
                }
            };
            switch (cn) {
                case 1: pass(std::integral_constant<int, 1>{}); break;
                case 2: pass(std::integral_constant<int, 2>{}); break;
                case 3: pass(std::integral_constant<int, 3>{}); break;
                default: pass(std::integral_constant<int, 4>{}); break;
            }
        }
        __syncthreads();
        if (warp < cn) {
            const float gg = res[warp][lane];
            const float uu = res[warp][32 + lane];
            const float xi = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            const float d = q8_1_finite(amax / 127.0f);
            const int8_t q = q8_1_quant(xi, d, amax);
            block_q8_1* y = hq + (size_t) (c0 + warp) * hb + blockIdx.x;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
#else
    (void) grp_ptr_; (void) grp_start_; (void) n_groups_; (void) ent_tok_; (void) xq_;
    (void) L; (void) hq_; (void) sh_gate_; (void) sh_up_; (void) sh_hq_; (void) sh_ntok;
#endif
}

// Opt-in IQ3_S(21) / IQ3_XXS(18) / IQ2_S(22) / IQ4_XS(23) NT=512 8-lane sub-warp Down kernel (STRATA_IQ3_SH9=1).
// 64 rows/CTA in 1 pass (64 sub-warps x 8 lanes = 512 threads, 100% active lanes on n_items=16).
// Uses __fadd_rn across k=slane and k=slane+8 to prevent FMA contraction, matching native_down_lds_kernel's
// use_sub16 (o=8 shuffle FADD) to 0-ULP memcmp == 0!
template<int TD, bool WITH_SH9>
__global__ void __launch_bounds__(512) native_down_lds_iq_sh9_kernel(const unsigned long long* grp_ptr_,
                                                                     const int32_t* grp_start_,
                                                                     const int32_t* n_groups_,
                                                                     const int32_t* ent_dst_,
                                                                     const block_q8_1* hq_,
                                                                     NativeExpertLayout L,
                                                                     float* out_,
                                                                     const uint8_t* sh_down_,
                                                                     const block_q8_1* sh_hq_,
                                                                     float* sh_out_,
                                                                     int sh_ntok) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 750)
    pdl_wait();
    pdl_trigger();   // REVIEW-NV S4: wait before trigger
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* STRATA_PDL_RESTRICT n_groups = n_groups_;
    const int32_t* STRATA_PDL_RESTRICT ent_dst = ent_dst_;
    const block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    float* __restrict__ out = out_;

    constexpr int NT = 512;
    constexpr int kWarps = NT / 32;   // 16
    constexpr int hb = 16;            // 512 / 32
    constexpr bool kStageSplit = (TD == 18 || TD == 21 || TD == 22);
    constexpr int kGridN = (TD == 22) ? 2048 : (TD == 21) ? 1024 : (TD == 18) ? 512 : 1;
    __shared__ uint32_t sgrid[kGridN];
    extern __shared__ int sh_raw[];
    const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(sh_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    if constexpr (WITH_SH9) {
        if (blockIdx.y == 0) {
            using F8 = Fmt<8>;
            constexpr int nb8 = 512 / F8::qk;                        // 16
            constexpr size_t row_bytes8 = nb8 * sizeof(block_q8_0);  // 544 B
            const uint8_t* STRATA_PDL_RESTRICT w_down = sh_down_;
            const block_q8_1* STRATA_PDL_RESTRICT sh_hq = sh_hq_;
            float* __restrict__ sh_out = sh_out_;
            const int kbx0 = lane >> 2;       // 0..7
            const int kbx1 = kbx0 + 8;        // 8..15
            const int iqs = 2 * (lane & 3);   // 0, 2, 4, 6
            for (int c0 = 0; c0 < sh_ntok; c0 += LDS_NT) {
                const int cn = min(LDS_NT, sh_ntok - c0);
                __syncthreads();
                {
                    const int* src = reinterpret_cast<const int*>(sh_hq + (size_t) c0 * hb);
                    const int total_ints = cn * hb * 9;
                    for (int i = tid; i < total_ints; i += NT) sh_raw[i] = src[i];
                }
                __syncthreads();
                for (int p = 0; p < 2; ++p) {
                    const int r0 = blockIdx.x * 64 + p * (2 * kWarps) + warp;
                    const int r1 = r0 + kWarps;
                    const uint8_t* w0 = w_down + (size_t) r0 * row_bytes8;
                    const uint8_t* w1 = w_down + (size_t) r1 * row_bytes8;
                    auto pass = [&](auto ntc) {
                        constexpr int NTC = decltype(ntc)::value;
                        float s0[NTC], s1[NTC];
                        {
                            const auto rw0 = Split<8>::template load<false>(w0, kbx0, iqs, nullptr);
                            const auto rw1 = Split<8>::template load<false>(w1, kbx0, iqs, nullptr);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = s_hq + (size_t) j * hb + kbx0;
                                s0[j] = __fadd_rn(0.0f, Split<8>::apply(rw0, xk, iqs));
                                s1[j] = __fadd_rn(0.0f, Split<8>::apply(rw1, xk, iqs));
                            }
                        }
                        {
                            const auto rw0 = Split<8>::template load<false>(w0, kbx1, iqs, nullptr);
                            const auto rw1 = Split<8>::template load<false>(w1, kbx1, iqs, nullptr);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = s_hq + (size_t) j * hb + kbx1;
                                const float p0 = __fadd_rn(0.0f, Split<8>::apply(rw0, xk, iqs));
                                const float p1 = __fadd_rn(0.0f, Split<8>::apply(rw1, xk, iqs));
                                s0[j] = __fadd_rn(s0[j], p0);
                                s1[j] = __fadd_rn(s1[j], p1);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const float a = warp_sum(s0[j]);
                            const float b = warp_sum(s1[j]);
                            if (lane == 0) {
                                sh_out[(size_t) (c0 + j) * 2048 + r0] = a;
                                sh_out[(size_t) (c0 + j) * 2048 + r1] = b;
                            }
                        }
                    };
                    switch (cn) {
                        case 1: pass(std::integral_constant<int, 1>{}); break;
                        case 2: pass(std::integral_constant<int, 2>{}); break;
                        case 3: pass(std::integral_constant<int, 3>{}); break;
                        default: pass(std::integral_constant<int, 4>{}); break;
                    }
                }
            }
            return;
        }
    } else {
        (void) sh_down_;
        (void) sh_hq_;
        (void) sh_out_;
        (void) sh_ntok;
    }

    const int g = WITH_SH9 ? ((int) blockIdx.y - 1) : (int) blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;

    sh9_stage_iq_grid<TD, NT>(sgrid, tid);
    const uint32_t* sg_ptr = kStageSplit ? (const uint32_t*) sgrid : nullptr;

    using F = Fmt<TD>;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    constexpr int nb = 512 / F::qk;        // 2
    constexpr int n_items = nb * F::ipb;   // 16
    const int sub_row = tid >> 3;          // 0..63
    const int slane = tid & 7;             // 0..7
    const int r = (int) blockIdx.x * 64 + sub_row;
    const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;

    for (int c0 = e0; c0 < e1; c0 += LDS_NT) {
        const int cn = min(LDS_NT, e1 - c0);
        __syncthreads();
        {
            const int* src = reinterpret_cast<const int*>(hq + (size_t) c0 * hb);
            const int total_ints = cn * hb * 9;
            for (int i = tid; i < total_ints; i += NT) sh_raw[i] = src[i];
        }
        __syncthreads();
        auto pass8 = [&](auto ntc) {
            constexpr int NTC = decltype(ntc)::value;
            float s[NTC];
#pragma unroll
            for (int j = 0; j < NTC; ++j) s[j] = 0.0f;
            for (int k = slane; k < n_items; k += 8) {
                const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                const auto rw = Split<TD>::template load<kStageSplit>(w, kbx, iqs, sg_ptr);
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const block_q8_1* xk = s_hq + (size_t) j * hb + kbx * (F::qk / 32);
                    s[j] = __fadd_rn(s[j], Split<TD>::apply(rw, xk, iqs));
                }
            }
#pragma unroll
            for (int j = 0; j < NTC; ++j) {
                float v = s[j];
#pragma unroll
                for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (slane == 0) out[(size_t) ent_dst[c0 + j] * 2048 + r] = v;
            }
        };
        switch (cn) {
            case 1: pass8(std::integral_constant<int, 1>{}); break;
            case 2: pass8(std::integral_constant<int, 2>{}); break;
            case 3: pass8(std::integral_constant<int, 3>{}); break;
            default: pass8(std::integral_constant<int, 4>{}); break;
        }
    }
#else
    (void) grp_ptr_; (void) grp_start_; (void) n_groups_; (void) ent_dst_; (void) hq_;
    (void) L; (void) out_; (void) sh_down_; (void) sh_hq_; (void) sh_out_; (void) sh_ntok;
#endif
}


// ============================================================================
// Opt-in aligned LDG.128 + __funnelshift_r vectorized sh9 decode MoE kernels
// (STRATA_SH9_VEC128=1, default 0; requires STRATA_Q4_OPT runtime gate).
//
// Eliminates narrow LDG.16 / LDG.32 / LDG.U8 global weight loads on odd-sized
// super-blocks (98 B IQ3_XXS, 110 B Q3_K/IQ3_S, 82 B IQ2_S, 84 B Q2_K, 136 B
// IQ4_XS, 34 B Q8_0 shared expert) via warp-cooperative aligned 16 B LDG.128
// staging into SMEM + __funnelshift_r word extraction:
//   - 0-ULP bitwise identical arithmetic to native_*_sh9_kernel / native_*_iq_sh9_kernel.
//   - 0 misaligned-address or OOB faults (aligned = raw & ~15ULL with bounds check).
//   - DOWN hoists 4-row warp weight staging outside the c0 token loop (zero global
//     weight reloads across hot c=16 batches) and runs 100% active 8-lane sub-warps
//     for both IQ and K-quant (Q3_K / Q2_K) formats.
// ============================================================================
// STRATA_SH9_VEC128 mode (default 0):
//   0 = disabled (default upstream sh9 path)
//   1 = selective proven formats: Q3_K(11), IQ3_XXS(18), IQ3_S(21) (+ Q8_0 sh9) with SMEM sgrid & 8-tok DOWN reuse
//   2 = all 6 supported formats (Q2_K, Q3_K, IQ3_XXS, IQ3_S, IQ2_S, IQ4_XS + Q8_0 sh9)
inline int moe_sh9_vec128_mode() {
    if (!strata::core::q4_opt_enabled()) return 0;
    const char* v = std::getenv("STRATA_SH9_VEC128");
    if (v == nullptr || v[0] == '\0') return 0;
    const int mode = std::atoi(v);
    return (mode == 1 || mode == 2) ? mode : 0;
}

inline bool moe_sh9_vec128_type_ok(int ty, int mode) {
    if (mode == 1) return ty == 11 || ty == 18 || ty == 21;
    if (mode >= 2) return ty == 10 || ty == 11 || ty == 18 || ty == 21 || ty == 22 || ty == 23;
    return false;
}

// SWAR-only IQ grid stager for SH9_VEC128 kernels: drops sgrid[256..511] (IQ3_XXS: 2 KiB -> 1 KiB)
// and sgrid[512..1023] (IQ3_S: 4 KiB -> 2 KiB) because Sh9VecLoad<18>/<21> compute bit-exact SWAR negation in registers.
template<int TY, int NT>
__device__ __forceinline__ void sh9_vec_stage_iq_grid(uint32_t* sgrid, int tid) {
    if constexpr (TY == 18) {
        if (tid < 256) sgrid[tid] = iq3xxs_grid[tid];
    } else if constexpr (TY == 21) {
        for (int i = tid; i < 512; i += NT) sgrid[i] = iq3s_grid[i];
    } else if constexpr (TY == 22) {
        stage_iq2_split<1024>(sgrid, iq2s_grid, tid, NT);
    } else {
        (void) sgrid;
        (void) tid;
    }
}

// 100% branchless SMEM unaligned word extractors (s_w is padded by +1 uint4 so s_u32[w+1] is always in-bounds;
// eliminates 50/50 warp divergence between even/odd super-blocks on 98 B IQ3_XXS and 110 B Q3_K/IQ3_S!).
__device__ __forceinline__ uint32_t sh9_smem_ld_u32(const uint32_t* __restrict__ s_u32, uint32_t pos) {
    const uint32_t w = pos >> 2;
    const uint32_t sh = (pos & 3u) << 3;
    return __funnelshift_r(s_u32[w], s_u32[w + 1], sh);
}

__device__ __forceinline__ int2 sh9_smem_ld_i32x2(const uint32_t* __restrict__ s_u32, uint32_t pos) {
    const uint32_t w = pos >> 2;
    const uint32_t sh = (pos & 3u) << 3;
    const uint32_t a = s_u32[w], b = s_u32[w + 1], c = s_u32[w + 2];
    return make_int2((int) __funnelshift_r(a, b, sh), (int) __funnelshift_r(b, c, sh));
}

__device__ __forceinline__ uint16_t sh9_smem_ld_u16(const uint32_t* __restrict__ s_u32, uint32_t pos) {
    if (__builtin_expect((pos & 1u) == 0u, 1)) {
        return reinterpret_cast<const uint16_t*>(s_u32)[pos >> 1];
    }
    const uint32_t w = pos >> 2;
    const uint32_t sh = (pos & 3u) << 3;
    return static_cast<uint16_t>(__funnelshift_r(s_u32[w], s_u32[w + 1], sh));
}

__device__ __forceinline__ uint8_t sh9_smem_ld_u8(const uint32_t* __restrict__ s_u32, uint32_t pos) {
    return static_cast<uint8_t>((s_u32[pos >> 2] >> ((pos & 3u) << 3)) & 0xFFu);
}

__device__ __forceinline__ int sh9_q3k_scale_smem(const uint32_t* __restrict__ s_u32, uint32_t sc_pos, int is) {
    const uint32_t b_lo = sh9_smem_ld_u8(s_u32, sc_pos + (uint32_t) (is < 8 ? is : is - 8));
    const uint32_t b_hi = sh9_smem_ld_u8(s_u32, sc_pos + (uint32_t) (is < 4 ? is + 8 : is < 8 ? is + 4 : is < 12 ? is : is - 4));
    const int us = is < 4  ? ((int) (b_lo & 0xFu) | (((int) ((b_hi >> 0) & 3u)) << 4)) :
                   is < 8  ? ((int) (b_lo & 0xFu) | (((int) ((b_hi >> 2) & 3u)) << 4)) :
                   is < 12 ? ((int) (b_lo >> 4)   | (((int) ((b_hi >> 4) & 3u)) << 4)) :
                             ((int) (b_lo >> 4)   | (((int) ((b_hi >> 6) & 3u)) << 4));
    return us - 32;
}

// Safe 16B-aligned warp staging helper: uses single-pass coalesced LDG.128 whenever the
// enclosing [bounds_beg, bounds_end) covers [aligned, aligned + n_vec*16), else safe edge bytes.
// Single `bool fast_ok` flag avoids keeping 2x 64-bit bounds pointers live in inner loops!
__device__ __forceinline__ uint32_t sh9_warp_stage_128(
    uint4* __restrict__ s_dst_u4, const uint8_t* __restrict__ src, uint32_t n_bytes,
    uintptr_t bounds_beg, uintptr_t bounds_end, int lane) {
    const uintptr_t raw = reinterpret_cast<uintptr_t>(src);
    const uint32_t misalign = static_cast<uint32_t>(raw & 15u);
    const uintptr_t aligned = raw & ~uintptr_t{15};
    const uint32_t n_vec = (n_bytes + misalign + 15u) >> 4;
    const uint4* aligned_src = reinterpret_cast<const uint4*>(aligned);
    // WAR barrier: ensure all warp lanes have completed prior SMEM reads before overwriting s_dst_u4.
    __syncwarp();
    if (__builtin_expect(aligned >= bounds_beg && aligned + (uintptr_t) n_vec * 16u <= bounds_end, 1)) {
        for (uint32_t v = (uint32_t) lane; v < n_vec; v += 32u) {
            s_dst_u4[v] = __ldg(aligned_src + v);
        }
    } else {
        for (uint32_t v = (uint32_t) lane; v < n_vec; v += 32u) {
            const uintptr_t va = aligned + (uintptr_t) v * 16u;
            if (va >= bounds_beg && va + 16u <= bounds_end) {
                s_dst_u4[v] = __ldg(aligned_src + v);
            } else {
                uint8_t* s_dst_u8 = reinterpret_cast<uint8_t*>(s_dst_u4 + v);
#pragma unroll 1
                for (uint32_t b = 0; b < 16u; ++b) {
                    const uintptr_t ba = va + b;
                    s_dst_u8[b] = (ba >= raw && ba < raw + n_bytes)
                        ? __ldg(reinterpret_cast<const uint8_t*>(ba)) : (uint8_t) 0u;
                }
            }
        }
    }
    __syncwarp();
    return misalign;
}

// Fast-path aligned staging for rows strictly inside a blob whose [blob_beg, blob_end) is known to cover all rows
// (e.g., GU rows strictly before down_off, or 16B-aligned base). Zero live bounds pointers -> saves 4 regs on sm_86!
template<bool SINGLE_WAVE = false>
__device__ __forceinline__ uint32_t sh9_warp_stage_128_inbounds(
    uint4* __restrict__ s_dst_u4, const uint8_t* __restrict__ src, uint32_t n_bytes, int lane) {
    const uintptr_t raw = reinterpret_cast<uintptr_t>(src);
    const uint32_t misalign = static_cast<uint32_t>(raw & 15u);
    const uintptr_t aligned = raw & ~uintptr_t{15};
    const uint32_t n_vec = (n_bytes + misalign + 15u) >> 4;
    const uint4* aligned_src = reinterpret_cast<const uint4*>(aligned);
    if constexpr (SINGLE_WAVE) {
        // Issue LDG.128 before the WAR barrier so global load latency overlaps prior SMEM reads.
        uint4 v0 = (static_cast<uint32_t>(lane) < n_vec) ? __ldg(aligned_src + lane) : make_uint4(0u, 0u, 0u, 0u);
        __syncwarp();
        if (static_cast<uint32_t>(lane) < n_vec) s_dst_u4[lane] = v0;
    } else {
        uint4 v0 = (static_cast<uint32_t>(lane) < n_vec) ? __ldg(aligned_src + lane) : make_uint4(0u, 0u, 0u, 0u);
        uint4 v1 = (static_cast<uint32_t>(lane + 32) < n_vec) ? __ldg(aligned_src + lane + 32) : make_uint4(0u, 0u, 0u, 0u);
        __syncwarp();
        if (static_cast<uint32_t>(lane) < n_vec) s_dst_u4[lane] = v0;
        if (static_cast<uint32_t>(lane + 32) < n_vec) s_dst_u4[lane + 32] = v1;
        for (uint32_t v = (uint32_t) lane + 64u; v < n_vec; v += 32u) {
            s_dst_u4[v] = __ldg(aligned_src + v);
        }
    }
    __syncwarp();
    return misalign;
}

__device__ __forceinline__ void sh9_cta_stage_ints_128(
    int* __restrict__ dst_raw, const int* __restrict__ src_raw, int total_ints, int tid, int nt) {
    if ((((reinterpret_cast<uintptr_t>(src_raw) | reinterpret_cast<uintptr_t>(dst_raw)) & 15u) == 0u) &&
        ((total_ints & 3) == 0)) {
        const uint4* src_v4 = reinterpret_cast<const uint4*>(src_raw);
        uint4* dst_v4 = reinterpret_cast<uint4*>(dst_raw);
        const int total_v4 = total_ints >> 2;
        for (int i = tid; i < total_v4; i += nt) dst_v4[i] = __ldg(src_v4 + i);
    } else {
        for (int i = tid; i < total_ints; i += nt) dst_raw[i] = src_raw[i];
    }
}

template<int TY> struct Sh9VecBlockBytes;
template<> struct Sh9VecBlockBytes<8>  { static constexpr uint32_t value = (uint32_t) sizeof(block_q8_0); };
template<> struct Sh9VecBlockBytes<10> { static constexpr uint32_t value = (uint32_t) sizeof(block_q2_K); };
template<> struct Sh9VecBlockBytes<11> { static constexpr uint32_t value = (uint32_t) sizeof(block_q3_K); };
template<> struct Sh9VecBlockBytes<18> { static constexpr uint32_t value = (uint32_t) sizeof(block_iq3_xxs); };
template<> struct Sh9VecBlockBytes<21> { static constexpr uint32_t value = (uint32_t) sizeof(block_iq3_s); };
template<> struct Sh9VecBlockBytes<22> { static constexpr uint32_t value = (uint32_t) sizeof(block_iq2_s); };
template<> struct Sh9VecBlockBytes<23> { static constexpr uint32_t value = (uint32_t) sizeof(block_iq4_xs); };

template<int TY> struct Sh9VecLoad;

template<> struct Sh9VecLoad<8> {
    static_assert(sizeof(block_q8_0) == 34, "block_q8_0 size mismatch");
    template<bool STAGE_GRID = false>
    __device__ __forceinline__ static Split<8>::W load_smem(
        const uint32_t* __restrict__ s_u32, uint32_t blk_pos, int iqs, const uint32_t* __restrict__ = nullptr) {
        Split<8>::W r;
#pragma unroll
        for (int i = 0; i < VDR_Q8_0; ++i) {
            r.q[i] = (int) sh9_smem_ld_u32(s_u32, blk_pos + 2u + (uint32_t) (iqs + i) * 4u);
        }
        r.d = __half2float(__ushort_as_half(sh9_smem_ld_u16(s_u32, blk_pos)));
        return r;
    }
};

template<> struct Sh9VecLoad<10> {
    static_assert(sizeof(block_q2_K) == 84, "block_q2_K size mismatch");
    template<bool STAGE_GRID = false>
    __device__ __forceinline__ static Split<10>::W load_smem(
        const uint32_t* __restrict__ s_u32, uint32_t blk_pos, int iqs, const uint32_t* __restrict__ = nullptr) {
        const int n = iqs >> 2, j = iqs & 3, shift = 2 * j;
        const uint32_t q_off = blk_pos + 16u + (uint32_t) (32 * n);
        Split<10>::W r;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            r.q[k] = (int) ((sh9_smem_ld_u32(s_u32, q_off + (uint32_t) k * 4u) >> shift) & 0x03030303u);
        }
        const uint8_t sc0 = sh9_smem_ld_u8(s_u32, blk_pos + (uint32_t) (2 * iqs + 0));
        const uint8_t sc1 = sh9_smem_ld_u8(s_u32, blk_pos + (uint32_t) (2 * iqs + 1));
        r.s0 = (int) (sc0 & 0x0F); r.m0 = (int) (sc0 >> 4);
        r.s1 = (int) (sc1 & 0x0F); r.m1 = (int) (sc1 >> 4);
        const uint32_t dm32 = sh9_smem_ld_u32(s_u32, blk_pos + 80u);
        r.dm = __halves2half2(__ushort_as_half((uint16_t) (dm32 & 0xFFFFu)),
                              __ushort_as_half((uint16_t) (dm32 >> 16)));
        return r;
    }
};

template<> struct Sh9VecLoad<11> {
    static_assert(sizeof(block_q3_K) == 110, "block_q3_K size mismatch");
    template<bool STAGE_GRID = false>
    __device__ __forceinline__ static Split<11>::W load_smem(
        const uint32_t* __restrict__ s_u32, uint32_t blk_pos, int iqs, const uint32_t* __restrict__ = nullptr) {
        const int n = iqs >> 2, j = iqs & 3, shift = 2 * j;
        const uint32_t q_off = blk_pos + 32u + (uint32_t) (32 * n);
        Split<11>::W r;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t ql = (sh9_smem_ld_u32(s_u32, q_off + (uint32_t) k * 4u) >> shift) & 0x03030303u;
            const uint32_t hm = (sh9_smem_ld_u32(s_u32, blk_pos + (uint32_t) k * 4u) >> iqs) & 0x01010101u;
            r.w[k] = __vsub4((int) (ql | (hm << 2)), 0x04040404);
        }
        r.s0 = sh9_q3k_scale_smem(s_u32, blk_pos + 96u, 2 * iqs + 0);
        r.s1 = sh9_q3k_scale_smem(s_u32, blk_pos + 96u, 2 * iqs + 1);
        r.d = __half2float(__ushort_as_half(sh9_smem_ld_u16(s_u32, blk_pos + 108u)));
        return r;
    }
};

template<> struct Sh9VecLoad<18> {
    static_assert(sizeof(block_iq3_xxs) == 98, "block_iq3_xxs size mismatch");
    template<bool STAGE_GRID = false>
    __device__ __forceinline__ static Split<18>::W load_smem(
        const uint32_t* __restrict__ s_u32, uint32_t blk_pos, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const int2 q3_packed = sh9_smem_ld_i32x2(s_u32, blk_pos + 2u + (uint32_t) iqs * 4u);
        const uint8_t* q3 = reinterpret_cast<const uint8_t*>(&q3_packed);
        const uint32_t aux32 = sh9_smem_ld_u32(s_u32, blk_pos + 66u + (uint32_t) (iqs >> 1) * 4u);
        const uint32_t* grid = STAGE_GRID ? s_grid : iq3xxs_grid;
        Split<18>::W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int2 grid_pos = make_int2((int) grid[q3[l0 + 0]], (int) grid[q3[l0 + 1]]);
            // Bit-exact SWAR negation (all iq3xxs_grid bytes >= 4 -> zero carry; eliminates s_grid[256..511] bank conflicts).
            const uint32_t v = (aux32 >> (7 * l0 / 2)) & 0x7Fu;
            const uint32_t s = v | ((__popc(v) & 1u) << 7);
            r.g[l0 + 0] = iq3_swar_neg((uint32_t) grid_pos.x, s);
            r.g[l0 + 1] = iq3_swar_neg((uint32_t) grid_pos.y, s >> 4);
        }
        r.ls = (int) (aux32 >> 28);
        r.dw = __half2float(__ushort_as_half(sh9_smem_ld_u16(s_u32, blk_pos)));
        return r;
    }
};

template<> struct Sh9VecLoad<21> {
    static_assert(sizeof(block_iq3_s) == 110, "block_iq3_s size mismatch");
    template<bool STAGE_GRID = false>
    __device__ __forceinline__ static Split<21>::W load_smem(
        const uint32_t* __restrict__ s_u32, uint32_t blk_pos, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const int2 qs_packed = sh9_smem_ld_i32x2(s_u32, blk_pos + 2u + (uint32_t) iqs * 4u);
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_packed);
        const int qh = (int) sh9_smem_ld_u8(s_u32, blk_pos + 66u + (uint32_t) (iqs >> 1));
        const uint32_t signs_packed_32 = sh9_smem_ld_u32(s_u32, blk_pos + 74u + (uint32_t) (iqs >> 1) * 4u);
        const uint8_t* signs_packed_8 = reinterpret_cast<const uint8_t*>(&signs_packed_32);
        const uint32_t* grid = STAGE_GRID ? s_grid : iq3s_grid;
        Split<21>::W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int2 grid_pos = make_int2((int) grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                                            (int) grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
            // Bit-exact SWAR negation (all iq3s_grid bytes odd >= 1 -> zero carry; eliminates s_grid[512..1023] bank conflicts).
            const uint32_t sb = signs_packed_8[l0 / 2];
            r.g[l0 + 0] = iq3_swar_neg((uint32_t) grid_pos.x, sb);
            r.g[l0 + 1] = iq3_swar_neg((uint32_t) grid_pos.y, sb >> 4);
        }
        const uint8_t sc = sh9_smem_ld_u8(s_u32, blk_pos + 106u + (uint32_t) (iqs >> 2));
        r.ls = 1 + 2 * ((sc >> ((iqs << 1) & 0x04)) & 0x0F);
        r.dw = __half2float(__ushort_as_half(sh9_smem_ld_u16(s_u32, blk_pos)));
        return r;
    }
};

template<> struct Sh9VecLoad<22> {
    static_assert(sizeof(block_iq2_s) == 82, "block_iq2_s size mismatch");
    template<bool STAGE_GRID = false>
    __device__ __forceinline__ static Split<22>::W load_smem(
        const uint32_t* __restrict__ s_u32, uint32_t blk_pos, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const uint32_t qs_packed = sh9_smem_ld_u32(s_u32, blk_pos + 2u + (uint32_t) (iqs >> 1) * 4u);
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_packed);
        const int qh = (int) sh9_smem_ld_u8(s_u32, blk_pos + 66u + (uint32_t) (iqs >> 1));
        const uint32_t signs_packed_32 = sh9_smem_ld_u32(s_u32, blk_pos + 34u + (uint32_t) (iqs >> 1) * 4u);
        const uint8_t* signs_packed_8 = reinterpret_cast<const uint8_t*>(&signs_packed_32);
        const uint2* grid_lut = STAGE_GRID ? nullptr : (const uint2*) iq2s_grid;
        const uint8_t sc = sh9_smem_ld_u8(s_u32, blk_pos + 74u + (uint32_t) (iqs >> 1));
        Split<22>::W r;
        r.ls0 = sc & 0x0F;
        r.ls1 = sc >> 4;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t idx = qs[l0 / 2] | ((qh << (8 - l0)) & 0x300);
            const uint32_t sb = signs_packed_8[l0 / 2];
            uint32_t gx, gy;
            if constexpr (STAGE_GRID) {
                gx = s_grid[idx];
                gy = s_grid[1024 + idx];
            } else {
                const uint2 grid_pos = grid_lut[idx];
                gx = grid_pos.x;
                gy = grid_pos.y;
            }
            r.g[l0 + 0] = iq2_swar_neg(gx, sb);
            r.g[l0 + 1] = iq2_swar_neg(gy, sb >> 4);
        }
        r.dw = __half2float(__ushort_as_half(sh9_smem_ld_u16(s_u32, blk_pos)));
        return r;
    }
};

template<> struct Sh9VecLoad<23> {
    static_assert(sizeof(block_iq4_xs) == 136, "block_iq4_xs size mismatch");
    template<bool STAGE_GRID = false>
    __device__ __forceinline__ static Split<23>::W load_smem(
        const uint32_t* __restrict__ s_u32, uint32_t blk_pos, int iqs, const uint32_t* __restrict__ = nullptr) {
        Split<23>::W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            r.v[j] = get_int_from_table_16((int) sh9_smem_ld_u32(s_u32, blk_pos + 8u + (uint32_t) (iqs + j) * 4u),
                                           kvalues_iq4nl);
        }
        const uint16_t scales_h = sh9_smem_ld_u16(s_u32, blk_pos + 2u);
        const uint8_t scales_l = sh9_smem_ld_u8(s_u32, blk_pos + 4u + (uint32_t) (iqs >> 3));
        r.ls = ((scales_l >> (iqs & 0x04)) & 0x0F) | (((scales_h >> (iqs >> 1)) & 0x03) << 4);
        r.dw = __half2float(__ushort_as_half(sh9_smem_ld_u16(s_u32, blk_pos)));
        return r;
    }
};

template<int TG, bool WITH_SH9>
__global__ void __launch_bounds__(512, 2) native_gu_fused_sh9_vec128_kernel(
    const unsigned long long* grp_ptr_,
    const int32_t* grp_start_,
    const int32_t* n_groups_,
    const int32_t* ent_tok_,
    const block_q8_1* xq_,
    NativeExpertLayout L,
    block_q8_1* hq_,
    const uint8_t* sh_gate_,
    const uint8_t* sh_up_,
    block_q8_1* sh_hq_,
    int sh_ntok) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 750)
    pdl_wait();
    pdl_trigger();
    const block_q8_1* STRATA_PDL_RESTRICT xq = xq_;

    constexpr int NT = 512;
    constexpr int kWarps = NT / 32;   // 16
    constexpr int xb = 64;            // 2048 / 32
    constexpr int hb = 16;            //  512 / 32
    constexpr int kGuTileT = 2 * LDS_NT;   // 8 tokens per weight load (matches kDnTileT=8; halves GU weight DRAM at T=5..16!)
    constexpr uint32_t kBlkBytes = Sh9VecBlockBytes<TG>::value;
    constexpr uint32_t kHalfBytes = 4u * kBlkBytes;                          // 4 super-blocks per pass (<=32 uint4s for Q2_K/Q3_K/IQ3_XXS/IQ3_S/IQ2_S)
    constexpr uint32_t kSh8ChunkBytes = 8u * (uint32_t) sizeof(block_q8_0);  // 272 B
    constexpr uint32_t kGuStageBytes = (WITH_SH9 && kSh8ChunkBytes > kHalfBytes) ? kSh8ChunkBytes : kHalfBytes;
    constexpr uint32_t kGuWarpVec16 = ((kGuStageBytes + 15u + 15u) >> 4) + 1u;
    constexpr bool kStageSplit = (TG == 18 || TG == 21 || TG == 22);
    constexpr int kGridN = (TG == 22) ? 2048 : (TG == 21) ? 512 : (TG == 18) ? 256 : 1;
    constexpr bool kGuSingleWave = ((kHalfBytes + 15u + 15u) >> 4) <= 32u;

    __shared__ uint32_t sgrid[kGridN];
    __shared__ float res[kGuTileT][64];
    __shared__ short2 s_q2k_sum16[(TG == 10) ? (kGuTileT * 64) : 1];
    __shared__ uint4 s_w[kWarps][kGuWarpVec16];
    __shared__ alignas(16) int s_x_hi[LDS_NT * xb * 9];
    extern __shared__ int sx_raw[];
    const block_q8_1* sx = reinterpret_cast<const block_q8_1*>(sx_raw);
    const block_q8_1* sx1 = reinterpret_cast<const block_q8_1*>(s_x_hi);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    uint4* my_sw = s_w[warp];
    const uint32_t* my_sw32 = reinterpret_cast<const uint32_t*>(my_sw);

    if constexpr (WITH_SH9) {
        if (blockIdx.y == 0) {
            constexpr int nb8 = 64;
            constexpr size_t row_bytes8 = nb8 * sizeof(block_q8_0);          // 2176 B
            constexpr size_t sh_mat_bytes = 512u * row_bytes8;
            const uint8_t* STRATA_PDL_RESTRICT w_gate = sh_gate_;
            const uint8_t* STRATA_PDL_RESTRICT w_up = sh_up_;
            block_q8_1* __restrict__ sh_hq = sh_hq_;
            const int r0 = (int) blockIdx.x * 32;
            const int kbx_base = lane >> 2;   // 0..7
            const int iqs = 2 * (lane & 3);   // 0, 2, 4, 6
            for (int c0 = 0; c0 < sh_ntok; c0 += kGuTileT) {
                const int cn = min(kGuTileT, sh_ntok - c0);
                const int cn0 = min(LDS_NT, cn);
                const int cn1 = cn - cn0;
                __syncthreads();
                sh9_cta_stage_ints_128(sx_raw, reinterpret_cast<const int*>(xq + (size_t) c0 * xb), cn0 * xb * 9, tid, NT);
                if (cn1 > 0) {
                    sh9_cta_stage_ints_128(s_x_hi, reinterpret_cast<const int*>(xq + (size_t) (c0 + LDS_NT) * xb), cn1 * xb * 9, tid, NT);
                }
                __syncthreads();
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int i0 = p * kWarps + warp;
                    const uint8_t* w_base = (i0 < 32 ? w_gate : w_up);
                    const uint8_t* w0 = w_base + (size_t) (r0 + (i0 & 31)) * row_bytes8;
                    const uintptr_t b_beg = reinterpret_cast<uintptr_t>(w_base);
                    const uintptr_t b_end = b_beg + sh_mat_bytes;
                    const bool sh_aligned = ((b_beg & 15u) == 0u);
                    auto pass1 = [&](auto ntc) {
                        constexpr int NTC = decltype(ntc)::value;
                        float s0[NTC];
#pragma unroll
                        for (int j = 0; j < NTC; ++j) s0[j] = 0.0f;
#pragma unroll 1
                        for (int w = 0; w < 4; ++w) {
                            const int kbx0 = 8 * w + kbx_base;
                            const int kbx1 = kbx0 + 32;
                            float t[NTC];
                            {
                                const uint8_t* w0a = w0 + (size_t) (8 * w) * sizeof(block_q8_0);
                                const uint32_t mis = sh_aligned
                                    ? sh9_warp_stage_128_inbounds<true>(my_sw, w0a, kSh8ChunkBytes, lane)
                                    : sh9_warp_stage_128(my_sw, w0a, kSh8ChunkBytes, b_beg, b_end, lane);
                                const auto rw0a = Sh9VecLoad<8>::load_smem(
                                    my_sw32, mis + (uint32_t) kbx_base * (uint32_t) sizeof(block_q8_0), iqs);
#pragma unroll
                                for (int j = 0; j < NTC; ++j)
                                    t[j] = __fadd_rn(0.0f, Split<8>::apply(rw0a, sx + (size_t) j * xb + kbx0, iqs));
                            }
                            {
                                const uint8_t* w0b = w0 + (size_t) (8 * w + 32) * sizeof(block_q8_0);
                                const uint32_t mis = sh_aligned
                                    ? sh9_warp_stage_128_inbounds<true>(my_sw, w0b, kSh8ChunkBytes, lane)
                                    : sh9_warp_stage_128(my_sw, w0b, kSh8ChunkBytes, b_beg, b_end, lane);
                                const auto rw0b = Sh9VecLoad<8>::load_smem(
                                    my_sw32, mis + (uint32_t) kbx_base * (uint32_t) sizeof(block_q8_0), iqs);
#pragma unroll
                                for (int j = 0; j < NTC; ++j) {
                                    t[j] += Split<8>::apply(rw0b, sx + (size_t) j * xb + kbx1, iqs);
                                    s0[j] = (w == 0) ? t[j] : __fadd_rn(s0[j], t[j]);
                                }
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const float a = warp_sum(s0[j]);
                            if (lane == 0) res[j][i0] = a;
                        }
                    };
                    auto pass_hi = [&](auto ntc1) {
                        constexpr int NTC1 = decltype(ntc1)::value;
                        float s0[LDS_NT];
                        float s1[NTC1];
#pragma unroll
                        for (int j = 0; j < LDS_NT; ++j) s0[j] = 0.0f;
#pragma unroll
                        for (int j = 0; j < NTC1; ++j) s1[j] = 0.0f;
#pragma unroll 1
                        for (int w = 0; w < 4; ++w) {
                            const int kbx0 = 8 * w + kbx_base;
                            const int kbx1 = kbx0 + 32;
                            float t0[LDS_NT];
                            float t1[NTC1];
                            {
                                const uint8_t* w0a = w0 + (size_t) (8 * w) * sizeof(block_q8_0);
                                const uint32_t mis = sh_aligned
                                    ? sh9_warp_stage_128_inbounds<true>(my_sw, w0a, kSh8ChunkBytes, lane)
                                    : sh9_warp_stage_128(my_sw, w0a, kSh8ChunkBytes, b_beg, b_end, lane);
                                const auto rw0a = Sh9VecLoad<8>::load_smem(
                                    my_sw32, mis + (uint32_t) kbx_base * (uint32_t) sizeof(block_q8_0), iqs);
#pragma unroll
                                for (int j = 0; j < LDS_NT; ++j)
                                    t0[j] = __fadd_rn(0.0f, Split<8>::apply(rw0a, sx + (size_t) j * xb + kbx0, iqs));
#pragma unroll
                                for (int j = 0; j < NTC1; ++j)
                                    t1[j] = __fadd_rn(0.0f, Split<8>::apply(rw0a, sx1 + (size_t) j * xb + kbx0, iqs));
                            }
                            {
                                const uint8_t* w0b = w0 + (size_t) (8 * w + 32) * sizeof(block_q8_0);
                                const uint32_t mis = sh_aligned
                                    ? sh9_warp_stage_128_inbounds<true>(my_sw, w0b, kSh8ChunkBytes, lane)
                                    : sh9_warp_stage_128(my_sw, w0b, kSh8ChunkBytes, b_beg, b_end, lane);
                                const auto rw0b = Sh9VecLoad<8>::load_smem(
                                    my_sw32, mis + (uint32_t) kbx_base * (uint32_t) sizeof(block_q8_0), iqs);
#pragma unroll
                                for (int j = 0; j < LDS_NT; ++j) {
                                    t0[j] += Split<8>::apply(rw0b, sx + (size_t) j * xb + kbx1, iqs);
                                    s0[j] = (w == 0) ? t0[j] : __fadd_rn(s0[j], t0[j]);
                                }
#pragma unroll
                                for (int j = 0; j < NTC1; ++j) {
                                    t1[j] += Split<8>::apply(rw0b, sx1 + (size_t) j * xb + kbx1, iqs);
                                    s1[j] = (w == 0) ? t1[j] : __fadd_rn(s1[j], t1[j]);
                                }
                            }
                        }
#pragma unroll
                        for (int j = 0; j < LDS_NT; ++j) {
                            const float a = warp_sum(s0[j]);
                            if (lane == 0) res[j][i0] = a;
                        }
#pragma unroll
                        for (int j = 0; j < NTC1; ++j) {
                            const float a = warp_sum(s1[j]);
                            if (lane == 0) res[LDS_NT + j][i0] = a;
                        }
                    };
                    if (cn1 == 0) {
                        switch (cn0) {
                            case 1: pass1(std::integral_constant<int, 1>{}); break;
                            case 2: pass1(std::integral_constant<int, 2>{}); break;
                            case 3: pass1(std::integral_constant<int, 3>{}); break;
                            default: pass1(std::integral_constant<int, 4>{}); break;
                        }
                    } else {
                        switch (cn1) {
                            case 1: pass_hi(std::integral_constant<int, 1>{}); break;
                            case 2: pass_hi(std::integral_constant<int, 2>{}); break;
                            case 3: pass_hi(std::integral_constant<int, 3>{}); break;
                            default: pass_hi(std::integral_constant<int, 4>{}); break;
                        }
                    }
                }
                __syncthreads();
                if (warp < cn) {
                    const float gg = res[warp][lane];
                    const float uu = res[warp][32 + lane];
                    const float xi = __fmul_rn(__fdividef(gg, __fadd_rn(1.0f, __expf(-gg))), uu);
                    float amax = fabsf(xi), sum = xi;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                        sum += __shfl_xor_sync(0xffffffffu, sum, o);
                    }
                    const float d = q8_1_finite(sh9_fast_div(amax, 127.0f));
                    const int8_t q = sh9_q8_1_quant_fast(xi, d, amax);
                    block_q8_1* y = sh_hq + (size_t) (c0 + warp) * hb + blockIdx.x;
                    y->qs[lane] = q;
                    if (lane == 0) y->ds = q8_1_ds(d, sum);
                }
            }
            return;
        }
    } else {
        (void) sh_gate_; (void) sh_up_; (void) sh_hq_; (void) sh_ntok;
    }

    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* STRATA_PDL_RESTRICT n_groups = n_groups_;
    const int32_t* STRATA_PDL_RESTRICT ent_tok = ent_tok_;
    block_q8_1* __restrict__ hq = hq_;
    const int g = WITH_SH9 ? ((int) blockIdx.y - 1) : (int) blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;

    sh9_vec_stage_iq_grid<TG, NT>(sgrid, tid);
    const uint32_t* sg_ptr = kStageSplit ? (const uint32_t*) sgrid : nullptr;

    using F = Fmt<TG>;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const int r0 = (int) blockIdx.x * 32;
    const int local_kbx = lane >> 3;           // 0..3 (4 super-blocks per 32-lane pass)
    const int iqs = F::step * (lane & 7);      // sub-block offset within super-block
    auto wrow = [&](int i) -> const uint8_t* {
        return blob + (i < 32 ? (size_t) 0 : L.up_off) + (size_t) (r0 + (i & 31)) * L.gu_row;
    };

    for (int c0 = e0; c0 < e1; c0 += kGuTileT) {
        const int cn = min(kGuTileT, e1 - c0);
        const int cn0 = min(LDS_NT, cn);
        const int cn1 = cn - cn0;
        __syncthreads();
        for (int j = 0; j < cn0; ++j) {
            sh9_cta_stage_ints_128(sx_raw + j * xb * 9,
                                   reinterpret_cast<const int*>(xq + (size_t) ent_tok[c0 + j] * xb),
                                   xb * 9, tid, NT);
        }
        for (int j = 0; j < cn1; ++j) {
            sh9_cta_stage_ints_128(s_x_hi + j * xb * 9,
                                   reinterpret_cast<const int*>(xq + (size_t) ent_tok[c0 + LDS_NT + j] * xb),
                                   xb * 9, tid, NT);
        }
        __syncthreads();
        if constexpr (TG == 10) {
            if (tid < cn * xb) {
                const block_q8_1& blk = (tid < LDS_NT * xb) ? sx[tid] : sx1[tid - LDS_NT * xb];
                const int* u = reinterpret_cast<const int*>(blk.qs);
                int s0 = ggml_cuda_dp4a(0x01010101, u[0], 0);
                s0 = ggml_cuda_dp4a(0x01010101, u[1], s0);
                s0 = ggml_cuda_dp4a(0x01010101, u[2], s0);
                s0 = ggml_cuda_dp4a(0x01010101, u[3], s0);
                int s1 = ggml_cuda_dp4a(0x01010101, u[4], 0);
                s1 = ggml_cuda_dp4a(0x01010101, u[5], s1);
                s1 = ggml_cuda_dp4a(0x01010101, u[6], s1);
                s1 = ggml_cuda_dp4a(0x01010101, u[7], s1);
                s_q2k_sum16[tid] = make_short2((short) s0, (short) s1);
            }
            __syncthreads();
        }
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const int i0 = p * kWarps + warp;
            const size_t w0_off = (i0 < 32 ? (size_t) 0 : L.up_off) + (size_t) (r0 + (i0 & 31)) * L.gu_row;
            const uint8_t* w0 = blob + w0_off;
            const bool can_fast_lo = (w0_off >= 16u) || ((reinterpret_cast<uintptr_t>(blob) & 15u) == 0u);
            const bool can_fast_hi = (w0_off + 8u * (size_t) kBlkBytes + 16u <= L.bytes);
            auto pass1 = [&](auto ntc) {
                constexpr int NTC = decltype(ntc)::value;
                float s0[NTC];
#pragma unroll
                for (int j = 0; j < NTC; ++j) s0[j] = 0.0f;
#pragma unroll 1
                for (int half = 0; half < 2; ++half) {
                    const uint8_t* w_half = w0 + (size_t) (half * 4) * kBlkBytes;
                    const bool inbounds = can_fast_hi && (half == 1 || can_fast_lo);
                    const uint32_t mis = inbounds
                        ? sh9_warp_stage_128_inbounds<kGuSingleWave>(my_sw, w_half, kHalfBytes, lane)
                        : sh9_warp_stage_128(my_sw, w_half, kHalfBytes,
                                             reinterpret_cast<uintptr_t>(blob),
                                             reinterpret_cast<uintptr_t>(blob) + L.bytes, lane);
                    const int kbx = half * 4 + local_kbx;
                    const auto rw = Sh9VecLoad<TG>::template load_smem<kStageSplit>(
                        my_sw32, mis + (uint32_t) local_kbx * kBlkBytes, iqs, sg_ptr);
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                        if constexpr (TG == 10) {
                            s0[j] += sh9_q2k_apply_s16(rw, xk, iqs, s_q2k_sum16[j * xb + kbx * 8 + iqs]);
                        } else {
                            s0[j] += Split<TG>::apply(rw, xk, iqs);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float a = warp_sum(s0[j]);
                    if (lane == 0) res[j][i0] = a;
                }
            };
            auto pass_hi = [&](auto ntc1) {
                constexpr int NTC1 = decltype(ntc1)::value;
                float s0[LDS_NT];
                float s1[NTC1];
#pragma unroll
                for (int j = 0; j < LDS_NT; ++j) s0[j] = 0.0f;
#pragma unroll
                for (int j = 0; j < NTC1; ++j) s1[j] = 0.0f;
#pragma unroll 1
                for (int half = 0; half < 2; ++half) {
                    const uint8_t* w_half = w0 + (size_t) (half * 4) * kBlkBytes;
                    const bool inbounds = can_fast_hi && (half == 1 || can_fast_lo);
                    const uint32_t mis = inbounds
                        ? sh9_warp_stage_128_inbounds<kGuSingleWave>(my_sw, w_half, kHalfBytes, lane)
                        : sh9_warp_stage_128(my_sw, w_half, kHalfBytes,
                                             reinterpret_cast<uintptr_t>(blob),
                                             reinterpret_cast<uintptr_t>(blob) + L.bytes, lane);
                    const int kbx = half * 4 + local_kbx;
                    const auto rw = Sh9VecLoad<TG>::template load_smem<kStageSplit>(
                        my_sw32, mis + (uint32_t) local_kbx * kBlkBytes, iqs, sg_ptr);
#pragma unroll
                    for (int j = 0; j < LDS_NT; ++j) {
                        const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                        if constexpr (TG == 10) {
                            s0[j] += sh9_q2k_apply_s16(rw, xk, iqs, s_q2k_sum16[j * xb + kbx * 8 + iqs]);
                        } else {
                            s0[j] += Split<TG>::apply(rw, xk, iqs);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC1; ++j) {
                        const block_q8_1* xk = sx1 + (size_t) j * xb + kbx * (F::qk / 32);
                        if constexpr (TG == 10) {
                            s1[j] += sh9_q2k_apply_s16(rw, xk, iqs, s_q2k_sum16[(LDS_NT + j) * xb + kbx * 8 + iqs]);
                        } else {
                            s1[j] += Split<TG>::apply(rw, xk, iqs);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < LDS_NT; ++j) {
                    const float a = warp_sum(s0[j]);
                    if (lane == 0) res[j][i0] = a;
                }
#pragma unroll
                for (int j = 0; j < NTC1; ++j) {
                    const float a = warp_sum(s1[j]);
                    if (lane == 0) res[LDS_NT + j][i0] = a;
                }
            };
            if (cn1 == 0) {
                switch (cn0) {
                    case 1: pass1(std::integral_constant<int, 1>{}); break;
                    case 2: pass1(std::integral_constant<int, 2>{}); break;
                    case 3: pass1(std::integral_constant<int, 3>{}); break;
                    default: pass1(std::integral_constant<int, 4>{}); break;
                }
            } else {
                switch (cn1) {
                    case 1: pass_hi(std::integral_constant<int, 1>{}); break;
                    case 2: pass_hi(std::integral_constant<int, 2>{}); break;
                    case 3: pass_hi(std::integral_constant<int, 3>{}); break;
                    default: pass_hi(std::integral_constant<int, 4>{}); break;
                }
            }
        }
        __syncthreads();
        if (warp < cn) {
            const float gg = res[warp][lane];
            const float uu = res[warp][32 + lane];
            const float xi = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            const float d = q8_1_finite(amax / 127.0f);
            const int8_t q = q8_1_quant(xi, d, amax);
            block_q8_1* y = hq + (size_t) (c0 + warp) * hb + blockIdx.x;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
#else
    (void) grp_ptr_; (void) grp_start_; (void) n_groups_; (void) ent_tok_; (void) xq_;
    (void) L; (void) hq_; (void) sh_gate_; (void) sh_up_; (void) sh_hq_; (void) sh_ntok;
#endif
}

template<int TD, bool WITH_SH9>
__global__ void __launch_bounds__(512, 2) native_down_lds_sh9_vec128_kernel(
    const unsigned long long* grp_ptr_,
    const int32_t* grp_start_,
    const int32_t* n_groups_,
    const int32_t* ent_dst_,
    const block_q8_1* hq_,
    NativeExpertLayout L,
    float* out_,
    const uint8_t* sh_down_,
    const block_q8_1* sh_hq_,
    float* sh_out_,
    int sh_ntok) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 750)
    pdl_wait();
    pdl_trigger();
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* STRATA_PDL_RESTRICT n_groups = n_groups_;
    const int32_t* STRATA_PDL_RESTRICT ent_dst = ent_dst_;
    const block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    float* __restrict__ out = out_;

    constexpr int NT = 512;
    constexpr int kWarps = NT / 32;   // 16
    constexpr int hb = 16;            // 512 / 32
    constexpr uint32_t kBlkBytes = Sh9VecBlockBytes<TD>::value;
    constexpr uint32_t kPairRowBytes = 4u * kBlkBytes;                        // 2 rows x 2 super-blocks (16 lanes/row parallel across kbx=0..1)
    constexpr uint32_t kSh8RowBytes = 16u * (uint32_t) sizeof(block_q8_0);    // 544 B
    constexpr uint32_t kDnStageBytes = (WITH_SH9 && kSh8RowBytes > kPairRowBytes) ? kSh8RowBytes : kPairRowBytes;
    constexpr uint32_t kDnWarpVec16 = ((kDnStageBytes + 15u + 15u) >> 4) + 1u;
    constexpr bool kStageSplit = (TD == 18 || TD == 21 || TD == 22);
    constexpr int kGridN = (TD == 22) ? 2048 : (TD == 21) ? 512 : (TD == 18) ? 256 : 1;
    constexpr bool kDnSingleWave = ((kPairRowBytes + 15u + 15u) >> 4) <= 32u;
    constexpr int kDnTileT = 2 * LDS_NT;      // 8 tokens per weight load (0 extra regs, 2x DRAM reuse at c=16!)

    __shared__ uint32_t sgrid[kGridN];
    __shared__ short2 s_q2k_sum16[(TD == 10) ? (kDnTileT * hb) : 1];
    __shared__ uint4 s_w[kWarps][kDnWarpVec16];
    __shared__ alignas(16) int s_hq_hi[LDS_NT * hb * 9];
    extern __shared__ int sh_raw[];
    const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(sh_raw);
    const block_q8_1* s_hq1 = reinterpret_cast<const block_q8_1*>(s_hq_hi);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    uint4* my_sw = s_w[warp];
    const uint32_t* my_sw32 = reinterpret_cast<const uint32_t*>(my_sw);

    if constexpr (WITH_SH9) {
        if (blockIdx.y == 0) {
            constexpr size_t row_bytes8 = 16u * sizeof(block_q8_0);   // 544 B
            constexpr size_t sh_mat_bytes = 2048u * row_bytes8;
            const uint8_t* STRATA_PDL_RESTRICT w_down = sh_down_;
            const block_q8_1* STRATA_PDL_RESTRICT sh_hq = sh_hq_;
            float* __restrict__ sh_out = sh_out_;
            const uintptr_t b_beg = reinterpret_cast<uintptr_t>(w_down);
            const uintptr_t b_end = b_beg + sh_mat_bytes;
            const bool sh_aligned = ((b_beg & 15u) == 0u);
            const int kbx0 = lane >> 2;       // 0..7
            const int kbx1 = kbx0 + 8;        // 8..15
            const int iqs = 2 * (lane & 3);   // 0, 2, 4, 6
            for (int c0 = 0; c0 < sh_ntok; c0 += kDnTileT) {
                const int cn = min(kDnTileT, sh_ntok - c0);
                const int cn0 = min(LDS_NT, cn);
                const int cn1 = cn - cn0;
                __syncthreads();
                sh9_cta_stage_ints_128(sh_raw, reinterpret_cast<const int*>(sh_hq + (size_t) c0 * hb), cn0 * hb * 9, tid, NT);
                if (cn1 > 0) {
                    sh9_cta_stage_ints_128(s_hq_hi, reinterpret_cast<const int*>(sh_hq + (size_t) (c0 + LDS_NT) * hb), cn1 * hb * 9, tid, NT);
                }
                __syncthreads();
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int r0 = (int) blockIdx.x * 64 + p * kWarps + warp;
                    const uint8_t* w0 = w_down + (size_t) r0 * row_bytes8;
                    const uint32_t mis = sh_aligned
                        ? sh9_warp_stage_128_inbounds<false>(my_sw, w0, kSh8RowBytes, lane)
                        : sh9_warp_stage_128(my_sw, w0, kSh8RowBytes, b_beg, b_end, lane);
                    const auto rw0a = Sh9VecLoad<8>::load_smem(
                        my_sw32, mis + (uint32_t) kbx0 * (uint32_t) sizeof(block_q8_0), iqs);
                    const auto rw0b = Sh9VecLoad<8>::load_smem(
                        my_sw32, mis + (uint32_t) kbx1 * (uint32_t) sizeof(block_q8_0), iqs);
                    auto pass1 = [&](const block_q8_1* hq_buf, int tok_base, auto ntc) {
                        constexpr int NTC = decltype(ntc)::value;
                        float s0[NTC];
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk0 = hq_buf + (size_t) j * hb + kbx0;
                            const block_q8_1* xk1 = hq_buf + (size_t) j * hb + kbx1;
                            const float p0 = __fadd_rn(0.0f, Split<8>::apply(rw0a, xk0, iqs));
                            const float p1 = __fadd_rn(0.0f, Split<8>::apply(rw0b, xk1, iqs));
                            s0[j] = __fadd_rn(p0, p1);
                        }
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const float a = warp_sum(s0[j]);
                            if (lane == 0) sh_out[(size_t) (tok_base + j) * 2048 + r0] = a;
                        }
                    };
                    switch (cn0) {
                        case 1: pass1(s_hq, c0, std::integral_constant<int, 1>{}); break;
                        case 2: pass1(s_hq, c0, std::integral_constant<int, 2>{}); break;
                        case 3: pass1(s_hq, c0, std::integral_constant<int, 3>{}); break;
                        default: pass1(s_hq, c0, std::integral_constant<int, 4>{}); break;
                    }
                    if (cn1 > 0) {
                        switch (cn1) {
                            case 1: pass1(s_hq1, c0 + LDS_NT, std::integral_constant<int, 1>{}); break;
                            case 2: pass1(s_hq1, c0 + LDS_NT, std::integral_constant<int, 2>{}); break;
                            case 3: pass1(s_hq1, c0 + LDS_NT, std::integral_constant<int, 3>{}); break;
                            default: pass1(s_hq1, c0 + LDS_NT, std::integral_constant<int, 4>{}); break;
                        }
                    }
                }
            }
            return;
        }
    } else {
        (void) sh_down_; (void) sh_hq_; (void) sh_out_; (void) sh_ntok;
    }

    const int g = WITH_SH9 ? ((int) blockIdx.y - 1) : (int) blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;

    sh9_vec_stage_iq_grid<TD, NT>(sgrid, tid);
    const uint32_t* sg_ptr = kStageSplit ? (const uint32_t*) sgrid : nullptr;

    using F = Fmt<TD>;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const uintptr_t blob_beg = reinterpret_cast<uintptr_t>(blob);
    const uintptr_t blob_end = blob_beg + L.bytes;
    const int r_warp0 = (int) blockIdx.x * 64 + warp * 4;
    const int half_warp = lane >> 4;       // 0..1 (2 rows per pass, 16 lanes per row!)
    const int il = lane & 15;              // 0..15 (exact baseline lane mapping across kbx=0..1, iqs=0..7!)
    const int kbx = il >> 3;               // 0..1
    const int iqs = F::step * (il & 7);    // sub-block offset within super-block

    for (int c0 = e0; c0 < e1; c0 += kDnTileT) {
        const int cn = min(kDnTileT, e1 - c0);
        const int cn0 = min(LDS_NT, cn);
        const int cn1 = cn - cn0;
        __syncthreads();
        sh9_cta_stage_ints_128(sh_raw, reinterpret_cast<const int*>(hq + (size_t) c0 * hb), cn0 * hb * 9, tid, NT);
        if (cn1 > 0) {
            sh9_cta_stage_ints_128(s_hq_hi, reinterpret_cast<const int*>(hq + (size_t) (c0 + LDS_NT) * hb), cn1 * hb * 9, tid, NT);
        }
        __syncthreads();
        if constexpr (TD == 10) {
            if (tid < cn * hb) {
                const block_q8_1& blk = (tid < LDS_NT * hb) ? s_hq[tid] : s_hq1[tid - LDS_NT * hb];
                const int* u = reinterpret_cast<const int*>(blk.qs);
                int s0 = ggml_cuda_dp4a(0x01010101, u[0], 0);
                s0 = ggml_cuda_dp4a(0x01010101, u[1], s0);
                s0 = ggml_cuda_dp4a(0x01010101, u[2], s0);
                s0 = ggml_cuda_dp4a(0x01010101, u[3], s0);
                int s1 = ggml_cuda_dp4a(0x01010101, u[4], 0);
                s1 = ggml_cuda_dp4a(0x01010101, u[5], s1);
                s1 = ggml_cuda_dp4a(0x01010101, u[6], s1);
                s1 = ggml_cuda_dp4a(0x01010101, u[7], s1);
                s_q2k_sum16[tid] = make_short2((short) s0, (short) s1);
            }
            __syncthreads();
        }
#pragma unroll 1
        for (int p = 0; p < 2; ++p) {
            const int r_pair0 = r_warp0 + p * 2;
            const int n_pair = min(2, max(0, (int) L.n_embd - r_pair0));
            if (n_pair <= 0) break;
            const uint8_t* w_pair = blob + L.down_off + (size_t) r_pair0 * L.d_row;
            const uint32_t pair_bytes = (uint32_t) n_pair * (uint32_t) L.d_row;
            const bool can_fast =
                (r_pair0 > 0 || L.down_off >= 16u || ((blob_beg & 15u) == 0u)) &&
                (L.down_off + (size_t) r_pair0 * L.d_row + (size_t) pair_bytes + 16u <= L.bytes);
            const uint32_t mis = can_fast
                ? sh9_warp_stage_128_inbounds<kDnSingleWave>(my_sw, w_pair, pair_bytes, lane)
                : sh9_warp_stage_128(my_sw, w_pair, pair_bytes, blob_beg, blob_end, lane);
            const int r = r_pair0 + half_warp;
            const int row_sel = (half_warp < n_pair) ? half_warp : 0;
            const auto rw = Sh9VecLoad<TD>::template load_smem<kStageSplit>(
                my_sw32, mis + (uint32_t) row_sel * (uint32_t) L.d_row + (uint32_t) kbx * kBlkBytes, iqs, sg_ptr);
            auto pass16 = [&](const block_q8_1* hq_buf, int tok_base, int sum16_base, auto ntc) {
                constexpr int NTC = decltype(ntc)::value;
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const block_q8_1* xk = hq_buf + (size_t) j * hb + kbx * (F::qk / 32);
                    float v;
                    if constexpr (TD == 10) {
                        v = sh9_q2k_apply_s16(rw, xk, iqs, s_q2k_sum16[sum16_base + j * hb + kbx * 8 + iqs]);
                    } else {
                        v = Split<TD>::apply(rw, xk, iqs);
                    }
#pragma unroll
                    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                    if (il == 0 && r < (int) L.n_embd) out[(size_t) ent_dst[tok_base + j] * 2048 + r] = v;
                }
            };
            switch (cn0) {
                case 1: pass16(s_hq, c0, 0, std::integral_constant<int, 1>{}); break;
                case 2: pass16(s_hq, c0, 0, std::integral_constant<int, 2>{}); break;
                case 3: pass16(s_hq, c0, 0, std::integral_constant<int, 3>{}); break;
                default: pass16(s_hq, c0, 0, std::integral_constant<int, 4>{}); break;
            }
            if (cn1 > 0) {
                switch (cn1) {
                    case 1: pass16(s_hq1, c0 + LDS_NT, LDS_NT * hb, std::integral_constant<int, 1>{}); break;
                    case 2: pass16(s_hq1, c0 + LDS_NT, LDS_NT * hb, std::integral_constant<int, 2>{}); break;
                    case 3: pass16(s_hq1, c0 + LDS_NT, LDS_NT * hb, std::integral_constant<int, 3>{}); break;
                    default: pass16(s_hq1, c0 + LDS_NT, LDS_NT * hb, std::integral_constant<int, 4>{}); break;
                }
            }
        }
    }
#else
    (void) grp_ptr_; (void) grp_start_; (void) n_groups_; (void) ent_dst_; (void) hq_;
    (void) L; (void) out_; (void) sh_down_; (void) sh_hq_; (void) sh_out_; (void) sh_ntok;
#endif
}

template <typename... KArgs, typename... Args>
inline void sh9_launch_pdl_raw(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                               Args&&... args) {
    if (pdl_scope() && pdl_launch_ok((const void*) kernel, stream)) {
        strata::dispatch::note("pdl: launch with a programmatic edge");
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        (void) cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
        return;
    }
    if (pdl_scope()) strata::dispatch::note("pdl: ordinary launch inside a PDL window (kernel not sm_90 code, or a predecessor is not a kernel)");
    kernel<<<grid, block, smem, stream>>>(std::forward<Args>(args)...);
}

using Sh9GuKernelFn = void (*)(const unsigned long long*, const int32_t*, const int32_t*, const int32_t*,
                               const block_q8_1*, NativeExpertLayout, block_q8_1*, const uint8_t*,
                               const uint8_t*, block_q8_1*, int);
using Sh9DnKernelFn = void (*)(const unsigned long long*, const int32_t*, const int32_t*, const int32_t*,
                               const block_q8_1*, NativeExpertLayout, float*, const uint8_t*,
                               const block_q8_1*, float*, int);

inline void sh9_vec128_gu_carveout_once() {
    static std::atomic<int> done[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return;
    }
    if (done[dev].load(std::memory_order_acquire) != 0) return;
    strata::core::ScopedCaptureRelaxed capture_guard;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8) {
        auto set_max = [](auto fn) {
            if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
                (void) cudaGetLastError();
            }
        };
        // kGuTileT=8 uses ~28-34 KiB SMEM/CTA: 100 KiB carveout keeps full 2 CTAs/SM on sm_86/sm_89!
        set_max(native_gu_fused_sh9_vec128_kernel<10, true>);
        set_max(native_gu_fused_sh9_vec128_kernel<11, true>);
        set_max(native_gu_fused_sh9_vec128_kernel<11, false>);
        set_max(native_gu_fused_sh9_vec128_kernel<18, true>);
        set_max(native_gu_fused_sh9_vec128_kernel<18, false>);
        set_max(native_gu_fused_sh9_vec128_kernel<21, true>);
        set_max(native_gu_fused_sh9_vec128_kernel<21, false>);
        set_max(native_gu_fused_sh9_vec128_kernel<22, true>);
        set_max(native_gu_fused_sh9_vec128_kernel<22, false>);
        set_max(native_gu_fused_sh9_vec128_kernel<23, true>);
        set_max(native_gu_fused_sh9_vec128_kernel<23, false>);
    } else {
        (void) cudaGetLastError();
    }
    done[dev].store(1, std::memory_order_release);
}

inline void sh9_dispatch_gu_pdl(
    Sh9GuKernelFn kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
    const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
    const int32_t* ent_tok, const block_q8_1* xq, NativeExpertLayout L, block_q8_1* hq,
    const uint8_t* sh_g, const uint8_t* sh_u, block_q8_1* sh_hq, int sh_ntok) {
    const int vec_mode = moe_sh9_vec128_mode();
    if (vec_mode > 0 && block.x == 512 && L.n_embd == 2048 && L.n_ff == 512) {
        const bool with_sh9 = (sh_g != nullptr && sh_u != nullptr && sh_hq != nullptr);
        Sh9GuKernelFn vec_k = nullptr;
        if (vec_mode == 1) {
            switch (L.gu_type) {
                case 11: vec_k = with_sh9 ? native_gu_fused_sh9_vec128_kernel<11, true> : native_gu_fused_sh9_vec128_kernel<11, false>; break;
                case 18: vec_k = with_sh9 ? native_gu_fused_sh9_vec128_kernel<18, true> : native_gu_fused_sh9_vec128_kernel<18, false>; break;
                case 21: vec_k = with_sh9 ? native_gu_fused_sh9_vec128_kernel<21, true> : native_gu_fused_sh9_vec128_kernel<21, false>; break;
                default: break;
            }
        } else {
            switch (L.gu_type) {
                case 10: if (with_sh9) vec_k = native_gu_fused_sh9_vec128_kernel<10, true>; break;
                case 11: vec_k = with_sh9 ? native_gu_fused_sh9_vec128_kernel<11, true> : native_gu_fused_sh9_vec128_kernel<11, false>; break;
                case 18: vec_k = with_sh9 ? native_gu_fused_sh9_vec128_kernel<18, true> : native_gu_fused_sh9_vec128_kernel<18, false>; break;
                case 21: vec_k = with_sh9 ? native_gu_fused_sh9_vec128_kernel<21, true> : native_gu_fused_sh9_vec128_kernel<21, false>; break;
                case 22: vec_k = with_sh9 ? native_gu_fused_sh9_vec128_kernel<22, true> : native_gu_fused_sh9_vec128_kernel<22, false>; break;
                case 23: vec_k = with_sh9 ? native_gu_fused_sh9_vec128_kernel<23, true> : native_gu_fused_sh9_vec128_kernel<23, false>; break;
                default: break;
            }
        }
        if (vec_k != nullptr) {
            sh9_vec128_gu_carveout_once();
            sh9_launch_pdl_raw(vec_k, grid, block, smem, stream,
                               grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, sh_g, sh_u, sh_hq, sh_ntok);
            return;
        }
    }
    sh9_launch_pdl_raw(kernel, grid, block, smem, stream,
                       grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, sh_g, sh_u, sh_hq, sh_ntok);
}

inline void sh9_dispatch_dn_pdl(
    Sh9DnKernelFn kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
    const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
    const int32_t* ent_dst, const block_q8_1* hq, NativeExpertLayout L, float* out,
    const uint8_t* sh_d, const block_q8_1* sh_hq, float* sh_out, int sh_ntok) {
    const int vec_mode = moe_sh9_vec128_mode();
    if (vec_mode > 0 && block.x == 512 && L.n_embd == 2048 && L.n_ff == 512) {
        const bool with_sh9 = (sh_d != nullptr && sh_hq != nullptr && sh_out != nullptr);
        Sh9DnKernelFn vec_k = nullptr;
        if (vec_mode == 1) {
            switch (L.d_type) {
                case 11: vec_k = with_sh9 ? native_down_lds_sh9_vec128_kernel<11, true> : native_down_lds_sh9_vec128_kernel<11, false>; break;
                case 18: vec_k = with_sh9 ? native_down_lds_sh9_vec128_kernel<18, true> : native_down_lds_sh9_vec128_kernel<18, false>; break;
                case 21: vec_k = with_sh9 ? native_down_lds_sh9_vec128_kernel<21, true> : native_down_lds_sh9_vec128_kernel<21, false>; break;
                default: break;
            }
        } else {
            switch (L.d_type) {
                case 10: if (with_sh9) vec_k = native_down_lds_sh9_vec128_kernel<10, true>; break;
                case 11: vec_k = with_sh9 ? native_down_lds_sh9_vec128_kernel<11, true> : native_down_lds_sh9_vec128_kernel<11, false>; break;
                case 18: vec_k = with_sh9 ? native_down_lds_sh9_vec128_kernel<18, true> : native_down_lds_sh9_vec128_kernel<18, false>; break;
                case 21: vec_k = with_sh9 ? native_down_lds_sh9_vec128_kernel<21, true> : native_down_lds_sh9_vec128_kernel<21, false>; break;
                case 22: vec_k = with_sh9 ? native_down_lds_sh9_vec128_kernel<22, true> : native_down_lds_sh9_vec128_kernel<22, false>; break;
                case 23: vec_k = with_sh9 ? native_down_lds_sh9_vec128_kernel<23, true> : native_down_lds_sh9_vec128_kernel<23, false>; break;
                default: break;
            }
        }
        if (vec_k != nullptr) {
            sh9_launch_pdl_raw(vec_k, grid, block, smem, stream,
                               grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq, sh_out, sh_ntok);
            return;
        }
    }
    sh9_launch_pdl_raw(kernel, grid, block, smem, stream,
                       grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq, sh_out, sh_ntok);
}

// More-specialized launch_pdl overloads strictly matching sh9 GU/DOWN kernel signatures.
// Keeps iq_kernels.cu 100% untouched while routing opt-in STRATA_SH9_VEC128=1 cleanly.
using strata::kernels::launch_pdl;

template <typename... Args>
inline void launch_pdl(Sh9GuKernelFn kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                       Args&&... args) {
    sh9_dispatch_gu_pdl(kernel, grid, block, smem, stream, std::forward<Args>(args)...);
}

template <typename... Args>
inline void launch_pdl(Sh9DnKernelFn kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                       Args&&... args) {
    sh9_dispatch_dn_pdl(kernel, grid, block, smem, stream, std::forward<Args>(args)...);
}
}  // namespace

#endif
