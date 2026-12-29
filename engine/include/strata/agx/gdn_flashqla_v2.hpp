#pragma once
// include/strata/agx/gdn_flashqla_v2.hpp - Warp-Specialized FlashQLA v2 64x128 Ping-Pong Tensor-Core Prefill.
//
// Self-contained Strata-AGX sidecar contract for 64x128 chunkwise Gated DeltaNet (GDN) prefill on sm_80+
// (Ampere sm_86 / Ada sm_89). Opt-in via STRATA_GDN_FLASHQLA_V2=1 (FP16-split, default=0) or =2 (BF16-split).
//
// Key architectural properties:
//   1. 64x128 Chunk Algebra (2x chunk width vs v1/upstream GCH=32):
//        - Halves sequential inter-chunk state transitions and synchronization barriers across 30 GDN layers.
//        - Doubles Tensor-Core arithmetic intensity on state reads/updates (K@S, Q@S, K^T@Dd) and intra-chunk
//          Gram/solve/output GEMMs (KK^T, QK^T, W@Y, P@D).
//   2. Warp-Specialized Producer/Consumer Ping-Pong Scan (<= 48 KiB SMEM -> 2 CTAs/SM on sm_86/sm_89):
//        - Dedicated Producer warp streams XOR-swizzled 64x128 (16 KiB) tiles and packed 64x64 (hi,lo) tiles
//          via 16B cp.async.cg into 2 ping-pong SMEM arenas (32 KiB) synchronized via hardware named barriers
//          (bar.arrive / bar.sync), overlapping DRAM/L2 transfers with Consumer mma.sync.m16n8k16 execution.
//   3. Exact 64x64 Block-Schur Triangular Inverse W = (I + A)^{-1}:
//        - Partitions (I + A) into two 32x32 diagonal blocks solved in parallel + exact FP32 Schur complement
//          W10 = -(W11 * A10) * W00, eliminating 64-step serial register chains and stack spills.
//   4. Decoupled FP32 Chunk-Local Gate Decay Gamma_[c] & Strict fla-#792 Masking:
//        - Every mma.sync.m16n8k16 product uses independent power-of-2 dynamic scaling unscaled directly into
//          FP32 accumulators; Gamma_[c] decay factors are applied strictly in FP32 (immune to 262K decay
//          overflow/underflow and 1e20 multimodal spikes).
//   5. Head-Pairing Guard:
//        - Honors STRATA_GDN_PAIR_GROUPED via STRATA_GDN_QH(vh, hk, hv) for grouped (repeat_interleave) vs
//          tiled head ordering.

#include "strata/kernels/gdn_pairing.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::agx {

inline constexpr int kFlashQlaV2Chunk = 64;
inline constexpr int kFlashQlaV2HeadDim = 128;
inline constexpr int kFlashQlaV2SuperBlock = 2048;
inline constexpr int kFlashQlaV2MaxChunksSB = kFlashQlaV2SuperBlock / kFlashQlaV2Chunk;  // 32

namespace cuda {

/// Single-launch fused prep epilogue with 64-token chunk-local FP32 cumulative gate decay Gamma_[c]:
///   - 4-tap causal conv + SiLU on all C channels (Q, K, V) + race-free history update,
///   - Overflow-safe max-scaled FP32 L2-norm on Q and K heads (finite up to FLT_MAX, 1e20 canary safe),
///   - gate = softplus(alpha + dt) * ssm_a, beta = sigmoid(beta_raw),
///   - Chunk-local FP32 inclusive cumsum gamma_cum[t, vh] reset every kFlashQlaV2Chunk=64 tokens.
bool gdn_flashqla_v2_fused_prep_epilogue(
    float* history, const float* qkv, const float* conv_w, float* hbuf,
    const float* ab, const float* dt, const float* ssm_a,
    float* gate, float* beta, float* gamma_cum,
    int64_t T, int hk, int hv, int head_dim, float l2eps, void* stream) noexcept;

/// Warp-specialized 64x128 Ping-Pong Tensor-Core chunkwise scan + output RMSNorm -> FP16 or BF16 y16.
/// `use_bf16_mma == false` (default): 3-pass split-FP16 mma.sync.m16n8k16 (22-bit mantissa, rel_err < 1e-5).
/// `use_bf16_mma == true`: 3-pass split-BF16 mma.sync.m16n8k16 (16-bit mantissa, audit/experiment mode).
bool gdn_flashqla_v2_chunk_scan_and_norm(
    float* state, const float* hbuf, const float* gate, const float* beta, const float* gamma_cum,
    const float* z, const float* norm_gamma, float eps,
    float* y_f32, uint16_t* y16, int64_t T, int hk, int hv, int head_dim,
    int64_t ld16, bool out_bf16, bool use_bf16_mma, void* stream) noexcept;

}  // namespace cuda

/// High-level prefill entry point (opt-in STRATA_GDN_FLASHQLA_V2=1|2, default=0).
/// Caller enforces `!kva_state_only && !qkvz_cat_done && !qkv_is_bf16 && !z_is_bf16`.
/// Returns true if handled completely, false to fall back cleanly to v1 or upstream path.
bool prefill_try_gdn_flashqla_v2_agx(
    float* history, const float* qkv, const float* conv_w, float* hbuf,
    const float* ab, const float* dt, const float* ssm_a,
    float* gate, float* beta, float* state,
    const float* z, const float* norm_gamma, float eps,
    float* y_f32, uint16_t* y16, int64_t T, int64_t ld16,
    bool* out_bf16_used, void* stream) noexcept;

// =================================================================================================
// Bit-Faithful Offline CPU Reference Mirror (True IEEE FP16/BF16 Split-MMA + Block-Schur + Decoupled FP32)
// =================================================================================================

namespace gdn_flashqla_v2_ref {

/// Exact IEEE-754 binary32 -> binary16 round-to-nearest-even (matches PTX cvt.rn.f16.f32).
inline uint16_t f32_to_f16_rne(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp = (u >> 23) & 0xFFu;
    const uint32_t frac = u & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (frac == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7E00u | (frac >> 13));
    }
    const int unbiased = static_cast<int>(exp) - 127;
    if (unbiased > 15) return static_cast<uint16_t>(sign | 0x7C00u);  // overflow -> Inf
    if (unbiased < -24) return static_cast<uint16_t>(sign);           // underflow -> 0
    if (unbiased < -14) {
        // Subnormal binary16
        const uint32_t sig = 0x800000u | frac;
        const int shift = -14 - unbiased + 13;  // in [14, 23]
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t mask = (1u << shift) - 1u;
        uint32_t mant = sig >> shift;
        const uint32_t rem = sig & mask;
        if (rem > half_bit || (rem == half_bit && (mant & 1u))) ++mant;
        return static_cast<uint16_t>(sign | mant);
    }
    uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
    uint32_t h_frac = frac >> 13;
    const uint32_t rem = frac & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_frac & 1u))) {
        ++h_frac;
        if (h_frac == 0x400u) {
            h_frac = 0u;
            ++h_exp;
            if (h_exp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | h_frac);
}

inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x3FFu;
    uint32_t u = 0u;
    if (exp == 0u) {
        if (frac == 0u) {
            u = sign;
        } else {
            uint32_t m = frac;
            int e = -14;
            while ((m & 0x400u) == 0u) { m <<= 1; --e; }
            m &= 0x3FFu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (frac << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

/// Exact IEEE-754 binary32 -> bfloat16 round-to-nearest-even (matches PTX cvt.rn.bf16.f32).
inline float round_bf16_rne(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        u |= 0x00400000u;
    } else {
        const uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
    }
    u &= 0xFFFF0000u;
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

inline float round_f16_rne(float x) noexcept {
    return f16_to_f32(f32_to_f16_rne(x));
}

inline float pow2_f32(int e) noexcept {
    const uint32_t u = static_cast<uint32_t>(e + 127) << 23;
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

/// Dynamic power-of-2 scale placing max |x| into [2^13, 2^14) for FP16 split (clamped to [-110, 110] = 67 decades!).
inline int dynamic_scale_exp(float max_abs) noexcept {
    if (!(max_abs > 0.0f) || !std::isfinite(max_abs)) return 0;
    uint32_t u = 0u;
    std::memcpy(&u, &max_abs, 4);
    const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127;
    if (exp < -110) return 0;  // sub-1e-33: negligible
    const int e = 13 - exp;
    return std::max(-110, std::min(110, e));
}

/// Overflow-safe max-scaled FP32 L2-norm matching gdn_flashqla_v2_fused_prep_epilogue_kernel.
inline void l2_norm_overflow_safe_f32(float* vec, int S, float eps) noexcept {
    constexpr float kL2Pow2Down = 8.271806125530277e-25f;  // 2^-80 exact IEEE-754 power of 2
    float max_abs = 0.0f;
    for (int i = 0; i < S; ++i) max_abs = std::max(max_abs, std::fabs(vec[i]));
    if (max_abs > 1e10f) {
        const float inv_m = (max_abs > 1e30f) ? kL2Pow2Down : (1.0f / max_abs);
        float sq = 0.0f;
        for (int i = 0; i < S; ++i) {
            const float u = vec[i] * inv_m;
            sq = std::fma(u, u, sq);
        }
        const float eps_s = (max_abs > 1e30f) ? 0.0f : ((eps * inv_m) * inv_m);
        const float rn = 1.0f / std::sqrt(sq + eps_s);
        for (int i = 0; i < S; ++i) vec[i] = (vec[i] * inv_m) * rn;
    } else {
        float sq = 0.0f;
        for (int i = 0; i < S; ++i) sq = std::fma(vec[i], vec[i], sq);
        const float rn = 1.0f / std::sqrt(sq + eps);
        for (int i = 0; i < S; ++i) vec[i] *= rn;
    }
}

/// Bit-faithful 3-pass split-FP16 (or split-BF16) m16n8k16 GEMM C[M, N] = A[M, K] @ B[K, N]
/// with decoupled power-of-2 dynamic scaling on A and B and pure FP32 unscaling of C.
template <bool UseBF16 = false>
inline void split_mma_gemm_f32(
    const float* A, int lda, const float* B, int ldb,
    float* C, int ldc, int M, int N, int K,
    int fixed_eA = 999, int fixed_eB = 999, bool lower_tri_a = false) noexcept {
    float maxA = 0.0f, maxB = 0.0f;
    if (fixed_eA == 999) {
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < K; ++k) maxA = std::max(maxA, std::fabs(A[m * lda + k]));
    }
    if (fixed_eB == 999) {
        for (int k = 0; k < K; ++k)
            for (int n = 0; n < N; ++n) maxB = std::max(maxB, std::fabs(B[k * ldb + n]));
    }
    const int eA = (fixed_eA == 999) ? dynamic_scale_exp(maxA) : fixed_eA;
    const int eB = (fixed_eB == 999) ? dynamic_scale_exp(maxB) : fixed_eB;
    const float sA = pow2_f32(eA), invA = pow2_f32(-eA);
    const float sB = pow2_f32(eB), invB = pow2_f32(-eB);

    auto split = [](float v, float& hi, float& lo) noexcept {
        if constexpr (UseBF16) {
            hi = round_bf16_rne(v);
            lo = round_bf16_rne(v - hi);
        } else {
            hi = round_f16_rne(v);
            lo = round_f16_rne(v - hi);
        }
    };

    std::vector<float> Ah(static_cast<size_t>(M) * K), Al(static_cast<size_t>(M) * K);
    std::vector<float> Bh(static_cast<size_t>(K) * N), Bl(static_cast<size_t>(K) * N);
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k) split(A[m * lda + k] * sA, Ah[m * K + k], Al[m * K + k]);
    for (int k = 0; k < K; ++k)
        for (int n = 0; n < N; ++n) split(B[k * ldb + n] * sB, Bh[k * N + n], Bl[k * N + n]);

    for (int m = 0; m < M; ++m) {
        const int k_max = lower_tri_a ? std::min(K, ((m / 16) + 1) * 16) : K;
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            // Exact 3-pass split MMA order matching GPU kernel: (hi.hi + hi.lo) then (lo.hi) per k16-step.
            for (int k0 = 0; k0 < k_max; k0 += 16) {
                const int ke = std::min(k0 + 16, k_max);
                float p_hh = 0.0f, p_hl = 0.0f, p_lh = 0.0f;
                for (int k = k0; k < ke; ++k) {
                    p_hh = std::fma(Ah[m * K + k], Bh[k * N + n], p_hh);
                    p_hl = std::fma(Ah[m * K + k], Bl[k * N + n], p_hl);
                    p_lh = std::fma(Al[m * K + k], Bh[k * N + n], p_lh);
                }
                acc = (acc + p_hh) + p_hl + p_lh;
            }
            C[m * ldc + n] = (acc * invA) * invB;
        }
    }
}

/// Knuth error-free TwoSum in pure FP32 (48-bit significand, eliminates CH=64 Gamma_[c](t)-Gamma_[c](i) cancellation).
inline void twosum_f32(float a, float b, float& s, float& e) noexcept {
    volatile float va = a, vb = b;
    const float sum = va + vb;
    const float v = sum - va;
    const float a_part = sum - v;
    const float err = (va - a_part) + (vb - v);
    s = sum;
    e = err;
}

inline float dd_sub_f32(float hi_a, float lo_a, float hi_b, float lo_b) noexcept {
    float s = 0.0f, e = 0.0f;
    twosum_f32(hi_a, -hi_b, s, e);
    return s + (e + (lo_a - lo_b));
}

/// Exact CPU mirror of FlashQLA v2 64x128 Tensor-Core chunkwise scan (1 value head, arbitrary T).
/// Mirrors:
///   - 64-token chunk-local compensated pure-FP32 TwoSum Gamma_[c] (48-bit significand, 0 cancellation),
///   - Split-FP16 (or BF16) m16n8k16 KK^T and QK^T (scaled by 2^10),
///   - Strict fla-#792 causal & tail-boundary masking,
///   - 2x2 Block-Schur 32x32 triangular inverse W = (I + A)^{-1},
///   - Decoupled per-8-column-warp FP32-unscaled K@S, Q@S, W@Y, P@D, K^T@Dd,
///   - Pure FP32 state propagation S_new = exp(gL) * S_0 + dS.
template <bool UseBF16 = false>
inline void flashqla_v2_chunk_scan_cpu(
    float* S_mat,
    const float* q_all, const float* k_all, const float* v_all,
    const float* gate_all, const float* beta_all,
    float* o_all, int T, int D = kFlashQlaV2HeadDim) noexcept {
    constexpr int CH = kFlashQlaV2Chunk;
    constexpr int kKQExp = 10;  // 2^10 = 1024 exact scale for unit-norm Q, K
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));

    std::vector<float> K_tile(static_cast<size_t>(CH) * D, 0.0f);
    std::vector<float> Q_tile(static_cast<size_t>(CH) * D, 0.0f);
    std::vector<float> KT_tile(static_cast<size_t>(D) * CH, 0.0f);
    std::vector<float> G_kk(CH * CH, 0.0f);
    std::vector<float> G_qk(CH * CH, 0.0f);
    std::vector<float> W_mat(CH * CH, 0.0f);
    std::vector<float> P_mat(CH * CH, 0.0f);

    for (int t0 = 0; t0 < T; t0 += CH) {
        const int n = std::min(CH, T - t0);

        // 1. Stage Q, K with strict fla-#792 tail zeroing + compensated pure-FP32 TwoSum Gamma_[c].
        std::fill(K_tile.begin(), K_tile.end(), 0.0f);
        std::fill(Q_tile.begin(), Q_tile.end(), 0.0f);
        std::fill(KT_tile.begin(), KT_tile.end(), 0.0f);
        float gam_hi[CH] = {}, gam_lo[CH] = {};
        float bet[CH] = {};
        float hi = 0.0f, lo = 0.0f;
        for (int t = 0; t < n; ++t) {
            float s = 0.0f, e = 0.0f;
            twosum_f32(hi, gate_all[t0 + t], s, e);
            lo += e;
            twosum_f32(s, lo, hi, lo);
            gam_hi[t] = hi;
            gam_lo[t] = lo;
            bet[t] = beta_all[t0 + t];
            for (int r = 0; r < D; ++r) {
                const float kv = k_all[(t0 + t) * D + r];
                const float qv = q_all[(t0 + t) * D + r];
                K_tile[t * D + r] = kv;
                Q_tile[t * D + r] = qv;
                KT_tile[r * CH + t] = kv;
            }
        }
        const float gL_hi = gam_hi[n - 1], gL_lo = gam_lo[n - 1];
        const float eL = std::exp(gL_hi + gL_lo);

        // 2. Tensor-Core KK^T and QK^T (64x128 @ 128x64 -> 64x64)
        split_mma_gemm_f32<UseBF16>(K_tile.data(), D, KT_tile.data(), CH, G_kk.data(), CH, CH, CH, D, kKQExp, kKQExp);
        split_mma_gemm_f32<UseBF16>(Q_tile.data(), D, KT_tile.data(), CH, G_qk.data(), CH, CH, CH, D, kKQExp, kKQExp);

        // 3. Strictly causal & tail-masked A and P (fla #792 guard) with 0-cancellation dd_sub_f32
        float A00[32][32] = {}, A11[32][32] = {}, A10[32][32] = {};
        std::fill(P_mat.begin(), P_mat.end(), 0.0f);
        for (int t = 0; t < CH; ++t) {
            for (int i = 0; i < CH; ++i) {
                if (t < n && i <= t) {
                    const float dec = std::exp(dd_sub_f32(gam_hi[t], gam_lo[t], gam_hi[i], gam_lo[i]));
                    P_mat[t * CH + i] = dec * G_qk[t * CH + i];
                    if (i < t) {
                        const float a_val = bet[t] * dec * G_kk[t * CH + i];
                        if (t < 32) A00[t][i] = a_val;
                        else if (i >= 32) A11[t - 32][i - 32] = a_val;
                        else A10[t - 32][i] = a_val;
                    }
                }
            }
        }

        // 4. Exact 2x2 Block-Schur FP32 inverse W = (I + A)^{-1}:
        //    W00 = (I + A00)^{-1}, W11 = (I + A11)^{-1}, W10 = -(W11 @ A10) @ W00.
        float W00[32][32] = {}, W11[32][32] = {}, M10[32][32] = {}, W10[32][32] = {};
        for (int i = 0; i < 32; ++i) {
            W00[i][i] = 1.0f;
            W11[i][i] = 1.0f;
            for (int t = i + 1; t < 32; ++t) {
                float s0 = 0.0f, s1 = 0.0f;
                for (int m = i; m < t; ++m) {
                    s0 = std::fma(-A00[t][m], W00[m][i], s0);
                    s1 = std::fma(-A11[t][m], W11[m][i], s1);
                }
                W00[t][i] = s0;
                W11[t][i] = s1;
            }
        }
        for (int r = 0; r < 32; ++r) {
            for (int c = 0; c < 32; ++c) {
                float acc = 0.0f;
                for (int m = 0; m <= r; ++m) acc = std::fma(W11[r][m], A10[m][c], acc);
                M10[r][c] = acc;
            }
        }
        for (int r = 0; r < 32; ++r) {
            for (int c = 0; c < 32; ++c) {
                float acc = 0.0f;
                for (int m = c; m < 32; ++m) acc = std::fma(M10[r][m], W00[m][c], acc);
                W10[r][c] = -acc;
            }
        }
        std::fill(W_mat.begin(), W_mat.end(), 0.0f);
        for (int t = 0; t < n; ++t) {
            for (int i = 0; i <= t; ++i) {
                if (t < 32) W_mat[t * CH + i] = W00[t][i];
                else if (i >= 32) W_mat[t * CH + i] = W11[t - 32][i - 32];
                else W_mat[t * CH + i] = W10[t - 32][i];
            }
        }

        // 5. Warp-specialized per-8-column consumer scan (16 consumer warps across D=128)
        for (int col0 = 0; col0 < D; col0 += 8) {
            float Sw[128 * 8];
            for (int r = 0; r < D; ++r)
                for (int c = 0; c < 8; ++c) Sw[r * 8 + c] = S_mat[r * D + col0 + c];

            float Xw[CH * 8] = {}, QSw[CH * 8] = {};
            split_mma_gemm_f32<UseBF16>(K_tile.data(), D, Sw, 8, Xw, 8, CH, 8, D, kKQExp, 999);
            split_mma_gemm_f32<UseBF16>(Q_tile.data(), D, Sw, 8, QSw, 8, CH, 8, D, kKQExp, 999);

            float Yw[CH * 8] = {};
            for (int t = 0; t < n; ++t) {
                const float et = std::exp(gam_hi[t] + gam_lo[t]);
                const float bt = bet[t];
                for (int c = 0; c < 8; ++c) {
                    const float vt = v_all[(t0 + t) * D + col0 + c];
                    Yw[t * 8 + c] = bt * std::fma(-et, Xw[t * 8 + c], vt);
                }
            }

            // D = W @ Y (lower-triangular block skip)
            float Dw[CH * 8] = {};
            split_mma_gemm_f32<UseBF16>(W_mat.data(), CH, Yw, 8, Dw, 8, CH, 8, CH, 999, 999, true);

            // PD = P @ D (lower-triangular block skip), O = (exp(Gamma) * QS + PD) / sqrt(D)
            float PDw[CH * 8] = {};
            split_mma_gemm_f32<UseBF16>(P_mat.data(), CH, Dw, 8, PDw, 8, CH, 8, CH, 999, 999, true);
            for (int t = 0; t < n; ++t) {
                const float et = std::exp(gam_hi[t] + gam_lo[t]);
                for (int c = 0; c < 8; ++c) {
                    o_all[(t0 + t) * D + col0 + c] = std::fma(et, QSw[t * 8 + c], PDw[t * 8 + c]) * inv_sqrt_d;
                }
            }

            // Dd[i] = exp(gL - Gamma[i]) * D[i] (0-cancellation dd_sub_f32, strictly zero for i >= n)
            float Ddw[CH * 8] = {};
            for (int i = 0; i < n; ++i) {
                const float fd = std::exp(dd_sub_f32(gL_hi, gL_lo, gam_hi[i], gam_lo[i]));
                for (int c = 0; c < 8; ++c) Ddw[i * 8 + c] = fd * Dw[i * 8 + c];
            }

            // dS = K^T @ Dd, decoupled pure FP32 S_new = eL * S_0 + dS
            float dSw[128 * 8] = {};
            split_mma_gemm_f32<UseBF16>(KT_tile.data(), CH, Ddw, 8, dSw, 8, D, 8, CH, kKQExp, 999);
            for (int r = 0; r < D; ++r) {
                for (int c = 0; c < 8; ++c) {
                    S_mat[r * D + col0 + c] = std::fma(eL, Sw[r * 8 + c], dSw[r * 8 + c]);
                }
            }
        }
    }
}

}  // namespace gdn_flashqla_v2_ref

}  // namespace strata::agx
