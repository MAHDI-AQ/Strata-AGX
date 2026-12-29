#pragma once
// include/strata/agx/gdn_flashqla.hpp - FlashQLA Long-Context Stable Chunkwise GDN Prefill & Fused Epilogue.
//
// Inspired by FlashQLA (arXiv:2611.32039v1) and hardened against flash-linear-attention (#792 / PR #794)
// multimodal off-diagonal/unpadded-tail numerical corruption. Opt-in via STRATA_GDN_FLASHQLA=1 (default=0).
//
// Core architectural guarantees:
//   1. Fused Sidecar Prep Epilogue (1 kernel launch per GDN layer, eliminating 90+ elementwise launches/chunk
//      across 30 GDN layers):
//        conv4 + SiLU + overflow-safe max-scaled Q/K L2-norm + race-free conv_hist update
//        + softplus(alpha + dt) * ssm_a + chunk-local FP32 Gamma_[c] cumsum + sigmoid(beta).
//   2. Decoupled FP32 Cumulative Gate Decay:
//        Cumulative log-decay Gamma_[c](t) = sum_{m=0}^t gate_{c*32+m} stays strictly chunk-local in FP32
//        and is factored into FP32 accumulators outside any low-precision scaling (eliminating 2^(ed-es) /
//        exp(gL)*2^(ed+8) cross-exponent overflow/underflow at 131K-262K contexts).
//   3. Strict Causal & Tail Boundary Masking (fla #792 guard):
//        Every intra-chunk Gram matrix A[t,i] (i < t && t < n && i < n) and P[t,i] (i <= t && t < n && i < n)
//        and triangular inverse W = (I + A)^{-1} strictly masks unpadded tail rows, preventing NaN/"!!!!!"
//        drift on arbitrary multimodal / variable-length sequences.
//   4. Optional GDN BF16OUT (`STRATA_PF_GDN_BF16OUT=1`, gated to T >= 256 with NaN-preserving [-65504, 65504]
//      FP16 clamp when emitting FP16, preserving pad columns [HV*S, ld16) untouched).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::agx {

inline constexpr int kFlashQlaChunk = 32;
inline constexpr int kFlashQlaHeadDim = 128;

namespace cuda {

/// Single-launch fused prep epilogue:
///   - 4-tap causal conv + SiLU on all C channels (Q, K, V) + race-free history update,
///   - Overflow-safe max-scaled FP32 L2-norm on Q and K heads (0-ULP on normal inputs, finite up to FLT_MAX),
///   - gate = softplus(alpha + dt) * ssm_a, beta = sigmoid(beta_raw),
///   - Chunk-local FP32 inclusive cumsum gamma_cum[t, vh] reset every kFlashQlaChunk=32 tokens.
bool gdn_flashqla_fused_prep_epilogue(
    float* history, const float* qkv, const float* conv_w, float* hbuf,
    const float* ab, const float* dt, const float* ssm_a,
    float* gate, float* beta, float* gamma_cum,
    int64_t T, int hk, int hv, int head_dim, float l2eps, void* stream) noexcept;

/// Numerically-hardened FlashQLA chunkwise scan + output RMSNorm -> FP16 or BF16 y16.
/// Factors chunk-local Gamma_[c] strictly into FP32 accumulators with exact FP32 W = (I + A)^{-1}
/// and strict fla-#792 off-diagonal/tail masking.
bool gdn_flashqla_chunk_scan_and_norm(
    float* state, const float* hbuf, const float* beta, const float* gamma_cum,
    const float* z, const float* norm_gamma, float eps,
    float* y_f32, uint16_t* y16, int64_t T, int hk, int hv, int head_dim,
    int64_t ld16, bool out_bf16, void* stream) noexcept;

}  // namespace cuda

/// High-level hook called from prefill.cpp (opt-in STRATA_GDN_FLASHQLA=1, default=0).
/// Runs fused prep epilogue + FlashQLA decoupled FP32 chunkwise scan + output norm (FP16 or BF16OUT).
/// Returns true if handled (caller skips gdn_gates + gdn_conv + gdn_recurrence), false to fall back cleanly.
bool prefill_try_gdn_flashqla_agx(
    float* history, const float* qkv, const float* conv_w, float* hbuf,
    const float* ab, const float* dt, const float* ssm_a,
    float* gate, float* beta, float* state,
    const float* z, const float* norm_gamma, float eps,
    float* y_f32, uint16_t* y16, int64_t T, int64_t ld16,
    bool* out_bf16_used, void* stream) noexcept;

// =================================================================================================
// Header-Only CPU Reference Implementation for Offline Parity, 262K Decay Stress & fla #792 Canaries
// =================================================================================================

namespace gdn_flashqla_ref {

inline float clamp_fp16_nan_preserving(float v) noexcept {
    if (std::isnan(v)) return v;
    if (v > 65504.0f) return 65504.0f;
    if (v < -65504.0f) return -65504.0f;
    return v;
}

/// Overflow-safe FP32 L2-norm matching our fused epilogue kernel (0-ULP on |x| <= 1e10, finite up to FLT_MAX).
inline void l2_norm_overflow_safe_f32(float* vec, int S, float eps) noexcept {
    float max_abs = 0.0f;
    for (int i = 0; i < S; ++i) max_abs = std::max(max_abs, std::fabs(vec[i]));
    if (max_abs > 1e10f) {
        const float inv_m = 1.0f / max_abs;
        float sq = 0.0f;
        for (int i = 0; i < S; ++i) {
            const float u = vec[i] * inv_m;
            sq = std::fma(u, u, sq);
        }
        const float scale = inv_m / std::sqrt(sq + eps * inv_m * inv_m);
        for (int i = 0; i < S; ++i) vec[i] *= scale;
    } else {
        float sq = 0.0f;
        for (int i = 0; i < S; ++i) sq = std::fma(vec[i], vec[i], sq);
        const float rn = 1.0f / std::sqrt(sq + eps);
        for (int i = 0; i < S; ++i) vec[i] *= rn;
    }
}

/// Exact CPU mirror of our FlashQLA decoupled FP32 chunkwise recurrence (1 value head, arbitrary T).
inline void flashqla_chunk_scan_fp32_cpu(
    float* S_mat,
    const float* q_all, const float* k_all, const float* v_all,
    const float* gate_all, const float* beta_all,
    float* o_all, int T, int S = kFlashQlaHeadDim) noexcept {
    constexpr int CH = kFlashQlaChunk;
    const float inv_sqrt_s = 1.0f / std::sqrt(static_cast<float>(S));

    for (int t0 = 0; t0 < T; t0 += CH) {
        const int n = std::min(CH, T - t0);
        // 1. Chunk-local FP32 cumulative gate decay Gamma_[c](i) (resets to 0 every chunk!)
        float gam[CH] = {};
        float acc = 0.0f;
        for (int i = 0; i < n; ++i) {
            acc += gate_all[t0 + i];
            gam[i] = acc;
        }

        // 2. Masked intra-chunk Gram + strict tail/causal mask (fla #792 guard)
        float A[CH][CH] = {};
        float W[CH][CH] = {};
        float P[CH][CH] = {};
        for (int t = 0; t < n; ++t) {
            const float* qt = q_all + (t0 + t) * S;
            const float* kt = k_all + (t0 + t) * S;
            const float bt = beta_all[t0 + t];
            for (int i = 0; i <= t; ++i) {
                const float* ki = k_all + (t0 + i) * S;
                float qk = 0.0f;
                for (int r = 0; r < S; ++r) qk = std::fma(qt[r], ki[r], qk);
                const float dec = std::exp(gam[t] - gam[i]);  // gam[t] - gam[i] <= 0 always
                P[t][i] = dec * qk;
                if (i < t) {
                    float kk = 0.0f;
                    for (int r = 0; r < S; ++r) kk = std::fma(kt[r], ki[r], kk);
                    A[t][i] = bt * dec * kk;
                }
            }
        }
        // 3. Exact FP32 triangular inverse W = (I + A)^{-1}
        for (int i = 0; i < n; ++i) {
            W[i][i] = 1.0f;
            for (int t = i + 1; t < n; ++t) {
                float s = 0.0f;
                for (int m = i; m < t; ++m) s = std::fma(-A[t][m], W[m][i], s);
                W[t][i] = s;
            }
        }

        // 4. Decoupled FP32 inter + intra chunk recurrence (zero cross-exponent scaling!)
        std::vector<float> Y(static_cast<size_t>(n * S), 0.0f);
        std::vector<float> D(static_cast<size_t>(n * S), 0.0f);
        std::vector<float> QS(static_cast<size_t>(n * S), 0.0f);
        for (int t = 0; t < n; ++t) {
            const float* kt = k_all + (t0 + t) * S;
            const float* qt = q_all + (t0 + t) * S;
            const float* vt = v_all + (t0 + t) * S;
            const float et = std::exp(gam[t]);
            const float bt = beta_all[t0 + t];
            for (int col = 0; col < S; ++col) {
                float x = 0.0f, qs = 0.0f;
                for (int r = 0; r < S; ++r) {
                    const float sr = S_mat[r * S + col];
                    x = std::fma(sr, kt[r], x);
                    qs = std::fma(sr, qt[r], qs);
                }
                Y[t * S + col] = bt * std::fma(-et, x, vt[col]);
                QS[t * S + col] = et * qs;
            }
        }
        for (int t = 0; t < n; ++t) {
            for (int col = 0; col < S; ++col) {
                float d = Y[t * S + col];
                for (int i = 0; i < t; ++i) d = std::fma(W[t][i], Y[i * S + col], d);
                D[t * S + col] = d;
            }
        }
        for (int t = 0; t < n; ++t) {
            float* ot = o_all + (t0 + t) * S;
            for (int col = 0; col < S; ++col) {
                float o = QS[t * S + col];
                for (int i = 0; i <= t; ++i) o = std::fma(P[t][i], D[i * S + col], o);
                ot[col] = o * inv_sqrt_s;
            }
        }
        // 5. Decoupled FP32 state update using exact tail-chunk end decay gam[n - 1]
        const float gL = gam[n - 1];
        const float eL = std::exp(gL);
        float f_dec[CH] = {};
        for (int i = 0; i < n; ++i) f_dec[i] = std::exp(gL - gam[i]);
        for (int r = 0; r < S; ++r) {
            for (int col = 0; col < S; ++col) {
                float s_new = eL * S_mat[r * S + col];
                for (int i = 0; i < n; ++i) {
                    s_new = std::fma(f_dec[i] * k_all[(t0 + i) * S + r], D[i * S + col], s_new);
                }
                S_mat[r * S + col] = s_new;
            }
        }
    }
}

}  // namespace gdn_flashqla_ref

}  // namespace strata::agx
