#pragma once
// include/strata/agx/gdn_decode_prep_fused.hpp - Fused GDN Decode Prep Kernel
// (Conv1d(4) + SiLU + Max-Scaled Overflow-Safe Q/K L2-Norm + BF16 Alpha/Beta GEMV + Softplus/A_log + Sigmoid(beta)).
//
// Opt-in via STRATA_GDN_DEC_FUSE_PREP=1 (default=0). Keeps upstream v0.2.42 baseline byte-identical when off.
//
// Core architectural guarantees:
//   1. ONE CUDA-Graph-capturable kernel launch per GDN layer (zero host syncs, zero allocations, 16 KiB static SMEM,
//      0 stack/local spills on sm_86 & sm_89) covering both single-slot speculative windows (T=1..32, arbitrary t_begin)
//      and batched multi-slot verify_groups (B=1..24+, mixed ragged ntok[g] summing to <= kVerifyMaxT).
//   2. Eliminates redundant conv_w reads (1x per channel vs Tx) and redundant qkv reads (1x per token via register
//      shift pipeline vs 4x) plus eliminates the separate gdn_ab_multi launch across all 30/40 GDN layers.
//   3. Strict deferred-commit & speculative rollback safety:
//        - commit == false: conv_hist is STRICTLY read-only (0 writes); qkv_L_ is left intact so commit/deferred_commit/
//          ReplaySSM commits advance conv_hist strictly by *n_keep accepted tokens (0 writes on full reject/abort).
//        - commit == true (self_commit T==1 or keep_rows 1-row/slot): race-free in-register shift commit after streaming
//          the slot's full window (requires t_begin == 0 and disjoint per-group conv_hist pointers).
//   4. Overflow-safe max-scaled FP32 Q/K L2-norm: 0-ULP identical to standard rsqrtf(ss + eps) for |y| <= 1e10,
//      and finite + accurate up to FLT_MAX (3.4e38) via normal / power-of-2 downscaling (V heads stay un-normalized).

#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::core {
struct SessionState;
}  // namespace strata::core

namespace strata::agx {

inline constexpr int kGdnDecPrepHeadDim = 128;
inline constexpr int kGdnDecPrepConvTaps = 4;
inline constexpr int kGdnDecPrepHistTaps = 3;

namespace cuda {

/// Single-slot fused GDN decode prep launch (T=1..32+, arbitrary t_begin >= 0, optional self-commit when t_begin==0).
///   - Reads [history(3) | qkv[0..t_begin+n_tok-1]] -> 4-tap conv -> SiLU -> max-scaled Q/K L2-norm -> hbuf[t_begin..t_begin+n_tok-1].
///   - Reads x[0..n_tok-1, N] (already offset by t_begin) + BF16 (w_alpha, w_beta) -> gate[0..n_tok-1, h_v], beta[0..n_tok-1, h_v].
///   - Writes history ONLY when commit == true (strictly read-only when commit == false).
bool gdn_decode_prep_fused_single(
    float* history, const float* qkv, const float* conv_w, float* hbuf,
    int channels, int qk_heads, float eps, int n_tok, int t_begin, bool commit,
    const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
    const float* dt, const float* ssm_a, float* gate, float* beta,
    int n_embd, int h_v, void* stream) noexcept;

/// Batched multi-slot fused GDN decode prep launch (verify_groups: B=1..kGdnGroupsMax, mixed ntok[g]).
///   - Each group g reads its own groups.conv[g] and qkv + groups.first[g]*channels -> writes hbuf + groups.first[g]*channels.
///   - Reads x[0..n_tok-1, N] (contiguous rows matching sum(groups.ntok[g]) == n_tok) -> gate/beta[0..n_tok-1, h_v].
///   - Writes groups.conv[g] ONLY when commit == true (strictly read-only when commit == false).
bool gdn_decode_prep_fused_groups(
    const strata::kernels::GdnConvGroups& groups, const float* qkv, const float* conv_w, float* hbuf,
    int channels, int qk_heads, float eps, bool commit,
    const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
    const float* dt, const float* ssm_a, float* gate, float* beta,
    int n_embd, int h_v, int n_tok, void* stream) noexcept;

}  // namespace cuda

/// Thin Verifier sidecar hook called from verify.cpp (opt-in STRATA_GDN_DEC_FUSE_PREP=1, default 0).
/// Returns true if handled in ONE fused kernel launch (caller skips separate conv + ab launches),
/// false to fall through to upstream without any side effects.
bool verifier_try_gdn_decode_prep_fused_agx(
    bool batch_rec, const std::vector<strata::core::SessionState*>& slots, const int* brow,
    float* single_conv, int64_t gdn_ordinal, uint64_t gdn_floats, uint64_t conv_off,
    const float* qkv, const float* conv_w, float* hbuf,
    int channels, int h_k, int h_v, int n_embd, float eps,
    int tb, int te, bool self_commit, bool keep_rows,
    const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
    const float* dt, const float* ssm_a, float* gate_out, float* beta_out,
    void* stream) noexcept;

// =================================================================================================
// Header-Only Offline CPU Reference Models (Exact FP64 Oracle & Exact FP32 Kernel Mirror)
// Enables deterministic offline CPU parity, odd-T, batched-group, overflow, and rollback verification.
// =================================================================================================

namespace gdn_decode_prep_ref {

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t bias = 0x7fffu + lsb;
    return static_cast<uint16_t>((u + bias) >> 16);
}

struct CpuConvGroup {
    float* conv = nullptr;  // [C * 3]
    int first = 0;
    int ntok = 0;
};

/// Exact FP64 single-slot reference oracle for Conv1d(4) + SiLU + Q/K L2-norm + BF16 Alpha/Beta + Softplus/Sigmoid.
inline void prep_single_fp64_oracle(
    double* hist_inout, const float* qkv, const float* conv_w, double* hbuf_out,
    int C, int qk_heads, double eps, int n_tok, int t_begin, bool commit,
    const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
    const float* dt, const float* ssm_a, double* gate_out, double* beta_out,
    int n_embd, int h_v) noexcept {
    constexpr int S = kGdnDecPrepHeadDim;
    const int n_heads = C / S;
    std::vector<double> hist_orig(hist_inout, hist_inout + static_cast<size_t>(C) * 3);

    for (int lt = 0; lt < n_tok; ++lt) {
        const int t = t_begin + lt;
        for (int head = 0; head < n_heads; ++head) {
            double y_head[S];
            double lmax = 0.0;
            for (int lane = 0; lane < S; ++lane) {
                const int c = head * S + lane;
                double win[4];
                for (int j = 0; j < 3; ++j) {
                    const int src = t + j;
                    win[j] = (src < 3)
                                 ? hist_orig[static_cast<size_t>(c) * 3 + src]
                                 : static_cast<double>(qkv[static_cast<size_t>(src - 3) * C + c]);
                }
                win[3] = static_cast<double>(qkv[static_cast<size_t>(t) * C + c]);
                const double sum = win[0] * static_cast<double>(conv_w[static_cast<size_t>(c) * 4 + 0]) +
                                   win[1] * static_cast<double>(conv_w[static_cast<size_t>(c) * 4 + 1]) +
                                   win[2] * static_cast<double>(conv_w[static_cast<size_t>(c) * 4 + 2]) +
                                   win[3] * static_cast<double>(conv_w[static_cast<size_t>(c) * 4 + 3]);
                const double sig = 1.0 / (1.0 + std::exp(-sum));
                const double y = sum * sig;
                y_head[lane] = y;
                lmax = std::max(lmax, std::fabs(y));
            }
            if (head < qk_heads) {
                if (lmax > 1e100) {
                    const double inv_m = 1.0 / lmax;
                    double ss = 0.0;
                    for (int lane = 0; lane < S; ++lane) {
                        const double u = y_head[lane] * inv_m;
                        ss += u * u;
                    }
                    const double rn = 1.0 / std::sqrt(ss + eps * inv_m * inv_m);
                    for (int lane = 0; lane < S; ++lane) y_head[lane] = (y_head[lane] * inv_m) * rn;
                } else {
                    double ss = 0.0;
                    for (int lane = 0; lane < S; ++lane) ss += y_head[lane] * y_head[lane];
                    const double rn = 1.0 / std::sqrt(ss + eps);
                    for (int lane = 0; lane < S; ++lane) y_head[lane] *= rn;
                }
            }
            for (int lane = 0; lane < S; ++lane) {
                hbuf_out[static_cast<size_t>(t) * C + head * S + lane] = y_head[lane];
            }
        }
        // Alpha/beta projections + softplus/A_log + sigmoid(beta)
        for (int r = 0; r < h_v; ++r) {
            double da = 0.0, db = 0.0;
            const uint16_t* wa_r = w_alpha + static_cast<size_t>(r) * n_embd;
            const uint16_t* wb_r = w_beta + static_cast<size_t>(r) * n_embd;
            const float* xt = x + static_cast<size_t>(lt) * n_embd;
            for (int k = 0; k < n_embd; ++k) {
                const double xk = static_cast<double>(xt[k]);
                da += static_cast<double>(bf16_to_f32(wa_r[k])) * xk;
                db += static_cast<double>(bf16_to_f32(wb_r[k])) * xk;
            }
            const double v = da + static_cast<double>(dt[r]);
            const double sp = (v > 20.0) ? v : std::log1p(std::exp(v));
            gate_out[static_cast<size_t>(lt) * h_v + r] = sp * static_cast<double>(ssm_a[r]);
            beta_out[static_cast<size_t>(lt) * h_v + r] = 1.0 / (1.0 + std::exp(-db));
        }
    }

    if (commit && t_begin == 0) {
        for (int c = 0; c < C; ++c) {
            double seq[3];
            for (int j = 0; j < 3; ++j) {
                const int src = n_tok + j;
                seq[j] = (src < 3)
                             ? hist_orig[static_cast<size_t>(c) * 3 + src]
                             : static_cast<double>(qkv[static_cast<size_t>(src - 3) * C + c]);
            }
            hist_inout[static_cast<size_t>(c) * 3 + 0] = seq[0];
            hist_inout[static_cast<size_t>(c) * 3 + 1] = seq[1];
            hist_inout[static_cast<size_t>(c) * 3 + 2] = seq[2];
        }
    }
}

/// Exact FP32 CPU mirror of our GPU `gdn_decode_prep_fused_kernel` (conv shift register, SiLU,
/// overflow-safe max-scaled L2-norm, and 32-lane warp-butterfly BF16 alpha/beta GEMV).
inline void prep_conv_head_fp32_cpu(
    float* hist, const float* qkv, const float* conv_w, float* hbuf,
    int C, int qk_heads, float eps, int n_tok, int t_begin, bool commit) noexcept {
    constexpr int S = kGdnDecPrepHeadDim;
    constexpr float kPow2Down = 8.271806125530277e-25f;  // 2^-80 exact IEEE-754 power of 2
    const int n_heads = C / S;

    for (int head = 0; head < n_heads; ++head) {
        float p0[S], p1[S], p2[S];
        float w0[S], w1[S], w2[S], w3[S];
        for (int lane = 0; lane < S; ++lane) {
            const int c = head * S + lane;
            w0[lane] = conv_w[static_cast<size_t>(c) * 4 + 0];
            w1[lane] = conv_w[static_cast<size_t>(c) * 4 + 1];
            w2[lane] = conv_w[static_cast<size_t>(c) * 4 + 2];
            w3[lane] = conv_w[static_cast<size_t>(c) * 4 + 3];
            const int s0 = t_begin + 0;
            const int s1 = t_begin + 1;
            const int s2 = t_begin + 2;
            p0[lane] = (s0 < 3) ? hist[static_cast<size_t>(c) * 3 + s0] : qkv[static_cast<size_t>(s0 - 3) * C + c];
            p1[lane] = (s1 < 3) ? hist[static_cast<size_t>(c) * 3 + s1] : qkv[static_cast<size_t>(s1 - 3) * C + c];
            p2[lane] = (s2 < 3) ? hist[static_cast<size_t>(c) * 3 + s2] : qkv[static_cast<size_t>(s2 - 3) * C + c];
        }

        for (int lt = 0; lt < n_tok; ++lt) {
            const int t = t_begin + lt;
            float y[S];
            float wmax[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float wsq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int lane = 0; lane < S; ++lane) {
                const int c = head * S + lane;
                const float xval = qkv[static_cast<size_t>(t) * C + c];
                const float sum = std::fma(xval, w3[lane],
                                  std::fma(p2[lane], w2[lane],
                                  std::fma(p1[lane], w1[lane], p0[lane] * w0[lane])));
                const float yi = sum / (1.0f + std::exp(-sum));
                y[lane] = yi;
                p0[lane] = p1[lane];
                p1[lane] = p2[lane];
                p2[lane] = xval;
                const int w = lane >> 5;
                wmax[w] = std::fmax(wmax[w], std::fabs(yi));
                wsq[w] += yi * yi;
            }
            if (head < qk_heads) {
                const float lmax = std::fmax(std::fmax(wmax[0], wmax[1]), std::fmax(wmax[2], wmax[3]));
                if (lmax > 1e10f) {
                    const float inv_m = (lmax > 1e30f) ? kPow2Down : (1.0f / lmax);
                    float wsq2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float u[S];
                    for (int lane = 0; lane < S; ++lane) {
                        u[lane] = y[lane] * inv_m;
                        wsq2[lane >> 5] += u[lane] * u[lane];
                    }
                    const float ss_s = wsq2[0] + wsq2[1] + wsq2[2] + wsq2[3];
                    const float eps_s = (lmax > 1e30f) ? 0.0f : ((eps * inv_m) * inv_m);
                    const float rn = 1.0f / std::sqrt(ss_s + eps_s);
                    for (int lane = 0; lane < S; ++lane) y[lane] = u[lane] * rn;
                } else {
                    const float ss = wsq[0] + wsq[1] + wsq[2] + wsq[3];
                    const float rn = 1.0f / std::sqrt(ss + eps);
                    for (int lane = 0; lane < S; ++lane) y[lane] *= rn;
                }
            }
            for (int lane = 0; lane < S; ++lane) {
                const int c = head * S + lane;
                hbuf[static_cast<size_t>(t) * C + c] = y[lane];
            }
        }

        if (commit && t_begin == 0) {
            for (int lane = 0; lane < S; ++lane) {
                const int c = head * S + lane;
                hist[static_cast<size_t>(c) * 3 + 0] = p0[lane];
                hist[static_cast<size_t>(c) * 3 + 1] = p1[lane];
                hist[static_cast<size_t>(c) * 3 + 2] = p2[lane];
            }
        }
    }
}

inline void prep_ab_fp32_cpu(
    const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
    const float* dt, const float* ssm_a, float* gate, float* beta,
    int n_embd, int h_v, int n_tok) noexcept {
    const int n8 = n_embd / 8;
    for (int row = 0; row < 2 * h_v; ++row) {
        const bool is_beta = (row >= h_v);
        const int r = is_beta ? (row - h_v) : row;
        const uint16_t* wr = (is_beta ? w_beta : w_alpha) + static_cast<size_t>(r) * n_embd;
        for (int t = 0; t < n_tok; ++t) {
            const float* xt = x + static_cast<size_t>(t) * n_embd;
            // Exact 32-lane strided accumulation + butterfly reduction mirror of GPU kernel.
            float lane_acc[32] = {};
            for (int lane = 0; lane < 32; ++lane) {
                float a = 0.0f;
                for (int j = lane; j < n8; j += 32) {
                    const int k0 = j * 8;
                    for (int m = 0; m < 8; ++m) {
                        a = std::fma(bf16_to_f32(wr[k0 + m]), xt[k0 + m], a);
                    }
                }
                lane_acc[lane] = a;
            }
            for (int o = 16; o > 0; o >>= 1) {
                for (int l = 0; l < o; ++l) lane_acc[l] += lane_acc[l + o];
            }
            const float dot = lane_acc[0];
            if (is_beta) {
                beta[static_cast<size_t>(t) * h_v + r] = 1.0f / (1.0f + std::exp(-dot));
            } else {
                const float v = dot + dt[r];
                const float sp = (v > 20.0f) ? v : std::log1p(std::exp(v));
                gate[static_cast<size_t>(t) * h_v + r] = sp * ssm_a[r];
            }
        }
    }
}

inline void prep_single_fp32_cpu(
    float* hist, const float* qkv, const float* conv_w, float* hbuf,
    int C, int qk_heads, float eps, int n_tok, int t_begin, bool commit,
    const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
    const float* dt, const float* ssm_a, float* gate, float* beta,
    int n_embd, int h_v) noexcept {
    prep_conv_head_fp32_cpu(hist, qkv, conv_w, hbuf, C, qk_heads, eps, n_tok, t_begin, commit);
    prep_ab_fp32_cpu(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
}

inline void prep_groups_fp32_cpu(
    const std::vector<CpuConvGroup>& groups, const float* qkv, const float* conv_w, float* hbuf,
    int C, int qk_heads, float eps, bool commit,
    const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
    const float* dt, const float* ssm_a, float* gate, float* beta,
    int n_embd, int h_v, int n_tok) noexcept {
    for (const auto& g : groups) {
        const size_t off = static_cast<size_t>(g.first) * static_cast<size_t>(C);
        prep_conv_head_fp32_cpu(g.conv, qkv + off, conv_w, hbuf + off, C, qk_heads, eps, g.ntok, 0, commit);
    }
    prep_ab_fp32_cpu(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
}

/// Exact CPU mirror of `gdn_conv_commit` (updates conv_hist strictly by `n_keep` committed tokens; 0 = untouched).
inline void conv_commit_fp32_cpu(float* hist, const float* qkv, int C, int n_keep) noexcept {
    if (n_keep <= 0) return;
    for (int c = 0; c < C; ++c) {
        float seq[3];
        for (int j = 0; j < 3; ++j) {
            const int src = n_keep + j;
            seq[j] = (src < 3) ? hist[static_cast<size_t>(c) * 3 + src]
                               : qkv[static_cast<size_t>(src - 3) * C + c];
        }
        hist[static_cast<size_t>(c) * 3 + 0] = seq[0];
        hist[static_cast<size_t>(c) * 3 + 1] = seq[1];
        hist[static_cast<size_t>(c) * 3 + 2] = seq[2];
    }
}

inline void conv_commit_fp64_cpu(double* hist, const float* qkv, int C, int n_keep) noexcept {
    if (n_keep <= 0) return;
    for (int c = 0; c < C; ++c) {
        double seq[3];
        for (int j = 0; j < 3; ++j) {
            const int src = n_keep + j;
            seq[j] = (src < 3) ? hist[static_cast<size_t>(c) * 3 + src]
                               : static_cast<double>(qkv[static_cast<size_t>(src - 3) * C + c]);
        }
        hist[static_cast<size_t>(c) * 3 + 0] = seq[0];
        hist[static_cast<size_t>(c) * 3 + 1] = seq[1];
        hist[static_cast<size_t>(c) * 3 + 2] = seq[2];
    }
}

}  // namespace gdn_decode_prep_ref

}  // namespace strata::agx
