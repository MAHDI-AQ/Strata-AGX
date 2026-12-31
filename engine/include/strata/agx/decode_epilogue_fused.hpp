#pragma once
// include/strata/agx/decode_epilogue_fused.hpp - Fused Decode Epilogue & Pre-Normalized FP32-xn HC Sidecar.
//
// Opt-in via `STRATA_DEC_FUSE_EPILOGUE_Q8=1` (default 0 = upstream v0.2.42 byte-identical).
// Targets Qwen4 (`q4_lite`: N=2048, HC=4, D=8192, LR=256, K=8, 40 layers, WT=16/32, T=1..32):
//   1. Single warp-cooperative kernel fusing:
//        (a) Routed Top-8 MoE reduction (all-resident `parts` OR partial-residency `parts`+`hits`)
//        (b) Shared-expert (`ffn_*_shexp`) accumulation (ungated OR fused `sigmoid(sh_g)` gated)
//        (c) Hyper-Connections (`hc_*`) residual update `R' = R + bo * 2*sigmoid(inj2/4)` (zero `bo` DRAM)
//        (d) Next-layer per-stream RMSNorm `rs = rsqrtf(fmaf(tot, 1/2048, eps))`, `xn = (R' * w_norm) * rs`
//            stored directly in exact FP32 to upstream `xn_` (preserves outlier channels with 0 quantization loss;
//            optional diagnostic Q8_1 `36B`/`nat80` paths run only if callers pass non-null pointers).
//   2. Pre-normalized FP32-`xn` K-Split HC Down+Inject+SiLU (`lo` + `inject_out`, double-buffered `cp.async.cg`,
//      SM-saturating K-split at low T, single-launch fused SiLU at KS=1) + double-buffered 2-slot `cp.async.cg`
//      INT8 TC Up+Mix (exact FP32 `lo` scale `sx_d`, IEEE `1/d` + `__float2int_rn`) -> `mixed` + direct warp
//      `Q8_1` (`xq_` / `nat_xq_`, zero `lo_q8` DRAM, zero separate `native_quantize_q8_1` launch).
//
// Strictly CUDA-Graph-capturable (zero host syncs/allocs inside capture) and 0 B ptxas reg-spills on sm_86 & sm_89.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::agx {

inline constexpr int kDecodeEpilogueMinT = 9;   // Strictly gated to n >= 9 (T <= 8 uses upstream 5-launch launch_q8_t<T>).
inline constexpr int kDecodeEpilogueMaxT = 32;  // Covers both WT=16 and WT=32 (T in [9, 32]).
inline constexpr int kDecodeEpilogueN    = 2048;
inline constexpr int kDecodeEpilogueHC   = 4;
inline constexpr int kDecodeEpilogueD    = kDecodeEpilogueN * kDecodeEpilogueHC;  // 8192
inline constexpr int kDecodeEpilogueLR   = 256;
inline constexpr int kDecodeEpilogueK    = 8;
inline constexpr int kDecodeEpilogueLayers = 40;
inline constexpr int kDecodeEpilogueMaxKS  = 8;
inline constexpr int kDecodeEpilogueQ8Nkc  = 8;  // Q8_NKC = D / 1024 = 8 (Q8_CPS = 2 chunks/stream)
inline constexpr int kDecodeEpilogueDownPartStride = kDecodeEpilogueLR + kDecodeEpilogueHC;  // 260
inline constexpr size_t kDecodeEpilogueDownPartBytes =
    static_cast<size_t>(kDecodeEpilogueMaxT) *
    static_cast<size_t>(kDecodeEpilogueMaxKS) *
    static_cast<size_t>(kDecodeEpilogueDownPartStride) * sizeof(float);  // 266,240 B (260 KiB)
inline constexpr size_t kDecodeEpilogueSsgBytes =
    static_cast<size_t>(kDecodeEpilogueMaxT) * static_cast<size_t>(kDecodeEpilogueQ8Nkc) * sizeof(float);  // 1,024 B
inline constexpr size_t kDecodeEpilogueMidLodBytes =
    static_cast<size_t>(kDecodeEpilogueMaxT) * static_cast<size_t>(kDecodeEpilogueLR / 32) * sizeof(float);  // 1,024 B
inline constexpr size_t kDecodeEpilogueMidLoqBytes =
    static_cast<size_t>(kDecodeEpilogueMaxT) * static_cast<size_t>(kDecodeEpilogueLR);  // 8,192 B
inline constexpr size_t kDecodeEpilogueQ8CntBytes =
    static_cast<size_t>(kDecodeEpilogueN / 32) * sizeof(unsigned);  // 256 B (64 self-resetting Q8_1 group counters)
inline constexpr size_t kDecodeEpilogueWorkspaceBytes =
    kDecodeEpilogueDownPartBytes + kDecodeEpilogueSsgBytes + kDecodeEpilogueMidLodBytes +
    kDecodeEpilogueMidLoqBytes + kDecodeEpilogueQ8CntBytes;  // 276,736 B (~270.25 KiB)

// Canonical 36-byte decode Q8_1 block (matches native_mmvq.cu / fused_gr.cu / iq_kernels.cu):
//   { uint16_t d_f16; uint16_t s_f16; int8_t qs[32]; }
struct alignas(4) DecodeQ81Block36 {
    uint16_t d_f16;
    uint16_t s_f16;
    int8_t   qs[32];
};
static_assert(sizeof(DecodeQ81Block36) == 36 && alignof(DecodeQ81Block36) == 4,
              "DecodeQ81Block36 must match 36-byte GGML/Strata block_q8_1");

// Canonical 80-byte 64-element Q8_1 block (`nat80`, matches moe_prefill_i8_2cta_agx.cu):
//   { int8_t qs0[32]; int8_t qs1[32]; float d0; float d1; float sum_q0; float sum_q1; }
struct alignas(16) DecodeQ81BlockNat80 {
    int8_t qs0[32];
    int8_t qs1[32];
    float  d0;
    float  d1;
    float  sum_q0;
    float  sum_q1;
};
static_assert(sizeof(DecodeQ81BlockNat80) == 80 && alignof(DecodeQ81BlockNat80) == 16,
              "DecodeQ81BlockNat80 must match 80-byte nat80 activation block");

namespace cuda {

/// Arguments for Kernel 1: Fused Top-8 Routed + Shared Expert + HC Residual Update + Next-Layer FP32 RMSNorm.
struct DecodeEpilogueCombineArgs {
    const float*   parts = nullptr;        ///< [n_tok, K=8, N=2048] FP32 routed down outputs (or CPU misses when hits!=null)
    const float*   hits = nullptr;         ///< Optional [n_tok, K=8, N=2048] FP32 GPU hit rows (partial residency)
    const int32_t* hit_dst = nullptr;      ///< Optional [nh] flat row indices into [n_tok * K]
    const int32_t* hit_count = nullptr;    ///< Optional device scalar pointer to nh
    const float*   weights = nullptr;      ///< [n_tok, K=8] FP32 Top-8 routing weights
    const float*   shared = nullptr;       ///< Optional [n_tok, N=2048] FP32 shared expert output
    const float*   shared_gate = nullptr;  ///< Optional [n_tok] FP32 raw shared gate logits (apply sigmoid when non-null)
    const float*   R_in = nullptr;         ///< [n_tok, HC=4, N=2048] FP32 residual streams
    float*         R_out = nullptr;        ///< [n_tok, HC=4, N=2048] FP32 updated residual (may alias R_in in-place)
    const float*   inj_prev = nullptr;     ///< [n_tok, HC=4] FP32 FFN HC injection logits (inj2_)
    float*         bo_out = nullptr;       ///< Optional [n_tok, N=2048] FP32 combined output (nullptr = zero DRAM bo)
    const float*   w_norm_next = nullptr;  ///< Optional [HC=4, N=2048] FP32 next-layer hc_attn_norm (nullptr = update R only)
    float*         rs_out = nullptr;       ///< Optional [n_tok, HC=4] FP32 next-layer per-stream rsqrt (legacy opt-Q8 path)
    float*         ssg_out = nullptr;      ///< Optional [n_tok, Q8_NKC=8] FP32 per-chunk sum-of-squares (0-ULP exact path)
    void*          xn_q8_36 = nullptr;     ///< Optional diagnostic [n_tok, HC*N/32] 36B Q81Block (nullptr in prod)
    void*          xn_q8_nat80 = nullptr;  ///< Optional diagnostic [n_tok, HC*N/64] 80B nat80 (nullptr in prod)
    float*         xn_fp32_out = nullptr;  ///< [n_tok, HC=4, N=2048] FP32 unscaled xs = R'*w_norm (0-ULP path) or scaled xn (legacy)
    float          eps = 1e-6f;
    int            n_tok = 0;              ///< Active tokens in [1, 32]
    int            n_embd = kDecodeEpilogueN;
    int            hc = kDecodeEpilogueHC;
    int            k = kDecodeEpilogueK;
    bool           zadd = false;           ///< Exact 0.0f + hit zero-add rounding contract (matches native_moe.cu)
    void*          stream = nullptr;       ///< cudaStream_t
};

/// Fixed-size peer BAR1-P2P Q8_1 broadcast descriptor for `decode_hc_up_mix_exact_q8_kernel`
/// epilogue (9-lane warp-packed 36B aligned `st.global.cs.u32`, +0 regs, +0 SMEM, 0 B ptxas reg-spills).
/// Default `n_dst = 0, n_sem = 0` emits zero extra stores/barriers/fences.
struct DecodeHcPeerBcastDesc {
    void*     dst[4]      = {nullptr, nullptr, nullptr, nullptr};  ///< Q81Block36Dev* targets (saved_xq + up to 3 P2P peers)
    int       n_dst       = 0;                                     ///< 0..4 active destinations
    int       h0          = 0;                                     ///< Row offset into dst[p] (`(h0 + tk) * 64 + col_blk`)
    uint32_t* d_done_cnt  = nullptr;                               ///< 2D multi-CTA counter (zero-initialized, iff n_sem > 0)
    uint32_t* d_epoch     = nullptr;                               ///< Device-resident monotonic epoch (bumped in-graph iff n_sem > 0)
    uint32_t* peer_sem[3] = {nullptr, nullptr, nullptr};           ///< Peer local VRAM semaphores (iff n_sem > 0)
    int       n_sem       = 0;                                     ///< 0 = kGraphEvents (0 barriers/fences), 1..3 = kBar1LocalSem
};

/// Arguments for Kernel 2 / 3 / 4: Fused HC Apply+FP32 RMSNorm and Pre-Normalized FP32-xn HC Down+Inject+SiLU + Up+Mix -> Q8_1.
struct DecodeHcFusedArgs {
    const float*    R_in = nullptr;         ///< [n_tok, HC=4, N=2048] FP32 residual streams
    float*          R_out = nullptr;        ///< [n_tok, HC=4, N=2048] FP32 updated residual (may alias R_in)
    const float*    bo_prev = nullptr;      ///< Optional [n_tok, N=2048] FP32 block output (used only when apply==true)
    const float*    inj_prev = nullptr;     ///< Optional [n_tok, HC=4] FP32 injection logits (used only when apply==true)
    const float*    w_norm = nullptr;       ///< [HC=4, N=2048] FP32 HC RMSNorm weights
    const uint8_t*  q8_down = nullptr;      ///< [LR=256, D/32=256] Q8_0 hc_*_down weights (34 B/block)
    const uint8_t*  q8_up = nullptr;        ///< [D=8192, LR/32=8] Q8_0 hc_*_up weights (34 B/block)
    const uint8_t*  q8_inject = nullptr;    ///< Optional [HC=4, D/32=256] Q8_0 hc_*_inject weights
    const uint16_t* bf16_inject = nullptr;  ///< Optional [HC=4, D=8192] BF16 hc_*_inject fallback when q8_inject==null
    float*          lo_out = nullptr;       ///< [n_tok, LR=256] FP32 SiLU((w_down @ xn)/4)
    float*          rs_out = nullptr;       ///< [n_tok, HC=4] FP32 per-stream inv RMS
    float*          inject_out = nullptr;   ///< Optional [n_tok, HC=4] FP32 w_inject @ xn (nullptr for output_hc head)
    float*          mixed_out = nullptr;    ///< [n_tok, N=2048] FP32 HC-mixed output
    float*          xn_fp32 = nullptr;      ///< [n_tok, D=8192] FP32 unscaled xs = R'*w_norm (upstream Verifier::xn_)
    float*          down_part = nullptr;    ///< [n_tok, Q8_NKC=8, 260] FP32 K-split partial buffer (required for 0-ULP path)
    float*          ssg_buf = nullptr;      ///< [n_tok, Q8_NKC=8] FP32 per-chunk sum-of-squares (0-ULP exact path)
    float*          mid_lod = nullptr;      ///< [n_tok, LR/32=8] FP32 single-pass lo Q8 scales (0-ULP exact path)
    int8_t*         mid_loq = nullptr;      ///< [n_tok, LR=256] INT8 single-pass quantized lo (0-ULP exact path)
    void*           xn_q8_36 = nullptr;     ///< Optional diagnostic [n_tok, D/32=256] 36B Q81Block (nullptr in prod)
    void*           q8_mixed_36 = nullptr;  ///< Optional [n_tok, N/32=64] 36B Q81Block quantized mixed output (xq_/nat_xq_)
    void*           q8_mixed_nat80 = nullptr; ///< Optional [n_tok, N/64=32] 80B nat80 quantized mixed output
    float           eps = 1e-6f;
    int             n_tok = 0;              ///< Active tokens in [1, 32]
    int             n_embd = kDecodeEpilogueN;
    int             hc = kDecodeEpilogueHC;
    int             hc_lr = kDecodeEpilogueLR;
    int             down_ks_override = 0;   ///< 0 = auto K-split schedule; 1, 2, 4, or 8 = explicit KS (for testing/bench)
    bool            apply = false;          ///< Fold pending bo_prev/inj_prev into R_out (false if pre-normalized)
    bool            pre_normed = false;     ///< True when R_out, rs_out, and xn_fp32 were already produced by Kernel 1
    DecodeHcPeerBcastDesc peer_bcast{};     ///< Optional 9-lane BAR1-P2P Q8_1 broadcast in Up+Mix epilogue (n_dst=0 = off)
    void*           stream = nullptr;       ///< cudaStream_t
};

/// Resolve the empirically tuned K-split factor for Kernel 3 (`hc_down` + `hc_inject`) given `n_tok`.
/// Tuned on sm_89 silicon: KS=8 for T<=8 (>=520 CTAs, saturates 128 SMs) and KS=4 for T=9..32
/// (beats KS=1/2 across T=16 and T=32 by 186-412 us/step while staying inside the 260 KiB partial buffer).
inline constexpr int decode_hc_down_select_ks(int n_tok, bool has_down_part, int ks_override = 0) noexcept {
    if (!has_down_part) return 1;
    if (ks_override == 1 || ks_override == 2 || ks_override == 4 || ks_override == 8) return ks_override;
    if (n_tok <= 8) return 8;
    return 4;
}

/// Single-launch fused MoE Top-8 + Shared Expert + HC Residual Update + Next-Layer FP32 RMSNorm (and optional Q8_1).
/// Strictly CUDA-Graph-capturable (zero syncs/allocs). Returns false cleanly if unsupported shape/alignment.
bool try_decode_epilogue_combine_hc_norm_q8_agx(const DecodeEpilogueCombineArgs& args) noexcept;

/// Standalone HC residual apply + per-stream FP32 RMSNorm (and optional diagnostic Q8_1).
bool try_decode_hc_apply_norm_q8_agx(const DecodeHcFusedArgs& args) noexcept;

/// Pre-normalized FP32-xn HC Down+Inject+SiLU (`lo`, `inject_out`) + 2-slot double-buffered INT8 TC Up+Mix -> `mixed` + warp `Q8_1`.
/// When `args.pre_normed == false`, runs Kernel 2 first; when `pre_normed == true`, skips Kernel 2.
bool try_decode_hc_fused_read_agx(const DecodeHcFusedArgs& args) noexcept;

/// Unified SoA128-wide HC Down+Mid+Up+Q8_1 entry for `STRATA_HC_SOA128=1` + `STRATA_DEC_FUSE_EPILOGUE_Q8=1`
/// (0-ULP `memcmp == 0` vs upstream SoA128 slices, 2-CTA/SM 1-wave down, 1.0x weight read across T=1..64,
/// 0 `xn_fp32` DRAM writes; pairs with Kernel 1 `EMIT_NORM=false` to eliminate `bo_` DRAM + `half 0` apply).
bool try_hc_soa128_wide_fused_agx(const DecodeHcFusedArgs& args, unsigned* q8_cnt) noexcept;

/// Diagnostic occupancy query for `hc_soa128_wide_down_kernel<false/true>` (verifies 2 CTAs/SM on sm_86/sm_89).
bool hc_soa128_wide_query_down_occupancy_agx(int* blocks_per_sm_no_apply, int* blocks_per_sm_apply) noexcept;

}  // namespace cuda

// =================================================================================================
// Header-Only CPU FP64 Oracle, FP32 Fused Reference, and 40-Layer Qwen4 Launch/DRAM Audit Model
// =================================================================================================

namespace decode_epilogue_ref {

inline uint16_t f32_to_f16_rn(float v) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp  = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (mant != 0u) return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    const int e = static_cast<int>(exp) - 127 + 15;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = mant | 0x800000u;
        const int shift = 14 - e;
        const uint32_t rb = (1u << (shift - 1)) - 1u + ((m >> shift) & 1u);
        return static_cast<uint16_t>(sign | ((m + rb) >> shift));
    }
    const uint32_t rb = 0x0FFFu + ((mant >> 13) & 1u);
    uint32_t m_round = mant + rb;
    int e_out = e;
    if (m_round & 0x800000u) {
        m_round = 0u;
        ++e_out;
        if (e_out >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e_out) << 10) | (m_round >> 13));
}

inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0u) { m <<= 1; --e; }
            m &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

inline uint16_t f32_to_bf16_rn(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t rounding_bias = ((u >> 16) & 1u) + 0x7fffu;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

inline float q8_1_finite_host(float v) noexcept {
    constexpr float kHalfMax = 65504.0f;
    return std::fabs(v) > kHalfMax ? std::copysign(kHalfMax, v) : v;
}

/// Canonical 36-byte Q8_1 block quantization (exact match to native_quantize_q8_1_kernel + #606 finite clamp).
inline DecodeQ81Block36 quantize_q8_1_block36_f32(const float x32[32]) noexcept {
    float amax = 0.0f;
    float sum = 0.0f;
    for (int i = 0; i < 32; ++i) {
        amax = std::fmax(amax, std::fabs(x32[i]));
        sum += x32[i];
    }
    const float d = q8_1_finite_host(amax / 127.0f);
    DecodeQ81Block36 blk{};
    blk.d_f16 = f32_to_f16_rn(q8_1_finite_host(d));
    blk.s_f16 = f32_to_f16_rn(q8_1_finite_host(sum));
    for (int i = 0; i < 32; ++i) {
        if (!(d > 0.0f) || !std::isfinite(d)) {
            blk.qs[i] = 0;
        } else {
            const float ratio = x32[i] / d;
            const float q = std::isfinite(ratio) ? std::round(ratio) : std::copysign(127.0f, x32[i]);
            blk.qs[i] = static_cast<int8_t>(q > 127.0f ? 127.0f : (q < -127.0f ? -127.0f : q));
        }
    }
    return blk;
}

/// Canonical 80-byte nat80 64-element Q8_1 block quantization (matches rmsnorm_to_q8_nat80_kernel).
inline DecodeQ81BlockNat80 quantize_q8_1_nat80_f32(const float x64[64]) noexcept {
    DecodeQ81BlockNat80 blk{};
    float a0 = 0.0f, a1 = 0.0f;
    float v0[32], v1[32];
    for (int i = 0; i < 32; ++i) {
        v0[i] = std::isfinite(x64[i]) ? x64[i] : 0.0f;
        v1[i] = std::isfinite(x64[32 + i]) ? x64[32 + i] : 0.0f;
        a0 = std::fmax(a0, std::fabs(v0[i]));
        a1 = std::fmax(a1, std::fabs(v1[i]));
    }
    const float raw_inv0 = (a0 > 0.0f && std::isfinite(a0)) ? (127.0f / a0) : 0.0f;
    const float raw_inv1 = (a1 > 0.0f && std::isfinite(a1)) ? (127.0f / a1) : 0.0f;
    const float inv0 = std::isfinite(raw_inv0) ? raw_inv0 : 0.0f;
    const float inv1 = std::isfinite(raw_inv1) ? raw_inv1 : 0.0f;
    int cs0 = 0, cs1 = 0;
    for (int i = 0; i < 32; ++i) {
        const int c0 = (inv0 != 0.0f) ? std::max(-127, std::min(127, static_cast<int>(std::lrintf(v0[i] * inv0)))) : 0;
        const int c1 = (inv1 != 0.0f) ? std::max(-127, std::min(127, static_cast<int>(std::lrintf(v1[i] * inv1)))) : 0;
        blk.qs0[i] = static_cast<int8_t>(c0);
        blk.qs1[i] = static_cast<int8_t>(c1);
        cs0 += c0;
        cs1 += c1;
    }
    blk.d0 = std::isfinite(a0) ? (a0 / 127.0f) : 0.0f;
    blk.d1 = std::isfinite(a1) ? (a1 / 127.0f) : 0.0f;
    blk.sum_q0 = static_cast<float>(cs0);
    blk.sum_q1 = static_cast<float>(cs1);
    return blk;
}

/// Exact FP64 oracle for Top-8 Routed + Shared Expert + HC Residual Update + Next-Layer RMSNorm -> FP32 (+ opt Q8_1).
inline void decode_epilogue_combine_hc_norm_fp64_oracle(
    const float* parts, const float* hits, const int32_t* hit_dst, int hit_count,
    const float* weights, const float* shared, const float* shared_gate,
    const float* R_in, const float* inj_prev, const float* w_norm_next,
    double eps, int n_tok, int n_embd, int hc, int k,
    std::vector<double>& bo_ref, std::vector<double>& R_new_ref,
    std::vector<double>& rs_ref, std::vector<double>& xn_ref,
    std::vector<DecodeQ81Block36>& q8_36_ref, std::vector<DecodeQ81BlockNat80>& q8_nat80_ref) {
    const size_t D = static_cast<size_t>(hc) * static_cast<size_t>(n_embd);
    bo_ref.assign(static_cast<size_t>(n_tok) * static_cast<size_t>(n_embd), 0.0);
    R_new_ref.assign(static_cast<size_t>(n_tok) * D, 0.0);
    rs_ref.assign(static_cast<size_t>(n_tok) * static_cast<size_t>(hc), 0.0);
    xn_ref.assign(static_cast<size_t>(n_tok) * D, 0.0);
    q8_36_ref.resize(static_cast<size_t>(n_tok) * (D / 32u));
    q8_nat80_ref.resize(static_cast<size_t>(n_tok) * (D / 64u));

    std::vector<uint32_t> hit_masks(static_cast<size_t>(n_tok), 0u);
    if (hits != nullptr && hit_dst != nullptr && hit_count > 0) {
        for (int h = 0; h < hit_count; ++h) {
            const int r = hit_dst[h];
            const int tk = r / k;
            const int ek = r % k;
            if (tk >= 0 && tk < n_tok && ek >= 0 && ek < k) hit_masks[static_cast<size_t>(tk)] |= (1u << ek);
        }
    }

    for (int t = 0; t < n_tok; ++t) {
        const double sh_g = (shared_gate != nullptr)
            ? (1.0 / (1.0 + std::exp(-static_cast<double>(shared_gate[t]))))
            : 1.0;
        for (int d = 0; d < n_embd; ++d) {
            double s = 0.0;
            for (int e = 0; e < k; ++e) {
                const bool use_hit = ((hit_masks[static_cast<size_t>(t)] >> e) & 1u) != 0u;
                const float pv = use_hit
                    ? hits[(static_cast<size_t>(t) * k + e) * n_embd + d]
                    : parts[(static_cast<size_t>(t) * k + e) * n_embd + d];
                s += static_cast<double>(pv) * static_cast<double>(weights[t * k + e]);
            }
            if (shared != nullptr) {
                s += static_cast<double>(shared[static_cast<size_t>(t) * n_embd + d]) * sh_g;
            }
            bo_ref[static_cast<size_t>(t) * n_embd + d] = s;
        }
        for (int c = 0; c < hc; ++c) {
            const double gw = 2.0 / (1.0 + std::exp(-static_cast<double>(inj_prev[t * hc + c]) / static_cast<double>(hc)));
            double ss = 0.0;
            for (int d = 0; d < n_embd; ++d) {
                const size_t idx = static_cast<size_t>(t) * D + static_cast<size_t>(c) * n_embd + d;
                const double rn = static_cast<double>(R_in[idx]) + bo_ref[static_cast<size_t>(t) * n_embd + d] * gw;
                R_new_ref[idx] = rn;
                ss += rn * rn;
            }
            const double rs = 1.0 / std::sqrt(ss / static_cast<double>(n_embd) + eps);
            rs_ref[static_cast<size_t>(t) * hc + c] = rs;
            if (w_norm_next != nullptr) {
                for (int d = 0; d < n_embd; ++d) {
                    const size_t idx = static_cast<size_t>(t) * D + static_cast<size_t>(c) * n_embd + d;
                    xn_ref[idx] = (R_new_ref[idx] * static_cast<double>(w_norm_next[static_cast<size_t>(c) * n_embd + d])) * rs;
                }
                for (int b = 0; b < n_embd / 32; ++b) {
                    float buf[32];
                    for (int i = 0; i < 32; ++i) {
                        buf[i] = static_cast<float>(xn_ref[static_cast<size_t>(t) * D + static_cast<size_t>(c) * n_embd + b * 32 + i]);
                    }
                    q8_36_ref[(static_cast<size_t>(t) * hc + c) * (n_embd / 32) + b] = quantize_q8_1_block36_f32(buf);
                }
                for (int b = 0; b < n_embd / 64; ++b) {
                    float buf[64];
                    for (int i = 0; i < 64; ++i) {
                        buf[i] = static_cast<float>(xn_ref[static_cast<size_t>(t) * D + static_cast<size_t>(c) * n_embd + b * 64 + i]);
                    }
                    q8_nat80_ref[(static_cast<size_t>(t) * hc + c) * (n_embd / 64) + b] = quantize_q8_1_nat80_f32(buf);
                }
            }
        }
    }
}

/// Exact FP32 CPU simulation of Kernel 1 (matches GPU FMA order to test offline CPU parity).
inline void decode_epilogue_combine_hc_norm_fp32_sim(
    const float* parts, const float* hits, const int32_t* hit_dst, int hit_count,
    const float* weights, const float* shared, const float* shared_gate,
    const float* R_in, const float* inj_prev, const float* w_norm_next,
    float eps, int n_tok, int n_embd, int hc, int k, bool zadd,
    std::vector<float>& R_new_out, std::vector<float>& rs_out, std::vector<float>& xn_out,
    std::vector<DecodeQ81Block36>& q8_36_out, std::vector<DecodeQ81BlockNat80>& q8_nat80_out) {
    const size_t D = static_cast<size_t>(hc) * static_cast<size_t>(n_embd);
    R_new_out.assign(static_cast<size_t>(n_tok) * D, 0.0f);
    rs_out.assign(static_cast<size_t>(n_tok) * static_cast<size_t>(hc), 0.0f);
    xn_out.assign(static_cast<size_t>(n_tok) * D, 0.0f);
    q8_36_out.resize(static_cast<size_t>(n_tok) * (D / 32u));
    q8_nat80_out.resize(static_cast<size_t>(n_tok) * (D / 64u));

    std::vector<uint32_t> hit_masks(static_cast<size_t>(n_tok), 0u);
    if (hits != nullptr && hit_dst != nullptr && hit_count > 0) {
        for (int h = 0; h < hit_count; ++h) {
            const int r = hit_dst[h];
            const int tk = r / k;
            const int ek = r % k;
            if (tk >= 0 && tk < n_tok && ek >= 0 && ek < k) hit_masks[static_cast<size_t>(tk)] |= (1u << ek);
        }
    }

    std::vector<float> bo(static_cast<size_t>(n_embd), 0.0f);
    for (int t = 0; t < n_tok; ++t) {
        const float sh_g = (shared_gate != nullptr) ? (1.0f / (1.0f + std::exp(-shared_gate[t]))) : 1.0f;
        for (int d = 0; d < n_embd; ++d) {
            float p0 = ((hit_masks[static_cast<size_t>(t)] & 1u) != 0u)
                ? (0.0f + hits[static_cast<size_t>(t) * k * n_embd + d])
                : (zadd ? (0.0f + parts[static_cast<size_t>(t) * k * n_embd + d]) : parts[static_cast<size_t>(t) * k * n_embd + d]);
            float sum = p0 * weights[t * k];
            for (int e = 1; e < k; ++e) {
                const bool use_hit = ((hit_masks[static_cast<size_t>(t)] >> e) & 1u) != 0u;
                float pe = use_hit
                    ? (0.0f + hits[(static_cast<size_t>(t) * k + e) * n_embd + d])
                    : (zadd ? (0.0f + parts[(static_cast<size_t>(t) * k + e) * n_embd + d]) : parts[(static_cast<size_t>(t) * k + e) * n_embd + d]);
                sum = std::fmaf(pe, weights[t * k + e], sum);
            }
            if (shared != nullptr) {
                const float sh = shared[static_cast<size_t>(t) * n_embd + d];
                sum += (shared_gate != nullptr) ? (sh * sh_g) : sh;
            }
            bo[static_cast<size_t>(d)] = sum;
        }
        for (int c = 0; c < hc; ++c) {
            const float gw = 2.0f / (1.0f + std::exp(-inj_prev[t * hc + c] / static_cast<float>(hc)));
            float ss = 0.0f;
            for (int d = 0; d < n_embd; ++d) {
                const size_t idx = static_cast<size_t>(t) * D + static_cast<size_t>(c) * n_embd + d;
                const float rn = std::fmaf(bo[static_cast<size_t>(d)], gw, R_in[idx]);
                R_new_out[idx] = rn;
                ss = std::fmaf(rn, rn, ss);
            }
            const float rs = 1.0f / std::sqrt(std::fmaf(ss, 1.0f / static_cast<float>(n_embd), eps));
            rs_out[static_cast<size_t>(t) * hc + c] = rs;
            if (w_norm_next != nullptr) {
                for (int d = 0; d < n_embd; ++d) {
                    const size_t idx = static_cast<size_t>(t) * D + static_cast<size_t>(c) * n_embd + d;
                    xn_out[idx] = (R_new_out[idx] * w_norm_next[static_cast<size_t>(c) * n_embd + d]) * rs;
                }
                for (int b = 0; b < n_embd / 32; ++b) {
                    q8_36_out[(static_cast<size_t>(t) * hc + c) * (n_embd / 32) + b] =
                        quantize_q8_1_block36_f32(&xn_out[static_cast<size_t>(t) * D + static_cast<size_t>(c) * n_embd + b * 32]);
                }
                for (int b = 0; b < n_embd / 64; ++b) {
                    q8_nat80_out[(static_cast<size_t>(t) * hc + c) * (n_embd / 64) + b] =
                        quantize_q8_1_nat80_f32(&xn_out[static_cast<size_t>(t) * D + static_cast<size_t>(c) * n_embd + b * 64]);
                }
            }
        }
    }
}

/// Exact Q8_0 weights (34 B/32 weights) dot exact FP32 activations (matches upstream fused_gr.cu).
inline void q8_0_x_fp32_matvec_cpu(const uint8_t* w_q8_0, const float* x_fp32,
                                   float* out, int n_rows, int n_cols, int n_tok) noexcept {
    const int nb = n_cols / 32;
    for (int t = 0; t < n_tok; ++t) {
        const float* xr = x_fp32 + static_cast<size_t>(t) * n_cols;
        for (int r = 0; r < n_rows; ++r) {
            const uint8_t* wr = w_q8_0 + static_cast<size_t>(r) * nb * 34u;
            double acc = 0.0;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* wb = wr + static_cast<size_t>(b) * 34u;
                uint16_t dw_bits = 0;
                std::memcpy(&dw_bits, wb, 2);
                const float dw = f16_to_f32(dw_bits);
                const float* xb = xr + static_cast<size_t>(b) * 32u;
                for (int i = 0; i < 32; ++i) {
                    acc += static_cast<double>(dw * static_cast<float>(static_cast<int8_t>(wb[2 + i]))) *
                           static_cast<double>(xb[i]);
                }
            }
            out[static_cast<size_t>(t) * n_rows + r] = static_cast<float>(acc);
        }
    }
}

/// Exact BF16 weights dot exact FP32 activations (real Qwen4 hc_*_inject BF16 path).
inline void bf16_x_fp32_matvec_cpu(const uint16_t* w_bf16, const float* x_fp32,
                                   float* out, int n_rows, int n_cols, int n_tok) noexcept {
    for (int t = 0; t < n_tok; ++t) {
        const float* xr = x_fp32 + static_cast<size_t>(t) * n_cols;
        for (int r = 0; r < n_rows; ++r) {
            const uint16_t* wr = w_bf16 + static_cast<size_t>(r) * n_cols;
            double acc = 0.0;
            for (int c = 0; c < n_cols; ++c) {
                acc += static_cast<double>(bf16_to_f32(wr[c])) * static_cast<double>(xr[c]);
            }
            out[static_cast<size_t>(t) * n_rows + r] = static_cast<float>(acc);
        }
    }
}

/// Exact Q8_0 weights dot int8 quantized activations with exact FP32 per-block scales (matches fused_gr.cu up_mix).
inline void q8_0_x_i8_fp32scale_matvec_cpu(const uint8_t* w_q8_0, const int8_t* x_q, const float* x_d,
                                           float* out, int n_rows, int n_cols, int n_tok) noexcept {
    const int nb = n_cols / 32;
    for (int t = 0; t < n_tok; ++t) {
        const int8_t* xqr = x_q + static_cast<size_t>(t) * n_cols;
        const float*  xdr = x_d + static_cast<size_t>(t) * nb;
        for (int r = 0; r < n_rows; ++r) {
            const uint8_t* wr = w_q8_0 + static_cast<size_t>(r) * nb * 34u;
            if (nb == 8) {
                float bp_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int bp = 0; bp < 4; ++bp) {
                    float acc = 0.0f;
                    for (int j = 0; j < 2; ++j) {
                        const int b = bp * 2 + j;
                        const uint8_t* wb = wr + static_cast<size_t>(b) * 34u;
                        uint16_t dw_bits = 0;
                        std::memcpy(&dw_bits, wb, 2);
                        const float dw = f16_to_f32(dw_bits);
                        const float dx = xdr[b];
                        int32_t dot = 0;
                        for (int i = 0; i < 32; ++i) {
                            dot += static_cast<int32_t>(static_cast<int8_t>(wb[2 + i])) *
                                   static_cast<int32_t>(xqr[b * 32 + i]);
                        }
                        acc = std::fmaf(dw * dx, static_cast<float>(dot), acc);
                    }
                    bp_sum[bp] = acc;
                }
                out[static_cast<size_t>(t) * n_rows + r] = (bp_sum[0] + bp_sum[1]) + (bp_sum[2] + bp_sum[3]);
            } else {
                float acc = 0.0f;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* wb = wr + static_cast<size_t>(b) * 34u;
                    uint16_t dw_bits = 0;
                    std::memcpy(&dw_bits, wb, 2);
                    const float dw = f16_to_f32(dw_bits);
                    const float dx = xdr[b];
                    int32_t dot = 0;
                    for (int i = 0; i < 32; ++i) {
                        dot += static_cast<int32_t>(static_cast<int8_t>(wb[2 + i])) *
                               static_cast<int32_t>(xqr[b * 32 + i]);
                    }
                    acc = std::fmaf(dw * dx, static_cast<float>(dot), acc);
                }
                out[static_cast<size_t>(t) * n_rows + r] = acc;
            }
        }
    }
}

/// Full end-to-end CPU reference for FP32-xn HC Down+Inject+SiLU + exact-FP32-scale Up+Mix -> mixed + Q8_1 (`36B` & `nat80`).
inline void decode_hc_prenorm_down_up_mix_fp32xn_cpu(
    const float* xn_fp32, const uint8_t* q8_down, const uint8_t* q8_up,
    const uint8_t* q8_inject, const uint16_t* bf16_inject,
    int n_tok, int n_embd, int hc, int hc_lr,
    std::vector<float>& lo_out, std::vector<float>& inj_out, std::vector<float>& mixed_out,
    std::vector<DecodeQ81Block36>& q8_36_out, std::vector<DecodeQ81BlockNat80>& q8_nat80_out) {
    const int D = hc * n_embd;
    lo_out.assign(static_cast<size_t>(n_tok) * hc_lr, 0.0f);
    inj_out.assign(static_cast<size_t>(n_tok) * hc, 0.0f);
    mixed_out.assign(static_cast<size_t>(n_tok) * n_embd, 0.0f);
    q8_36_out.resize(static_cast<size_t>(n_tok) * (n_embd / 32));
    q8_nat80_out.resize(static_cast<size_t>(n_tok) * (n_embd / 64));

    // Down + SiLU(acc / HC) using exact FP32 xn (zero xn quantization).
    q8_0_x_fp32_matvec_cpu(q8_down, xn_fp32, lo_out.data(), hc_lr, D, n_tok);
    for (float& v : lo_out) {
        const float x = v / static_cast<float>(hc);
        v = x / (1.0f + std::exp(-x));
    }
    if (q8_inject != nullptr) {
        q8_0_x_fp32_matvec_cpu(q8_inject, xn_fp32, inj_out.data(), hc, D, n_tok);
    } else if (bf16_inject != nullptr) {
        bf16_x_fp32_matvec_cpu(bf16_inject, xn_fp32, inj_out.data(), hc, D, n_tok);
    }

    // In-SMEM lo -> Q8 quantization with exact FP32 scale `d` + IEEE `inv = 1/d` + `lrintf` (matches fused_gr.cu:4684-4690).
    const int nb_lr = hc_lr / 32;
    std::vector<int8_t> lo_q(static_cast<size_t>(n_tok) * hc_lr, 0);
    std::vector<float>  lo_d(static_cast<size_t>(n_tok) * nb_lr, 0.0f);
    for (int t = 0; t < n_tok; ++t) {
        for (int b = 0; b < nb_lr; ++b) {
            const float* src = &lo_out[static_cast<size_t>(t) * hc_lr + b * 32];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(src[i]));
            const float d = amax * (1.0f / 127.0f);
            const float raw_inv = (d > 0.0f && std::isfinite(d)) ? (1.0f / d) : 0.0f;
            const float inv = std::isfinite(raw_inv) ? raw_inv : 0.0f;
            lo_d[static_cast<size_t>(t) * nb_lr + b] = d;
            for (int i = 0; i < 32; ++i) {
                int qv = 0;
                if (inv > 0.0f) {
                    const float scaled = src[i] * inv;
                    qv = std::isfinite(scaled)
                             ? std::max(-127, std::min(127, static_cast<int>(std::lrintf(scaled))))
                             : (src[i] < 0.0f ? -127 : 127);
                } else if (d > 0.0f && std::isfinite(d)) {
                    const float scaled = src[i] / d;
                    qv = std::isfinite(scaled)
                             ? std::max(-127, std::min(127, static_cast<int>(std::lrintf(scaled))))
                             : (src[i] < 0.0f ? -127 : 127);
                }
                lo_q[static_cast<size_t>(t) * hc_lr + b * 32 + i] = static_cast<int8_t>(qv);
            }
        }
    }

    std::vector<float> u_buf(static_cast<size_t>(n_tok) * D, 0.0f);
    q8_0_x_i8_fp32scale_matvec_cpu(q8_up, lo_q.data(), lo_d.data(), u_buf.data(), D, hc_lr, n_tok);

    for (int t = 0; t < n_tok; ++t) {
        for (int d = 0; d < n_embd; ++d) {
            float s = 0.0f;
            for (int c = 0; c < hc; ++c) {
                const size_t idx = static_cast<size_t>(t) * D + static_cast<size_t>(c) * n_embd + d;
                const float g = 1.0f / (1.0f + std::exp(-u_buf[idx]));
                s = std::fmaf(xn_fp32[idx], g, s);
            }
            mixed_out[static_cast<size_t>(t) * n_embd + d] = s / static_cast<float>(hc);
        }
        for (int b = 0; b < n_embd / 32; ++b) {
            q8_36_out[static_cast<size_t>(t) * (n_embd / 32) + b] =
                quantize_q8_1_block36_f32(&mixed_out[static_cast<size_t>(t) * n_embd + b * 32]);
        }
        for (int b = 0; b < n_embd / 64; ++b) {
            q8_nat80_out[static_cast<size_t>(t) * (n_embd / 64) + b] =
                quantize_q8_1_nat80_f32(&mixed_out[static_cast<size_t>(t) * n_embd + b * 64]);
        }
    }
}

/// Exact 40-layer Qwen4 (`q4_lite`, N=2048, HC=4, LR=256, K=8) launch-count and intermediate DRAM traffic calculator.
struct DecodeWindowLaunchAudit {
    int      T = 0;
    int      ks = 1;
    int      baseline_wide_fused1_launches = 0;    ///< T=9..32 fused_gr_q8_wide(fused=1), QFUSE=0
    int      baseline_wide_fused0_launches = 0;    ///< T=9..32 fused_gr_q8_wide(fused=0), QFUSE=0
    int      baseline_t1_8_launches = 0;           ///< T=1..8 launch_q8_t (mid on T>=3), QFUSE=0
    int      fused_epilogue_launches = 0;          ///< STRATA_DEC_FUSE_EPILOGUE_Q8=1 (all 40 layers attn+ffn)
    int      saved_launches_vs_wide_f1 = 0;
    int      saved_launches_vs_t1_8 = 0;
    uint64_t baseline_wide_f1_inter_bytes = 0;     ///< Intermediate DRAM R+W bytes (excl. static weights & parts/R baseline)
    uint64_t baseline_wide_f0_inter_bytes = 0;
    uint64_t baseline_wide_exact_inter_bytes = 0;
    uint64_t fused_inter_bytes = 0;
    uint64_t saved_bytes_vs_wide_f1 = 0;
    uint64_t saved_bytes_vs_wide_exact = 0;
    uint64_t saved_bytes_vs_wide_f0 = 0;
};

inline DecodeWindowLaunchAudit audit_qwen4_decode_window(int T, int n_layers = kDecodeEpilogueLayers,
                                                         int N = kDecodeEpilogueN, int HC = kDecodeEpilogueHC,
                                                         int LR = kDecodeEpilogueLR) noexcept {
    DecodeWindowLaunchAudit a{};
    a.T = T;
    a.ks = cuda::decode_hc_down_select_ks(T, true, 0);
    const uint64_t uT = static_cast<uint64_t>(T);
    const uint64_t uL = static_cast<uint64_t>(n_layers);
    const uint64_t u2L = 2ull * uL;  // 80 HC halves (40 attn + 40 ffn)

    // Launch counts for Epilogue + HC + Q8_1 across all 40 layers (QFUSE=0 default):
    //   Baseline wide fused=1: 40 combine + 2 gr_write + 40*(4 attn HC + 1 xq_) + 40*(4 ffn HC + 2) = 482
    //   Baseline wide fused=0: 40 combine + 2 gr_write + 40*(6 attn HC + 1 xq_) + 40*(6 ffn HC + 2) = 642
    //   Baseline T=1..8:       40 combine + 2 gr_write + 40*((T>=3?3:2) + 1) + 40*((T>=3?3:2) + 2) = 322 (T<=2) / 402 (T=3..8)
    //   Fused epilogue FP32-xn:
    //     40 epilogue_combine_hc_norm_fp32 + 40*((KS>1?3:2) attn HC w/ fused xq_) + 40*((KS>1?4:3) ffn HC w/ fused nat_xq_)
    //     = 240 launches when KS==1 (T>16), 320 launches when KS>1 (T<=16; still saves 162 vs wide_f1 and 82 vs t1_8).
    const int ksplit_extra = (a.ks > 1) ? 1 : 0;
    a.baseline_wide_fused1_launches = n_layers + 2 + n_layers * (4 + 1) + n_layers * (4 + 2);
    a.baseline_wide_fused0_launches = n_layers + 2 + n_layers * (6 + 1) + n_layers * (6 + 2);
    const int hc_t1_8 = (T >= 3) ? 3 : 2;
    a.baseline_t1_8_launches = n_layers + 2 + n_layers * (hc_t1_8 + 1) + n_layers * (hc_t1_8 + 2);
    a.fused_epilogue_launches = n_layers + n_layers * (2 + ksplit_extra) + n_layers * (3 + ksplit_extra);
    a.saved_launches_vs_wide_f1 = a.baseline_wide_fused1_launches - a.fused_epilogue_launches;
    a.saved_launches_vs_t1_8 = a.baseline_t1_8_launches - a.fused_epilogue_launches;

    const uint64_t bo_B        = uT * static_cast<uint64_t>(N) * 4ull;
    const uint64_t R_B         = uT * static_cast<uint64_t>(HC) * static_cast<uint64_t>(N) * 4ull;
    const uint64_t xn_B        = R_B;
    const uint64_t xn_q8_B     = uT * static_cast<uint64_t>(HC * N / 32) * 36ull;
    const uint64_t down_part_B = uT * 8ull * static_cast<uint64_t>(LR + HC) * 4ull;
    const uint64_t fused_dp_B  = (a.ks > 1) ? (uT * static_cast<uint64_t>(a.ks) * static_cast<uint64_t>(LR + HC) * 4ull) : 0ull;
    const uint64_t exact_part_B = uT * 8ull * static_cast<uint64_t>(LR + HC + 1) * 4ull * 8ull;
    const uint64_t lo_B        = uT * static_cast<uint64_t>(LR) * 4ull;
    const uint64_t lo_q8_B     = uT * static_cast<uint64_t>(LR / 32) * 36ull;
    const uint64_t u_buf_B     = R_B;
    const uint64_t mixed_B     = bo_B;
    const uint64_t xq_B        = uT * static_cast<uint64_t>(N / 32) * 36ull;

    a.baseline_wide_f1_inter_bytes =
        uL * (bo_B + static_cast<uint64_t>(HC) * bo_B) +
        2ull * (2ull * R_B + bo_B) +
        u2L * (3ull * xn_B + 2ull * xn_q8_B + 2ull * down_part_B + lo_B + 2ull * lo_q8_B) +
        uL * (3ull * mixed_B + 2ull * xq_B);

    a.baseline_wide_f0_inter_bytes = a.baseline_wide_f1_inter_bytes + u2L * (2ull * u_buf_B);

    const uint64_t mid_lo_B = uT * (static_cast<uint64_t>(LR) + static_cast<uint64_t>(LR / 32) * 4ull);
    a.baseline_wide_exact_inter_bytes =
        uL * (3ull * bo_B) +
        2ull * (2ull * R_B + bo_B) +
        u2L * (R_B + 2ull * xn_B + 2ull * exact_part_B + 2ull * mid_lo_B) +
        uL * (3ull * mixed_B + 2ull * xq_B);

    // Fused epilogue FP32-xn intermediate bytes:
    //   0 bo_ on FFN->Attn, 0 gr_write_multi, 0 xn_q8, 0 lo_q8, 0 extra mixed_ quant reads, 0 sh_xq_,
    //   xn_ (1 W + 2 R L2-hot), optional K-split down_part (1 W + 1 R L2-hot when KS>1), lo_ (1 W + 1 R L2-hot).
    a.fused_inter_bytes =
        u2L * (3ull * xn_B + 2ull * fused_dp_B + 2ull * lo_B);

    a.saved_bytes_vs_wide_f1 =
        (a.baseline_wide_f1_inter_bytes > a.fused_inter_bytes)
            ? (a.baseline_wide_f1_inter_bytes - a.fused_inter_bytes)
            : 0ull;
    a.saved_bytes_vs_wide_exact =
        (a.baseline_wide_exact_inter_bytes > a.fused_inter_bytes)
            ? (a.baseline_wide_exact_inter_bytes - a.fused_inter_bytes)
            : 0ull;
    a.saved_bytes_vs_wide_f0 =
        (a.baseline_wide_f0_inter_bytes > a.fused_inter_bytes)
            ? (a.baseline_wide_f0_inter_bytes - a.fused_inter_bytes)
            : 0ull;
    return a;
}

}  // namespace decode_epilogue_ref
}  // namespace strata::agx
