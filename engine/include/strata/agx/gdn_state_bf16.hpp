#pragma once
// include/strata/agx/gdn_state_bf16.hpp - 16-Bit Gated DeltaNet Recurrent State Compression
// (Plain BF16 & Per-Head Dynamic Exponent-Scaled FP16 + Flush-Only Local-ULP INT8 Kahan Residual)
// + ReplaySSM v2 (L=32) Multi-Slot Ring Buffer.
//
// Opt-in switches (default=0 -> upstream FP32 baseline untouched):
//   STRATA_GDN_STATE_BF16=0   : Off (canonical FP32 recurrent state, 60 MiB/slot across 30 GDN layers).
//   STRATA_GDN_STATE_BF16=1   : Plain BF16 storage (30 MiB/slot, FP32 register compute, RNE DRAM store).
//   STRATA_GDN_STATE_BF16=2   : Per-Head Dynamic Power-of-2 Scaled FP16 (e5m10, 10-bit mantissa = 8x finer
//                               precision & 64x lower variance than BF16) + Flush-Only Local-ULP INT8 Kahan
//                               residual (17-bit effective mantissa across ReplaySSM flushes, eliminating
//                               RNE decay-stall through 262K tokens at g_t up to 0.99999 with 0 extra DRAM
//                               reads/writes on non-flush decode/verify steps!).
//   STRATA_GDN_REPLAY_SSM_L=32: ReplaySSM v2 ring depth L=32 (pre-allocated strictly outside CUDA Graph
//                               capture; cuts combined GDN state DRAM traffic from 180 -> ~40-42 MiB/step/slot).
//
// Sidecar invariants:
//   - Zero upstream struct modifications; pools are keyed by SessionState::gdn_state base pointer.
//   - CUDA-Graph-capture safe: NEVER calls cudaMalloc or stream-0 cudaMemset inside capture.
//   - Seamless FP32 <-> 16-bit handoff via GPU-resident `state16_ready` flag: post-prefill FP32 state is
//     ingested lazily on the first verify kernel replay, and session flush materializes exact FP32 back into
//     `ss.gdn_state` before any prefill turn, snapshot, or upstream fallback.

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

enum class GdnStateFormat : uint8_t {
    Fp32       = 0,  // Canonical FP32 state (default)
    Bf16       = 1,  // Plain BF16 (e8m7) storage, FP32 register compute
    ScaledFp16 = 2,  // Per-head dynamic pow2-scaled FP16 (e5m10) + flush-only Local-ULP INT8 Kahan residual
};

inline constexpr int kGdnStateHeadDim  = 128;
inline constexpr int kGdnStateHeadElems = kGdnStateHeadDim * kGdnStateHeadDim;  // 16,384
inline constexpr int kGdnReplayV2RingL = 32;
inline constexpr int kGdnReplayV2MaxT  = 16;
inline constexpr int kGdnStateExpMin   = -90;
inline constexpr int kGdnStateExpMax   = 110;

/// Per-(layer, value_head) GPU-resident ReplaySSM v2 (L=32) ring + 16-bit compressed state descriptor.
/// All metadata & device pointers live in GPU memory so verify, ingest, early-flush, and zero-copy commit
/// capture cleanly into CUDA Graphs without exceeding sm_86 4KB kernel parameter limits.
struct alignas(16) GdnReplayRingHeadV2 {
    int32_t   head_len;      ///< Number of committed ring entries in [0, L_eff].
    int32_t   pending_base;  ///< Slot base written by most recent verify pass (0 if flushed, else old head_len).
    int32_t   pending_T;     ///< Number of tentative speculative rows staged at [pending_base, pending_base + pending_T).
    int32_t   state16_ready; ///< 0 = canonical FP32 in ss.gdn_state (ingest on next verify), 1 = warm in s16_head.
    float     head_scale;    ///< Mode 2 (ScaledFp16): exact power-of-2 scale 2^{head_exp}.
    int32_t   head_exp;      ///< Mode 2 (ScaledFp16): integer exponent k in [kGdnStateExpMin, kGdnStateExpMax].
    uint32_t  pad0;
    uint32_t  pad1;
    uint16_t* s16_head;      ///< [128 * 128] contiguous 16-bit compressed state (32 KiB/head, nullptr in Fp32 mode).
    int8_t*   kahan_head;    ///< [128 * 128] flush-only Local-ULP INT8 Kahan residual (16 KiB/head, Mode 2 only).
    float     gamma[kGdnReplayV2RingL];                       ///< Per-entry log-decay gate_j <= 0.
    float     k[kGdnReplayV2RingL][kGdnStateHeadDim];         ///< L2-normalized key vector k_j.
    float     u[kGdnReplayV2RingL][kGdnStateHeadDim];         ///< Post-correction update vector u_j.
};

static_assert(sizeof(GdnReplayRingHeadV2) % 16 == 0, "GdnReplayRingHeadV2 must stay 16-byte aligned");

/// Batched multi-slot descriptor for CUDA-Graph-capturable ReplaySSM v2 & 16-bit GDN state kernels.
/// Compact <= 2,056 B even at kGdnGroupsMax == 64 (well inside sm_86 4KB kernel param limit).
struct GdnReplayV2Groups {
    float*               state[strata::kernels::kGdnGroupsMax] = {};
    GdnReplayRingHeadV2* ring[strata::kernels::kGdnGroupsMax]  = {};
    const int32_t*       keep[strata::kernels::kGdnGroupsMax]  = {};
    int                  first[strata::kernels::kGdnGroupsMax] = {};
    int                  ntok[strata::kernels::kGdnGroupsMax]  = {};
    int                  n = 0;
};
static_assert(sizeof(GdnReplayV2Groups) <= 3072, "GdnReplayV2Groups must fit inside sm_86 4KB kernel arg limit");

// =================================================================================================
// Portable Exact IEEE-754 BF16 / Scaled-FP16 / Local-ULP INT8 Kahan Math (CPU Reference & Tests)
// =================================================================================================

namespace gdn_state16_math {

inline uint16_t f32_to_bf16_rn(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

/// Exact IEEE-754 binary16 round-to-nearest-even conversion with NaN-preserving finite saturation
/// at +-65504.0f (never silently turns a large finite number into Inf, never hides NaN).
inline uint16_t f32_to_f16_rn(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) {
        return static_cast<uint16_t>(sign | 0x7E00u);  // Preserve NaN
    }
    if (abs_u >= 0x477FE000u) {
        return static_cast<uint16_t>(sign | 0x7BFFu);  // Clamp finite overflow / Inf to +-65504.0f
    }
    if (abs_u < 0x38800000u) {
        // Subnormal or underflow to signed zero
        const int shift = 113 - static_cast<int>(abs_u >> 23);
        if (shift > 24) return static_cast<uint16_t>(sign);
        const uint32_t mant = (abs_u & 0x7FFFFFu) | 0x800000u;
        uint32_t res = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half_bit = 1u << (shift - 1);
        if (rem > half_bit || (rem == half_bit && (res & 1u))) ++res;
        return static_cast<uint16_t>(sign | res);
    }
    const uint32_t exp = ((abs_u >> 23) - 112u) << 10;
    const uint32_t mant = abs_u & 0x7FFFFFu;
    uint32_t res = exp | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) ++res;
    return static_cast<uint16_t>(sign | res);
}

inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) {
            float f = 0.0f;
            std::memcpy(&f, &sign, sizeof(f));
            return f;
        }
        const float v = std::ldexp(static_cast<float>(mant), -24);
        return (h & 0x8000u) ? -v : v;
    }
    const uint32_t u = (exp == 31)
                           ? (sign | 0x7F800000u | (mant << 13))
                           : (sign | ((exp + 112u) << 23) | (mant << 13));
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

/// Compute exact power-of-2 per-head dynamic scale `scale = 2^{exp_k}` placing `amax * inv_scale`
/// near `[2^13, 2^15)` (well below FP16 max 65504 while utilizing the entire 10-bit normal range).
/// Exponent `exp_k` is clamped to `[-90, 110]` so both `scale`, `inv_scale`, and all Local-ULP INT8
/// residual steps remain strictly normal IEEE-754 FP32 values (zero subnormals, zero Inf/NaN).
inline void compute_head_pow2_scale(float amax, float& scale, float& inv_scale, int& exp_k) noexcept {
    if (!std::isfinite(amax) || amax <= 1e-30f) {
        exp_k = 0;
        scale = 1.0f;
        inv_scale = 1.0f;
        return;
    }
    uint32_t u = 0;
    std::memcpy(&u, &amax, sizeof(u));
    const int e = static_cast<int>((u >> 23) & 0xFFu) - 127;
    int k = e - 14;
    if (k < kGdnStateExpMin) k = kGdnStateExpMin;
    if (k > kGdnStateExpMax) k = kGdnStateExpMax;
    exp_k = k;
    const uint32_t su  = static_cast<uint32_t>(k + 127) << 23;
    const uint32_t isu = static_cast<uint32_t>(-k + 127) << 23;
    std::memcpy(&scale, &su, sizeof(scale));
    std::memcpy(&inv_scale, &isu, sizeof(inv_scale));
}

/// Encode per-element FP16 quantization residual `rem = exact_fp32 - f16_to_f32(h) * 2^{exp_k}` into
/// an `int8_t` scaled by the exact local half-ULP of `h` divided by 128 (`2^{exp_k + p(E) - 7}`).
/// Uses zero extra scale storage and preserves 17-bit effective mantissa across all magnitudes!
inline int8_t encode_local_ulp_i8(uint16_t h, float rem, int exp_k) noexcept {
    const int h_exp = static_cast<int>((h >> 10) & 0x1Fu);
    if (h_exp == 31 || !std::isfinite(rem)) return 0;
    const int p = (h_exp > 0) ? (h_exp - 26) : -25;
    const uint32_t inv_bits = static_cast<uint32_t>(134 - exp_k - p) << 23;
    float inv_step = 0.0f;
    std::memcpy(&inv_step, &inv_bits, sizeof(inv_step));
    const float q = std::nearbyint(rem * inv_step);
    const float c = std::max(-127.0f, std::min(127.0f, q));
    return static_cast<int8_t>(static_cast<int>(c));
}

/// Decode `int8_t` Local-ULP Kahan residual back to exact FP32 correction.
inline float decode_local_ulp_i8(uint16_t h, int8_t c_i8, int exp_k) noexcept {
    const int h_exp = static_cast<int>((h >> 10) & 0x1Fu);
    if (h_exp == 31 || c_i8 == 0) return 0.0f;
    const int p = (h_exp > 0) ? (h_exp - 26) : -25;
    const uint32_t step_bits = static_cast<uint32_t>(exp_k + p + 120) << 23;
    float step = 0.0f;
    std::memcpy(&step, &step_bits, sizeof(step));
    return static_cast<float>(c_i8) * step;
}

}  // namespace gdn_state16_math

// =================================================================================================
// CUDA Kernel Launchers (Implemented in src/agx/cuda/gdn_state_bf16_agx.cu, 0 Spills sm_86/sm_89)
// =================================================================================================

namespace cuda {

/// Initialize pre-allocated ReplaySSM v2 ring heads & bind contiguous s16/kahan slabs (outside capture).
bool gdn_replay_ssm_v2_init_heads(GdnReplayRingHeadV2* ring_base, uint16_t* s16_slab,
                                  int8_t* kahan_slab, int total_heads, void* stream) noexcept;

/// Reset ring lengths and `state16_ready = 0` while preserving `s16_head` and `kahan_head` pointers.
bool gdn_replay_ssm_v2_reset_heads(GdnReplayRingHeadV2* ring_base, int total_heads, void* stream) noexcept;

/// Pack canonical FP32 `[S, h_v, S]` recurrent state into contiguous 16-bit per-head slabs (`Bf16` or
/// `ScaledFp16` + `Local-ULP INT8` residual) across `n_layers` in one launch.
bool gdn_state16_pack_from_fp32(const float* state_base, int64_t state_stride,
                                GdnReplayRingHeadV2* ring_base, int h_v, int n_layers,
                                GdnStateFormat fmt, void* stream) noexcept;

/// Unpack 16-bit per-head slabs (`Bf16` or `ScaledFp16` + `Local-ULP INT8` residual) back to canonical
/// FP32 `[S, h_v, S]` across `n_layers` in one launch.
bool gdn_state16_unpack_to_fp32(float* state_base, int64_t state_stride,
                                GdnReplayRingHeadV2* ring_base, int h_v, int n_layers,
                                GdnStateFormat fmt, void* stream) noexcept;

/// Standalone 16-bit GDN state verify/decode (STRATA_GDN_STATE_BF16=1|2, STRATA_GDN_REPLAY_SSM=0):
/// Auto-ingests FP32 state if `state16_ready == 0`; reads ONLY 16-bit state (30 MiB across 30 layers);
/// computes exact FP32 recurrence + fused RMSNorm + sigmoid(z) (+ optional Q8_1). If `self_commit`,
/// writes updated 16-bit state immediately (60 MiB/step for T=1); else stages tentative (k, u, gamma)
/// for direct commit (`30 R verify + 30 R commit + 30 W commit = 90 MiB/step`, 2.0x vs upstream 180 MiB).
bool gdn_state16_step_norm_single(float* state, GdnReplayRingHeadV2* ring,
                                  const float* hbuf, int C,
                                  const float* gate, const float* beta,
                                  const float* z, const float* gamma, float eps,
                                  float* y, int h_k, int h_v, int T,
                                  bool self_commit, GdnStateFormat fmt,
                                  void* xq_out, void* stream) noexcept;

/// Multi-slot grouped standalone 16-bit GDN state verify/decode.
bool gdn_state16_step_norm_groups(const GdnReplayV2Groups& grp,
                                  const float* hbuf, int C,
                                  const float* gate, const float* beta,
                                  const float* z, const float* gamma, float eps,
                                  float* y, int h_k, int h_v,
                                  bool self_commit, GdnStateFormat fmt,
                                  void* xq_out, void* stream) noexcept;

/// Standalone 16-bit GDN state commit across `n_layers` (reads 16-bit state, applies `clamp(*n_keep,0,T)`
/// staged updates in FP32, writes updated 16-bit state).
bool gdn_state16_commit_layers(float* state_base, int64_t state_stride,
                               GdnReplayRingHeadV2* ring_base, int h_v, int n_layers,
                               const int32_t* n_keep_dev, GdnStateFormat fmt, void* stream) noexcept;

/// Multi-slot grouped standalone 16-bit GDN state commit across `n_layers`.
bool gdn_state16_commit_groups(const GdnReplayV2Groups& grp, int64_t state_stride,
                               int h_v, int n_layers, GdnStateFormat fmt, void* stream) noexcept;

/// Unified ReplaySSM v2 (L=16 or L=32) single-slot verify supporting Fp32, Bf16, and ScaledFp16+Kahan!
/// Static SMEM <= 47.5 KiB (< 48 KiB), 0 STACK / 0 LOCAL spills on sm_86 and sm_89.
bool gdn_replay_ssm_v2_verify_single(float* state, GdnReplayRingHeadV2* ring,
                                     const float* hbuf, int C,
                                     const float* gate, const float* beta,
                                     const float* z, const float* gamma, float eps,
                                     float* y, int h_k, int h_v, int T, int ring_l,
                                     bool self_commit, GdnStateFormat fmt,
                                     void* xq_out, void* stream) noexcept;

/// Unified ReplaySSM v2 (L=16 or L=32) multi-slot grouped verify supporting Fp32, Bf16, and ScaledFp16+Kahan!
bool gdn_replay_ssm_v2_verify_groups(const GdnReplayV2Groups& grp,
                                     const float* hbuf, int C,
                                     const float* gate, const float* beta,
                                     const float* z, const float* gamma, float eps,
                                     float* y, int h_k, int h_v, int ring_l,
                                     bool self_commit, GdnStateFormat fmt,
                                     void* xq_out, void* stream) noexcept;

/// Zero-copy 4-byte GPU ring-pointer commit for ReplaySSM v2 across `n_layers` in ONE launch.
bool gdn_replay_ssm_v2_commit_layers(GdnReplayRingHeadV2* ring_base, int h_v, int n_layers,
                                     int ring_l, const int32_t* n_keep_dev, void* stream) noexcept;

/// Zero-copy 4-byte GPU ring-pointer commit for multi-slot ReplaySSM v2 across `n_layers` in ONE launch.
bool gdn_replay_ssm_v2_commit_groups(const GdnReplayV2Groups& grp, int h_v, int n_layers,
                                     int ring_l, void* stream) noexcept;

/// Exact FP32 materialization of `(s16 + kahan_i8 + committed ring[0..head_len-1])` back into canonical
/// FP32 `state_base`, resetting `head_len = 0` and `state16_ready = 0`.
bool gdn_replay_ssm_v2_flush_layers(float* state_base, int64_t state_stride,
                                    GdnReplayRingHeadV2* ring_base, int h_v, int n_layers,
                                    GdnStateFormat fmt, void* stream) noexcept;

}  // namespace cuda

// =================================================================================================
// Sidecar Pool & Routing Entrypoints (Called from gdn_replay_ssm_agx.cu existing upstream hooks)
// =================================================================================================

/// True when compressed 16-bit GDN state or ReplaySSM v2 (L=32) path is active
/// (`STRATA_GDN_STATE_BF16 > 0` or `STRATA_GDN_REPLAY_SSM_L == 32`).
bool gdn_state16_or_v2_active_agx() noexcept;

bool verifier_try_gdn_state16_v2_verify_single_agx(
    const strata::core::SessionState& ss, int64_t gdn_ordinal, uint64_t gdn_floats,
    const float* hbuf, int C, const float* gate, const float* beta,
    const float* z, const float* gamma, float eps, float* y,
    int h_k, int h_v, int te, bool self_commit, int tb, void* xq_out,
    int device, void* stream, bool commit_batch_eff = true) noexcept;

bool verifier_try_gdn_state16_v2_verify_groups_agx(
    const strata::kernels::GdnGroups& gg, int64_t gdn_ordinal, uint64_t gdn_floats,
    const float* hbuf, int C, const float* gate, const float* beta,
    const float* z, const float* gamma, float eps, float* y,
    int h_k, int h_v, bool keep_rows, int tb, void* xq_out,
    int device, void* stream, bool any_gdn_defer = false) noexcept;

bool verifier_try_gdn_state16_v2_commit_layers_agx(
    const strata::core::SessionState& ss, int64_t gdn_ord_start, uint64_t gdn_floats,
    uint64_t conv_off, const float* qkv_base, int64_t qkv_stride, int C,
    int h_v, int n_gdn, const int32_t* n_keep_dev, void* stream) noexcept;

bool verifier_try_gdn_state16_v2_commit_batch_agx(
    const std::vector<strata::core::SessionState*>& slots, const int* rows, int S_rows,
    const int32_t* commitb, int64_t CB, int64_t gdn_ord_start, int n_gdn,
    uint64_t gdn_floats, uint64_t conv_off, const float* qkv_base, int64_t qkv_layer_stride,
    int C, int h_v, void* stream) noexcept;

void session_flush_gdn_state16_v2_layer_agx(float* gdn_state_base, int64_t local_layer, void* stream) noexcept;
void session_flush_gdn_state16_v2_all_agx(float* gdn_state_base, void* stream) noexcept;
void session_flush_gdn_state16_v2_all_force_agx(float* gdn_state_base, void* stream) noexcept;
void session_reset_gdn_state16_v2_agx(float* gdn_state_base, void* stream, int64_t gdn_alloc = 0) noexcept;
void session_release_gdn_state16_v2_agx(float* gdn_state_base) noexcept;

// =================================================================================================
// Header-Only Exact CPU Reference Models (Bitwise Algorithm Mirror for Offline Parity & 262K Tests)
// =================================================================================================

namespace gdn_state16_ref {

struct CpuState16Head {
    int32_t head_len = 0;
    int32_t pending_base = 0;
    int32_t pending_T = 0;
    int32_t state16_ready = 0;
    float   head_scale = 1.0f;
    int32_t head_exp = 0;
    int     S = kGdnStateHeadDim;
    std::vector<uint16_t> s16;     // [S * S]
    std::vector<int8_t>   kahan;   // [S * S] (used in ScaledFp16 mode)
    float gamma[kGdnReplayV2RingL] = {};
    std::vector<std::vector<float>> k;
    std::vector<std::vector<float>> u;

    explicit CpuState16Head(int dim = kGdnStateHeadDim)
        : S(dim),
          s16(static_cast<size_t>(dim * dim), 0u),
          kahan(static_cast<size_t>(dim * dim), 0),
          k(kGdnReplayV2RingL, std::vector<float>(static_cast<size_t>(dim), 0.0f)),
          u(kGdnReplayV2RingL, std::vector<float>(static_cast<size_t>(dim), 0.0f)) {}
};

inline void pack_fp32_to_state16_cpu(const float* src_fp32, CpuState16Head& hd, GdnStateFormat fmt,
                                     bool use_kahan_i8 = true) noexcept {
    const size_t n = static_cast<size_t>(hd.S) * static_cast<size_t>(hd.S);
    if (fmt == GdnStateFormat::Bf16) {
        hd.head_scale = 1.0f;
        hd.head_exp = 0;
        for (size_t i = 0; i < n; ++i) {
            hd.s16[i] = gdn_state16_math::f32_to_bf16_rn(src_fp32[i]);
            hd.kahan[i] = 0;
        }
        hd.state16_ready = 1;
    } else if (fmt == GdnStateFormat::ScaledFp16) {
        float amax = 0.0f;
        for (size_t i = 0; i < n; ++i) amax = std::max(amax, std::fabs(src_fp32[i]));
        float sc = 1.0f, inv_sc = 1.0f;
        int exp_k = 0;
        gdn_state16_math::compute_head_pow2_scale(amax, sc, inv_sc, exp_k);
        hd.head_scale = sc;
        hd.head_exp = exp_k;
        for (size_t i = 0; i < n; ++i) {
            const float exact = src_fp32[i];
            const uint16_t h = gdn_state16_math::f32_to_f16_rn(exact * inv_sc);
            hd.s16[i] = h;
            if (use_kahan_i8) {
                const float q_val = gdn_state16_math::f16_to_f32(h) * sc;
                hd.kahan[i] = gdn_state16_math::encode_local_ulp_i8(h, exact - q_val, exp_k);
            } else {
                hd.kahan[i] = 0;
            }
        }
        hd.state16_ready = 1;
    }
}

inline void load_state_view_cpu(const float* canonical_fp32, const CpuState16Head& hd, GdnStateFormat fmt,
                                bool include_kahan, std::vector<float>& out_s) noexcept {
    const size_t n = static_cast<size_t>(hd.S) * static_cast<size_t>(hd.S);
    out_s.resize(n);
    if (fmt == GdnStateFormat::Fp32 || hd.state16_ready == 0) {
        for (size_t i = 0; i < n; ++i) out_s[i] = canonical_fp32[i];
    } else if (fmt == GdnStateFormat::Bf16) {
        for (size_t i = 0; i < n; ++i) out_s[i] = gdn_state16_math::bf16_to_f32(hd.s16[i]);
    } else {
        const float sc = hd.head_scale;
        const int ek = hd.head_exp;
        for (size_t i = 0; i < n; ++i) {
            const uint16_t h = hd.s16[i];
            float v = gdn_state16_math::f16_to_f32(h) * sc;
            if (include_kahan) v += gdn_state16_math::decode_local_ulp_i8(h, hd.kahan[i], ek);
            out_s[i] = v;
        }
    }
}

/// Exact CPU mirror of `gdn_replay_ssm_v2_verify_kernel` (supports Fp32, Bf16, ScaledFp16+Kahan, L=16|32).
/// Returns true iff an early flush (`h > 0 && h + 2*T > ring_l`) occurred.
inline bool replay_ssm_v2_verify_cpu(
    float* canonical_fp32, CpuState16Head& hd,
    const float* q_win, const float* k_win, const float* v_win,
    const float* gate_win, const float* beta_win,
    const float* z_win, const float* norm_gamma, float eps,
    float* y_win, int T, int ring_l, bool self_commit,
    GdnStateFormat fmt, bool use_kahan_i8 = true) noexcept {
    const int S = hd.S;
    const size_t NN = static_cast<size_t>(S) * static_cast<size_t>(S);
    int h = hd.head_len;
    const bool do_flush = (h > 0 && (h + 2 * T > ring_l));
    bool flushed = false;

    // Step 1: Load state view (ONLY reads Kahan residual on flush; 0 Kahan traffic on non-flush!)
    std::vector<float> s_reg;
    load_state_view_cpu(canonical_fp32, hd, fmt, /*include_kahan=*/do_flush && use_kahan_i8, s_reg);

    // Step 2a: Lazy post-prefill ingest if canonical FP32 has not yet been packed into 16-bit.
    if (fmt != GdnStateFormat::Fp32 && hd.state16_ready == 0) {
        pack_fp32_to_state16_cpu(s_reg.data(), hd, fmt, use_kahan_i8);
        load_state_view_cpu(canonical_fp32, hd, fmt, /*include_kahan=*/false, s_reg);
    }

    // Step 2b: Early flush one window ahead using 2-register Neumaier-Kahan fold in chunks of 16.
    if (do_flush) {
        float cum_h[kGdnReplayV2RingL] = {};
        float acc = 0.0f;
        for (int j = 0; j < h; ++j) { acc += hd.gamma[j]; cum_h[j] = acc; }
        const float g_end = cum_h[h - 1];
        const float exp_end = std::exp(g_end);
        float suf[kGdnReplayV2RingL] = {};
        for (int j = 0; j < h; ++j) suf[j] = std::exp(g_end - cum_h[j]);

        for (size_t i = 0; i < NN; ++i) s_reg[i] *= exp_end;
        for (int j0 = 0; j0 < h; j0 += 16) {
            const int j1 = std::min(h, j0 + 16);
            for (int r = 0; r < S; ++r) {
                for (int col = 0; col < S; ++col) {
                    float dsum = 0.0f, dcomp = 0.0f;
                    for (int j = j0; j < j1; ++j) {
                        const float term = hd.k[j][r] * (suf[j] * hd.u[j][col]);
                        const float t = dsum + term;
                        const float e = (std::fabs(dsum) >= std::fabs(term))
                                            ? ((dsum - t) + term)
                                            : ((term - t) + dsum);
                        dcomp += e;
                        dsum = t;
                    }
                    s_reg[static_cast<size_t>(r * S + col)] += (dsum + dcomp);
                }
            }
        }
        if (fmt == GdnStateFormat::Fp32) {
            for (size_t i = 0; i < NN; ++i) canonical_fp32[i] = s_reg[i];
        } else {
            pack_fp32_to_state16_cpu(s_reg.data(), hd, fmt, use_kahan_i8);
            load_state_view_cpu(canonical_fp32, hd, fmt, /*include_kahan=*/false, s_reg);
        }
        hd.head_len = 0;
        h = 0;
        flushed = true;
    }
    hd.pending_base = h;
    hd.pending_T = T;

    // Step 3: Cumulative decays, Gram matrices, W = (I + A)^{-1}, P.
    float exp_h_end = 1.0f;
    float suf_h[kGdnReplayV2RingL] = {};
    if (h > 0) {
        float cum_h[kGdnReplayV2RingL] = {};
        float acc = 0.0f;
        for (int j = 0; j < h; ++j) { acc += hd.gamma[j]; cum_h[j] = acc; }
        const float g_end = cum_h[h - 1];
        exp_h_end = std::exp(g_end);
        for (int j = 0; j < h; ++j) suf_h[j] = std::exp(g_end - cum_h[j]);
    }
    float cum_w[kGdnReplayV2MaxT] = {};
    {
        float acc = 0.0f;
        for (int t = 0; t < T; ++t) { acc += gate_win[t]; cum_w[t] = acc; }
    }
    float A[kGdnReplayV2MaxT][kGdnReplayV2MaxT] = {};
    float W[kGdnReplayV2MaxT][kGdnReplayV2MaxT] = {};
    float P[kGdnReplayV2MaxT][kGdnReplayV2MaxT] = {};
    float Khk[kGdnReplayV2MaxT][kGdnReplayV2RingL] = {};
    float Qhk[kGdnReplayV2MaxT][kGdnReplayV2RingL] = {};

    for (int t = 0; t < T; ++t) {
        const float* kt = k_win + static_cast<size_t>(t * S);
        const float* qt = q_win + static_cast<size_t>(t * S);
        for (int j = 0; j < h; ++j) {
            float dk = 0.0f, dq = 0.0f;
            for (int r = 0; r < S; ++r) {
                dk = std::fma(kt[r], hd.k[j][r], dk);
                dq = std::fma(qt[r], hd.k[j][r], dq);
            }
            Khk[t][j] = suf_h[j] * dk;
            Qhk[t][j] = suf_h[j] * dq;
        }
        for (int i = 0; i <= t; ++i) {
            const float* ki = k_win + static_cast<size_t>(i * S);
            float dq = 0.0f;
            for (int r = 0; r < S; ++r) dq = std::fma(qt[r], ki[r], dq);
            const float dec = std::exp(cum_w[t] - cum_w[i]);
            P[t][i] = dec * dq;
            if (i < t) {
                float dk = 0.0f;
                for (int r = 0; r < S; ++r) dk = std::fma(kt[r], ki[r], dk);
                A[t][i] = beta_win[t] * dec * dk;
            }
        }
    }
    for (int i = 0; i < T; ++i) {
        W[i][i] = 1.0f;
        for (int t = i + 1; t < T; ++t) {
            float acc = 0.0f;
            for (int m = i; m < t; ++m) acc = std::fma(-A[t][m], W[m][i], acc);
            W[t][i] = acc;
        }
    }

    // Step 4: Single-pass projections over s_reg + ring history.
    std::vector<float> r_mat(static_cast<size_t>(T * S), 0.0f);
    std::vector<float> oq_mat(static_cast<size_t>(T * S), 0.0f);
    for (int t = 0; t < T; ++t) {
        const float* kt = k_win + static_cast<size_t>(t * S);
        const float* qt = q_win + static_cast<size_t>(t * S);
        const float* vt = v_win + static_cast<size_t>(t * S);
        const float ew = std::exp(cum_w[t]);
        const float bt = beta_win[t];
        for (int col = 0; col < S; ++col) {
            float sk0 = 0.0f, sq0 = 0.0f;
            for (int r = 0; r < S; ++r) {
                const float sr = s_reg[static_cast<size_t>(r * S + col)];
                sk0 = std::fma(sr, kt[r], sk0);
                sq0 = std::fma(sr, qt[r], sq0);
            }
            float sk = exp_h_end * sk0;
            float sq = exp_h_end * sq0;
            for (int j = 0; j < h; ++j) {
                sk = std::fma(Khk[t][j], hd.u[j][col], sk);
                sq = std::fma(Qhk[t][j], hd.u[j][col], sq);
            }
            r_mat[static_cast<size_t>(t * S + col)] = bt * std::fma(-ew, sk, vt[col]);
            oq_mat[static_cast<size_t>(t * S + col)] = ew * sq;
        }
    }

    // Step 5: Solve U = W * R in-place, stage tentative ring [h..h+T), compute RMSNorm + sigmoid(z) output.
    for (int t = T - 1; t >= 0; --t) {
        const int dst = h + t;
        hd.gamma[dst] = gate_win[t];
        for (int col = 0; col < S; ++col) {
            float ut = r_mat[static_cast<size_t>(t * S + col)];
            for (int i = 0; i < t; ++i) ut = std::fma(W[t][i], r_mat[static_cast<size_t>(i * S + col)], ut);
            r_mat[static_cast<size_t>(t * S + col)] = ut;
            hd.u[dst][col] = ut;
            hd.k[dst][col] = k_win[static_cast<size_t>(t * S + col)];
        }
    }
    const float inv_sqrt_s = 1.0f / std::sqrt(static_cast<float>(S));
    for (int t = 0; t < T; ++t) {
        std::vector<float> oc(static_cast<size_t>(S), 0.0f);
        float ss = 0.0f;
        for (int col = 0; col < S; ++col) {
            float o = oq_mat[static_cast<size_t>(t * S + col)];
            for (int i = 0; i <= t; ++i) o = std::fma(P[t][i], r_mat[static_cast<size_t>(i * S + col)], o);
            oc[static_cast<size_t>(col)] = o * inv_sqrt_s;
            ss += oc[static_cast<size_t>(col)] * oc[static_cast<size_t>(col)];
        }
        const float scale = 1.0f / std::sqrt(ss / static_cast<float>(S) + eps);
        const float* zt = z_win + static_cast<size_t>(t * S);
        float* yt = y_win + static_cast<size_t>(t * S);
        for (int col = 0; col < S; ++col) {
            const float sig_z = 1.0f / (1.0f + std::exp(-zt[col]));
            yt[col] = oc[static_cast<size_t>(col)] * scale * norm_gamma[col] * sig_z;
        }
    }

    if (self_commit) hd.head_len = h + T;
    return flushed;
}

/// Zero-copy 4-byte ring-pointer commit / speculative rollback.
inline void replay_ssm_v2_commit_cpu(CpuState16Head& hd, int n_keep, int ring_l) noexcept {
    const int k = std::max(0, std::min(n_keep, hd.pending_T));
    hd.head_len = std::min(ring_l, hd.pending_base + k);
}

/// Exact flush of `(s16 + kahan_i8 + committed ring[0..head_len-1])` back into canonical FP32 `canonical_fp32`.
inline void replay_ssm_v2_flush_cpu(float* canonical_fp32, CpuState16Head& hd, GdnStateFormat fmt,
                                    bool use_kahan_i8 = true) noexcept {
    const int S = hd.S;
    const size_t NN = static_cast<size_t>(S) * static_cast<size_t>(S);
    const int h = hd.head_len;
    if (fmt == GdnStateFormat::Fp32 && h <= 0) return;
    if (fmt != GdnStateFormat::Fp32 && hd.state16_ready == 0 && h <= 0) return;

    std::vector<float> s_reg;
    load_state_view_cpu(canonical_fp32, hd, fmt, /*include_kahan=*/use_kahan_i8, s_reg);
    if (h > 0) {
        float cum_h[kGdnReplayV2RingL] = {};
        float acc = 0.0f;
        for (int j = 0; j < h; ++j) { acc += hd.gamma[j]; cum_h[j] = acc; }
        const float g_end = cum_h[h - 1];
        const float exp_end = std::exp(g_end);
        float suf[kGdnReplayV2RingL] = {};
        for (int j = 0; j < h; ++j) suf[j] = std::exp(g_end - cum_h[j]);
        for (size_t i = 0; i < NN; ++i) s_reg[i] *= exp_end;
        for (int j0 = 0; j0 < h; j0 += 16) {
            const int j1 = std::min(h, j0 + 16);
            for (int r = 0; r < S; ++r) {
                for (int col = 0; col < S; ++col) {
                    float dsum = 0.0f, dcomp = 0.0f;
                    for (int j = j0; j < j1; ++j) {
                        const float term = hd.k[j][r] * (suf[j] * hd.u[j][col]);
                        const float t = dsum + term;
                        const float e = (std::fabs(dsum) >= std::fabs(term))
                                            ? ((dsum - t) + term)
                                            : ((term - t) + dsum);
                        dcomp += e;
                        dsum = t;
                    }
                    s_reg[static_cast<size_t>(r * S + col)] += (dsum + dcomp);
                }
            }
        }
    }
    for (size_t i = 0; i < NN; ++i) canonical_fp32[i] = s_reg[i];
    hd.head_len = 0;
    hd.pending_base = 0;
    hd.pending_T = 0;
    hd.state16_ready = 0;
    hd.head_scale = 1.0f;
    hd.head_exp = 0;
}

/// Standalone 16-bit GDN state step_norm + staged commit mirror (STRATA_GDN_STATE_BF16=1|2, REPLAY_SSM=0).
inline void state16_step_norm_cpu(
    float* canonical_fp32, CpuState16Head& hd,
    const float* q_win, const float* k_win, const float* v_win,
    const float* gate_win, const float* beta_win,
    const float* z_win, const float* norm_gamma, float eps,
    float* y_win, int T, bool self_commit, GdnStateFormat fmt) noexcept {
    const int S = hd.S;
    std::vector<float> s_reg;
    load_state_view_cpu(canonical_fp32, hd, fmt, /*include_kahan=*/false, s_reg);
    if (fmt != GdnStateFormat::Fp32 && hd.state16_ready == 0) {
        pack_fp32_to_state16_cpu(s_reg.data(), hd, fmt, /*use_kahan_i8=*/false);
        load_state_view_cpu(canonical_fp32, hd, fmt, /*include_kahan=*/false, s_reg);
    }
    const float inv_sqrt_s = 1.0f / std::sqrt(static_cast<float>(S));
    hd.pending_base = 0;
    hd.pending_T = T;
    for (int t = 0; t < T; ++t) {
        const float* qt = q_win + static_cast<size_t>(t * S);
        const float* kt = k_win + static_cast<size_t>(t * S);
        const float* vt = v_win + static_cast<size_t>(t * S);
        const float* zt = z_win + static_cast<size_t>(t * S);
        float* yt = y_win + static_cast<size_t>(t * S);
        const float g = std::exp(gate_win[t]);
        const float b = beta_win[t];
        hd.gamma[t] = gate_win[t];
        std::vector<float> oc(static_cast<size_t>(S), 0.0f);
        float ss = 0.0f;
        for (int col = 0; col < S; ++col) {
            float kv = 0.0f;
            for (int r = 0; r < S; ++r) kv = std::fma(s_reg[static_cast<size_t>(r * S + col)], kt[r], kv);
            const float u = (vt[col] - g * kv) * b;
            hd.u[t][col] = u;
            hd.k[t][col] = kt[col];
            float o = 0.0f;
            for (int r = 0; r < S; ++r) {
                const float sn = std::fma(g, s_reg[static_cast<size_t>(r * S + col)], kt[r] * u);
                s_reg[static_cast<size_t>(r * S + col)] = sn;
                o = std::fma(sn, qt[r], o);
            }
            oc[static_cast<size_t>(col)] = o * inv_sqrt_s;
            ss += oc[static_cast<size_t>(col)] * oc[static_cast<size_t>(col)];
        }
        const float scale = 1.0f / std::sqrt(ss / static_cast<float>(S) + eps);
        for (int col = 0; col < S; ++col) {
            const float sig_z = 1.0f / (1.0f + std::exp(-zt[col]));
            yt[col] = oc[static_cast<size_t>(col)] * scale * norm_gamma[col] * sig_z;
        }
    }
    if (self_commit) {
        pack_fp32_to_state16_cpu(s_reg.data(), hd, fmt, /*use_kahan_i8=*/false);
    }
}

inline void state16_commit_staged_cpu(float* canonical_fp32, CpuState16Head& hd,
                                      int n_keep, GdnStateFormat fmt) noexcept {
    const int k = std::max(0, std::min(n_keep, hd.pending_T));
    if (k <= 0) return;
    const int S = hd.S;
    const size_t NN = static_cast<size_t>(S) * static_cast<size_t>(S);
    std::vector<float> s_reg;
    load_state_view_cpu(canonical_fp32, hd, fmt, /*include_kahan=*/false, s_reg);
    float cum[kGdnReplayV2MaxT] = {};
    float acc = 0.0f;
    for (int j = 0; j < k; ++j) { acc += hd.gamma[j]; cum[j] = acc; }
    const float g_end = cum[k - 1];
    const float exp_end = std::exp(g_end);
    float suf[kGdnReplayV2MaxT] = {};
    for (int j = 0; j < k; ++j) suf[j] = std::exp(g_end - cum[j]);
    for (size_t i = 0; i < NN; ++i) s_reg[i] *= exp_end;
    for (int r = 0; r < S; ++r) {
        for (int col = 0; col < S; ++col) {
            float dsum = 0.0f, dcomp = 0.0f;
            for (int j = 0; j < k; ++j) {
                const float term = hd.k[j][r] * (suf[j] * hd.u[j][col]);
                const float t = dsum + term;
                const float e = (std::fabs(dsum) >= std::fabs(term))
                                    ? ((dsum - t) + term)
                                    : ((term - t) + dsum);
                dcomp += e;
                dsum = t;
            }
            s_reg[static_cast<size_t>(r * S + col)] += (dsum + dcomp);
        }
    }
    pack_fp32_to_state16_cpu(s_reg.data(), hd, fmt, /*use_kahan_i8=*/false);
    hd.pending_T = 0;
}

}  // namespace gdn_state16_ref

}  // namespace strata::agx
