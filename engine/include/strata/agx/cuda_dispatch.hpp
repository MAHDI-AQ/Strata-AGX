#pragma once
// include/strata/agx/cuda_dispatch.hpp - C++ <-> CUDA sidecar dispatch contract.
//
// Shared interface between sidecar-core (src/agx/core/*_agx.cpp, src/agx/program/*_agx.cpp)
// and sidecar-kernels (src/agx/cuda/*_agx.cu). Uses opaque void* for cudaStream_t so pure C++
// translation units and host unit tests compile with zero CUDA header dependencies.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "strata/agx/decode_epilogue_fused.hpp"

namespace strata::agx {
struct VramCtaSlabWork;
struct VramCrc32Tables;
struct VramCanaryPageCheck;
struct VramStageNfBlockOut;
}  // namespace strata::agx

namespace strata::kernels {
struct GdnGroups;
struct QsaAttnPools;
struct QsaAttnSlotPools;
struct QsaAttnPoolsRows;
struct QsaShapes;
struct RopeScaling;
struct FusedGrArgs;
}  // namespace strata::kernels

namespace strata::agx::cuda {

// =================================================================================================
// 1. 40/40-Layer INT8 Tensor Core MoE Prefill (sm_89 + sm_86) & E4M3 DM16
// =================================================================================================

/// Query whether AGX INT8 TC 2-CTA / DM16 prefill covers `(gate_up_ggml_type, down_ggml_type)` on `cc` (86/89).
bool moe_prefill_i8_pair_supported(int gate_up_type, int down_type, int cc) noexcept;

struct MoePrefillI8Args {
    const void*  x_bf16 = nullptr;         // [T_total, n_embd] BF16 activations (or Q8 pre-quantized)
    const void*  gate_up_blobs = nullptr;  // Packed expert gate/up weight blobs
    const void*  down_blobs = nullptr;     // Packed expert down weight blobs
    const int32_t* expert_ids = nullptr;   // Sorted/grouped expert IDs
    const int32_t* row_offsets = nullptr;  // Prefix sums per expert
    const int32_t* token_idx = nullptr;    // Gather token indices
    const float*   weights = nullptr;      // Routing weights
    void*        out_fp32 = nullptr;       // [T_total, n_embd] FP32 output accumulator
    void*        scratch = nullptr;        // Pre-allocated device scratch
    size_t       scratch_bytes = 0;
    int          n_tokens = 0;
    int          n_experts = 0;
    int          top_k = 0;
    int          n_embd = 0;
    int          n_ff = 0;
    int          gate_up_type = 0;         // ggml_type id (e.g. Q4_K=12, Q5_K=13, Q6_K=14, IQ4_XS=23, IQ3_S=21)
    int          down_type = 0;            // ggml_type id
    int          cc = 89;                  // 86 or 89
    void*        stream = nullptr;         // cudaStream_t
};

/// Returns true if AGX INT8 TC MoE prefill handled the launch, false to fall through to upstream.
bool try_moe_prefill_i8_2cta(const MoePrefillI8Args& args) noexcept;

/// Returns true if AGX FP8 E4M3 DM16 GEMM handled the launch, false to fall through.
bool try_gemm_fp8_e4m3_dm16(const void* a_fp8, const float* a_scale,
                            const void* b_fp8, const float* b_scale,
                            void* c_bf16_or_fp32, int m, int n, int k,
                            bool out_bf16, void* stream) noexcept;

// =================================================================================================
// 2. GDN K_GRP=128 ssm_out IMMA + GDN BF16OUT Prefill & Decode Kernels
// =================================================================================================

bool try_gdn_kgrp128_prefill(const void* q, const void* k, const void* v,
                             const void* g, const void* beta,
                             void* state, void* out,
                             int n_tokens, int n_heads, int head_dim,
                             bool out_bf16, void* stream) noexcept;

/// Restored K_GRP=128 single-head INT8 TC GEMM for GDN ssm_out / QSA attn_output (sm_86 + sm_89, 0 B ptxas reg-spills).
/// Supports FP16 or BF16 activations (`x_is_bf16`) and FP32 or BF16 output (`out_bf16`).
bool gdn_kgrp128_imma_direct_agx(const uint16_t* x_16, bool x_is_bf16,
                                 const uint16_t* w_f16, void* y_out, bool out_bf16,
                                 int64_t T, int64_t N, int64_t K,
                                 int64_t ldx, int64_t ldy, float beta,
                                 void* scratch, size_t scratch_bytes, void* stream) noexcept;

/// Native GGML quantized weight dispatch for GDN K_GRP=128 ssm_out IMMA (opt-in STRATA_GDN_KGRP128=1
/// or STRATA_PF_W8I8_KGRP=2|128; dequantizes weights to FP16 scratch -> per-K_GRP=128 INT8 IMMA).
bool try_gdn_ssm_out_kgrp128_imma_agx(int ggml_type, const uint16_t* x_f16, const uint16_t* x_bf16,
                                      const void* w_blocks, float* y_f32,
                                      int64_t T, int64_t N, int64_t K,
                                      int64_t ldx, int64_t ldy, float beta,
                                      void* scratch, size_t scratch_bytes, void* stream) noexcept;

/// GDN output RMSNorm + sigmoid(z) -> FP16 (with NaN-preserving [-65504, 65504] clamp) or BF16 (when
/// `out_bf16 && T >= 256`), leaving pad columns `[hv*S, ld16)` untouched. 0 B ptxas reg-spills on sm_86/sm_89.
bool gdn_out_norm_bf16out_agx(const float* y_in, const float* z, const float* gamma,
                              float eps, uint16_t* y16, int64_t T, int hv, int head_dim,
                              int64_t ld16, bool out_bf16, void* stream) noexcept;

/// Single-launch fused GDN decode prep (conv1d(4) + SiLU + max-scaled Q/K L2-norm + BF16 alpha/beta GEMV
/// + softplus/A_log gate + sigmoid(beta)) for T=1..32+ single-slot windows (`STRATA_GDN_DEC_FUSE_PREP=1`).
bool gdn_decode_prep_fused_single(
    float* history, const float* qkv, const float* conv_w, float* hbuf,
    int channels, int qk_heads, float eps, int n_tok, int t_begin, bool commit,
    const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
    const float* dt, const float* ssm_a, float* gate, float* beta,
    int n_embd, int h_v, void* stream) noexcept;

// =================================================================================================
// 3. QSA Select / Prompt Attn / Decode Attn Sidecars
// =================================================================================================

bool try_qsa_select_agx(const void* q_idx, const void* k_idx, int32_t* topk_out,
                        int n_tokens, int kv_len, int topk, bool fp8_idx, void* stream) noexcept;

bool try_qsa_prompt_attn_agx(const void* q, const void* k, const void* v,
                             const int32_t* topk_idx, void* out,
                             int n_tokens, int n_heads, int n_kv_heads, int head_dim,
                             int topk, void* stream) noexcept;

bool try_qsa_decode_attn_agx(const void* q, const void* k_cache, const void* v_cache,
                             const int32_t* topk_idx, const int32_t* slot_table,
                             void* out, int batch, int n_heads, int n_kv_heads,
                             int head_dim, int topk, int kv_fmt, void* stream) noexcept;

/// 0-ULP fused QSA decode merge + optional FWHT256(ROT) + native_qsa sigmoid gate + warp-32 Q8_1 quantize.
/// Direct GPU entry (for standalone parity tests and explicit callers).
bool try_qsa_decode_merge_fwht_gate_q8_direct_agx(
    int v2, const float* part_acc, const float* part_m, const float* part_l,
    int n_chunks, const int32_t* steps, const float* q_full, void* x_q8_1,
    long long scratch_stride, unsigned n_head, unsigned n_q, bool rot, void* stream) noexcept;

/// Thread-local RAII hook state for `qsa_decode_attn.cu:launch_merge` (active only inside
/// `VerifierQsaGateEpilogueScope` when `STRATA_DEC_QSA_GATE_EPILOGUE=1` and all guards pass).
struct QsaDecGateEpiloguePrev {
    const float* attn_base = nullptr;
    const float* q_full = nullptr;
    void*        xq = nullptr;
    void*        stream = nullptr;
    int          n_rows = 0;
    int          n_head = 0;
    int          head_dim = 0;
    int          rows_fused = 0;
    bool         rot = false;
    bool         active = false;
};

QsaDecGateEpiloguePrev qsa_dec_gate_epilogue_push_agx(
    const float* attn_base, const float* q_full, void* xq, void* stream,
    int n_rows, int n_head, int head_dim, bool rot) noexcept;
int qsa_dec_gate_epilogue_pop_agx(const QsaDecGateEpiloguePrev& prev) noexcept;

/// 1-line hook called from `qsa_decode_attn.cu:launch_merge`; returns true iff fused merge fired.
bool try_qsa_decode_merge_fwht_gate_q8_hook_agx(
    int v2, const float* part_acc, const float* part_m, const float* part_l,
    int n_chunks, const int32_t* steps, float* attn,
    long long scratch_stride, unsigned n_head, unsigned n_q, void* stream) noexcept;

// =================================================================================================
// 4. Multi-GPU BF16 / Pow2-FP16 Handoff, Wide Fused HC, 24-CTA PLE Postops, Zero-DRAM Top-64
// =================================================================================================

bool try_handoff_pack_bf16(const float* src_fp32, uint16_t* dst_bf16, int64_t n, void* stream) noexcept;
bool try_handoff_unpack_bf16(const uint16_t* src_bf16, float* dst_fp32, int64_t n, void* stream) noexcept;

/// Per-stream exact power-of-2 scaled FP16 wire layout for inter-stage prefill handoffs (`[T, D]`).
/// Partitions each token row `D` into `n_groups = ceil(D / group_dim)` independent residual streams
/// (for D = 4 * 2048 = 8192, n_groups = 4 exact HyperConnection streams of 2048 floats each).
/// Each row stores `[payload: D uint16_t FP16 | pad-to-16B | scales: n_groups float32 pow2 | pad-to-16B]`.
/// Because payload and scales are co-located per row and 16-byte aligned, any contiguous token slice
/// `[r0, r0 + nr)` transfers as a single contiguous `nr * row_bytes` DMA (16,400 B/tok at D=8192:
/// 1.998x smaller than FP32, +0.098% vs raw BF16, ~64x lower asymptotic MSE, zero overflow up to 3.4e38).
struct PfHandoffPow2Layout {
    int64_t d_elems = 0;
    int64_t group_dim = 2048;
    int64_t n_groups = 0;
    int64_t sc_off = 0;
    int64_t row_bytes = 0;
};

inline PfHandoffPow2Layout pf_handoff_layout_pow2_fp16(int64_t D, int64_t group_dim = 2048) noexcept {
    auto a16 = [](int64_t v) noexcept -> int64_t { return (v + 15ll) & ~15ll; };
    PfHandoffPow2Layout l{};
    l.d_elems = (D > 0) ? D : 0;
    l.group_dim = (group_dim > 0) ? group_dim : 2048;
    l.n_groups = (l.d_elems > 0) ? ((l.d_elems + l.group_dim - 1ll) / l.group_dim) : 0;
    l.sc_off = a16(l.d_elems * 2ll);
    l.row_bytes = a16(l.sc_off + l.n_groups * 4ll);
    return l;
}

/// CPU exact reference for per-stream 0-ULP power-of-2 scale selection (bit-identical to CUDA `dh_compute_pow2_scale`).
inline void pf_handoff_compute_pow2_scale_cpu(float amax, float& scale, float& inv_scale) noexcept {
    if (!std::isfinite(amax) || amax == 0.0f || (amax >= 1.0f && amax <= 32768.0f)) {
        scale = 1.0f;
        inv_scale = 1.0f;
        return;
    }
    uint32_t bits = 0;
    std::memcpy(&bits, &amax, sizeof(bits));
    const int e = static_cast<int>((bits >> 23) & 0xffu) - 127;
    int k = e - 14;
    if (k < -120) k = -120;
    if (k > 120) k = 120;
    const uint32_t sc_bits = static_cast<uint32_t>(k + 127) << 23;
    const uint32_t inv_bits = static_cast<uint32_t>(-k + 127) << 23;
    std::memcpy(&scale, &sc_bits, sizeof(scale));
    std::memcpy(&inv_scale, &inv_bits, sizeof(inv_scale));
}

inline uint16_t pf_handoff_f32_to_f16_rn_cpu(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t abs_x = x & 0x7fffffffu;
    if (abs_x > 0x7f800000u) return static_cast<uint16_t>(sign | 0x7e00u | ((abs_x >> 13) & 0x01ffu));
    if (abs_x >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7c00u);
    if (abs_x < 0x38800000u) {
        const uint32_t exp = abs_x >> 23;
        if (exp < 102u) return static_cast<uint16_t>(sign);
        const uint32_t shift = 126u - exp;
        const uint32_t mant = (abs_x & 0x007fffffu) | 0x00800000u;
        const uint32_t half_ulp = 1u << (shift - 1u);
        const uint32_t mask = (1u << shift) - 1u;
        const uint32_t rem = mant & mask;
        uint32_t h_mant = mant >> shift;
        if (rem > half_ulp || (rem == half_ulp && (h_mant & 1u) != 0u)) ++h_mant;
        return static_cast<uint16_t>(sign | h_mant);
    }
    const uint32_t h_exp = ((abs_x >> 23) - 112u) << 10;
    const uint32_t mant = abs_x & 0x007fffffu;
    const uint32_t round_bit = 0x00001000u;
    const uint32_t rem = mant & 0x00001fffu;
    uint32_t h_val = h_exp | (mant >> 13);
    if (rem > round_bit || (rem == round_bit && (h_val & 1u) != 0u)) ++h_val;
    return static_cast<uint16_t>(sign | h_val);
}

inline float pf_handoff_f16_to_f32_cpu(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t out_u = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            out_u = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03ffu;
            out_u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out_u = sign | 0x7f800000u | (mant << 13);
    } else {
        out_u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &out_u, sizeof(out));
    return out;
}

inline bool pf_handoff_pack_pow2_fp16_cpu(const float* src_fp32, uint8_t* dst_packed,
                                          int64_t T, int64_t D) noexcept {
    if (T <= 0 || D <= 0) return true;
    if (src_fp32 == nullptr || dst_packed == nullptr) return false;
    const PfHandoffPow2Layout lay = pf_handoff_layout_pow2_fp16(D);
    for (int64_t t = 0; t < T; ++t) {
        const float* row_in = src_fp32 + static_cast<size_t>(t) * static_cast<size_t>(D);
        uint8_t* rp = dst_packed + static_cast<size_t>(t) * static_cast<size_t>(lay.row_bytes);
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(rp);
        float* scales = reinterpret_cast<float*>(rp + lay.sc_off);
        for (int64_t g = 0; g < lay.n_groups; ++g) {
            const int64_t c0 = g * lay.group_dim;
            const int64_t c1 = std::min<int64_t>(c0 + lay.group_dim, D);
            float amax = 0.0f;
            for (int64_t c = c0; c < c1; ++c) {
                const float v = std::fabs(row_in[c]);
                if (v > amax) amax = v;
            }
            float sc = 1.0f, inv_sc = 1.0f;
            pf_handoff_compute_pow2_scale_cpu(amax, sc, inv_sc);
            scales[g] = sc;
            for (int64_t c = c0; c < c1; ++c) {
                dst16[c] = pf_handoff_f32_to_f16_rn_cpu(row_in[c] * inv_sc);
            }
        }
    }
    return true;
}

inline bool pf_handoff_unpack_pow2_fp16_cpu(const uint8_t* src_packed, float* dst_fp32,
                                            int64_t T, int64_t D) noexcept {
    if (T <= 0 || D <= 0) return true;
    if (src_packed == nullptr || dst_fp32 == nullptr) return false;
    const PfHandoffPow2Layout lay = pf_handoff_layout_pow2_fp16(D);
    for (int64_t t = 0; t < T; ++t) {
        const uint8_t* rp = src_packed + static_cast<size_t>(t) * static_cast<size_t>(lay.row_bytes);
        const uint16_t* src16 = reinterpret_cast<const uint16_t*>(rp);
        const float* scales = reinterpret_cast<const float*>(rp + lay.sc_off);
        float* row_out = dst_fp32 + static_cast<size_t>(t) * static_cast<size_t>(D);
        for (int64_t g = 0; g < lay.n_groups; ++g) {
            const int64_t c0 = g * lay.group_dim;
            const int64_t c1 = std::min<int64_t>(c0 + lay.group_dim, D);
            const float sc = scales[g];
            for (int64_t c = c0; c < c1; ++c) {
                row_out[c] = pf_handoff_f16_to_f32_cpu(src16[c]) * sc;
            }
        }
    }
    return true;
}

bool try_handoff_pack_pow2_fp16_prefill(const float* src_fp32, uint8_t* dst_packed,
                                        int64_t T, int64_t D, void* stream) noexcept;
bool try_handoff_unpack_pow2_fp16_prefill(const uint8_t* src_packed, float* dst_fp32,
                                          int64_t T, int64_t D, void* stream) noexcept;

// Native BAR1-P2P direct-store + device-memory release/acquire semaphore primitives (sm_80+, 0 B ptxas reg-spills).
bool try_bar1_p2p_sem_wait_agx(const uint32_t* local_flag_ptr, uint32_t target_gen,
                               const uint32_t* d_abort, uint32_t* d_fault,
                               uint64_t timeout_ns, void* stream) noexcept;

bool try_handoff_wait_bar1_sem_agx(const uint32_t* local_flag_ptr, uint32_t target_gen,
                                   const uint32_t* d_abort, uint32_t* d_fault,
                                   uint64_t timeout_ns, void* stream) noexcept;

bool try_bar1_p2p_push_bf16_publish_agx(const uint16_t* src_bf16, uint16_t* peer_dst_bf16,
                                        int64_t n_elems, uint32_t* local_cta_ctr,
                                        uint32_t* peer_ready_sem, uint32_t gen,
                                        const uint32_t* d_abort, void* stream) noexcept;

bool try_bar1_p2p_pack_push_bf16_direct_agx(const float* src_fp32, uint16_t* peer_dst_bf16,
                                            int64_t n_elems, uint32_t* local_cta_ctr,
                                            uint32_t* peer_ready_sem, uint32_t gen,
                                            const uint32_t* d_abort, void* stream) noexcept;

bool try_bar1_p2p_wait_unpack_bf16_agx(const uint32_t* local_ready_sem, uint32_t target_gen,
                                       const uint16_t* local_src_bf16, float* dst_fp32,
                                       int64_t n_elems, uint32_t* local_cta_ctr,
                                       uint32_t* prev_free_sem, uint32_t free_gen,
                                       const uint32_t* d_abort, uint32_t* d_fault,
                                       uint64_t timeout_ns, void* stream) noexcept;

bool try_bar1_p2p_pack_push_pow2_fp16_prefill_direct_agx(const float* src_fp32, uint8_t* peer_dst_packed,
                                                         int64_t T, int64_t D, uint32_t* local_cta_ctr,
                                                         uint32_t* peer_ready_sem, uint32_t gen,
                                                         const uint32_t* d_abort, void* stream) noexcept;

bool try_bar1_p2p_wait_unpack_pow2_fp16_prefill_agx(const uint32_t* local_ready_sem, uint32_t target_gen,
                                                    const uint8_t* local_src_packed, float* dst_fp32,
                                                    int64_t T, int64_t D, uint32_t* local_cta_ctr,
                                                    uint32_t* prev_free_sem, uint32_t free_gen,
                                                    const uint32_t* d_abort, uint32_t* d_fault,
                                                    uint64_t timeout_ns, void* stream) noexcept;

bool try_handoff_publish_pow2_fp16_gen_agx(void* hand_base, int64_t hb_floats, int64_t hrow0, int n_rows,
                                           int64_t N, int64_t HC, const float* R, const float* bo,
                                           const float* inj2, uint32_t* counter, uint32_t* flag,
                                           uint32_t gen, const volatile uint32_t* drop, void* stream) noexcept;

/// Compact per-row wire layout for in-graph pow2-scaled FP16 inter-stage decode handoffs (2.00x smaller than FP32).
/// Stores R (HC*N) and bo (N) as per-stream exact power-of-2 scaled FP16 (10-bit mantissa, 0-ULP scale),
/// inj2 (HC) in exact FP32, and (HC+1) FP32 pow2 scales — 16-byte aligned and strictly <= FP32 handoff row bytes.
struct DecHandoffLayout {
    int64_t n_embd = 0;
    int64_t r_elems = 0;
    int64_t bo_elems = 0;
    int64_t inj_elems = 0;
    int64_t bo_off = 0;
    int64_t inj_off = 0;
    int64_t r_sc_off = 0;
    int64_t row_bytes = 0;
};

inline DecHandoffLayout dec_handoff_layout_pow2_fp16(int64_t N, int64_t HC) noexcept {
    auto a16 = [](int64_t v) noexcept -> int64_t { return (v + 15ll) & ~15ll; };
    DecHandoffLayout l{};
    l.n_embd = N;
    l.r_elems = HC * N;
    l.bo_elems = N;
    l.inj_elems = HC;
    l.bo_off = a16(l.r_elems * 2ll);
    l.inj_off = a16(l.bo_off + l.bo_elems * 2ll);
    l.r_sc_off = a16(l.inj_off + l.inj_elems * 4ll);
    l.row_bytes = a16(l.r_sc_off + (HC + 1ll) * 4ll);
    return l;
}

bool try_handoff_pack_pow2_fp16_agx(void* hand_base, int64_t hb_floats, int64_t hrow0, int n_rows,
                                    int64_t N, int64_t HC, const float* R, const float* bo,
                                    const float* inj2, void* stream) noexcept;

bool try_handoff_unpack_pow2_fp16_agx(const void* hand_base, int64_t hb_floats, int64_t hrow0, int n_rows,
                                      int64_t N, int64_t HC, float* R, float* bo,
                                      float* inj2, void* stream) noexcept;

bool try_handoff_publish_pow2_fp16_agx(void* hand_base, int64_t hb_floats, int64_t hrow0, int n_rows,
                                       int64_t N, int64_t HC, const float* R, const float* bo,
                                       const float* inj2, uint32_t* counter, uint32_t* flag,
                                       const volatile uint32_t* drop, void* stream) noexcept;

// Overlapped 0-ULP FP32 Direct BAR1-P2P Decode Handoff (`STRATA_DEC_P2P_DIRECT=1`, 0 B ptxas reg-spills sm_86/sm_89):
//   1. `try_dec_p2p_push_r_inj_agx`: <=8 CTAs side-stream 128-bit `st.global.cs.v4.u32` push of
//      `R_` (80%) + `inj2_` (0.04%) overlapped with layer `le_-1` MoE GEMV + `.sys` fence.
//   2. `try_dec_p2p_combine_epilogue_agx`: exact 0-ULP `native_moe.cu` combine (`combine_k_vec4` /
//      `combine_k10_vec4_hits`) storing `bo_` (20%) directly via 128-bit BAR1-P2P store (+ optional
//      local `bo_` mirror for VRAM integrity canary) and single-fence publish (`bar1_multi_cta_publish_gen`
//      or `fence.acq_rel.sys`).
//   3. `try_dec_p2p_unpack_fp32_agx`: single coalesced local-D2D kernel unpacking `[R_][bo_][inj2_]`
//      (replacing 3x `copy_from_mapped` nodes, with optional local-VRAM acquire semaphore wait+reset).
struct DecP2pCombineArgs {
    const float* parts = nullptr;          // [n_tok, K, N]
    const float* hits = nullptr;           // [n_tok, K, N] (non-null iff hits_in_combine)
    const int32_t* hit_dst = nullptr;
    const int32_t* hit_count = nullptr;
    const float* weights = nullptr;        // [n_tok, K]
    const float* shared = nullptr;         // [n_tok, N] (may be null when !gated && !hits)
    const float* shared_gate = nullptr;    // [n_tok] (non-null iff gated)
    float* peer_bo_out = nullptr;          // [n_tok, N] peer BAR1 VRAM destination
    float* local_bo_opt = nullptr;         // Optional local [n_tok, N] mirror (VRAM integrity canary)
    uint32_t* local_cta_ctr = nullptr;     // Local VRAM multi-CTA counter (non-null iff publishing flag)
    uint32_t* peer_flag_out = nullptr;     // Peer/mapped ready flag (non-null iff publishing flag)
    uint32_t  publish_gen = 1u;            // Ready generation value written on final CTA
    const volatile uint32_t* drop = nullptr;
    int64_t n_embd = 0;
    int     k = 0;
    int     n_tok = 0;
    bool    zadd = false;
    bool    gated = false;
    bool    hits_in_combine = false;
    void*   stream = nullptr;
};

bool try_dec_p2p_push_r_inj_agx(float* peer_hout_base, int T_win, int tb, int n_tok,
                                int64_t N, int64_t HC, const float* R_tb, const float* inj2_tb,
                                void* p2p_stream) noexcept;

bool try_dec_p2p_combine_epilogue_agx(const DecP2pCombineArgs& args) noexcept;

bool try_dec_p2p_unpack_fp32_agx(const float* local_hin_base, int T_win, int64_t N, int64_t HC,
                                 float* R_dst, float* bo_dst, float* inj2_dst,
                                 uint32_t* local_sem_wait_opt, uint32_t target_gen, bool reset_sem_after,
                                 const uint32_t* d_abort_opt, uint32_t* d_fault_opt,
                                 uint64_t timeout_ns, void* stream,
                                 uint32_t* unpack_sem_ctr_opt = nullptr) noexcept;

/// 0-ULP coalesced 128-bit streaming FP32 decode handoff (`STRATA_DEC_HANDOFF_FP32_FUSED=1`, default 0).
/// Bit-exact (`memcmp == 0`) to stock 3x copy_from_mapped and stock handoff_publish layout `[R][bo][inj2]`.
bool try_handoff_pack_fp32_fused_agx(void* hout, int64_t hb_floats, int n_rows, int64_t N, int64_t HC,
                                     const float* R, const float* bo, const float* inj2, void* stream) noexcept;

bool try_handoff_unpack_fp32_fused_agx(const void* hin, int64_t hb_floats, int n_rows, int64_t N, int64_t HC,
                                       float* R, float* bo, float* inj2, void* stream) noexcept;

bool try_handoff_publish_fp32_fused_agx(void* hout, int64_t hb_floats, int n_rows, int64_t N, int64_t HC,
                                        const float* R, const float* bo, const float* inj2,
                                        uint32_t* counter, uint32_t* flag, const volatile uint32_t* drop,
                                        void* stream) noexcept;

/// Opt-in single-CTA WDDM lock-free decode handoff (`STRATA_SM86_WDDM_LOCKFREE_DEC=1`, default 0).
/// Fuses wait_handoff + 4x-unrolled coherent unpack (`CONST=0`) into one CUDA Graph node and
/// pairs with streaming `st.global.cs.v4.u32` + `fence.acq_rel.sys` + `st.release.sys` publish.
bool try_wddm_lockfree_wait_unpack_fp32_agx(
    const uint32_t* flag, uint32_t target_val, uint32_t* err_out, uint64_t timeout_ns,
    const void* hin, int64_t hb_floats, int n_rows, int64_t N, int64_t HC,
    float* R, float* bo, float* inj2, void* stream) noexcept;

bool try_wddm_lockfree_pack_publish_fp32_agx(
    void* hout, int64_t hb_floats, int n_rows, int64_t N, int64_t HC,
    const float* R, const float* bo, const float* inj2,
    uint32_t* counter, uint32_t* flag, uint32_t publish_val,
    const volatile uint32_t* drop, void* stream) noexcept;

/// Opt-in 0-reg-spill 4-CTA/SM (<= 24,576 B SMEM) 0-ULP W64_TC=10 exact GU kernels for IQ4_XS (23),
/// Q4_K (12), Q3_K (11), and Q2_K (10) on sm_86 & sm_89 (`STRATA_SM86_W64_EXACT_4CTA=1|2`).
bool try_moe_w64_gu_exact_4cta_agx(int gu_type, unsigned gx, unsigned gy,
                                   const unsigned long long* grp_ptr, const int32_t* ent_tok,
                                   const int32_t* total_ntiles, const uint32_t* tile_desc,
                                   const void* X, int64_t n_ff, size_t up_off, size_t blob_bytes,
                                   void* hq, void* stream) noexcept;

/// Opt-in 0-reg-spill 4-CTA/SM (<= 24,576 B SMEM) 0-ULP W64_TC=10 exact Down kernels for IQ4_XS (23)
/// and Q4_K (12) on sm_86 & sm_89 (`STRATA_SM86_W64_EXACT_4CTA=1|2`).
bool try_moe_w64_down_exact_4cta_agx(int d_type, unsigned gx, unsigned gy,
                                     const unsigned long long* grp_ptr, const int32_t* ent_dst,
                                     const int32_t* total_ntiles, const uint32_t* tile_desc,
                                     const void* hq, int64_t n_embd, int64_t n_ff,
                                     size_t down_off, size_t blob_bytes,
                                     float* out, void* stream) noexcept;

/// Opt-in double-buffered pinned/WC Zero-D2D streaming prefill handoff primitives (`STRATA_SM86_PF_HANDOFF_WC=1|2`).
/// 0 B ptxas reg-spills, 100% occupancy on sm_86 & sm_89; `STG.E.EF.128` + coherent `LDG.E.NA.128 desc[UR*]` (`CONSTANT=0`).
bool sm86_pf_handoff_send_fp32_agx(const float* src_fp32, float* dst_mapped,
                                   int64_t n_floats, uint32_t* local_cta_ctr,
                                   uint32_t* slice_ready_sem, uint32_t gen,
                                   const uint32_t* wait_free_sem, uint32_t wait_free_gen,
                                   const uint32_t* d_abort, uint32_t* d_fault,
                                   uint64_t timeout_ns, void* stream) noexcept;

bool sm86_pf_handoff_recv_fp32_agx(const uint32_t* slice_ready_sem, uint32_t target_gen,
                                   const float* src_mapped, float* dst_fp32,
                                   int64_t n_floats, uint32_t* local_cta_ctr,
                                   uint32_t* slice_free_sem, uint32_t free_gen,
                                   const uint32_t* d_abort, uint32_t* d_fault,
                                   uint64_t timeout_ns, void* stream) noexcept;

bool sm86_pf_handoff_pack_send_pow2_fp16_agx(const float* src_fp32, uint8_t* dst_mapped,
                                             int64_t T, int64_t D, uint32_t* local_cta_ctr,
                                             uint32_t* slice_ready_sem, uint32_t gen,
                                             const uint32_t* wait_free_sem, uint32_t wait_free_gen,
                                             const uint32_t* d_abort, uint32_t* d_fault,
                                             uint64_t timeout_ns, void* stream) noexcept;

bool sm86_pf_handoff_recv_unpack_pow2_fp16_agx(const uint32_t* slice_ready_sem, uint32_t target_gen,
                                               const uint8_t* src_mapped, float* dst_fp32,
                                               int64_t T, int64_t D, uint32_t* local_cta_ctr,
                                               uint32_t* slice_free_sem, uint32_t free_gen,
                                               const uint32_t* d_abort, uint32_t* d_fault,
                                               uint64_t timeout_ns, void* stream) noexcept;

bool try_hc_wide_fused_agx(const void* x, const void* w, void* out,
                           int rows, int cols, int n_streams, void* stream) noexcept;

bool try_ple_postops_24cta_sm89(const float* ple_in, const void* gate_w, const void* up_w,
                                float* residual_io, int n_tokens, int dim,
                                int cc, void* stream) noexcept;

bool try_ple_postops_slot_batch_24cta_sm89(const float* projected_key, float* hidden, const float* value,
                                           float* const* histories, const float* norm_key,
                                           const float* norm_query, const float* norm_conv,
                                           const uint16_t* conv1d_f16, int T, float* snap,
                                           int cc, void* stream,
                                           float* gate_scale_scratch = nullptr) noexcept;

/// 0-ULP 1-row PLE rewind capture (`STRATA_PLE_HISTORY_REWIND=1`, all sm_80+, independent of
/// `STRATA_PLE_POSTOPS_FAST`): saves pre-window `histories[t] -> prev_histories[t]` (if non-null)
/// without extra DRAM reads and writes 1-row normalized conv inputs `[T][D]` to `norm_rows_out`.
bool try_ple_postops_slot_batch_rewind_agx(const float* projected_key, float* hidden, const float* value,
                                           float* const* histories, float* const* prev_histories,
                                           const float* norm_key, const float* norm_query,
                                           const float* norm_conv, const uint16_t* conv1d_f16,
                                           int T, float* norm_rows_out,
                                           int cc, void* stream,
                                           float* gate_scale_scratch = nullptr) noexcept;

// =================================================================================================
// 4b. 40/40-Layer Short-Batch INT8 TC Decode MoE (`STRATA_DEC_SHORT_BATCH_MMA=1`, T=2..16+)
//     Covers 40/40 Q4_K_S (Q2_K, Q3_K, Q4_K, IQ4_XS) + 40/40 IQ3_S / IQ3_XXS pairs.
// =================================================================================================

/// Query whether Short-Batch INT8 TC Decode MoE covers `ggml_type`.
/// Base types (IQ4_XS=23, Q4_K=12) cover 35/40 Q4_K_S + L40 MTP; extended types
/// (Q2_K=10, Q3_K=11, IQ3_XXS=18, IQ3_S=21) unlock 40/40 Q4_K_S + 40/40 IQ3_S / IQ3_XXS.
inline constexpr bool moe_decode_short_mma_type_supported(int ggml_type, bool ext_enabled = true) noexcept {
    if (ggml_type == 12 || ggml_type == 23) return true;
    return ext_enabled && (ggml_type == 10 || ggml_type == 11 || ggml_type == 18 || ggml_type == 21);
}

/// Query whether upstream `iq_kernels.cu` compact cold-group DP4A supports `ggml_type`.
/// Signed-IQ formats (IQ3_S=21, IQ3_XXS=18) cleanly degrade to All-TC (min_cnt=1, return 1)
/// so zero cold experts are ever dropped.
inline constexpr bool moe_decode_short_mma_cold_dp4a_supported(int ggml_type) noexcept {
    return ggml_type == 10 || ggml_type == 11 || ggml_type == 12 || ggml_type == 23;
}

struct MoeDecodeShortMmaArgs {
    int gu_type = 0;                       // GGML type id (Q2_K=10, Q3_K=11, Q4_K=12, IQ3_XXS=18, IQ3_S=21, IQ4_XS=23)
    int d_type = 0;                        // GGML type id (Q2_K=10, Q3_K=11, Q4_K=12, IQ3_XXS=18, IQ3_S=21, IQ4_XS=23)
    int64_t n_embd = 0;                    // Hidden dim (multiple of 256)
    int64_t n_ff = 0;                      // Expert FFN dim (multiple of 256)
    size_t gu_row_bytes = 0;
    size_t d_row_bytes = 0;
    size_t up_off = 0;
    size_t down_off = 0;
    size_t blob_bytes = 0;
    const unsigned long long* grp_ptr = nullptr;
    const int32_t* grp_start = nullptr;
    const int32_t* n_groups = nullptr;
    const int32_t* ent_dst = nullptr;
    const int32_t* ent_tok = nullptr;
    int64_t cap_groups = 0;
    int64_t cap_entries = 0;
    const void* x_q8_1 = nullptr;
    void* scratch = nullptr;
    float* out = nullptr;
    bool hot_cold_ok = false;              // True when caller supports compact cold-group DP4A fallback
    int min_cnt = 2;                       // Minimum active rows/expert for TC path (1=all-TC, 2..8=hot/cold)
    void* stream = nullptr;
    const int32_t** cold_count_out = nullptr;
    const int32_t** cold_idx_out = nullptr;
};

/// Returns:
///   0 = skipped (caller runs upstream path)
///   1 = ALL experts GU+Down complete in INT8 TC (caller returns immediately)
///   3 = HOT experts (cnt >= min_cnt) GU+Down complete in INT8 TC; caller runs compact cold DP4A on cold_idx_out
int try_moe_decode_short_mma_agx(const MoeDecodeShortMmaArgs& args) noexcept;

/// Live Marlin pre-swizzled ragged decode dispatch (`STRATA_MARLIN_REPACK=1`, Q4_K / IQ4_XS pairs):
///   - `cap_entries <= 8` (`T=1`): direct `M=1` coalesced uint4 L2::evict_first split-K GEMV (0 bucket launch).
///   - `cap_entries > 8` (`T=2..32+`): 1-CTA bucketizer + Swap-AB (`BN_T=8`, tiled over all `cnt >= 2`) +
///     cold `M=1` GEMV on native `36 B block_q8_1` activations (`0` extra VRAM, 100% CUDA-Graph safe).
/// Returns true when ALL experts completed in Marlin; false on invalid geometry/type/device.
bool try_moe_decode_marlin_agx(const MoeDecodeShortMmaArgs& args, bool force_enable = false) noexcept;

// =================================================================================================
// 4c. Genuine Zero-DRAM Split-Head BM=64 Top-64 + In-CTA Per-Row Penalties & Post-</think> Bitmask
//     (`STRATA_SPLIT_HEAD_BM64_TOPK64=1`, `STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK=1`, default 0)
// =================================================================================================

inline constexpr int kTopk64BlockSpan = 4096;
inline constexpr int kTopk64MaxBlocks = 64;
inline constexpr int kTopk64MaxK = 64;
inline constexpr int kTopk64MaxT = 64;
inline constexpr int kTopk64MaxPenRows = 64;
inline constexpr int kTopk64MaxPenEntries = 128;
inline constexpr int kTopk64MaxMaskRows = 64;
inline constexpr int kTopk64NonfiniteBlocks = 16;

struct alignas(16) Topk64PenaltyRow {
    int32_t  tok_id[kTopk64MaxPenEntries];
    uint16_t count[kTopk64MaxPenEntries];
    float    penalty_repeat;
    float    penalty_freq;
    float    penalty_present;
    int32_t  n_entries;
};
static_assert(sizeof(Topk64PenaltyRow) == 784, "Topk64PenaltyRow must stay compact and 16B-aligned");

struct alignas(16) Topk64PenaltyTable {
    uint64_t         active_mask;
    uint64_t         _pad0;
    Topk64PenaltyRow rows[kTopk64MaxPenRows];
};
static_assert(sizeof(Topk64PenaltyTable) % 16 == 0, "Topk64PenaltyTable must stay 16B-aligned");

struct alignas(16) Topk64GrammarMaskTable {
    uint64_t        active_mask;                     // bit r == 1 iff row r has an active post-</think> bitmask
    uint32_t        mask_words;                      // uint32_t words per active row (e.g. 7760 = 31,040 B for vocab=248,320)
    uint32_t        _pad0;
    const uint32_t* row_bitmask[kTopk64MaxMaskRows]; // device bitmask pointer per row; nullptr inside <think> / unconstrained
};
static_assert(sizeof(Topk64GrammarMaskTable) == 528, "Topk64GrammarMaskTable must be 528 B and 16B-aligned");

/// Pack one token row's tail history into a deduplicated Topk64PenaltyRow (max 128 distinct entries).
/// Returns true iff n_entries > 0 (row active and packed losslessly); returns false for exact no-op
/// (`repeat==1.0 && freq==0.0 && present==0.0`, `penalty_last_n<=0`, empty) or overflow.
inline bool pack_topk64_penalty_row(const int32_t* history, int history_len,
                                    int penalty_last_n, float penalty_repeat,
                                    float penalty_freq, float penalty_present,
                                    int full_n_vocab, Topk64PenaltyRow& out) noexcept {
    out.n_entries = 0;
    out.penalty_repeat = penalty_repeat;
    out.penalty_freq = penalty_freq;
    out.penalty_present = penalty_present;
    const bool pen = penalty_last_n > 0 &&
                     (penalty_repeat != 1.0f || penalty_freq != 0.0f || penalty_present != 0.0f);
    if (!pen || history == nullptr || history_len <= 0 || !(penalty_repeat > 0.0f)) return false;
    const int hlen = penalty_last_n < history_len ? penalty_last_n : history_len;
    const int32_t* hrow = history + (history_len - hlen);
    int n = 0;
    for (int i = 0; i < hlen; ++i) {
        const int32_t v = hrow[i];
        if (v < 0 || (full_n_vocab > 0 && v >= full_n_vocab)) continue;
        int found = -1;
        for (int e = 0; e < n; ++e) {
            if (out.tok_id[e] == v) { found = e; break; }
        }
        if (found >= 0) {
            if (out.count[found] == 0xFFFFu) { out.n_entries = 0; return false; }
            out.count[found] = static_cast<uint16_t>(out.count[found] + 1u);
        } else if (n < kTopk64MaxPenEntries) {
            out.tok_id[n] = v;
            out.count[n] = 1u;
            ++n;
        } else {
            out.n_entries = 0;
            return false;
        }
    }
    out.n_entries = n;
    return n > 0;
}

/// Pre-allocate scratch and configure 100 KiB SMEM carveout outside CUDA graph capture
/// on the current CUDA device for Q6_K (14), Q5_K (13), or Q8_0 (8) split-head Top-64.
bool split_head_bm64_topk64_prepare(int ggml_type, int n_in, int half_rows, int max_t) noexcept;
bool split_head_bm64_topk64_ready(int ggml_type, int n_in, int half_rows, int T) noexcept;

/// Pack per-row device penalty histories `[T, hist_len]` directly into device `d_pen_table`
/// without a host sync; writes 1 to `*d_overflow_out` if any row exceeds `kTopk64MaxPenEntries`.
bool split_head_bm64_pack_penalties_device(const int32_t* d_hist, int hist_len, int T,
                                           int penalty_last_n, float penalty_repeat,
                                           float penalty_freq, float penalty_present,
                                           int full_n_vocab, Topk64PenaltyTable* d_pen_table,
                                           uint32_t* d_overflow_out, void* stream) noexcept;

/// Zero-DRAM fused LM-head BM=64 cp.async.cg Top-64 + in-CTA per-row penalty bitmap +
/// in-CTA post-</think> packed uint32_t grammar bitmask (y = nullptr):
/// produces `[T, nb_half, k_stride]` int2 (global_vocab_id, float_bits) in `cand_half`,
/// plus exact IEEE-754 non-finite flags in optional `nf_half` (`[T * 16]`).
bool split_head_bm64_topk64_mmvq(int ggml_type, const void* w, const void* xq,
                                 void* cand_half, uint32_t* nf_half,
                                 int n_in, int half_rows, int vocab_offset,
                                 int T, int k_stride, void* stream, int full_n_vocab,
                                 const Topk64PenaltyTable* pen_table = nullptr,
                                 int pen_row_offset = 0,
                                 const Topk64GrammarMaskTable* grammar_table = nullptr) noexcept;

struct alignas(16) Topk64SampleRowParams {
    uint64_t seed = 0;
    uint64_t counter = 0;
    float    temperature = 0.0f;
    float    top_p = 1.0f;
    float    min_p = 0.0f;
    int32_t  top_k = 0;
    int32_t  min_keep = 1;
    uint8_t  gumbel = 0;
    uint8_t  greedy = 1;
    uint8_t  skip_row = 0;
    uint8_t  _pad0 = 0;
    uint32_t _pad1[2] = {0u, 0u};
};
static_assert(sizeof(Topk64SampleRowParams) == 48, "Topk64SampleRowParams must be 48 B and 16B-aligned");

/// Final 2-half (or single-GPU `cand1==nullptr, nb1==0`) warp merge on device 0: collapses
/// `cand0[T, nb0, k]` and `cand1[T, nb1, k]` via Batcher register-only bitonic reduction into
/// exact sorted Top-K `(out_ids, out_vals)` and/or exact greedy argmax `argmax_out[T]`,
/// optionally emitting `[T, 2]` `(p_top1, H_bits)` into `out_entropy_p1` when non-null,
/// plus optional per-row `all_masked_out[T]` (`1` iff zero finite grammar-valid candidates exist).
bool split_head_topk64_merge_final(const void* cand0, int nb0, const void* cand1, int nb1,
                                   int T, int k_stride, int full_n_vocab,
                                   int32_t* out_ids, float* out_vals,
                                   int32_t* argmax_out, void* stream,
                                   float* out_entropy_p1 = nullptr,
                                   uint32_t* all_masked_out = nullptr) noexcept;

/// Lightweight GPU Top-64 sampler matching `sampler.cu:sampled_tail_warp` bit-for-bit
/// (device `exp`/`logf`, zero host glibc drift, deterministic zero-NaN `all_masked` fallback).
bool split_head_topk64_sample_gpu(const int32_t* d_top_ids, const float* d_top_vals,
                                  const uint32_t* d_all_masked, int T, int k_stride,
                                  int full_n_vocab, const Topk64SampleRowParams* d_row_params,
                                  int32_t* d_out_tokens, void* stream,
                                  int32_t fallback_token = 0) noexcept;

/// Materialize full-vocab `[T, half_rows]` FP32 logits using the same BM=64 INT8 TC math
/// as `split_head_bm64_topk64_mmvq` (0-ULP FP parity across T=1..64; used for oracle parity
/// against upstream `sampler.cu` and optional fallback materialization).
bool split_head_bm64_materialize_logits(int ggml_type, const void* w, const void* xq,
                                        float* out_logits, int n_in, int half_rows,
                                        int T, void* stream) noexcept;

// =================================================================================================
// 4d. Multi-Shard Vocab-Sharded LM-Head (2/3/4-Way) + Dual-Mode 16 B/row FlashSampling & 576 B/row Top-64
//     (`STRATA_SPLIT_HEAD_TP4=1`, `STRATA_SPLIT_HEAD_FLASH_SAMPLING=1`, default 0)
// =================================================================================================

inline constexpr int kTpHeadMaxShards = 4;

/// 16 B/row compact wire packet for Greedy / FlashSampling (1 coalesced 128-bit store per row).
/// Layout is strictly 16B-aligned and ABI-compatible across P2P transport and master merge.
struct alignas(16) TpHeadFlashPacket16B {
    float    max_val;
    int32_t  global_id;
    uint32_t nf_flag;
    uint32_t _pad;
};
static_assert(sizeof(TpHeadFlashPacket16B) == 16, "TpHeadFlashPacket16B must be exactly 16 B");

/// 576 B/row compact wire packet for Top-64 (512 B sorted int2[64] + 64 B non-finite flags[16]).
struct alignas(16) TpHeadTopk64Packet576B {
    int32_t  cand_xy[kTopk64MaxK * 2];   // 64 x int2 (global_vocab_id, float_bits) = 512 B
    uint32_t nf[kTopk64NonfiniteBlocks]; // 16 x uint32_t non-finite flags = 64 B
};
static_assert(sizeof(TpHeadTopk64Packet576B) == 576, "TpHeadTopk64Packet576B must be exactly 576 B");

/// Per-row FlashSampling / Greedy control block staged in fixed device memory (zero graph recapture).
/// `mode`: 0 = greedy argmax, 1 = zero-FP64 two-sided FP32 Gumbel-Max (Philox4x32_10), 2 = skip row.
struct alignas(16) Topk64FlashRowParams {
    uint64_t seed = 0;
    uint64_t counter = 0;
    float    inv_temp = 0.0f;
    uint32_t domain_salt = 0x517CC1B7u;
    uint8_t  mode = 0;
    uint8_t  _pad0[7] = {};
};
static_assert(sizeof(Topk64FlashRowParams) == 32, "Topk64FlashRowParams must be 32 B and 16B-aligned");

/// Zero-DRAM fused LM-head BM=64 FlashSampling / Greedy epilogue (Q6_K, Q5_K, Q8_0; T=1..64):
/// evaluates raw nf -> XGrammar-2 bitmask -> exact penalties -> optional coordinate-pure Philox Gumbel-Max
/// strictly in registers and reduces directly to `[T]` `TpHeadFlashPacket16B` (`16 B/row`).
bool split_head_bm64_flash_sample_mmvq(int ggml_type, const void* w, const void* xq,
                                       TpHeadFlashPacket16B* out_pkt,
                                       int n_in, int shard_rows, int vocab_offset,
                                       int T, void* stream, int full_n_vocab,
                                       const Topk64FlashRowParams* flash_params,
                                       int row_offset = 0,
                                       const Topk64PenaltyTable* pen_table = nullptr,
                                       const Topk64GrammarMaskTable* grammar_table = nullptr) noexcept;

/// Collapse a shard's `[T, nb_shard, 64]` int2 Top-64 candidates (nb_shard <= 64) + `[T, 16]` nf flags
/// into `[T]` contiguous `TpHeadTopk64Packet576B` (`576 B/row`) via Batcher register-only warp merge.
bool split_head_tp_local_premerge_topk64(const void* cand_shard, const uint32_t* nf_shard,
                                         int nb_shard, int T, int full_n_vocab,
                                         TpHeadTopk64Packet576B* out_pkt, void* stream) noexcept;

/// Posted streaming BAR1-P2P push of `[T]` `TpHeadFlashPacket16B` (`st.global.cs.v4.u32` + `fence.acq_rel.sys`).
bool split_head_tp_push_flash16_bar1(const TpHeadFlashPacket16B* src_local,
                                     TpHeadFlashPacket16B* dst_peer_rx,
                                     int T, void* stream) noexcept;

/// Posted streaming BAR1-P2P push of `[T]` `TpHeadTopk64Packet576B` (`st.global.cs.v4.u32` + `fence.acq_rel.sys`).
bool split_head_tp_push_topk64_576_bar1(const TpHeadTopk64Packet576B* src_local,
                                        TpHeadTopk64Packet576B* dst_peer_rx,
                                        int T, void* stream) noexcept;

/// Master 2/3/4-way exact merge of `TpHeadFlashPacket16B` shards (coherent `ld.global.cv`, zero `.nc`):
/// produces exact `m_out[T]`, OR-reduced `m_nf[T*16]`, and zero-NaN `all_masked_out[T]`.
bool split_head_tp_merge_flash16_0ulp(const TpHeadFlashPacket16B* pkt0,
                                      const TpHeadFlashPacket16B* pkt1,
                                      const TpHeadFlashPacket16B* pkt2,
                                      const TpHeadFlashPacket16B* pkt3,
                                      int n_shards, int T, int full_n_vocab,
                                      int32_t* argmax_out, uint32_t* nf_out,
                                      uint32_t* all_masked_out, void* stream,
                                      int32_t fallback_token = 0) noexcept;

/// Master 2/3/4-way Batcher register-only warp bitonic merge of `TpHeadTopk64Packet576B` shards
/// (coherent `ld.global.cv`, zero `.nc`, exact 0.0-ULP): produces sorted Top-64 `(out_ids, out_vals)`,
/// exact `argmax_out[T]`, OR-reduced `nf_out[T*16]`, optional entropy `(p_top1, H_bits)`, and `all_masked_out[T]`.
bool split_head_tp_merge_topk64_4way_0ulp(const TpHeadTopk64Packet576B* pkt0,
                                          const TpHeadTopk64Packet576B* pkt1,
                                          const TpHeadTopk64Packet576B* pkt2,
                                          const TpHeadTopk64Packet576B* pkt3,
                                          int n_shards, int T, int k_stride, int full_n_vocab,
                                          int32_t* out_ids, float* out_vals,
                                          int32_t* argmax_out, uint32_t* nf_out,
                                          void* stream, float* out_entropy_p1 = nullptr,
                                          uint32_t* all_masked_out = nullptr) noexcept;

// =================================================================================================
// 4e. In-Place 16-Row Block-Planar Q6_K (hi4/lo2) Exact 2-Pass Screening & Fenced WC Host Bridge
//     (`STRATA_SPLIT_HEAD_PLANAR_Q6K=1`, `STRATA_SPLIT_HEAD_TP2_WC_BRIDGE=1`, default 0)
// =================================================================================================

/// Pre-allocated per-device CUDA-Graph-safe scratch bundle for 2-pass planar Q6_K screening.
/// Allocated outside capture via `split_head_planar_q6k_prepare`; freed on shard teardown.
struct SplitHeadPlanarQ6kScratch {
    int       device = -1;
    int       shard_rows = 0;
    int       max_t = 0;
    int       n_in = 0;
    int       max_surv = 0;
    int       n_sub_ctas = 0;
    uint32_t* d_has_nonfinite_w = nullptr;   // [1] set during in-place repack if any d_sb is non-finite
    uint32_t* d_x_nonfinite = nullptr;       // [max_t]
    float*    d_xs16 = nullptr;              // [max_t, nsb * 16]
    float*    d_xa16 = nullptr;              // [max_t, nsb * 16]
    uint16_t* d_row_hi_f16 = nullptr;        // [max_t, shard_rows] L2-resident rounded-UP FP16 upper bounds
    void*     d_sub_lo = nullptr;            // [max_t, n_sub_ctas, 64] int2 (Pass-1 lo Top-64 / Best-1)
    float*    d_tau = nullptr;               // [max_t] sound pruning threshold
    int32_t*  d_surv_rows = nullptr;         // [max_t, max_surv] compacted surviving local row IDs
    uint32_t* d_surv_count = nullptr;        // [max_t]
    uint32_t* d_overflow = nullptr;          // [max_t] (1 iff surviving > max_surv -> exact 1-pass fallback)
    void*     d_pass2_cand = nullptr;        // [max_t, 64, 64] int2 (Pass-2 CTA reduction slots)
    TpHeadFlashPacket16B* d_pass2_pkt16 = nullptr; // [max_t, 64] Pass-2 FlashSampling CTA slots
    uint32_t* d_pass2_nf = nullptr;          // [max_t, 16]
};

/// In-place repack of `[rows, (n_in/256)*210]` AoS Q6_K device weights into 16-row block-planar
/// `hi4/lo2` layout (+0.00 MiB VRAM). Writes 1 to `*d_has_nonfinite_w` if any superblock scale is non-finite.
bool split_head_planar_q6k_repack_inplace(void* d_weights, int n_in, int rows,
                                          uint32_t* d_has_nonfinite_w, void* stream) noexcept;

/// Gather `n_rows` local row IDs from planar Q6_K device weights directly back into exact AoS GGUF
/// `Q6_K` rows (`memcmp == 0` bit-identical round-trip for draft vocabulary construction).
bool split_head_planar_q6k_gather_rows(const void* d_planar_weights, int n_in, int total_rows,
                                       const int32_t* d_local_ids, int64_t n_rows,
                                       uint8_t* d_aos_out, void* stream) noexcept;

/// Allocate & configure per-shard planar Q6_K screening scratch on current CUDA device (outside capture).
bool split_head_planar_q6k_alloc_scratch(SplitHeadPlanarQ6kScratch& sc, int device,
                                         int n_in, int shard_rows, int max_t) noexcept;
void split_head_planar_q6k_free_scratch(SplitHeadPlanarQ6kScratch& sc) noexcept;

/// Exact 0.0-ULP 1-pass full-vocab `[T, shard_rows]` FP32 logit materialization from planar Q6_K weights.
bool split_head_planar_q6k_materialize_logits(const void* d_planar_weights, const void* xq,
                                              float* out_logits, int n_in, int shard_rows,
                                              int T, void* stream) noexcept;

/// Exact 0.0-ULP 2-pass screened planar Q6_K Top-64 (`T <= 16` 2-pass, `T > 16` or overflow exact 1-pass):
/// writes sorted `[T]` `TpHeadTopk64Packet576B` directly into `out_pkt` (or single-GPU `cand_half` + `nf_half`).
bool split_head_planar_q6k_screen_topk64(const void* d_planar_weights, const void* xq,
                                         SplitHeadPlanarQ6kScratch& sc,
                                         TpHeadTopk64Packet576B* out_pkt,
                                         int n_in, int shard_rows, int vocab_offset,
                                         int T, void* stream, int full_n_vocab,
                                         const Topk64PenaltyTable* pen_table = nullptr,
                                         int pen_row_offset = 0,
                                         const Topk64GrammarMaskTable* grammar_table = nullptr) noexcept;

/// Exact 0.0-ULP 2-pass screened planar Q6_K FlashSampling / Greedy (`16 B/row` `TpHeadFlashPacket16B`).
bool split_head_planar_q6k_screen_flash16(const void* d_planar_weights, const void* xq,
                                          SplitHeadPlanarQ6kScratch& sc,
                                          TpHeadFlashPacket16B* out_pkt,
                                          int n_in, int shard_rows, int vocab_offset,
                                          int T, void* stream, int full_n_vocab,
                                          const Topk64FlashRowParams* flash_params,
                                          int row_offset = 0,
                                          const Topk64PenaltyTable* pen_table = nullptr,
                                          const Topk64GrammarMaskTable* grammar_table = nullptr) noexcept;

/// 64-byte cacheline-padded coherent (NON-WC) directional epoch flag for `STRATA_SPLIT_HEAD_TP2_WC_BRIDGE=1`.
struct alignas(64) SplitHeadWcDirFlag {
    uint32_t seq = 0u;
    uint32_t _pad[15] = {};
};
static_assert(sizeof(SplitHeadWcDirFlag) == 64 && alignof(SplitHeadWcDirFlag) == 64,
              "SplitHeadWcDirFlag must be 64 B cacheline-aligned");

/// Streaming WC push (`st.global.cs.v4.u32`) + `__syncthreads()` + in-graph monotonic `*d_tx_epoch`
/// bump + `__threadfence_system()` + `st.release.sys.global.u32` to 1..3 coherent peer flags.
bool split_head_wc_push_u4_agx(const void* d_src, void* m_wc_dst, size_t bytes,
                               uint32_t* d_tx_epoch,
                               uint32_t* m_flag0, uint32_t* m_flag1, uint32_t* m_flag2,
                               void* stream) noexcept;

/// Relaxed-poll-single-acquire wait on coherent `m_flag` (bounded by `%globaltimer` + `m_abort_flag`)
/// + mandatory 1-shot coalesced VRAM pull via `ld.global.cv.v4.u32` -> cache-allocating `st.global.v4.u32`.
bool split_head_wc_wait_and_pull_u4_agx(void* m_wc_src, void* d_dst, size_t bytes,
                                        uint32_t* d_rx_epoch, const uint32_t* m_flag,
                                        const uint32_t* m_abort_flag, uint32_t* m_fault_flag,
                                        uint64_t timeout_ns, void* stream) noexcept;

// =================================================================================================
// 5. Distributed Per-GPU BF16 PLE Hot VRAM + Host-UVA Hybrid Cache Kernels
// =================================================================================================

inline constexpr uint32_t kPleVramMaxShards = 8u;
inline constexpr uint32_t kPleVramBuckets   = 64u;

struct PleVramShardDev {
    const uint32_t* tag4 = nullptr;        // [N_sets] packed 4x uint8 quotient tags (0xFF = empty)
    const uint8_t*  vram_pool = nullptr;   // [4 * N_sets * rb_dev] GDDR6X hot rows on this GPU
    uint32_t        set_mask = 0;          // N_sets - 1 (valid when is_pow2 == 1)
    uint32_t        log2_sets = 0;         // power-of-2 set count exponent (valid when is_pow2 == 1)
    uint32_t        n_sets = 0;            // Exact set count (power-of-two or arbitrary via PleFastDiv32)
    uint32_t        div_m = 0;             // Granlund-Montgomery multiplier for n_sets
    uint32_t        div_sh = 0;            // Granlund-Montgomery shift for n_sets
    int             device = -1;           // CUDA device owning this shard
    uint8_t         p2p_readable = 0;      // 1 if executing GPU can read this shard directly (local or P2P)
    uint8_t         is_pow2 = 1;           // 1 = fast mask/shift; 0 = Granlund-Montgomery fast divmod
};

struct PleVramDevDesc {
    const uint32_t* tag4 = nullptr;        // Primary/local shard [N_sets] (compat for n_shards <= 1)
    const uint8_t*  vram_pool = nullptr;   // Primary/local shard [4 * N_sets * rb_dev]
    const uint8_t*  host_uva_ple = nullptr;// [n_rows * rb_host] cudaHostRegisterMapped host RAM
    uint32_t*       miss_ring = nullptr;   // [65536] mapped pinned host ring (optional)
    uint32_t*       miss_head = nullptr;   // [1] GPU-VRAM monotonic atomic counter
    uint32_t        set_mask = 0;
    uint32_t        log2_sets = 0;
    uint32_t        n_sets = 0;
    uint32_t        div_m = 0;
    uint32_t        div_sh = 0;
    uint64_t        n_rows = 0;
    uint32_t        rb_dev = 0;            // BF16: head_dim*2 (256 for q4_lite), Q8_0: align16(head_dim + 2)
    uint32_t        rb_host = 0;
    uint32_t        head_dim = 0;          // PLE_HEAD_DIM (128 for q4_lite, 160 for flash_next)
    uint8_t         fmt = 0;               // 0 = BF16, 1 = Q8_0
    uint8_t         n_shards = 1;          // 1 = local-only; 2..8 = distributed per-GPU shards
    uint8_t         shard_pow2 = 0;        // log2(n_shards) when power-of-two, else 0 (use modulo)
    uint8_t         is_pow2 = 1;           // Primary shard pow2 flag (compat for n_shards <= 1)
    uint8_t         weighted_sharding = 0; // 0 = legacy r % n_shards; 1 = 64-bucket capacity-proportional bijection
    uint8_t         shard_weight[kPleVramMaxShards] = {};  // Buckets owned by shard s (sum == 64)
    uint8_t         bucket_shard[kPleVramBuckets] = {};    // (r & 63) -> owning shard in [0, n_shards)
    uint8_t         bucket_rank[kPleVramBuckets] = {};     // (r & 63) -> monotonic ordinal in [0, shard_weight[s])
    PleVramShardDev shards[kPleVramMaxShards] = {};
};

void ple_gather_hybrid_vram_uva_agx(const uint32_t* row_ids, int64_t n_total_rows,
                                    const PleVramDevDesc& cache, float* out_fp32, void* stream) noexcept;

void ple_install_promoted_agx(const uint8_t* d_prom_rows, const uint32_t* d_prom_set,
                              const uint8_t* d_prom_way, const uint32_t* d_prom_tag4,
                              uint8_t* d_vram_pool, uint32_t* d_tag4,
                              uint32_t rb_dev, uint32_t count, void* stream) noexcept;

// =================================================================================================
// 6. Static PEFT LoRA Merge (310/310) + Exact Per-Request Scale / Vision (scale=0.0) Delta Kernel
// =================================================================================================

/// Static in-place merge of W + (scale * B @ A) into Q8_0 or BF16 resident stage weights.
bool lora_static_merge_q8_agx(void* d_q8_weight, const void* d_bf16_src_opt,
                              const float* d_a, const float* d_b_eff,
                              int in_dim, int out_dim, int rank, void* stream) noexcept;

bool lora_static_merge_bf16_agx(void* d_bf16_weight, const float* d_a, const float* d_b_eff,
                                int in_dim, int out_dim, int rank, void* stream) noexcept;

/// Exact low-rank runtime delta `y += delta_scale * (B_eff @ (A @ x))` on FP32/BF16 output `y`.
/// Used for per-request `lora_scale` overrides:
///   - On text turns at default scale (`delta_scale == 0.0f`): ZERO launches, 0% throughput tax.
///   - On multimodal vision turns (`req_scale == 0.0f`, `delta_scale == -1.0f` when weights are
///     static-merged at default scale, OR exact unmerged base restore): cancels merged LoRA cleanly.
bool lora_apply_delta_agx(const float* d_x_fp32, float* d_y_fp32,
                          const float* d_a, const float* d_b_eff, float* d_mid_scratch,
                          int n_tokens, int in_dim, int out_dim, int rank,
                          float delta_scale, void* stream) noexcept;

// =================================================================================================
// 7. Non-ECC GDDR6X VRAM Integrity Guard (Layers 1 & 2 — Quiescent IEEE-CRC32, Canary Pages, NaN)
// =================================================================================================

/// Batched vectorized uint4 warp-reduced GPU IEEE-CRC32 across immutable dense/LoRA weight slabs.
bool vram_crc32_slabs_batch_agx(const strata::agx::VramCtaSlabWork* d_works, int n_works,
                                const strata::agx::VramCrc32Tables* d_tables, uint32_t* m_partials,
                                void* stream) noexcept;

/// Initialize a 4 MiB walking-bit / checkerboard / March canary page on the current GPU.
bool vram_canary_page_init_agx(void* d_page, size_t page_bytes, uint32_t seed_salt, void* stream) noexcept;

/// Verify a 4 MiB canary page (simultaneous exact IEEE-CRC32 + bit-exact XOR diff mask capture).
bool vram_canary_page_verify_agx(const void* d_page, size_t page_bytes, uint32_t seed_salt,
                                 const strata::agx::VramCrc32Tables* d_tables, uint32_t* m_partials,
                                 int n_ctas, strata::agx::VramCanaryPageCheck* m_check, void* stream) noexcept;

/// Fast CUDA-Graph-capturable vectorized float4 IEEE-754 NaN/Inf scan over stage hidden/logit outputs.
bool vram_stage_nonfinite_scan_agx(const float* d_buf_a, uint32_t n_a,
                                   const float* d_buf_b, uint32_t n_b,
                                   strata::agx::VramStageNfBlockOut* m_out_blocks, void* stream) noexcept;

// =================================================================================================
// 8. QSA/GDN/HC Sidecars: By-Value Q4_0 KV Batch Append, TILES4 Fused GDN Norm, K_GRP=128 Cache & HC TC
// =================================================================================================

constexpr int kQsaQ4AppendBatchMax = 32;

/// CUDA-Graph-safe by-value descriptor for single-launch multi-slot Q4_0 KV append (<= 772 B).
struct QsaQ4AppendBatchAgx {
    uint8_t*       k_q4[kQsaQ4AppendBatchMax] = {};
    uint8_t*       v_q4[kQsaQ4AppendBatchMax] = {};
    const int32_t* page_table[kQsaQ4AppendBatchMax] = {};
    int            n_tokens = 0;
};

/// Single-launch 0-ULP by-value multi-slot Q4_0 KV append (memcmp == 0 vs kv_append_q4_step).
bool try_kv_append_q4_groups_agx(const QsaQ4AppendBatchAgx& batch,
                                 const int32_t* steps, int step_stride,
                                 const float* kcur, const float* vcur, int cur_stride,
                                 int kv_heads, int head_dim, int page_size,
                                 void* stream) noexcept;

/// L2-resident superblock token stride for deadlock-free TILES4 fused GDN TC norm (512 on sm_89, 256 on sm_86).
int64_t gdn_tc_tiles4_step_agx(int dev) noexcept;

/// Deadlock-free Last-Tile-Wins NTL in {2,4,8} (default 4) GDN Tensor Core scan with fused gdn_out_norm.
bool try_gdn_tc_scan_8c_fused_norm_agx(float* state, const float* h,
                                       const uint16_t* ti, const float* te, const void* sc_float4,
                                       const uint16_t* kq, const uint16_t* pi,
                                       float* y_l2_scratch, const float* z, const float* gamma, float eps,
                                       uint16_t* y16, int64_t ld16, bool out_bf16,
                                       int64_t t0, int nch, int64_t T, int np, void* stream,
                                       int ntl = 4) noexcept;

/// Cached K_GRP=128 single-head INT8 TC dispatch (accepts pre-quantized persistent W_i8 + sw from dev_cache).
bool try_gdn_ssm_out_kgrp128_imma_prequant_agx(const uint16_t* x_f16, const uint16_t* x_bf16,
                                               const int8_t* w_i8, const float* sw,
                                               float* y_f32, int64_t T, int64_t N, int64_t K,
                                               int64_t ldx, int64_t ldy, float beta,
                                               void* scratch, size_t scratch_bytes, void* stream) noexcept;

/// Quantize dequantized FP16 weight [N, K] into per-K_GRP=128 (w_i8, sw) for persistent Ampere weight caching.
bool gdn_kgrp128_quantize_w_f16_agx(const uint16_t* w_f16, int8_t* w_i8, float* sw,
                                    int64_t N, int64_t K, void* stream) noexcept;

/// Prefill HC down-projection + fused SiLU -> BF16 lo16 dispatcher (STRATA_PF_HC_DOWN_SILU_BF16 / STRATA_PF_HC_IMMA).
bool try_pf_hc_down_silu_agx(const uint16_t* xn16, int64_t ldx,
                             const void* wd_bf16, const void* wd_hc_q8, bool wd_is_bf16,
                             uint16_t* lo16, int64_t T, int64_t D, int64_t LR, void* stream) noexcept;

/// Direct standalone entrypoints for GPU parity tests (bypass env flags).
bool try_pf_hc_down_silu_bf16_direct_agx(const uint16_t* xn16, int64_t ldx, const uint16_t* wd_bf16,
                                         uint16_t* lo16, int64_t T, int64_t D, int64_t LR, void* stream) noexcept;
bool try_pf_hc_down_silu_q8_imma_direct_agx(const uint16_t* xn16, int64_t ldx, const void* wd_raw,
                                            int w_layout, uint16_t* lo16, int64_t T, int64_t D, int64_t LR,
                                            void* stream) noexcept;

/// Producer-fused prefill HC up-projection + residual mix -> BF16/FP16 + canonical 80B Q8_1 Xa (`STRATA_PF_HC_UPMIX_Q8=1`).
bool try_pf_hc_upmix_q8_direct_agx(const uint16_t* lo16, const uint16_t* wu_bf16,
                                   const float* R, const float* grs, const float* w_norm,
                                   float* mixed_f32, uint16_t* mixed_bf, uint16_t* mixed_h,
                                   uint8_t* xq_q8_1, int64_t T, int64_t N, int64_t HC, int64_t LR,
                                   void* stream) noexcept;
bool try_pf_hc_upmix_q8_agx(const uint16_t* lo16, const uint16_t* wu_bf16,
                            const float* R, const float* grs, const float* w_norm,
                            float* mixed_f32, uint16_t* mixed_bf, uint16_t* mixed_h,
                            uint8_t* xq_q8_1, int64_t T, int64_t N, int64_t HC, int64_t LR,
                            void* stream) noexcept;

// =================================================================================================
// 9. Piped Verify MoE Routing Truncation, Sparse QSA MTP Index Reuse & Deferred GPU Multi-EOS Check
// =================================================================================================

inline constexpr int kMoeTruncMaxRows          = 64;
inline constexpr int kMoeTruncMaxSlots         = 32;
inline constexpr int kMtpQsaReuseHalfInts      = 2064;
inline constexpr int kMtpQsaReuseTotalInts     = 4128;  ///< 2x2064 (16 KiB): [0..2063] read-only staged, [2064..4127] mutable cache
inline constexpr int kMtpQsaReuseCacheOff      = 2064;  ///< Mutable compacted selection starts at d_qsa_sel_[2064]
inline constexpr int kMtpQsaReuseCap           = 2059;  ///< 512*4 + 3 boundary + 8 appended drafts inside mutable half
inline constexpr int kMtpQsaReuseCountIdx      = 4127;  ///< Tail slot of 4128-int d_qsa_sel_ (active count or -1 dense sentinel)
inline constexpr int kMtpQsaReuseDenseSentinel = -1;
inline constexpr int kDeferredEosMaxStopIds    = 16;

struct alignas(64) VerifyMoeTruncDesc {
    float    draft_prob[kMoeTruncMaxRows];
    int16_t  slot_first[kMoeTruncMaxSlots];
    int16_t  slot_len[kMoeTruncMaxSlots];
    int16_t  slot_real_len[kMoeTruncMaxSlots];
    float    tau;
    int32_t  n_slots;
    int32_t  total_rows;
    int32_t  has_pad_rows;
    uint32_t pad[12];
};
static_assert(sizeof(VerifyMoeTruncDesc) == 512, "VerifyMoeTruncDesc must be 8 cache lines (512 B)");

struct alignas(64) DeferredGpuEosState {
    int32_t  eos_ids[kDeferredEosMaxStopIds];
    int32_t  n_eos;
    uint32_t overflow_flag;
    uint32_t eos_hit_flag;
    uint32_t eos_row_mask;
    uint64_t armed_seq;
    uint64_t packed_seq_flag;
    uint32_t pad[8];
};
static_assert(sizeof(DeferredGpuEosState) == 128, "DeferredGpuEosState must be 2 cache lines (128 B)");

/// Single-CTA 0-reg-spill in-graph MoE routing truncation mask (`STRATA_VERIFY_MOE_TRUNC_TAU > 0`):
/// copies `expert_ids[active_len - 1][0..K-1]` onto cut rows `t >= active_len` (`active_len >= 2`),
/// preserving 0-ULP bitwise identity on anchor & kept rows while letting resident_plan skip cut experts.
/// Uses coherent `ld.global.cv` reads on mapped `m_desc` (zero `LDG.E.CONSTANT` stale L1 across graph replays).
bool try_piped_moe_trunc_mask_agx(VerifyMoeTruncDesc* m_desc,
                                  int32_t* expert_ids,
                                  int tb,
                                  int n_rows,
                                  int k_experts,
                                  void* stream) noexcept;

/// Step-0 initialization for sparse QSA index reuse across MTP draft chains (`STRATA_MTP_REUSE_QSA_INDEX=1`).
/// Reads immutable verifier selection from `d_qsa_sel[0..2063]`, writes compacted selection into disjoint
/// `d_qsa_sel[2064..4127]` (0 WAR hazards for `n_rows > 1`), and preserves dense sentinel `-1` selecting the
/// most recent `min(avail, eff_win, ids_stride)` tokens `[n_kv - dense_n .. n_kv - 1]`.
bool try_mtp_qsa_sparse_reuse_init_agx(int32_t* steps,
                                       int n_rows,
                                       int32_t* d_qsa_sel,
                                       int max_sparse,
                                       int local_win,
                                       int eff_win,
                                       int32_t* ident_out,
                                       int64_t ids_stride,
                                       int32_t* floor_cell,
                                       void* stream) noexcept;

/// Draft-step `j >= 1` (steps `2..d`) append for sparse QSA index reuse: appends only the newly
/// drafted position into `d_qsa_sel[2064 + cnt++]` with full duplicate suppression, `< 2059` & `< cap` bounds,
/// and dense-sentinel preservation selecting the most recent `min(avail, eff_win, ids_stride)` tokens.
bool try_mtp_qsa_sparse_reuse_append_agx(int32_t* steps,
                                         int32_t* d_qsa_sel,
                                         int eff_win,
                                         int32_t* ident_out,
                                         int64_t ids_stride,
                                         int32_t* floor_cell,
                                         void* stream) noexcept;

/// Single-warp 0-reg-spill GPU multi-EOS check (`STRATA_DEFERRED_GPU_EOS=1`): compares `d_out_toks[0..n_rows)`
/// against `m_state->eos_ids[0..n_eos)` via coherent `ld.global.cv` and publishes `(armed_seq << 1) | any_eos`
/// with `__threadfence_system()`.
bool try_deferred_gpu_eos_check_agx(int32_t* d_out_toks,
                                    int n_rows,
                                    DeferredGpuEosState* m_state,
                                    void* stream) noexcept;

/// Single-warp 0-reg-spill CUDA 12.4+ conditional graph gate (`STRATA_MTP_FULL_CHAIN_GRAPH=1`):
/// coherently loads portable mapped `m_all_matched` via `ld.global.cv.u32` (0 `LDG.*CONSTANT`, 0 B ptxas reg-spills)
/// and sets `cudaGraphSetConditional(cond_handle, all_matched == 0u ? 1u : 0u)`.
bool mtp_full_chain_cond_graph_supported_agx() noexcept;
bool try_mtp_full_chain_cond_gate_agx(const uint32_t* m_all_matched,
                                      unsigned long long cond_handle_raw,
                                      void* stream) noexcept;

// =================================================================================================
// 10. Vectorized QSA/GDN/HC Decode, Prefill mHC RMSNorm-Reorder, Producer-Epilogue I8 & Commit Mega
// =================================================================================================

/// Zero-barrier 512*G-CTA grouped GDN decode recurrence + st.global.cs.f32 commit (`STRATA_GDN_GROUPS_W64_CS=1`).
bool try_gdn_step_norm_groups_w64_cs_agx(const strata::kernels::GdnGroups& groups, const float* h,
                                         int conv_channels, const float* gate, const float* beta,
                                         const float* z, const float* gamma, float eps, float* y,
                                         int h_k, int h_v, bool commit, void* stream,
                                         bool state_only, void* xq_out) noexcept;
bool gdn_step_norm_groups_w64_cs_direct_agx(const strata::kernels::GdnGroups& groups, const float* h,
                                            int conv_channels, const float* gate, const float* beta,
                                            const float* z, const float* gamma, float eps, float* y,
                                            int h_k, int h_v, bool commit, void* stream,
                                            bool state_only, void* xq_out) noexcept;

/// 0-reg-spill 9x LDG.E.128 + lop3.b32 Q4_0 QSA decode chunk kernels (`STRATA_QSA_DEC_Q4_VEC128=1`).
bool try_qsa_decode_chunk_q4_vec128_single_agx(const float* q, const strata::kernels::QsaAttnPools& pools,
                                               const int32_t* ids, const int32_t* steps, int64_t cap,
                                               const strata::kernels::QsaShapes& s, float* scratch,
                                               int64_t n_q, void* stream) noexcept;
bool try_qsa_decode_chunk_q4_vec128_rows_agx(const float* q, const strata::kernels::QsaAttnPoolsRows& rows,
                                             const int32_t* ids, const int32_t* steps, int64_t cap,
                                             const strata::kernels::QsaShapes& s, float* scratch,
                                             int64_t n_q, void* stream) noexcept;
bool try_qsa_decode_chunk_q4_vec128_slots_agx(const float* q, const strata::kernels::QsaAttnSlotPools& pools,
                                              const int32_t* ids, const int32_t* steps, int64_t cap,
                                              const strata::kernels::QsaShapes& s, float* scratch,
                                              int64_t n_q, void* stream) noexcept;
bool try_qsa_decode_chunk_q4_vec128_indirect_agx(const float* q, const strata::kernels::QsaAttnPools* pools_d,
                                                 int kv_mode, bool fp8, const int32_t* ids,
                                                 const int32_t* steps, int64_t cap,
                                                 const strata::kernels::QsaShapes& s, float* scratch,
                                                 int64_t n_q, void* stream) noexcept;
bool qsa_decode_chunk_q4_vec128_single_direct_agx(const float* q, const strata::kernels::QsaAttnPools& pools,
                                                  const int32_t* ids, const int32_t* steps, int64_t cap,
                                                  const strata::kernels::QsaShapes& s, float* scratch,
                                                  int64_t n_q, void* stream) noexcept;
bool qsa_decode_chunk_q4_vec128_rows_direct_agx(const float* q, const strata::kernels::QsaAttnPoolsRows& rows,
                                                const int32_t* ids, const int32_t* steps, int64_t cap,
                                                const strata::kernels::QsaShapes& s, float* scratch,
                                                int64_t n_q, void* stream) noexcept;
bool qsa_decode_chunk_q4_vec128_slots_direct_agx(const float* q, const strata::kernels::QsaAttnSlotPools& pools,
                                                 const int32_t* ids, const int32_t* steps, int64_t cap,
                                                 const strata::kernels::QsaShapes& s, float* scratch,
                                                 int64_t n_q, void* stream) noexcept;
bool qsa_decode_chunk_q4_vec128_indirect_direct_agx(const float* q, const strata::kernels::QsaAttnPools* pools_d,
                                                    int kv_mode, bool fp8, const int32_t* ids,
                                                    const int32_t* steps, int64_t cap,
                                                    const strata::kernels::QsaShapes& s, float* scratch,
                                                    int64_t n_q, void* stream) noexcept;

/// Single-launch fused QSA decode post-QKV kernels (`STRATA_QSA_FUSE_POST_QKV=1`, 0-ULP).
bool try_qsa_fused_q_norm_rope_fwht_agx(const float* qfull, int src_stride, const float* w_norm,
                                        float* qout, int n_rows, int head_dim, int n_rot, float eps,
                                        const strata::kernels::RopeScaling& rs, const int32_t* pos,
                                        bool kv_rot, void* stream) noexcept;
bool try_qsa_fused_kv_norm_rope_fwht_agx(float* kcur, float* vcur, const float* w_knorm,
                                         int n_rows, int head_dim, int n_rot, float eps,
                                         const strata::kernels::RopeScaling& rs, const int32_t* pos_k,
                                         bool kv_rot, bool kv_hybrid, void* stream) noexcept;
bool qsa_fused_q_norm_rope_fwht_direct_agx(const float* qfull, int src_stride, const float* w_norm,
                                           float* qout, int n_rows, int head_dim, int n_rot, float eps,
                                           const strata::kernels::RopeScaling& rs, const int32_t* pos,
                                           bool kv_rot, void* stream) noexcept;
bool qsa_fused_kv_norm_rope_fwht_direct_agx(float* kcur, float* vcur, const float* w_knorm,
                                            int n_rows, int head_dim, int n_rot, float eps,
                                            const strata::kernels::RopeScaling& rs, const int32_t* pos_k,
                                            bool kv_rot, bool kv_hybrid, void* stream) noexcept;

/// Single-weight-read T=9..32 SoA128 wide Hyper-Connection kernels (`STRATA_HC_SOA128_WIDE=1`, 0 B ptxas reg-spills).
bool hc_soa128_wide_enabled_agx() noexcept;
bool try_hc_soa128_wide_agx(const strata::kernels::FusedGrArgs* a, int n_tok, float* xn_scratch,
                            void* stream, bool* used_q8) noexcept;
bool hc_soa128_wide_direct_agx(const strata::kernels::FusedGrArgs* a, int n_tok, float* xn_scratch,
                               void* stream, bool* used_q8) noexcept;

/// Single-launch per-GPU heterogeneous stage commit mega-kernel (`STRATA_FUSE_COMMIT_MEGA=1`, 0-ULP).
constexpr int kCommitMegaMaxRuns = 16;
constexpr int kCommitMegaMaxQsaLayers = 5;
constexpr int kCommitMegaMaxQsaEntries = 40;

struct CommitMegaRunDesc {
    float*         gdn_state_base = nullptr;  // Stage first owned GDN layer state ptr for this slot
    void*          gdn_deltalog_ring_base = nullptr;  // Optional DeltaLog Split-4 ring base (Range C 4B commit)
    int32_t*       commit_dst = nullptr;      // Device commitb/commitd row for this slot
    const int32_t* commit_src = nullptr;      // Mapped host m_commitb/m_commitd row (read directly + mirrored)
    float*         ple_hist_dst = nullptr;    // Optional slot PLE history dst (nullptr if !has_ple)
    int32_t        first = 0;                 // First row index inside batch/deferred slice
    int32_t        ntok = 0;                  // Row count for this slot run
    int32_t        ple_row_off = 0;           // hbase + first offset in dc_hist
    int32_t        _pad = 0;
};

struct CommitMegaQsaEntry {
    float*         tail = nullptr;
    float*         dead = nullptr;
    float*         pooled = nullptr;
    int32_t*       block_pos = nullptr;
    const int32_t* page_table = nullptr;
    const float*   tail_src = nullptr;
    int32_t        total_pages = 0;
    int32_t        max_cells = 0;
    int16_t        qsa_layer = 0;             // Local stage QSA index in [0, n_qsa)
    int16_t        run_idx = 0;               // Slot run index in [0, n_runs)
};

struct alignas(16) CommitMegaParamAgx {
    CommitMegaRunDesc  runs[kCommitMegaMaxRuns];
    CommitMegaQsaEntry qsa[kCommitMegaMaxQsaEntries];
    const float*       qsa_wikn[kCommitMegaMaxQsaLayers];
    const float*       qkv_base = nullptr;    // Stage-local qkv base (already offset to stage g0 + hbase)
    const float*       h_base = nullptr;      // Stage-local h base
    const float*       gate_base = nullptr;   // Stage-local gate base
    const float*       beta_base = nullptr;   // Stage-local beta base
    const float*       idx_raw_base = nullptr;// Stage-local idx_raw base (already offset to stage q0 + hbase)
    const float*       ple_hist_src = nullptr;// Optional dc_hist base (nullptr if !has_ple)
    uint64_t           gdn_floats = 0;        // Float stride between consecutive GDN layers in session state
    uint64_t           gdn_conv_off = 0;      // Float offset of conv history inside each GDN layer state
    int64_t            gdn_layer_rows = 0;    // Row stride between consecutive GDN layers in qkv/h/gate/beta (MT or dc_rows)
    int64_t            qsa_layer_rows = 0;    // Row stride between consecutive QSA layers in idx_raw (MT or dc_rows)
    int64_t            commit_stride = 0;     // CB = 2 + max_t
    int64_t            idx_block = 0;         // QsaShapes::idx_block
    int64_t            idx_key_dim = 0;       // ID
    int64_t            idx_rot_dim = 0;       // QsaShapes::idx_rot
    int64_t            page_size = 0;         // QsaShapes::page_size
    int64_t            ple_hist_floats = 0;   // HS = NG_HIST * NG_HC_DIM
    float              eps = 1e-6f;
    float              rope_freq_base = 1e7f;
    float              rope_freq_scale = 1.0f;
    float              rope_corr_low = 0.0f;
    float              rope_corr_high = 0.0f;
    float              rope_ext_factor = 0.0f;
    float              rope_attn_factor = 1.0f;
    int32_t            conv_channels = 0;
    int32_t            h_k = 0;
    int32_t            h_v = 0;
    int32_t            n_runs = 0;
    int32_t            n_gdn = 0;
    int32_t            n_qsa = 0;
    int32_t            n_qsa_entries = 0;
    int32_t            has_ple = 0;
    int32_t            mirror_commit = 1;
    int32_t            gdn_deltalog_mode = 0;     // 0=dense GDN commit, 1=DeltaLog Split-4 4-byte ring-pointer commit
    int32_t            gdn_deltalog_ring_m = 0;   // Ring depth M (=8 when gdn_deltalog_mode==1)
};
static_assert(sizeof(CommitMegaParamAgx) <= 3840, "CommitMegaParamAgx must fit CUDA constant param bank");

bool try_commit_mega_stage_agx(const CommitMegaParamAgx& param, void* stream) noexcept;
bool commit_mega_stage_direct_agx(const CommitMegaParamAgx& param, void* stream) noexcept;

/// Prefill 4-stream load-folded mHC RMSNorm-reorder (`STRATA_PF_MHC_RMSNORM_REORDER=1`, skips m.xn16).
bool try_pf_hc_rmsnorm_reorder_down_silu_inj_agx(const float* R, float* grs, const float* w_norm,
                                                 const uint16_t* w_down_bf16, const uint16_t* w_inj_bf16,
                                                 uint16_t* lo16, float* inj_out,
                                                 int64_t T, int64_t N, int64_t HC, int64_t LR,
                                                 float eps, bool need_grs, void* stream) noexcept;
bool pf_hc_rmsnorm_reorder_down_silu_inj_direct_agx(const float* R, float* grs, const float* w_norm,
                                                    const uint16_t* w_down_bf16, const uint16_t* w_inj_bf16,
                                                    uint16_t* lo16, float* inj_out,
                                                    int64_t T, int64_t N, int64_t HC, int64_t LR,
                                                    float eps, bool need_grs, void* stream) noexcept;
bool try_pf_hc_write_rs_only_agx(float* R, const float* bo, const float* inj, int64_t inj_ld,
                                 const float* w_norm_next, float eps, float* grs,
                                 int64_t T, int64_t N, int64_t HC, void* stream) noexcept;
bool pf_hc_write_rs_only_direct_agx(float* R, const float* bo, const float* inj, int64_t inj_ld,
                                    const float* w_norm_next, float eps, float* grs,
                                    int64_t T, int64_t N, int64_t HC, void* stream) noexcept;
bool try_pf_hc_combine_write_rs_only_agx(float* R, const void* dm, bool dm_is_f16,
                                         const int32_t* slot_dev, const float* w,
                                         const float* shared, const float* sg,
                                         const float* inj, int64_t inj_ld,
                                         float eps, float* grs,
                                         int64_t T, int64_t N, int64_t HC, int64_t K,
                                         void* stream) noexcept;
bool pf_hc_combine_write_rs_only_direct_agx(float* R, const void* dm, bool dm_is_f16,
                                            const int32_t* slot_dev, const float* w,
                                            const float* shared, const float* sg,
                                            const float* inj, int64_t inj_ld,
                                            float eps, float* grs,
                                            int64_t T, int64_t N, int64_t HC, int64_t K,
                                            void* stream) noexcept;

/// Prefill fused GDN out-norm -> W8A8 (X_i8, X_sc) epilogue + clamped FP16 y reader (`STRATA_GDN_Y_F16_NORM_I8=1`).
bool try_pf_gdn_out_norm_i8_agx(const float* y_f32, const uint16_t* y_f16, const float* z,
                                const float* gamma, float eps, uint16_t* y16_opt, int64_t ld16,
                                int64_t T, int hv, int head_dim, bool write_y16, void* stream) noexcept;
bool pf_gdn_out_norm_i8_direct_agx(const float* y_f32, const uint16_t* y_f16, const float* z,
                                   const float* gamma, float eps, uint16_t* y16_opt, int64_t ld16,
                                   int8_t* x_i8_out, float* x_sc_out,
                                   int64_t T, int hv, int head_dim, bool write_y16, void* stream) noexcept;
bool pf_lookup_prequant_i8_agx(const void* x_key, int64_t T, int64_t K, void* stream,
                               const int8_t** out_x_i8, const float** out_x_sc) noexcept;
void pf_invalidate_prequant_i8_agx(void* stream) noexcept;
bool try_pf_gdn_prequant_ssm_out_agx(const void* x_key, int ggml_type, const void* w_blocks,
                                     float* y_out, int64_t T, int64_t N, int64_t K,
                                     void* stream) noexcept;

// =================================================================================================
// 11. 0-ULP Static [wd;wi] [264, 8192] Cat-GEMM, Fused Cat-SiLU-Split & Fused Stage-Exit BF16 Pack
// =================================================================================================

/// Build or fetch per-device cached static BF16 matrix `[wd; wi; 4 zero pad rows]` of shape
/// `[LR + HC + 4, D]` = `[264, 8192]` (8-row aligned, LoRA weight-epoch validated, >= 600 MiB VRAM floor).
/// Returns nullptr if allocation is skipped/failed, stream is capturing, or geometry does not match.
const uint16_t* pf_hc_cat_wdwi_get_cached_agx(const uint16_t* wd_bf16,
                                              const uint16_t* wi_bf16,
                                              int64_t LR,
                                              int64_t HC,
                                              int64_t D,
                                              void* stream) noexcept;

/// Build `[wd; wi; 4 zero pad rows]` directly into caller-owned device buffer `dst_cat` (`[LR+HC+4, D]`).
bool pf_hc_cat_wdwi_build_direct_agx(const uint16_t* wd_bf16,
                                     const uint16_t* wi_bf16,
                                     uint16_t* dst_cat,
                                     int64_t LR,
                                     int64_t HC,
                                     int64_t D,
                                     void* stream) noexcept;

/// Free cached `[wd; wi]` BF16 matrices on `dev` (`dev < 0` clears all devices; intended for tests/epoch reset).
void pf_hc_cat_wdwi_clear_cache_agx(int dev = -1) noexcept;

/// Bitwise 0-ULP GPU comparator for `[T, cat_ld=264]` cat-GEMM output vs separate `lo_ref [T, 256]`
/// and `inj_ref [T, 4]`. Returns true iff GPU comparison ran cleanly, writing mismatch count into `out_diffs`.
bool pf_hc_cat_compare_0ulp_agx(const float* cat_out,
                                int64_t cat_ld,
                                const float* lo_ref,
                                const float* inj_ref,
                                int64_t T,
                                int64_t LR,
                                int64_t HC,
                                uint32_t& out_diffs,
                                void* stream) noexcept;

/// Query/record per-(device, T, ldx, weight_epoch) 0-ULP parity decision for `[wd; wi]` Cat-GEMM.
/// Returns: 1 = verified 0-ULP pass, 0 = verified fail (fallback to separate wd/wi), -1 = not probed yet.
int pf_hc_cat_wdwi_parity_lookup_agx(int dev, int64_t T, int64_t ldx) noexcept;
void pf_hc_cat_wdwi_parity_store_agx(int dev, int64_t T, int64_t ldx, bool passed) noexcept;
void pf_hc_cat_wdwi_parity_reset_agx(int dev = -1) noexcept;

/// 0-ULP fused Cat-SiLU-Split (`cat_out [T, cat_ld]` -> `lo16 [T, LR] = bf16(silu(x/HC))` +
/// `inj_out [T, inj_ld] = cat_out[:, LR..LR+HC)`). Bit-exact to `gr_silu` + copy (`0 B` spills).
bool try_pf_hc_cat_silu_split_agx(const float* cat_out,
                                  int64_t cat_ld,
                                  uint16_t* lo16,
                                  float* inj_out,
                                  int64_t inj_ld,
                                  int64_t T,
                                  int64_t LR,
                                  int64_t HC,
                                  void* stream) noexcept;

/// 0-ULP fused stage-exit `gr_write` + BF16 handoff pack (`R[t,c,d] += bo[t,d]*2*sigm(inj[t,c]/HC)`
/// AND `dst_bf16[t,c,d] = bf16_rn(R[t,c,d])` in one pass, `0 B` spills).
bool try_gr_write_and_pack_bf16_agx(float* R,
                                    const float* bo,
                                    const float* inj,
                                    int64_t inj_ld,
                                    uint16_t* dst_bf16,
                                    int64_t T,
                                    int64_t N,
                                    int64_t HC,
                                    void* stream) noexcept;

/// 0-ULP cuBLASLt strip-matched BF16->FP32 GEMM (`hc_strip_lt_agx.cu`): runs slice height `Ts`
/// using a verified 0-ULP algorithm matching monolithic `cublasGemmEx(T_ref)`'s split-K order.
void destroy_pf_hc_strip_lt_state_agx(void*& state) noexcept;
bool pf_hc_strip_lt_supported_agx(void* state,
                                  int64_t T_ref,
                                  int64_t strip_t,
                                  int64_t N,
                                  int64_t K,
                                  int64_t ldy,
                                  int64_t ldx,
                                  size_t ws_bytes,
                                  void* stream) noexcept;
bool try_pf_hc_strip_bf16_lt_agx(void*& state,
                                 void* ws,
                                 size_t ws_bytes,
                                 void* stream,
                                 const uint16_t* X,
                                 const uint16_t* W,
                                 float* Y,
                                 int64_t Ts,
                                 int64_t N,
                                 int64_t K,
                                 int64_t T_ref,
                                 int64_t strip_t,
                                 int64_t ldy,
                                 int64_t ldx) noexcept;

/// Opt-in 0-ULP hyper-connection upmix (`STRATA_PF_HC_UPMIX_V2=1` 3-stage BM=128 XOR-swizzled
/// 49,152 B / 2 CTAs/SM; `=2` 2-stage BM=64 XOR-swizzled 24,576 B / 4 CTAs/SM): direct-L2
/// `__ldg(float2*)` R reads (no sR SMEM staging or 4x epilogue barriers) + finite-guarded
/// `cvt.rn.bf16x2.f32`. Returns false immediately when unset/0 or unsupported.
bool try_hc_upmix_direct_l2_agx(const uint16_t* lo16,
                                const uint16_t* w_up,
                                const void* R_raw,
                                const float* rs,
                                const float* w_norm,
                                float* mixed,
                                uint16_t* mixed16,
                                uint16_t* mixed_h,
                                int64_t T,
                                void* stream,
                                bool r16,
                                bool act_f16) noexcept;

}  // namespace strata::agx::cuda
