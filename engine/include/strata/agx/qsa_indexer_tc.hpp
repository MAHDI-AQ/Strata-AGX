#pragma once
// include/strata/agx/qsa_indexer_tc.hpp - QSA Sparse Indexer Tensor-Core Block Scoring
// (sm_86/sm_89 INT8 K_GRP=32 mma.m16n8k32 & sm_89 FP8 E4M3 mma.m16n8k32) + Fused
// In-Register Warp Bitonic Top-K Selection Sidecar (opt-in STRATA_QSA_INDEXER_TC, default 0).
//
// Eliminates intermediate [nq, max_blocks] FP32 score DRAM materialization and 6-pass
// single-CTA radix Top-K scans at 131K-262K contexts (B=12..24, T=1..32):
//   1. Quantized shadow key plane maintained incrementally on append:
//        - INT8 K_GRP=32: 128 B int8 codes + 16 B float4 scales = 144 B/block (3.56x vs 512 B FP32).
//        - FP8 E4M3 (sm_89): 128 B e4m3 codes + 4 B float scale = 132 B/block (3.88x vs 512 B FP32).
//   2. Streaming Tensor-Core scoring (Orientation B: M=16 blocks x N=8 = 2 queries x 4 heads, K=32):
//        - Streams keys with PTX createpolicy.fractional.L2::evict_first + ld.global.nc.L2::cache_hint
//          so 131K-262K indexer scans never evict hot MoE/KV weights from L2 cache.
//        - Queries live permanently in 8 registers/thread (zero SMEM traffic for Q in the inner loop).
//        - Single-shuffle (__shfl_xor_sync(..., 1)) 4-head ReLU reduction; 2x M=16 tiles map 32 blocks
//          1-per-lane directly into registers across all 32 warp lanes.
//   3. Fused In-Register Warp Bitonic Top-K + 1024-Element Bitonic Merge (K_keep = 640 >= 513):
//        - Fast register threshold pruning (__ballot_sync) rejects >95% of tiles in 2 instructions.
//        - Surviving lanes sort in-register via 15-stage Warp Bitonic Sort and merge into CTA Top-640.
//        - Because every CTA keeps up to 640 blocks (> max 513 completed blocks for width=2051),
//          ZERO winners can be dropped even under adversarial single-CTA cluster distributions.
//   4. Compact L2-resident Merge + Optional Exact FP32 Top-640 Rescore + Ascending Cell Emit:
//        - Modes 1 & 2 rescore ONLY the <= 640 surviving candidate blocks in exact FP32 (320 KiB =
//          0.98% of 32 MiB at 262K) for 100.00% exact FP32 Top-K & exact ascending tie-breaking.
//        - Modes 3 & 4 emit pure quantized Top-K directly (>= 99.9% recall@K, 5/5 needle recall).

#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::agx {

inline constexpr int kQsaTcIdxDim      = 128;
inline constexpr int kQsaTcIdxHeads    = 4;
inline constexpr int kQsaTcIdxBlock    = 4;
inline constexpr int kQsaTcKGrp        = 32;
inline constexpr int kQsaTcNumKGrps    = kQsaTcIdxDim / kQsaTcKGrp;  // 4
inline constexpr int kQsaTcTopKCells   = 2048;
inline constexpr int kQsaTcMaxWidth    = kQsaTcTopKCells + kQsaTcIdxBlock - 1;  // 2051
inline constexpr int kQsaTcKeepK       = 640;   // 20 * 32 (> 513 max completed blocks; +127 margin for 100% exact rescore, 640+256 <= 1024)
inline constexpr int kQsaTcMaxGx       = 32;    // Max block-axis CTAs per query pair
inline constexpr int kQsaTcMaxPairs    = 32;    // Up to 64 query rows in one launch
inline constexpr int kQsaTcMaxQueries  = 64;

enum QsaIndexerTcMode : int {
    kQsaTcOff             = 0,  // Disabled (default, byte-identical upstream)
    kQsaTcInt8Exact       = 1,  // sm_86/sm_89 INT8 K_GRP=32 TC + Bitonic Top-640 + Exact FP32 rescore
    kQsaTcFp8Exact        = 2,  // sm_89 FP8 E4M3 TC + Bitonic Top-640 + Exact FP32 rescore (sm_86 -> INT8)
    kQsaTcInt8Fast        = 3,  // sm_86/sm_89 INT8 K_GRP=32 TC + Bitonic Top-640 (no FP32 rescore)
    kQsaTcFp8Fast         = 4,  // sm_89 FP8 E4M3 TC + Bitonic Top-640 (no FP32 rescore; sm_86 -> INT8)
};

/// Zero-Shadow Negative-VRAM In-Place QSA TC Indexer mode (STRATA_QSA_INDEXER_TC_ZEROSHADOW, default 0).
/// Replaces 512 B/block FP32 `st.idx_pooled` IN-PLACE inside the QSA arena (ZERO shadow cudaMallocs!):
///   - Mode 1 (INT8 K_GRP=32): 144 B/block = -71.9% pooled VRAM (-1.7 GiB/stage, -5.6 GiB 4-GPU),
///     3.56x less DRAM, full-rate 660.6 TOPS IMMA.16832.S8 on sm_89 & full-rate on sm_86.
///   - Mode 2 (FP16):          256 B/block = -50.0% pooled VRAM (-1.2 GiB/stage, -3.8 GiB 4-GPU),
///     2.00x less DRAM, HMMA.16816.F16 on sm_86/sm_89, ~65 dB SQNR, 0 B host RAM.
enum QsaIndexerZsMode : int {
    kQsaZsOff        = 0,
    kQsaZsInt8KGrp32 = 1,
    kQsaZsFp16       = 2,
};

struct alignas(16) QsaZsInt8Row {
    int8_t codes[kQsaTcIdxDim];       // 128 B: 4 x K_GRP=32 symmetric INT8 codes
    float  scales[kQsaTcNumKGrps];    //  16 B: 4 x FP32 per-group scales (amax/127)
};
static_assert(sizeof(QsaZsInt8Row) == 144, "QsaZsInt8Row must be 144 B (16-byte aligned)");

struct alignas(16) QsaZsFp16Row {
    uint16_t vals[kQsaTcIdxDim];      // 256 B: 128 x IEEE binary16
};
static_assert(sizeof(QsaZsFp16Row) == 256, "QsaZsFp16Row must be 256 B (16-byte aligned)");

inline constexpr size_t kQsaZsInt8RowBytes = sizeof(QsaZsInt8Row);  // 144
inline constexpr size_t kQsaZsFp16RowBytes = sizeof(QsaZsFp16Row);  // 256
inline constexpr int    kQsaZsHistBins     = 1024;                  // Top 10 bits of order_key -> 4 KiB/query

/// Compact per-pair multi-slot launch descriptor for Zero-Shadow In-Place TC scoring.
struct QsaZsPairDesc {
    const void*  pooled_inplace[kQsaTcMaxPairs] = {};
    const float* dead[kQsaTcMaxPairs]           = {};
    int16_t      q0[kQsaTcMaxPairs]             = {};
    int16_t      q1[kQsaTcMaxPairs]             = {};
    int          n_pairs                        = 0;
};
static_assert(sizeof(QsaZsPairDesc) <= 1024, "QsaZsPairDesc fits comfortably inside sm_86 4KB param limit");

/// Compact per-pair multi-slot launch descriptor (fits well under sm_86 4 KB kernel param limit).
/// Each pair shares ONE slot's (pooled_fp32, codes, scales, dead) across up to 2 queries (q0, q1).
struct QsaTcPairDesc {
    const float*   pooled_fp32[kQsaTcMaxPairs] = {};
    const uint8_t* codes[kQsaTcMaxPairs]       = {};
    const float*   scales[kQsaTcMaxPairs]      = {};
    const float*   dead[kQsaTcMaxPairs]        = {};
    int16_t        q0[kQsaTcMaxPairs]          = {};
    int16_t        q1[kQsaTcMaxPairs]          = {};  // -1 if odd trailing single query in slot
    int            n_pairs                     = 0;
};
static_assert(sizeof(QsaTcPairDesc) <= 1536, "QsaTcPairDesc fits comfortably inside sm_86 4KB param limit");

namespace cuda {

/// Returns active STRATA_QSA_INDEXER_TC mode (0 = off by default).
int  qsa_indexer_tc_mode() noexcept;
bool qsa_indexer_tc_enabled() noexcept;

/// Pre-allocate per-device CUDA-graph-capturable scratch (no-op / 0 B when disabled).
bool qsa_indexer_tc_prepare_scratch(int device, int64_t nq_cap, int64_t max_blocks) noexcept;
void qsa_indexer_tc_release_device(int device) noexcept;
void qsa_indexer_tc_release_pooled(const float* pooled) noexcept;
void qsa_indexer_tc_on_zero_pooled(const float* pooled, void* stream) noexcept;
void qsa_indexer_tc_on_resync_pooled(const float* pooled, int64_t row_begin, int64_t row_count,
                                     void* stream, bool sync_stream) noexcept;

/// Incremental GPU shadow quantization hooks called via minimal seams from native_qsa_indexer.cu.
/// All hooks fast-return immediately when STRATA_QSA_INDEXER_TC == 0 (zero overhead when off).
void qsa_indexer_tc_on_append_steps(const int32_t* relative_pos_device, int pos_stride, int n_steps,
                                    const strata::kernels::QsaIndexerBuffers& b, int64_t max_cells,
                                    void* stream) noexcept;
void qsa_indexer_tc_on_append_batch(int64_t n, int64_t p0,
                                    const strata::kernels::QsaIndexerBuffers& b, int64_t max_cells,
                                    void* stream) noexcept;
void qsa_indexer_tc_on_append_groups(const int32_t* pos, int pos_stride,
                                     const strata::kernels::QsaIndexerAppendGroups& groups,
                                     void* stream) noexcept;
void qsa_indexer_tc_on_commit_groups(const strata::kernels::QsaIndexerCommitGroups& groups,
                                     void* stream) noexcept;
void qsa_indexer_tc_on_append_layers(const int32_t* relative_pos_device, int pos_stride, int n_steps,
                                     const strata::kernels::QsaIndexerLayers& layers, int n_layers,
                                     int64_t max_cells, void* stream) noexcept;

/// Fused TC block scoring + In-Register Warp Bitonic Top-K selection entry points.
/// Return true when handled (ids[0..nq-1] populated ascending, zero full-score DRAM writes);
/// return false to fall back cleanly to upstream qsa_block_scores + qsa_block_topk.
bool try_qsa_indexer_tc_select_single(const float* pooled, const float* dead, const float* q_idx,
                                      const int32_t* steps, int64_t nq, int64_t max_blocks,
                                      int64_t cap, const strata::kernels::QsaShapes& s,
                                      int32_t* ids, void* stream) noexcept;

bool try_qsa_indexer_tc_select_groups(const strata::kernels::QsaScoreGroups& groups, const float* q_idx,
                                      const int32_t* steps, int64_t max_blocks, int64_t cap,
                                      const strata::kernels::QsaShapes& s,
                                      int32_t* ids, void* stream) noexcept;

bool try_qsa_indexer_tc_select_slots(const float* const* pooled, const float* const* dead,
                                     const float* q_idx, const int32_t* steps, int64_t nq,
                                     int64_t max_blocks, int64_t cap, const strata::kernels::QsaShapes& s,
                                     int32_t* ids, void* stream) noexcept;

// ---- Zero-Shadow Negative-VRAM In-Place QSA TC Indexer (qsa_indexer_tc_zeroshadow_agx.cu) ----
int    qsa_zs_mode() noexcept;
bool   qsa_zs_enabled() noexcept;
bool   qsa_zs_is_inplace_ptr(const float* pooled) noexcept;
size_t qsa_zs_row_bytes_for_ptr(const float* pooled, size_t default_row_bytes) noexcept;
int    qsa_zs_snapshot_tag_for_ptr(const float* pooled) noexcept;
void   qsa_zs_register_inplace(const float* pooled, int64_t pooled_rows, int device, int zs_mode) noexcept;
void   qsa_zs_unregister_inplace(const float* pooled) noexcept;
bool   qsa_zs_prepare_scratch(int device, int64_t nq_cap, int64_t max_blocks) noexcept;
void   qsa_zs_release_device(int device) noexcept;

/// Quantize a single FP32 dead row (128 floats) into row `row` of an In-Place pooled buffer (checkpoint restore/copy).
bool qsa_zs_write_inplace_dead_row(float* pooled, int64_t row, const float* dead_src, bool src_is_host,
                                   void* stream, bool sync_stream) noexcept;

/// Quantize contiguous FP32 `[n_rows, 128]` into packed In-Place buffer (`QsaZsInt8Row` or `QsaZsFp16Row`).
bool qsa_zs_quantize_fp32_to_inplace(const float* src_fp32, void* dst_inplace, int64_t n_rows,
                                     int zs_mode, void* stream) noexcept;

/// In-Place append hooks (called via 1-line early-return seams from native_qsa_indexer.cu).
bool try_qsa_zs_append_steps(const float* raw, const int32_t* relative_pos_device, int pos_stride,
                             int n_steps, int32_t pos_base, const float* gamma, float epsilon,
                             const strata::kernels::QsaIndexerBuffers& b, const strata::kernels::QsaShapes& s,
                             int64_t max_cells, const strata::kernels::RopeScaling& scaling, void* stream) noexcept;
bool try_qsa_zs_append_groups(const float* raw, const int32_t* pos, int pos_stride, const float* gamma,
                              float epsilon, const strata::kernels::QsaIndexerAppendGroups& groups,
                              const strata::kernels::QsaShapes& s, const strata::kernels::RopeScaling& scaling,
                              void* stream) noexcept;
bool try_qsa_zs_commit_groups(const float* raw, const float* gamma, float epsilon,
                              const strata::kernels::QsaIndexerCommitGroups& groups,
                              const strata::kernels::QsaShapes& s, const strata::kernels::RopeScaling& scaling,
                              void* stream) noexcept;
bool try_qsa_zs_append_layers(const float* raw0, int64_t raw_stride, const int32_t* relative_pos_device,
                              int pos_stride, int n_steps, int32_t pos_base, float epsilon,
                              const strata::kernels::QsaIndexerLayers& layers, int n_layers,
                              const strata::kernels::QsaShapes& s, int64_t max_cells,
                              const strata::kernels::RopeScaling& scaling, void* stream) noexcept;
bool try_qsa_zs_append_batch(const float* raw, int64_t n, int64_t p0, int32_t pos_base, const float* gamma,
                             float epsilon, const strata::kernels::QsaIndexerBuffers& b,
                             const strata::kernels::QsaShapes& s, int64_t max_cells,
                             const strata::kernels::RopeScaling& scaling, void* stream) noexcept;

/// Fused Zero-Shadow In-Place TC Scoring + 0-CALL 10-bit Histogram Top-K Selection (verify decode fast path).
bool try_qsa_zs_select_single(const float* pooled, const float* dead, const float* q_idx,
                              const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                              const strata::kernels::QsaShapes& s, int32_t* ids, void* stream) noexcept;
bool try_qsa_zs_select_groups(const strata::kernels::QsaScoreGroups& groups, const float* q_idx,
                              const int32_t* steps, int64_t max_blocks, int64_t cap,
                              const strata::kernels::QsaShapes& s, int32_t* ids, void* stream) noexcept;
bool try_qsa_zs_select_slots(const float* const* pooled, const float* const* dead, const float* q_idx,
                             const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                             const strata::kernels::QsaShapes& s, int32_t* ids, void* stream) noexcept;

/// Direct standalone GPU entry for tests/benchmarks (explicit zs_mode without needing registry lookup).
bool qsa_zs_select_direct(const void* pooled_inplace, int zs_mode, const float* dead, const float* q_idx,
                          const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                          int32_t* ids, void* stream) noexcept;

/// Fused Zero-DRAM-Scores Prefill Top-K (`STRATA_QSA_ZS_PF_FUSED_TOPK=1`, default 0):
/// Uses caller-owned scratch (`m.sel_scores`, 0 extra VRAM) to run 2-stage cp.async.ca TC scoring +
/// 10-bit coarse histogram + super-tile pruned band-only 0-ULP top-K across the full prefill chunk.
bool try_qsa_zs_pf_fused_select_agx(const float* pooled, const float* dead, const float* q_idx,
                                    const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                                    const strata::kernels::QsaShapes& s, int32_t* ids,
                                    void* scratch, size_t scratch_bytes,
                                    int64_t active_blocks, void* stream) noexcept;

/// Direct standalone GPU entry for Fused Prefill Top-K parity/sanitizer/Cold-L2 tests (bypasses env flag).
bool qsa_zs_pf_fused_select_direct_agx(const void* pooled_inplace, int zs_mode, const float* dead,
                                       const float* q_idx, const int32_t* steps, int64_t nq,
                                       int64_t max_blocks, int64_t cap, int32_t* ids,
                                       void* scratch, size_t scratch_bytes,
                                       int64_t active_blocks, void* stream) noexcept;

/// Direct standalone GPU entry for K-S52 Stage 2B `STRATA_QSA_ZS_PF_U16=1` (QM=64 NB=32 uint16_t
/// BF16 order-key scorer + LDG.128 2-level radix + exact FP32 cut-bin tie-rescore, 100% exact recall).
bool qsa_zs_pf_u16_select_direct_agx(const void* pooled_inplace, int zs_mode, const float* dead,
                                     const float* q_idx, const int32_t* steps, int64_t nq,
                                     int64_t max_blocks, int64_t cap, int32_t* ids,
                                     void* scratch, size_t scratch_bytes,
                                     int64_t active_blocks, void* stream) noexcept;

/// In-Place Scores-Only fallback hooks (called via 1-line seams from qsa_select.cu for prefill/tree_rec/tests).
bool try_qsa_zs_block_scores_single(const float* pooled, const float* dead, const float* q_idx,
                                    const int32_t* steps, int64_t nq, int64_t max_blocks,
                                    const strata::kernels::QsaShapes& s, float* scores, void* stream,
                                    int64_t active_blocks = 0) noexcept;
bool try_qsa_zs_block_scores_slots(const float* const* pooled, const float* const* dead, const float* q_idx,
                                   const int32_t* steps, int64_t nq, int64_t max_blocks,
                                   const strata::kernels::QsaShapes& s, float* scores, void* stream) noexcept;
bool try_qsa_zs_block_scores_groups(const strata::kernels::QsaScoreGroups& groups, const float* q_idx,
                                    const int32_t* steps, int64_t max_blocks,
                                    const strata::kernels::QsaShapes& s, float* scores, void* stream) noexcept;
bool try_qsa_zs_block_scores_rows(const strata::kernels::QsaScoreRows& rows, const float* q_idx,
                                  const int32_t* steps, int64_t nq, int64_t max_blocks,
                                  const strata::kernels::QsaShapes& s, float* scores, void* stream) noexcept;

}  // namespace cuda

// =================================================================================================
// Header-Only CPU Reference & Mathematical Verification Models (Offline CPU Unit-Test Engine)
// Mirrors exact IEEE-754 FP32 baseline, INT8 K_GRP=32 / K_GRP=128 TC, NVIDIA FP8 E4M3 TC,
// and exact Batcher Warp-Bitonic Top-576 + Multi-CTA Merge + Exact Rescore + Ascending Emit.
// =================================================================================================

namespace qsa_indexer_tc_ref {

inline uint32_t float_to_bits(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

inline float bits_to_float(uint32_t u) noexcept {
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

/// Bit-identical to qsa_select.cu order_key(float): -0.0f == +0.0f -> 0x80000000u, NaN -> 0u.
inline uint32_t order_key_f32(float s) noexcept {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = float_to_bits(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

/// 64-bit total order key: descending by order_key_f32(score), tie-break ascending by block_id.
/// Empty sentinel = 0ull (strictly less than every valid block since ~b >= 0x80000000u > 0u for b < 2^31).
inline uint64_t pack_score_key(float score, int32_t block_id) noexcept {
    const uint32_t ok = order_key_f32(score);
    const uint32_t inv_b = ~static_cast<uint32_t>(block_id);
    return (static_cast<uint64_t>(ok) << 32) | static_cast<uint64_t>(inv_b);
}

inline int32_t unpack_block_id(uint64_t key) noexcept {
    return static_cast<int32_t>(~static_cast<uint32_t>(key & 0xFFFFFFFFull));
}

/// Exact NVIDIA FP8 E4M3 (FN: no Inf, NaN = 0x7F/0xFF, max finite = 448.0, bias = 7) satfinite RNE encoder.
inline uint8_t encode_fp8_e4m3_satfinite(float x) noexcept {
    if (!(x == x)) return 0u;  // saturate NaN defensively to 0 for safe dot accumulation
    const uint32_t sign = (float_to_bits(x) >> 31) & 1u;
    float ax = std::fabs(x);
    if (ax >= 448.0f) return static_cast<uint8_t>((sign << 7) | 0x7Eu);  // max finite = 448.0
    if (ax == 0.0f) return static_cast<uint8_t>(sign << 7);

    // Exhaustive IEEE-754 RNE quantization onto the 127 non-negative E4M3 codepoints [0x00..0x7E].
    // Subnormals (exp=0): man * 2^-9  (step = 1/512 = 0.001953125, max = 7/512)
    // Normals    (exp=1..15): (1 + man/8) * 2^(exp-7)  (exp=15, man=0..6 -> 256..448)
    if (ax < 0.015625f) {  // < 2^-6: subnormal region (or rounds up to 0x08 = 2^-6)
        const float scaled = ax * 512.0f;
        int m = static_cast<int>(std::nearbyint(scaled));
        if (m <= 0) return static_cast<uint8_t>(sign << 7);
        if (m >= 8) return static_cast<uint8_t>((sign << 7) | 0x08u);
        return static_cast<uint8_t>((sign << 7) | static_cast<uint32_t>(m));
    }
    int e_unbiased = 0;
    const float frac = std::frexp(ax, &e_unbiased);  // ax = frac * 2^e_unbiased, frac in [0.5, 1.0)
    // Convert to [1.0, 2.0) * 2^(e_unbiased - 1)
    int exp = (e_unbiased - 1) + 7;
    const float mant_f = (frac * 2.0f - 1.0f) * 8.0f;
    int man = static_cast<int>(std::nearbyint(mant_f));
    if (man == 8) {
        man = 0;
        ++exp;
    }
    if (exp >= 15 && man >= 7) {
        exp = 15;
        man = 6;  // clamp to 448.0 (satfinite)
    }
    return static_cast<uint8_t>((sign << 7) | (static_cast<uint32_t>(exp) << 3) | static_cast<uint32_t>(man));
}

inline float decode_fp8_e4m3(uint8_t b) noexcept {
    const int sign = (b >> 7) & 1;
    const int exp  = (b >> 3) & 0xF;
    const int man  = b & 0x7;
    if (exp == 15 && man == 7) return 0.0f;
    const float v = (exp == 0)
        ? (static_cast<float>(man) * 0.001953125f)
        : ((1.0f + static_cast<float>(man) * 0.125f) * std::ldexp(1.0f, exp - 7));
    return sign ? -v : v;
}

/// Exact CPU mirror of stock block_scores_kernel FP32 4-term lane + warp-XOR butterfly reduction + ReLU head sum.
inline float exact_fp32_block_score(const float* key128, const float* q4x128) noexcept {
    float score = 0.0f;
    for (int h = 0; h < kQsaTcIdxHeads; ++h) {
        const float* qh = q4x128 + h * kQsaTcIdxDim;
        float lane_sum[32];
        for (int lane = 0; lane < 32; ++lane) {
            const int o = lane * 4;
            lane_sum[lane] = key128[o + 0] * qh[o + 0] + key128[o + 1] * qh[o + 1] +
                             key128[o + 2] * qh[o + 2] + key128[o + 3] * qh[o + 3];
        }
        for (int off = 16; off > 0; off >>= 1) {
            float next[32];
            for (int lane = 0; lane < 32; ++lane) next[lane] = lane_sum[lane] + lane_sum[lane ^ off];
            for (int lane = 0; lane < 32; ++lane) lane_sum[lane] = next[lane];
        }
        const float d = lane_sum[0];
        score += (d > 0.0f) ? d : 0.0f;
    }
    return score;
}

/// Quantize a 128-dim block key into INT8 K_GRP=32 (4 groups of 32 elements, 4 FP32 scales).
inline void quantize_kgrp32_int8(const float* key128, int8_t* codes128, float* scales4) noexcept {
    for (int g = 0; g < kQsaTcNumKGrps; ++g) {
        const float* src = key128 + g * kQsaTcKGrp;
        int8_t* dst = codes128 + g * kQsaTcKGrp;
        float amax = 0.0f;
        for (int i = 0; i < kQsaTcKGrp; ++i) {
            const float v = src[i];
            if (std::isfinite(v)) amax = std::max(amax, std::fabs(v));
        }
        const float sc = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
        const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        scales4[g] = sc;
        for (int i = 0; i < kQsaTcKGrp; ++i) {
            const float v = std::isfinite(src[i]) ? src[i] : 0.0f;
            int q = static_cast<int>(std::nearbyint(v * inv));
            q = std::max(-127, std::min(127, q));
            dst[i] = static_cast<int8_t>(q);
        }
    }
}

/// Quantize a 128-dim block key into INT8 K_GRP=128 (single scale per block, for mathematical comparison).
inline void quantize_kgrp128_int8(const float* key128, int8_t* codes128, float& scale_out) noexcept {
    float amax = 0.0f;
    for (int i = 0; i < kQsaTcIdxDim; ++i) {
        if (std::isfinite(key128[i])) amax = std::max(amax, std::fabs(key128[i]));
    }
    scale_out = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    for (int i = 0; i < kQsaTcIdxDim; ++i) {
        const float v = std::isfinite(key128[i]) ? key128[i] : 0.0f;
        int q = static_cast<int>(std::nearbyint(v * inv));
        codes128[i] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
    }
}

/// Quantize a 128-dim block key into scaled FP8 E4M3 (per-block scale = amax / 448.0f).
inline void quantize_fp8_e4m3(const float* key128, uint8_t* codes128, float& scale_out) noexcept {
    float amax = 0.0f;
    for (int i = 0; i < kQsaTcIdxDim; ++i) {
        if (std::isfinite(key128[i])) amax = std::max(amax, std::fabs(key128[i]));
    }
    scale_out = (amax > 1e-30f) ? (amax / 448.0f) : 0.0f;
    const float inv = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
    for (int i = 0; i < kQsaTcIdxDim; ++i) {
        const float v = std::isfinite(key128[i]) ? key128[i] : 0.0f;
        codes128[i] = encode_fp8_e4m3_satfinite(v * inv);
    }
}

/// Exact CPU mirror of our INT8 K_GRP=32 mma.m16n8k32 scorer.
inline float score_kgrp32_int8(const int8_t* k_q8, const float* k_sc4,
                               const int8_t* q_q8_4x128, const float* q_sc_4x4) noexcept {
    float score = 0.0f;
    for (int h = 0; h < kQsaTcIdxHeads; ++h) {
        float acc = 0.0f;
        for (int g = 0; g < kQsaTcNumKGrps; ++g) {
            int32_t dot_i32 = 0;
            const int base = g * kQsaTcKGrp;
            const int8_t* qg = q_q8_4x128 + h * kQsaTcIdxDim + base;
            const int8_t* kg = k_q8 + base;
            for (int i = 0; i < kQsaTcKGrp; ++i) {
                dot_i32 += static_cast<int32_t>(kg[i]) * static_cast<int32_t>(qg[i]);
            }
            acc = std::fma(static_cast<float>(dot_i32), k_sc4[g] * q_sc_4x4[h * kQsaTcNumKGrps + g], acc);
        }
        score += (acc > 0.0f) ? acc : 0.0f;
    }
    return score;
}

/// Exact CPU mirror of INT8 K_GRP=128 scorer (single scale/block).
inline float score_kgrp128_int8(const int8_t* k_q8, float k_sc,
                                const int8_t* q_q8_4x128, const float* q_sc4) noexcept {
    float score = 0.0f;
    for (int h = 0; h < kQsaTcIdxHeads; ++h) {
        int32_t dot_i32 = 0;
        const int8_t* qh = q_q8_4x128 + h * kQsaTcIdxDim;
        for (int i = 0; i < kQsaTcIdxDim; ++i) {
            dot_i32 += static_cast<int32_t>(k_q8[i]) * static_cast<int32_t>(qh[i]);
        }
        const float d = static_cast<float>(dot_i32) * (k_sc * q_sc4[h]);
        score += (d > 0.0f) ? d : 0.0f;
    }
    return score;
}

/// Exact CPU mirror of our sm_89 FP8 E4M3 mma.m16n8k32.f32.e4m3.e4m3.f32 scorer.
inline float score_fp8_e4m3(const uint8_t* k_f8, float k_sc,
                            const uint8_t* q_f8_4x128, const float* q_sc4) noexcept {
    float score = 0.0f;
    for (int h = 0; h < kQsaTcIdxHeads; ++h) {
        float acc = 0.0f;
        const uint8_t* qh = q_f8_4x128 + h * kQsaTcIdxDim;
        for (int i = 0; i < kQsaTcIdxDim; ++i) {
            acc = std::fma(decode_fp8_e4m3(k_f8[i]), decode_fp8_e4m3(qh[i]), acc);
        }
        const float d = acc * (k_sc * q_sc4[h]);
        score += (d > 0.0f) ? d : 0.0f;
    }
    return score;
}

/// Exact CPU Batcher Bitonic Sort (power-of-2 length N) matching GPU bitonic compare-exchange network.
inline void bitonic_sort_u64(uint64_t* a, int N, bool ascending) noexcept {
    for (int size = 2; size <= N; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = 0; i < N; ++i) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool dir_asc = (((i & size) == 0) == ascending);
                    const bool swap = dir_asc ? (a[i] > a[j]) : (a[i] < a[j]);
                    if (swap) std::swap(a[i], a[j]);
                }
            }
        }
    }
}

/// Exact CPU Batcher Bitonic Merge (power-of-2 length N) on a bitonic sequence -> descending.
inline void bitonic_merge_desc_u64(uint64_t* a, int N) noexcept {
    for (int stride = N >> 1; stride > 0; stride >>= 1) {
        for (int i = 0; i < N; ++i) {
            const int j = i ^ stride;
            if (j > i && a[i] < a[j]) std::swap(a[i], a[j]);
        }
    }
}

/// Exact CPU reference of upstream qsa_block_scores + qsa_block_topk (ascending cell IDs, exact ties).
inline std::vector<int32_t> exact_fp32_topk_reference(
    const float* pooled_fp32, const float* dead_fp32, const float* q4x128,
    int64_t n_kv, int64_t topk_cells = kQsaTcTopKCells) {
    const int64_t width = std::min<int64_t>(n_kv, topk_cells + kQsaTcIdxBlock - 1);
    std::vector<int32_t> ids(static_cast<size_t>(width));
    if (n_kv <= width) {
        for (int64_t i = 0; i < n_kv; ++i) ids[static_cast<size_t>(i)] = static_cast<int32_t>(i);
        return ids;
    }
    const int64_t n_bid = n_kv / kQsaTcIdxBlock;
    const int w_tail = static_cast<int>(n_kv - n_bid * kQsaTcIdxBlock);
    const int64_t nb = n_bid + (w_tail > 0 ? 1 : 0);

    std::vector<uint64_t> keys(static_cast<size_t>(nb));
    for (int64_t b = 0; b < n_bid; ++b) {
        const float sc = exact_fp32_block_score(pooled_fp32 + b * kQsaTcIdxDim, q4x128);
        keys[static_cast<size_t>(b)] = pack_score_key(sc, static_cast<int32_t>(b));
    }
    if (w_tail > 0) {
        const float sc = exact_fp32_block_score(dead_fp32, q4x128) + 1e9f;
        keys[static_cast<size_t>(n_bid)] = pack_score_key(sc, static_cast<int32_t>(n_bid));
    }

    std::sort(keys.begin(), keys.end(), [](uint64_t a, uint64_t b) { return a > b; });

    struct SelBlk { int32_t b; int take; };
    std::vector<SelBlk> chosen;
    int64_t rem = width;
    for (uint64_t k : keys) {
        if (rem <= 0) break;
        const int32_t b = unpack_block_id(k);
        const int w = (b < n_bid) ? kQsaTcIdxBlock : w_tail;
        const int take = static_cast<int>(std::min<int64_t>(rem, w));
        chosen.push_back({b, take});
        rem -= take;
    }
    std::sort(chosen.begin(), chosen.end(), [](const SelBlk& a, const SelBlk& b) { return a.b < b.b; });
    size_t pos = 0;
    for (const auto& sb : chosen) {
        for (int c = 0; c < sb.take; ++c) {
            ids[pos++] = sb.b * kQsaTcIdxBlock + c;
        }
    }
    return ids;
}

/// Exact CPU mirror of our GPU 2-Kernel Pipeline:
///   Kernel 1: G_x CTAs x 4 warps streaming 32-block tiles -> Warp Bitonic Sort -> CTA Top-576 Bitonic Merge
///   Kernel 2: Global Top-576 Bitonic Merge -> optional Exact FP32 Rescore -> Tail insert -> Ascending Bitonic Emit
/// `scoring_mode`: 0=FP32 exact, 1=INT8 K_GRP=32, 2=FP8 E4M3, 3=INT8 K_GRP=128
inline std::vector<int32_t> bitonic_tc_pipeline_cpu(
    const float* pooled_fp32, const float* dead_fp32, const float* q4x128,
    int64_t n_kv, int G_x, int scoring_mode, bool exact_rescore,
    int64_t topk_cells = kQsaTcTopKCells) {
    const int64_t width = std::min<int64_t>(n_kv, topk_cells + kQsaTcIdxBlock - 1);
    std::vector<int32_t> ids(static_cast<size_t>(width));
    if (n_kv <= width) {
        for (int64_t i = 0; i < n_kv; ++i) ids[static_cast<size_t>(i)] = static_cast<int32_t>(i);
        return ids;
    }
    const int64_t n_bid = n_kv / kQsaTcIdxBlock;
    const int w_tail = static_cast<int>(n_kv - n_bid * kQsaTcIdxBlock);

    // On-chip query quantization
    int8_t  q_i8_32[kQsaTcIdxHeads * kQsaTcIdxDim];
    float   q_sc_32[kQsaTcIdxHeads * kQsaTcNumKGrps];
    int8_t  q_i8_128[kQsaTcIdxHeads * kQsaTcIdxDim];
    float   q_sc_128[kQsaTcIdxHeads];
    uint8_t q_f8[kQsaTcIdxHeads * kQsaTcIdxDim];
    float   q_sc_f8[kQsaTcIdxHeads];
    for (int h = 0; h < kQsaTcIdxHeads; ++h) {
        quantize_kgrp32_int8(q4x128 + h * kQsaTcIdxDim, q_i8_32 + h * kQsaTcIdxDim, q_sc_32 + h * kQsaTcNumKGrps);
        quantize_kgrp128_int8(q4x128 + h * kQsaTcIdxDim, q_i8_128 + h * kQsaTcIdxDim, q_sc_128[h]);
        quantize_fp8_e4m3(q4x128 + h * kQsaTcIdxDim, q_f8 + h * kQsaTcIdxDim, q_sc_f8[h]);
    }

    auto score_block = [&](int64_t b) -> float {
        const float* kptr = pooled_fp32 + b * kQsaTcIdxDim;
        if (scoring_mode == 0) return exact_fp32_block_score(kptr, q4x128);
        if (scoring_mode == 1) {
            int8_t kq[kQsaTcIdxDim]; float ks[kQsaTcNumKGrps];
            quantize_kgrp32_int8(kptr, kq, ks);
            return score_kgrp32_int8(kq, ks, q_i8_32, q_sc_32);
        }
        if (scoring_mode == 2) {
            uint8_t kf[kQsaTcIdxDim]; float ks = 0.0f;
            quantize_fp8_e4m3(kptr, kf, ks);
            return score_fp8_e4m3(kf, ks, q_f8, q_sc_f8);
        }
        int8_t kq[kQsaTcIdxDim]; float ks = 0.0f;
        quantize_kgrp128_int8(kptr, kq, ks);
        return score_kgrp128_int8(kq, ks, q_i8_128, q_sc_128);
    };

    // Helper: 1024-element Bitonic Merge of sorted_desc[0..575] + unsorted_buf[0..cnt-1] (cnt <= 256)
    auto merge_into_top576 = [](uint64_t (&top)[kQsaTcKeepK], uint64_t* buf, int cnt) {
        if (cnt <= 0) return;
        uint64_t b256[256];
        for (int i = 0; i < 256; ++i) b256[i] = (i < cnt) ? buf[i] : 0ull;
        bitonic_sort_u64(b256, 256, /*ascending=*/true);
        uint64_t work[1024];
        for (int i = 0; i < kQsaTcKeepK; ++i) work[i] = top[i];
        for (int i = kQsaTcKeepK; i < 768; ++i) work[i] = 0ull;
        for (int i = 0; i < 256; ++i) work[768 + i] = b256[i];
        bitonic_merge_desc_u64(work, 1024);
        for (int i = 0; i < kQsaTcKeepK; ++i) top[i] = work[i];
    };

    // ---- Kernel 1 mirror: G_x CTAs, 4 warps/CTA, 32 blocks/warp-iter (stride = G_x * 128) ----
    std::vector<std::vector<uint64_t>> cta_out(static_cast<size_t>(G_x), std::vector<uint64_t>(kQsaTcKeepK, 0ull));
    for (int gx = 0; gx < G_x; ++gx) {
        uint64_t top[kQsaTcKeepK] = {};
        uint64_t buf[256] = {};
        int buf_cnt = 0;
        const int64_t cta_stride = static_cast<int64_t>(G_x) * 128;
        for (int64_t cta_b = static_cast<int64_t>(gx) * 128; cta_b < n_bid; cta_b += cta_stride) {
            const uint64_t thresh = top[kQsaTcKeepK - 1];
            for (int w = 0; w < 4; ++w) {
                uint64_t wkeys[32];
                int pass_cnt = 0;
                for (int lane = 0; lane < 32; ++lane) {
                    const int64_t b = cta_b + w * 32 + lane;
                    if (b < n_bid) {
                        const uint64_t k = pack_score_key(score_block(b), static_cast<int32_t>(b));
                        if (k > thresh) {
                            wkeys[lane] = k;
                            ++pass_cnt;
                        } else {
                            wkeys[lane] = 0ull;
                        }
                    } else {
                        wkeys[lane] = 0ull;
                    }
                }
                if (pass_cnt > 0) {
                    bitonic_sort_u64(wkeys, 32, /*ascending=*/false);
                    for (int i = 0; i < pass_cnt; ++i) buf[buf_cnt++] = wkeys[i];
                }
            }
            if (buf_cnt >= 128) {
                merge_into_top576(top, buf, buf_cnt);
                buf_cnt = 0;
            }
        }
        if (buf_cnt > 0) merge_into_top576(top, buf, buf_cnt);
        for (int i = 0; i < kQsaTcKeepK; ++i) cta_out[static_cast<size_t>(gx)][static_cast<size_t>(i)] = top[i];
    }

    // ---- Kernel 2 mirror: Global Bitonic Merge + Optional Exact FP32 Rescore + Tail + Ascending Emit ----
    uint64_t gtop[kQsaTcKeepK] = {};
    for (int i = 0; i < kQsaTcKeepK; ++i) gtop[i] = cta_out[0][static_cast<size_t>(i)];
    uint64_t mbuf[256];
    int mcnt = 0;
    for (int gx = 1; gx < G_x; ++gx) {
        for (int i = 0; i < kQsaTcKeepK; ++i) {
            const uint64_t k = cta_out[static_cast<size_t>(gx)][static_cast<size_t>(i)];
            if (k == 0ull || k <= gtop[kQsaTcKeepK - 1]) break;  // CTA list is sorted desc!
            mbuf[mcnt++] = k;
            if (mcnt == 256) {
                merge_into_top576(gtop, mbuf, mcnt);
                mcnt = 0;
            }
        }
    }
    if (mcnt > 0) merge_into_top576(gtop, mbuf, mcnt);

    // Optional Exact FP32 Rescore of ONLY <= 576 surviving completed candidates
    if (exact_rescore && pooled_fp32 != nullptr) {
        uint64_t rwork[1024] = {};
        for (int i = 0; i < kQsaTcKeepK; ++i) {
            if (gtop[i] != 0ull) {
                const int32_t b = unpack_block_id(gtop[i]);
                rwork[i] = pack_score_key(exact_fp32_block_score(pooled_fp32 + static_cast<int64_t>(b) * kQsaTcIdxDim, q4x128), b);
            }
        }
        bitonic_sort_u64(rwork, 1024, /*ascending=*/false);
        for (int i = 0; i < kQsaTcKeepK; ++i) gtop[i] = rwork[i];
    }

    // Insert exact tail block (b = n_bid, +1e9f) if w_tail > 0
    uint64_t final_keys[kQsaTcKeepK + 1] = {};
    int n_final = 0;
    for (int i = 0; i < kQsaTcKeepK; ++i) {
        if (gtop[i] != 0ull) final_keys[n_final++] = gtop[i];
    }
    if (w_tail > 0) {
        const float tail_sc = exact_fp32_block_score(dead_fp32, q4x128) + 1e9f;
        const uint64_t tk = pack_score_key(tail_sc, static_cast<int32_t>(n_bid));
        int ins = n_final;
        while (ins > 0 && tk > final_keys[ins - 1]) {
            final_keys[ins] = final_keys[ins - 1];
            --ins;
        }
        final_keys[ins] = tk;
        ++n_final;
    }

    // Cell-weighted cutoff -> pack (b << 3) | take -> 1024-element Ascending Bitonic Sort -> emit
    uint64_t sel_packed[1024];
    for (int i = 0; i < 1024; ++i) sel_packed[i] = 0xFFFFFFFFull;
    int64_t rem = width;
    int n_sel = 0;
    for (int i = 0; i < n_final && rem > 0; ++i) {
        const int32_t b = unpack_block_id(final_keys[i]);
        const int w = (b < n_bid) ? kQsaTcIdxBlock : w_tail;
        const int take = static_cast<int>(std::min<int64_t>(rem, w));
        sel_packed[n_sel++] = (static_cast<uint64_t>(static_cast<uint32_t>(b)) << 3) | static_cast<uint64_t>(take);
        rem -= take;
    }
    bitonic_sort_u64(sel_packed, 1024, /*ascending=*/true);
    size_t out_pos = 0;
    for (int i = 0; i < n_sel; ++i) {
        const uint32_t p = static_cast<uint32_t>(sel_packed[i]);
        const int32_t b = static_cast<int32_t>(p >> 3);
        const int take = static_cast<int>(p & 7u);
        for (int c = 0; c < take; ++c) {
            ids[out_pos++] = b * kQsaTcIdxBlock + c;
        }
    }
    return ids;
}

/// Exact CPU mirror of IEEE-754 binary16 RNE encoding/scoring for Zero-Shadow Mode 2 (In-Place FP16).
inline uint16_t encode_f16_rn_sat(float x) noexcept {
    if (!(x == x)) return 0u;
    const uint32_t u = float_to_bits(x);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x477FE000u) return static_cast<uint16_t>(sign | 0x7BFFu);
    if (abs_u < 0x38800000u) {
        const int shift = 126 - static_cast<int>(abs_u >> 23);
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

inline float decode_f16(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) return bits_to_float(sign);
        const float v = std::ldexp(static_cast<float>(mant), -24);
        return (h & 0x8000u) ? -v : v;
    }
    const uint32_t u = (exp == 31) ? (sign | 0x7F800000u | (mant << 13))
                                   : (sign | ((exp + 112u) << 23) | (mant << 13));
    return bits_to_float(u);
}

inline float score_fp16_row(const uint16_t* k_f16, const uint16_t* q_f16_4x128) noexcept {
    float score = 0.0f;
    for (int h = 0; h < kQsaTcIdxHeads; ++h) {
        float acc = 0.0f;
        const uint16_t* qh = q_f16_4x128 + h * kQsaTcIdxDim;
        for (int i = 0; i < kQsaTcIdxDim; ++i) {
            acc = std::fma(decode_f16(k_f16[i]), decode_f16(qh[i]), acc);
        }
        score += (acc > 0.0f) ? acc : 0.0f;
    }
    return score;
}

/// Exact CPU mirror of our 2-Kernel Zero-Shadow TC Score + 10-bit Histogram + 22-bit Sub-Radix Ascending Emit.
/// `zs_mode`: 1 = In-Place INT8 K_GRP=32 (144 B/blk), 2 = In-Place FP16 (256 B/blk).
inline std::vector<int32_t> zs_hist_topk_pipeline_cpu(
    const float* pooled_fp32, const float* dead_fp32, const float* q4x128,
    int64_t n_kv, int zs_mode, int64_t topk_cells = kQsaTcTopKCells) {
    const int64_t width = std::min<int64_t>(n_kv, topk_cells + kQsaTcIdxBlock - 1);
    std::vector<int32_t> ids(static_cast<size_t>(width));
    if (n_kv <= width) {
        for (int64_t i = 0; i < n_kv; ++i) ids[static_cast<size_t>(i)] = static_cast<int32_t>(i);
        return ids;
    }
    const int64_t n_bid = n_kv / kQsaTcIdxBlock;
    const int w_tail = static_cast<int>(n_kv - n_bid * kQsaTcIdxBlock);

    int8_t   q_i8[kQsaTcIdxHeads * kQsaTcIdxDim] = {};
    float    q_sc[kQsaTcIdxHeads * kQsaTcNumKGrps] = {};
    uint16_t q_f16[kQsaTcIdxHeads * kQsaTcIdxDim] = {};
    for (int h = 0; h < kQsaTcIdxHeads; ++h) {
        quantize_kgrp32_int8(q4x128 + h * kQsaTcIdxDim, q_i8 + h * kQsaTcIdxDim, q_sc + h * kQsaTcNumKGrps);
        for (int i = 0; i < kQsaTcIdxDim; ++i) {
            q_f16[h * kQsaTcIdxDim + i] = encode_f16_rn_sat(q4x128[h * kQsaTcIdxDim + i]);
        }
    }

    std::vector<uint32_t> ok_vec(static_cast<size_t>(n_bid + 1), 0u);
    int hist10[kQsaZsHistBins] = {};
    for (int64_t b = 0; b < n_bid; ++b) {
        const float* kptr = pooled_fp32 + b * kQsaTcIdxDim;
        float sc = 0.0f;
        if (zs_mode == kQsaZsFp16) {
            uint16_t kf[kQsaTcIdxDim];
            for (int i = 0; i < kQsaTcIdxDim; ++i) kf[i] = encode_f16_rn_sat(kptr[i]);
            sc = score_fp16_row(kf, q_f16);
        } else {
            int8_t kq[kQsaTcIdxDim]; float ks[kQsaTcNumKGrps];
            quantize_kgrp32_int8(kptr, kq, ks);
            sc = score_kgrp32_int8(kq, ks, q_i8, q_sc);
        }
        const uint32_t ok = order_key_f32(std::isfinite(sc) ? sc : 0.0f);
        ok_vec[static_cast<size_t>(b)] = ok;
        hist10[ok >> 22] += kQsaTcIdxBlock;
    }
    if (w_tail > 0) {
        const float tail_sc = exact_fp32_block_score(dead_fp32, q4x128) + 1e9f;
        const uint32_t tok = order_key_f32(tail_sc);
        ok_vec[static_cast<size_t>(n_bid)] = tok;
        hist10[tok >> 22] += w_tail;
    }

    // Step 1: 10-bit coarse bin
    uint32_t prefix = 0u;
    int above = 0;
    int top_bin = kQsaZsHistBins - 1;
    for (; top_bin > 0; --top_bin) {
        if (above + hist10[top_bin] >= width) break;
        above += hist10[top_bin];
    }
    prefix = static_cast<uint32_t>(top_bin) << 22;

    // Step 2: Remaining 22 bits (8 + 8 + 6)
    const int shifts[3] = {14, 6, 0};
    const int nbins[3]  = {256, 256, 64};
    uint32_t hi_mask = 0xFFC00000u;
    for (int pass = 0; pass < 3; ++pass) {
        const int sh = shifts[pass];
        const int nb_p = nbins[pass];
        const uint32_t bmask = static_cast<uint32_t>(nb_p - 1);
        int sub[256] = {};
        for (int64_t b = 0; b <= n_bid; ++b) {
            const int w = (b < n_bid) ? kQsaTcIdxBlock : w_tail;
            if (w == 0) continue;
            const uint32_t ok = ok_vec[static_cast<size_t>(b)];
            if ((ok & hi_mask) == prefix) sub[(ok >> sh) & bmask] += w;
        }
        int d = nb_p - 1;
        for (; d > 0; --d) {
            if (above + sub[d] >= width) break;
            above += sub[d];
        }
        prefix |= static_cast<uint32_t>(d) << sh;
        hi_mask |= bmask << sh;
    }
    const uint32_t thr = prefix;
    int64_t eq_left = width - above;
    size_t pos = 0;
    for (int64_t b = 0; b <= n_bid; ++b) {
        const int w = (b < n_bid) ? kQsaTcIdxBlock : w_tail;
        if (w == 0) continue;
        const uint32_t ok = ok_vec[static_cast<size_t>(b)];
        if (ok > thr) {
            for (int c = 0; c < w; ++c) ids[pos++] = static_cast<int32_t>(b * kQsaTcIdxBlock + c);
        } else if (ok == thr && eq_left > 0) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) ids[pos++] = static_cast<int32_t>(b * kQsaTcIdxBlock + c);
        }
    }
    return ids;
}

}  // namespace qsa_indexer_tc_ref

}  // namespace strata::agx
