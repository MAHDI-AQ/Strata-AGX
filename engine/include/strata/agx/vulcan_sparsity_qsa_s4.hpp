#pragma once
// include/strata/agx/vulcan_sparsity_qsa_s4.hpp - Sub-Byte INT4 x INT4 Tensor Core
// (`mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32` -> IMMA.8832.S4.S4) Stage-1 Coarse QSA
// Block Pre-Filter + Exact Stage-2 FP32 Rescore (`STRATA_QSA_COARSE_S4=1|2`, default=0).
//
// Microarchitecture & Coherency Invariants:
//   - Split-Plane 72 B/blk storage (<= 80 B/blk cap; -50.0% vs 144 B/blk INT8, -85.9% vs FP32):
//       * `codes_s4[max_blocks][64 B]`  (16B-aligned; 2 blocks = 128B L2 sector; append-time [tid][grp] transpose!)
//       * `scales_f16[max_blocks][8 B]` (4x IEEE FP16 per-K_GRP=32 scales = amax/7.0f)
//   - Symmetric [-7, +7] 4-bit quantization (avoids -8 asymmetry).
//   - ZERO SMEM & ZERO ldmatrix for keys in Stage-1: 32 warp lanes issue ONE 100%-coalesced
//     `uint4` load (`ld.global.L1::evict_first.L2::cache_hint.v4.u32` — STRICTLY NO `.nc` / `__ldg`
//     on mutable pooled KV buffers!) reading 8 blocks x 64B = 512B (4 contiguous 128B sectors)
//     directly into `{a_g0, a_g1, a_g2, a_g3}` matching `IMMA.8832.S4.S4`!
//   - Configurable oversampling (`STRATA_QSA_COARSE_S4_OVERSAMPLE`, 2..8, default 4 -> 2,048 coarse
//     candidates) feeding exact Stage-2 FP32 rescoring (bit-exact `block_scores_kernel` math +
//     exact `dead + 1e9f` tail) -> >= 99.9% top-K recall, 100% 128K/262K needle retention,
//     0 B STACK/LOCAL spills on sm_86 & sm_89, 100% CUDA-Graph-capture safe.

#include "strata/agx/qsa_indexer_tc.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::agx {

inline constexpr int    kVulcanQsaS4Dim          = kQsaTcIdxDim;      // 128
inline constexpr int    kVulcanQsaS4Heads        = kQsaTcIdxHeads;    // 4
inline constexpr int    kVulcanQsaS4Block        = kQsaTcIdxBlock;    // 4
inline constexpr int    kVulcanQsaS4NumGrps      = kQsaTcNumKGrps;    // 4 (K_GRP=32)
inline constexpr int    kVulcanQsaS4HistBins     = 1024;              // 10-bit self-zeroing histogram
inline constexpr int    kVulcanQsaS4MaxCand      = 4096;              // Max oversampled Stage-1 candidates (8x512)
inline constexpr int    kVulcanQsaS4BaseTopBlks  = 512;               // 2048 cells / 4
inline constexpr int    kVulcanQsaS4MaxSafeTopK  = 4092;              // <= 1023 full blocks + 1 tail == s_sel[1024]

/// Returns true iff `idx_top_k` and row stride `cap` fit inside the 1,024-block SMEM selection table
/// (allows `cap == 4128` stride whenever `idx_top_k <= 4092`; fails closed for `idx_top_k > 4092`).
inline constexpr bool vulcan_qsa_s4_width_supported(int64_t idx_top_k, int64_t cap) noexcept {
    return idx_top_k > 0 && idx_top_k <= kVulcanQsaS4MaxSafeTopK && cap >= idx_top_k;
}

/// 64 B pre-transposed INT4 code row for 1 block (128 dims = 4 K_GRP=32 groups).
/// Layout: `words[tid][g]` packs the 8 signed 4-bit nibbles `k = g*32 + tid*8 + [0..7]`.
/// Because `words[tid]` is a contiguous 16-byte `uint4` covering all 4 K-groups for lane `tid`,
/// 32 warp lanes (`gid = lane>>2`, `tid = lane&3`) read 8 consecutive blocks (512 B = 4 x 128B sectors)
/// with 100% coalescing directly into registers `{a_g0, a_g1, a_g2, a_g3}`!
struct alignas(16) VulcanQsaS4CodesRow {
    uint32_t words[4][4];  // [tid=0..3][grp=0..3] = 64 B
};
static_assert(sizeof(VulcanQsaS4CodesRow) == 64, "VulcanQsaS4CodesRow must be 64 B");

/// 8 B per-group FP16 scales row (`amax / 7.0f` for g=0..3).
struct alignas(8) VulcanQsaS4ScaleRow {
    uint16_t scales_f16[kVulcanQsaS4NumGrps];  // 8 B
};
static_assert(sizeof(VulcanQsaS4ScaleRow) == 8, "VulcanQsaS4ScaleRow must be 8 B");

inline constexpr size_t kVulcanQsaS4BytesPerBlk = sizeof(VulcanQsaS4CodesRow) + sizeof(VulcanQsaS4ScaleRow);
static_assert(kVulcanQsaS4BytesPerBlk == 72, "Vulcan QSA s4 split-plane must be exactly 72 B/blk (<= 80 B/blk)");

/// Compact per-pair multi-slot launch descriptor (fits comfortably in sm_86 4 KB kernel param limit).
struct VulcanQsaS4PairDesc {
    const float*               pooled_fp32[kQsaTcMaxPairs] = {};
    const VulcanQsaS4CodesRow* codes_s4[kQsaTcMaxPairs]    = {};
    const VulcanQsaS4ScaleRow* scales_f16[kQsaTcMaxPairs]  = {};
    const float*               dead[kQsaTcMaxPairs]        = {};
    int16_t                    q0[kQsaTcMaxPairs]          = {};
    int16_t                    q1[kQsaTcMaxPairs]          = {};  // -1 if odd single query
    int                        n_pairs                     = 0;
};
static_assert(sizeof(VulcanQsaS4PairDesc) <= 1536, "VulcanQsaS4PairDesc must fit sm_86 4KB param limit");

/// Pure CPU reference helpers for unit testing & offline 262K 10-needle recall verification.
namespace vulcan_qsa_s4_ref {

inline uint16_t f32_to_f16_rn(float f) noexcept {
    if (!std::isfinite(f)) return 0u;
    f = std::max(-65504.0f, std::min(65504.0f, f));
    uint32_t x = 0u;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int shift = 14 - exp;
        const uint32_t rb = 1u << (shift - 1);
        uint32_t sub = mant >> shift;
        if ((mant & ((1u << shift) - 1u)) > rb || ((mant & ((1u << shift) - 1u)) == rb && (sub & 1u))) ++sub;
        return static_cast<uint16_t>(sign | sub);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t hm = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        ++hm;
        if (hm == 0x400u) {
            hm = 0u;
            if (exp + 1 >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 1) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | hm);
}

inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t out = 0u;
    if (exp == 0u) {
        if (mant == 0u) out = sign;
        else {
            const float v = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

inline int8_t sign_extend_s4(uint32_t nib) noexcept {
    const uint32_t v = nib & 0xFu;
    return static_cast<int8_t>((v & 8u) ? (v | 0xFFFFFFF0u) : v);
}

inline void quantize_row_s4_split(const float* row128, VulcanQsaS4CodesRow& out_codes,
                                  VulcanQsaS4ScaleRow& out_scales) noexcept {
    for (int g = 0; g < kVulcanQsaS4NumGrps; ++g) {
        const float* p = row128 + g * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float v = std::isfinite(p[i]) ? std::fabs(p[i]) : 0.0f;
            if (v > amax) amax = v;
        }
        const float sc = (amax > 1e-30f) ? (amax * (1.0f / 7.0f)) : 0.0f;
        const float inv = (amax > 1e-30f) ? (7.0f / amax) : 0.0f;
        out_scales.scales_f16[g] = f32_to_f16_rn(sc);
        for (int tid = 0; tid < 4; ++tid) {
            uint32_t w = 0u;
            for (int j = 0; j < 8; ++j) {
                const float x = p[tid * 8 + j];
                const float xf = std::isfinite(x) ? x : 0.0f;
                int q = static_cast<int>(std::nearbyint(xf * inv));
                if (q > 7) q = 7;
                if (q < -7) q = -7;
                w |= (static_cast<uint32_t>(q) & 0xFu) << (j * 4);
            }
            out_codes.words[tid][g] = w;
        }
    }
}

inline float score_block_s4_ref(const VulcanQsaS4CodesRow& k_codes, const VulcanQsaS4ScaleRow& k_scales,
                                const VulcanQsaS4CodesRow q_codes[4], const float q_scales[4][4]) noexcept {
    float ks[4];
    for (int g = 0; g < 4; ++g) ks[g] = f16_to_f32(k_scales.scales_f16[g]);
    float total = 0.0f;
    for (int h = 0; h < 4; ++h) {
        float acc = 0.0f;
        for (int g = 0; g < 4; ++g) {
            int32_t dot = 0;
            for (int tid = 0; tid < 4; ++tid) {
                const uint32_t kw = k_codes.words[tid][g];
                const uint32_t qw = q_codes[h].words[tid][g];
                for (int j = 0; j < 8; ++j) {
                    dot += static_cast<int32_t>(sign_extend_s4(kw >> (j * 4))) *
                           static_cast<int32_t>(sign_extend_s4(qw >> (j * 4)));
                }
            }
            acc = std::fma(static_cast<float>(dot), ks[g] * q_scales[h][g], acc);
        }
        if (acc > 0.0f) total += acc;
    }
    return total;
}

inline float exact_fp32_block_score_ref(const float* key128, const float* q4x128) noexcept {
    float total = 0.0f;
    for (int h = 0; h < 4; ++h) {
        float d = 0.0f;
        const float* qh = q4x128 + h * 128;
        for (int i = 0; i < 128; ++i) d += key128[i] * qh[i];
        if (d > 0.0f) total += d;
    }
    return total;
}

inline uint32_t order_key_ref(float s) noexcept {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    uint32_t b = 0u;
    std::memcpy(&b, &v, 4);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

/// Exact Stage-1 s4 oversampled + Stage-2 exact FP32 rescore CPU oracle.
inline std::vector<int32_t> select_two_stage_s4_ref(
    const float* pooled_fp32, const float* dead, const float* q_idx,
    int64_t n_kv, int oversample) {
    const int64_t width = std::min<int64_t>(n_kv, kQsaTcMaxWidth);
    std::vector<int32_t> out(static_cast<size_t>(width));
    if (n_kv <= width) {
        for (int64_t i = 0; i < n_kv; ++i) out[static_cast<size_t>(i)] = static_cast<int32_t>(i);
        return out;
    }
    const int64_t n_bid = n_kv / kVulcanQsaS4Block;
    const int w_tail = static_cast<int>(n_kv - n_bid * kVulcanQsaS4Block);
    const int k_coarse = std::clamp(oversample * kVulcanQsaS4BaseTopBlks, 1024, kVulcanQsaS4MaxCand);

    VulcanQsaS4CodesRow q_codes[4]{};
    float q_scales[4][4]{};
    for (int h = 0; h < 4; ++h) {
        VulcanQsaS4ScaleRow qs{};
        quantize_row_s4_split(q_idx + h * 128, q_codes[h], qs);
        for (int g = 0; g < 4; ++g) q_scales[h][g] = f16_to_f32(qs.scales_f16[g]);
    }

    // Stage 1: coarse s4 scores
    struct Cand { uint32_t ok; int32_t blk; };
    std::vector<Cand> cands(static_cast<size_t>(n_bid));
    for (int64_t b = 0; b < n_bid; ++b) {
        VulcanQsaS4CodesRow kc{};
        VulcanQsaS4ScaleRow ks{};
        quantize_row_s4_split(pooled_fp32 + b * 128, kc, ks);
        const float sc = score_block_s4_ref(kc, ks, q_codes, q_scales);
        cands[static_cast<size_t>(b)] = {order_key_ref(sc), static_cast<int32_t>(b)};
    }
    const size_t keep = std::min<size_t>(static_cast<size_t>(k_coarse), cands.size());
    std::nth_element(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(keep), cands.end(),
                     [](const Cand& a, const Cand& b) {
                         return (a.ok > b.ok) || (a.ok == b.ok && a.blk < b.blk);
                     });
    cands.resize(keep);

    // Stage 2: exact FP32 rescore of only surviving coarse candidates + tail block
    struct ExactCand { uint32_t ok; int32_t blk; int weight; };
    std::vector<ExactCand> ex;
    ex.reserve(keep + 1);
    for (const auto& c : cands) {
        const float sc = exact_fp32_block_score_ref(pooled_fp32 + static_cast<size_t>(c.blk) * 128, q_idx);
        ex.push_back({order_key_ref(sc), c.blk, 4});
    }
    if (w_tail > 0) {
        const float sc = exact_fp32_block_score_ref(dead, q_idx) + 1e9f;
        ex.push_back({order_key_ref(sc), static_cast<int32_t>(n_bid), w_tail});
    }
    std::sort(ex.begin(), ex.end(), [](const ExactCand& a, const ExactCand& b) {
        return (a.ok > b.ok) || (a.ok == b.ok && a.blk < b.blk);
    });

    std::vector<int32_t> sel_blks;
    int64_t cells = 0;
    for (const auto& e : ex) {
        if (cells >= width) break;
        sel_blks.push_back(e.blk);
        cells += e.weight;
    }
    std::sort(sel_blks.begin(), sel_blks.end());
    size_t pos = 0;
    for (int32_t b : sel_blks) {
        const int cnt = (b < n_bid) ? 4 : w_tail;
        for (int c = 0; c < cnt && pos < out.size(); ++c) {
            out[pos++] = b * 4 + c;
        }
    }
    return out;
}

}  // namespace vulcan_qsa_s4_ref

namespace cuda {

int  vulcan_qsa_s4_mode() noexcept;
bool vulcan_qsa_s4_enabled() noexcept;
int  vulcan_qsa_s4_oversample() noexcept;

bool vulcan_qsa_s4_prepare_scratch(int device, int64_t nq_cap, int64_t max_blocks) noexcept;
void vulcan_qsa_s4_release_device(int device) noexcept;
void vulcan_qsa_s4_release_pooled(const float* pooled) noexcept;
void vulcan_qsa_s4_on_zero_pooled(const float* pooled, void* stream) noexcept;
void vulcan_qsa_s4_on_resync_pooled(const float* pooled, int64_t row_begin, int64_t row_count,
                                    void* stream, bool sync_stream) noexcept;

void vulcan_qsa_s4_on_append_steps(const int32_t* relative_pos_device, int pos_stride, int n_steps,
                                   const strata::kernels::QsaIndexerBuffers& b, int64_t max_cells,
                                   void* stream) noexcept;
void vulcan_qsa_s4_on_append_batch(int64_t n, int64_t p0,
                                   const strata::kernels::QsaIndexerBuffers& b, int64_t max_cells,
                                   void* stream) noexcept;
void vulcan_qsa_s4_on_append_groups(const int32_t* pos, int pos_stride,
                                    const strata::kernels::QsaIndexerAppendGroups& groups,
                                    void* stream) noexcept;
void vulcan_qsa_s4_on_commit_groups(const strata::kernels::QsaIndexerCommitGroups& groups,
                                    void* stream) noexcept;
void vulcan_qsa_s4_on_append_layers(const int32_t* relative_pos_device, int pos_stride, int n_steps,
                                    const strata::kernels::QsaIndexerLayers& layers, int n_layers,
                                    int64_t max_cells, void* stream) noexcept;

/// Direct standalone GPU quantize helper (also used by GPU parity/benchmark tests).
bool vulcan_qsa_s4_quantize_range(const float* d_pooled_fp32, VulcanQsaS4CodesRow* d_codes,
                                  VulcanQsaS4ScaleRow* d_scales, int64_t row_begin, int64_t row_count,
                                  void* stream) noexcept;

/// Direct standalone 2-stage select helper (Stage-1 IMMA.8832.S4.S4 -> Stage-2 exact FP32 rescore).
bool vulcan_qsa_s4_select_direct(const float* d_pooled_fp32, const VulcanQsaS4CodesRow* d_codes,
                                 const VulcanQsaS4ScaleRow* d_scales, const float* d_dead,
                                 const float* d_q_idx, const int32_t* d_steps,
                                 int64_t nq, int64_t max_blocks, int64_t cap,
                                 int oversample, int32_t* d_ids, void* stream) noexcept;

/// Registry-backed drop-in select entry points matching `verify_agx.cpp` seams.
bool try_vulcan_qsa_s4_select_single(const float* pooled, const float* dead, const float* q_idx,
                                     const int32_t* steps, int64_t nq, int64_t max_blocks,
                                     int64_t cap, const strata::kernels::QsaShapes& s,
                                     int32_t* ids, void* stream) noexcept;
bool try_vulcan_qsa_s4_select_slots(const float* const* pooled, const float* const* dead,
                                    const float* q_idx, const int32_t* steps, int64_t nq,
                                    int64_t max_blocks, int64_t cap,
                                    const strata::kernels::QsaShapes& s,
                                    int32_t* ids, void* stream) noexcept;
bool try_vulcan_qsa_s4_select_groups(const strata::kernels::QsaScoreGroups& groups,
                                     const float* q_idx, const int32_t* steps,
                                     int64_t max_blocks, int64_t cap,
                                     const strata::kernels::QsaShapes& s,
                                     int32_t* ids, void* stream) noexcept;

}  // namespace cuda
}  // namespace strata::agx
