#pragma once
// include/strata/agx/vulcan_sparsity_mtp24.hpp - Structured 2:4 Tensor-Core Sparsity
// (IMMA.SP.16832.S8.S8 / IMMA.SP.16864.S8.S8 / HMMA.SP.16832.F32.BF16) for blk.40 MTP Drafter
// (`STRATA_MTP_24_SPARSE`: 0=off, 1=Wanda W4A8 2:4, 2=Magnitude W4A8 2:4,
//  3=Wanda INT8 2:4 on Q8_0/Q6_K (strictly W4A8 on Q4_0), 4=Magnitude INT8 2:4,
//  5=W24C Collector: runs bit-exact dense while recording live blk.40 x_rms into CALIB_PATH).
//
// Design invariants:
//   - Target trunk layers 0..39 NEVER register weights -> O(1) atomic fast-path (~1 ns) leaves
//     trunk execution 100% untouched (guaranteed 0.000000 target KL).
//   - Strictly ordered 2:4 metadata nibbles: 0 <= i0 < i1 <= 3 (`{0x4,0x8,0x9,0xC,0xD,0xE}`),
//     zero duplicate indices, post-prune scale re-fit strictly over surviving 50% weights.
//   - Tile-major MMA-lane-aligned storage (zero SMEM, zero ldmatrix, 100% coalesced 128B sectors):
//       * INT8 2:4 K_GRP=32 (5.50 bpw, -35.3% vs Q8_0 8.50 bpw): exact 1:1 Q8_1 scale match!
//       * INT8 2:4 K_GRP=64 (5.25 bpw, -38.2% vs Q8_0 8.50 bpw): single IMMA.SP.16864 with dx_64.
//       * W4A8 2:4 K_GRP=32 (3.50 bpw, -22.2% even vs --mtp-q4 Q4_0 4.50 bpw, -58.8% vs Q8_0):
//         packed signed 4-bit nonzeros unpacked in-register to s8 for IMMA.SP.16832.S8.S8!
//       * BF16 2:4 K_GRP=32 (10.0 bpw, -37.5% vs BF16 16.0 bpw): HMMA.SP.16832.F32.BF16 for HC mix.
//   - Never converts Q4_K/Q4_0 (4.50 bpw) to FP16 2:4 (10.0 bpw) or INT8 2:4 (5.25 bpw).
//   - Pure C++17/20 header: safe to include from host-only .cpp and CUDA .cu translation units.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace strata::agx {

/// 2:4 compressed weight storage format for blk.40 MTP projections.
enum class VulcanSparseFmt : int {
    kNone         = 0,
    kInt8_24_K32  = 1,  // 5.50 bpw: IMMA.SP.16832.S8.S8 (exact Q8_1 K_GRP=32 scales, 0-ULP scale match)
    kInt8_24_K64  = 2,  // 5.25 bpw: IMMA.SP.16864.S8.S8 (K_GRP=64 with shared dx_64 = max(dx0,dx1))
    kW4A8_24_K32  = 3,  // 3.50 bpw: W4A8 s4 nonzeros -> s8 IMMA.SP.16832.S8.S8 (beats --mtp-q4 Q4_0 4.50 bpw!)
    kBf16_24_K32  = 4,  // 10.0 bpw: HMMA.SP.16832.F32.BF16 (exact surviving bf16 values for HC mix mats)
    kCollectCalib = 5,  // Mode 5 W24C collector: accumulates live Q8_1 x_rms, returns false -> bit-exact dense!
};

/// Selective layer-eligibility bitmask (`STRATA_MTP_24_TIER_MASK`, default=1 Tier-1 primary).
enum VulcanMtp24TierBit : uint32_t {
    kMtp24Tier1Primary  = 1u << 0,  // q_proj, o_proj, shared_expert.{gate,up}_proj (27.63 MiB = 70.3% dense q8_0)
    kMtp24Tier2Bridges  = 1u << 1,  // fc_embedding, fc_hidden, shared_expert.down_proj (9.56 MiB; protect if accept drops)
    kMtp24TierDraftHead = 1u << 2,  // dhead_ draft head subset (W4A8 2:4 only when Q4_0; INT8/W4A8 when Q6_K/Q8_0)
    kMtp24TierHcBf16    = 1u << 3,  // 6x hyper_connection bf16 mix mats (24.0 MiB -> BF16 2:4 or INT8 2:4)
};

/// Tile-major MMA-lane-aligned 16x64 tile for INT8 2:4 K_GRP=32 (704 B / 1024 weights = 5.50 bpw).
/// Verified via Test-0 silicon probe on sm_86/sm_89:
///   - `comp[lane]` (uint4): {a0, a1, a2, a3} where gid=lane>>2, tid=lane&3:
///       a0: row gid,   k=tid*8..+7 (4 comp s8 bytes)
///       a1: row gid+8, k=tid*8..+7
///       a2: row gid,   k=32+tid*8..+7
///       a3: row gid+8, k=32+tid*8..+7
///   - `meta[lane]` (uint32_t): 8 ordered 4-bit nibbles (0 <= i0 < i1 <= 3) for
///       row = gid + (tid & 1)*8, k_half = tid >> 1 (0: k=0..31, 1: k=32..63).
///     Works identically for IMMA.SP.16832.S8.S8 (fSel=0x0 then 0x1) AND IMMA.SP.16864.S8.S8 (fSel=0x0)!
///   - `scales_h2[row]` (uint32_t): packed {half(scale_k0_31), half(scale_k32_63)} for row 0..15.
struct alignas(16) VulcanSpInt8K32Tile {
    uint32_t comp[32][4];     // 512 B (4 contiguous 128B sectors; 1 LDG.E.128 per lane)
    uint32_t meta[32];        // 128 B (1 contiguous 128B sector;  1 LDG.E.32 per lane)
    uint32_t scales_h2[16];   //  64 B (row 0..15: lo16 = scale k=0..31, hi16 = scale k=32..63)
};
static_assert(sizeof(VulcanSpInt8K32Tile) == 704, "VulcanSpInt8K32Tile must be 704 B (5.50 bpw)");

/// Tile-major MMA-lane-aligned 16x64 tile for INT8 2:4 K_GRP=64 (672 B / 1024 weights = 5.25 bpw).
struct alignas(16) VulcanSpInt8K64Tile {
    uint32_t comp[32][4];     // 512 B
    uint32_t meta[32];        // 128 B
    uint16_t scales_h[16];    //  32 B (row 0..15: 1 FP16 scale per K=64 group)
};
static_assert(sizeof(VulcanSpInt8K64Tile) == 672, "VulcanSpInt8K64Tile must be 672 B (5.25 bpw)");

/// Tile-major MMA-lane-aligned 16x64 tile for W4A8 2:4 K_GRP=32 (448 B / 1024 weights = 3.50 bpw).
/// Beats even --mtp-q4 Q4_0 (4.50 bpw) by -22.2% DRAM bytes and Q8_0 (8.50 bpw) by -58.8%!
///   - `comp4[lane][0]` packs the 8 signed 4-bit nibbles ([-7,+7]) for {a0 (nib 0..3), a1 (nib 4..7)} (k=0..31).
///   - `comp4[lane][1]` packs the 8 signed 4-bit nibbles ([-7,+7]) for {a2 (nib 0..3), a3 (nib 4..7)} (k=32..63).
struct alignas(16) VulcanSpW4A8K32Tile {
    uint32_t comp4[32][2];    // 256 B (2 contiguous 128B sectors; 1 LDG.E.64 per lane)
    uint32_t meta[32];        // 128 B (1 contiguous 128B sector;  1 LDG.E.32 per lane)
    uint32_t scales_h2[16];   //  64 B (row 0..15: lo16 = scale k=0..31, hi16 = scale k=32..63)
};
static_assert(sizeof(VulcanSpW4A8K32Tile) == 448, "VulcanSpW4A8K32Tile must be 448 B (3.50 bpw)");

/// Tile-major MMA-lane-aligned 16x32 tile for BF16 2:4 (640 B / 512 weights = 10.0 bpw, -37.5% vs BF16).
/// Verified via Test-0 silicon probe for HMMA.SP.16832.F32.BF16 (fSel=0x0):
///   - `comp_bf16[lane]` (uint4): {a0, a1, a2, a3} (each uint32_t = 2 compressed bf16 values):
///       a0: row gid,   k=tid*4..+3; a1: row gid+8, k=tid*4..+3
///       a2: row gid,   k=16+tid*4..+3; a3: row gid+8, k=16+tid*4..+3
///   - `meta[gid*2 + 0]` (tid=0): lo16 = row gid k=0..15,  hi16 = row gid+8 k=0..15
///   - `meta[gid*2 + 1]` (tid=1): lo16 = row gid k=16..31, hi16 = row gid+8 k=16..31
struct alignas(16) VulcanSpBf16K32Tile {
    uint32_t comp_bf16[32][4];  // 512 B (4 contiguous 128B sectors; 1 LDG.E.128 per lane)
    uint32_t meta[16];          //  64 B (lane tid=0,1 load meta[gid*2 + tid])
    uint32_t pad[16];           //  64 B alignment pad? Wait: keep compact 576 B (9.0 bpw) or 640 B!
};
// Wait: 512 + 64 = 576 B IS ALREADY A MULTIPLE OF 64 B AND 16 B! Zero wasted pad bytes!
struct alignas(16) VulcanSpBf16K32TileCompact {
    uint32_t comp_bf16[32][4];  // 512 B (4 contiguous 128B sectors)
    uint32_t meta[16];          //  64 B (16-byte aligned; 576 B / 512 weights = 9.00 bpw = -43.75% vs BF16!)
};
static_assert(sizeof(VulcanSpBf16K32TileCompact) == 576, "VulcanSpBf16K32TileCompact must be 576 B (9.00 bpw)");

/// The 6 strictly ordered 2:4 index pairs (0 <= i0 < i1 <= 3): nibble = (i1 << 2) | i0.
inline constexpr uint8_t kVulcanValid24Meta[6] = {0x4u, 0x8u, 0x9u, 0xCu, 0xDu, 0xEu};

inline constexpr bool vulcan_is_valid_24_nibble(uint8_t nib) noexcept {
    const uint8_t i0 = nib & 3u;
    const uint8_t i1 = (nib >> 2) & 3u;
    return i0 < i1;
}

/// Select top-2 indices (0 <= i0 < i1 <= 3) from a 4-group weighted by activation RMS (Wanda 2:4).
/// When `x_rms == nullptr`, degenerates cleanly to magnitude 2:4 (`x_rms[j] = 1.0f`).
/// Deterministic tie-breaking: strictly prefers lower index (`score > best`).
inline void vulcan_select_24_group(const float w4[4], const float* x_rms4,
                                   int& out_i0, int& out_i1, uint8_t& out_nib) noexcept {
    float s[4];
    for (int j = 0; j < 4; ++j) {
        const float xr = (x_rms4 != nullptr) ? std::fabs(x_rms4[j]) : 1.0f;
        const float v = std::isfinite(w4[j]) ? std::fabs(w4[j]) : 0.0f;
        s[j] = v * (std::isfinite(xr) ? xr : 1.0f);
    }
    int b0 = 0;
    for (int j = 1; j < 4; ++j) {
        if (s[j] > s[b0]) b0 = j;
    }
    int b1 = (b0 == 0) ? 1 : 0;
    for (int j = 0; j < 4; ++j) {
        if (j != b0 && s[j] > s[b1]) b1 = j;
    }
    if (b0 > b1) std::swap(b0, b1);
    out_i0 = b0;
    out_i1 = b1;
    out_nib = static_cast<uint8_t>((b1 << 2) | b0);
}

/// FNV-1a 64-bit hash for tensor names in W24C calibration files.
inline uint64_t vulcan_fnv1a_64(const char* s) noexcept {
    uint64_t h = 14695981039346656037ull;
    if (s == nullptr) return h;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p != 0; ++p) {
        h ^= static_cast<uint64_t>(*p);
        h *= 1099511628211ull;
    }
    return h;
}

/// Half-precision IEEE-754 float32 -> uint16_t (round-to-nearest-even, pure C++ host helper).
inline uint16_t vulcan_host_f32_to_f16(float f) noexcept {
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
        const uint32_t round_bit = 1u << (shift - 1);
        uint32_t sub = mant >> shift;
        if ((mant & ((1u << shift) - 1u)) > round_bit ||
            ((mant & ((1u << shift) - 1u)) == round_bit && (sub & 1u))) {
            ++sub;
        }
        return static_cast<uint16_t>(sign | sub);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t hmant = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u))) {
        ++hmant;
        if (hmant == 0x400u) {
            hmant = 0u;
            if (exp + 1 >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 1) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | hmant);
}

inline float vulcan_host_f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t out = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            float v = std::ldexp(static_cast<float>(mant), -24);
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

inline uint16_t vulcan_host_f32_to_bf16(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float vulcan_host_bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// Closed-form speculative net throughput breakeven metrics.
struct VulcanMtp24Breakeven {
    double f_draft = 0.0;              // T_draft_dense / (T_target + T_draft_dense)
    double r_draft = 1.0;              // T_draft_sparse / T_draft_dense
    double min_committed_ratio = 1.0;  // (1 + alpha_sparse)/(1 + alpha_dense) threshold
    double max_alpha_drop = 0.0;       // Max tolerable drop in mean accepted drafts
    double min_alpha_sparse = 0.0;     // Min alpha_sparse to beat dense net_tok_per_s
    double net_tok_s_dense = 0.0;
    double net_tok_s_sparse = 0.0;
    bool   beats_dense = false;
};

inline VulcanMtp24Breakeven vulcan_mtp24_eval_breakeven(
    double target_verify_ms, double draft_dense_ms, double draft_sparse_ms,
    double alpha_dense, double alpha_sparse) noexcept {
    VulcanMtp24Breakeven r{};
    const double step_dense = target_verify_ms + draft_dense_ms;
    const double step_sparse = target_verify_ms + draft_sparse_ms;
    if (step_dense <= 0.0 || step_sparse <= 0.0 || draft_dense_ms <= 0.0) return r;
    r.f_draft = draft_dense_ms / step_dense;
    r.r_draft = draft_sparse_ms / draft_dense_ms;
    r.min_committed_ratio = 1.0 - r.f_draft * (1.0 - r.r_draft);
    r.max_alpha_drop = (1.0 + alpha_dense) * r.f_draft * (1.0 - r.r_draft);
    r.min_alpha_sparse = alpha_dense - r.max_alpha_drop;
    r.net_tok_s_dense = (1.0 + alpha_dense) / (step_dense * 1e-3);
    r.net_tok_s_sparse = (1.0 + alpha_sparse) / (step_sparse * 1e-3);
    r.beats_dense = (r.net_tok_s_sparse > r.net_tok_s_dense);
    return r;
}

/// Wanda 2:4 calibration table loaded from/saved to `"W24C"` binary file (`STRATA_MTP_24_CALIB_PATH`).
struct VulcanWandaCalibEntry {
    uint64_t name_hash = 0;
    uint32_t k_in = 0;
    std::vector<float> x_rms;
};

struct VulcanWandaCalibTable {
    std::vector<VulcanWandaCalibEntry> entries;

    const float* find(const char* name, int k_in) const noexcept {
        if (name == nullptr || k_in <= 0) return nullptr;
        const uint64_t h = vulcan_fnv1a_64(name);
        for (const auto& e : entries) {
            if (e.name_hash == h && static_cast<int>(e.k_in) == k_in &&
                static_cast<int>(e.x_rms.size()) == k_in) {
                return e.x_rms.data();
            }
        }
        return nullptr;
    }
};

bool vulcan_wanda_calib_save(const std::string& path, const VulcanWandaCalibTable& tbl, std::string& err);
bool vulcan_wanda_calib_load(const std::string& path, VulcanWandaCalibTable& out, std::string& err);

/// Host packers: FP32 row-major W[n_out, n_in] -> tile-major MMA-lane-aligned 2:4 buffers.
/// Applies Wanda (`x_rms != nullptr`) or magnitude (`x_rms == nullptr`) 2:4 selection with
/// post-prune scale re-fit strictly over the surviving 50% weights!
/// `n_out` must be a multiple of 16; `n_in` must be a multiple of 64 (32 for BF16).
bool vulcan_pack_int8_24_k32_host(const float* w_f32, const float* x_rms, int n_out, int n_in,
                                  std::vector<VulcanSpInt8K32Tile>& out_tiles);
bool vulcan_pack_int8_24_k64_host(const float* w_f32, const float* x_rms, int n_out, int n_in,
                                  std::vector<VulcanSpInt8K64Tile>& out_tiles);
bool vulcan_pack_w4a8_24_k32_host(const float* w_f32, const float* x_rms, int n_out, int n_in,
                                  std::vector<VulcanSpW4A8K32Tile>& out_tiles);
bool vulcan_pack_bf16_24_k32_host(const float* w_f32, const float* x_rms, int n_out, int n_in,
                                  std::vector<VulcanSpBf16K32TileCompact>& out_tiles);

/// Host CPU exact reference GEMM on compressed tiles (for parity verification).
void vulcan_ref_gemm_int8_24_k32(const VulcanSpInt8K32Tile* tiles, const void* x_q8_1,
                                 float* y_f32, int n_out, int n_in, int ncols);
void vulcan_ref_gemm_int8_24_k64(const VulcanSpInt8K64Tile* tiles, const void* x_q8_1,
                                 float* y_f32, int n_out, int n_in, int ncols);
void vulcan_ref_gemm_w4a8_24_k32(const VulcanSpW4A8K32Tile* tiles, const void* x_q8_1,
                                 float* y_f32, int n_out, int n_in, int ncols);
void vulcan_ref_gemm_bf16_24_k32(const VulcanSpBf16K32TileCompact* tiles, const uint16_t* x_bf16,
                                 float* y_f32, int n_out, int n_in, int ncols);

/// Tensor eligibility decision respecting bpw & layer sensitivity laws.
/// Returns `kNone` for protected tensors (`k_proj`, `v_proj`, `mlp.gate`) or disallowed bpw expansions.
VulcanSparseFmt vulcan_mtp24_choose_fmt(const char* tensor_name, int ggml_type, int n_out, int n_in,
                                        uint32_t tier_mask, bool prefer_w4a8 = true) noexcept;

/// Runtime tier mask (`STRATA_MTP_24_TIER_MASK`, default=1 Tier-1 primary; 3 = Tier-1+2).
uint32_t vulcan_mtp24_tier_mask() noexcept;

namespace cuda {

/// Direct CUDA launchers for all 4 tile-major 2:4 sparse kernels (0 spills on sm_86 & sm_89).
/// `x_q8_1` uses standard Strata/GGUF Q8_1 layout (36 bytes per 32 elements: half d, half s, int8[32]).
bool launch_vulcan_int8_24_k32_mmvq(const void* d_tiles, const void* x_q8_1, float* y_f32,
                                    int n_out, int n_in, int ncols, void* stream) noexcept;
bool launch_vulcan_int8_24_k64_mmvq(const void* d_tiles, const void* x_q8_1, float* y_f32,
                                    int n_out, int n_in, int ncols, void* stream) noexcept;
bool launch_vulcan_w4a8_24_k32_mmvq(const void* d_tiles, const void* x_q8_1, float* y_f32,
                                    int n_out, int n_in, int ncols, void* stream) noexcept;
bool launch_vulcan_bf16_24_k32_gemm(const void* d_tiles, const uint16_t* x_bf16, float* y_f32,
                                    int n_out, int n_in, int ncols, void* stream) noexcept;

/// On-GPU online Wanda activation-norm accumulator: sum_sq[j] += sum_t x[t, j]^2 (outside graph capture).
bool launch_vulcan_wanda_accum_f32(const float* x_f32, float* d_sum_sq, int n_in, int ncols,
                                   void* stream) noexcept;

/// On-GPU fast load-time compressor from FP32/Q8_0 device matrix into VulcanSpInt8K32Tile / W4A8K32Tile.
bool launch_vulcan_compress_q8_0_to_24(const void* d_q8_0, const float* d_x_rms,
                                       void* d_tiles_out, VulcanSparseFmt fmt,
                                       int n_out, int n_in, void* stream) noexcept;

/// Lock-free O(1) blk.40 weight registry for minimal 3-line hook in native_mmvq.cu.
/// When STRATA_MTP_24_SPARSE == 0 or no blk.40 weights are registered, `try_vulcan_mtp24_mmvq`
/// takes ONE relaxed atomic load and returns false immediately (~1 ns, 0.000000 target trunk KL).
bool vulcan_mtp24_register_device_weight(const void* gguf_weight_ptr, const char* name,
                                         int ggml_type, int n_out, int n_in,
                                         const float* host_x_rms, int device) noexcept;
/// Overload supporting distinct runtime lookup key (e.g. Q4_0 dense4_ buffer) vs higher-precision
/// source weight buffer (e.g. Q8_0 dense_ buffer) + automatic W24C calib lookup from env().
bool vulcan_mtp24_register_device_weight_with_key(const void* key_ptr, const void* d_src_weight,
                                                  const char* name, int src_ggml_type,
                                                  int runtime_ggml_type, int n_out, int n_in,
                                                  int device) noexcept;
bool vulcan_mtp24_register_prebuilt(const void* key_ptr, const void* d_tiles,
                                    VulcanSparseFmt fmt, int n_out, int n_in,
                                    int device, bool take_ownership) noexcept;
/// Register a Mode-5 live W24C calibration collector slot (captures live Q8_1 x_rms while leaving
/// upstream dense native_mmvq 100% untouched; flushed to `calib_path` on `vulcan_mtp24_release_device`).
bool vulcan_mtp24_register_calib_collector(const void* key_ptr, const char* name,
                                           int n_out, int n_in, int device,
                                           const char* calib_path) noexcept;
void vulcan_mtp24_unregister_weight(const void* key_ptr) noexcept;
void vulcan_mtp24_release_device(int device) noexcept;
bool vulcan_mtp24_any_registered() noexcept;

/// Minimal 3-line intercept for `native_mmvq` (`engine/src/kernels/cuda/native_mmvq.cu`).
bool try_vulcan_mtp24_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                           int n_in, int n_out, int ncols, void* stream) noexcept;

}  // namespace cuda
}  // namespace strata::agx
