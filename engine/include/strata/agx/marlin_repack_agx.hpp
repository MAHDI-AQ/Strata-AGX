#pragma once
// include/strata/agx/marlin_repack_agx.hpp - Marlin-style pre-swizzled Tensor-Core weight repack
// (`pack-trunk40 v2`, opt-in `STRATA_MARLIN_REPACK=1`, default OFF) for NVIDIA sm_86 & sm_89.
//
// Designs a bit-exact, 100% invertible load-time / offline pre-swizzle layout for GGUF Q4_K,
// IQ4_XS, and IQ3_S weights mapped directly to the B-operand register fragment layout of
// `mma.sync.aligned.m16n8k32.row.col.s32.s8.{u8,s8}.s32`:
//   - Super-tile geometry: N_TILE = 16 output rows x K_TILE = 256 elements (4 x K=64 steps).
//   - Each warp lane l = 4*g + t (g in 0..7, t in 0..3) loads ONE 128-bit aligned `uint4`
//     (16 B/lane = 512 B/warp = 4 cache lines) per K=64 step directly into registers via
//     L2::evict_first -- ZERO weight SMEM, ZERO SMEM bank conflicts, ZERO weight barriers.
//   - Q4_K uses a zero-shift nibble-paired layout (`h=0` low nibbles, `h=1` high nibbles)
//     fed to `mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32` with `h=1` bytes = `16*q` in
//     [0..240] and exact power-of-2 scale fold `d_h1 = d * 0.0625f`:
//     unpacks 32 weights per lane with ONLY 8x `lop3.b32` (ZERO `SHF`, ZERO `PRMT`, 0 ULP).
//   - IQ4_XS pre-gathers each lane's 4 `b0` nibbles into bits [15:0] and 4 `b1` nibbles into
//     bits [31:16] with 64B-aligned tile strides (eliminating 136B misalignment & byte-gather shifts).
//   - IQ3_S pre-packs each lane's two 9-bit `iq3s_grid` indices + 8 sign bits into a single
//     aligned 32-bit word per (ni, h) (eliminating 110B misalignment & `qh`/`signs` scatter).
//
// Pure C++ header (opaque `void* stream`): safe for host-only TUs and offline CPU unit tests.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::agx {

inline constexpr int kMarlinTypeQ4K   = 12;
inline constexpr int kMarlinTypeIQ3S  = 21;
inline constexpr int kMarlinTypeIQ4XS = 23;

inline constexpr int kMarlinTileN = 16;   // 2 x N=8 mma.m16n8k32 B-tiles (ni = 0, 1)
inline constexpr int kMarlinTileK = 256;  // 1 super-block = 4 x K=64 steps (j64 = 0..3)

inline constexpr uint32_t kMarlinPackV2Version     = 2u;
inline constexpr uint32_t kMarlinFlagQ4KU8HiX16    = 1u << 0;
inline constexpr uint32_t kMarlinFlagTileN16K256   = 1u << 1;
inline constexpr uint32_t kMarlinFlagSignedLs8     = 1u << 2;
inline constexpr uint32_t kMarlinFlagIq3sBitpack26 = 1u << 3;

inline constexpr char kMarlinPackV2Magic[8] = {'S', 'T', 'R', 'M', 'R', 'V', '2', '\0'};

/// Self-describing 64-byte header for `pack-trunk40 v2` Marlin-swizzled tensor blobs.
struct alignas(64) MarlinPackV2Header {
    char     magic[8];          // "STRMRV2\0"
    uint16_t version;           // 2
    uint16_t quant_type;        // Q4_K=12, IQ4_XS=23, IQ3_S=21
    uint16_t tile_n;            // 16
    uint16_t tile_k;            // 256
    uint32_t tile_bytes;        // sizeof(MarlinTile*)
    uint32_t flags;             // kMarlinFlag*
    int64_t  n_rows;            // N (multiple of 16)
    int64_t  n_cols;            // K (multiple of 256)
    uint64_t payload_bytes;     // (n_rows / 16) * (n_cols / 256) * tile_bytes
    uint64_t src_fnv1a64;       // FNV-1a 64-bit checksum of original raw GGUF weight bytes
    uint64_t payload_fnv1a64;   // FNV-1a 64-bit checksum of packed Marlin payload bytes
};
static_assert(sizeof(MarlinPackV2Header) == 64, "MarlinPackV2Header must be 64 B (1 cache line)");

/// Pre-swizzled Q4_K super-tile (16 rows x 256 cols = 2,368 B vs 2,304 B raw = +2.78%, 64B aligned).
/// 100% bit-exact invertible to 16 raw `block_q4_K` structs (144 B each).
struct alignas(64) MarlinTileQ4K {
    // Neuron pairs p = ni*4 + t (ni in 0..1, t in 0..3 -> neurons n0 + ni*8 + 2*t + {0, 1}).
    // Each uint32_t holds exact raw `block_q4_K::dm` bits: low16 = fp16 d, high16 = fp16 dmin.
    uint32_t dm_pairs[8][2];          //   64 B (offset    0)
    // Per K=64 step j64 in 0..3, per neuron pair p in 0..7, per half-pair a/b in 0..1:
    //   byte 0 = sc(2*j64 + 0) in [0..63]
    //   byte 1 = mn(2*j64 + 0) in [0..63]
    //   byte 2 = sc(2*j64 + 1) in [0..63]
    //   byte 3 = mn(2*j64 + 1) in [0..63]
    uint32_t sm_pairs[4][8][2];       //  256 B (offset   64)
    // Per K=64 step j64 in 0..3, per warp lane l = 4*g + t in 0..31:
    //   qs[j64][l][0] = raw_blk[n0 + g].qs[32*j64 + 4*t .. +3]      (ni=0, k=0..15 / 32..47)
    //   qs[j64][l][1] = raw_blk[n0 + g].qs[32*j64 + 16 + 4*t .. +3] (ni=0, k=16..31 / 48..63)
    //   qs[j64][l][2] = raw_blk[n0+8+g].qs[32*j64 + 4*t .. +3]      (ni=1, k=0..15 / 32..47)
    //   qs[j64][l][3] = raw_blk[n0+8+g].qs[32*j64 + 16 + 4*t .. +3] (ni=1, k=16..31 / 48..63)
    // Low nibbles = h=0 (`& 0x0F0F0F0F`), high nibbles = h=1 (`& 0xF0F0F0F0` = 16*q in u8!).
    uint32_t qs[4][32][4];            // 2048 B (offset  320)
};
static_assert(sizeof(MarlinTileQ4K) == 2368, "MarlinTileQ4K must be 2,368 B (37 cache lines)");
static_assert(offsetof(MarlinTileQ4K, qs) == 320 && (offsetof(MarlinTileQ4K, qs) % 64) == 0,
              "MarlinTileQ4K::qs must be 64B-aligned");

/// Pre-swizzled IQ4_XS super-tile (16 rows x 256 cols = 2,240 B vs 2,176 B raw = +2.94%, 64B aligned).
/// Eliminates raw 136B misalignment and all nibble-gather shifts; 100% bit-exact invertible.
struct alignas(64) MarlinTileIQ4XS {
    // Neuron pairs p = ni*4 + t: low16 = fp16 d[2*t], high16 = fp16 d[2*t+1].
    uint32_t d_pairs[8];              //   32 B (offset    0)
    uint32_t reserved[8];             //   32 B (offset   32, zero-filled for deterministic SHA/CRC)
    // Per K=64 step j64 in 0..3, per neuron pair p in 0..7:
    //   byte 0 = int8(ls6(n_a, 2*j64 + 0) - 32) in [-32..+31]
    //   byte 1 = int8(ls6(n_b, 2*j64 + 0) - 32)
    //   byte 2 = int8(ls6(n_a, 2*j64 + 1) - 32)
    //   byte 3 = int8(ls6(n_b, 2*j64 + 1) - 32)
    uint32_t ls_pairs[4][8];          //  128 B (offset   64)
    // Per K=64 step j64 in 0..3, per warp lane l = 4*g + t in 0..31:
    //   qs[j64][l][0] = (ni=0, h=0): bits[15:0] = 4 nibbles for b0, bits[31:16] = 4 nibbles for b1
    //   qs[j64][l][1] = (ni=1, h=0): same for neuron n0 + 8 + g
    //   qs[j64][l][2] = (ni=0, h=1): same for sub-block 2*j64 + 1
    //   qs[j64][l][3] = (ni=1, h=1): same for neuron n0 + 8 + g, sub-block 2*j64 + 1
    uint32_t qs[4][32][4];            // 2048 B (offset  192)
};
static_assert(sizeof(MarlinTileIQ4XS) == 2240, "MarlinTileIQ4XS must be 2,240 B (35 cache lines)");
static_assert(offsetof(MarlinTileIQ4XS, qs) == 192 && (offsetof(MarlinTileIQ4XS, qs) % 64) == 0,
              "MarlinTileIQ4XS::qs must be 64B-aligned");

/// Pre-swizzled IQ3_S super-tile (16 rows x 256 cols = 2,240 B vs 1,760 B raw, 64B aligned).
/// Eliminates 110B misalignment and `qh`/`signs` scatter; 100% bit-exact invertible.
struct alignas(64) MarlinTileIQ3S {
    // Neuron pairs p = ni*4 + t: low16 = fp16 d[2*t], high16 = fp16 d[2*t+1].
    uint32_t d_pairs[8];              //   32 B (offset    0)
    uint32_t reserved[8];             //   32 B (offset   32, zero-filled)
    // Per K=64 step j64 in 0..3, per neuron pair p in 0..7:
    //   byte 0 = uint8((sc4(n_a, 2*j64 + 0) << 1) | 1) in {1,3,...,31}
    //   byte 1 = uint8((sc4(n_b, 2*j64 + 0) << 1) | 1)
    //   byte 2 = uint8((sc4(n_a, 2*j64 + 1) << 1) | 1)
    //   byte 3 = uint8((sc4(n_b, 2*j64 + 1) << 1) | 1)
    uint32_t sc5_pairs[4][8];         //  128 B (offset   64)
    // Per K=64 step j64 in 0..3, per warp lane l = 4*g + t in 0..31:
    //   slot 0=(ni=0,h=0), 1=(ni=1,h=0), 2=(ni=0,h=1), 3=(ni=1,h=1).
    //   Each uint32_t packs two 9-bit `iq3s_grid` indices + two 4-bit sign masks:
    //     bits [ 8: 0] = g_idx0 = qs[8*ib + t]     | (((qh[ib] >> t)     & 1) << 8)
    //     bits [12: 9] = sg0    = signs4(ib, t)
    //     bits [15:13] = 0
    //     bits [24:16] = g_idx1 = qs[8*ib + 4 + t] | (((qh[ib] >> (4+t)) & 1) << 8)
    //     bits [28:25] = sg1    = signs4(ib, 4 + t)
    //     bits [31:29] = 0
    uint32_t qs[4][32][4];            // 2048 B (offset  192)
};
static_assert(sizeof(MarlinTileIQ3S) == 2240, "MarlinTileIQ3S must be 2,240 B (35 cache lines)");
static_assert(offsetof(MarlinTileIQ3S, qs) == 192 && (offsetof(MarlinTileIQ3S, qs) % 64) == 0,
              "MarlinTileIQ3S::qs must be 64B-aligned");

/// Canonical 80 B / 64-element Q8_1 activation block (identical to `moe_prefill_i8_2cta_agx.cu`).
struct alignas(16) MarlinActQ81Block64 {
    int8_t qs[64];     // 64 signed int8 quantized activations (2 x 32 sub-blocks)
    float  d0;         // scale for elements [0..31]
    float  d1;         // scale for elements [32..63]
    float  s0;         // exact integer sum(qs[0..31]) stored as float
    float  s1;         // exact integer sum(qs[32..63]) stored as float
};
static_assert(sizeof(MarlinActQ81Block64) == 80, "MarlinActQ81Block64 must match canonical 80B Q8_1");

// =================================================================================================
// Query, FNV-1a Integrity, and Bit-Exact Invertible CPU Repack / Unpack API
// =================================================================================================

constexpr bool marlin_v2_type_supported(int quant_type) noexcept {
    return quant_type == kMarlinTypeQ4K || quant_type == kMarlinTypeIQ4XS || quant_type == kMarlinTypeIQ3S;
}

constexpr size_t marlin_v2_raw_block_bytes(int quant_type) noexcept {
    return quant_type == kMarlinTypeQ4K ? 144u
         : quant_type == kMarlinTypeIQ4XS ? 136u
         : quant_type == kMarlinTypeIQ3S ? 110u
         : 0u;
}

constexpr size_t marlin_v2_tile_bytes(int quant_type) noexcept {
    return quant_type == kMarlinTypeQ4K ? sizeof(MarlinTileQ4K)
         : quant_type == kMarlinTypeIQ4XS ? sizeof(MarlinTileIQ4XS)
         : quant_type == kMarlinTypeIQ3S ? sizeof(MarlinTileIQ3S)
         : 0u;
}

inline size_t marlin_v2_payload_bytes(int quant_type, int64_t n_rows, int64_t n_cols) noexcept {
    if (!marlin_v2_type_supported(quant_type) || n_rows <= 0 || n_cols <= 0) return 0u;
    if ((n_rows % kMarlinTileN) != 0 || (n_cols % kMarlinTileK) != 0) return 0u;
    const size_t n_tiles = static_cast<size_t>(n_rows / kMarlinTileN);
    const size_t k_tiles = static_cast<size_t>(n_cols / kMarlinTileK);
    const size_t tile_b  = marlin_v2_tile_bytes(quant_type);
    constexpr size_t kMaxSize = ~static_cast<size_t>(0u);
    if (tile_b == 0u || n_tiles > kMaxSize / k_tiles) return 0u;
    const size_t total_tiles = n_tiles * k_tiles;
    if (total_tiles > kMaxSize / tile_b) return 0u;
    return total_tiles * tile_b;
}

inline size_t marlin_v2_raw_bytes(int quant_type, int64_t n_rows, int64_t n_cols) noexcept {
    if (!marlin_v2_type_supported(quant_type) || n_rows <= 0 || n_cols <= 0) return 0u;
    if ((n_rows % kMarlinTileN) != 0 || (n_cols % kMarlinTileK) != 0) return 0u;
    const size_t rows = static_cast<size_t>(n_rows);
    const size_t k_tiles = static_cast<size_t>(n_cols / kMarlinTileK);
    const size_t blk_b = marlin_v2_raw_block_bytes(quant_type);
    constexpr size_t kMaxSize = ~static_cast<size_t>(0u);
    if (blk_b == 0u || rows > kMaxSize / k_tiles) return 0u;
    const size_t total_blks = rows * k_tiles;
    if (total_blks > kMaxSize / blk_b) return 0u;
    return total_blks * blk_b;
}

uint64_t marlin_fnv1a64(const void* data, size_t bytes) noexcept;

// Raw-tile repack & inverse unpack (tile-major [n_tile][k_tile], bit-exact invertible).
bool repack_q4_k_to_marlin_v2(const void* src_q4k, MarlinTileQ4K* dst_tiles, int64_t n_rows, int64_t n_cols) noexcept;
bool unpack_marlin_v2_to_q4_k(const MarlinTileQ4K* src_tiles, void* dst_q4k, int64_t n_rows, int64_t n_cols) noexcept;

bool repack_iq4_xs_to_marlin_v2(const void* src_iq4xs, MarlinTileIQ4XS* dst_tiles, int64_t n_rows, int64_t n_cols) noexcept;
bool unpack_marlin_v2_to_iq4_xs(const MarlinTileIQ4XS* src_tiles, void* dst_iq4xs, int64_t n_rows, int64_t n_cols) noexcept;

bool repack_iq3_s_to_marlin_v2(const void* src_iq3s, MarlinTileIQ3S* dst_tiles, int64_t n_rows, int64_t n_cols) noexcept;
bool unpack_marlin_v2_to_iq3_s(const MarlinTileIQ3S* src_tiles, void* dst_iq3s, int64_t n_rows, int64_t n_cols) noexcept;

// Self-describing `pack-trunk40 v2` container encode / decode / validate.
bool pack_trunk40_v2_encode(int quant_type, const void* src_raw, int64_t n_rows, int64_t n_cols,
                            std::vector<uint8_t>& out_blob, std::string* err = nullptr);
bool pack_trunk40_v2_validate(const void* blob, size_t blob_bytes, MarlinPackV2Header* out_hdr = nullptr,
                              std::string* err = nullptr) noexcept;
bool pack_trunk40_v2_decode(const void* blob, size_t blob_bytes, std::vector<uint8_t>& out_raw,
                            MarlinPackV2Header* out_hdr = nullptr, std::string* err = nullptr);

// =================================================================================================
// Offline CPU Bit-Exact Reference & Warp-Lane MMA Simulator (0-ULP Verification)
// =================================================================================================

/// Quantize FP32 activation matrix X[M, K] into canonical 80 B/64-elem Q8_1 blocks.
bool marlin_quantize_act_f32_to_q8_1_cpu(const float* x_f32, MarlinActQ81Block64* dst_q8,
                                         int64_t M, int64_t K) noexcept;

/// Exact raw-quant x canonical-Q8_1 CPU reference GEMM (exact integer dot + L431-safe contraction).
bool marlin_raw_quant_gemm_q8_1_cpu_ref(int quant_type, const MarlinActQ81Block64* act_q8,
                                        const void* raw_weights, float* out_f32,
                                        int64_t M, int64_t N, int64_t K) noexcept;

/// Exact warp-lane `mma.sync.aligned.m16n8k32` CPU simulator consuming `MarlinTile*` directly
/// (executes the exact lane-level `lop3.b32` / `PRMT` / `kMagicI` arithmetic of `marlin_tc_gemm_agx.cu`).
bool marlin_v2_gemm_q8_1_cpu_sim(int quant_type, const MarlinActQ81Block64* act_q8,
                                 const void* marlin_tiles, float* out_f32,
                                 int64_t M, int64_t N, int64_t K) noexcept;

// =================================================================================================
// CUDA Sidecar Dispatch Contract (`engine/src/agx/cuda/marlin_tc_gemm_agx.cu`, opt-in default=0)
// =================================================================================================

namespace cuda {

/// Load-time GPU repack from raw GGUF device weights -> `MarlinTile*` device buffer.
/// Returns false when `STRATA_MARLIN_REPACK` is off (unless `force_enable` is true for unit tests).
bool marlin_repack_gpu_agx(int quant_type, const void* d_src_raw, void* d_dst_tiles,
                           int64_t n_rows, int64_t n_cols, void* stream,
                           bool force_enable = false) noexcept;

/// Prefill Tensor-Core GEMM (`BM=64` 4-warp 4-CTA/SM for M<=64 on Q4_K/IQ4_XS, `BM=128` 8-warp
/// 2-CTA/SM for M>64 and IQ3_S; AST=3, 0 weight SMEM, 0 spills on sm_86/sm_89).
/// Computes Y[M, N] = Act_Q8_1[M, K] * MarlinTiles[N, K]^T.
bool try_marlin_tc_gemm_prefill_agx(int quant_type, const void* d_act_q8_1, const void* d_marlin_tiles,
                                    float* d_out_f32, int64_t M, int64_t N, int64_t K,
                                    void* stream, bool force_enable = false) noexcept;

/// Batched E-expert Prefill Tensor-Core GEMM (`grid.z = n_experts`, single kernel launch saturating
/// all SMs across independent expert slabs `[E, M, K]` x `[E, N, K]^T -> [E, M, N]`).
bool try_marlin_tc_gemm_prefill_batched_agx(int quant_type, const void* d_act_q8_1, const void* d_marlin_tiles,
                                            float* d_out_f32, int64_t M, int64_t N, int64_t K,
                                            int64_t n_experts, void* stream, bool force_enable = false) noexcept;

/// Decode Marlin GEMV & Tensor-Core GEMM (0 weight SMEM, 0 spills on sm_86/sm_89):
///   - M == 1: coalesced uint4 L2::evict_first split-K GEMV (N % 16 == 0, 256 B SMEM, 0 atomics).
///   - M in [2..8]: Swap-AB Tensor-Core GEMM (`BN_T=8, BM_N=64, BK=64`, 0 wasted M-lanes).
///   - M > 8: short-batch Tensor-Core GEMM (`BM=16, BN=64, BK=64`, N % 64 == 0).
/// Supports Q4_K and IQ4_XS across arbitrary M.
bool try_marlin_tc_gemm_decode_agx(int quant_type, const void* d_act_q8_1, const void* d_marlin_tiles,
                                   float* d_out_f32, int64_t M, int64_t N, int64_t K,
                                   void* stream, bool force_enable = false) noexcept;

/// Batched E-expert Decode Marlin GEMV & Tensor-Core GEMM (`grid.z = n_experts`, single launch).
bool try_marlin_tc_gemm_decode_batched_agx(int quant_type, const void* d_act_q8_1, const void* d_marlin_tiles,
                                           float* d_out_f32, int64_t M, int64_t N, int64_t K,
                                           int64_t n_experts, void* stream, bool force_enable = false) noexcept;

}  // namespace cuda
}  // namespace strata::agx
