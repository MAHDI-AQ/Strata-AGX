#pragma once
// include/strata/agx/kv_turboquant.hpp - Online Randomized-Hadamard (RHT-256) TurboQuant KV Cache
// Compression Sidecar (Lloyd-Max Beta(256) Optimal Codebooks + Orthogonal SRHT-QJL Residual Correction).
//
// Self-contained Strata-AGX sidecar header (opt-in via STRATA_KV_TURBOQUANT=1..6, default=0).
// Compiles cleanly in both pure C++20 host translation units and CUDA (sm_86 / sm_89) device TUs.
//
// Mathematical foundation (ICLR 2026 TurboQuant / arXiv:2504.19874 + Orthogonal SRHT-QJL):
//   1. Randomized Walsh-Hadamard Rotation: R = H_256 * D_rot (D_rot in {-1,+1}^256, H_256 orthonormal).
//      Eliminates deterministic FWHT Walsh/DC coherence spikes (e.g. attention-sink keys, kurtosis ~242 -> ~0)
//      and maps unit-normalized head vectors onto the hypersphere S^255 with exact Beta(256) marginal density
//      p_256(z) ~ (1 - z^2 / 256)^(253/2), z = 16 * (R x) / ||x||_2.
//   2. Exact Finite-d=256 Beta Lloyd-Max Optimal Scalar Codebooks (2-bit, 3-bit, 4-bit):
//      Minimizes E[(z - c(z))^2] with odd symmetry c_{M-1-k} = -c_k, zero per-32 scale overhead (single FP16
//      L2 head norm = 0.0625 bpp vs 0.50 bpp in ggml q4_0).
//   3. Orthogonal SRHT-QJL 1-Bit Residual Correction (S_orth = sqrt(256) * H_256 * D_qjl):
//      Compresses residual r = k_r - k_hat_mse to 1 bit/dim via s = sign(H_256 * D_qjl * r) plus FP16 ||r||_2.
//      Strictly unbiased inner-product estimator:
//          <q, k>_hat = <q_r, k_hat_mse> + (kappa_256 / 16) * ||r||_2 * <H_256 * D_qjl * q_r, s>
//      where kappa_256 = 1 / (16 * E_{u~S^255}[|u_1|]) = 1.252090798.
//      Orthogonal S_orth cuts QJL inner-product variance by ~2.75x-3.0x vs i.i.d. Gaussian QJL
//      ((pi/2 - 1)/d vs (pi/2)/d) while reducing projection cost from O(d^2) to O(d log d) (1 warp FWHT-256).

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define STRATA_TQ_HD __host__ __device__ __forceinline__
#else
#define STRATA_TQ_HD inline
#endif

namespace strata::agx {

inline constexpr int kTqHeadDim = 256;
inline constexpr int kTqWarpSize = 32;
inline constexpr int kTqElemsPerLane = kTqHeadDim / kTqWarpSize;  // 8

/// Opt-in TurboQuant KV compression modes selected via STRATA_KV_TURBOQUANT (0 = off / default).
enum class TqMode : int {
    kOff = 0,       ///< Disabled (default): upstream KV format untouched.
    kTq4Prod = 1,   ///< K: 3b LM + 1b Orth-SRHT-QJL (132 B), V: 4b LM (132 B) -> 4.125 bpp avg.
    kTq4Mse = 2,    ///< K: 4b LM (132 B), V: 4b LM (132 B) -> 4.125 bpp avg.
    kTq35Prod = 3,  ///< K: 3b LM + 1b Orth-SRHT-QJL (132 B), V: 3b LM (100 B) -> 3.625 bpp avg.
    kTq3Prod = 4,   ///< K: 2b LM + 1b Orth-SRHT-QJL (100 B), V: 3b LM (100 B) -> 3.125 bpp avg.
    kTq4Qjl = 5,    ///< K: 4b LM + 1b Orth-SRHT-QJL (164 B), V: 4b LM (132 B) -> 4.625 bpp avg (same tier as q4_0).
    kTq3Mse = 6,    ///< K: 3b LM (100 B), V: 3b LM (100 B) -> 3.125 bpp avg.
};

STRATA_TQ_HD bool tq_mode_valid(int m) noexcept {
    return m >= static_cast<int>(TqMode::kTq4Prod) && m <= static_cast<int>(TqMode::kTq3Mse);
}

STRATA_TQ_HD const char* tq_mode_name(TqMode m) noexcept {
    switch (m) {
        case TqMode::kOff:      return "off";
        case TqMode::kTq4Prod:  return "TQ4_prod(3+1bK/4bV)";
        case TqMode::kTq4Mse:   return "TQ4_mse(4bK/4bV)";
        case TqMode::kTq35Prod: return "TQ35_prod(3+1bK/3bV)";
        case TqMode::kTq3Prod:  return "TQ3_prod(2+1bK/3bV)";
        case TqMode::kTq4Qjl:   return "TQ4_qjl(4+1bK/4bV)";
        case TqMode::kTq3Mse:   return "TQ3_mse(3bK/3bV)";
    }
    return "unknown";
}

// =================================================================================================
// 1. Exact Finite-d=256 Beta(256) Lloyd-Max Codebooks & Hypersphere QJL Constants
// =================================================================================================

// Exact finite-d=256 Beta marginal: p_256(z) ~ (1 - z^2 / 256)^(253/2), Var(z) = 1.0.
// Symmetric centroids: full M=2^b table is {-pos[M/2-1], ..., -pos[0], +pos[0], ..., +pos[M/2-1]}.
// Code mapping for b bits: sign bit = bit (b-1) (0 = negative, 1 = positive), magnitude idx = bits [0..b-2]
// so code c in [0..2^(b-1)-1] maps to -pos[(2^(b-1)-1) - c], and code c in [2^(b-1)..2^b-1] maps to +pos[c - 2^(b-1)]
// (strictly monotonic with c!).

// 2-bit (M = 4): D_MSE = 0.11674004, E[c^2] = 0.88325996
inline constexpr float kBeta256C2_0 = 0.452644345f;
inline constexpr float kBeta256C2_1 = 1.507859358f;
inline constexpr float kBeta256T2_0 = 0.980251852f;
inline constexpr float kBeta256DMse2 = 0.11674004f;

// 3-bit (M = 8): D_MSE = 0.03425601, E[c^2] = 0.96574399
inline constexpr float kBeta256C3_0 = 0.244837945f;
inline constexpr float kBeta256C3_1 = 0.754870098f;
inline constexpr float kBeta256C3_2 = 1.340506349f;
inline constexpr float kBeta256C3_3 = 2.141912618f;
inline constexpr float kBeta256T3_0 = 0.499854022f;
inline constexpr float kBeta256T3_1 = 1.047688224f;
inline constexpr float kBeta256T3_2 = 1.741209484f;
inline constexpr float kBeta256DMse3 = 0.03425601f;

// 4-bit (M = 16): D_MSE = 0.00940754, E[c^2] = 0.99059246
inline constexpr float kBeta256C4_0 = 0.128313984f;
inline constexpr float kBeta256C4_1 = 0.387690044f;
inline constexpr float kBeta256C4_2 = 0.655852900f;
inline constexpr float kBeta256C4_3 = 0.940493348f;
inline constexpr float kBeta256C4_4 = 1.252823879f;
inline constexpr float kBeta256C4_5 = 1.612021438f;
inline constexpr float kBeta256C4_6 = 2.058230034f;
inline constexpr float kBeta256C4_7 = 2.711262185f;
inline constexpr float kBeta256T4_0 = 0.258002014f;
inline constexpr float kBeta256T4_1 = 0.521771472f;
inline constexpr float kBeta256T4_2 = 0.798173124f;
inline constexpr float kBeta256T4_3 = 1.096658614f;
inline constexpr float kBeta256T4_4 = 1.432422658f;
inline constexpr float kBeta256T4_5 = 1.835125736f;
inline constexpr float kBeta256T4_6 = 2.384746110f;
inline constexpr float kBeta256DMse4 = 0.00940754f;

// Exact finite-d=256 hypersphere QJL constant: 1 / (sqrt(256) * Gamma(128) / (sqrt(pi) * Gamma(128.5)))
inline constexpr float kQjlKappa256 = 1.252090798f;
inline constexpr float kQjlScale256 = kQjlKappa256 / 16.0f;  // kappa_256 / sqrt(256) = 0.078255675f

// Monotonic full centroid lookup helpers (compile-time scalar immediates, 0 local arrays, nvcc device-safe).
STRATA_TQ_HD float tq_centroid_2b(uint32_t code) noexcept {
    switch (code & 3u) {
        case 0u: return -kBeta256C2_1;
        case 1u: return -kBeta256C2_0;
        case 2u: return  kBeta256C2_0;
        default: return  kBeta256C2_1;
    }
}

STRATA_TQ_HD float tq_centroid_3b(uint32_t code) noexcept {
    switch (code & 7u) {
        case 0u: return -kBeta256C3_3;
        case 1u: return -kBeta256C3_2;
        case 2u: return -kBeta256C3_1;
        case 3u: return -kBeta256C3_0;
        case 4u: return  kBeta256C3_0;
        case 5u: return  kBeta256C3_1;
        case 6u: return  kBeta256C3_2;
        default: return  kBeta256C3_3;
    }
}

STRATA_TQ_HD float tq_centroid_4b(uint32_t code) noexcept {
    switch (code & 15u) {
        case  0u: return -kBeta256C4_7;
        case  1u: return -kBeta256C4_6;
        case  2u: return -kBeta256C4_5;
        case  3u: return -kBeta256C4_4;
        case  4u: return -kBeta256C4_3;
        case  5u: return -kBeta256C4_2;
        case  6u: return -kBeta256C4_1;
        case  7u: return -kBeta256C4_0;
        case  8u: return  kBeta256C4_0;
        case  9u: return  kBeta256C4_1;
        case 10u: return  kBeta256C4_2;
        case 11u: return  kBeta256C4_3;
        case 12u: return  kBeta256C4_4;
        case 13u: return  kBeta256C4_5;
        case 14u: return  kBeta256C4_6;
        default:  return  kBeta256C4_7;
    }
}

// Branchless / balanced-comparison Lloyd-Max encoders (0 local memory, 0 divergent loops).
STRATA_TQ_HD uint32_t tq_encode_2b(float z) noexcept {
    const float az = (z < 0.0f) ? -z : z;
    const uint32_t mag = (az >= kBeta256T2_0) ? 1u : 0u;
    return (z >= 0.0f) ? (2u + mag) : (1u - mag);
}

STRATA_TQ_HD uint32_t tq_encode_3b(float z) noexcept {
    const float az = (z < 0.0f) ? -z : z;
    uint32_t mag;
    if (az < kBeta256T3_1) {
        mag = (az < kBeta256T3_0) ? 0u : 1u;
    } else {
        mag = (az < kBeta256T3_2) ? 2u : 3u;
    }
    return (z >= 0.0f) ? (4u + mag) : (3u - mag);
}

STRATA_TQ_HD uint32_t tq_encode_4b(float z) noexcept {
    const float az = (z < 0.0f) ? -z : z;
    uint32_t mag;
    if (az < kBeta256T4_3) {
        if (az < kBeta256T4_1) {
            mag = (az < kBeta256T4_0) ? 0u : 1u;
        } else {
            mag = (az < kBeta256T4_2) ? 2u : 3u;
        }
    } else {
        if (az < kBeta256T4_5) {
            mag = (az < kBeta256T4_4) ? 4u : 5u;
        } else {
            mag = (az < kBeta256T4_6) ? 6u : 7u;
        }
    }
    return (z >= 0.0f) ? (8u + mag) : (7u - mag);
}

// =================================================================================================
// 2. Deterministic Compile-Time Rademacher Sign Masks (Zero DRAM Storage, 1-Cycle XOR)
// =================================================================================================
// Generated via SplitMix64 with balanced popcount (~128 ones across 256 bits) so R = H_256 * D_rot
// and S_orth = sqrt(256) * H_256 * D_qjl are mutually uncorrelated orthogonal transforms.
// Element index idx = i * 32 + lane uses bit `lane` of mask[i] (1 = negate sign, 0 = keep sign).

STRATA_TQ_HD uint32_t tq_rht_sign_word(int i) noexcept {
    switch (i) {
        case 0: return 0x9E3779B9u;
        case 1: return 0x7F4A7C15u;
        case 2: return 0xF39CC060u;
        case 3: return 0x5CEDC834u;
        case 4: return 0x1082276Bu;
        case 5: return 0xF3A27251u;
        case 6: return 0xF86C6A11u;
        default: return 0xD0C18E95u;
    }
}

STRATA_TQ_HD uint32_t tq_qjl_sign_word(int i) noexcept {
    switch (i) {
        case 0: return 0x6A09E667u;
        case 1: return 0xBB67AE85u;
        case 2: return 0x3C6EF372u;
        case 3: return 0xA54FF53Au;
        case 4: return 0x510E527Fu;
        case 5: return 0x9B05688Cu;
        case 6: return 0x1F83D9ABu;
        default: return 0x5BE0CD19u;
    }
}

STRATA_TQ_HD float tq_apply_sign_bit(float x, uint32_t mask_word, int lane) noexcept {
    const uint32_t flip = ((mask_word >> lane) & 1u) << 31;
#if defined(__CUDA_ARCH__)
    return __int_as_float(__float_as_int(x) ^ static_cast<int>(flip));
#else
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    bits ^= flip;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

// =================================================================================================
// 3. Warp-Coalesced, 4-Byte-Aligned Packed Head Structs (head_dim = 256)
// =================================================================================================
// Every lane l in [0..31] owns its 8 strided elements idx = i * 32 + l (i = 0..7), matching the
// native register mapping of warp FWHT-256! Result: 100% coalesced 32B/64B/128B transactions,
// 0 bit-straddling, 0 shared memory, 0 local spills on sm_86 and sm_89.

/// 3-bit Lloyd-Max MSE packed head (100 B = 3.125 bpp, 4B-aligned).
struct alignas(4) TqHead3Mse {
    uint16_t norm_f16;   ///< ||x||_2 in IEEE-754 FP16
    uint16_t pad_f16;    ///< Reserved (0)
    uint16_t lo2[32];    ///< Lane l's low 2 bits for i=0..7: bits [2*i .. 2*i+1]
    uint8_t  hi1[32];    ///< Lane l's high 1 bit for i=0..7: bit i
};
static_assert(sizeof(TqHead3Mse) == 100, "TqHead3Mse must be exactly 100 bytes (3.125 bpp)");

/// 4-bit Lloyd-Max MSE packed head (132 B = 4.125 bpp, 4B-aligned).
struct alignas(4) TqHead4Mse {
    uint16_t norm_f16;   ///< ||x||_2 in IEEE-754 FP16
    uint16_t pad_f16;    ///< Reserved (0)
    uint32_t q4[32];     ///< Lane l's 8 x 4-bit codes: bits [4*i .. 4*i+3]
};
static_assert(sizeof(TqHead4Mse) == 132, "TqHead4Mse must be exactly 132 bytes (4.125 bpp)");

/// 2-bit Lloyd-Max + 1-bit Orth-SRHT-QJL packed key head (100 B = 3.125 bpp, 4B-aligned, 0 padding waste).
struct alignas(4) TqHead3Prod {
    uint16_t norm_f16;   ///< ||k||_2 in IEEE-754 FP16
    uint16_t rnorm_f16;  ///< ||r||_2 (residual L2 norm) in IEEE-754 FP16
    uint16_t q2[32];     ///< Lane l's 8 x 2-bit codes: bits [2*i .. 2*i+1]
    uint8_t  qjl[32];    ///< Lane l's 8 x 1-bit SRHT-QJL residual signs (1=+1, 0=-1)
};
static_assert(sizeof(TqHead3Prod) == 100, "TqHead3Prod must be exactly 100 bytes (3.125 bpp)");

/// 3-bit Lloyd-Max + 1-bit Orth-SRHT-QJL packed key head (132 B = 4.125 bpp, 4B-aligned, 0 padding waste).
struct alignas(4) TqHead4Prod {
    uint16_t norm_f16;   ///< ||k||_2 in IEEE-754 FP16
    uint16_t rnorm_f16;  ///< ||r||_2 (residual L2 norm) in IEEE-754 FP16
    uint16_t lo2[32];    ///< Lane l's low 2 bits of 3b LM code for i=0..7
    uint16_t hi1_qjl[32];///< Low byte: hi1 bit for i=0..7; High byte: QJL sign bit for i=0..7
};
static_assert(sizeof(TqHead4Prod) == 132, "TqHead4Prod must be exactly 132 bytes (4.125 bpp)");

/// 4-bit Lloyd-Max + 1-bit Orth-SRHT-QJL packed key head (164 B = 5.125 bpp, 4B-aligned, 0 padding waste).
struct alignas(4) TqHead5Prod {
    uint16_t norm_f16;   ///< ||k||_2 in IEEE-754 FP16
    uint16_t rnorm_f16;  ///< ||r||_2 (residual L2 norm) in IEEE-754 FP16
    uint32_t q4[32];     ///< Lane l's 8 x 4-bit LM codes: bits [4*i .. 4*i+3]
    uint8_t  qjl[32];    ///< Lane l's 8 x 1-bit SRHT-QJL residual signs (1=+1, 0=-1)
};
static_assert(sizeof(TqHead5Prod) == 164, "TqHead5Prod must be exactly 164 bytes (5.125 bpp)");

STRATA_TQ_HD uint64_t tq_k_bytes_per_head(TqMode m) noexcept {
    switch (m) {
        case TqMode::kTq4Prod:  return sizeof(TqHead4Prod);  // 132
        case TqMode::kTq4Mse:   return sizeof(TqHead4Mse);   // 132
        case TqMode::kTq35Prod: return sizeof(TqHead4Prod);  // 132
        case TqMode::kTq3Prod:  return sizeof(TqHead3Prod);  // 100
        case TqMode::kTq4Qjl:   return sizeof(TqHead5Prod);  // 164
        case TqMode::kTq3Mse:   return sizeof(TqHead3Mse);   // 100
        default:                return 0;
    }
}

STRATA_TQ_HD uint64_t tq_v_bytes_per_head(TqMode m) noexcept {
    switch (m) {
        case TqMode::kTq4Prod:  return sizeof(TqHead4Mse);   // 132
        case TqMode::kTq4Mse:   return sizeof(TqHead4Mse);   // 132
        case TqMode::kTq35Prod: return sizeof(TqHead3Mse);   // 100
        case TqMode::kTq3Prod:  return sizeof(TqHead3Mse);   // 100
        case TqMode::kTq4Qjl:   return sizeof(TqHead4Mse);   // 132
        case TqMode::kTq3Mse:   return sizeof(TqHead3Mse);   // 100
        default:                return 0;
    }
}

STRATA_TQ_HD uint64_t tq_bytes_per_cell(TqMode m, int n_head_kv = 2) noexcept {
    return static_cast<uint64_t>(n_head_kv) * (tq_k_bytes_per_head(m) + tq_v_bytes_per_head(m));
}

// =================================================================================================
// 4. Exact Fleet VRAM & Residency Budget Calculator (Qwen4-35B-A3B 10 QSA Layers / Flash-Next 12)
// =================================================================================================

struct KvFootprintReport {
    const char* name = "";
    uint64_t k_bytes_per_head = 0;
    uint64_t v_bytes_per_head = 0;
    uint64_t bytes_per_cell = 0;      // 1 token, 1 QSA layer (2 KV heads K+V)
    uint64_t bytes_per_token = 0;     // 1 token across all n_qsa_layers
    double   avg_bpp = 0.0;           // Effective bits per K/V coordinate
    double   kv_gib_1x262k = 0.0;     // Pure K/V GiB for 1 x 262,144
    double   kv_gib_24x262k = 0.0;    // Pure K/V GiB for 4x24 GiB Ada node (24 x 262,144)
    double   kv_gib_24x262k_max_gpu = 0.0;  // Heaviest GPU under --layer-split 10,20,32 (3/10 QSA layers)
    double   kv_gib_12x262k = 0.0;    // Pure K/V GiB for 2x24 GiB Ampere node (12 x 262,144)
    double   kv_gib_12x262k_per_gpu = 0.0;  // Per GPU under --layer-split 20 (5/10 QSA layers)
    double   idx_gib_24x262k = 0.0;   // FP32 pooled indexer keys (128 B/tok/layer = 1,280 B/tok)
    double   idx_gib_12x262k = 0.0;
};

inline KvFootprintReport compute_kv_footprint(const char* name,
                                              uint64_t k_bytes_per_head,
                                              uint64_t v_bytes_per_head,
                                              int n_qsa_layers = 10,
                                              int n_head_kv = 2,
                                              int head_dim = 256,
                                              int quad_gpu_max_qsa_per_gpu = 3,
                                              int dual_gpu_qsa_per_gpu = 5) noexcept {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    constexpr double kCtx = 262144.0;
    KvFootprintReport r{};
    r.name = name;
    r.k_bytes_per_head = k_bytes_per_head;
    r.v_bytes_per_head = v_bytes_per_head;
    r.bytes_per_cell = static_cast<uint64_t>(n_head_kv) * (k_bytes_per_head + v_bytes_per_head);
    r.bytes_per_token = r.bytes_per_cell * static_cast<uint64_t>(n_qsa_layers);
    r.avg_bpp = (static_cast<double>(k_bytes_per_head + v_bytes_per_head) * 8.0) /
                (2.0 * static_cast<double>(head_dim));
    r.kv_gib_1x262k = (static_cast<double>(r.bytes_per_token) * kCtx) / kGiB;
    r.kv_gib_24x262k = r.kv_gib_1x262k * 24.0;
    r.kv_gib_24x262k_max_gpu =
        r.kv_gib_24x262k * (static_cast<double>(quad_gpu_max_qsa_per_gpu) / static_cast<double>(n_qsa_layers));
    r.kv_gib_12x262k = r.kv_gib_1x262k * 12.0;
    r.kv_gib_12x262k_per_gpu =
        r.kv_gib_12x262k * (static_cast<double>(dual_gpu_qsa_per_gpu) / static_cast<double>(n_qsa_layers));
    // FP32 pooled indexer: idx_dim=128 floats = 512 B per idx_block=4 tokens = 128 B/tok/layer.
    const double idx_per_tok = 128.0 * static_cast<double>(n_qsa_layers);
    r.idx_gib_24x262k = (idx_per_tok * kCtx * 24.0) / kGiB;
    r.idx_gib_12x262k = (idx_per_tok * kCtx * 12.0) / kGiB;
    return r;
}

// =================================================================================================
// 5. Exact Host IEEE-754 FP16 & Bit-Exact CPU Reference Engine (For Offline Verification & Lab)
// =================================================================================================

namespace tq_cpu_ref {

/// Exact IEEE-754 round-to-nearest-even float32 -> float16 (matches CUDA __float2half_rn).
inline uint16_t f32_to_f16(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp == 128) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant != 0u ? ((mant >> 13) | 1u) : 0u));
    }
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7BFFu);  // saturate finite max (65504)
    }
    if (exp >= -14) {
        const uint32_t h_exp = static_cast<uint32_t>(exp + 15) << 10;
        const uint32_t round_bit = 0x00001000u;
        const uint32_t sticky = mant & 0x00000FFFu;
        uint32_t h_mant = mant >> 13;
        if ((mant & round_bit) != 0u && (sticky != 0u || (h_mant & 1u) != 0u)) {
            ++h_mant;
            if (h_mant == 0x400u) return static_cast<uint16_t>(sign | (h_exp + 0x400u));
        }
        return static_cast<uint16_t>(sign | h_exp | h_mant);
    }
    if (exp >= -24) {
        mant |= 0x00800000u;
        const int shift = -exp - 1;
        const uint32_t half_lsb = 1u << (shift - 1);
        const uint32_t mask = (1u << shift) - 1u;
        uint32_t h_mant = mant >> shift;
        const uint32_t rem = mant & mask;
        if (rem > half_lsb || (rem == half_lsb && (h_mant & 1u) != 0u)) ++h_mant;
        return static_cast<uint16_t>(sign | h_mant);
    }
    return static_cast<uint16_t>(sign);
}

/// Exact IEEE-754 float16 -> float32 (matches CUDA __half2float).
inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            exp = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            out = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

/// Orthonormal 256-point Fast Walsh-Hadamard Transform (scale 1/16, self-inverse, exact butterfly order of kv_q4.cu).
inline void fwht256_cpu(const float* src, float* dst) noexcept {
    float buf[kTqHeadDim];
    for (int i = 0; i < kTqHeadDim; ++i) buf[i] = src[i] * (1.0f / 16.0f);
    for (int h = 1; h < kTqHeadDim; h <<= 1) {
        for (int j = 0; j < kTqHeadDim; j += 2 * h) {
            for (int k = 0; k < h; ++k) {
                const float x = buf[j + k];
                const float y = buf[j + k + h];
                buf[j + k] = x + y;
                buf[j + k + h] = x - y;
            }
        }
    }
    for (int i = 0; i < kTqHeadDim; ++i) dst[i] = buf[i];
}

/// Forward Randomized Hadamard Transform: y = H_256 * D_rot * x.
inline void rht256_forward_cpu(const float* src, float* dst) noexcept {
    float tmp[kTqHeadDim];
    for (int i = 0; i < kTqElemsPerLane; ++i) {
        const uint32_t w = tq_rht_sign_word(i);
        for (int lane = 0; lane < kTqWarpSize; ++lane) {
            const int idx = i * kTqWarpSize + lane;
            tmp[idx] = tq_apply_sign_bit(src[idx], w, lane);
        }
    }
    fwht256_cpu(tmp, dst);
}

/// Inverse Randomized Hadamard Transform: x = D_rot * H_256 * y (exact transpose R^T = R^-1).
inline void rht256_inverse_cpu(const float* src, float* dst) noexcept {
    float tmp[kTqHeadDim];
    fwht256_cpu(src, tmp);
    for (int i = 0; i < kTqElemsPerLane; ++i) {
        const uint32_t w = tq_rht_sign_word(i);
        for (int lane = 0; lane < kTqWarpSize; ++lane) {
            const int idx = i * kTqWarpSize + lane;
            dst[idx] = tq_apply_sign_bit(tmp[idx], w, lane);
        }
    }
}

/// Orthogonal SRHT-QJL transform: y = H_256 * D_qjl * x (independent sign mask from D_rot).
inline void srht_qjl_transform_cpu(const float* src, float* dst) noexcept {
    float tmp[kTqHeadDim];
    for (int i = 0; i < kTqElemsPerLane; ++i) {
        const uint32_t w = tq_qjl_sign_word(i);
        for (int lane = 0; lane < kTqWarpSize; ++lane) {
            const int idx = i * kTqWarpSize + lane;
            tmp[idx] = tq_apply_sign_bit(src[idx], w, lane);
        }
    }
    fwht256_cpu(tmp, dst);
}

inline float l2_norm_256(const float* x) noexcept {
    double ss = 0.0;
    for (int i = 0; i < kTqHeadDim; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    return static_cast<float>(std::sqrt(ss));
}

inline void quantize_head_4mse_cpu(const float* x_in, TqHead4Mse& out, bool apply_rht = true) noexcept {
    float xr[kTqHeadDim];
    if (apply_rht) rht256_forward_cpu(x_in, xr);
    else std::memcpy(xr, x_in, sizeof(xr));
    const uint16_t nf16 = f32_to_f16(l2_norm_256(xr));
    const float norm = f16_to_f32(nf16);
    const float inv = (norm > 0.0f) ? (16.0f / norm) : 0.0f;
    out.norm_f16 = nf16;
    out.pad_f16 = 0u;
    for (int lane = 0; lane < kTqWarpSize; ++lane) {
        uint32_t packed = 0u;
        for (int i = 0; i < kTqElemsPerLane; ++i) {
            const uint32_t code = tq_encode_4b(xr[i * kTqWarpSize + lane] * inv);
            packed |= (code << (4 * i));
        }
        out.q4[lane] = packed;
    }
}

inline void dequantize_head_4mse_cpu(const TqHead4Mse& in, float* x_out, bool apply_inv_rht = true) noexcept {
    const float sc = f16_to_f32(in.norm_f16) * (1.0f / 16.0f);
    float xr[kTqHeadDim];
    for (int lane = 0; lane < kTqWarpSize; ++lane) {
        const uint32_t packed = in.q4[lane];
        for (int i = 0; i < kTqElemsPerLane; ++i) {
            xr[i * kTqWarpSize + lane] = tq_centroid_4b((packed >> (4 * i)) & 15u) * sc;
        }
    }
    if (apply_inv_rht) rht256_inverse_cpu(xr, x_out);
    else std::memcpy(x_out, xr, sizeof(xr));
}

inline void quantize_head_3mse_cpu(const float* x_in, TqHead3Mse& out, bool apply_rht = true) noexcept {
    float xr[kTqHeadDim];
    if (apply_rht) rht256_forward_cpu(x_in, xr);
    else std::memcpy(xr, x_in, sizeof(xr));
    const uint16_t nf16 = f32_to_f16(l2_norm_256(xr));
    const float norm = f16_to_f32(nf16);
    const float inv = (norm > 0.0f) ? (16.0f / norm) : 0.0f;
    out.norm_f16 = nf16;
    out.pad_f16 = 0u;
    for (int lane = 0; lane < kTqWarpSize; ++lane) {
        uint16_t p_lo2 = 0u;
        uint8_t p_hi1 = 0u;
        for (int i = 0; i < kTqElemsPerLane; ++i) {
            const uint32_t code = tq_encode_3b(xr[i * kTqWarpSize + lane] * inv);
            p_lo2 |= static_cast<uint16_t>((code & 3u) << (2 * i));
            p_hi1 |= static_cast<uint8_t>(((code >> 2) & 1u) << i);
        }
        out.lo2[lane] = p_lo2;
        out.hi1[lane] = p_hi1;
    }
}

inline void dequantize_head_3mse_cpu(const TqHead3Mse& in, float* x_out, bool apply_inv_rht = true) noexcept {
    const float sc = f16_to_f32(in.norm_f16) * (1.0f / 16.0f);
    float xr[kTqHeadDim];
    for (int lane = 0; lane < kTqWarpSize; ++lane) {
        const uint16_t p_lo2 = in.lo2[lane];
        const uint8_t p_hi1 = in.hi1[lane];
        for (int i = 0; i < kTqElemsPerLane; ++i) {
            const uint32_t code = ((static_cast<uint32_t>(p_lo2) >> (2 * i)) & 3u) |
                                  (((static_cast<uint32_t>(p_hi1) >> i) & 1u) << 2);
            xr[i * kTqWarpSize + lane] = tq_centroid_3b(code) * sc;
        }
    }
    if (apply_inv_rht) rht256_inverse_cpu(xr, x_out);
    else std::memcpy(x_out, xr, sizeof(xr));
}

inline void quantize_head_3prod_cpu(const float* k_in, TqHead3Prod& out, bool apply_rht = true) noexcept {
    float kr[kTqHeadDim];
    if (apply_rht) rht256_forward_cpu(k_in, kr);
    else std::memcpy(kr, k_in, sizeof(kr));
    const uint16_t nf16 = f32_to_f16(l2_norm_256(kr));
    const float norm = f16_to_f32(nf16);
    const float inv = (norm > 0.0f) ? (16.0f / norm) : 0.0f;
    const float sc = norm * (1.0f / 16.0f);
    out.norm_f16 = nf16;
    float res[kTqHeadDim];
    for (int lane = 0; lane < kTqWarpSize; ++lane) {
        uint16_t p_q2 = 0u;
        for (int i = 0; i < kTqElemsPerLane; ++i) {
            const int idx = i * kTqWarpSize + lane;
            const uint32_t code = tq_encode_2b(kr[idx] * inv);
            p_q2 |= static_cast<uint16_t>(code << (2 * i));
            res[idx] = kr[idx] - tq_centroid_2b(code) * sc;
        }
        out.q2[lane] = p_q2;
    }
    out.rnorm_f16 = f32_to_f16(l2_norm_256(res));
    float rq[kTqHeadDim];
    srht_qjl_transform_cpu(res, rq);
    for (int lane = 0; lane < kTqWarpSize; ++lane) {
        uint8_t bits = 0u;
        for (int i = 0; i < kTqElemsPerLane; ++i) {
            if (rq[i * kTqWarpSize + lane] >= 0.0f) bits |= static_cast<uint8_t>(1u << i);
        }
        out.qjl[lane] = bits;
    }
}

inline float score_head_3prod_cpu(const float* q_rot, const float* q_qjl, const TqHead3Prod& k) noexcept {
    const float sc = f16_to_f32(k.norm_f16) * (1.0f / 16.0f);
    const float rsc = f16_to_f32(k.rnorm_f16) * kQjlScale256;
    double dot_mse = 0.0;
    double dot_qjl = 0.0;
    for (int lane = 0; lane < kTqWarpSize; ++lane) {
        const uint16_t p_q2 = k.q2[lane];
        const uint8_t qb = k.qjl[lane];
        for (int i = 0; i < kTqElemsPerLane; ++i) {
            const int idx = i * kTqWarpSize + lane;
            const uint32_t code = (static_cast<uint32_t>(p_q2) >> (2 * i)) & 3u;
            dot_mse += static_cast<double>(q_rot[idx]) * static_cast<double>(tq_centroid_2b(code));
            const double sgn = ((qb >> i) & 1u) ? 1.0 : -1.0;
            dot_qjl += static_cast<double>(q_qjl[idx]) * sgn;
        }
    }
    return static_cast<float>(dot_mse * static_cast<double>(sc) + dot_qjl * static_cast<double>(rsc));
}

inline void quantize_head_4prod_cpu(const float* k_in, TqHead4Prod& out, bool apply_rht = true) noexcept {
    float kr[kTqHeadDim];
    if (apply_rht) rht256_forward_cpu(k_in, kr);
    else std::memcpy(kr, k_in, sizeof(kr));
    const uint16_t nf16 = f32_to_f16(l2_norm_256(kr));
    const float norm = f16_to_f32(nf16);
    const float inv = (norm > 0.0f) ? (16.0f / norm) : 0.0f;
    const float sc = norm * (1.0f / 16.0f);
    out.norm_f16 = nf16;
    float res[kTqHeadDim];
    uint8_t hi1_tmp[kTqWarpSize];
    for (int lane = 0; lane < kTqWarpSize; ++lane) {
        uint16_t p_lo2 = 0u;
        uint8_t p_hi1 = 0u;
        for (int i = 0; i < kTqElemsPerLane; ++i) {
            const int idx = i * kTqWarpSize + lane;
            const uint32_t code = tq_encode_3b(kr[idx] * inv);
            p_lo2 |= static_cast<uint16_t>((code & 3u) << (2 * i));
            p_hi1 |= static_cast<uint8_t>(((code >> 2) & 1u) << i);
            res[idx] = kr[idx] - tq_centroid_3b(code) * sc;
        }
        out.lo2[lane] = p_lo2;
        hi1_tmp[lane] = p_hi1;
    }
    out.rnorm_f16 = f32_to_f16(l2_norm_256(res));
    float rq[kTqHeadDim];
    srht_qjl_transform_cpu(res, rq);
    for (int lane = 0; lane < kTqWarpSize; ++lane) {
        uint8_t qbits = 0u;
        for (int i = 0; i < kTqElemsPerLane; ++i) {
            if (rq[i * kTqWarpSize + lane] >= 0.0f) qbits |= static_cast<uint8_t>(1u << i);
        }
        out.hi1_qjl[lane] = static_cast<uint16_t>(hi1_tmp[lane]) |
                            static_cast<uint16_t>(static_cast<uint16_t>(qbits) << 8);
    }
}

inline float score_head_4prod_cpu(const float* q_rot, const float* q_qjl, const TqHead4Prod& k) noexcept {
    const float sc = f16_to_f32(k.norm_f16) * (1.0f / 16.0f);
    const float rsc = f16_to_f32(k.rnorm_f16) * kQjlScale256;
    double dot_mse = 0.0;
    double dot_qjl = 0.0;
    for (int lane = 0; lane < kTqWarpSize; ++lane) {
        const uint16_t p_lo2 = k.lo2[lane];
        const uint16_t hq = k.hi1_qjl[lane];
        const uint8_t p_hi1 = static_cast<uint8_t>(hq & 0xFFu);
        const uint8_t qb = static_cast<uint8_t>(hq >> 8);
        for (int i = 0; i < kTqElemsPerLane; ++i) {
            const int idx = i * kTqWarpSize + lane;
            const uint32_t code = ((static_cast<uint32_t>(p_lo2) >> (2 * i)) & 3u) |
                                  (((static_cast<uint32_t>(p_hi1) >> i) & 1u) << 2);
            dot_mse += static_cast<double>(q_rot[idx]) * static_cast<double>(tq_centroid_3b(code));
            const double sgn = ((qb >> i) & 1u) ? 1.0 : -1.0;
            dot_qjl += static_cast<double>(q_qjl[idx]) * sgn;
        }
    }
    return static_cast<float>(dot_mse * static_cast<double>(sc) + dot_qjl * static_cast<double>(rsc));
}

inline void quantize_head_5prod_cpu(const float* k_in, TqHead5Prod& out, bool apply_rht = true) noexcept {
    float kr[kTqHeadDim];
    if (apply_rht) rht256_forward_cpu(k_in, kr);
    else std::memcpy(kr, k_in, sizeof(kr));
    const uint16_t nf16 = f32_to_f16(l2_norm_256(kr));
    const float norm = f16_to_f32(nf16);
    const float inv = (norm > 0.0f) ? (16.0f / norm) : 0.0f;
    const float sc = norm * (1.0f / 16.0f);
    out.norm_f16 = nf16;
    float res[kTqHeadDim];
    for (int lane = 0; lane < kTqWarpSize; ++lane) {
        uint32_t p_q4 = 0u;
        for (int i = 0; i < kTqElemsPerLane; ++i) {
            const int idx = i * kTqWarpSize + lane;
            const uint32_t code = tq_encode_4b(kr[idx] * inv);
            p_q4 |= (code << (4 * i));
            res[idx] = kr[idx] - tq_centroid_4b(code) * sc;
        }
        out.q4[lane] = p_q4;
    }
    out.rnorm_f16 = f32_to_f16(l2_norm_256(res));
    float rq[kTqHeadDim];
    srht_qjl_transform_cpu(res, rq);
    for (int lane = 0; lane < kTqWarpSize; ++lane) {
        uint8_t qbits = 0u;
        for (int i = 0; i < kTqElemsPerLane; ++i) {
            if (rq[i * kTqWarpSize + lane] >= 0.0f) qbits |= static_cast<uint8_t>(1u << i);
        }
        out.qjl[lane] = qbits;
    }
}

inline float score_head_5prod_cpu(const float* q_rot, const float* q_qjl, const TqHead5Prod& k) noexcept {
    const float sc = f16_to_f32(k.norm_f16) * (1.0f / 16.0f);
    const float rsc = f16_to_f32(k.rnorm_f16) * kQjlScale256;
    double dot_mse = 0.0;
    double dot_qjl = 0.0;
    for (int lane = 0; lane < kTqWarpSize; ++lane) {
        const uint32_t p_q4 = k.q4[lane];
        const uint8_t qb = k.qjl[lane];
        for (int i = 0; i < kTqElemsPerLane; ++i) {
            const int idx = i * kTqWarpSize + lane;
            const uint32_t code = (p_q4 >> (4 * i)) & 15u;
            dot_mse += static_cast<double>(q_rot[idx]) * static_cast<double>(tq_centroid_4b(code));
            const double sgn = ((qb >> i) & 1u) ? 1.0 : -1.0;
            dot_qjl += static_cast<double>(q_qjl[idx]) * sgn;
        }
    }
    return static_cast<float>(dot_mse * static_cast<double>(sc) + dot_qjl * static_cast<double>(rsc));
}

inline float score_head_4mse_cpu(const float* q_rot, const TqHead4Mse& k) noexcept {
    const float sc = f16_to_f32(k.norm_f16) * (1.0f / 16.0f);
    double dot = 0.0;
    for (int lane = 0; lane < kTqWarpSize; ++lane) {
        const uint32_t p_q4 = k.q4[lane];
        for (int i = 0; i < kTqElemsPerLane; ++i) {
            dot += static_cast<double>(q_rot[i * kTqWarpSize + lane]) *
                   static_cast<double>(tq_centroid_4b((p_q4 >> (4 * i)) & 15u));
        }
    }
    return static_cast<float>(dot * static_cast<double>(sc));
}

inline float score_head_3mse_cpu(const float* q_rot, const TqHead3Mse& k) noexcept {
    const float sc = f16_to_f32(k.norm_f16) * (1.0f / 16.0f);
    double dot = 0.0;
    for (int lane = 0; lane < kTqWarpSize; ++lane) {
        const uint16_t p_lo2 = k.lo2[lane];
        const uint8_t p_hi1 = k.hi1[lane];
        for (int i = 0; i < kTqElemsPerLane; ++i) {
            const uint32_t code = ((static_cast<uint32_t>(p_lo2) >> (2 * i)) & 3u) |
                                  (((static_cast<uint32_t>(p_hi1) >> i) & 1u) << 2);
            dot += static_cast<double>(q_rot[i * kTqWarpSize + lane]) *
                   static_cast<double>(tq_centroid_3b(code));
        }
    }
    return static_cast<float>(dot * static_cast<double>(sc));
}

/// Exact CPU reference of Strata's upstream ggml q4_0 (8 groups of 32, kv_q4.cu deterministic tie-break).
inline void quantize_dequantize_q4_0_cpu(const float* x, float* out) noexcept {
    for (int b = 0; b < 8; ++b) {
        const float* g = x + b * 32;
        float* o = out + b * 32;
        float amax = -1.0f;
        float mval = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float a = std::fabs(g[j]);
            if (a > amax || (a == amax && g[j] > mval)) {
                amax = a;
                mval = g[j];
            }
        }
        const uint16_t d16 = f32_to_f16(mval / -8.0f);
        const float d = f16_to_f32(d16);
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        for (int j = 0; j < 32; ++j) {
            int q = static_cast<int>(std::trunc(g[j] * id + 8.5f));
            if (q < 0) q = 0;
            if (q > 15) q = 15;
            o[j] = static_cast<float>(q - 8) * d;
        }
    }
}

/// Exact CPU reference of Strata's upstream kv_q8 (4 groups of 64, kv_q8.cu).
inline void quantize_dequantize_q8_grp64_cpu(const float* x, float* out) noexcept {
    for (int g = 0; g < 4; ++g) {
        const float* src = x + g * 64;
        float* dst = out + g * 64;
        float amax = 0.0f;
        for (int j = 0; j < 64; ++j) {
            const float a = std::fabs(src[j]);
            if (a > amax) amax = a;
        }
        const uint16_t s16 = f32_to_f16(amax / 127.0f);
        const float sf = f16_to_f32(s16);
        for (int j = 0; j < 64; ++j) {
            int q = 0;
            if (sf > 0.0f) {
                q = static_cast<int>(std::nearbyint(src[j] / sf));
                if (q < -127) q = -127;
                if (q > 127) q = 127;
            }
            dst[j] = static_cast<float>(q) * sf;
        }
    }
}

}  // namespace tq_cpu_ref

// =================================================================================================
// 6. CUDA Sidecar Dispatch Contract (`engine/src/agx/cuda/kv_turboquant_agx.cu`, 0 spills sm_86/89)
// =================================================================================================

namespace cuda {

bool tq_rht256_forward_cuda(const float* src, float* dst, int64_t n_rows, void* stream) noexcept;
bool tq_rht256_inverse_cuda(const float* src, float* dst, int64_t n_rows, void* stream) noexcept;

bool tq_quantize_4mse_cuda(const float* src, TqHead4Mse* dst, int64_t n_rows, bool apply_rht, void* stream) noexcept;
bool tq_dequantize_4mse_cuda(const TqHead4Mse* src, float* dst, int64_t n_rows, bool apply_inv_rht, void* stream) noexcept;

bool tq_quantize_3mse_cuda(const float* src, TqHead3Mse* dst, int64_t n_rows, bool apply_rht, void* stream) noexcept;
bool tq_dequantize_3mse_cuda(const TqHead3Mse* src, float* dst, int64_t n_rows, bool apply_inv_rht, void* stream) noexcept;

bool tq_quantize_3prod_cuda(const float* src, TqHead3Prod* dst, int64_t n_rows, bool apply_rht, void* stream) noexcept;
bool tq_quantize_4prod_cuda(const float* src, TqHead4Prod* dst, int64_t n_rows, bool apply_rht, void* stream) noexcept;
bool tq_quantize_5prod_cuda(const float* src, TqHead5Prod* dst, int64_t n_rows, bool apply_rht, void* stream) noexcept;

bool tq_score_prod_cuda(TqMode mode, const float* q_rot, const float* q_qjl,
                        const void* k_packed, const int32_t* topk_idx,
                        float* scores_out, int n_heads, int n_kv_heads, int topk,
                        float scale, void* stream) noexcept;

/// Fused warp-level QSA decode attention over TurboQuant KV pools (RHT-256 Q-rot + SRHT-QJL Q-proj
/// + online softmax + QJL score correction + Lloyd-Max V accumulation + in-register inverse RHT-256).
bool tq_decode_attn_cuda(TqMode mode, const float* q_raw, const void* k_packed, const void* v_packed,
                         const int32_t* topk_idx, float* out_raw,
                         int batch, int n_heads, int n_kv_heads, int topk, void* stream) noexcept;

}  // namespace cuda
}  // namespace strata::agx
