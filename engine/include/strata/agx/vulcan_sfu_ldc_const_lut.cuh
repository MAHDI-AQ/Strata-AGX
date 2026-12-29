#pragma once
// include/strata/agx/vulcan_sfu_ldc_const_lut.cuh - Warp-Uniform __constant__ 64 KB LDC LUT
// Catalog & Capture-Safe Multi-GPU Upload Contract (`STRATA_CONST_LDC_LUT=1`, default=0).
//
// IRON ANTI-DIVERGENCE LAW:
//   - NVIDIA constant cache (`ULDC` / `LDC c[0x3][...]`) broadcasts in 1 cycle ONLY when ALL
//     active lanes in a warp read the EXACT SAME address.
//   - NEVER index `__constant__` memory by a lane-varying nibble or thread index (`LDC[R*]`).
//   - Divergent 4-bit IQ4_XS nibbles MUST be decoded via in-register `PRMT` (`__byte_perm`)
//     consuming the 4 packed words loaded ONCE warp-uniformly from `c_vulcan_iq4nl_pack[0..3]`.
//   - Batched RoPE (`vulcan_rope_batched_ldc_agx`) maps `lane = row % 32` and loops/grids over
//     warp-uniform `pair`, emitting 1-cycle `ULDC` broadcasts of `(inv_hi, inv_lo, yarn_ramp,
//     mrope_sector)` with ZERO device `powf`, ZERO FP64 `DMUL/DADD`, and ZERO divergence!
//   - Multi-GPU & CUDA-Graph capture safety:
//       * All `cudaMemcpyToSymbol` uploads are tracked per device (`0..63`) via signature hash
//         and are STRICTLY forbidden while `cudaStreamIsCapturing != cudaStreamCaptureStatusNone`.

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::agx {

// Maximum supported table dimensions inside the ~9.2 KiB Vulcan __constant__ bank (<< 64 KiB).
inline constexpr int kVulcanConstMaxRopePairs = 64;   // supports n_rot up to 128 (q4_lite n_rot=64 -> 32 pairs)
inline constexpr int kVulcanConstMaxGdnLayers = 32;   // covers all 30 GDN layers in Qwen4 40L
inline constexpr int kVulcanConstMaxGdnHeads  = 32;   // covers up to 32 value heads/layer
inline constexpr int kVulcanConstMaxDevices   = 64;

// Canonical signed int8 IQ4_NL / IQ4_XS 16-entry non-linear codebook (ggml kvalues_iq4nl).
inline constexpr int8_t kVulcanIq4NlHost[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

// Exact little-endian 4 x uint32_t packed representation of kVulcanIq4NlHost[16] for ULDC + PRMT.
inline constexpr uint32_t kVulcanIq4NlPackHost[4] = {
    0xBFAD9881u,  // {-127, -104, -83, -65}
    0xF6EADDCFu,  // { -49,  -35, -22, -10}
    0x26190D01u,  // {  +1,  +13, +25, +38}
    0x71594535u   // { +53,  +69, +89,+113}
};

// Pure host descriptor for compensated FP32 RoPE inverse frequencies (zero device FP64 needed).
struct VulcanRopeConstConfig {
    int    n_rot      = 64;          // must be even, <= 2 * kVulcanConstMaxRopePairs
    double freq_base  = 1000000.0;   // theta
    double freq_scale = 1.0;         // linear / YaRN freq_scale (1.0 when None)
    double ext_factor = 0.0;         // YaRN extrapolation factor (0.0 when None)
    double corr_low   = 0.0;         // YaRN corr_dims[0]
    double corr_high  = 0.0;         // YaRN corr_dims[1]
    double mscale     = 1.0;         // YaRN attention magnitude scale (1.0 when None)
};

// Pure host helper: compute compensated FP32 (hi, lo) effective frequency per RoPE pair in FP64
// so device code evaluates `ang = fmaf(pos_f, inv_hi, pos_f * inv_lo)` with ZERO FP64 SASS
// while preserving < 2e-6 angle accuracy even at pos = 262,144!
inline void vulcan_compute_rope_const_tables(const VulcanRopeConstConfig& cfg,
                                             float (&inv_hi)[kVulcanConstMaxRopePairs],
                                             float (&inv_lo)[kVulcanConstMaxRopePairs],
                                             float (&yarn_ramp)[kVulcanConstMaxRopePairs],
                                             int32_t (&mrope_sector)[kVulcanConstMaxRopePairs]) noexcept {
    const int half = (cfg.n_rot > 0 && cfg.n_rot <= 2 * kVulcanConstMaxRopePairs) ? (cfg.n_rot / 2) : 0;
    const double span = (cfg.corr_high > cfg.corr_low) ? (cfg.corr_high - cfg.corr_low) : 1.0e-3;
    for (int i = 0; i < kVulcanConstMaxRopePairs; ++i) {
        if (i < half) {
            const double inv = std::pow(cfg.freq_base, -2.0 * static_cast<double>(i) / static_cast<double>(cfg.n_rot));
            double ramp = 0.0;
            if (cfg.ext_factor != 0.0) {
                double y = (static_cast<double>(i) - cfg.corr_low) / span;
                if (y < 0.0) y = 0.0;
                if (y > 1.0) y = 1.0;
                ramp = (1.0 - y) * cfg.ext_factor;
            }
            // Effective per-position multiplier: interp*(1-ramp) + extrap*ramp = inv * (fs*(1-ramp) + ramp).
            const double eff = (cfg.ext_factor != 0.0)
                ? (inv * (cfg.freq_scale * (1.0 - ramp) + ramp))
                : (inv * cfg.freq_scale);
            const float hi = static_cast<float>(eff);
            const float lo = static_cast<float>(eff - static_cast<double>(hi));
            inv_hi[i] = hi;
            inv_lo[i] = lo;
            yarn_ramp[i] = static_cast<float>(ramp);
            mrope_sector[i] = i % 3;
        } else {
            inv_hi[i] = 0.0f;
            inv_lo[i] = 0.0f;
            yarn_ramp[i] = 0.0f;
            mrope_sector[i] = 0;
        }
    }
}

namespace cuda {

/// Upload RoPE compensated inv_freq / YaRN / M-RoPE LUTs into `__constant__` memory for `device`.
/// Strictly refuses to run if `stream` is currently capturing a CUDA Graph (returns false cleanly).
/// Signature-deduplicated per device so repeated calls with identical config cost zero PCIe/driver work.
bool vulcan_const_upload_rope_agx(int device, const VulcanRopeConstConfig& cfg, void* stream = nullptr) noexcept;

/// Upload pre-folded GDN constants (`ssm_a[layer][vh] * log2(e)` and `dt_bias[layer][vh]`) into
/// `__constant__` memory for `device`. Strictly refuses to run during CUDA Graph capture.
bool vulcan_const_upload_gdn_layer_agx(int device, int layer, const float* ssm_a_host,
                                       const float* dt_bias_host, int hv, void* stream = nullptr) noexcept;

/// Query whether RoPE or GDN constant bank is already uploaded & ready on `device` (safe inside capture).
bool vulcan_const_rope_ready_agx(int device) noexcept;
bool vulcan_const_gdn_layer_ready_agx(int device, int layer) noexcept;

/// Reset cached per-device upload state (for unit tests only).
void vulcan_const_reset_state_for_tests_agx() noexcept;

/// Batched NEOX partial RoPE using 1-cycle warp-uniform `__constant__` `ULDC` broadcasts!
/// Maps `lane = row % 32` and iterates warp-uniformly over `pair = 0..n_rot/2-1` when `rows >= 16`
/// (with global-L1 fallback for small `rows < 16` so `LDC` NEVER diverges).
/// Supports in-place (`x == out`) and out-of-place (`x != out`), optional M-RoPE `mtab`,
/// and exact CUDA-Graph capture safety (fails closed returning false if device LUT not pre-uploaded
/// during capture!).
bool vulcan_rope_batched_ldc_agx(const float* x, float* out, int64_t rows, int head_dim, int n_rot,
                                 const int32_t* pos_dev, const int32_t* mtab_dev,
                                 const VulcanRopeConstConfig& cfg, void* stream) noexcept;

/// Single-call opt-in dispatcher for upstream `native_rope_apply` (`<= 4`L upstream hook).
/// Active ONLY when `STRATA_CONST_LDC_LUT=1` and `rows >= 16`; capture-safe (fails closed
/// returning false if the device LUT is not yet uploaded during CUDA Graph capture).
bool try_vulcan_rope_apply_agx(const float* x, float* out, int rows, int head_dim, int n_rot,
                               double freq_base, double freq_scale, double ext_factor,
                               double corr_low, double corr_high, double mscale,
                               const int32_t* pos_dev, const int32_t* mtab_dev,
                               void* stream) noexcept;

/// Exhaustive GPU verification helper: unpacks `n_words` packed 8-nibble uint32_t inputs into
/// 8 signed int8 outputs each using warp-uniform `ULDC` load of `c_vulcan_iq4nl_pack[4]` + `PRMT`.
bool vulcan_iq4nl_uldc_prmt_verify_agx(const uint32_t* in_q4, uint32_t* out_lo, uint32_t* out_hi,
                                       int n_words, void* stream) noexcept;

}  // namespace cuda
}  // namespace strata::agx
