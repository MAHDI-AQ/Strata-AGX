#pragma once
// include/strata/agx/vit_fa2_hd72.hpp - Opt-in fused FlashAttention-2 CUDA sidecar
// (`STRATA_VIT_FA2_HD72=1`, `STRATA_VIT_FP8_FA2=1`, default OFF) specialized for Vision
// Transformer `head_dim=72` (`sm_80+` / `sm_86` FP16/BF16 `HMMA.16816` & `sm_89` Ada FP8 E4M3
// FP8 E4M3 `QMMA.16832` with SageAttention K/V mean smoothing, per-channel `[72]` V scaling,
// pre-transposed/permuted `V_T[72][64]`, and direct FP16/HF/BF16 output eliminating `k_cast`).
//
// Eliminates O(N^2) score matrix materialization (`d_S`) in `strata-vision` (`terminal/tools/vision/own/`),
// keeping 100% native full-resolution token counts (1080p=8,160 patches / 2,040 merged tokens,
// 1440p=14,400 patches / 3,600 merged tokens, 4K=32,640 patches / 8,160 merged tokens) with zero
// downscaling and zero global padding overhead.
//
// Pure C++17 header: safe to include from host-only `.cpp` translation units without CUDA headers.

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace strata::agx {

constexpr int kVitFa2HeadDim = 72;
constexpr int kVitFa2HeadPad = 80;
constexpr int kVitFa2SmemCols = 88;
constexpr int kVitFa2BlockM = 64;
constexpr int kVitFa2BlockN = 64;
constexpr int kVitFa2Threads = 128;
constexpr size_t kVitFa2StaticSmemBytes =
    (2u + 1u) * static_cast<size_t>(kVitFa2BlockN) * static_cast<size_t>(kVitFa2SmemCols) * sizeof(uint16_t);

// Ada sm_89 FP8 E4M3 ViT FA2 tile geometry:
//   - Q/K global staging stride: 80 B (72 valid FP8 channels + 8 zero pad bytes -> 5 x 16B chunks).
//   - K SMEM: [2][64][128] (16,384 B, 8 x 16B chunks, bank-conflict-free c ^ (r & 7) swizzle; chunk 5 zeroed once).
//   - V_T SMEM: [2][72][64] (9,216 B, 4 x 16B chunks, bank-conflict-free c ^ ((r >> 1) & 3) swizzle).
//   - s_sk SMEM: [2][64] FP32 per-token K scales (512 B).
//   - Total static SMEM: 26,112 B (25.5 KiB -> 3 CTAs/SM = 12 warps/SM on sm_89, 0 B ptxas reg-spills).
constexpr int kVitFp8Fa2GlobalKStride = 80;
constexpr int kVitFp8Fa2SmemKCols     = 128;
constexpr int kVitFp8Fa2KStepsQ       = 3;   // ceil(72 / 32) = 3 (internal pad 72 -> 96)
constexpr int kVitFp8Fa2KStepsPV      = 2;   // 64 / 32 = 2
constexpr int kVitFp8Fa2NTilesO       = 9;   // 72 / 8 = 9 (exact, zero wasted output tiles)
constexpr float kVitFp8Fa2E4M3Max     = 448.0f;
constexpr float kVitFp8Fa2PScale      = 224.0f;
constexpr float kVitFp8Fa2Log2PScale  = 7.807354922057604f;  // log2(224.0)
constexpr size_t kVitFp8Fa2StaticSmemBytes =
    (2u * static_cast<size_t>(kVitFa2BlockN) * static_cast<size_t>(kVitFp8Fa2SmemKCols)) +
    (2u * static_cast<size_t>(kVitFa2HeadDim) * static_cast<size_t>(kVitFa2BlockN)) +
    (2u * static_cast<size_t>(kVitFa2BlockN) * sizeof(float));

/// Output storage format for fused FA2 epilogue (eliminates 27+ k_cast / k_vg_cast launches).
enum VitFa2OutKind : int {
    kVitFa2OutF32  = 0,  // FP32 output (legacy / K_F32 / K_BH)
    kVitFa2OutF16  = 1,  // Direct IEEE FP16 (__floats2half2_rn)
    kVitFa2OutHF   = 2,  // Direct clamped FP16 ([-65504, 65504] + __floats2half2_rn; bit-exact to K_HF k_cast)
    kVitFa2OutBF16 = 3,  // Direct BF16 (__floats2bfloat162_rn)
};

/// Map VitGpu/VisionGraph MatKind (0=F32, 1=F16, 2=BF16, 3=BH, 4=HF) to VitFa2OutKind.
inline constexpr int vit_fa2_out_kind_from_mat(int mat_kind) noexcept {
    if (mat_kind == 1) return kVitFa2OutF16;
    if (mat_kind == 4) return kVitFa2OutHF;
    if (mat_kind == 2) return kVitFa2OutBF16;
    return kVitFa2OutF32;
}

/// Exact 16-key bijection aligning m16n8k32 C/D (S) register layout to m16n8k32 A (P) operand layout
/// with ZERO warp shuffles and ZERO SMEM sP buffer. Applied to V_T columns during pre-transpose.
#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr int vit_fp8_fa2_perm16(int k) noexcept {
    return (k & ~15) | ((k & 6) << 1) | ((k & 8) >> 2) | (k & 1);
}

inline bool vit_fa2_parse_bool_env(const char* name) noexcept {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return false;
    std::string s(raw);
    const size_t first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return false;
    const size_t last = s.find_last_not_of(" \t\r\n");
    s = s.substr(first, last - first + 1);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s == "1" || s == "true" || s == "on" || s == "yes";
}

inline bool vit_fa2_hd72_enabled() noexcept {
    return vit_fa2_parse_bool_env("STRATA_VIT_FA2_HD72");
}

/// Opt-in (`default=0`): Ada sm_89 FP8 E4M3 ViT FlashAttention-2 with SageAttention K/V smooth.
inline bool vit_fp8_fa2_enabled() noexcept {
    return vit_fa2_parse_bool_env("STRATA_VIT_FP8_FA2");
}

/// Diagnostic opt-out (`default=0`): force legacy FP32 FA2 output + k_cast instead of direct FP16 output.
inline bool vit_fa2_out_f32_forced() noexcept {
    return vit_fa2_parse_bool_env("STRATA_VIT_FA2_OUT_F32");
}

/// Diagnostic opt-out (`default=0`): force legacy FP32 `K_F32` patch_embed instead of FP16 `K_HF` + kFp16 TEX.
inline bool vit_patch_f32_forced() noexcept {
    return vit_fa2_parse_bool_env("STRATA_VIT_PATCH_F32");
}

/// Endpoint layer protection level for FP8 FA2 (`0`=none, `1`=layers 0 & L-1, `2`=layers 0,1,L-2,L-1, `3`=0,1,2,L-3..L-1).
/// Reads `STRATA_VIT_FP8_FA2_PROTECT_ENDS` if set, otherwise inherits `STRATA_VIT_FP8_PROTECT_ENDS`.
inline int vit_fp8_fa2_protect_ends_level() noexcept {
    const char* raw = std::getenv("STRATA_VIT_FP8_FA2_PROTECT_ENDS");
    if (raw == nullptr || raw[0] == '\0') {
        raw = std::getenv("STRATA_VIT_FP8_PROTECT_ENDS");
    }
    if (raw == nullptr || raw[0] == '\0') return 0;
    const int lvl = std::atoi(raw);
    return std::clamp(lvl, 0, 3);
}

/// Returns true iff ViT layer `layer_idx` in `[0, n_layers)` is eligible for FP8 FA2 under `protect_ends`.
/// `protect_ends == 2` keeps layers `0, 1, n_layers-2, n_layers-1` (e.g. `0, 1, 25, 26`) in exact FP16 FA2.
inline constexpr bool vit_fp8_fa2_layer_eligible(int layer_idx, int n_layers, int protect_ends) noexcept {
    if (n_layers <= 0 || layer_idx < 0 || layer_idx >= n_layers) return false;
    if (protect_ends <= 0) return true;
    return (layer_idx >= protect_ends) && (layer_idx < n_layers - protect_ends);
}

struct VitFa2LaunchPlan {
    int grid_x = 0;
    int grid_y = 0;
    int grid_z = 0;
    int block_x = kVitFa2Threads;
    size_t smem_bytes = kVitFa2StaticSmemBytes;
    bool ragged = false;
    bool valid = false;
    uint64_t total_flops = 0;
    uint64_t fa2_min_dram_bytes = 0;
    uint64_t materialized_score_bytes = 0;
};

// Pure C++17 launch-geometry and analytical roofline planner (also used by offline CPU tests).
inline VitFa2LaunchPlan compute_vit_fa2_launch_plan(
    int N, int H, int head_dim, int num_windows = 0, int max_win_len = 0,
    const int* host_cu_seqlens = nullptr) noexcept {
    VitFa2LaunchPlan plan;
    if (N <= 0 || H <= 0 || head_dim != kVitFa2HeadDim) return plan;

    if (num_windows > 0) {
        if (max_win_len <= 0) return plan;
        plan.ragged = true;
        plan.grid_x = (max_win_len + kVitFa2BlockM - 1) / kVitFa2BlockM;
        plan.grid_y = H;
        plan.grid_z = num_windows;
        uint64_t sum_sq = 0;
        if (host_cu_seqlens != nullptr) {
            for (int w = 0; w < num_windows; ++w) {
                const int64_t len = static_cast<int64_t>(host_cu_seqlens[w + 1]) -
                                    static_cast<int64_t>(host_cu_seqlens[w]);
                if (len < 0) return VitFa2LaunchPlan{};
                sum_sq += static_cast<uint64_t>(len) * static_cast<uint64_t>(len);
            }
        } else {
            sum_sq = static_cast<uint64_t>(num_windows) *
                     static_cast<uint64_t>(max_win_len) * static_cast<uint64_t>(max_win_len);
        }
        // Bidirectional Q@K^T (2*H*sum_sq*HD) + P@V (2*H*sum_sq*HD)
        plan.total_flops = 4ull * static_cast<uint64_t>(H) * static_cast<uint64_t>(head_dim) * sum_sq;
        plan.materialized_score_bytes = 2ull * static_cast<uint64_t>(H) * sum_sq;
    } else {
        plan.ragged = false;
        plan.grid_x = (N + kVitFa2BlockM - 1) / kVitFa2BlockM;
        plan.grid_y = H;
        plan.grid_z = 1;
        const uint64_t n64 = static_cast<uint64_t>(N);
        plan.total_flops = 4ull * static_cast<uint64_t>(H) * static_cast<uint64_t>(head_dim) * n64 * n64;
        plan.materialized_score_bytes = 2ull * static_cast<uint64_t>(H) * n64 * n64;
    }

    // Cold minimum DRAM traffic: read Q, K, V (FP16/BF16, 2B each) + write O (FP32, 4B) = 10B * N * D.
    plan.fa2_min_dram_bytes = 10ull * static_cast<uint64_t>(N) *
                              static_cast<uint64_t>(H) * static_cast<uint64_t>(head_dim);
    plan.valid = (plan.grid_x > 0 && plan.grid_y > 0 && plan.grid_z > 0);
    return plan;
}

inline VitFa2LaunchPlan compute_vit_fp8_fa2_launch_plan(
    int N, int H, int head_dim, int num_windows = 0, int max_win_len = 0,
    const int* host_cu_seqlens = nullptr) noexcept {
    VitFa2LaunchPlan plan = compute_vit_fa2_launch_plan(
        N, H, head_dim, num_windows, max_win_len, host_cu_seqlens);
    if (!plan.valid) return plan;
    plan.smem_bytes = kVitFp8Fa2StaticSmemBytes;
    // Direct FP16 output + FP8 Q/K/V_T: 3*1B + 2B = 5B * N * D cold DRAM floor.
    plan.fa2_min_dram_bytes = 5ull * static_cast<uint64_t>(N) *
                              static_cast<uint64_t>(H) * static_cast<uint64_t>(head_dim);
    return plan;
}

#if (defined(STRATA_AGX_VIT_FA2_HD72) || defined(STRATA_AGX_EXT)) && !defined(STRATA_VIT_HIP)
// Returns true iff STRATA_VIT_FA2_HD72 (or STRATA_VIT_FP8_FA2 on sm_89) is enabled, head_dim == 72, and sm_80+.
bool vit_fa2_hd72_active(int device, int head_dim) noexcept;

// Returns true iff STRATA_VIT_FP8_FA2 is enabled, head_dim == 72, and `device` is CUDA sm_89+ (Ada).
bool vit_fp8_fa2_hd72_active(int device, int head_dim) noexcept;

// Fused FlashAttention-2 forward for FP16 Q/K/V [N, D] -> FP32 O [N, D] (D = H * 72, row-major).
bool vit_fa2_hd72_forward_f16(
    const uint16_t* d_q, const uint16_t* d_k, const uint16_t* d_v,
    float* d_out, int N, int H, int D, float sm_scale,
    const int* d_cu_seqlens, int num_windows, int max_win_len,
    void* cuda_stream, std::string& err);

// Direct-FP16/HF/BF16 output variant (eliminates post-attention k_cast / k_vg_cast + 2x DRAM writes).
bool vit_fa2_hd72_forward_f16_out16(
    const uint16_t* d_q, const uint16_t* d_k, const uint16_t* d_v,
    uint16_t* d_out16, int out_kind, int N, int H, int D, float sm_scale,
    const int* d_cu_seqlens, int num_windows, int max_win_len,
    void* cuda_stream, std::string& err);

// Fused FlashAttention-2 forward for BF16 Q/K/V [N, D] -> FP32 O [N, D] (D = H * 72, row-major).
bool vit_fa2_hd72_forward_bf16(
    const uint16_t* d_q, const uint16_t* d_k, const uint16_t* d_v,
    float* d_out, int N, int H, int D, float sm_scale,
    const int* d_cu_seqlens, int num_windows, int max_win_len,
    void* cuda_stream, std::string& err);

// Direct-FP16/HF/BF16 output variant for BF16 Q/K/V inputs.
bool vit_fa2_hd72_forward_bf16_out16(
    const uint16_t* d_q, const uint16_t* d_k, const uint16_t* d_v,
    uint16_t* d_out16, int out_kind, int N, int H, int D, float sm_scale,
    const int* d_cu_seqlens, int num_windows, int max_win_len,
    void* cuda_stream, std::string& err);

// Ada sm_89 FP8 E4M3 ViT FlashAttention-2 with SageAttention Smooth-K + Smooth-V +
// per-channel [72] V scaling + pre-transposed/permuted V_T[72][64] (0 B ptxas reg-spills, capture-safe).
// When `out_kind == kVitFa2OutF32`, writes FP32 to `d_out`; otherwise writes direct 16-bit output to `d_out`.
bool vit_fp8_fa2_hd72_forward_f16(
    const uint16_t* d_q, const uint16_t* d_k, const uint16_t* d_v,
    void* d_out, int out_kind, int N, int H, int D, float sm_scale,
    const int* d_cu_seqlens, int num_windows, int max_win_len,
    void* cuda_stream, std::string& err);

// Unified per-layer ViT FA2 dispatcher (chooses FP8 FA2 vs FP16 FA2 under PROTECT_ENDS and
// direct-FP16 output when `o_mat_kind` in {F16, HF, BF16}, setting `out_wrote_16`).
bool vit_fa2_hd72_dispatch_layer_f16(
    int device, int layer_idx, int n_layers, int o_mat_kind,
    const uint16_t* d_q, const uint16_t* d_k, const uint16_t* d_v,
    float* d_ctx, int N, int H, int D, float sm_scale,
    void* cuda_stream, bool& out_wrote_16, std::string& err);

// Release per-device FP8 FA2 scratch allocations (safe during CUDA runtime teardown).
void vit_fp8_fa2_hd72_release_device(int device) noexcept;
#else
inline bool vit_fa2_hd72_active(int, int) noexcept { return false; }
inline bool vit_fp8_fa2_hd72_active(int, int) noexcept { return false; }
inline bool vit_fa2_hd72_forward_f16(
    const uint16_t*, const uint16_t*, const uint16_t*,
    float*, int, int, int, float,
    const int*, int, int, void*, std::string&) { return false; }
inline bool vit_fa2_hd72_forward_f16_out16(
    const uint16_t*, const uint16_t*, const uint16_t*,
    uint16_t*, int, int, int, int, float,
    const int*, int, int, void*, std::string&) { return false; }
inline bool vit_fa2_hd72_forward_bf16(
    const uint16_t*, const uint16_t*, const uint16_t*,
    float*, int, int, int, float,
    const int*, int, int, void*, std::string&) { return false; }
inline bool vit_fa2_hd72_forward_bf16_out16(
    const uint16_t*, const uint16_t*, const uint16_t*,
    uint16_t*, int, int, int, int, float,
    const int*, int, int, void*, std::string&) { return false; }
inline bool vit_fp8_fa2_hd72_forward_f16(
    const uint16_t*, const uint16_t*, const uint16_t*,
    void*, int, int, int, int, float,
    const int*, int, int, void*, std::string&) { return false; }
inline bool vit_fa2_hd72_dispatch_layer_f16(
    int, int, int, int, const uint16_t*, const uint16_t*, const uint16_t*,
    float*, int, int, int, float, void*, bool& out_wrote_16, std::string&) {
    out_wrote_16 = false;
    return false;
}
inline void vit_fp8_fa2_hd72_release_device(int) noexcept {}
#endif

}  // namespace strata::agx
