// include/strata/agx/dispatch_moe_iq_agx.hpp - Zero-conflict sidecar dispatchers for Lane B
// MoE W64 TC, SH9 (VEC128 / IQ3S / KSCALAR), NC8, IQ/Dense BM=64 cp.async, IlQ5K 0-spill,
// native_mmvq_il_v2, ampere_q80_2048/ampere_il_2048, and Fused GR / SoA128 extensions.
//
// Every entry point is strictly gated by `#ifdef STRATA_AGX_EXT` and runtime `default=0` env flags
// from `strata/agx/env_decode.hpp`, guaranteeing 0-byte / 0-symbol diff on non-AGX `flash_next` builds.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {
struct NativeExpertLayout;
struct FusedGrArgs;
}  // namespace strata::kernels

namespace strata::agx::moe_iq {

#ifdef STRATA_AGX_EXT

// ---- 1. MoE W64 TC (moe_w64_tc_agx.cu) ----
bool moe_w64_tc_agx_enabled() noexcept;
bool moe_w64_tc_agx_qwen4_ok(int64_t n_embd) noexcept;
/// Returns: 0 = not launched, 1 = all-TC complete, 2 = GU TC only, 3 = hot/cold GU+DN, 4 = hot/cold GU only.
int moe_w64_tc_agx_try_launch(
    const strata::kernels::NativeExpertLayout& L,
    const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
    const int32_t* ent_dst, const int32_t* ent_tok,
    int64_t cap_groups, int64_t cap_entries,
    const void* x_q8_1, void* scratch, float* out,
    bool hot_cold_ok, void* stream,
    const int32_t** cold_count_out = nullptr, const int32_t** cold_idx_out = nullptr);

// ---- 2. MoE SH9 VEC128 / IQ3S / KSCALAR (moe_w64_tc_agx.cu + moe_sh9_q4_agx.cuh) ----
bool moe_sh9_agx_iq3s_enabled() noexcept;
bool moe_sh9_agx_kscalar_enabled() noexcept;
bool moe_sh9_agx_kscalar_type_ok(int ty) noexcept;
int moe_sh9_agx_vec128_mode() noexcept;
bool moe_sh9_agx_vec128_type_ok(int ty, int mode) noexcept;
bool moe_sh9_agx_any_enabled() noexcept;
bool moe_sh9_agx_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff,
                           int exp_mode_val, bool auto_em, bool iq3_sh9_on, bool base_ok) noexcept;
bool moe_sh9_agx_try_grouped(
    const strata::kernels::NativeExpertLayout& L,
    const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
    const int32_t* ent_dst, const int32_t* ent_tok,
    int64_t cap_groups, int64_t cap_entries,
    const void* x_q8_1, void* hq, float* out,
    const void* sh_gate, const void* sh_up, const void* sh_down,
    void* sh_hq, float* sh_out, int sh_ntok, void* stream);
bool moe_sh9_agx_try_routed_gu(
    const strata::kernels::NativeExpertLayout& L,
    const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
    const int32_t* ent_tok, int64_t cap_groups,
    const void* x_q8_1, void* hq, void* stream);
bool moe_sh9_agx_try_routed_down(
    const strata::kernels::NativeExpertLayout& L,
    const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
    const int32_t* ent_dst, int64_t cap_groups,
    const void* hq, float* out, void* stream);

// ---- 3. MoE NC8 (moe_w64_tc_agx.cu) ----
bool moe_nc8_agx_try_gu(
    const strata::kernels::NativeExpertLayout& L,
    unsigned gy, int64_t cap_groups,
    const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
    const int32_t* ent_tok, const void* x_q8_1,
    float* gate, float* up, void* stream);
bool moe_nc8_agx_try_down(
    const strata::kernels::NativeExpertLayout& L,
    unsigned gd, int64_t cap_groups,
    const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
    const int32_t* ent_dst, const void* hq, float* out, void* stream);

// ---- 4. Dense BM=64 cp.async Decode (iq_dense_agx.cu + dense_q5k_iq4xs_bm64.cuh) ----
bool dense_i8_tc_agx_q6k_bm64_dec_enabled();
bool dense_i8_tc_agx_q8_bm64_dec_enabled();
bool dense_i8_tc_agx_qwen4_dec_bm64_ext_enabled();
void dense_i8_tc_agx_set_qwen4_dec_bm64_ext(int mode) noexcept;
bool dense_i8_tc_agx_bm64_allow(int ggml_type, int n_out, int ncols);
bool dense_i8_tc_agx_try_bm64_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                                   int n_in, int n_out, int T, void* stream);

// ---- 5. Native MMVQ / IlQ5K 0-spill / Ampere 2048 / il_v2 (iq_dense_agx.cu) ----
int native_mmvq_agx_small_rows_mode() noexcept;
bool native_mmvq_agx_try_ampere_q80_2048(const void* weights, const void* x_q8_1, float* y,
                                         int n_in, int n_out, int ncols, void* stream);
bool native_mmvq_agx_try_ampere_il_2048(int ggml_type, const void* weights, const void* x_il, float* y,
                                        int n_in, int n_out, int ncols, void* stream);
bool native_mmvq_agx_try_ilq5k_nospill(int ggml_type, const void* weights, const void* x_il, float* y,
                                       int n_in, int n_out, int ncols, int rows, void* stream);
int native_mmvq_agx_il_89_rows(int ggml_type, int ncols, int n_out) noexcept;
int native_mmvq_agx_il_89_pf(int ggml_type, int ncols, int n_out) noexcept;
bool native_mmvq_il_v2_agx_supported(int ggml_type, int ncols, int n_out);
bool native_mmvq_il_v2_agx_launch(int ggml_type, const void* weights, const void* x_q8_1, const void* x_il,
                                  float* y, int n_in, int n_out, int ncols, void* stream);

// ---- 6. Fused GR / Hyper-Connection AGX (iq_dense_agx.cu) ----
int fused_gr_agx_hc_soa128_kind(const void* q8_dev);
void fused_gr_agx_hc_soa128_register(const void* q8_dev, int kind);
void fused_gr_agx_hc_soa128_unregister(const void* q8_dev);
void fused_gr_agx_prewarm_device_props(int dev);
bool fused_gr_agx_try_q8_t(const strata::kernels::FusedGrArgs* a, int n_tok,
                           float* part, float* ssg, void* stream, int soa_down_kind, int soa_up_kind);
bool fused_gr_agx_try_wide(const strata::kernels::FusedGrArgs* a, int n_tok, float* xn_scratch,
                           void* stream, unsigned long long* stamp_buf, int stamp_i0, bool* q8_written);

#else  // !STRATA_AGX_EXT (0-byte / 0-symbol diff on flash_next)

inline constexpr bool moe_w64_tc_agx_enabled() noexcept { return false; }
inline constexpr bool moe_w64_tc_agx_qwen4_ok(int64_t) noexcept { return false; }
inline constexpr int moe_w64_tc_agx_try_launch(
    const strata::kernels::NativeExpertLayout&,
    const unsigned long long*, const int32_t*, const int32_t*,
    const int32_t*, const int32_t*, int64_t, int64_t,
    const void*, void*, float*, bool, void*,
    const int32_t** = nullptr, const int32_t** = nullptr) noexcept { return 0; }
inline constexpr bool moe_sh9_agx_iq3s_enabled() noexcept { return false; }
inline constexpr bool moe_sh9_agx_kscalar_enabled() noexcept { return false; }
inline constexpr bool moe_sh9_agx_kscalar_type_ok(int) noexcept { return false; }
inline constexpr int moe_sh9_agx_vec128_mode() noexcept { return 0; }
inline constexpr bool moe_sh9_agx_vec128_type_ok(int, int) noexcept { return false; }
inline constexpr bool moe_sh9_agx_any_enabled() noexcept { return false; }
inline constexpr bool moe_sh9_agx_supported(int, int, int64_t, int64_t, int, bool, bool, bool) noexcept { return false; }
inline constexpr bool moe_sh9_agx_try_grouped(
    const strata::kernels::NativeExpertLayout&,
    const unsigned long long*, const int32_t*, const int32_t*,
    const int32_t*, const int32_t*, int64_t, int64_t,
    const void*, void*, float*, const void*, const void*, const void*,
    void*, float*, int, void*) noexcept { return false; }
inline constexpr bool moe_sh9_agx_try_routed_gu(
    const strata::kernels::NativeExpertLayout&,
    const unsigned long long*, const int32_t*, const int32_t*,
    const int32_t*, int64_t, const void*, void*, void*) noexcept { return false; }
inline constexpr bool moe_sh9_agx_try_routed_down(
    const strata::kernels::NativeExpertLayout&,
    const unsigned long long*, const int32_t*, const int32_t*,
    const int32_t*, int64_t, const void*, float*, void*) noexcept { return false; }
inline constexpr bool moe_nc8_agx_try_gu(
    const strata::kernels::NativeExpertLayout&, unsigned, int64_t,
    const unsigned long long*, const int32_t*, const int32_t*,
    const int32_t*, const void*, float*, float*, void*) noexcept { return false; }
inline constexpr bool moe_nc8_agx_try_down(
    const strata::kernels::NativeExpertLayout&, unsigned, int64_t,
    const unsigned long long*, const int32_t*, const int32_t*,
    const int32_t*, const void*, float*, void*) noexcept { return false; }
inline constexpr bool dense_i8_tc_agx_q6k_bm64_dec_enabled() noexcept { return false; }
inline constexpr bool dense_i8_tc_agx_q8_bm64_dec_enabled() noexcept { return false; }
inline constexpr bool dense_i8_tc_agx_qwen4_dec_bm64_ext_enabled() noexcept { return false; }
inline constexpr void dense_i8_tc_agx_set_qwen4_dec_bm64_ext(int) noexcept {}
inline constexpr bool dense_i8_tc_agx_bm64_allow(int, int, int) noexcept { return false; }
inline constexpr bool dense_i8_tc_agx_try_bm64_mmvq(int, const void*, const void*, float*, int, int, int, void*) noexcept { return false; }
inline constexpr int native_mmvq_agx_small_rows_mode() noexcept { return 0; }
inline constexpr bool native_mmvq_agx_try_ampere_q80_2048(const void*, const void*, float*, int, int, int, void*) noexcept { return false; }
inline constexpr bool native_mmvq_agx_try_ampere_il_2048(int, const void*, const void*, float*, int, int, int, void*) noexcept { return false; }
inline constexpr bool native_mmvq_agx_try_ilq5k_nospill(int, const void*, const void*, float*, int, int, int, int, void*) noexcept { return false; }
inline constexpr int native_mmvq_agx_il_89_rows(int, int, int) noexcept { return 0; }
inline constexpr int native_mmvq_agx_il_89_pf(int, int, int) noexcept { return 0; }
inline constexpr bool native_mmvq_il_v2_agx_supported(int, int, int) noexcept { return false; }
inline constexpr bool native_mmvq_il_v2_agx_launch(int, const void*, const void*, const void*, float*, int, int, int, void*) noexcept { return false; }
inline constexpr int fused_gr_agx_hc_soa128_kind(const void*) noexcept { return 0; }
inline constexpr void fused_gr_agx_hc_soa128_register(const void*, int) noexcept {}
inline constexpr void fused_gr_agx_hc_soa128_unregister(const void*) noexcept {}
inline constexpr void fused_gr_agx_prewarm_device_props(int) noexcept {}
inline constexpr bool fused_gr_agx_try_q8_t(const strata::kernels::FusedGrArgs*, int, float*, float*, void*, int, int) noexcept { return false; }
inline constexpr bool fused_gr_agx_try_wide(const strata::kernels::FusedGrArgs*, int, float*, void*, unsigned long long*, int, bool*) noexcept { return false; }

#endif  // STRATA_AGX_EXT

}  // namespace strata::agx::moe_iq

// Public strata::kernels aliases requested by callers/tests under #ifdef STRATA_AGX_EXT.
namespace strata::kernels {
#ifdef STRATA_AGX_EXT
bool dense_i8_tc_q6k_bm64_dec_enabled();
bool dense_i8_tc_q8_bm64_dec_enabled();
bool dense_i8_tc_qwen4_dec_bm64_ext_enabled();
void dense_i8_tc_set_qwen4_dec_bm64_ext(int mode) noexcept;
int fused_gr_hc_soa128_kind(const void* q8_dev);
void fused_gr_prewarm_device_props(int dev);
bool native_mmvq_il_v2_supported(int ggml_type, int ncols, int n_out);
void native_mmvq_il_v2(int ggml_type, const void* weights, const void* x_q8_1, const void* x_il,
                       float* y, int n_in, int n_out, int ncols, void* stream);
#endif
}  // namespace strata::kernels
