// engine/tests/cuda/prefill_fuse_vec128_parity.cu
// Offline single-GPU parity, odd-tail canary, sanitizer, and cold-L2 ABBA micro-benchmark suite for:
//   1. STRATA_QSA_TP_SCORE1_4CTA=1: 4-CTA/SM tp_score1_4cta_kernel (16,448 B SMEM, LDG.128/LDSM/LDS.128/STG.128)
//   2. STRATA_GDN_TC_VEC128=1: 128-bit vectorized gdn_tc_prep_conv_vec128_kernel + gdn_tc_scan_8c_vec128_kernel
//   3. STRATA_PF_GR_FUSED_UPMIX=1: FP32 gr_write_norm_rs_tok_vec128_kernel, 32 KiB gr_upmix_cuda_f32_vec128_kernel,
//      gr_down_silu_cuda_kernel, and L2-resident strip-mined FP32 producer-consumer gr_write_norm_rs_fused_upmix.
#include "strata/core/geometry.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace strata::kernels {
bool qsa_tp_score1_direct_test(const float* pooled, const float* q_idx, const int32_t* steps, int64_t nq,
                               int64_t max_blocks, int64_t reach, float* scores, int* tiles,
                               bool pooled_fp16, bool pooled_fp8, bool use_4cta, void* stream);
}

namespace strata::prefill {
bool gr_write_norm_rs_vec128_direct_test(float* R, const float* bo, const void* Dm, const int32_t* slot,
                                         const float* moe_w, const float* shared, const float* sg,
                                         bool fuse_combine, bool dm16, bool fuse_inj,
                                         const float* inj, int64_t inj_ld, const float* w_norm_next,
                                         const uint16_t* w_inj_next, float eps, float* rs, uint16_t* xn16,
                                         float* inj_next_out, int64_t ldx, int64_t T, bool use_vec128, void* stream);

bool gr_upmix_f32_vec128_direct_test(const uint16_t* lo16, const uint16_t* w_up, const float* R, const float* rs,
                                     const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h,
                                     int64_t T, bool use_vec128, void* stream);

bool gr_down_silu_direct_test(const uint16_t* xn16, int64_t ldx, const uint16_t* wd, uint16_t* lo16,
                              int64_t T, void* stream);

bool gr_write_norm_rs_fused_upmix(
    float* R, const float* bo,
    const void* Dm, const int32_t* slot, const float* moe_w, const float* shared, const float* sg,
    bool fuse_combine, bool dm16,
    const float* inj, int64_t inj_ld,
    const float* w_norm_next, const uint16_t* w_inj_next,
    const uint16_t* w_down_next, const uint16_t* w_up_next,
    float eps, float* rs, uint16_t* xn16_scratch, int64_t ldx,
    uint16_t* lo16_scratch, float* inj_next_out,
    float* mixed, uint16_t* mixed16, uint16_t* mixed_h,
    int64_t T, void* stream, bool write_full_xn16 = false);

bool gdn_tc_vec128_direct_test(float* state, const float* h, const float* hist, const float* qkv,
                               const float* conv_w, const float* gate, const float* beta,
                               uint16_t* ti, float* te, float4* sc, uint16_t* kq, uint16_t* pi,
                               float* y, int64_t T, float l2eps, int np, int ntl, bool use_vec128, void* stream);
}

namespace {

constexpr int kN  = strata::core::kCompiledGeometry.n_embd;
constexpr int kHC = strata::core::kCompiledGeometry.hc;
constexpr int kD  = kN * kHC;
constexpr int kLR = strata::core::kCompiledGeometry.hc_lr;
constexpr int kKU = strata::core::kCompiledGeometry.n_expert_used;
constexpr int kS  = strata::core::kCompiledGeometry.ssm_state_size;
constexpr int kHK = strata::core::kCompiledGeometry.ssm_k_heads;
constexpr int kHV = strata::core::kCompiledGeometry.ssm_v_heads;
constexpr int kC  = strata::core::kCompiledGeometry.ssm_conv_channels;
constexpr int kGCH = 32;
constexpr int kGSB = 2048;
constexpr int kIdxDim = 128;
constexpr int kIdxHeads = 4;
constexpr int kStepCount = 10;   // qsa_select.cu kStepCount
constexpr int kStepNBid = 0;     // qsa_select.cu kStepNBid

constexpr uint32_t kCanaryU32 = 0xDEADC0DEu;
constexpr uint16_t kCanaryU16 = 0xBEEFu;
constexpr size_t kCanaryElems = 64;   // 256 B alignment-preserving guard band on both ends

#define CHECK_CUDA(expr)                                                                                       \
    do {                                                                                                       \
        cudaError_t _e = (expr);                                                                               \
        if (_e != cudaSuccess) {                                                                               \
            std::fprintf(stderr, "FAIL CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e));         \
            std::exit(1);                                                                                      \
        }                                                                                                      \
    } while (0)

template <typename T>
struct GuardedBuf {
    T* raw = nullptr;
    T* ptr = nullptr;
    size_t count = 0;
    size_t guard = 0;

    void alloc(size_t n, T canary_val) {
        free();
        count = n;
        // Keep base pointer 256-byte aligned for all vector loads/stores.
        guard = (256 / sizeof(T)) > kCanaryElems ? (256 / sizeof(T)) : kCanaryElems;
        CHECK_CUDA(cudaMalloc(&raw, (count + 2 * guard) * sizeof(T)));
        ptr = raw + guard;
        std::vector<T> fill(count + 2 * guard, canary_val);
        CHECK_CUDA(cudaMemcpy(raw, fill.data(), fill.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    void upload(const std::vector<T>& host, T canary_val) {
        alloc(host.size(), canary_val);
        if (!host.empty()) CHECK_CUDA(cudaMemcpy(ptr, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    void download_and_check(std::vector<T>& out, T canary_val, const char* label) const {
        std::vector<T> full(count + 2 * guard);
        CHECK_CUDA(cudaMemcpy(full.data(), raw, full.size() * sizeof(T), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < guard; ++i) {
            if (std::memcmp(&full[i], &canary_val, sizeof(T)) != 0) {
                std::fprintf(stderr, "FAIL CANARY UNDERFLOW [%s] at -%zu\n", label, guard - i);
                std::exit(1);
            }
            if (std::memcmp(&full[guard + count + i], &canary_val, sizeof(T)) != 0) {
                std::fprintf(stderr, "FAIL CANARY OVERFLOW [%s] at +%zu\n", label, i);
                std::exit(1);
            }
        }
        out.assign(full.begin() + (ptrdiff_t) guard, full.begin() + (ptrdiff_t) (guard + count));
    }
    void free() {
        if (raw) { cudaFree(raw); raw = nullptr; ptr = nullptr; count = 0; }
    }
    ~GuardedBuf() { free(); }
};

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t) ((u + 0x7fffu + lsb) >> 16);
}
static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static inline uint16_t f32_to_f16(float x) {
    const __half h = __float2half_rn(x);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}
static inline uint32_t f32_bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return u;
}

__global__ void flush_l2_kernel(uint4* buf, size_t n4, uint32_t seed) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) buf[i] = make_uint4(seed + (uint32_t) i, seed ^ 0x5555u, seed + 3u, seed ^ 0xaaaau);
}

// ============================================================================
// 1. tp_score1_4cta_kernel bit-exact parity (FP32, FP16, FP8 + odd tails)
// ============================================================================
void test_tp_score1(bool sanitizer_mode) {
    std::mt19937 rng(20261218u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::uniform_int_distribution<int> byte_dist(0, 127);

    struct Shape { int64_t nq; int64_t max_blocks; int64_t reach; };
    std::vector<Shape> shapes = {
        {1, 1, 1},
        {17, 33, 33},
        {31, 67, 65},
    };
    if (!sanitizer_mode) {
        shapes.push_back({128, 512, 512});
        shapes.push_back({65, 291, 289});
    }

    int total_cases = 0;
    for (int mode = 0; mode < 3; ++mode) {
        const bool fp16 = (mode == 1);
        const bool fp8  = (mode == 2);
        const char* mname = fp8 ? "FP8" : (fp16 ? "FP16" : "FP32");
        for (const auto& sh : shapes) {
            std::vector<float> h_q((size_t) sh.nq * kIdxHeads * kIdxDim);
            for (auto& v : h_q) v = dist(rng);

            // Pooled buffer: allocated as uint32_t words (always 16B aligned in GuardedBuf).
            const size_t pooled_bytes = (size_t) sh.max_blocks * kIdxDim * (fp8 ? 1u : (fp16 ? 2u : 4u));
            const size_t pooled_u32 = (pooled_bytes + 3u) / 4u;
            std::vector<uint32_t> h_pooled(pooled_u32, 0u);
            if (fp8) {
                uint8_t* pb = reinterpret_cast<uint8_t*>(h_pooled.data());
                for (size_t i = 0; i < (size_t) sh.max_blocks * kIdxDim; ++i) {
                    // Valid finite e4m3 values (avoid NaN 0x7f / 0xff).
                    int mag = byte_dist(rng);
                    if (mag == 127) mag = 126;
                    pb[i] = (uint8_t) (mag | ((rng() & 1u) << 7));
                }
            } else if (fp16) {
                uint16_t* ph = reinterpret_cast<uint16_t*>(h_pooled.data());
                for (size_t i = 0; i < (size_t) sh.max_blocks * kIdxDim; ++i) ph[i] = f32_to_f16(dist(rng));
            } else {
                float* pf = reinterpret_cast<float*>(h_pooled.data());
                for (size_t i = 0; i < (size_t) sh.max_blocks * kIdxDim; ++i) pf[i] = dist(rng);
            }

            std::vector<int32_t> h_steps((size_t) sh.nq * kStepCount, 0);
            for (int64_t qi = 0; qi < sh.nq; ++qi) {
                // Vary per-query n_bid to stress odd bounds inside a single 16-query tile.
                int64_t nb = (qi % 3 == 0) ? sh.reach : std::max<int64_t>(1, sh.reach - (qi % 17));
                h_steps[(size_t) qi * kStepCount + kStepNBid] = (int32_t) nb;
            }

            GuardedBuf<uint32_t> d_pooled;
            GuardedBuf<float> d_q, d_ref, d_got;
            GuardedBuf<int32_t> d_steps, d_tiles_ref, d_tiles_got;
            float fcanary;
            std::memcpy(&fcanary, &kCanaryU32, 4);

            d_pooled.upload(h_pooled, kCanaryU32);
            d_q.upload(h_q, fcanary);
            d_steps.upload(h_steps, (int32_t) kCanaryU32);

            const size_t score_n = (size_t) sh.nq * (size_t) sh.max_blocks;
            const size_t qtiles = (size_t) ((sh.nq + 15) / 16);
            std::vector<float> init_scores(score_n, -777.0f);
            std::vector<int32_t> init_tiles(qtiles, 99);
            d_ref.upload(init_scores, fcanary);
            d_got.upload(init_scores, fcanary);
            d_tiles_ref.upload(init_tiles, (int32_t) kCanaryU32);
            d_tiles_got.upload(init_tiles, (int32_t) kCanaryU32);

            if (!strata::kernels::qsa_tp_score1_direct_test(
                    reinterpret_cast<const float*>(d_pooled.ptr), d_q.ptr, d_steps.ptr,
                    sh.nq, sh.max_blocks, sh.reach, d_ref.ptr, d_tiles_ref.ptr, fp16, fp8, false, nullptr)) {
                std::fprintf(stderr, "FAIL tp_score1 ref launch (%s)\n", mname);
                std::exit(1);
            }
            if (!strata::kernels::qsa_tp_score1_direct_test(
                    reinterpret_cast<const float*>(d_pooled.ptr), d_q.ptr, d_steps.ptr,
                    sh.nq, sh.max_blocks, sh.reach, d_got.ptr, d_tiles_got.ptr, fp16, fp8, true, nullptr)) {
                std::fprintf(stderr, "FAIL tp_score1 4cta launch (%s)\n", mname);
                std::exit(1);
            }
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<float> h_ref, h_got;
            std::vector<int32_t> h_tref, h_tgot;
            d_ref.download_and_check(h_ref, fcanary, "tp_score1_ref");
            d_got.download_and_check(h_got, fcanary, "tp_score1_4cta");
            d_tiles_ref.download_and_check(h_tref, (int32_t) kCanaryU32, "tp_tiles_ref");
            d_tiles_got.download_and_check(h_tgot, (int32_t) kCanaryU32, "tp_tiles_got");

            size_t bit_diffs = 0;
            double max_abs = 0.0;
            for (size_t i = 0; i < score_n; ++i) {
                if (f32_bits(h_ref[i]) != f32_bits(h_got[i])) {
                    ++bit_diffs;
                    max_abs = std::max(max_abs, std::fabs((double) h_ref[i] - (double) h_got[i]));
                }
            }
            if (bit_diffs != 0 || h_tref != h_tgot) {
                std::fprintf(stderr, "FAIL tp_score1_4cta %s nq=%lld mb=%lld reach=%lld: bit_diffs=%zu max_abs=%.3e\n",
                             mname, (long long) sh.nq, (long long) sh.max_blocks, (long long) sh.reach, bit_diffs, max_abs);
                std::exit(1);
            }
            ++total_cases;
        }
    }
    std::printf("PASS [1/4] tp_score1_4cta_kernel: %d/%d cases (FP32/FP16/FP8 + odd tails) 0 bit diffs, 0 canary faults\n",
                total_cases, total_cases);
}

// ============================================================================
// 2. gdn_tc_prep_conv_vec128 + gdn_tc_scan_8c_vec128 bit-exact parity
// ============================================================================
void test_gdn_tc_vec128(bool sanitizer_mode) {
    std::mt19937 rng(20261219u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> gdist(-0.3f, -0.01f);
    std::uniform_real_distribution<float> bdist(0.05f, 0.95f);

    std::vector<int64_t> ts = sanitizer_mode ? std::vector<int64_t>{1, 33, 65}
                                             : std::vector<int64_t>{1, 7, 31, 32, 33, 65, 129, 256};
    struct Mode { int ntl; int np; };
    std::vector<Mode> modes = {{4, 3}, {4, 2}, {4, 1}, {8, 1}};
    if (sanitizer_mode) modes = {{4, 3}, {8, 1}};

    float fcanary;
    std::memcpy(&fcanary, &kCanaryU32, 4);
    int total_cases = 0;

    for (const auto& md : modes) {
        for (int64_t T : ts) {
            const int nch_max = (int) ((std::min<int64_t>(kGSB, T) + kGCH - 1) / kGCH);
            const size_t state_n = (size_t) kS * kHV * kS;
            const size_t h_n = (size_t) T * kC;
            const size_t hist_n = (size_t) kC * 3;
            const size_t cw_n = (size_t) kC * 4;
            const size_t gb_n = (size_t) T * kHV;
            const size_t y_n = (size_t) T * kHV * kS;
            const size_t ti_n = (size_t) nch_max * kHV * 2 * kGCH * kGCH;
            const size_t te_n = (size_t) nch_max * kHV;
            const size_t sc_n = (size_t) nch_max * kHV * kGCH;
            const size_t kq_n = (size_t) nch_max * kHK * 4 * kGCH * kS;

            std::vector<float> h_state(state_n), h_h(h_n), h_hist(hist_n), h_qkv(h_n), h_cw(cw_n), h_gate(gb_n), h_beta(gb_n);
            for (auto& v : h_state) v = dist(rng) * 0.25f;
            for (auto& v : h_h) v = dist(rng);
            for (auto& v : h_hist) v = dist(rng);
            for (auto& v : h_qkv) v = dist(rng);
            for (auto& v : h_cw) v = dist(rng) * 0.5f;
            for (auto& v : h_gate) v = gdist(rng);
            for (auto& v : h_beta) v = bdist(rng);

            GuardedBuf<float> d_st_ref, d_st_got, d_h, d_hist, d_qkv, d_cw, d_gate, d_beta, d_y_ref, d_y_got;
            GuardedBuf<uint16_t> d_ti_ref, d_ti_got, d_pi_ref, d_pi_got, d_kq_ref, d_kq_got;
            GuardedBuf<float> d_te_ref, d_te_got;
            GuardedBuf<float4> d_sc_ref, d_sc_got;
            float4 f4canary = make_float4(fcanary, fcanary, fcanary, fcanary);

            d_st_ref.upload(h_state, fcanary);
            d_st_got.upload(h_state, fcanary);
            d_h.upload(h_h, fcanary);
            d_hist.upload(h_hist, fcanary);
            d_qkv.upload(h_qkv, fcanary);
            d_cw.upload(h_cw, fcanary);
            d_gate.upload(h_gate, fcanary);
            d_beta.upload(h_beta, fcanary);
            d_y_ref.alloc(y_n, fcanary);
            d_y_got.alloc(y_n, fcanary);
            d_ti_ref.alloc(ti_n, kCanaryU16);
            d_ti_got.alloc(ti_n, kCanaryU16);
            d_pi_ref.alloc(ti_n, kCanaryU16);
            d_pi_got.alloc(ti_n, kCanaryU16);
            d_kq_ref.alloc(kq_n, kCanaryU16);
            d_kq_got.alloc(kq_n, kCanaryU16);
            d_te_ref.alloc(te_n, fcanary);
            d_te_got.alloc(te_n, fcanary);
            d_sc_ref.alloc(sc_n, f4canary);
            d_sc_got.alloc(sc_n, f4canary);

            if (!strata::prefill::gdn_tc_vec128_direct_test(
                    d_st_ref.ptr, d_h.ptr, d_hist.ptr, d_qkv.ptr, d_cw.ptr, d_gate.ptr, d_beta.ptr,
                    d_ti_ref.ptr, d_te_ref.ptr, d_sc_ref.ptr, d_kq_ref.ptr, d_pi_ref.ptr, d_y_ref.ptr,
                    T, 1e-6f, md.np, md.ntl, false, nullptr)) {
                std::fprintf(stderr, "FAIL gdn_tc ref launch ntl=%d np=%d T=%lld\n", md.ntl, md.np, (long long) T);
                std::exit(1);
            }
            if (!strata::prefill::gdn_tc_vec128_direct_test(
                    d_st_got.ptr, d_h.ptr, d_hist.ptr, d_qkv.ptr, d_cw.ptr, d_gate.ptr, d_beta.ptr,
                    d_ti_got.ptr, d_te_got.ptr, d_sc_got.ptr, d_kq_got.ptr, d_pi_got.ptr, d_y_got.ptr,
                    T, 1e-6f, md.np, md.ntl, true, nullptr)) {
                std::fprintf(stderr, "FAIL gdn_tc vec128 launch ntl=%d np=%d T=%lld\n", md.ntl, md.np, (long long) T);
                std::exit(1);
            }
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<float> y_ref, y_got, st_ref, st_got, te_ref, te_got;
            std::vector<uint16_t> ti_ref, ti_got, pi_ref, pi_got, kq_ref, kq_got;
            d_y_ref.download_and_check(y_ref, fcanary, "gdn_y_ref");
            d_y_got.download_and_check(y_got, fcanary, "gdn_y_got");
            d_st_ref.download_and_check(st_ref, fcanary, "gdn_st_ref");
            d_st_got.download_and_check(st_got, fcanary, "gdn_st_got");
            d_ti_ref.download_and_check(ti_ref, kCanaryU16, "gdn_ti_ref");
            d_ti_got.download_and_check(ti_got, kCanaryU16, "gdn_ti_got");
            d_pi_ref.download_and_check(pi_ref, kCanaryU16, "gdn_pi_ref");
            d_pi_got.download_and_check(pi_got, kCanaryU16, "gdn_pi_got");
            d_kq_ref.download_and_check(kq_ref, kCanaryU16, "gdn_kq_ref");
            d_kq_got.download_and_check(kq_got, kCanaryU16, "gdn_kq_got");
            d_te_ref.download_and_check(te_ref, fcanary, "gdn_te_ref");
            d_te_got.download_and_check(te_got, fcanary, "gdn_te_got");

            auto count_f32_diffs = [](const std::vector<float>& a, const std::vector<float>& b) {
                size_t d = 0;
                for (size_t i = 0; i < a.size(); ++i) if (f32_bits(a[i]) != f32_bits(b[i])) ++d;
                return d;
            };
            const size_t yd = count_f32_diffs(y_ref, y_got);
            const size_t sd = count_f32_diffs(st_ref, st_got);
            const size_t td = count_f32_diffs(te_ref, te_got);
            if (yd != 0 || sd != 0 || td != 0 || ti_ref != ti_got || pi_ref != pi_got || kq_ref != kq_got) {
                std::fprintf(stderr, "FAIL gdn_tc_vec128 ntl=%d np=%d T=%lld: y_diff=%zu st_diff=%zu te_diff=%zu ti_eq=%d pi_eq=%d kq_eq=%d\n",
                             md.ntl, md.np, (long long) T, yd, sd, td, (int)(ti_ref == ti_got), (int)(pi_ref == pi_got), (int)(kq_ref == kq_got));
                std::exit(1);
            }
            ++total_cases;
        }
    }
    std::printf("PASS [2/4] gdn_tc_prep_conv_vec128 + gdn_tc_scan_8c_vec128: %d/%d cases 0 bit diffs, 0 canary faults\n",
                total_cases, total_cases);
}

// ============================================================================
// 3. gr_write_norm_rs_tok_vec128 + gr_upmix_cuda_f32_vec128 + gr_down_silu
// ============================================================================
void test_gr_vec128_components(bool sanitizer_mode) {
    std::mt19937 rng(20261220u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    float fcanary;
    std::memcpy(&fcanary, &kCanaryU32, 4);

    // 3a. gr_write_norm_rs_tok_vec128 across all 6 (fuse_combine x dm16 x fuse_inj) combos + padded ldx
    std::vector<int64_t> ts = sanitizer_mode ? std::vector<int64_t>{1, 17, 65}
                                             : std::vector<int64_t>{1, 17, 64, 129, 257};
    int w_cases = 0;
    for (int64_t T : ts) {
        for (int64_t ldx : std::vector<int64_t>{kD, kD + 64}) {
            const int64_t dm_rows = T * kKU;
            std::vector<float> h_R((size_t) T * kD), h_bo((size_t) T * kN), h_sh((size_t) T * kN);
            std::vector<float> h_sg((size_t) T), h_inj((size_t) T * kHC), h_wn((size_t) kD);
            std::vector<float> h_mw((size_t) T * kKU), h_Dm((size_t) dm_rows * kN);
            std::vector<uint16_t> h_Dm16((size_t) dm_rows * kN), h_wi((size_t) kHC * kD);
            std::vector<int32_t> h_slot((size_t) T * kKU);
            for (auto& v : h_R) v = dist(rng) * 2.0f;
            for (auto& v : h_bo) v = dist(rng);
            for (auto& v : h_sh) v = dist(rng);
            for (auto& v : h_sg) v = dist(rng);
            for (auto& v : h_inj) v = dist(rng);
            for (auto& v : h_wn) v = 0.5f + std::fabs(dist(rng));
            for (auto& v : h_mw) v = 0.1f + 0.2f * std::fabs(dist(rng));
            for (size_t i = 0; i < h_Dm.size(); ++i) { h_Dm[i] = dist(rng); h_Dm16[i] = f32_to_f16(h_Dm[i]); }
            for (auto& v : h_wi) v = f32_to_bf16(dist(rng) * 0.1f);
            for (int64_t i = 0; i < T * kKU; ++i) h_slot[(size_t) i] = (int32_t) ((i * 7 + 3) % dm_rows);

            GuardedBuf<float> d_bo, d_sh, d_sg, d_inj, d_wn, d_mw, d_Dm;
            GuardedBuf<uint16_t> d_Dm16, d_wi;
            GuardedBuf<int32_t> d_slot;
            d_bo.upload(h_bo, fcanary); d_sh.upload(h_sh, fcanary); d_sg.upload(h_sg, fcanary);
            d_inj.upload(h_inj, fcanary); d_wn.upload(h_wn, fcanary); d_mw.upload(h_mw, fcanary);
            d_Dm.upload(h_Dm, fcanary); d_Dm16.upload(h_Dm16, kCanaryU16); d_wi.upload(h_wi, kCanaryU16);
            d_slot.upload(h_slot, (int32_t) kCanaryU32);

            struct Combo { bool fc; bool dm16; bool fi; };
            std::vector<Combo> combos = {
                {false, false, false}, {false, false, true},
                {true, false, false},  {true, false, true},
                {true, true, false},   {true, true, true},
            };
            for (const auto& cb : combos) {
                GuardedBuf<float> d_R_ref, d_R_got, d_rs_ref, d_rs_got, d_io_ref, d_io_got;
                GuardedBuf<uint16_t> d_xn_ref, d_xn_got;
                d_R_ref.upload(h_R, fcanary); d_R_got.upload(h_R, fcanary);
                d_rs_ref.alloc((size_t) T * kHC, fcanary); d_rs_got.alloc((size_t) T * kHC, fcanary);
                d_xn_ref.alloc((size_t) T * (size_t) ldx, kCanaryU16); d_xn_got.alloc((size_t) T * (size_t) ldx, kCanaryU16);
                d_io_ref.alloc((size_t) T * kHC, fcanary); d_io_got.alloc((size_t) T * kHC, fcanary);

                const void* dm_p = cb.dm16 ? (const void*) d_Dm16.ptr : (const void*) d_Dm.ptr;
                if (!strata::prefill::gr_write_norm_rs_vec128_direct_test(
                        d_R_ref.ptr, d_bo.ptr, dm_p, d_slot.ptr, d_mw.ptr, d_sh.ptr, d_sg.ptr,
                        cb.fc, cb.dm16, cb.fi, d_inj.ptr, kHC, d_wn.ptr, d_wi.ptr, 1e-6f,
                        d_rs_ref.ptr, d_xn_ref.ptr, d_io_ref.ptr, ldx, T, false, nullptr) ||
                    !strata::prefill::gr_write_norm_rs_vec128_direct_test(
                        d_R_got.ptr, d_bo.ptr, dm_p, d_slot.ptr, d_mw.ptr, d_sh.ptr, d_sg.ptr,
                        cb.fc, cb.dm16, cb.fi, d_inj.ptr, kHC, d_wn.ptr, d_wi.ptr, 1e-6f,
                        d_rs_got.ptr, d_xn_got.ptr, d_io_got.ptr, ldx, T, true, nullptr)) {
                    std::fprintf(stderr, "FAIL gr_write_norm_rs_vec128 launch\n");
                    std::exit(1);
                }
                CHECK_CUDA(cudaDeviceSynchronize());

                std::vector<float> Rr, Rg, rsr, rsg, ior, iog;
                std::vector<uint16_t> xnr, xng;
                d_R_ref.download_and_check(Rr, fcanary, "grw_R_ref");
                d_R_got.download_and_check(Rg, fcanary, "grw_R_got");
                d_rs_ref.download_and_check(rsr, fcanary, "grw_rs_ref");
                d_rs_got.download_and_check(rsg, fcanary, "grw_rs_got");
                d_xn_ref.download_and_check(xnr, kCanaryU16, "grw_xn_ref");
                d_xn_got.download_and_check(xng, kCanaryU16, "grw_xn_got");
                d_io_ref.download_and_check(ior, fcanary, "grw_io_ref");
                d_io_got.download_and_check(iog, fcanary, "grw_io_got");

                size_t R_diff = 0, rs_diff = 0, xn_diff = 0;
                for (size_t i = 0; i < Rr.size(); ++i) if (f32_bits(Rr[i]) != f32_bits(Rg[i])) ++R_diff;
                for (size_t i = 0; i < rsr.size(); ++i) if (f32_bits(rsr[i]) != f32_bits(rsg[i])) ++rs_diff;
                for (int64_t t = 0; t < T; ++t)
                    for (int d = 0; d < kD; ++d)
                        if (xnr[(size_t) t * (size_t) ldx + d] != xng[(size_t) t * (size_t) ldx + d]) ++xn_diff;

                double io_max = 0.0;
                if (cb.fi) {
                    for (size_t i = 0; i < ior.size(); ++i)
                        io_max = std::max(io_max, std::fabs((double) ior[i] - (double) iog[i]));
                }
                if (R_diff != 0 || rs_diff != 0 || xn_diff != 0 || io_max > 1e-4) {
                    std::fprintf(stderr, "FAIL gr_write_norm_rs_vec128 T=%lld ldx=%lld fc=%d dm16=%d fi=%d: R=%zu rs=%zu xn=%zu io=%.3e\n",
                                 (long long) T, (long long) ldx, (int) cb.fc, (int) cb.dm16, (int) cb.fi, R_diff, rs_diff, xn_diff, io_max);
                    std::exit(1);
                }
                ++w_cases;
            }
        }
    }

    // 3b. gr_upmix_cuda_f32_vec128 bit-exact vs gr_upmix_cuda_kernel<false>
    int u_cases = 0;
    for (int64_t T : ts) {
        std::vector<uint16_t> h_lo((size_t) T * kLR), h_wu((size_t) kD * kLR);
        std::vector<float> h_R((size_t) T * kD), h_rs((size_t) T * kHC), h_wn((size_t) kD);
        for (auto& v : h_lo) v = f32_to_bf16(dist(rng) * 0.25f);
        for (auto& v : h_wu) v = f32_to_bf16(dist(rng) * 0.25f);
        for (auto& v : h_R) v = dist(rng) * 2.0f;
        for (auto& v : h_rs) v = 0.25f + 0.5f * std::fabs(dist(rng));
        for (auto& v : h_wn) v = 0.5f + std::fabs(dist(rng));

        GuardedBuf<uint16_t> d_lo, d_wu;
        GuardedBuf<float> d_R, d_rs, d_wn;
        d_lo.upload(h_lo, kCanaryU16); d_wu.upload(h_wu, kCanaryU16);
        d_R.upload(h_R, fcanary); d_rs.upload(h_rs, fcanary); d_wn.upload(h_wn, fcanary);

        for (bool write_mixed : {true, false}) {
            GuardedBuf<float> d_mr, d_mg;
            GuardedBuf<uint16_t> d_m16r, d_m16g, d_mhr, d_mhg;
            if (write_mixed) { d_mr.alloc((size_t) T * kN, fcanary); d_mg.alloc((size_t) T * kN, fcanary); }
            d_m16r.alloc((size_t) T * kN, kCanaryU16); d_m16g.alloc((size_t) T * kN, kCanaryU16);
            d_mhr.alloc((size_t) T * kN, kCanaryU16);  d_mhg.alloc((size_t) T * kN, kCanaryU16);

            if (!strata::prefill::gr_upmix_f32_vec128_direct_test(
                    d_lo.ptr, d_wu.ptr, d_R.ptr, d_rs.ptr, d_wn.ptr,
                    write_mixed ? d_mr.ptr : nullptr, d_m16r.ptr, d_mhr.ptr, T, false, nullptr) ||
                !strata::prefill::gr_upmix_f32_vec128_direct_test(
                    d_lo.ptr, d_wu.ptr, d_R.ptr, d_rs.ptr, d_wn.ptr,
                    write_mixed ? d_mg.ptr : nullptr, d_m16g.ptr, d_mhg.ptr, T, true, nullptr)) {
                std::fprintf(stderr, "FAIL gr_upmix_f32_vec128 launch\n");
                std::exit(1);
            }
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<uint16_t> m16r, m16g, mhr, mhg;
            d_m16r.download_and_check(m16r, kCanaryU16, "up_m16_ref");
            d_m16g.download_and_check(m16g, kCanaryU16, "up_m16_got");
            d_mhr.download_and_check(mhr, kCanaryU16, "up_mh_ref");
            d_mhg.download_and_check(mhg, kCanaryU16, "up_mh_got");

            size_t mf_diff = 0;
            if (write_mixed) {
                std::vector<float> mr, mg;
                d_mr.download_and_check(mr, fcanary, "up_m_ref");
                d_mg.download_and_check(mg, fcanary, "up_m_got");
                for (size_t i = 0; i < mr.size(); ++i) if (f32_bits(mr[i]) != f32_bits(mg[i])) ++mf_diff;
            }
            if (mf_diff != 0 || m16r != m16g || mhr != mhg) {
                std::fprintf(stderr, "FAIL gr_upmix_f32_vec128 T=%lld wm=%d: mf=%zu m16_eq=%d mh_eq=%d\n",
                             (long long) T, (int) write_mixed, mf_diff, (int)(m16r == m16g), (int)(mhr == mhg));
                std::exit(1);
            }
            ++u_cases;
        }
    }

    // 3c. gr_down_silu_cuda_kernel vs exact CPU FP32 dot + SiLU(x/4)
    {
        const int64_t T = 17;
        const int64_t ldx = kD + 64;
        std::vector<uint16_t> h_xn((size_t) T * (size_t) ldx, 0u), h_wd((size_t) kLR * kD);
        for (int64_t t = 0; t < T; ++t)
            for (int k = 0; k < kD; ++k) h_xn[(size_t) t * (size_t) ldx + k] = f32_to_bf16(dist(rng) * 0.1f);
        for (auto& v : h_wd) v = f32_to_bf16(dist(rng) * 0.1f);

        GuardedBuf<uint16_t> d_xn, d_wd, d_lo;
        d_xn.upload(h_xn, kCanaryU16);
        d_wd.upload(h_wd, kCanaryU16);
        d_lo.alloc((size_t) T * kLR, kCanaryU16);
        if (!strata::prefill::gr_down_silu_direct_test(d_xn.ptr, ldx, d_wd.ptr, d_lo.ptr, T, nullptr)) {
            std::fprintf(stderr, "FAIL gr_down_silu launch\n");
            std::exit(1);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<uint16_t> h_lo;
        d_lo.download_and_check(h_lo, kCanaryU16, "gr_down_silu");

        double max_rel = 0.0, max_abs = 0.0;
        for (int64_t t = 0; t < T; ++t) {
            for (int n = 0; n < kLR; ++n) {
                double acc = 0.0;
                for (int k = 0; k < kD; ++k) {
                    acc += (double) bf16_to_f32(h_xn[(size_t) t * (size_t) ldx + k]) *
                           (double) bf16_to_f32(h_wd[(size_t) n * kD + k]);
                }
                const float x = (float) acc / (float) kHC;
                const float ref_v = bf16_to_f32(f32_to_bf16(x / (1.0f + std::exp(-x))));
                const float got_v = bf16_to_f32(h_lo[(size_t) t * kLR + n]);
                const double ad = std::fabs((double) ref_v - (double) got_v);
                max_abs = std::max(max_abs, ad);
                if (std::fabs(ref_v) > 1e-2f) max_rel = std::max(max_rel, ad / std::fabs((double) ref_v));
            }
        }
        if (max_rel > 1e-2 || max_abs > 2e-2) {
            std::fprintf(stderr, "FAIL gr_down_silu CPU ref: max_abs=%.3e max_rel=%.3e\n", max_abs, max_rel);
            std::exit(1);
        }
    }

    std::printf("PASS [3/4] gr_write_norm_rs_vec128 (%d/60) + gr_upmix_f32_vec128 (%d) + gr_down_silu: 0 bit diffs, 0 canary faults\n",
                w_cases, u_cases);
}

// ============================================================================
// 4. Full L2-strip-mined FP32 producer-consumer gr_write_norm_rs_fused_upmix
// ============================================================================
void test_gr_fused_upmix_pipeline(bool sanitizer_mode) {
    std::mt19937 rng(20261221u);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    float fcanary;
    std::memcpy(&fcanary, &kCanaryU32, 4);

    std::vector<int64_t> ts = sanitizer_mode ? std::vector<int64_t>{17, 257}
                                             : std::vector<int64_t>{1, 17, 256, 257, 513};
    int cases = 0;
    for (int64_t T : ts) {
        const int64_t ldx = kD + 64;
        const int64_t dm_rows = T * kKU;
        std::vector<float> h_R((size_t) T * kD), h_bo((size_t) T * kN), h_sh((size_t) T * kN);
        std::vector<float> h_sg((size_t) T), h_inj((size_t) T * kHC), h_wn((size_t) kD);
        std::vector<float> h_mw((size_t) T * kKU), h_Dm((size_t) dm_rows * kN);
        std::vector<uint16_t> h_wi((size_t) kHC * kD), h_wd((size_t) kLR * kD), h_wu((size_t) kD * kLR);
        std::vector<int32_t> h_slot((size_t) T * kKU);
        for (auto& v : h_R) v = dist(rng) * 3.0f;
        for (auto& v : h_bo) v = dist(rng);
        for (auto& v : h_sh) v = dist(rng);
        for (auto& v : h_sg) v = dist(rng);
        for (auto& v : h_inj) v = dist(rng);
        for (auto& v : h_wn) v = 0.5f + std::fabs(dist(rng));
        for (auto& v : h_mw) v = 0.1f + 0.2f * std::fabs(dist(rng));
        for (auto& v : h_Dm) v = dist(rng);
        for (auto& v : h_wi) v = f32_to_bf16(dist(rng) * 0.1f);
        for (auto& v : h_wd) v = f32_to_bf16(dist(rng) * 0.1f);
        for (auto& v : h_wu) v = f32_to_bf16(dist(rng) * 0.1f);
        for (int64_t i = 0; i < T * kKU; ++i) h_slot[(size_t) i] = (int32_t) ((i * 11 + 5) % dm_rows);

        GuardedBuf<float> d_bo, d_sh, d_sg, d_inj, d_wn, d_mw, d_Dm;
        GuardedBuf<uint16_t> d_wi, d_wd, d_wu;
        GuardedBuf<int32_t> d_slot;
        d_bo.upload(h_bo, fcanary); d_sh.upload(h_sh, fcanary); d_sg.upload(h_sg, fcanary);
        d_inj.upload(h_inj, fcanary); d_wn.upload(h_wn, fcanary); d_mw.upload(h_mw, fcanary);
        d_Dm.upload(h_Dm, fcanary); d_wi.upload(h_wi, kCanaryU16);
        d_wd.upload(h_wd, kCanaryU16); d_wu.upload(h_wu, kCanaryU16);
        d_slot.upload(h_slot, (int32_t) kCanaryU32);

        for (bool fuse_combine : {false, true}) {
            GuardedBuf<float> d_R_ref, d_R_got, d_rs_ref, d_rs_got, d_io_ref, d_io_got, d_m_ref, d_m_got;
            GuardedBuf<uint16_t> d_xn_ref, d_xn_scr, d_lo_ref, d_lo_scr, d_m16_ref, d_m16_got, d_mh_ref, d_mh_got;

            d_R_ref.upload(h_R, fcanary); d_R_got.upload(h_R, fcanary);
            d_rs_ref.alloc((size_t) T * kHC, fcanary); d_rs_got.alloc((size_t) T * kHC, fcanary);
            d_io_ref.alloc((size_t) T * kHC, fcanary); d_io_got.alloc((size_t) T * kHC, fcanary);
            d_m_ref.alloc((size_t) T * kN, fcanary);   d_m_got.alloc((size_t) T * kN, fcanary);
            d_xn_ref.alloc((size_t) T * (size_t) ldx, kCanaryU16);
            d_xn_scr.alloc((size_t) 512 * (size_t) ldx, kCanaryU16);   // 8 MiB L2-hot strip buffer!
            d_lo_ref.alloc((size_t) T * kLR, kCanaryU16);
            d_lo_scr.alloc((size_t) 512 * kLR, kCanaryU16);            // 256 KiB L2-hot strip buffer!
            d_m16_ref.alloc((size_t) T * kN, kCanaryU16); d_m16_got.alloc((size_t) T * kN, kCanaryU16);
            d_mh_ref.alloc((size_t) T * kN, kCanaryU16);  d_mh_got.alloc((size_t) T * kN, kCanaryU16);

            // Unfused full-T baseline: write_norm_rs_tok -> gr_down_silu -> gr_upmix_cuda<false>
            if (!strata::prefill::gr_write_norm_rs_vec128_direct_test(
                    d_R_ref.ptr, d_bo.ptr, d_Dm.ptr, d_slot.ptr, d_mw.ptr, d_sh.ptr, d_sg.ptr,
                    fuse_combine, false, true, d_inj.ptr, kHC, d_wn.ptr, d_wi.ptr, 1e-6f,
                    d_rs_ref.ptr, d_xn_ref.ptr, d_io_ref.ptr, ldx, T, false, nullptr) ||
                !strata::prefill::gr_down_silu_direct_test(d_xn_ref.ptr, ldx, d_wd.ptr, d_lo_ref.ptr, T, nullptr) ||
                !strata::prefill::gr_upmix_f32_vec128_direct_test(
                    d_lo_ref.ptr, d_wu.ptr, d_R_ref.ptr, d_rs_ref.ptr, d_wn.ptr,
                    d_m_ref.ptr, d_m16_ref.ptr, d_mh_ref.ptr, T, false, nullptr)) {
                std::fprintf(stderr, "FAIL unfused HC transition ref\n");
                std::exit(1);
            }

            // Fused L2-resident strip-mined FP32 producer-consumer pipeline
            if (!strata::prefill::gr_write_norm_rs_fused_upmix(
                    d_R_got.ptr, d_bo.ptr, d_Dm.ptr, d_slot.ptr, d_mw.ptr, d_sh.ptr, d_sg.ptr,
                    fuse_combine, false, d_inj.ptr, kHC, d_wn.ptr, d_wi.ptr, d_wd.ptr, d_wu.ptr,
                    1e-6f, d_rs_got.ptr, d_xn_scr.ptr, ldx, d_lo_scr.ptr, d_io_got.ptr,
                    d_m_got.ptr, d_m16_got.ptr, d_mh_got.ptr, T, nullptr, false)) {
                std::fprintf(stderr, "FAIL gr_write_norm_rs_fused_upmix\n");
                std::exit(1);
            }
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<float> Rr, Rg, rsr, rsg, mr, mg, ior, iog;
            std::vector<uint16_t> m16r, m16g, mhr, mhg, xns, los;
            d_R_ref.download_and_check(Rr, fcanary, "fused_R_ref");
            d_R_got.download_and_check(Rg, fcanary, "fused_R_got");
            d_rs_ref.download_and_check(rsr, fcanary, "fused_rs_ref");
            d_rs_got.download_and_check(rsg, fcanary, "fused_rs_got");
            d_m_ref.download_and_check(mr, fcanary, "fused_m_ref");
            d_m_got.download_and_check(mg, fcanary, "fused_m_got");
            d_io_ref.download_and_check(ior, fcanary, "fused_io_ref");
            d_io_got.download_and_check(iog, fcanary, "fused_io_got");
            d_m16_ref.download_and_check(m16r, kCanaryU16, "fused_m16_ref");
            d_m16_got.download_and_check(m16g, kCanaryU16, "fused_m16_got");
            d_mh_ref.download_and_check(mhr, kCanaryU16, "fused_mh_ref");
            d_mh_got.download_and_check(mhg, kCanaryU16, "fused_mh_got");
            d_xn_scr.download_and_check(xns, kCanaryU16, "fused_xn_scr");
            d_lo_scr.download_and_check(los, kCanaryU16, "fused_lo_scr");

            size_t Rd = 0, rsd = 0, md = 0;
            for (size_t i = 0; i < Rr.size(); ++i) if (f32_bits(Rr[i]) != f32_bits(Rg[i])) ++Rd;
            for (size_t i = 0; i < rsr.size(); ++i) if (f32_bits(rsr[i]) != f32_bits(rsg[i])) ++rsd;
            for (size_t i = 0; i < mr.size(); ++i) if (f32_bits(mr[i]) != f32_bits(mg[i])) ++md;
            double io_max = 0.0;
            for (size_t i = 0; i < ior.size(); ++i)
                io_max = std::max(io_max, std::fabs((double) ior[i] - (double) iog[i]));

            if (Rd != 0 || rsd != 0 || md != 0 || m16r != m16g || mhr != mhg || io_max > 1e-4) {
                std::fprintf(stderr, "FAIL fused_upmix T=%lld fc=%d: R=%zu rs=%zu m=%zu m16=%d mh=%d io=%.3e\n",
                             (long long) T, (int) fuse_combine, Rd, rsd, md, (int)(m16r == m16g), (int)(mhr == mhg), io_max);
                std::exit(1);
            }
            ++cases;
        }
    }
    std::printf("PASS [4/4] gr_write_norm_rs_fused_upmix (L2 strip-mined FP32): %d/%d cases 0 bit diffs in R/rs/mixed/m16/mh, 0 canary faults\n",
                cases, cases);
}

// ============================================================================
// Cold-L2 ABBA micro-benchmark on single GPU (CUDA2)
// ============================================================================
void run_abba_bench() {
    std::printf("\n=== Cold-L2 ABBA Micro-Benchmark (128 MiB L2 flush between arms) ===\n");
    const size_t flush_n4 = (128ull << 20) / sizeof(uint4);
    uint4* d_flush = nullptr;
    CHECK_CUDA(cudaMalloc(&d_flush, flush_n4 * sizeof(uint4)));

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    auto time_abba = [&](const char* name, auto fn_a, auto fn_b, int reps) {
        // Warmup
        for (int i = 0; i < 3; ++i) { fn_a(); fn_b(); }
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> ta, tb;
        uint32_t seed = 1;
        for (int r = 0; r < reps; ++r) {
            const int order[4] = {0, 1, 1, 0};   // A B B A
            for (int k = 0; k < 4; ++k) {
                flush_l2_kernel<<<(unsigned) ((flush_n4 + 255) / 256), 256>>>(d_flush, flush_n4, seed++);
                CHECK_CUDA(cudaEventRecord(ev0));
                if (order[k] == 0) fn_a();
                else fn_b();
                CHECK_CUDA(cudaEventRecord(ev1));
                CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0.f;
                CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                if (order[k] == 0) ta.push_back(ms * 1000.f);
                else tb.push_back(ms * 1000.f);
            }
        }
        std::sort(ta.begin(), ta.end());
        std::sort(tb.begin(), tb.end());
        const float med_a = ta[ta.size() / 2], med_b = tb[tb.size() / 2];
        const float pct = (med_a - med_b) / med_a * 100.f;
        std::printf("  %-44s  base=%7.1f us   opt=%7.1f us   delta=%+6.2f%% (%.2fx)\n",
                    name, med_a, med_b, -pct, med_a / med_b);
    };

    // 1. tp_score1 FP8 & FP32 (nq=2048, blocks=2048)
    {
        const int64_t nq = 2048, mb = 2048;
        float *d_q = nullptr, *d_sc = nullptr;
        uint32_t* d_p = nullptr;
        int32_t *d_st = nullptr, *d_ti = nullptr;
        CHECK_CUDA(cudaMalloc(&d_q, (size_t) nq * kIdxHeads * kIdxDim * 4));
        CHECK_CUDA(cudaMalloc(&d_p, (size_t) mb * kIdxDim * 4));
        CHECK_CUDA(cudaMalloc(&d_sc, (size_t) nq * mb * 4));
        CHECK_CUDA(cudaMalloc(&d_st, (size_t) nq * kStepCount * 4));
        CHECK_CUDA(cudaMalloc(&d_ti, (size_t) ((nq + 15) / 16) * 4));
        CHECK_CUDA(cudaMemset(d_q, 0, (size_t) nq * kIdxHeads * kIdxDim * 4));
        CHECK_CUDA(cudaMemset(d_p, 0, (size_t) mb * kIdxDim * 4));
        std::vector<int32_t> h_st((size_t) nq * kStepCount, 0);
        for (int64_t i = 0; i < nq; ++i) h_st[(size_t) i * kStepCount + kStepNBid] = (int32_t) mb;
        CHECK_CUDA(cudaMemcpy(d_st, h_st.data(), h_st.size() * 4, cudaMemcpyHostToDevice));

        time_abba("tp_score1 FP8  (nq=2048, mb=2048)",
            [&] { strata::kernels::qsa_tp_score1_direct_test(reinterpret_cast<const float*>(d_p), d_q, d_st, nq, mb, mb, d_sc, d_ti, false, true, false, nullptr); },
            [&] { strata::kernels::qsa_tp_score1_direct_test(reinterpret_cast<const float*>(d_p), d_q, d_st, nq, mb, mb, d_sc, d_ti, false, true, true, nullptr); }, 6);
        time_abba("tp_score1 FP32 (nq=2048, mb=2048)",
            [&] { strata::kernels::qsa_tp_score1_direct_test(reinterpret_cast<const float*>(d_p), d_q, d_st, nq, mb, mb, d_sc, d_ti, false, false, false, nullptr); },
            [&] { strata::kernels::qsa_tp_score1_direct_test(reinterpret_cast<const float*>(d_p), d_q, d_st, nq, mb, mb, d_sc, d_ti, false, false, true, nullptr); }, 6);
        cudaFree(d_q); cudaFree(d_p); cudaFree(d_sc); cudaFree(d_st); cudaFree(d_ti);
    }

    // 2. gdn_tc prep_conv + scan_8c<4,3> (T=2048)
    {
        const int64_t T = 2048;
        const int nch = (int) (T / kGCH);
        float *d_st, *d_h, *d_hist, *d_qkv, *d_cw, *d_gate, *d_beta, *d_te, *d_y;
        uint16_t *d_ti, *d_pi, *d_kq;
        float4* d_sc;
        CHECK_CUDA(cudaMalloc(&d_st, (size_t) kS * kHV * kS * 4));
        CHECK_CUDA(cudaMalloc(&d_h, (size_t) T * kC * 4));
        CHECK_CUDA(cudaMalloc(&d_hist, (size_t) kC * 3 * 4));
        CHECK_CUDA(cudaMalloc(&d_qkv, (size_t) T * kC * 4));
        CHECK_CUDA(cudaMalloc(&d_cw, (size_t) kC * 4 * 4));
        CHECK_CUDA(cudaMalloc(&d_gate, (size_t) T * kHV * 4));
        CHECK_CUDA(cudaMalloc(&d_beta, (size_t) T * kHV * 4));
        CHECK_CUDA(cudaMalloc(&d_ti, (size_t) nch * kHV * 2 * kGCH * kGCH * 2));
        CHECK_CUDA(cudaMalloc(&d_pi, (size_t) nch * kHV * 2 * kGCH * kGCH * 2));
        CHECK_CUDA(cudaMalloc(&d_kq, (size_t) nch * kHK * 4 * kGCH * kS * 2));
        CHECK_CUDA(cudaMalloc(&d_te, (size_t) nch * kHV * 4));
        CHECK_CUDA(cudaMalloc(&d_sc, (size_t) nch * kHV * kGCH * sizeof(float4)));
        CHECK_CUDA(cudaMalloc(&d_y, (size_t) T * kHV * kS * 4));
        CHECK_CUDA(cudaMemset(d_st, 0, (size_t) kS * kHV * kS * 4));
        CHECK_CUDA(cudaMemset(d_h, 0, (size_t) T * kC * 4));
        CHECK_CUDA(cudaMemset(d_hist, 0, (size_t) kC * 3 * 4));
        CHECK_CUDA(cudaMemset(d_qkv, 0, (size_t) T * kC * 4));
        CHECK_CUDA(cudaMemset(d_cw, 0, (size_t) kC * 4 * 4));
        CHECK_CUDA(cudaMemset(d_gate, 0, (size_t) T * kHV * 4));
        CHECK_CUDA(cudaMemset(d_beta, 0, (size_t) T * kHV * 4));

        time_abba("gdn_tc prep_conv+scan_8c<4,3> (T=2048)",
            [&] { strata::prefill::gdn_tc_vec128_direct_test(d_st, d_h, d_hist, d_qkv, d_cw, d_gate, d_beta, d_ti, d_te, d_sc, d_kq, d_pi, d_y, T, 1e-6f, 3, 4, false, nullptr); },
            [&] { strata::prefill::gdn_tc_vec128_direct_test(d_st, d_h, d_hist, d_qkv, d_cw, d_gate, d_beta, d_ti, d_te, d_sc, d_kq, d_pi, d_y, T, 1e-6f, 3, 4, true, nullptr); }, 6);
        cudaFree(d_st); cudaFree(d_h); cudaFree(d_hist); cudaFree(d_qkv); cudaFree(d_cw);
        cudaFree(d_gate); cudaFree(d_beta); cudaFree(d_ti); cudaFree(d_pi); cudaFree(d_kq);
        cudaFree(d_te); cudaFree(d_sc); cudaFree(d_y);
    }

    // 3. gr_write_norm_rs_tok + gr_upmix + full L2-strip-mined FP32 transition (T=2048)
    {
        const int64_t T = 2048;
        const int64_t ldx = kD + 64;
        float *d_R, *d_bo, *d_inj, *d_wn, *d_rs, *d_io, *d_m;
        uint16_t *d_wi, *d_wd, *d_wu, *d_xn, *d_lo, *d_m16, *d_mh;
        CHECK_CUDA(cudaMalloc(&d_R, (size_t) T * kD * 4));
        CHECK_CUDA(cudaMalloc(&d_bo, (size_t) T * kN * 4));
        CHECK_CUDA(cudaMalloc(&d_inj, (size_t) T * kHC * 4));
        CHECK_CUDA(cudaMalloc(&d_wn, (size_t) kD * 4));
        CHECK_CUDA(cudaMalloc(&d_rs, (size_t) T * kHC * 4));
        CHECK_CUDA(cudaMalloc(&d_io, (size_t) T * kHC * 4));
        CHECK_CUDA(cudaMalloc(&d_m, (size_t) T * kN * 4));
        CHECK_CUDA(cudaMalloc(&d_wi, (size_t) kHC * kD * 2));
        CHECK_CUDA(cudaMalloc(&d_wd, (size_t) kLR * kD * 2));
        CHECK_CUDA(cudaMalloc(&d_wu, (size_t) kD * kLR * 2));
        CHECK_CUDA(cudaMalloc(&d_xn, (size_t) T * (size_t) ldx * 2));
        CHECK_CUDA(cudaMalloc(&d_lo, (size_t) T * kLR * 2));
        CHECK_CUDA(cudaMalloc(&d_m16, (size_t) T * kN * 2));
        CHECK_CUDA(cudaMalloc(&d_mh, (size_t) T * kN * 2));
        CHECK_CUDA(cudaMemset(d_R, 0, (size_t) T * kD * 4));
        CHECK_CUDA(cudaMemset(d_bo, 0, (size_t) T * kN * 4));
        CHECK_CUDA(cudaMemset(d_inj, 0, (size_t) T * kHC * 4));
        CHECK_CUDA(cudaMemset(d_wn, 0, (size_t) kD * 4));
        CHECK_CUDA(cudaMemset(d_wi, 0, (size_t) kHC * kD * 2));
        CHECK_CUDA(cudaMemset(d_wd, 0, (size_t) kLR * kD * 2));
        CHECK_CUDA(cudaMemset(d_wu, 0, (size_t) kD * kLR * 2));

        time_abba("gr_write_norm_rs_tok+inj FP32 (T=2048)",
            [&] { strata::prefill::gr_write_norm_rs_vec128_direct_test(d_R, d_bo, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, true, d_inj, kHC, d_wn, d_wi, 1e-6f, d_rs, d_xn, d_io, ldx, T, false, nullptr); },
            [&] { strata::prefill::gr_write_norm_rs_vec128_direct_test(d_R, d_bo, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, true, d_inj, kHC, d_wn, d_wi, 1e-6f, d_rs, d_xn, d_io, ldx, T, true, nullptr); }, 6);
        time_abba("gr_upmix FP32 (T=2048, mixed!=null)",
            [&] { strata::prefill::gr_upmix_f32_vec128_direct_test(d_lo, d_wu, d_R, d_rs, d_wn, d_m, d_m16, d_mh, T, false, nullptr); },
            [&] { strata::prefill::gr_upmix_f32_vec128_direct_test(d_lo, d_wu, d_R, d_rs, d_wn, d_m, d_m16, d_mh, T, true, nullptr); }, 6);
        time_abba("HC transition FP32 unfused vs L2-strip (T=2048)",
            [&] {
                strata::prefill::gr_write_norm_rs_vec128_direct_test(d_R, d_bo, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, true, d_inj, kHC, d_wn, d_wi, 1e-6f, d_rs, d_xn, d_io, ldx, T, false, nullptr);
                strata::prefill::gr_down_silu_direct_test(d_xn, ldx, d_wd, d_lo, T, nullptr);
                strata::prefill::gr_upmix_f32_vec128_direct_test(d_lo, d_wu, d_R, d_rs, d_wn, d_m, d_m16, d_mh, T, false, nullptr);
            },
            [&] {
                strata::prefill::gr_write_norm_rs_fused_upmix(d_R, d_bo, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, d_inj, kHC, d_wn, d_wi, d_wd, d_wu, 1e-6f, d_rs, d_xn, ldx, d_lo, d_io, d_m, d_m16, d_mh, T, nullptr, false);
            }, 6);

        cudaFree(d_R); cudaFree(d_bo); cudaFree(d_inj); cudaFree(d_wn); cudaFree(d_rs);
        cudaFree(d_io); cudaFree(d_m); cudaFree(d_wi); cudaFree(d_wd); cudaFree(d_wu);
        cudaFree(d_xn); cudaFree(d_lo); cudaFree(d_m16); cudaFree(d_mh);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_flush);
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    bool sanitizer_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
        if (std::strcmp(argv[i], "--sanitizer") == 0) sanitizer_mode = true;
    }
    int dev = 0;
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDevice(&dev));
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("prefill_fuse_vec128_parity: device=%s sm_%d%d L2=%d MiB\n",
                prop.name, prop.major, prop.minor, prop.l2CacheSize >> 20);
    if (prop.major < 8) {
        std::printf("SKIP: requires sm_80+\n");
        return 77;
    }

    test_tp_score1(sanitizer_mode);
    test_gdn_tc_vec128(sanitizer_mode);
    test_gr_vec128_components(sanitizer_mode);
    test_gr_fused_upmix_pipeline(sanitizer_mode);

    if (bench && !sanitizer_mode) run_abba_bench();
    std::printf("ALL PARITY CHECKS PASSED\n");
    return 0;
}
