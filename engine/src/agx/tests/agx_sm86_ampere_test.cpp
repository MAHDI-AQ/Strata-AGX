// src/agx/tests/agx_sm86_ampere_test.cpp - Offline CPU/C++ parity & safety guard tests for Ampere sm_86 sidecars.
//
// Runs 100% offline with zero GPU load (`CUDA_VISIBLE_DEVICES=""`):
//   1. Exact per-stream pow2-FP16 prefill stage handoff layout, 16-byte alignment, wire-size reduction
//      (32.03 MiB/2K vs 64.00 MiB FP32 = 1.998x shrink), and non-2048 tail D values.
//   2. Multi-chunk dynamic-range parity (1e-35 .. 1e35, >65504 FP16 overflow region, mixed per-stream scales,
//      NaN/Inf/signed-zero) + Qwen4 Layer-20 HyperConnection residual subtraction comparison proving ~64x
//      asymptotic MSE reduction vs raw 7-bit BF16 (root cause of KL=0.7102).
//   3. Multi-chunk [c0, T) slicing & 4-piece reassembly bit-exactness.
//   4. Ampere sm_86 6 MiB L2 persistence anti-thrash clamp (<= 3.5 MiB on L2 <= 8 MiB), GA102 WDDM
//      max_persist=4.125 MiB handling, fractional MiB env parsing ("3.5", "2.5", "3"), WDDM graceful no-op,
//      and anti-thrash hitRatio scaling.
//   5. Opt-in default-OFF environment contract for all sm_86 / handoff / W64_TC / router / W16 flags.

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/green_ctx_pp4_agx.hpp"
#include "strata/agx/sm86_green_ctx.hpp"
#include "strata/agx/sm86_l2_policy.hpp"
#include "strata/agx/sm86_pf_handoff_wc.hpp"
#include "strata/agx/wddm_lockfree_handoff.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
        ++g_failures; \
    } \
} while (0)

uint16_t f32_to_bf16_rn(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t bias = ((u >> 16) & 1u) + 0x7fffu;
    return static_cast<uint16_t>((u + bias) >> 16);
}

float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

bool is_exact_pow2_f32(float x) noexcept {
    if (!std::isfinite(x) || x <= 0.0f) return false;
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return (u & 0x007fffffu) == 0u;
}

void test_pow2_prefill_layout_and_wire_size() {
    using strata::agx::cuda::PfHandoffPow2Layout;
    using strata::agx::cuda::pf_handoff_layout_pow2_fp16;

    // Qwen4 Layer-20 HyperConnection residual: HC=4, N=2048 -> D=8192
    const PfHandoffPow2Layout q4 = pf_handoff_layout_pow2_fp16(8192);
    CHECK(q4.d_elems == 8192, "q4 d_elems == 8192");
    CHECK(q4.n_groups == 4, "q4 n_groups == 4 exact HC streams");
    CHECK(q4.sc_off == 16384, "q4 sc_off == 16384");
    CHECK(q4.row_bytes == 16400, "q4 row_bytes == 16400 B/tok");
    CHECK((q4.row_bytes & 15ll) == 0, "q4 row_bytes 16-byte aligned");
    const size_t bytes_2k = static_cast<size_t>(2048) * static_cast<size_t>(q4.row_bytes);
    const size_t fp32_2k = static_cast<size_t>(2048) * 8192u * 4u;
    CHECK(bytes_2k == 33587200u, "C=2048 pow2-FP16 payload == 32.03125 MiB");
    CHECK(static_cast<double>(fp32_2k) / static_cast<double>(bytes_2k) > 1.998, "nearly exact 2.00x PCIe shrink");

    // Non-2048 and non-multiple-of-4 tail dimensions
    for (int64_t D : {1ll, 3ll, 17ll, 256ll, 512ll, 2048ll, 2051ll, 4096ll, 8192ll, 8195ll}) {
        const PfHandoffPow2Layout l = pf_handoff_layout_pow2_fp16(D);
        CHECK((l.sc_off & 15ll) == 0, "sc_off 16-byte aligned");
        CHECK((l.row_bytes & 15ll) == 0, "row_bytes 16-byte aligned");
        CHECK(l.sc_off >= D * 2ll, "scales do not overlap payload");
        CHECK(l.row_bytes >= l.sc_off + l.n_groups * 4ll, "row_bytes covers all scales");
    }
    std::printf("[PASS] test_pow2_prefill_layout_and_wire_size (16400 B/tok, 32.03 MiB/2K)\n");
}

void test_pow2_prefill_dynamic_range_and_hc_residual_parity() {
    using namespace strata::agx::cuda;

    // 1. Extreme dynamic range across 4 independent streams (sub-1e-30, normal, >65504 FP16 overflow, 1e35)
    const int64_t T = 16;
    const int64_t D = 8192;
    const PfHandoffPow2Layout lay = pf_handoff_layout_pow2_fp16(D);
    std::vector<float> src(static_cast<size_t>(T * D));
    std::vector<uint8_t> packed(static_cast<size_t>(T * lay.row_bytes), 0u);
    std::vector<float> dst(static_cast<size_t>(T * D), 0.0f);

    std::mt19937 rng(20261225u);
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);
    const float stream_scales[4] = {1.0e-28f, 3.5f, 95000.0f, 1.0e34f};

    for (int64_t t = 0; t < T; ++t) {
        for (int64_t g = 0; g < 4; ++g) {
            const float mag = stream_scales[(g + t) & 3];
            for (int64_t j = 0; j < 2048; ++j) {
                src[static_cast<size_t>(t * D + g * 2048 + j)] = udist(rng) * mag;
            }
        }
    }
    // Inject exact edge values (0.0, -0.0, exact boundary 32768.0, >65504.0)
    src[0] = 0.0f;
    src[1] = -0.0f;
    src[2048] = 32768.0f;
    src[4096] = 131072.0f;

    CHECK(pf_handoff_pack_pow2_fp16_cpu(src.data(), packed.data(), T, D), "pack extreme dynamic range");
    CHECK(pf_handoff_unpack_pow2_fp16_cpu(packed.data(), dst.data(), T, D), "unpack extreme dynamic range");

    double max_rel = 0.0;
    for (int64_t t = 0; t < T; ++t) {
        const float* sc = reinterpret_cast<const float*>(packed.data() + static_cast<size_t>(t * lay.row_bytes + lay.sc_off));
        for (int64_t g = 0; g < 4; ++g) {
            CHECK(is_exact_pow2_f32(sc[g]), "per-stream scale must be exact power of 2 (0-ULP)");
            const float mag = stream_scales[(g + t) & 3];
            for (int64_t j = 0; j < 2048; ++j) {
                const size_t idx = static_cast<size_t>(t * D + g * 2048 + j);
                const float ref = src[idx];
                const float got = dst[idx];
                CHECK(std::isfinite(got), "pow2-FP16 output must never overflow to Inf/NaN");
                if (std::fabs(ref) > 1e-3f * mag) {
                    const double rel = std::fabs(static_cast<double>(got) - static_cast<double>(ref)) /
                                       std::fabs(static_cast<double>(ref));
                    if (rel > max_rel) max_rel = rel;
                }
            }
        }
    }
    CHECK(max_rel < 6.0e-4, "pow2-FP16 max relative error across 1e-28..1e34 must be < 6e-4 (10-bit mantissa)");

    // 2. Correlated HyperConnection residual subtraction benchmark (simulating Layer-20 H_pre * R):
    //    4 correlated streams R_c = base + delta_c where H_pre = [+1.25, -1.20, +0.95, -0.90]
    //    amplifies quantization noise by kappa ~ 6x. Asymptotic 10-bit FP16 vs 7-bit BF16 MSE ratio
    //    is (2^3)^2 = 64x; verify >= 55x over T_hc=256 tokens with per-stream dynamic outliers!
    const int64_t T_hc = 256;
    std::vector<float> hc_src(static_cast<size_t>(T_hc * D));
    std::vector<uint8_t> hc_pack(static_cast<size_t>(T_hc * lay.row_bytes), 0u);
    std::vector<float> hc_pow2(static_cast<size_t>(T_hc * D), 0.0f);
    std::vector<float> hc_bf16(static_cast<size_t>(T_hc * D), 0.0f);

    std::normal_distribution<float> ndist(0.0f, 1.0f);
    for (int64_t t = 0; t < T_hc; ++t) {
        for (int64_t j = 0; j < 2048; ++j) {
            const float shared = 18.0f * ndist(rng);
            for (int64_t c = 0; c < 4; ++c) {
                const float outlier = ((j == ((t * 17 + c * 31) & 2047)) && (c == (t & 3))) ? (500.0f * ndist(rng)) : 0.0f;
                const float val = shared + 0.8f * ndist(rng) + outlier;
                const size_t idx = static_cast<size_t>(t * D + c * 2048 + j);
                hc_src[idx] = val;
                hc_bf16[idx] = bf16_to_f32(f32_to_bf16_rn(val));
            }
        }
    }
    CHECK(pf_handoff_pack_pow2_fp16_cpu(hc_src.data(), hc_pack.data(), T_hc, D), "pack HC residual");
    CHECK(pf_handoff_unpack_pow2_fp16_cpu(hc_pack.data(), hc_pow2.data(), T_hc, D), "unpack HC residual");

    const float h_pre[4] = {1.25f, -1.20f, 0.95f, -0.90f};
    double ref_energy = 0.0, mse_pow2 = 0.0, mse_bf16 = 0.0;
    for (int64_t t = 0; t < T_hc; ++t) {
        for (int64_t j = 0; j < 2048; ++j) {
            double y_ref = 0.0, y_p2 = 0.0, y_bf = 0.0;
            for (int64_t c = 0; c < 4; ++c) {
                const size_t idx = static_cast<size_t>(t * D + c * 2048 + j);
                y_ref += h_pre[c] * hc_src[idx];
                y_p2  += h_pre[c] * hc_pow2[idx];
                y_bf  += h_pre[c] * hc_bf16[idx];
            }
            ref_energy += y_ref * y_ref;
            mse_pow2 += (y_p2 - y_ref) * (y_p2 - y_ref);
            mse_bf16 += (y_bf - y_ref) * (y_bf - y_ref);
        }
    }
    const double nmse_pow2 = mse_pow2 / ref_energy;
    const double nmse_bf16 = mse_bf16 / ref_energy;
    const double mse_ratio = mse_bf16 / mse_pow2;
    CHECK(nmse_pow2 < 1.0e-6, "HC residual pow2-FP16 NMSE must be < 1e-6");
    CHECK(mse_ratio >= 55.0, "pow2-FP16 must achieve >= 55x lower MSE than raw BF16 on HC residual subtraction");
    std::printf("[PASS] test_pow2_prefill_dynamic_range_and_hc_residual_parity "
                "(max_rel=%.2e, NMSE_pow2=%.2e vs NMSE_bf16=%.2e, %.1fx lower MSE)\n",
                max_rel, nmse_pow2, nmse_bf16, mse_ratio);
}

void test_pow2_prefill_multichunk_piece_slicing() {
    using namespace strata::agx::cuda;

    const int64_t T = 103;  // Odd non-power-of-two chunk size
    const int64_t D = 4099; // Non-multiple-of-4 and non-multiple-of-2048 tail
    const PfHandoffPow2Layout lay = pf_handoff_layout_pow2_fp16(D);
    std::vector<float> src(static_cast<size_t>(T * D));
    std::mt19937 rng(42u);
    std::uniform_real_distribution<float> dist(-50000.0f, 50000.0f);
    for (float& v : src) v = dist(rng);

    std::vector<uint8_t> whole_pack(static_cast<size_t>(T * lay.row_bytes), 0u);
    std::vector<float> whole_out(static_cast<size_t>(T * D), 0.0f);
    CHECK(pf_handoff_pack_pow2_fp16_cpu(src.data(), whole_pack.data(), T, D), "whole pack");
    CHECK(pf_handoff_unpack_pow2_fp16_cpu(whole_pack.data(), whole_out.data(), T, D), "whole unpack");

    // Simulate 4-piece host-staged D2H + async H2D reassembly + sub-chunk [c0, T_sub) unpack
    std::vector<uint8_t> reassembled(static_cast<size_t>(T * lay.row_bytes), 0u);
    constexpr int P = 4;
    for (int i = 0; i < P; ++i) {
        const int64_t r0 = (T * i) / P;
        const int64_t nr = (T * (i + 1)) / P - r0;
        std::memcpy(reassembled.data() + static_cast<size_t>(r0 * lay.row_bytes),
                    whole_pack.data() + static_cast<size_t>(r0 * lay.row_bytes),
                    static_cast<size_t>(nr * lay.row_bytes));
    }
    const int64_t c0 = 29;
    const int64_t sub_T = 41;
    std::vector<float> sub_out(static_cast<size_t>(sub_T * D), 0.0f);
    CHECK(pf_handoff_unpack_pow2_fp16_cpu(
              reassembled.data() + static_cast<size_t>(c0 * lay.row_bytes),
              sub_out.data(), sub_T, D),
          "sub-chunk unpack");
    const bool bit_exact = (std::memcmp(sub_out.data(), whole_out.data() + static_cast<size_t>(c0 * D),
                                        static_cast<size_t>(sub_T * D) * sizeof(float)) == 0);
    CHECK(bit_exact, "4-piece reassembly + sub-chunk slice unpack must be bit-exact with whole chunk");
    std::printf("[PASS] test_pow2_prefill_multichunk_piece_slicing (T=%lld, D=%lld, 4-piece bit-exact)\n",
                static_cast<long long>(T), static_cast<long long>(D));
}

void test_sm86_l2_persistence_guard() {
    using namespace strata::agx;
    constexpr int64_t kMiB = 1024ll * 1024ll;

    // 1. Default OFF (req_mib == 0)
    {
        Sm86L2PolicyInput in{};
        in.req_mib = 0;
        in.l2_cache_bytes = 6 * kMiB;
        in.max_persist_bytes = 4 * kMiB;
        in.max_window_bytes = 128 * kMiB;
        in.target_bytes = 4 * static_cast<size_t>(kMiB);
        in.cc_major = 8;
        in.cc_minor = 6;
        const auto p = plan_sm86_l2_persistence(in);
        CHECK(!p.enabled && p.set_aside_bytes == 0u && !p.wddm_or_unsupported, "req_mib=0 stays OFF");
    }

    // 2. WDDM / WSL2 unsupported (max_persist_bytes == 0) -> graceful no-op
    {
        Sm86L2PolicyInput in{};
        in.req_mib = 4;
        in.l2_cache_bytes = 6 * kMiB;
        in.max_persist_bytes = 0;
        in.max_window_bytes = 0;
        in.target_bytes = 4 * static_cast<size_t>(kMiB);
        in.cc_major = 8;
        in.cc_minor = 6;
        const auto p = plan_sm86_l2_persistence(in);
        CHECK(!p.enabled && p.wddm_or_unsupported && p.set_aside_bytes == 0u, "WDDM max_persist=0 degrades gracefully");
    }

    // 3. GA102 RTX 3090 WDDM (6 MiB L2, 4.125 MiB = 4,325,376 B hardware max_persist):
    //    oversized request (4 MiB / 16 MiB) clamped strictly to 3.5 MiB (3,670,016 B) anti-thrash cap.
    {
        constexpr int64_t kGa102WddmMaxPersist = 4325376ll;  // 4.125 MiB
        Sm86L2PolicyInput in{};
        in.req_mib = 16;
        in.l2_cache_bytes = 6 * kMiB;
        in.max_persist_bytes = kGa102WddmMaxPersist;
        in.max_window_bytes = 128 * kMiB;
        in.target_bytes = 7 * static_cast<size_t>(kMiB);
        in.cc_major = 8;
        in.cc_minor = 6;
        const auto p = plan_sm86_l2_persistence(in);
        CHECK(kSm86SmallL2HardCapBytes == 3670016u, "kSm86SmallL2HardCapBytes == 3.5 MiB (3,670,016 B)");
        CHECK(p.enabled && p.clamped_small_l2, "sm_86 oversized request flagged clamped_small_l2");
        CHECK(p.set_aside_bytes == 3670016u, "GA102 clamped to 3.5 MiB anti-thrash hard ceiling");
        CHECK(p.set_aside_bytes <= kSm86SmallL2HardCapBytes, "strictly <= 3.5 MiB hard ceiling");
        CHECK(std::fabs(p.hit_ratio - 0.5f) < 1e-5f, "anti-thrash hitRatio = 3.5 MiB / 7.0 MiB = 0.50");
        CHECK(p.hit_prop == Sm86L2AccessProp::kPersisting, "sm_86 policy hit_prop == Persisting");
        CHECK(p.miss_prop == Sm86L2AccessProp::kNormal, "sm_86 policy miss_prop == Normal (never Streaming)");
    }

    // 4. Fractional MiB requests on GA102 WDDM (max_persist = 4.125 MiB):
    //    "3.5" (3584 KiB) -> exact 3,670,016 B unclamped; "2.5" (2560 KiB) -> exact 2,621,440 B unclamped;
    //    "4.0" (4096 KiB) -> clamped down to 3.5 MiB (3,670,016 B).
    {
        constexpr int64_t kGa102WddmMaxPersist = 4325376ll;  // 4.125 MiB
        Sm86L2PolicyInput in{};
        in.req_kib = 3584;  // 3.5 MiB
        in.req_mib = 3;
        in.l2_cache_bytes = 6 * kMiB;
        in.max_persist_bytes = kGa102WddmMaxPersist;
        in.max_window_bytes = 128 * kMiB;
        in.target_bytes = 3584000u;  // ~3.42 MiB (T=32 hot span)
        in.cc_major = 8;
        in.cc_minor = 6;
        const auto p35 = plan_sm86_l2_persistence(in);
        CHECK(p35.enabled && !p35.clamped_small_l2, "3.5 MiB exact request on GA102 is unclamped");
        CHECK(p35.set_aside_bytes == 3670016u, "3.5 MiB yields exact 3,670,016 B set-aside");
        CHECK(std::fabs(p35.hit_ratio - 1.0f) < 1e-5f, "3.42 MiB hot span <= 3.5 MiB gets hitRatio=1.0");

        in.req_kib = 2560;  // 2.5 MiB
        in.req_mib = 2;
        in.target_bytes = 1793024u;  // ~1.71 MiB (T=16 hot span)
        const auto p25 = plan_sm86_l2_persistence(in);
        CHECK(p25.enabled && !p25.clamped_small_l2, "2.5 MiB request on GA102 is unclamped");
        CHECK(p25.set_aside_bytes == 2621440u, "2.5 MiB yields exact 2,621,440 B set-aside");
        CHECK(std::fabs(p25.hit_ratio - 1.0f) < 1e-5f, "1.71 MiB hot span <= 2.5 MiB gets hitRatio=1.0");

        in.req_kib = 4096;  // 4.0 MiB (empirical GA102 thrash cliff)
        in.req_mib = 4;
        const auto p40 = plan_sm86_l2_persistence(in);
        CHECK(p40.enabled && p40.clamped_small_l2, "4.0 MiB request clamped on GA102 6 MiB L2");
        CHECK(p40.set_aside_bytes == 3670016u, "4.0 MiB clamped strictly to 3.5 MiB (3,670,016 B)");
    }

    // 5. Small-L2 hard ceiling test (6 MiB L2 even if driver reports 6 MiB max_persist -> hard cap 3.5 MiB)
    {
        Sm86L2PolicyInput in{};
        in.req_mib = 6;
        in.l2_cache_bytes = 6 * kMiB;
        in.max_persist_bytes = 6 * kMiB;
        in.max_window_bytes = 128 * kMiB;
        in.target_bytes = 3 * static_cast<size_t>(kMiB);
        in.cc_major = 8;
        in.cc_minor = 6;
        const auto p = plan_sm86_l2_persistence(in);
        CHECK(p.enabled && p.clamped_small_l2, "6 MiB L2 clamped by 3.5 MiB hard ceiling");
        CHECK(p.set_aside_bytes == kSm86SmallL2HardCapBytes, "exact 3.5 MiB ceiling leaves >= 2.5 MiB streaming L2");
        CHECK(std::fabs(p.hit_ratio - 1.0f) < 1e-5f, "3 MiB target <= 3.5 MiB set-aside gets hitRatio=1.0");
    }

    // 6. Large-L2 Ada sm_89 (72 MiB L2, 54 MiB max_persist): 32 MiB passes unclamped
    {
        Sm86L2PolicyInput in{};
        in.req_mib = 32;
        in.l2_cache_bytes = 72 * kMiB;
        in.max_persist_bytes = 54 * kMiB;
        in.max_window_bytes = 128 * kMiB;
        in.target_bytes = 32 * static_cast<size_t>(kMiB);
        in.cc_major = 8;
        in.cc_minor = 9;
        const auto p = plan_sm86_l2_persistence(in);
        CHECK(p.enabled && !p.clamped_small_l2, "Ada 72 MiB L2 not clamped by small-L2 guard");
        CHECK(p.set_aside_bytes == 32u * static_cast<size_t>(kMiB), "Ada keeps 32 MiB set-aside");
        CHECK(p.hit_prop == Sm86L2AccessProp::kPersisting && p.miss_prop == Sm86L2AccessProp::kNormal,
              "Ada policy uses Persisting hit + Normal miss (never Streaming)");
    }

    // 7. Extreme req_mib / req_kib shift-overflow guard (INT64_MAX must clamp cleanly without wraparound)
    {
        Sm86L2PolicyInput in{};
        in.req_mib = INT64_MAX;
        in.l2_cache_bytes = 6 * kMiB;
        in.max_persist_bytes = 4325376ll;
        in.max_window_bytes = 128 * kMiB;
        in.target_bytes = 4 * static_cast<size_t>(kMiB);
        in.cc_major = 8;
        in.cc_minor = 6;
        const auto p = plan_sm86_l2_persistence(in);
        CHECK(p.enabled && p.clamped_small_l2 && p.set_aside_bytes == 3670016u,
              "INT64_MAX req_mib clamps cleanly to 3.5 MiB without 64-bit shift wraparound");

        in.req_kib = INT64_MAX;
        const auto pk = plan_sm86_l2_persistence(in);
        CHECK(pk.enabled && pk.clamped_small_l2 && pk.set_aside_bytes == 3670016u,
              "INT64_MAX req_kib clamps cleanly to 3.5 MiB without 64-bit shift wraparound");
    }

    std::printf("[PASS] test_sm86_l2_persistence_guard (WDDM no-op, GA102 4.125 MiB -> <=3.5 MiB clamp, anti-thrash hitRatio)\n");
}

void set_test_env(const char* name, const char* val) {
#ifdef _WIN32
    _putenv_s(name, val != nullptr ? val : "");
#else
    if (val != nullptr) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

void test_env_defaults_strictly_off() {
    const auto f = strata::agx::detail::load_prefill_env_flags();
    // Assumes test runs with default unset environment (CI/offline default)
    if (std::getenv("STRATA_PF_HANDOFF_BF16") == nullptr) {
        CHECK(f.pf_handoff_bf16 == 0, "STRATA_PF_HANDOFF_BF16 defaults to 0");
    }
    if (std::getenv("STRATA_PF_HANDOFF_ASYNC_H2D") == nullptr) {
        CHECK(!f.pf_handoff_async_h2d, "STRATA_PF_HANDOFF_ASYNC_H2D defaults to false");
    }
    if (std::getenv("STRATA_SM86_L2_PERSIST_MIB") == nullptr) {
        CHECK(f.sm86_l2_persist_mib == 0, "STRATA_SM86_L2_PERSIST_MIB defaults to 0");
        CHECK(f.sm86_l2_persist_kib == 0, "STRATA_SM86_L2_PERSIST_MIB kib defaults to 0");
    }
    if (std::getenv("STRATA_SM86_L2_EVICT_FIRST") == nullptr &&
        std::getenv("STRATA_MOE_RO_EVICT_FIRST") == nullptr) {
        CHECK(!f.sm86_l2_evict_first, "STRATA_SM86_L2_EVICT_FIRST / STRATA_MOE_RO_EVICT_FIRST default to false");
    }
    if (std::getenv("STRATA_MOE_W64_TC_MIN_ENT") == nullptr) {
        CHECK(f.moe_w64_tc_min_ent == 0, "STRATA_MOE_W64_TC_MIN_ENT defaults to 0");
    }
    if (std::getenv("STRATA_PF_W16_RESERVE_MIB") == nullptr) {
        CHECK(f.pf_w16_reserve_mib == 0, "STRATA_PF_W16_RESERVE_MIB defaults to 0");
    }
    if (std::getenv("STRATA_SM86_ROUTER_BATCHED") == nullptr) {
        CHECK(!f.sm86_router_batched, "STRATA_SM86_ROUTER_BATCHED defaults to false");
    }
    if (std::getenv("STRATA_DEC_HANDOFF_FP32_FUSED") == nullptr) {
        CHECK(!f.dec_handoff_fp32_fused, "STRATA_DEC_HANDOFF_FP32_FUSED defaults to false");
    }
    if (std::getenv("STRATA_DEC_HANDOFF_WC") == nullptr) {
        CHECK(!f.dec_handoff_wc, "STRATA_DEC_HANDOFF_WC defaults to false");
    }
    if (std::getenv("STRATA_SM86_GREEN_CTX") == nullptr) {
        CHECK(f.sm86_green_ctx[0] == '\0', "STRATA_SM86_GREEN_CTX defaults to empty/off");
    }
    if (std::getenv("STRATA_SM86_W64_EXACT_4CTA") == nullptr) {
        CHECK(f.sm86_w64_exact_4cta == 0, "STRATA_SM86_W64_EXACT_4CTA defaults to 0");
    }
    if (std::getenv("STRATA_SM86_PF_HANDOFF_WC") == nullptr) {
        CHECK(f.sm86_pf_handoff_wc == 0, "STRATA_SM86_PF_HANDOFF_WC defaults to 0");
    }
    if (std::getenv("STRATA_MOE_W64_TRIPLE_PIPE") == nullptr) {
        CHECK(!f.moe_w64_triple_pipe, "STRATA_MOE_W64_TRIPLE_PIPE defaults to false");
    }
    if (std::getenv("STRATA_SM86_WDDM_LOCKFREE_DEC") == nullptr) {
        CHECK(!f.sm86_wddm_lockfree_dec, "STRATA_SM86_WDDM_LOCKFREE_DEC defaults to false");
    }
    if (std::getenv("STRATA_SM86_TILE_SPEC") == nullptr) {
        CHECK(!f.sm86_tile_spec, "STRATA_SM86_TILE_SPEC defaults to false");
    }
    if (std::getenv("STRATA_PF_MOE_TR64") == nullptr) {
        CHECK(f.pf_moe_tr64 == 0, "STRATA_PF_MOE_TR64 defaults to 0");
    }

    // Fractional MiB parsing & guard bounds for new opt-in env flags
    set_test_env("STRATA_SM86_L2_PERSIST_MIB", "3.5");
    {
        const auto f35 = strata::agx::detail::load_prefill_env_flags();
        CHECK(f35.sm86_l2_persist_kib == 3584, "STRATA_SM86_L2_PERSIST_MIB=3.5 -> 3584 KiB");
        CHECK(f35.sm86_l2_persist_mib == 3, "STRATA_SM86_L2_PERSIST_MIB=3.5 -> mib=3 compat");
    }
    set_test_env("STRATA_SM86_L2_PERSIST_MIB", "2.5");
    {
        const auto f25 = strata::agx::detail::load_prefill_env_flags();
        CHECK(f25.sm86_l2_persist_kib == 2560, "STRATA_SM86_L2_PERSIST_MIB=2.5 -> 2560 KiB");
        CHECK(f25.sm86_l2_persist_mib == 2, "STRATA_SM86_L2_PERSIST_MIB=2.5 -> mib=2 compat");
    }
    set_test_env("STRATA_SM86_L2_PERSIST_MIB", "3");
    {
        const auto f3 = strata::agx::detail::load_prefill_env_flags();
        CHECK(f3.sm86_l2_persist_kib == 3072 && f3.sm86_l2_persist_mib == 3, "STRATA_SM86_L2_PERSIST_MIB=3 -> 3072 KiB");
    }
    set_test_env("STRATA_SM86_L2_PERSIST_MIB", "0");
    {
        const auto f0 = strata::agx::detail::load_prefill_env_flags();
        CHECK(f0.sm86_l2_persist_kib == 0 && f0.sm86_l2_persist_mib == 0, "STRATA_SM86_L2_PERSIST_MIB=0 -> disabled");
    }
    set_test_env("STRATA_SM86_L2_PERSIST_MIB", nullptr);

    set_test_env("STRATA_PF_W16_RESERVE_MIB", "200");
    CHECK(strata::agx::detail::load_prefill_env_flags().pf_w16_reserve_mib == 600,
          "STRATA_PF_W16_RESERVE_MIB enforces >= 600 MiB floor");
    set_test_env("STRATA_PF_W16_RESERVE_MIB", "1024");
    CHECK(strata::agx::detail::load_prefill_env_flags().pf_w16_reserve_mib == 1024,
          "STRATA_PF_W16_RESERVE_MIB=1024 honored");
    set_test_env("STRATA_PF_W16_RESERVE_MIB", nullptr);

    set_test_env("STRATA_MOE_W64_TC_MIN_ENT", "16");
    CHECK(strata::agx::detail::load_prefill_env_flags().moe_w64_tc_min_ent == 0,
          "STRATA_MOE_W64_TC_MIN_ENT < 32 ignored");
    set_test_env("STRATA_MOE_W64_TC_MIN_ENT", "64");
    CHECK(strata::agx::detail::load_prefill_env_flags().moe_w64_tc_min_ent == 64,
          "STRATA_MOE_W64_TC_MIN_ENT=64 honored");
    set_test_env("STRATA_MOE_W64_TC_MIN_ENT", nullptr);

    set_test_env("STRATA_SM86_L2_EVICT_FIRST", "1");
    set_test_env("STRATA_SM86_ROUTER_BATCHED", "1");
    set_test_env("STRATA_DEC_HANDOFF_FP32_FUSED", "1");
    {
        const auto fon = strata::agx::detail::load_prefill_env_flags();
        CHECK(fon.sm86_l2_evict_first && fon.sm86_router_batched && fon.dec_handoff_fp32_fused,
              "opt-in sm_86 flags parse =1 cleanly");
    }
    set_test_env("STRATA_SM86_L2_EVICT_FIRST", nullptr);
    set_test_env("STRATA_SM86_ROUTER_BATCHED", nullptr);
    set_test_env("STRATA_DEC_HANDOFF_FP32_FUSED", nullptr);

    set_test_env("STRATA_MOE_RO_EVICT_FIRST", "1");
    CHECK(strata::agx::detail::load_prefill_env_flags().sm86_l2_evict_first,
          "STRATA_MOE_RO_EVICT_FIRST=1 enables sm86_l2_evict_first alias for sm_86 & sm_89");
    set_test_env("STRATA_MOE_RO_EVICT_FIRST", nullptr);
    CHECK(!strata::agx::detail::load_prefill_env_flags().sm86_l2_evict_first,
          "unsetting STRATA_MOE_RO_EVICT_FIRST restores sm86_l2_evict_first=false");

    set_test_env("STRATA_DEC_HANDOFF_WC", "1");
    set_test_env("STRATA_SM86_GREEN_CTX", "70,12");
    set_test_env("STRATA_SM86_W64_EXACT_4CTA", "1");
    set_test_env("STRATA_SM86_PF_HANDOFF_WC", "1");
    {
        const auto f62 = strata::agx::detail::load_prefill_env_flags();
        CHECK(f62.dec_handoff_wc && f62.sm86_w64_exact_4cta == 1 && f62.sm86_pf_handoff_wc == 1 &&
              std::strcmp(f62.sm86_green_ctx, "70,12") == 0,
              "WC / GreenCtx / 4-CTA=1 / PF_HANDOFF_WC=1 opt-in flags parse cleanly");
    }
    set_test_env("STRATA_SM86_W64_EXACT_4CTA", "2");
    set_test_env("STRATA_SM86_PF_HANDOFF_WC", "2");
    {
        const auto f64 = strata::agx::detail::load_prefill_env_flags();
        CHECK(f64.sm86_w64_exact_4cta == 2 && f64.sm86_pf_handoff_wc == 2,
              "STRATA_SM86_W64_EXACT_4CTA=2 and STRATA_SM86_PF_HANDOFF_WC=2 parse cleanly");
    }
    set_test_env("STRATA_SM86_PF_HANDOFF_WC", "3");
    CHECK(strata::agx::detail::load_prefill_env_flags().sm86_pf_handoff_wc == 3,
          "STRATA_SM86_PF_HANDOFF_WC=3 parses cleanly");
    set_test_env("STRATA_SM86_PF_HANDOFF_WC", "4");
    CHECK(strata::agx::detail::load_prefill_env_flags().sm86_pf_handoff_wc == 4,
          "STRATA_SM86_PF_HANDOFF_WC=4 parses cleanly");
    set_test_env("STRATA_SM86_PF_HANDOFF_WC", "99");
    CHECK(strata::agx::detail::load_prefill_env_flags().sm86_pf_handoff_wc == 4,
          "STRATA_SM86_PF_HANDOFF_WC > 4 clamps to 4");
    set_test_env("STRATA_SM86_PF_HANDOFF_WC", "-3");
    CHECK(strata::agx::detail::load_prefill_env_flags().sm86_pf_handoff_wc == 0,
          "STRATA_SM86_PF_HANDOFF_WC < 0 clamps to 0");
    set_test_env("STRATA_MOE_W64_TRIPLE_PIPE", "1");
    set_test_env("STRATA_SM86_WDDM_LOCKFREE_DEC", "1");
    {
        const auto ftp = strata::agx::detail::load_prefill_env_flags();
        CHECK(ftp.moe_w64_triple_pipe && ftp.sm86_wddm_lockfree_dec,
              "STRATA_MOE_W64_TRIPLE_PIPE=1 and STRATA_SM86_WDDM_LOCKFREE_DEC=1 parse cleanly");
    }
    set_test_env("STRATA_MOE_W64_TRIPLE_PIPE", "0");
    set_test_env("STRATA_SM86_WDDM_LOCKFREE_DEC", "0");
    {
        const auto ftp0 = strata::agx::detail::load_prefill_env_flags();
        CHECK(!ftp0.moe_w64_triple_pipe && !ftp0.sm86_wddm_lockfree_dec,
              "STRATA_MOE_W64_TRIPLE_PIPE=0 and STRATA_SM86_WDDM_LOCKFREE_DEC=0 disable cleanly");
    }
    set_test_env("STRATA_SM86_GREEN_CTX", "0");
    CHECK(strata::agx::detail::load_prefill_env_flags().sm86_green_ctx[0] == '\0',
          "STRATA_SM86_GREEN_CTX=0 disables cleanly");
    set_test_env("STRATA_DEC_HANDOFF_WC", nullptr);
    set_test_env("STRATA_SM86_GREEN_CTX", nullptr);
    set_test_env("STRATA_SM86_W64_EXACT_4CTA", nullptr);
    set_test_env("STRATA_SM86_PF_HANDOFF_WC", nullptr);
    set_test_env("STRATA_MOE_W64_TRIPLE_PIPE", nullptr);
    set_test_env("STRATA_SM86_WDDM_LOCKFREE_DEC", nullptr);

    std::printf("[PASS] test_env_defaults_strictly_off (defaults + fractional MiB + bounds)\n");
}

void test_sm86_green_ctx_planner() {
    using namespace strata::agx;

    // 1. Default OFF / "0" / "off"
    {
        Sm86GreenCtxInput in{};
        in.spec = "";
        in.total_sms = 82;
        in.cc_major = 8;
        in.cc_minor = 6;
        CHECK(!plan_sm86_green_ctx_split(in).enabled, "empty spec stays OFF");
        in.spec = "0";
        CHECK(!plan_sm86_green_ctx_split(in).enabled, "0 spec stays OFF");
        in.spec = "off";
        CHECK(!plan_sm86_green_ctx_split(in).enabled, "off spec stays OFF");
    }

    // 2. Ampere sm_86 82-SM GA102: "70,12" and "auto" (min=4, align=2)
    {
        Sm86GreenCtxInput in{};
        in.spec = "70,12";
        in.total_sms = 82;
        in.cc_major = 8;
        in.cc_minor = 6;
        const auto p = plan_sm86_green_ctx_split(in);
        CHECK(p.enabled && !p.rounded && p.primary_sms == 70 && p.secondary_sms == 12 && p.remainder_sms == 0,
              "sm_86 70,12 exact split on 82 SMs");
        CHECK(p.min_sm_partition == 4 && p.cosched_align == 2, "sm_86 min=4 align=2");

        in.spec = "auto";
        const auto pa = plan_sm86_green_ctx_split(in);
        CHECK(pa.enabled && pa.primary_sms == 70 && pa.secondary_sms == 12 && pa.remainder_sms == 0,
              "sm_86 auto maps to 70+12 on 82 SMs");

        in.spec = "71,11";
        const auto pr = plan_sm86_green_ctx_split(in);
        CHECK(pr.enabled && pr.rounded && pr.primary_sms == 70 && pr.secondary_sms == 10 && pr.remainder_sms == 2,
              "sm_86 unaligned 71,11 rounds down to 70,10 with remainder 2");

        in.spec = "80,2";
        CHECK(!plan_sm86_green_ctx_split(in).enabled, "sm_86 rejects secondary < minSmPartitionSize=4");

        in.spec = "72,12";
        CHECK(!plan_sm86_green_ctx_split(in).enabled, "sm_86 rejects sum > 82 SMs");
    }

    // 3. Ada sm_89 128-SM AD102: "96,32", "112,16", "auto" (min=8, align=8)
    {
        Sm86GreenCtxInput in{};
        in.spec = "96,32";
        in.total_sms = 128;
        in.cc_major = 8;
        in.cc_minor = 9;
        const auto p96 = plan_sm86_green_ctx_split(in);
        CHECK(p96.enabled && !p96.rounded && p96.primary_sms == 96 && p96.secondary_sms == 32 && p96.remainder_sms == 0,
              "sm_89 96,32 exact split on 128 SMs");
        CHECK(p96.min_sm_partition == 8 && p96.cosched_align == 8, "sm_89 min=8 align=8");

        in.spec = "112,16";
        const auto p112 = plan_sm86_green_ctx_split(in);
        CHECK(p112.enabled && !p112.rounded && p112.primary_sms == 112 && p112.secondary_sms == 16,
              "sm_89 112,16 exact split on 128 SMs");

        in.spec = "auto";
        const auto pa = plan_sm86_green_ctx_split(in);
        CHECK(pa.enabled && pa.primary_sms == 112 && pa.secondary_sms == 16, "sm_89 auto maps to 112+16");

        in.spec = "100,28";
        const auto pr = plan_sm86_green_ctx_split(in);
        CHECK(pr.enabled && pr.rounded && pr.primary_sms == 96 && pr.secondary_sms == 24 && pr.remainder_sms == 8,
              "sm_89 unaligned 100,28 rounds down to 96,24 rem 8");
    }

    // 4. Pre-Ampere arch rejected cleanly
    {
        Sm86GreenCtxInput in{};
        in.spec = "60,8";
        in.total_sms = 68;
        in.cc_major = 7;
        in.cc_minor = 5;
        CHECK(!plan_sm86_green_ctx_split(in).enabled, "sm_75 rejected cleanly");
    }

    // 5. green_resolve_prefill_sms_from_spec_agx live-wire resolver tests
    {
        CHECK(green_resolve_prefill_sms_from_spec_agx(0, "70,12", 82, 8, 6) == 12,
              "sm_86 70,12 resolves to 12 prefill SMs");
        CHECK(green_resolve_prefill_sms_from_spec_agx(0, "112,16", 128, 8, 9) == 16,
              "sm_89 112,16 resolves to 16 prefill SMs");
        CHECK(green_resolve_prefill_sms_from_spec_agx(0, "96,32", 128, 8, 9) == 32,
              "sm_89 96,32 resolves to 32 prefill SMs");
        CHECK(green_resolve_prefill_sms_from_spec_agx(0, "auto", 82, 8, 6) == 12,
              "sm_86 auto resolves to 12 prefill SMs");
        CHECK(green_resolve_prefill_sms_from_spec_agx(0, "auto", 128, 8, 9) == 16,
              "sm_89 auto resolves to 16 prefill SMs");
        // Explicit STRATA_GREEN_PREFILL_SMS override always takes precedence over STRATA_SM86_GREEN_CTX
        CHECK(green_resolve_prefill_sms_from_spec_agx(24, "112,16", 128, 8, 9) == 24,
              "explicit base_req=24 takes precedence over spec");
        CHECK(green_resolve_prefill_sms_from_spec_agx(16, "bad-spec", 82, 8, 6) == 16,
              "explicit base_req=16 takes precedence even when spec invalid");
        // Off / invalid / unsupported specs fail closed to 0
        CHECK(green_resolve_prefill_sms_from_spec_agx(0, "", 82, 8, 6) == 0, "empty spec -> 0");
        CHECK(green_resolve_prefill_sms_from_spec_agx(0, "0", 82, 8, 6) == 0, "0 spec -> 0");
        CHECK(green_resolve_prefill_sms_from_spec_agx(0, "bad", 82, 8, 6) == 0, "malformed spec -> 0");
        CHECK(green_resolve_prefill_sms_from_spec_agx(0, "999,16", 128, 8, 9) == 0, "overflow spec -> 0");
        CHECK(green_resolve_prefill_sms_from_spec_agx(0, "80,2", 82, 8, 6) == 0, "below min partition -> 0");
        CHECK(green_resolve_prefill_sms_from_spec_agx(0, "60,8", 68, 7, 5) == 0, "sm_75 unsupported -> 0");
        // Verify STRATA_SM86_GREEN_CTX="96,32" & "112,16" map cleanly to prefill_sms=32 & 16 on sm_89 (NEVER 96 PF!)
        CHECK(green_resolve_prefill_sms_from_spec_agx(0, "96,32", 128, 8, 9) == 32 &&
              green_resolve_prefill_sms_from_spec_agx(0, "96,32", 128, 8, 9) != 96,
              "sm_89 96,32 assigns 32 PF + 96 DEC (not 96 PF)");
        CHECK(green_resolve_prefill_sms_from_spec_agx(0, "112,16", 128, 8, 9) == 16,
              "sm_89 112,16 assigns 16 PF + 112 DEC");
    }

    std::printf("[PASS] test_sm86_green_ctx_planner (sm_86 70+12 min=4/align=2, sm_89 96+32/112+16 min=8/align=8)\n");
}

void test_sm86_w64_4cta_buckets_and_pf_handoff_wc_cpu() {
    using namespace strata::agx;

    // 1. Calibrated W64_TC=10 mode=2 per-quant min_cnt policy
    CHECK(sm86_w64_exact_4cta_min_cnt(23, 23, 192, 1) == 4, "IQ4_XS/IQ4_XS calibrated min_cnt=4");
    CHECK(sm86_w64_exact_4cta_min_cnt(23, 12, 192, 4) == 4, "IQ4_XS/Q4_K calibrated min_cnt=4");
    CHECK(sm86_w64_exact_4cta_min_cnt(11, 23, 192, 4) == 4, "Q3_K/IQ4_XS calibrated min_cnt=4");
    CHECK(sm86_w64_exact_4cta_min_cnt(10, 23, 192, 1) == 2, "Q2_K/IQ4_XS calibrated min_cnt=2");
    CHECK(sm86_w64_exact_4cta_min_cnt(12, 12, 192, 9999) == 9999, "Q4_K GU stays DP4A 9999");

    // 2. Prefill streaming handoff mode & transport resolvers (modes 0..4) & row-byte math
    CHECK(sm86_pf_handoff_resolve_mode(0) == Sm86PfHandoffWcMode::kOff, "mode 0 -> kOff");
    CHECK(sm86_pf_handoff_resolve_mode(-1) == Sm86PfHandoffWcMode::kOff, "negative -> kOff");
    CHECK(sm86_pf_handoff_resolve_mode(1) == Sm86PfHandoffWcMode::kExactFp32, "mode 1 -> kExactFp32");
    CHECK(sm86_pf_handoff_resolve_mode(2) == Sm86PfHandoffWcMode::kPow2Fp16, "mode 2 -> kPow2Fp16");
    CHECK(sm86_pf_handoff_resolve_mode(3) == Sm86PfHandoffWcMode::kExactFp32, "mode 3 -> kExactFp32");
    CHECK(sm86_pf_handoff_resolve_mode(4) == Sm86PfHandoffWcMode::kPow2Fp16, "mode 4 -> kPow2Fp16");
    CHECK(sm86_pf_handoff_resolve_mode(5) == Sm86PfHandoffWcMode::kOff, "mode 5 -> kOff");
    CHECK(sm86_pf_handoff_resolve_transport(0) == Sm86PfHandoffTransport::kPipelinedDma, "mode 0 transport default DMA");
    CHECK(sm86_pf_handoff_resolve_transport(1) == Sm86PfHandoffTransport::kPipelinedDma, "mode 1 -> kPipelinedDma");
    CHECK(sm86_pf_handoff_resolve_transport(2) == Sm86PfHandoffTransport::kPipelinedDma, "mode 2 -> kPipelinedDma");
    CHECK(sm86_pf_handoff_resolve_transport(3) == Sm86PfHandoffTransport::kZeroD2dKernel, "mode 3 -> kZeroD2dKernel");
    CHECK(sm86_pf_handoff_resolve_transport(4) == Sm86PfHandoffTransport::kZeroD2dKernel, "mode 4 -> kZeroD2dKernel");
    CHECK(sm86_pf_handoff_clamp_slices(0) == kSm86PfHandoffDefSlices, "clamp 0 -> default 4");
    CHECK(sm86_pf_handoff_clamp_slices(99) == kSm86PfHandoffMaxSlices, "clamp 99 -> max 16");
    CHECK(sm86_pf_handoff_row_bytes(Sm86PfHandoffWcMode::kExactFp32, 8192) == 32768u, "FP32 D=8192 -> 32768 B");
    CHECK(sm86_pf_handoff_row_bytes(Sm86PfHandoffWcMode::kPow2Fp16, 8192) == 16400u, "pow2-FP16 D=8192 -> 16400 B");

    // 3. Odd-tail row slicing exact disjoint partition across T={0,1,3,17,513,4096} x P={1,4,8,16}
    for (int64_t T : {int64_t(0), int64_t(1), int64_t(3), int64_t(17), int64_t(513), int64_t(4096)}) {
        for (int P : {1, 4, 8, 16}) {
            int64_t cursor = 0;
            for (int p = 0; p < P; ++p) {
                int64_t r0 = -1, nr = -1;
                sm86_pf_handoff_slice_bounds(T, P, p, r0, nr);
                CHECK(nr >= 0, "slice row count non-negative");
                if (nr > 0) {
                    CHECK(r0 == cursor, "slice starts at contiguous cursor");
                    cursor += nr;
                }
            }
            CHECK(cursor == T, "slice partition covers exact T rows with zero gap/overlap");
        }
    }

    // 4. Double-buffer ping-pong & per-slice credit tracker (incl. varying T=1 -> T=4096 & UINT32_MAX wrap)
    {
        Sm86PfHandoffSlotTracker tr{};
        const auto t1 = tr.acquire_send(1);  // T=1 on slot 0: only slice 0 active!
        CHECK(t1.slot == 0 && t1.gen == 1u && t1.wait_free_gen[0] == 0u && t1.wait_free_gen[1] == 0u,
              "first send on slot 0 waits on nothing");
        const auto t2 = tr.acquire_send(4);  // T=4096 on slot 1
        CHECK(t2.slot == 1 && t2.gen == 2u && t2.wait_free_gen[0] == 0u && t2.wait_free_gen[3] == 0u,
              "first send on slot 1 waits on nothing");
        const auto t3 = tr.acquire_send(4);  // T=4096 back on slot 0: slice 0 waits on gen=1, slices 1..3 wait on 0!
        CHECK(t3.slot == 0 && t3.gen == 3u && t3.wait_free_gen[0] == 1u &&
              t3.wait_free_gen[1] == 0u && t3.wait_free_gen[2] == 0u && t3.wait_free_gen[3] == 0u,
              "varying T=1 -> T=4096 on slot 0 only waits on previously active slice 0 (zero deadlock)");
        tr.next_gen = 0xFFFFFFFFu;
        const auto tw1 = tr.acquire_send(4);
        const auto tw2 = tr.acquire_send(4);
        CHECK(tw1.gen == 0xFFFFFFFFu && tw2.gen == 1u, "monotonic gen wraps cleanly UINT32_MAX -> 1 (never 0)");
    }

    // 5. Separate cache-line alignment on Sm86PfHandoffCtrlPage
    Sm86PfHandoffCtrlPage ctrl{};
    const auto p_r = reinterpret_cast<uintptr_t>(&ctrl.slice_ready[0][0]);
    const auto p_f = reinterpret_cast<uintptr_t>(&ctrl.slice_free[0][0]);
    const auto p_a = reinterpret_cast<uintptr_t>(&ctrl.abort_flag);
    CHECK((p_r & 63u) == 0u && (p_f & 63u) == 0u && (p_a & 63u) == 0u && p_r != p_f && p_f != p_a,
          "Sm86PfHandoffCtrlPage keeps ready, free, and abort flags on distinct 64B cache lines");

    std::printf("[PASS] test_sm86_w64_4cta_buckets_and_pf_handoff_wc_cpu\n");
}

void test_wddm_lockfree_ctrl_and_tracker() {
    using namespace strata::agx;

    // 1. WddmLockfreeCtrlPage cache-line isolation & host atomic helpers
    WddmLockfreeCtrlPage ctrl{};
    const auto p_r = reinterpret_cast<uintptr_t>(&ctrl.ready_gen[0]);
    const auto p_f = reinterpret_cast<uintptr_t>(&ctrl.free_gen[0]);
    const auto p_a = reinterpret_cast<uintptr_t>(&ctrl.abort_flag);
    CHECK((p_r & 63u) == 0u && (p_f & 63u) == 0u && (p_a & 63u) == 0u &&
          p_r != p_f && p_f != p_a && p_r != p_a,
          "WddmLockfreeCtrlPage keeps ready_gen, free_gen, and abort_flag on distinct 64B cache lines");
    wddm_lockfree_host_store_release_u32(&ctrl.abort_flag, 1u);
    CHECK(wddm_lockfree_host_load_acquire_u32(&ctrl.abort_flag) == 1u,
          "wddm_lockfree host release/acquire atomic roundtrip");

    // 2. Wrap-safe wddm_lockfree_gen_ge predicate (binary 0->1 and UINT32_MAX -> 1 wrap)
    CHECK(wddm_lockfree_gen_ge(0u, 0u), "target=0 always satisfied (obs=0)");
    CHECK(wddm_lockfree_gen_ge(5u, 0u), "target=0 always satisfied (obs=5)");
    CHECK(!wddm_lockfree_gen_ge(0u, 1u), "obs=0 never satisfies target=1");
    CHECK(wddm_lockfree_gen_ge(1u, 1u), "binary 1 >= 1 satisfied");
    CHECK(wddm_lockfree_gen_ge(2u, 1u), "2 >= 1 satisfied");
    CHECK(!wddm_lockfree_gen_ge(1u, 2u), "1 >= 2 not satisfied");
    CHECK(wddm_lockfree_gen_ge(0xFFFFFFFFu, 0xFFFFFFFFu), "UINT32_MAX >= UINT32_MAX satisfied");
    CHECK(wddm_lockfree_gen_ge(1u, 0xFFFFFFFFu), "wrapped gen 1 >= UINT32_MAX satisfied");
    CHECK(!wddm_lockfree_gen_ge(0xFFFFFFFFu, 1u), "UINT32_MAX >= wrapped gen 1 not satisfied");
    CHECK(!wddm_lockfree_gen_ge(0u, 0xFFFFFFFFu), "obs=0 never satisfies UINT32_MAX");

    // 3. WddmLockfreeSlotTracker ping-pong, credit release, and UINT32_MAX -> 1 wrap
    WddmLockfreeSlotTracker tr{};
    const auto t1 = tr.acquire_send();
    CHECK(t1.slot == 0 && t1.gen == 1u && t1.wait_free_gen == 0u, "slot 0 first send idle");
    const auto t2 = tr.acquire_send();
    CHECK(t2.slot == 1 && t2.gen == 2u && t2.wait_free_gen == 0u, "slot 1 first send idle");
    const auto t3 = tr.acquire_send();
    CHECK(t3.slot == 0 && t3.gen == 3u && t3.wait_free_gen == 1u, "slot 0 second send waits on prior gen 1");
    tr.mark_consumed(1, 999u);  // mismatched gen must NOT clear in-flight!
    const auto t4 = tr.acquire_send();
    CHECK(t4.slot == 1 && t4.gen == 4u && t4.wait_free_gen == 2u, "mismatched mark_consumed keeps in-flight armed");
    tr.mark_consumed(0, 3u);
    const auto t5 = tr.acquire_send();
    CHECK(t5.slot == 0 && t5.gen == 5u && t5.wait_free_gen == 0u, "matching mark_consumed clears wait_free_gen");
    tr.mark_all_idle();
    tr.next_gen = 0xFFFFFFFFu;
    const auto tw1 = tr.acquire_send();
    const auto tw2 = tr.acquire_send();
    CHECK(tw1.gen == 0xFFFFFFFFu && tw1.wait_free_gen == 0u, "wrap ticket 1 emits UINT32_MAX");
    CHECK(tw2.gen == 1u && tw2.wait_free_gen == 0u, "wrap ticket 2 wraps cleanly UINT32_MAX -> 1 (never 0)");
    tr.reset();
    CHECK(tr.next_gen == 1u && tr.next_slot == 0 && !tr.slot_in_flight[0] && !tr.slot_in_flight[1],
          "tracker reset restores initial state");

    std::printf("[PASS] test_wddm_lockfree_ctrl_and_tracker (64B CLs, wrap-safe gen_ge, UINT32_MAX->1 tracker)\n");
}

}  // namespace

int main() {
    test_pow2_prefill_layout_and_wire_size();
    test_pow2_prefill_dynamic_range_and_hc_residual_parity();
    test_pow2_prefill_multichunk_piece_slicing();
    test_sm86_l2_persistence_guard();
    test_sm86_green_ctx_planner();
    test_sm86_w64_4cta_buckets_and_pf_handoff_wc_cpu();
    test_wddm_lockfree_ctrl_and_tracker();
    test_env_defaults_strictly_off();
    if (g_failures > 0) {
        std::fprintf(stderr, "agx_sm86_ampere_test: %d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("agx_sm86_ampere_test: ALL PASS\n");
    return 0;
}
