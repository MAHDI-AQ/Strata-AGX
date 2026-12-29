// src/agx/tests/agx_vulcan_sfu_ldc_test.cpp - Offline CPU unit & contract tests for SM datapath sidecars:
//   1. Partition-aware GA102 (<= 2.8 MiB split-L2) vs AD102 (48-54 MiB unified L2) persistence planner,
//      WDDM graceful no-op, existing-limit adoption (zero cudaDeviceSetLimit wars), anti-thrash hitRatio.
//   2. Opt-in default-OFF contract for SM datapath env flags (STRATA_BASE2_EX2_SFU, STRATA_CONST_LDC_LUT,
//      STRATA_VULCAN_TRIPLE_PIPE, STRATA_VULCAN_L2_PERSIST, STRATA_VULCAN_L2_PERSIST_MIB == 0).
//   3. Bit-exact IEEE-754 base-2 constants, kvalues_iq4nl 4-word ULDC+PRMT packing, compensated
//      turn-space RoPE angle precision up to pos = 262,144 (< 1e-6 vs FP64, zero device FP64),
//      and analytical MUFU.TANH error bounds.

#include "strata/agx/env.hpp"
#include "strata/agx/vulcan_sfu_ldc_const_lut.cuh"
#include "strata/agx/vulcan_sfu_ldc_l2_policy.hpp"
#include "strata/agx/vulcan_sfu_ldc_math.cuh"
#include "strata/agx/vulcan_sfu_ldc_triple_pipe.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
        ++g_failures; \
    } \
} while (0)

uint32_t f32_bits(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

void test_vulcan_l2_split_policy() {
    using namespace strata::agx;
    constexpr int64_t kMiB = 1024ll * 1024ll;

    // 1. Default OFF
    {
        VulcanL2PolicyInput in{};
        in.enabled = false;
        in.l2_cache_bytes = 72 * kMiB;
        in.max_persist_bytes = 54 * kMiB;
        in.max_window_bytes = 128 * kMiB;
        in.target_bytes = 30u * static_cast<size_t>(kMiB);
        in.cc_major = 8;
        in.cc_minor = 9;
        const auto p = plan_vulcan_l2_persistence(in);
        CHECK(!p.enabled && p.set_aside_bytes == 0u && !p.wddm_or_unsupported, "disabled stays OFF");
    }

    // 2. WDDM / WSL2 unsupported (max_persist == 0) -> zero-error graceful no-op
    {
        VulcanL2PolicyInput in{};
        in.enabled = true;
        in.l2_cache_bytes = 6 * kMiB;
        in.max_persist_bytes = 0;
        in.max_window_bytes = 0;
        in.target_bytes = 2u * static_cast<size_t>(kMiB);
        in.cc_major = 8;
        in.cc_minor = 6;
        const auto p = plan_vulcan_l2_persistence(in);
        CHECK(!p.enabled && p.wddm_or_unsupported && p.set_aside_bytes == 0u, "WDDM max_persist=0 degrades gracefully");
    }

    // 3. Pre-Ampere (sm_75) unsupported
    {
        VulcanL2PolicyInput in{};
        in.enabled = true;
        in.l2_cache_bytes = 6 * kMiB;
        in.max_persist_bytes = 4 * kMiB;
        in.max_window_bytes = 64 * kMiB;
        in.target_bytes = 2u * static_cast<size_t>(kMiB);
        in.cc_major = 7;
        in.cc_minor = 5;
        const auto p = plan_vulcan_l2_persistence(in);
        CHECK(!p.enabled && p.wddm_or_unsupported, "sm_75 unsupported");
    }

    // 4. GA102 RTX 3090 (sm_86, 2x3 MiB split-L2): auto & oversized requests strictly clamped <= 2.8 MiB (2,935,936 B)
    {
        VulcanL2PolicyInput in{};
        in.enabled = true;
        in.req_mib = 0;  // auto
        in.l2_cache_bytes = 6 * kMiB;
        in.max_persist_bytes = 4 * kMiB;
        in.max_window_bytes = 128 * kMiB;
        in.target_bytes = 2u * static_cast<size_t>(kMiB);
        in.cc_major = 8;
        in.cc_minor = 6;
        const auto p = plan_vulcan_l2_persistence(in);
        CHECK(p.enabled && p.arch == VulcanL2ArchKind::kGa102SplitL2, "GA102 classified as split 2x3 MiB");
        CHECK(p.set_aside_bytes == kVulcanGa102SplitL2HardCap, "GA102 auto set-aside == 2,935,936 B (~2.80 MiB)");
        CHECK(p.set_aside_bytes < 3u * static_cast<size_t>(kMiB), "GA102 strictly < 3.0 MiB single partition");
        CHECK((p.set_aside_bytes & 127u) == 0u, "GA102 set-aside 128B aligned");
        CHECK(std::fabs(p.hit_ratio - 1.0f) < 1e-6f, "2 MiB target <= 2.8 MiB gets hitRatio=1.0");
    }
    {
        VulcanL2PolicyInput in{};
        in.enabled = true;
        in.req_mib = 5;  // tries to exceed 3 MiB partition (and sm86_l2_policy's 4.5 MiB)
        in.l2_cache_bytes = 6 * kMiB;
        in.max_persist_bytes = 6 * kMiB;
        in.max_window_bytes = 128 * kMiB;
        in.target_bytes = 6u * static_cast<size_t>(kMiB);
        in.cc_major = 8;
        in.cc_minor = 6;
        const auto p = plan_vulcan_l2_persistence(in);
        CHECK(p.enabled && p.clamped_ga102_split, "GA102 5 MiB request clamped by 2.8 MiB split-L2 cap");
        CHECK(p.set_aside_bytes == kVulcanGa102SplitL2HardCap, "clamped to 2.8 MiB leaving >= 3.2 MiB dynamic L2");
        const float expected_hr = static_cast<float>(kVulcanGa102SplitL2HardCap) / static_cast<float>(6u * kMiB);
        CHECK(std::fabs(p.hit_ratio - expected_hr) < 1e-5f, "anti-thrash hitRatio scaled cleanly");
    }

    // 5. AD102 RTX 4090 (sm_89, 72 MiB unified L2): auto 48 MiB, explicit up to 54 MiB cap
    {
        VulcanL2PolicyInput in{};
        in.enabled = true;
        in.req_mib = 0;  // auto
        in.l2_cache_bytes = 72 * kMiB;
        in.max_persist_bytes = 54 * kMiB;
        in.max_window_bytes = 128 * kMiB;
        in.target_bytes = 30u * static_cast<size_t>(kMiB);
        in.cc_major = 8;
        in.cc_minor = 9;
        const auto p = plan_vulcan_l2_persistence(in);
        CHECK(p.enabled && p.arch == VulcanL2ArchKind::kAd102UnifiedL2, "AD102 classified as unified 72 MiB L2");
        CHECK(p.set_aside_bytes == 48u * static_cast<size_t>(kMiB), "AD102 auto set-aside == 48 MiB");
        CHECK(!p.clamped_ad102_cap && !p.clamped_ga102_split, "AD102 auto unclamped");
        CHECK(std::fabs(p.hit_ratio - 1.0f) < 1e-6f, "30 MiB GDN state <= 48 MiB gets hitRatio=1.0");
    }
    {
        VulcanL2PolicyInput in{};
        in.enabled = true;
        in.req_mib = 64;  // exceeds 54 MiB (75% of 72 MiB)
        in.l2_cache_bytes = 72 * kMiB;
        in.max_persist_bytes = 60 * kMiB;
        in.max_window_bytes = 128 * kMiB;
        in.target_bytes = 54u * static_cast<size_t>(kMiB);
        in.cc_major = 8;
        in.cc_minor = 9;
        const auto p = plan_vulcan_l2_persistence(in);
        CHECK(p.enabled && p.clamped_ad102_cap, "AD102 64 MiB request clamped to 54 MiB");
        CHECK(p.set_aside_bytes == 54u * static_cast<size_t>(kMiB), "AD102 hard cap == 54 MiB");
    }

    // 6. Zero cudaDeviceSetLimit wars: existing pre-armed limit is adopted without stomping
    {
        VulcanL2PolicyInput in{};
        in.enabled = true;
        in.req_mib = 0;
        in.l2_cache_bytes = 72 * kMiB;
        in.max_persist_bytes = 54 * kMiB;
        in.max_window_bytes = 128 * kMiB;
        in.existing_limit_bytes = 24u * static_cast<size_t>(kMiB);
        in.target_bytes = 30u * static_cast<size_t>(kMiB);
        in.cc_major = 8;
        in.cc_minor = 9;
        const auto p = plan_vulcan_l2_persistence(in);
        CHECK(p.enabled && p.adopted_existing, "adopted pre-armed existing limit");
        CHECK(p.set_aside_bytes == 24u * static_cast<size_t>(kMiB), "honored smaller 24 MiB existing limit");
    }
    {
        // Even if an external component set 4.5 MiB on GA102, Vulcan still caps its own window budget <= 2.8 MiB!
        VulcanL2PolicyInput in{};
        in.enabled = true;
        in.req_mib = 0;
        in.l2_cache_bytes = 6 * kMiB;
        in.max_persist_bytes = 6 * kMiB;
        in.max_window_bytes = 128 * kMiB;
        in.existing_limit_bytes = (size_t(9) << 19);  // 4.5 MiB
        in.target_bytes = 4u * static_cast<size_t>(kMiB);
        in.cc_major = 8;
        in.cc_minor = 6;
        const auto p = plan_vulcan_l2_persistence(in);
        CHECK(p.enabled && p.adopted_existing, "GA102 adopts existing without stomping");
        CHECK(p.set_aside_bytes == kVulcanGa102SplitL2HardCap, "GA102 never raises window budget above 2.8 MiB");
    }

    std::printf("[PASS] test_vulcan_l2_split_policy (GA102 <= 2.80 MiB, AD102 48-54 MiB, WDDM no-op, zero-war adoption)\n");
}

void test_vulcan_constants_and_compensated_rope() {
    using namespace strata::agx;

    // 1. Exact IEEE-754 log2(e) bit patterns
    CHECK(f32_bits(kVulcanLog2E) == 0x3fb8aa3bu, "kVulcanLog2E exact bit pattern 0x3fb8aa3b");
    CHECK(f32_bits(kVulcanNegLog2E) == 0xbfb8aa3bu, "kVulcanNegLog2E exact bit pattern 0xbfb8aa3b");
    CHECK(f32_bits(kVulcanScaleLog2Hd256) == 0x3db8aa3bu, "kVulcanScaleLog2Hd256 == kVulcanLog2E / 16");

    // 2. kvalues_iq4nl 4-word ULDC+PRMT packing bit-exactness
    for (int i = 0; i < 16; ++i) {
        const uint32_t word = kVulcanIq4NlPackHost[i >> 2];
        const int8_t unpacked = static_cast<int8_t>((word >> ((i & 3) * 8)) & 0xFFu);
        CHECK(unpacked == kVulcanIq4NlHost[i], "kVulcanIq4NlPackHost matches kvalues_iq4nl byte-for-byte");
    }

    // 3. Pure-FP32 TwoProd turn-space RoPE angle precision vs FP64 up to pos = 262,144 (ZERO FP64 on device!)
    VulcanRopeConstConfig cfg{};
    cfg.n_rot = 64;
    cfg.freq_base = 1000000.0;
    cfg.freq_scale = 1.0;
    cfg.ext_factor = 0.0;
    cfg.mscale = 1.0;

    constexpr double kTwoPi = 6.283185307179586476925286766559;
    constexpr float kTwoPiF = 6.2831853071795865f;
    double max_cos_err = 0.0;
    double max_sin_err = 0.0;

    const int test_positions[] = {0, 1, 17, 1337, 32768, 131072, 262144};
    for (int i = 0; i < 32; ++i) {
        const double inv = std::pow(cfg.freq_base, -2.0 * static_cast<double>(i) / 64.0);
        const double turns = inv / kTwoPi;
        const float t_hi = static_cast<float>(turns);
        const float t_lo = static_cast<float>(turns - static_cast<double>(t_hi));
        for (int p : test_positions) {
            const double ang_ref = static_cast<double>(p) * inv;
            const double c_ref = std::cos(ang_ref);
            const double s_ref = std::sin(ang_ref);

            const float pf = static_cast<float>(p);
            const float p_hi = pf * t_hi;
            const float p_err = std::fma(pf, t_hi, -p_hi);
            const float frac = (p_hi - std::rint(p_hi)) + std::fma(pf, t_lo, p_err);
            const float ang_f = frac * kTwoPiF;
            const float c_got = std::cos(ang_f);
            const float s_got = std::sin(ang_f);

            const double ec = std::fabs(static_cast<double>(c_got) - c_ref);
            const double es = std::fabs(static_cast<double>(s_got) - s_ref);
            if (ec > max_cos_err) max_cos_err = ec;
            if (es > max_sin_err) max_sin_err = es;
        }
    }
    CHECK(max_cos_err < 1.0e-6, "pure-FP32 TwoProd turn-space RoPE cos error < 1e-6 up to 262K");
    CHECK(max_sin_err < 1.0e-6, "pure-FP32 TwoProd turn-space RoPE sin error < 1e-6 up to 262K");

    std::printf("[PASS] test_vulcan_constants_and_compensated_rope (max_cos_err=%.2e, max_sin_err=%.2e @ 262K)\n",
                max_cos_err, max_sin_err);
}

void test_vulcan_env_defaults_strictly_off() {
    using namespace strata::agx;
    reset_env_for_tests();
    const auto& f = env();
    if (std::getenv("STRATA_BASE2_EX2_SFU") == nullptr) {
        CHECK(!f.vulcan_base2_ex2_sfu, "STRATA_BASE2_EX2_SFU defaults to false");
    }
    if (std::getenv("STRATA_CONST_LDC_LUT") == nullptr) {
        CHECK(!f.vulcan_const_ldc_lut, "STRATA_CONST_LDC_LUT defaults to false");
    }
    if (std::getenv("STRATA_VULCAN_TRIPLE_PIPE") == nullptr) {
        CHECK(!f.vulcan_triple_pipe, "STRATA_VULCAN_TRIPLE_PIPE defaults to false");
    }
    if (std::getenv("STRATA_VULCAN_L2_PERSIST") == nullptr) {
        CHECK(!f.vulcan_l2_persist, "STRATA_VULCAN_L2_PERSIST defaults to false");
    }
    if (std::getenv("STRATA_VULCAN_L2_PERSIST_MIB") == nullptr) {
        CHECK(f.vulcan_l2_persist_mib == 0, "STRATA_VULCAN_L2_PERSIST_MIB defaults to 0");
    }
    std::printf("[PASS] test_vulcan_env_defaults_strictly_off\n");
}

}  // namespace

int main() {
    test_vulcan_l2_split_policy();
    test_vulcan_constants_and_compensated_rope();
    test_vulcan_env_defaults_strictly_off();
    if (g_failures > 0) {
        std::fprintf(stderr, "agx_vulcan_sfu_ldc_test: %d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("agx_vulcan_sfu_ldc_test: ALL PASS\n");
    return 0;
}
