// src/agx/tests/agx_l2_policy_arbiter_test.cpp - Pure-CPU unit tests for the unified L2
// cache persistence arbiter and contiguous MTP dense weight pinning (`STRATA_L2_MTP_DENSE_PIN`).
//
// Runs with zero GPU requirement (safe under CUDA_VISIBLE_DEVICES="").

#include "strata/agx/env.hpp"
#include "strata/agx/l2_policy_arbiter.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    }
}

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val == nullptr || val[0] == '\0') {
        unsetenv(name);
    } else {
        setenv(name, val, 1);
    }
#endif
}

void test_env_defaults() {
    set_env_var("STRATA_L2_MTP_DENSE_PIN", nullptr);
    strata::agx::reset_env_for_tests();
    check(!strata::agx::env().l2_mtp_dense_pin, "STRATA_L2_MTP_DENSE_PIN defaults to false");

    set_env_var("STRATA_L2_MTP_DENSE_PIN", "1");
    strata::agx::reset_env_for_tests();
    check(strata::agx::env().l2_mtp_dense_pin, "STRATA_L2_MTP_DENSE_PIN=1 parses true");

    set_env_var("STRATA_L2_MTP_DENSE_PIN", nullptr);
    strata::agx::reset_env_for_tests();
}

void test_disabled_and_wddm_noops() {
    using namespace strata::agx;
    {
        L2ArbiterInput in{};
        in.l2_cache_bytes    = int64_t(72) << 20;
        in.max_persist_bytes = static_cast<int64_t>(kL2ArbiterAd102CapBytes);
        in.max_window_bytes  = 134213632;
        in.cc_major          = 8;
        in.cc_minor          = 9;
        const auto p = plan_l2_arbiter(in);
        check(!p.enabled && p.owner == L2ArbiterOwner::kNone && p.set_aside_bytes == 0u,
              "No env requested -> disabled no-op");
    }
    {
        // WDDM: max_persist_bytes == 0 must degrade gracefully to no-op.
        L2ArbiterInput in{};
        in.mtp_dense_pin     = true;
        in.l2_cache_bytes    = int64_t(72) << 20;
        in.max_persist_bytes = 0;
        in.max_window_bytes  = 134213632;
        in.cc_major          = 8;
        in.cc_minor          = 9;
        const auto p = plan_l2_arbiter(in);
        check(!p.enabled && p.wddm_or_unsupported && p.set_aside_bytes == 0u,
              "WDDM max_persist_bytes==0 -> unsupported no-op");
    }
    {
        // Pre-Ampere cc 7.5 must degrade to unsupported.
        L2ArbiterInput in{};
        in.mtp_dense_pin     = true;
        in.l2_cache_bytes    = int64_t(6) << 20;
        in.max_persist_bytes = int64_t(3) << 20;
        in.max_window_bytes  = int64_t(64) << 20;
        in.cc_major          = 7;
        in.cc_minor          = 5;
        const auto p = plan_l2_arbiter(in);
        check(!p.enabled && p.wddm_or_unsupported, "Pre-Ampere cc<8.0 -> unsupported no-op");
    }
}

void test_ad102_mtp_dense_pin_and_caps() {
    using namespace strata::agx;
    constexpr size_t kMtpDenseBytes = 41219456u;  // ~39.31 MiB contiguous dense.bin

    // AD102 (sm_89, 72 MiB unified L2, 49.5 MiB hardware max persist):
    // 39.31 MiB MTP dense_ fits 100% inside 49.5 MiB set-aside with hitRatio == 1.0f.
    L2ArbiterInput in{};
    in.mtp_dense_pin     = true;
    in.l2_cache_bytes    = int64_t(72) << 20;
    in.max_persist_bytes = static_cast<int64_t>(kL2ArbiterAd102CapBytes);
    in.max_window_bytes  = 134213632;
    in.target_bytes      = kMtpDenseBytes;
    in.cc_major          = 8;
    in.cc_minor          = 9;

    const auto p = plan_l2_arbiter(in);
    check(p.enabled, "AD102 MTP dense pin enabled");
    check(p.arch == L2ArbiterArch::kAd102UnifiedL2, "AD102 arch detected");
    check(p.owner == L2ArbiterOwner::kMtpDensePin, "AD102 owner is kMtpDensePin");
    check(p.set_aside_bytes == kL2ArbiterAd102CapBytes, "AD102 set-aside == 49.5 MiB");
    check(p.window_bytes == l2_arbiter_align_down_128(kMtpDenseBytes), "AD102 window matches aligned dense_");
    check(std::fabs(p.hit_ratio - 1.0f) < 1e-6f, "AD102 39.31 MiB dense_ hits 1.0 hitRatio");
    check(p.miss_prop_normal, "AD102 missProp invariant is Normal");

    // Over-budget explicit STRATA_L2_PERSIST_MIB=64 on AD102 must clamp strictly to <= 49.5 MiB.
    L2ArbiterInput over = in;
    over.persist_mib = 64;
    const auto po = plan_l2_arbiter(over);
    check(po.enabled && po.owner == L2ArbiterOwner::kExplicitPersistMib,
          "Explicit persist_mib takes priority over mtp_dense_pin");
    check(po.set_aside_bytes <= kL2ArbiterAd102CapBytes && po.clamped_ad102,
          "AD102 explicit 64 MiB strictly clamped to <= 49.5 MiB");

    // Target larger than set-aside scales hitRatio proportionally without exceeding 1.0.
    const auto wp = plan_l2_arbiter_window(kL2ArbiterAd102CapBytes, 134213632u, size_t(99) << 20);
    check(wp.active && wp.miss_prop_normal && wp.hit_ratio > 0.49f && wp.hit_ratio < 0.51f,
          "Oversized target scales hitRatio proportionally (~0.50)");

    // AD102 driver-default 13.50 MiB existing limit must raise to 48.00 MiB when allow_raise_existing=true
    // (still strictly clamped <= 49.5 MiB hardware cap, never shrinking an already-larger 49.5 MiB limit).
    {
        L2ArbiterInput raise{};
        raise.split_l2_persist     = true;
        raise.split_l2_req_mib     = 48;
        raise.l2_cache_bytes       = int64_t(72) << 20;
        raise.max_persist_bytes    = static_cast<int64_t>(kL2ArbiterAd102CapBytes);
        raise.max_window_bytes     = 134213632;
        raise.existing_limit_bytes = 14155776u;  // 13.50 MiB AD102 driver default
        raise.target_bytes         = size_t(47) << 20;
        raise.cc_major             = 8;
        raise.cc_minor             = 9;
        raise.allow_raise_existing = true;
        const auto pr = plan_l2_arbiter(raise);
        check(pr.enabled && !pr.adopted_existing && pr.set_aside_bytes == (size_t(48) << 20),
              "AD102 raises 13.50 MiB default limit to 48.00 MiB when allow_raise_existing=true");
        check(std::fabs(pr.hit_ratio - 1.0f) < 1e-6f && pr.miss_prop_normal,
              "Raised 48.00 MiB limit achieves hitRatio=1.0 and missProp=Normal for 47 MiB L2HotArena");

        // When existing limit is already >= requested (49.5 MiB), adopt without shrinking.
        L2ArbiterInput keep = raise;
        keep.existing_limit_bytes = kL2ArbiterAd102CapBytes;
        const auto pk = plan_l2_arbiter(keep);
        check(pk.enabled && pk.adopted_existing && pk.set_aside_bytes == (size_t(48) << 20),
              "AD102 adopts larger 49.50 MiB limit without shrinking");
    }
}

void test_ga102_split_l2_cap_and_priority() {
    using namespace strata::agx;
    // GA102 (sm_86, 6 MiB = 2 x 3 MiB split L2): hard cap <= 2.80 MiB (2,935,936 B).
    L2ArbiterInput in{};
    in.persist_mib       = 16;  // excessive request
    in.mtp_dense_pin     = true;
    in.small_l2_kib      = 3584;  // 3.5 MiB
    in.split_l2_persist  = true;
    in.l2_cache_bytes    = int64_t(6) << 20;
    in.max_persist_bytes = 4325376;  // 4.125 MiB HW max
    in.max_window_bytes  = 134213632;
    in.target_bytes      = 41219456u;
    in.cc_major          = 8;
    in.cc_minor          = 6;

    const auto p = plan_l2_arbiter(in);
    check(p.enabled, "GA102 plan enabled");
    check(p.arch == L2ArbiterArch::kGa102SplitL2, "GA102 split-L2 arch detected");
    check(p.owner == L2ArbiterOwner::kExplicitPersistMib, "Priority 1 wins on GA102");
    check(p.set_aside_bytes == kL2ArbiterGa102CapBytes, "GA102 hard-clamped to 2,935,936 B (<= 2.80 MiB)");
    check(p.clamped_ga102, "GA102 clamp flag set");
    check((p.set_aside_bytes % kL2ArbiterLineBytes) == 0u, "GA102 set-aside 128B aligned");
    check(p.hit_ratio >= 0.05f && p.hit_ratio <= 0.08f, "GA102 39.31 MiB hitRatio scaled down cleanly");
    check(p.miss_prop_normal, "GA102 missProp invariant is Normal");

    // Existing externally armed smaller limit (2 MiB) must be adopted without stomping.
    L2ArbiterInput adopt = in;
    adopt.persist_mib          = 0;
    adopt.existing_limit_bytes = size_t(2) << 20;
    const auto pa = plan_l2_arbiter(adopt);
    check(pa.enabled && pa.adopted_existing && pa.set_aside_bytes == (size_t(2) << 20),
          "Arbiter adopts existing smaller limit without stomping");
    check(pa.owner == L2ArbiterOwner::kMtpDensePin, "Priority 2 (MtpDensePin) beats SmallL2/SplitL2");

    // Priority 3 (SmallL2) vs Priority 4 (SplitL2).
    L2ArbiterInput p3 = adopt;
    p3.mtp_dense_pin        = false;
    p3.existing_limit_bytes = 0u;
    const auto r3 = plan_l2_arbiter(p3);
    check(r3.owner == L2ArbiterOwner::kSmallL2Policy && r3.set_aside_bytes == kL2ArbiterGa102CapBytes,
          "Priority 3 (SmallL2Policy) beats SplitL2Policy and respects <= 2.80 MiB cap");

    L2ArbiterInput p4 = p3;
    p4.small_l2_kib = 0;
    const auto r4 = plan_l2_arbiter(p4);
    check(r4.owner == L2ArbiterOwner::kSplitL2Policy && r4.set_aside_bytes == kL2ArbiterGa102CapBytes,
          "Priority 4 (SplitL2Policy) auto-caps at <= 2.80 MiB on GA102");
}

void test_mtp_dense_registry_lifecycle() {
    using namespace strata::agx;
    set_env_var("STRATA_L2_MTP_DENSE_PIN", nullptr);
    reset_env_for_tests();
    l2_arbiter_reset_for_tests_agx();

    const int fake_blob_a = 1;
    const int fake_blob_q4 = 3;
    const int fake_blob_b = 2;
    l2_arbiter_register_mtp_dense_agx(0, &fake_blob_a, 41219456u);
    l2_arbiter_register_mtp_dense_agx(0, &fake_blob_q4, 22020096u);  // --mtp-q4 (~21 MiB)
    l2_arbiter_register_mtp_dense_agx(1, &fake_blob_b, 20000000u);

    check(l2_arbiter_lookup_mtp_dense_bytes_agx(0, &fake_blob_a) == 41219456u,
          "MTP dense registry returns registered byte span for dev 0");
    check(l2_arbiter_lookup_mtp_dense_bytes_agx(0, &fake_blob_q4) == 22020096u,
          "MTP dense registry tracks independent --mtp-q4 dense4_ slab on dev 0");
    check(l2_arbiter_lookup_mtp_dense_bytes_agx(1, &fake_blob_b) == 20000000u,
          "MTP dense registry tracks independent devices");
    check(l2_arbiter_lookup_mtp_dense_bytes_agx(0, &fake_blob_b) == 0u,
          "MTP dense registry scopes lookup by device");

    // Re-registering updates byte size without creating duplicates.
    l2_arbiter_register_mtp_dense_agx(0, &fake_blob_a, 42000000u);
    check(l2_arbiter_lookup_mtp_dense_bytes_agx(0, &fake_blob_a) == 42000000u,
          "MTP dense registry updates size in place");

    // Calling teardown while MTP dense slabs remain registered defers cleanly without erasing entries.
    l2_arbiter_teardown_device_agx(0);
    check(l2_arbiter_lookup_mtp_dense_bytes_agx(0, &fake_blob_a) == 42000000u &&
          l2_arbiter_lookup_mtp_dense_bytes_agx(0, &fake_blob_q4) == 22020096u,
          "Teardown defers cleanly while MTP dense/dense4_ slabs remain active on device");

    // When env flag is OFF, ScopedL2MtpDensePin is an immediate zero-CUDA no-op.
    {
        ScopedL2MtpDensePin pin(0, nullptr, &fake_blob_a);
        check(!pin.active(), "ScopedL2MtpDensePin is inactive when STRATA_L2_MTP_DENSE_PIN=0");
    }

    l2_arbiter_unregister_mtp_dense_agx(0, &fake_blob_a);
    check(l2_arbiter_lookup_mtp_dense_bytes_agx(0, &fake_blob_a) == 0u &&
          l2_arbiter_lookup_mtp_dense_bytes_agx(0, &fake_blob_q4) == 22020096u,
          "Unregister removes target slab while preserving sibling dense4_ slab");
    l2_arbiter_unregister_mtp_dense_agx(0, &fake_blob_q4);
    check(l2_arbiter_lookup_mtp_dense_bytes_agx(0, &fake_blob_q4) == 0u,
          "MTP dense registry clears last slab on dev 0 and runs deferred teardown");
    check(l2_arbiter_lookup_mtp_dense_bytes_agx(1, &fake_blob_b) == 20000000u,
          "Unregister preserves other devices");

    l2_arbiter_reset_for_tests_agx();
}

}  // namespace

int main() {
    test_env_defaults();
    test_disabled_and_wddm_noops();
    test_ad102_mtp_dense_pin_and_caps();
    test_ga102_split_l2_cap_and_priority();
    test_mtp_dense_registry_lifecycle();

    if (g_fail != 0) {
        std::fprintf(stderr, "agx_l2_policy_arbiter_test: FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::fprintf(stderr, "agx_l2_policy_arbiter_test: PASS (all unified L2 arbiter & MTP dense pin checks)\n");
    return 0;
}
