// src/agx/tests/agx_l2_hot_arena_test.cpp - Offline pure-CPU unit tests for L2-hot-arena:
//   1. sm_89-only <= 48.000 MiB L2HotArena greedy admission planner (8L/10L/11L/12L, hitRatio=1.0,
//      missProp=Normal, P1>P2>P3a>P3b, hc_{down,up} exclusion, sm_86/WDDM clean no-op, default=0).
//   2. Dedicated STRATA_PF_MOE_WS=1 env isolation from STRATA_PF_MOE_KSCALAR_V3=1|2|3 (zero collision).
//   3. sm86_l2_policy missProp == Normal invariant.

#include "strata/agx/l2_hot_arena.hpp"
#include "strata/agx/moe_kqp_marlin_env.hpp"
#include "strata/agx/sm86_l2_policy.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
        ++g_fail; \
    } \
} while (0)

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val == nullptr || val[0] == '\0') unsetenv(name);
    else setenv(name, val, 1);
#endif
}

std::vector<strata::agx::L2HotCandidate> make_stage_candidates(int64_t lb, int64_t le) {
    using namespace strata::agx;
    std::vector<L2HotCandidate> out;
    // Realistic Qwen4 35B-A3B per-layer tensor byte sizes (3 GDN + 1 QSA repeating pattern):
    constexpr uint64_t kShexpEach = 1114112ull;  // 1.0625 MiB each x 3 = 3.1875 MiB/layer (Q8_0)
    constexpr uint64_t kRouter    = 1048576ull;  // 1.0000 MiB/layer (BF16 2048x256)
    constexpr uint64_t kNorm8K    = 8192ull;
    constexpr uint64_t kInject16K = 16384ull;
    constexpr uint64_t kConv1d    = 131072ull;   // 128 KiB
    constexpr uint64_t kSsmAlpha  = 131072ull;   // 128 KiB
    constexpr uint64_t kSsmBeta   = 131072ull;   // 128 KiB
    constexpr uint64_t kHcBig     = 8912896ull;  // ~8.5 MiB/layer (MUST be excluded)

    for (int64_t l = lb; l < le; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        // Priority 1: shared experts (NativeDense)
        out.push_back({p + "ffn_gate_shexp.weight", kShexpEach, L2HotSourceKind::kNativeData});
        out.push_back({p + "ffn_up_shexp.weight",   kShexpEach, L2HotSourceKind::kNativeData});
        out.push_back({p + "ffn_down_shexp.weight", kShexpEach, L2HotSourceKind::kNativeData});
        // Priority 2: router (WeightTable)
        out.push_back({p + "ffn_gate_inp.weight",   kRouter,    L2HotSourceKind::kWeightTable});
        // Priority 3a: tiny norms & gates (WeightTable)
        out.push_back({p + "hc_attn_norm.weight",       kNorm8K,    L2HotSourceKind::kWeightTable});
        out.push_back({p + "hc_ffn_norm.weight",        kNorm8K,    L2HotSourceKind::kWeightTable});
        out.push_back({p + "hc_attn_inject.weight",     kInject16K, L2HotSourceKind::kWeightTable});
        out.push_back({p + "hc_ffn_inject.weight",      kInject16K, L2HotSourceKind::kWeightTable});
        out.push_back({p + "ffn_gate_inp_shexp.weight", kNorm8K,    L2HotSourceKind::kWeightTable});
        if ((l % 4) == 3) {
            out.push_back({p + "attn_q_norm.weight",    kNorm8K, L2HotSourceKind::kWeightTable});
            out.push_back({p + "attn_k_norm.weight",    kNorm8K, L2HotSourceKind::kWeightTable});
            out.push_back({p + "indexer.q_norm.weight", kNorm8K, L2HotSourceKind::kWeightTable});
            out.push_back({p + "indexer.k_norm.weight", kNorm8K, L2HotSourceKind::kWeightTable});
        } else {
            out.push_back({p + "ssm_norm.weight",   kNorm8K,   L2HotSourceKind::kWeightTable});
            out.push_back({p + "ssm_dt.bias",       kNorm8K,   L2HotSourceKind::kWeightTable});
            out.push_back({p + "ssm_a",             kNorm8K,   L2HotSourceKind::kWeightTable});
            out.push_back({p + "ssm_conv1d.weight", kConv1d,   L2HotSourceKind::kWeightTable});
            // Priority 3b: compact SSM projections
            out.push_back({p + "ssm_alpha.weight",  kSsmAlpha, L2HotSourceKind::kWeightTable});
            out.push_back({p + "ssm_beta.weight",   kSsmBeta,  L2HotSourceKind::kWeightTable});
        }
        // Explicitly excluded large tensors (must NEVER be admitted)
        out.push_back({p + "hc_attn_down.weight", kHcBig, L2HotSourceKind::kWeightTable});
        out.push_back({p + "hc_attn_up.weight",   kHcBig, L2HotSourceKind::kWeightTable});
        out.push_back({p + "hc_ffn_down.weight",  kHcBig, L2HotSourceKind::kWeightTable});
        out.push_back({p + "hc_ffn_up.weight",    kHcBig, L2HotSourceKind::kWeightTable});
        out.push_back({p + "attn_qkv.weight",     kHcBig, L2HotSourceKind::kNativeData});
        out.push_back({p + "ssm_out.weight",      kHcBig, L2HotSourceKind::kNativeData});
    }
    return out;
}

void verify_plan_invariants(const strata::agx::L2HotArenaPlan& p, const char* tag) {
    using namespace strata::agx;
    CHECK(p.enabled, tag);
    CHECK(!p.sm86_or_wddm_skipped, tag);
    CHECK(p.total_bytes > 0u && p.total_bytes <= kL2HotArenaHardCapBytes, "total_bytes <= 48.000 MiB");
    CHECK((p.total_bytes % kL2HotArenaAlignBytes) == 0u, "total_bytes 256B-aligned");
    CHECK(std::fabs(p.hit_ratio - 1.0f) < 1e-6f, "hitRatio == 1.0000f");
    CHECK(p.miss_prop_normal, "missProp == Normal invariant");

    uint64_t prev_end = 0u;
    std::set<std::string> names;
    for (const auto& pl : p.placements) {
        CHECK((pl.offset % kL2HotArenaAlignBytes) == 0u, "placement 256B-aligned");
        CHECK(pl.offset >= prev_end, "placements strictly non-overlapping & contiguous");
        CHECK(pl.offset + pl.bytes <= p.total_bytes, "placement within total_bytes");
        CHECK(names.insert(pl.name).second, "no duplicate tensor admitted");
        CHECK(pl.name.find("hc_attn_down") == std::string::npos &&
              pl.name.find("hc_attn_up")   == std::string::npos &&
              pl.name.find("hc_ffn_down")  == std::string::npos &&
              pl.name.find("hc_ffn_up")    == std::string::npos &&
              pl.name.find("attn_qkv")     == std::string::npos &&
              pl.name.find("ssm_out")      == std::string::npos,
              "excluded large tensors never admitted");
        prev_end = pl.offset + l2_hot_arena_align_up(static_cast<size_t>(pl.bytes));
    }
    CHECK(prev_end == p.total_bytes, "contiguous packing matches total_bytes exactly");
}

void test_l2_hot_arena_env_and_arch_guards() {
    using namespace strata::agx;
    set_env_var("STRATA_L2_HOT_ARENA", nullptr);
    CHECK(!l2_hot_arena_env_enabled(), "STRATA_L2_HOT_ARENA defaults to false");
    set_env_var("STRATA_L2_HOT_ARENA", "0");
    CHECK(!l2_hot_arena_env_enabled(), "STRATA_L2_HOT_ARENA=0 is false");
    set_env_var("STRATA_L2_HOT_ARENA", "1");
    CHECK(l2_hot_arena_env_enabled(), "STRATA_L2_HOT_ARENA=1 is true");
    set_env_var("STRATA_L2_HOT_ARENA", nullptr);

    const auto c10 = make_stage_candidates(0, 10);

    // 1. Default OFF on AD102 -> no-op
    L2HotArchCaps ad102{8, 9, int64_t(72) << 20, 51904512ll, 134213632ll};
    {
        const auto p = plan_l2_hot_arena_admission(false, ad102, 0, 10, c10);
        CHECK(!p.enabled && p.total_bytes == 0u && !p.sm86_or_wddm_skipped, "env=0 stays OFF");
    }

    // 2. Ampere sm_86 RTX 3090 (6 MiB L2, 4.125 MiB max_persist) -> clean no-op
    L2HotArchCaps ga102{8, 6, int64_t(6) << 20, 4325376ll, 134213632ll};
    {
        const auto p = plan_l2_hot_arena_admission(true, ga102, 0, 10, c10);
        CHECK(!p.enabled && p.sm86_or_wddm_skipped && p.total_bytes == 0u && p.placements.empty(),
              "sm_86 GA102 cleanly no-ops L2HotArena");
    }

    // 3. WDDM (max_persist == 0 even on sm_89) -> clean no-op
    L2HotArchCaps wddm89{8, 9, int64_t(72) << 20, 0ll, 134213632ll};
    {
        const auto p = plan_l2_hot_arena_admission(true, wddm89, 0, 10, c10);
        CHECK(!p.enabled && p.sm86_or_wddm_skipped && p.total_bytes == 0u,
              "WDDM max_persist==0 cleanly no-ops L2HotArena");
    }

    // 4. Explicit WDDM flag (even with positive persist) -> clean no-op
    L2HotArchCaps wddm_flag{8, 9, int64_t(72) << 20, 51904512ll, 134213632ll, true, true};
    {
        const auto p = plan_l2_hot_arena_admission(true, wddm_flag, 0, 10, c10);
        CHECK(!p.enabled && p.sm86_or_wddm_skipped && p.total_bytes == 0u,
              "is_wddm=true cleanly no-ops L2HotArena");
    }

    // 5. <= 48 MiB L2 Ada/Blackwell (4070 TiS / 5070 Ti) -> clean no-op (L2 >= 64 MiB required)
    L2HotArchCaps ad103_48m{8, 9, int64_t(48) << 20, int64_t(36) << 20, 134213632ll};
    {
        const auto p = plan_l2_hot_arena_admission(true, ad103_48m, 0, 10, c10);
        CHECK(!p.enabled && p.sm86_or_wddm_skipped && p.total_bytes == 0u,
              "48 MiB L2 GPU cleanly no-ops L2HotArena");
    }

    // 6. 64 MiB L2 (4080 / 5080) -> cap strictly <= 40.000 MiB (L2 - 24 MiB Normal L2 reserve)
    L2HotArchCaps ada64m{8, 9, int64_t(64) << 20, int64_t(48) << 20, 134213632ll};
    {
        const auto p = plan_l2_hot_arena_admission(true, ada64m, 0, 10, c10);
        CHECK(p.enabled && p.cap_bytes == (size_t(40) << 20) && p.total_bytes <= (size_t(40) << 20),
              "64 MiB L2 caps L2HotArena at exact 40.000 MiB");
    }

    // 7. Blackwell sm_120 (RTX 5090 96 MiB L2, PRO 6000 128 MiB L2) -> unlocked at exact 48.000 MiB cap
    L2HotArchCaps sm120_5090{12, 0, int64_t(96) << 20, int64_t(64) << 20, 134213632ll};
    {
        const auto p = plan_l2_hot_arena_admission(true, sm120_5090, 0, 10, c10);
        verify_plan_invariants(p, "sm_120 5090 plan");
        CHECK(p.cap_bytes == (size_t(48) << 20), "sm_120 5090 unlocks L2HotArena at exact 48.000 MiB cap");
    }

    // 8. Non-CUDA (AMD HIP gfx1200 cc 12.0 spoof) -> clean no-op
    L2HotArchCaps amd_spoof{12, 0, int64_t(96) << 20, int64_t(64) << 20, 134213632ll, false, false};
    {
        const auto p = plan_l2_hot_arena_admission(true, amd_spoof, 0, 10, c10);
        CHECK(!p.enabled && p.sm86_or_wddm_skipped && p.total_bytes == 0u,
              "non-CUDA cc 12.0 spoof cleanly no-ops L2HotArena");
    }

    std::printf("[PASS] test_l2_hot_arena_env_and_arch_guards\n");
}

void test_l2_hot_arena_greedy_packing_8_10_11_12L() {
    using namespace strata::agx;
    L2HotArchCaps ad102{8, 9, int64_t(72) << 20, 51904512ll, 134213632ll};

    // 8L (S3): all 8 shexp (24) + all 8 routers + all P3
    {
        const auto p = plan_l2_hot_arena_admission(true, ad102, 32, 40, make_stage_candidates(32, 40));
        verify_plan_invariants(p, "8L plan");
        CHECK(p.shexp_count == 24u && p.router_count == 8u && p.skipped_over_cap == 0u,
              "8L fits 8/8 shexp + 8/8 routers + all P3 with 0 skipped");
    }

    // 10L (S0): all 10 shexp (30) + all 10 routers + all P3 (<= 48.0 MiB)
    {
        const auto p = plan_l2_hot_arena_admission(true, ad102, 0, 10, make_stage_candidates(0, 10));
        verify_plan_invariants(p, "10L plan");
        CHECK(p.shexp_count == 30u && p.router_count == 10u && p.skipped_over_cap == 0u,
              "10L fits 10/10 shexp + 10/10 routers + all P3 <= 48.0 MiB");
    }

    // 11L (S1/S2): all 11 shexp (33) + all 11 routers + P3a norms <= 48.0 MiB
    {
        const auto p = plan_l2_hot_arena_admission(true, ad102, 10, 21, make_stage_candidates(10, 21));
        verify_plan_invariants(p, "11L plan");
        CHECK(p.shexp_count == 33u && p.router_count == 11u,
              "11L fits 11/11 shexp + 11/11 routers <= 48.0 MiB");
        CHECK(p.norm_count > 0u, "11L fits P3a norms in remaining budget");
    }

    // 12L (S1 10,22,32): all 12 shexp (36 = 38.25 MiB) + 9/12 routers (9.00 MiB) + <=0.75 MiB norms <= 48.0 MiB
    {
        const auto p = plan_l2_hot_arena_admission(true, ad102, 10, 22, make_stage_candidates(10, 22));
        verify_plan_invariants(p, "12L plan");
        CHECK(p.shexp_count == 36u, "12L fits 12/12 shexp (38.25 MiB)");
        CHECK(p.router_count == 9u, "12L caps routers at exactly 9/12 (38.25 + 9.00 = 47.25 MiB <= 48.0 MiB)");
        CHECK(p.skipped_over_cap >= 3u, "12L leaves overflow 3 routers cleanly in WeightTable");
    }

    std::printf("[PASS] test_l2_hot_arena_greedy_packing_8_10_11_12L\n");
}

void test_pf_moe_ws_env_isolation() {
    using namespace strata::agx;
    set_env_var("STRATA_PF_MOE_WS", nullptr);
    set_env_var("STRATA_PF_MOE_KSCALAR_V3", nullptr);
    set_env_var("STRATA_PF_MOE_KSCALAR_V4", nullptr);
    reset_moe_kqp_marlin_env_for_tests();
    CHECK(!pf_moe_ws_enabled(), "STRATA_PF_MOE_WS defaults to false");
    CHECK(!pf_moe_kscalar_v3_enabled() && pf_moe_kscalar_v3_mode() == 0, "kscalar_v3 defaults to 0");

    // mode==2 MUST NOT trigger WS (stays kscalar_v3)
    set_env_var("STRATA_PF_MOE_KSCALAR_V3", "2");
    reset_moe_kqp_marlin_env_for_tests();
    CHECK(pf_moe_kscalar_v3_mode() == 2 && !pf_moe_ws_enabled(),
          "STRATA_PF_MOE_KSCALAR_V3=2 never collides with STRATA_PF_MOE_WS");

    // mode==3 MUST NOT trigger WS (stays kscalar_v4)
    set_env_var("STRATA_PF_MOE_KSCALAR_V3", "3");
    reset_moe_kqp_marlin_env_for_tests();
    CHECK(pf_moe_kscalar_v3_mode() == 3 && !pf_moe_ws_enabled(),
          "STRATA_PF_MOE_KSCALAR_V3=3 never collides with STRATA_PF_MOE_WS");

    // Dedicated STRATA_PF_MOE_WS=1 works independently without touching v3/v4 mode
    set_env_var("STRATA_PF_MOE_KSCALAR_V3", nullptr);
    set_env_var("STRATA_PF_MOE_WS", "1");
    reset_moe_kqp_marlin_env_for_tests();
    CHECK(pf_moe_ws_enabled() && pf_moe_kscalar_v3_mode() == 0 && !pf_moe_kscalar_v4_enabled(),
          "STRATA_PF_MOE_WS=1 enabled cleanly with v3/v4 mode untouched");

    set_env_var("STRATA_PF_MOE_WS", "0");
    reset_moe_kqp_marlin_env_for_tests();
    CHECK(!pf_moe_ws_enabled(), "STRATA_PF_MOE_WS=0 disables cleanly");

    set_env_var("STRATA_PF_MOE_WS", nullptr);
    reset_moe_kqp_marlin_env_for_tests();

    // Reinforce Slice 1 sm86_l2_policy Normal missProp invariant
    Sm86L2PolicyInput sm86_in{};
    sm86_in.req_kib = 3584;
    sm86_in.l2_cache_bytes = int64_t(6) << 20;
    sm86_in.max_persist_bytes = 4325376ll;
    sm86_in.max_window_bytes = 134213632ll;
    sm86_in.target_bytes = size_t(7) << 20;
    sm86_in.cc_major = 8;
    sm86_in.cc_minor = 6;
    const auto sm86_p = plan_sm86_l2_persistence(sm86_in);
    CHECK(sm86_p.enabled && sm86_p.miss_prop == Sm86L2AccessProp::kNormal,
          "sm86_l2_policy plan enforces miss_prop == Normal");

    std::printf("[PASS] test_pf_moe_ws_env_isolation\n");
}

}  // namespace

int main() {
    test_l2_hot_arena_env_and_arch_guards();
    test_l2_hot_arena_greedy_packing_8_10_11_12L();
    test_pf_moe_ws_env_isolation();

    if (g_fail != 0) {
        std::fprintf(stderr, "agx_l2_hot_arena_test: %d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("agx_l2_hot_arena_test: ALL PASS\n");
    return 0;
}
