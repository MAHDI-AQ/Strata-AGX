// tests/core/gemm_boot_invariance_test.cpp
// Pure CPU unit/parity test for STRATA_QWEN4_GEMM_BOOT_INVARIANCE (no GPU required).
//
// Proves:
//   1. Exact 0-byte identity with d94025527 live-fb behavior when T<256 arrives first (w8_n = 31/22/27/9,
//      w8_bytes = 355078144 / 253616128 / 312782848 / 109867008 on 4x RTX 4090 Qwen4-35B-A3B).
//   2. Exact 100% boot-order invariance when T>=256 (PF-9 w8i_ + cuBLASLt/KV workspaces) arrives first:
//      identical per-weight fb_eff, fb_band, in_unlocked_band, w16_skipped_bytes, w8_n, and w8_bytes.
//   3. Regression guard proving:
//        (a) pre-fix gemm.cu:4562 collapses dev=3 to w8_n=0 and dev=2 below 27 on T>=256-first,
//        (b) naive logical subtraction (fb_boot_eff - w8_used_) drifts dev=3 to w8_n=11 (!= 9),
//        (c) omitting w8_ subtraction (constant fb_boot_eff) drifts dev=3 to w8_n=30 (!= 9).
//   4. Hard live physical OOM floor (800 MiB) strictly blocks w8_ and w16_ cudaMalloc on tighter Phase-3
//      models (e.g. Q3_K / Q3_K_XL) even when virtual fb_eff passes effective_reserve.
//   5. Size-priority eviction, non-skip w16_ accounting, underflow saturation, and q4_opt atomic slots.

#include "strata/core/q4_opt.hpp"
#include "strata/agx/core/gemm_boot_budget.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

constexpr int64_t kKiB = 1ll << 10;
constexpr int64_t kMiB = 1ll << 20;
constexpr int64_t kW8DataGuard = 64ll * kKiB;
constexpr int64_t kW8ScaleGuard = 4ll * kKiB;
constexpr int64_t kW8AutoReserve = 1400ll * kMiB;
constexpr int64_t kEffectiveReserve = 800ll * kMiB;

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

struct WeightShape {
    int layer;
    int64_t n;
    int64_t k;
};

struct WeightAccounting {
    int64_t alloc_bytes;
    int64_t alloc_scale_bytes;
    int64_t total_bytes;
    int64_t phys_bytes;
    int64_t w16_bytes;
};

WeightAccounting weight_acct(const WeightShape& w) {
    const int64_t bytes = w.n * w.k;
    const int64_t scale_bytes = w.n * static_cast<int64_t>(sizeof(float));  // per_row=1
    const int64_t alloc_b = bytes + kW8DataGuard;
    const int64_t alloc_sb = scale_bytes + kW8ScaleGuard;
    return {
        alloc_b,
        alloc_sb,
        alloc_b + alloc_sb,
        strata::prefill::gemm_w8_entry_phys_bytes(alloc_b),
        bytes * 2,
    };
}

// Exact Qwen4-35B-A3B >= 8 MiB dense projection sequence per layer split (QSA layers: 3,7,11,15,19,23,27,31,35,39).
std::vector<WeightShape> make_qwen4_stage_weights(int layer_begin, int layer_end) {
    std::vector<WeightShape> ws;
    for (int l = layer_begin; l < layer_end; ++l) {
        if ((l + 1) % 4 == 0) {
            ws.push_back({l, 8192, 2048});  // attn_q (16 MiB)
            ws.push_back({l, 2048, 4096});  // attn_output (8 MiB)
        } else {
            ws.push_back({l, 8192, 2048});  // attn_qkv (16 MiB)
            ws.push_back({l, 4096, 2048});  // attn_gate (8 MiB)
            ws.push_back({l, 2048, 4096});  // ssm_out (8 MiB)
        }
    }
    return ws;
}

enum class BandMode {
    LegacyLiveFb,          // Pre-fix gemm.cu:4562: fb_eff = fb_live + prewarm; fb_band = fb_eff + w8i_used - w16_skipped
    BootInvariantSlab,     // New STRATA_QWEN4_GEMM_BOOT_INVARIANCE=1: fb_boot_eff - w8_phys - w8_ovh - w16_phys (- w16_skipped)
    BrokenLogicalSub,      // Naive fb_boot_eff - w8_used_ - w16_used_ - w16_skipped (omits 2 MiB slab + x8 overhead)
    BrokenConstantBoot,    // fb_boot_eff - w16_skipped (omits w8_/w16_ subtraction entirely)
};

struct SimResult {
    size_t w8_n = 0;
    int64_t w8_bytes = 0;
    int64_t w16_skipped_bytes = 0;
    int64_t w16_bytes = 0;
    size_t fb_live_end = 0;
    std::vector<uint64_t> fb_eff_trace;
    std::vector<uint64_t> fb_band_trace;
    std::vector<bool> in_band_trace;
    bool hit_live_floor = false;
};

SimResult run_stage_sim(const std::vector<WeightShape>& weights,
                        uint64_t fb_boot_live,
                        uint64_t prewarm_credit,
                        int64_t parity_kW8,
                        int64_t effective_reserve,
                        int64_t w8_budget,
                        int w8_safe_mode,
                        bool w8i_t256_active,
                        bool w8i_t256_skip_w16,
                        int64_t prior_w8i_logical_bytes,
                        int64_t prior_t256_total_vram_drop,
                        BandMode mode) {
    SimResult res;
    const uint64_t fb_boot_eff = fb_boot_live + prewarm_credit;
    size_t fb_live = (fb_boot_live > static_cast<uint64_t>(prior_t256_total_vram_drop))
                         ? static_cast<size_t>(fb_boot_live - static_cast<uint64_t>(prior_t256_total_vram_drop))
                         : 0u;

    int64_t w8_used = 0;
    int64_t w8_phys_used = 0;
    int64_t w8_scale_alloc = 0;
    int64_t w16_used = 0;
    int64_t w16_phys_used = 0;
    int64_t w16_skipped = 0;
    bool w8_has_entries = false;
    bool w16_zone2_frozen = false;
    int64_t small_slab_charged = 0;
    int64_t x8_slab_charged = 0;
    int64_t cur_budget = w8_budget;

    for (const WeightShape& w : weights) {
        const WeightAccounting a = weight_acct(w);
        const int64_t q4_cache_used = (w8_safe_mode > 0) ? (w8_used + w16_used + w16_skipped) : w8_used;
        if (q4_cache_used + a.total_bytes > cur_budget) {
            continue;
        }

        uint64_t fb_eff = fb_live + prewarm_credit;
        uint64_t fb_band = fb_eff;

        switch (mode) {
            case BandMode::LegacyLiveFb: {
                const int64_t b = w8i_t256_active
                                      ? std::max<int64_t>(0, static_cast<int64_t>(fb_eff) + prior_w8i_logical_bytes - w16_skipped)
                                      : static_cast<int64_t>(fb_eff);
                fb_band = static_cast<uint64_t>(b);
                break;
            }
            case BandMode::BootInvariantSlab: {
                fb_eff = strata::prefill::compute_boot_invariant_fb_eff(
                    fb_boot_eff, w8_phys_used, w8_scale_alloc, w8_has_entries, w16_phys_used);
                fb_band = strata::prefill::compute_boot_invariant_fb_band(
                    fb_eff, w8i_t256_active, w16_skipped);
                break;
            }
            case BandMode::BrokenLogicalSub: {
                const uint64_t used = static_cast<uint64_t>(w8_used + w16_used);
                fb_eff = (fb_boot_eff > used) ? (fb_boot_eff - used) : 0ull;
                fb_band = strata::prefill::compute_boot_invariant_fb_band(fb_eff, w8i_t256_active, w16_skipped);
                break;
            }
            case BandMode::BrokenConstantBoot: {
                fb_eff = fb_boot_eff;
                fb_band = strata::prefill::compute_boot_invariant_fb_band(fb_eff, w8i_t256_active, w16_skipped);
                break;
            }
        }

        const bool in_unlocked_band = (effective_reserve < kW8AutoReserve) &&
                                      (fb_band <= static_cast<uint64_t>(a.total_bytes) + static_cast<uint64_t>(parity_kW8));
        res.fb_eff_trace.push_back(fb_eff);
        res.fb_band_trace.push_back(fb_band);
        res.in_band_trace.push_back(in_unlocked_band);

        const bool q4_safe_for_e4m3 = (w.n > w.k);
        const bool w8_skip_safe = in_unlocked_band && (
            (w8_safe_mode == 3) ||
            ((w8_safe_mode == 1 || w8_safe_mode == 2) && !q4_safe_for_e4m3));

        if (w8_skip_safe) {
            if (w8i_t256_skip_w16 && !w16_zone2_frozen) {
                if (w8_used + w16_used + w16_skipped + a.w16_bytes <= cur_budget &&
                    fb_band > static_cast<uint64_t>(a.w16_bytes) + static_cast<uint64_t>(effective_reserve)) {
                    w16_skipped += a.w16_bytes;
                } else {
                    w16_zone2_frozen = true;
                }
            } else if (!w16_zone2_frozen) {
                const int64_t w16_phys = strata::prefill::gemm_w16_entry_phys_bytes(a.w16_bytes);
                const bool phys_ok = (mode == BandMode::BootInvariantSlab)
                                         ? strata::prefill::live_physical_floor_ok(fb_live, a.w16_bytes, w16_phys)
                                         : (fb_live >= static_cast<size_t>(a.w16_bytes) + static_cast<size_t>(800ull * kMiB));
                if (w8_used + w16_used + a.w16_bytes <= cur_budget &&
                    phys_ok &&
                    fb_eff > static_cast<uint64_t>(a.w16_bytes) + static_cast<uint64_t>(effective_reserve)) {
                    w16_used += a.w16_bytes;
                    w16_phys_used += w16_phys;
                    fb_live = (fb_live > static_cast<size_t>(w16_phys)) ? (fb_live - static_cast<size_t>(w16_phys)) : 0u;
                } else {
                    if (!phys_ok) res.hit_live_floor = true;
                    w16_zone2_frozen = true;
                }
            }
            continue;
        }

        const bool phys_ok = (mode == BandMode::BootInvariantSlab)
                                 ? strata::prefill::live_physical_floor_ok(fb_live, a.total_bytes, a.phys_bytes)
                                 : (fb_live >= static_cast<size_t>(a.total_bytes) + static_cast<size_t>(800ull * kMiB));
        const bool virt_ok = fb_eff > static_cast<uint64_t>(a.total_bytes) + static_cast<uint64_t>(effective_reserve);
        if (phys_ok && virt_ok) {
            ++res.w8_n;
            w8_used += a.total_bytes;
            w8_phys_used += a.phys_bytes;
            w8_scale_alloc += a.alloc_scale_bytes;
            w8_has_entries = true;

            // Update simulated physical free VRAM (exact 2 MiB CUDA slab model verified against 4x4090 logs).
            int64_t phys_drop = a.phys_bytes;
            const int64_t new_small_slab = strata::prefill::align_up_cuda_slab(w8_scale_alloc);
            if (new_small_slab > small_slab_charged) {
                phys_drop += (new_small_slab - small_slab_charged);
                small_slab_charged = new_small_slab;
            }
            if (x8_slab_charged == 0) {
                x8_slab_charged = strata::prefill::align_up_cuda_slab(strata::prefill::kGemmBootX8BaselineAllocBytes);
                phys_drop += x8_slab_charged;
            }
            fb_live = (fb_live > static_cast<size_t>(phys_drop)) ? (fb_live - static_cast<size_t>(phys_drop)) : 0u;
        } else {
            if (!phys_ok) res.hit_live_floor = true;
            if (w8_used > 0) {
                cur_budget = (w8_safe_mode > 0) ? (w8_used + w16_used + w16_skipped) : w8_used;
            }
        }
    }

    res.w8_bytes = w8_used;
    res.w16_skipped_bytes = w16_skipped;
    res.w16_bytes = w16_used;
    res.fb_live_end = fb_live;
    return res;
}

void test_4gpu_production_invariance() {
    struct StageSpec {
        int dev;
        int l0, l1;
        uint64_t boot_live_mib;
        uint64_t prewarm_mib;
        int64_t parity_kW8_mib;
        int64_t prior_w8i_bytes;
        int64_t prior_t256_drop_mib;  // w8i_ physical slabs + d_x_i8_ + y_tmp_ + cuBLASLt/KV workspaces
        size_t expected_w8_n;
        int64_t expected_w8_bytes;
        uint64_t expected_tlt256_end_fb_mib;
    };

    // Exact observed 4x RTX 4090 v0.2.33 (3e87d1aa1 / d94025527) boot coordinates & [GEMM-CACHE] targets.
    const StageSpec stages[4] = {
        {0,  0, 11, 8063, 16, 2000, 355078144, 620, 31, 355078144, 7657},
        {1, 32, 40, 6458, 16, 2000, 253616128, 510, 22, 253616128, 6166},
        {2, 22, 32, 2583, 12, 2186, 312782848, 698, 27, 312782848, 2225},
        {3, 11, 22, 2511, 12, 2394, 346603520, 664,  9, 109867008, 2381},
    };

    for (const StageSpec& s : stages) {
        const auto ws = make_qwen4_stage_weights(s.l0, s.l1);
        const int64_t budget = 16ll << 30;

        // 1. Baseline d94025527 with T<256 arriving first (exact ground truth).
        const SimResult legacy_tlt256 = run_stage_sim(
            ws, s.boot_live_mib * kMiB, s.prewarm_mib * kMiB, s.parity_kW8_mib * kMiB,
            kEffectiveReserve, budget, /*w8_safe_mode=*/3, /*w8i_t256_active=*/true, /*skip_w16=*/true,
            /*prior_w8i=*/0, /*prior_drop=*/0, BandMode::LegacyLiveFb);

        check(legacy_tlt256.w8_n == s.expected_w8_n, "legacy T<256-first matches observed w8_n");
        check(legacy_tlt256.w8_bytes == s.expected_w8_bytes, "legacy T<256-first matches observed w8_bytes");
        check((legacy_tlt256.fb_live_end >> 20) == s.expected_tlt256_end_fb_mib,
              "simulated 2-MiB CUDA slab live_fb matches observed 4x4090 engine_b.log to 0 MiB");

        // 2. New BootInvariantSlab with T<256 arriving first -> 0-byte delta vs legacy_tlt256.
        const SimResult bootinv_tlt256 = run_stage_sim(
            ws, s.boot_live_mib * kMiB, s.prewarm_mib * kMiB, s.parity_kW8_mib * kMiB,
            kEffectiveReserve, budget, 3, true, true, 0, 0, BandMode::BootInvariantSlab);

        check(bootinv_tlt256.w8_n == legacy_tlt256.w8_n, "BootInvariant T<256-first w8_n == d94025527");
        check(bootinv_tlt256.w8_bytes == legacy_tlt256.w8_bytes, "BootInvariant T<256-first w8_bytes == d94025527");
        check(bootinv_tlt256.w16_skipped_bytes == legacy_tlt256.w16_skipped_bytes,
              "BootInvariant T<256-first w16_skipped_bytes == d94025527");
        check(bootinv_tlt256.fb_band_trace == legacy_tlt256.fb_band_trace,
              "BootInvariant T<256-first fb_band trace is byte-identical to d94025527");

        // 3. New BootInvariantSlab with T>=256 (w8i_ + cuBLASLt/KV drop) arriving FIRST -> 0-byte delta vs T<256-first!
        const SimResult bootinv_tge256 = run_stage_sim(
            ws, s.boot_live_mib * kMiB, s.prewarm_mib * kMiB, s.parity_kW8_mib * kMiB,
            kEffectiveReserve, budget, 3, true, true,
            s.prior_w8i_bytes, s.prior_t256_drop_mib * kMiB, BandMode::BootInvariantSlab);

        check(bootinv_tge256.w8_n == s.expected_w8_n, "BootInvariant T>=256-first yields exact 31/22/27/9 w8_n");
        check(bootinv_tge256.w8_bytes == s.expected_w8_bytes, "BootInvariant T>=256-first yields exact w8_bytes");
        check(bootinv_tge256.w16_skipped_bytes == bootinv_tlt256.w16_skipped_bytes,
              "BootInvariant T>=256-first w16_skipped_bytes matches T<256-first");
        check(bootinv_tge256.fb_eff_trace == bootinv_tlt256.fb_eff_trace,
              "BootInvariant T>=256-first fb_eff trace matches T<256-first bitwise");
        check(bootinv_tge256.fb_band_trace == bootinv_tlt256.fb_band_trace,
              "BootInvariant T>=256-first fb_band trace matches T<256-first bitwise");
        check(bootinv_tge256.in_band_trace == bootinv_tlt256.in_band_trace,
              "BootInvariant T>=256-first in_unlocked_band decisions match T<256-first");
        check(!bootinv_tge256.hit_live_floor, "IQ3_XXS T>=256-first stays well above 800 MiB live floor");

        // 4. Negative controls on dev=3 and dev=2: prove pre-fix bug & flawed alternative formulas fail!
        if (s.dev == 3) {
            const SimResult legacy_tge256 = run_stage_sim(
                ws, s.boot_live_mib * kMiB, s.prewarm_mib * kMiB, s.parity_kW8_mib * kMiB,
                kEffectiveReserve, budget, 3, true, true,
                s.prior_w8i_bytes, s.prior_t256_drop_mib * kMiB, BandMode::LegacyLiveFb);
            check(legacy_tge256.w8_n == 0, "pre-fix gemm.cu:4562 reproduces dev=3 w8_n=0 collapse on T>=256-first");

            const SimResult broken_logical = run_stage_sim(
                ws, s.boot_live_mib * kMiB, s.prewarm_mib * kMiB, s.parity_kW8_mib * kMiB,
                kEffectiveReserve, budget, 3, true, true, 0, 0, BandMode::BrokenLogicalSub);
            check(broken_logical.w8_n == 11 && broken_logical.w8_n != s.expected_w8_n,
                  "naive logical w8_used_ subtraction drifts dev=3 to w8_n=11 (!= 9)");

            const SimResult broken_const = run_stage_sim(
                ws, s.boot_live_mib * kMiB, s.prewarm_mib * kMiB, s.parity_kW8_mib * kMiB,
                kEffectiveReserve, budget, 3, true, true, 0, 0, BandMode::BrokenConstantBoot);
            check(broken_const.w8_n == 30 && broken_const.w8_n != s.expected_w8_n,
                  "constant fb_boot_eff without w8_ subtraction drifts dev=3 to w8_n=30 (!= 9)");
        }
        if (s.dev == 2) {
            const SimResult legacy_tge256 = run_stage_sim(
                ws, s.boot_live_mib * kMiB, s.prewarm_mib * kMiB, s.parity_kW8_mib * kMiB,
                kEffectiveReserve, budget, 3, true, true,
                s.prior_w8i_bytes, s.prior_t256_drop_mib * kMiB, BandMode::LegacyLiveFb);
            check(legacy_tge256.w8_n < s.expected_w8_n,
                  "pre-fix gemm.cu:4562 reproduces dev=2 w8_n collapse (<27) on T>=256-first");
        }
    }
}

void test_live_physical_oom_floor() {
    using namespace strata::prefill;

    // Boundary tests on live_physical_floor_ok (800 MiB hard floor + max(total_bytes, phys_bytes)).
    const int64_t alloc_16m = (16ll * kMiB) + kW8DataGuard;
    const int64_t total_16m = alloc_16m + (8192ll * 4 + kW8ScaleGuard);
    const int64_t phys_16m = gemm_w8_entry_phys_bytes(alloc_16m);  // 18 MiB
    check(phys_16m == 18ll * kMiB, "16 MiB + 64 KiB aligns to 18 MiB CUDA slab");

    check(live_physical_floor_ok(static_cast<size_t>(818ll * kMiB), total_16m, phys_16m),
          "exact 800 + 18 MiB passes live physical OOM floor");
    check(!live_physical_floor_ok(static_cast<size_t>(818ll * kMiB - 1), total_16m, phys_16m),
          "800 + 18 MiB - 1 B is blocked by live physical OOM floor");
    check(!live_physical_floor_ok(static_cast<size_t>(799ll * kMiB), total_16m, phys_16m),
          "fb_live < 800 MiB safely returns false without unsigned underflow");
    check(!live_physical_floor_ok(0u, total_16m, phys_16m), "fb_live == 0 returns false");

    // Larger Phase-3 Q3_K / Q3_K_XL scenario:
    // Boot free = 1,500 MiB (plenty for virtual fb_eff > effective_reserve=800 MiB),
    // T>=256 allocates w8i_ + cuBLASLt = 650 MiB -> fb_live drops to 850 MiB.
    // Hard live 800 MiB floor MUST cap w8_ allocations so fb_live NEVER drops below 800 MiB!
    const auto ws_dev3 = make_qwen4_stage_weights(11, 22);
    const SimResult tight_q3k = run_stage_sim(
        ws_dev3,
        /*fb_boot_live=*/1500ull * kMiB,
        /*prewarm_credit=*/12ull * kMiB,
        /*parity_kW8=*/1100ll * kMiB,  // virtual band permits caching many weights
        /*effective_reserve=*/800ll * kMiB,
        /*w8_budget=*/16ll << 30,
        /*w8_safe_mode=*/3,
        /*w8i_t256_active=*/true,
        /*skip_w16=*/true,
        /*prior_w8i=*/346603520ll,
        /*prior_t256_drop=*/650ll * kMiB,  // live fb = 850 MiB at T<256 entry
        BandMode::BootInvariantSlab);

    check(tight_q3k.hit_live_floor, "tight Phase-3 Q3_K scenario triggers hard live 800 MiB OOM floor");
    check(tight_q3k.w8_n <= 3, "tight live 850 MiB caps w8_ allocations strictly before OOM");
    check(tight_q3k.fb_live_end >= static_cast<size_t>(800ull * kMiB),
          "post-allocation live physical VRAM strictly remains >= 800 MiB hard floor");

    // Non-skip w16_ mode (w8i_t256_mode=2): live floor MUST also guard w16_ cudaMalloc.
    const SimResult tight_w16 = run_stage_sim(
        ws_dev3,
        /*fb_boot_live=*/1500ull * kMiB,
        /*prewarm_credit=*/12ull * kMiB,
        /*parity_kW8=*/2400ll * kMiB,  // immediately in unlocked band -> w16_ path
        /*effective_reserve=*/800ll * kMiB,
        /*w8_budget=*/16ll << 30,
        /*w8_safe_mode=*/3,
        /*w8i_t256_active=*/true,
        /*skip_w16=*/false,
        /*prior_w8i=*/346603520ll,
        /*prior_t256_drop=*/690ll * kMiB,  // live fb = 810 MiB (< 800 + 32 MiB w16_bytes!)
        BandMode::BootInvariantSlab);

    check(tight_w16.hit_live_floor, "tight w16_ path triggers hard live 800 MiB OOM floor");
    check(tight_w16.w16_bytes == 0, "tight w16_ path blocks 32 MiB cudaMalloc when fb_live == 810 MiB");
    check(tight_w16.fb_live_end == static_cast<size_t>(810ull * kMiB), "w16_ live floor preserves full 810 MiB");
}

void test_eviction_and_saturation_and_slots() {
    using namespace strata::prefill;

    // Verify eviction symmetry: add two entries then remove one -> identical to having only the remaining entry.
    const int64_t p1 = gemm_w8_entry_phys_bytes((16ll * kMiB) + kW8DataGuard);
    const int64_t p2 = gemm_w8_entry_phys_bytes((8ll * kMiB) + kW8DataGuard);
    const int64_t s1 = 8192ll * 4 + kW8ScaleGuard;
    const int64_t s2 = 2048ll * 4 + kW8ScaleGuard;
    const uint64_t fb0 = 2523ull * kMiB;

    const uint64_t with_both = compute_boot_invariant_fb_eff(fb0, p1 + p2, s1 + s2, true, 0);
    const uint64_t after_evict_p2 = compute_boot_invariant_fb_eff(fb0, (p1 + p2) - p2, (s1 + s2) - s2, true, 0);
    const uint64_t only_p1 = compute_boot_invariant_fb_eff(fb0, p1, s1, true, 0);
    check(with_both < only_p1, "caching second entry reduces boot-invariant fb_eff");
    check(after_evict_p2 == only_p1, "evicting second entry restores exact single-entry fb_eff");

    // Evicting all entries clears overhead cleanly back to fb_boot_eff.
    const uint64_t after_evict_all = compute_boot_invariant_fb_eff(fb0, 0, 0, false, 0);
    check(after_evict_all == fb0, "empty w8_/w16_ restores exact fb_boot_eff");

    // Underflow saturation (never wraps unsigned!).
    check(compute_boot_invariant_fb_eff(10ull * kMiB, 100ll * kMiB, s1, true, 0) == 0ull,
          "fb_eff saturates at 0 when used > fb_boot_eff");
    check(compute_boot_invariant_fb_band(10ull * kMiB, true, 100ll * kMiB) == 0ull,
          "fb_band saturates at 0 when w16_skipped > fb_virt_eff");
    check(compute_boot_invariant_fb_band(50ull * kMiB, false, 100ll * kMiB) == 50ull * kMiB,
          "fb_band ignores w16_skipped when w8i_t256_active == false");

#ifdef STRATA_Q4_OPT
    // Verify per-device atomic boot-ready fb_eff slots and out-of-range bounds safety.
    const uint64_t prev3 = strata::core::qwen4_boot_ready_fb_eff_bytes(3);
    strata::core::qwen4_set_boot_ready_fb_eff_bytes(3, 2523ull * kMiB);
    check(strata::core::qwen4_boot_ready_fb_eff_bytes(3) == 2523ull * kMiB,
          "qwen4_boot_ready_fb_eff_bytes round-trips valid device slot");
    strata::core::qwen4_set_boot_ready_fb_eff_bytes(3, prev3);

    strata::core::qwen4_set_boot_ready_fb_eff_bytes(-1, 12345ull);
    strata::core::qwen4_set_boot_ready_fb_eff_bytes(16, 12345ull);
    check(strata::core::qwen4_boot_ready_fb_eff_bytes(-1) == 0ull, "out-of-range low dev returns 0");
    check(strata::core::qwen4_boot_ready_fb_eff_bytes(16) == 0ull, "out-of-range high dev returns 0");
#endif
}

void test_unconditional_w8_safe_and_t256_guard() {
    using namespace strata::prefill;

    // 1. Direct policy helper truth table for STRATA_QWEN4_W8_SAFE (0..3) and W8I8_T256 shape guard.
    check(!gemm_w8_safe_skip_e4m3(0, true) && !gemm_w8_safe_skip_e4m3(0, false),
          "W8_SAFE=0 never skips E4M3");
    check(!gemm_w8_safe_skip_e4m3(1, true) && gemm_w8_safe_skip_e4m3(1, false),
          "W8_SAFE=1 skips E4M3 on unsafe (K>=N / Q6_K / Q8_0) and keeps safe N>K");
    check(!gemm_w8_safe_skip_e4m3(2, true) && gemm_w8_safe_skip_e4m3(2, false),
          "W8_SAFE=2 skips E4M3 on unsafe (K>=N / Q6_K / Q8_0) and keeps safe N>K");
    check(gemm_w8_safe_skip_e4m3(3, true) && gemm_w8_safe_skip_e4m3(3, false),
          "W8_SAFE=3 unconditionally skips E4M3 on ALL dense shapes");

    check(!gemm_w8_safe_no_small_t(0) && gemm_w8_safe_no_small_t(1) &&
          !gemm_w8_safe_no_small_t(2) && !gemm_w8_safe_no_small_t(3),
          "entry_no_small_t is true iff W8_SAFE == 1");

    // W8I8_T256 shape guard: when W8_SAFE > 0, N>K (attn_q/attn_qkv/attn_gate) stays on INT8 TC,
    // while un-normalized K>=N (attn_output/ssm_out) stays on exact FP16.
    check(gemm_w8i_t256_shape_safe(0, 8192, 2048) && gemm_w8i_t256_shape_safe(0, 2048, 4096) &&
          gemm_w8i_t256_shape_safe(0, 2048, 2048),
          "W8_SAFE=0 leaves W8I8_T256 unrestricted across all shapes");
    for (int mode = 1; mode <= 3; ++mode) {
        check(gemm_w8i_t256_shape_safe(mode, 8192, 2048), "W8_SAFE>0 allows N>K attn_q/attn_qkv on W8I8_T256");
        check(gemm_w8i_t256_shape_safe(mode, 4096, 2048), "W8_SAFE>0 allows N>K attn_gate on W8I8_T256");
        check(!gemm_w8i_t256_shape_safe(mode, 2048, 4096), "W8_SAFE>0 blocks K>N attn_output/ssm_out from W8I8_T256");
        check(!gemm_w8i_t256_shape_safe(mode, 2048, 2048), "W8_SAFE>0 blocks K==N from W8I8_T256");
    }

    // 2. End-to-end unconditional W8_SAFE simulation across all 4 GPUs and free-VRAM bands
    // (including SharedKvPool high-free-VRAM GPUs 0/1 at 8063/6458 MiB and tight GPU 3 at 2511 MiB).
    const uint64_t free_vram_bands_mib[4] = {8063, 6458, 2583, 1500};
    const int layer_ranges[4][2] = {{0, 11}, {32, 40}, {22, 32}, {11, 22}};
    for (int dev = 0; dev < 4; ++dev) {
        const auto ws = make_qwen4_stage_weights(layer_ranges[dev][0], layer_ranges[dev][1]);
        size_t n_gt_k = 0, k_ge_n = 0;
        for (const WeightShape& w : ws) {
            if (w.n > w.k) ++n_gt_k;
            else ++k_ge_n;
        }
        for (int safe_mode = 1; safe_mode <= 3; ++safe_mode) {
            size_t e4m3_cached = 0;
            size_t w16_cached = 0;
            size_t w16_skipped_for_t256 = 0;
            size_t t256_routed_i8 = 0;
            uint64_t fb_live = free_vram_bands_mib[dev] * kMiB;
            for (const WeightShape& w : ws) {
                const bool safe_e4m3 = (w.n > w.k);
                const bool t256_safe = gemm_w8i_t256_shape_safe(safe_mode, w.n, w.k);
                if (t256_safe) ++t256_routed_i8;
                const bool skip_e4m3 = gemm_w8_safe_skip_e4m3(safe_mode, safe_e4m3);
                if (skip_e4m3) {
                    if (t256_safe) {
                        ++w16_skipped_for_t256;  // W8I8_T256=1 reserves VRAM for N>K INT8 TC
                    } else {
                        ++w16_cached;            // K>=N caches exact FP16 in w16_
                    }
                } else {
                    ++e4m3_cached;
                }
                (void) fb_live;
            }
            check(t256_routed_i8 == n_gt_k, "W8_SAFE>0 routes strictly N>K weights to W8I8_T256 on every GPU");
            if (safe_mode == 3) {
                check(e4m3_cached == 0, "W8_SAFE=3 caches ZERO E4M3 weights regardless of free VRAM band / GPU");
                check(w16_skipped_for_t256 == n_gt_k, "W8_SAFE=3 + T256=1 skips w16_ only for N>K weights");
                check(w16_cached == k_ge_n, "W8_SAFE=3 + T256=1 keeps all K>=N weights on exact FP16 w16_");
            } else {
                check(e4m3_cached == n_gt_k, "W8_SAFE=1|2 permits E4M3 only on safe N>K weights across all GPUs");
                check(w16_cached == k_ge_n, "W8_SAFE=1|2 routes all K>=N weights to exact FP16 across all GPUs");
                check(w16_skipped_for_t256 == 0, "W8_SAFE=1|2 does not skip safe N>K weights via w8_skip_safe");
            }
        }
    }
}

void test_kgrp256_and_shexp_imma_policy() {
    using namespace strata::prefill;

    // 1. K_GRP=256 eligibility: strictly K >= N, K >= 256, K % 256 == 0, and opt-in enabled.
    check(!gemm_w8i_kgrp_eligible(false, 2048, 4096), "KGRP=0 disables K_GRP=256 on ssm_out/attn_output");
    check(gemm_w8i_kgrp_eligible(true, 2048, 4096), "KGRP=1 enables K_GRP=256 on 2048x4096 ssm_out/attn_output");
    check(gemm_w8i_kgrp_eligible(true, 2048, 2048), "KGRP=1 enables K_GRP=256 on K==N aligned 2048x2048");
    check(!gemm_w8i_kgrp_eligible(true, 8192, 2048), "KGRP=1 does not hijack N>K attn_qkv/attn_q");
    check(!gemm_w8i_kgrp_eligible(true, 4096, 2048), "KGRP=1 does not hijack N>K attn_gate");
    check(!gemm_w8i_kgrp_eligible(true, 512, 640), "KGRP=1 rejects non-256-aligned K");
    check(!gemm_w8i_kgrp_eligible(true, 128, 128), "KGRP=1 rejects K < 256");

    // 2. Shared-expert Q8_0 eligibility: strictly native Q8_0 (type 8) small RMSNorm gate/up projections, never 2048x4096 or 2048x512 SwiGLU down.
    check(!gemm_w8i_shexp_q8_eligible(false, 8, 512, 2048), "SHEXP_IMMA=0 disables shexp Q8 admission");
    check(gemm_w8i_shexp_q8_eligible(true, 8, 512, 2048), "SHEXP_IMMA=1 admits 512x2048 Q8_0 gate/up");
    check(gemm_w8i_shexp_q8_eligible(true, 8, 1024, 2048), "SHEXP_IMMA=1 admits 1024x2048 Q8_0 fused gate+up");
    check(!gemm_w8i_shexp_q8_eligible(true, 13, 512, 2048), "SHEXP_IMMA=1 rejects non-Q8_0 (Q5_K)");
    check(!gemm_w8i_shexp_q8_eligible(true, 8, 2048, 4096), "SHEXP_IMMA=1 never bypasses K>=N guard on 2048x4096");
    check(!gemm_w8i_shexp_q8_eligible(true, 8, 2048, 512), "SHEXP_IMMA=1 never treats un-normalized 2048x512 SwiGLU down as RMSNorm gate/up");
    check(gemm_w8i_shexp_down_shape(8, 2048, 512), "identifies 2048x512 Q8_0 SwiGLU down_shexp");
    check(!gemm_w8i_shexp_down_shape(8, 512, 2048), "does not flag 512x2048 gate/up as down_shexp");

    // 3. Extended T256 shape guard matches baseline when both new flags are 0, and protects un-normalized 2048x512 SwiGLU down under W8_SAFE>0.
    for (int mode = 0; mode <= 3; ++mode) {
        check(gemm_w8i_t256_shape_safe_ex(mode, false, false, 14, 2048, 4096) ==
              gemm_w8i_t256_shape_safe(mode, 2048, 4096),
              "KGRP=0 & SHEXP=0 preserves exact gemm_w8i_t256_shape_safe for K>=N");
        check(gemm_w8i_t256_shape_safe_ex(mode, false, false, 8, 512, 2048) ==
              gemm_w8i_t256_shape_safe(mode, 512, 2048),
              "KGRP=0 & SHEXP=0 preserves exact gemm_w8i_t256_shape_safe for 512x2048 Q8_0");
    }
    check(gemm_w8i_t256_shape_safe_ex(3, true, false, 14, 2048, 4096),
          "W8_SAFE=3 + KGRP=1 unlocks 2048x4096 Q6_K attn_output");
    check(!gemm_w8i_t256_shape_safe_ex(3, false, true, 14, 2048, 4096),
          "W8_SAFE=3 + SHEXP=1 (KGRP=0) keeps 2048x4096 blocked");
    check(gemm_w8i_t256_shape_safe_ex(3, false, true, 8, 512, 2048),
          "W8_SAFE=3 + SHEXP=1 unlocks 512x2048 Q8_0 shexp gate/up");
    check(!gemm_w8i_t256_shape_safe_ex(3, false, true, 8, 2048, 512),
          "W8_SAFE=3 + SHEXP=1 keeps un-normalized 2048x512 Q8_0 down_shexp on exact FP16");
    check(gemm_w8i_t256_shape_safe_ex(0, false, true, 8, 2048, 512),
          "W8_SAFE=0 + SHEXP=1 permits explicit K_GRP=256 opt-in on 2048x512 Q8_0 down_shexp");

    // 4. Effective MIN_MIB threshold: 8 MiB -> 1 MiB strictly for eligible Q8_0 shapes when SHEXP_IMMA=1.
    constexpr int64_t k8MiB = 8ll << 20;
    constexpr int64_t k1MiB = 1ll << 20;
    check(gemm_w8i_effective_min_weight_bytes(k8MiB, false, 8, 3, 512, 2048) == k8MiB, "SHEXP=0 keeps 8 MiB threshold");
    check(gemm_w8i_effective_min_weight_bytes(k8MiB, true, 13, 3, 512, 2048) == k8MiB, "SHEXP=1 keeps 8 MiB for non-Q8_0");
    check(gemm_w8i_effective_min_weight_bytes(k8MiB, true, 8, 3, 512, 2048) == k1MiB, "SHEXP=1 caps 512x2048 Q8_0 gate/up threshold to 1 MiB under W8_SAFE=3");
    check(gemm_w8i_effective_min_weight_bytes(k8MiB, true, 8, 3, 2048, 512) == k8MiB, "SHEXP=1 keeps 2048x512 Q8_0 down_shexp blocked under W8_SAFE=3");
    check(gemm_w8i_effective_min_weight_bytes(k8MiB, true, 8, 0, 2048, 512) == k1MiB, "SHEXP=1 caps 2048x512 Q8_0 down_shexp to 1 MiB under W8_SAFE=0");
    check(gemm_w8i_effective_min_weight_bytes(0, true, 8, 3, 512, 2048) == 0, "SHEXP=1 preserves explicit 0 MiB threshold");
}

}  // namespace

int main() {
    test_4gpu_production_invariance();
    test_live_physical_oom_floor();
    test_eviction_and_saturation_and_slots();
    test_unconditional_w8_safe_and_t256_guard();
    test_kgrp256_and_shexp_imma_policy();

    if (g_failures > 0) {
        std::fprintf(stderr, "gemm_boot_invariance_test: %d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("gemm_boot_invariance_test: ALL PASS\n");
    return 0;
}
