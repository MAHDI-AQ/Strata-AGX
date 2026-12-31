// src/agx/tests/agx_ple_uva_unit_test.cpp
// PLE UVA unit & solo-GPU (`<= 1 GiB`) verification suite:
//   1. `ple_vram_requested_live()` immune to early `env()` singleton freeze.
//   2. Linux 2 MiB-aligned RW anonymous THP loader (`ple_try_upgrade_mmap_to_anon_agx` &
//      `ple_try_upgrade_ram_to_anon_agx`) + `ple_prepare_table_uva_writable_agx` (`0 EINVAL`, `subpage=0`).
//   3. `STRATA_PLE_VRAM_PER_GPU_MIB_LIST` parser (`"3072,1536,1028,3072"`, `"2560,0,1028,2580"`) &
//      `>= 350 MiB` hard reserve floor (`STRATA_PLE_VRAM_RESERVE_MIB`).
//   4. Non-power-of-two `PleFastDiv32` 4-way set bijection & GPU gather `0-ULP` (`memcmp == 0`) parity
//      with 16B `ld.global.cs.v4.u32` streaming loads.
//   5. Live end-to-end promotion install (`maybe_install_promoted`) proving `promoted > 0`!

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/ple_sharded_compressed.hpp"
#include "strata/agx/ple_vram_cache.hpp"
#include "strata/kernels/ngram.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

int g_fail = 0;

void check_cond(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    }
}

void set_env_var(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t bias = ((u >> 16) & 1u) + 0x7fffu;
    return static_cast<uint16_t>((u + bias) >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

int main() {
    // ---- 1. Live env probe immune to early env() freeze ----
    {
        set_env_var("STRATA_PLE_VRAM_CACHE_MIB", nullptr);
        set_env_var("STRATA_PLE_VRAM_PER_GPU_MIB", nullptr);
        set_env_var("STRATA_PLE_VRAM_PER_GPU_MIB_LIST", nullptr);
        set_env_var("STRATA_PLE_VRAM_COMPACT", nullptr);
        strata::agx::reset_env_for_tests();
        strata::agx::reset_ple_vram_compact_for_tests();
        check_cond(!strata::agx::ple_vram_requested_live(), "unset env -> ple_vram_requested_live() == false");

        // Mutate env WITHOUT resetting cached env() singleton.
        set_env_var("STRATA_PLE_VRAM_PER_GPU_MIB_LIST", "2560,0,1028,2580");
        check_cond(strata::agx::ple_vram_requested_live(),
                   "live probe detects STRATA_PLE_VRAM_PER_GPU_MIB_LIST despite frozen env()");

        set_env_var("STRATA_PLE_VRAM_PER_GPU_MIB_LIST", "0,0,0,0");
        check_cond(!strata::agx::ple_vram_requested_live(),
                   "all-zero list -> ple_vram_requested_live() == false");

        set_env_var("STRATA_PLE_VRAM_PER_GPU_MIB_LIST", "auto:1350,auto:1800,auto:1350,auto:1350");
        check_cond(strata::agx::ple_vram_requested_live(),
                   "live probe detects auto:<reserve> list despite frozen env()");

        set_env_var("STRATA_PLE_VRAM_PER_GPU_MIB_LIST", nullptr);
        strata::agx::reset_env_for_tests();
        std::printf("[PASS] Live env probe immune to early env() freeze (incl. auto:<reserve>)\n");
    }

    // ---- 2. Asymmetric per-GPU MiB list parsing & >= 350 MiB safety floor ----
    {
        std::vector<uint64_t> caps;
        check_cond(strata::agx::ple_vram_parse_per_gpu_mib_list("3072,1536,1028,3072", caps), "parse 4-GPU list");
        check_cond(caps.size() == 4 && caps[0] == 3072 && caps[1] == 1536 && caps[2] == 1028 && caps[3] == 3072,
                   "4-GPU parsed values exact");

        check_cond(strata::agx::ple_vram_parse_per_gpu_mib_list("2560, 0, 1028, 2580", caps), "parse 3-GPU skip-1 list");
        check_cond(caps.size() == 4 && caps[0] == 2560 && caps[1] == 0 && caps[2] == 1028 && caps[3] == 2580,
                   "explicit 0 preserved for GPU1 skip");

        check_cond(!strata::agx::ple_vram_parse_per_gpu_mib_list("0,0,0", caps), "all-zero returns false");

        // `auto:<reserve>` + bare `auto` + mixed list parsing & warmup batch constant
        {
            std::vector<strata::agx::PleVramGpuBudgetSpec> specs;
            check_cond(strata::agx::ple_vram_parse_per_gpu_budget_specs(
                           "auto:1350, AUTO:1800, 0, auto, 2560", specs),
                       "parse mixed auto:<reserve> list");
            check_cond(specs.size() == 5 &&
                       specs[0].is_auto && specs[0].reserve_mib == 1350 && specs[0].active() &&
                       specs[1].is_auto && specs[1].reserve_mib == 1800 && specs[1].active() &&
                       !specs[2].is_auto && specs[2].cap_mib == 0 && !specs[2].active() &&
                       specs[3].is_auto && specs[3].reserve_mib == 0 && specs[3].active() &&
                       !specs[4].is_auto && specs[4].cap_mib == 2560 && specs[4].active(),
                       "mixed auto:<reserve> specs parsed accurately");
            check_cond(strata::agx::kPleVramPromoteMax == 1024u, "kPleVramPromoteMax bumped to 1024");
            check_cond(strata::agx::ple_vram_resolve_reserve_bytes(200) == (350ull << 20),
                       "auto:200 sub-floor clamped to 350 MiB");
            check_cond(strata::agx::ple_vram_resolve_reserve_bytes(1800) == (1800ull << 20),
                       "auto:1800 3F reserve honored");
        }

        // >= 350 MiB safety floor clamping
        check_cond(strata::agx::ple_vram_resolve_reserve_bytes(0) == (350ull << 20), "default reserve == 350 MiB");
        check_cond(strata::agx::ple_vram_resolve_reserve_bytes(256) == (350ull << 20), "sub-floor clamped to 350 MiB");
        check_cond(strata::agx::ple_vram_resolve_reserve_bytes(1600) == (1600ull << 20), "above-floor honored (1600 MiB)");

        // q4_lite 160M-row bijection check for non-pow2 budgets (3072, 1536, 1028, 2560, 2580 MiB)
        constexpr uint64_t kQ4Rows = 160003584ull;
        const uint64_t local4 = (kQ4Rows + 3ull) / 4ull;
        const uint32_t ns_3072 = strata::agx::ple_vram_select_n_sets(3072ull << 20, strata::agx::PleVramFormat::BF16, 128u, local4);
        const uint32_t ns_1536 = strata::agx::ple_vram_select_n_sets(1536ull << 20, strata::agx::PleVramFormat::BF16, 128u, local4);
        const uint32_t ns_1028 = strata::agx::ple_vram_select_n_sets(1028ull << 20, strata::agx::PleVramFormat::BF16, 128u, local4);
        const uint32_t ns_1040 = strata::agx::ple_vram_select_n_sets(1040ull << 20, strata::agx::PleVramFormat::BF16, 128u, local4);
        check_cond(ns_3072 > (1u << 21) && ((local4 - 1ull) / ns_3072) < 255ull, "3072 MiB non-pow2 bijective & >2M sets");
        check_cond(ns_1536 > (1u << 20) && ((local4 - 1ull) / ns_1536) < 255ull, "1536 MiB non-pow2 bijective & >1M sets");
        check_cond(ns_1028 == (1u << 20) && ((local4 - 1ull) / ns_1028) < 255ull, "1028 MiB exact 2^20 sets");
        check_cond(ns_1040 == (1u << 20) && ((local4 - 1ull) / ns_1040) < 255ull,
                   "1040 MiB (<=2% above 2^20) snaps to pow2 fast mask");
        std::printf("[PASS] Asymmetric caps & pow2 <=2%% snap (3072->%u, 1536->%u, 1028->%u, 1040->%u)\n",
                    ns_3072, ns_1536, ns_1028, ns_1040);

        // STRATA_PLE_EARLY_STAGE opt-in default=0 verification
        set_env_var("STRATA_PLE_EARLY_STAGE", nullptr);
        strata::agx::reset_env_for_tests();
        check_cond(!strata::agx::env().ple_early_stage, "STRATA_PLE_EARLY_STAGE defaults to 0");
        set_env_var("STRATA_PLE_EARLY_STAGE", "1");
        strata::agx::reset_env_for_tests();
        check_cond(strata::agx::env().ple_early_stage, "STRATA_PLE_EARLY_STAGE=1 enables early stage");
        set_env_var("STRATA_PLE_EARLY_STAGE", nullptr);
        strata::agx::reset_env_for_tests();
    }

    // ---- 3. Non-power-of-two PleVramShardDir exact bijection check ----
    {
        strata::agx::PleVramShardDir dir;
        constexpr uint32_t kNonPow2Sets = 17389u;  // prime non-power-of-two.
        constexpr uint64_t kLocalRows = 2000000ull;
        check_cond(dir.init_sets(kNonPow2Sets, kLocalRows, 1024ull), "PleVramShardDir non-pow2 init_sets");
        check_cond(!dir.is_pow2() && dir.n_sets() == kNonPow2Sets, "is_pow2 == false");
        for (uint32_t r : {0u, 1u, 17388u, 17389u, 17390u, 123456u, 1999999u}) {
            uint32_t s = 0u;
            uint8_t tag = 0u;
            dir.set_and_tag(r, s, tag);
            check_cond(s == (r % kNonPow2Sets) && tag == static_cast<uint8_t>(r / kNonPow2Sets),
                       "PleFastDiv32 set_and_tag exact match");
        }
        std::printf("[PASS] PleVramShardDir non-pow2 PleFastDiv32 exact bijection\n");
    }

    // ---- 3b. 64-Bucket Capacity-Proportional Weighted Sharding Exhaustive Bijection Proof ----
    {
        constexpr uint64_t kQ4Rows = 160003584ull;
        constexpr uint64_t kQ4BigramEnd = 80000128ull;
        // (a) 4x4090 with tight 512 MiB GPU2: [3584, 2560, 512, 3072] MiB
        {
            const std::vector<uint64_t> avail = {
                3584ull << 20, 2560ull << 20, 512ull << 20, 3072ull << 20
            };
            strata::agx::PleVramWeightedPlan plan{};
            check_cond(strata::agx::ple_vram_build_weighted_plan(avail, kQ4Rows, kQ4BigramEnd, plan),
                       "weighted plan 4x4090 tight 512 MiB");
            uint32_t wsum = 0;
            uint64_t rsum = 0, bsum = 0;
            for (uint32_t s = 0; s < 4u; ++s) {
                wsum += plan.shard_weight[s];
                rsum += plan.local_n_rows[s];
                bsum += plan.local_bigram_end[s];
                const uint32_t ns = strata::agx::ple_vram_select_n_sets(
                    avail[s], strata::agx::PleVramFormat::BF16, 128u, plan.local_n_rows[s]);
                check_cond(ns > 0u && ((plan.local_n_rows[s] - 1ull) / ns) < 255ull,
                           "every weighted 4x4090 shard (incl. 512 MiB!) passes exact 8-bit bijection");
            }
            check_cond(wsum == 64u && plan.shard_weight[0] == 24u && plan.shard_weight[1] == 17u &&
                       plan.shard_weight[2] == 3u && plan.shard_weight[3] == 20u,
                       "4x4090 proportional weights == [24,17,3,20] (sum=64)");
            check_cond(rsum == kQ4Rows && bsum == kQ4BigramEnd,
                       "4x4090 local_n_rows & local_bigram_end exact zero-gap partition");
        }
        // (b) Extreme tight 128 MiB GPU on 2-GPU split: [4096, 128] MiB
        {
            const std::vector<uint64_t> avail = {4096ull << 20, 128ull << 20};
            strata::agx::PleVramWeightedPlan plan{};
            check_cond(strata::agx::ple_vram_build_weighted_plan(avail, kQ4Rows, kQ4BigramEnd, plan),
                       "weighted plan extreme 128 MiB");
            for (uint32_t s = 0; s < 2u; ++s) {
                const uint32_t ns = strata::agx::ple_vram_select_n_sets(
                    avail[s], strata::agx::PleVramFormat::BF16, 128u, plan.local_n_rows[s]);
                check_cond(ns > 0u && ((plan.local_n_rows[s] - 1ull) / ns) < 255ull,
                           "128 MiB tight shard passes exact 8-bit bijection");
            }
        }
        // (c) Equal 4-GPU budgets smoothly reduce to interleaved r % 4
        {
            const std::vector<uint64_t> avail = {1024ull << 20, 1024ull << 20, 1024ull << 20, 1024ull << 20};
            strata::agx::PleVramWeightedPlan plan{};
            check_cond(strata::agx::ple_vram_build_weighted_plan(avail, kQ4Rows, kQ4BigramEnd, plan),
                       "weighted plan 4x equal");
            bool cyc_ok = true;
            for (uint32_t b = 0; b < 64u; ++b) {
                if (plan.bucket_shard[b] != static_cast<uint8_t>(b & 3u)) cyc_ok = false;
            }
            check_cond(cyc_ok, "equal 4-GPU weights reduce smoothly to interleaved r % 4");
        }
        // (d) Exhaustive round-trip bijection & prefix-preservation proof over 100,003 non-aligned rows
        {
            constexpr uint32_t kTestRows = 100003u;
            constexpr uint32_t kTestBg = 50007u;
            const std::vector<uint64_t> avail = {
                3584ull << 20, 2560ull << 20, 512ull << 20, 3072ull << 20
            };
            strata::agx::PleVramWeightedPlan plan{};
            check_cond(strata::agx::ple_vram_build_weighted_plan(avail, kTestRows, kTestBg, plan),
                       "weighted plan exhaustive 100003 rows");
            std::vector<std::vector<uint8_t>> seen(4);
            for (uint32_t s = 0; s < 4u; ++s) seen[s].assign(static_cast<size_t>(plan.local_n_rows[s]), 0u);
            bool bij_ok = true;
            for (uint32_t r = 0; r < kTestRows; ++r) {
                uint32_t sh = 99u, lrow = 0u;
                strata::agx::ple_vram_route_weighted(plan, r, sh, lrow);
                if (sh >= 4u || lrow >= plan.local_n_rows[sh] || seen[sh][lrow] != 0u) {
                    bij_ok = false;
                    break;
                }
                seen[sh][lrow] = 1u;
                const uint32_t back = strata::agx::ple_vram_unroute_weighted(plan, sh, lrow);
                const bool bg_in = (r < kTestBg);
                const bool bg_loc = (lrow < plan.local_bigram_end[sh]);
                if (back != r || bg_in != bg_loc) {
                    bij_ok = false;
                    break;
                }
            }
            for (uint32_t s = 0; s < 4u && bij_ok; ++s) {
                for (uint8_t v : seen[s]) {
                    if (v != 1u) { bij_ok = false; break; }
                }
            }
            check_cond(bij_ok, "100,003-row exhaustive 64-bucket weighted bijection + bigram_end exact");
        }
        // (e) Exact weighted-PLE 1-shard (3584 MiB) & 4-shard ([2560,1856,1792,256] / [2048,1408,1024,256])
        //     bijection + PleFastDiv32 boundary proof at full Qwen4-35B-A3B n_rows=160,003,584
        {
            const std::vector<std::vector<uint64_t>> plans = {
                {3584ull << 20},
                {2560ull << 20, 1856ull << 20, 1792ull << 20, 256ull << 20},
                {2048ull << 20, 1408ull << 20, 1024ull << 20, 256ull << 20},
            };
            for (const auto& avail : plans) {
                strata::agx::PleVramWeightedPlan plan{};
                check_cond(strata::agx::ple_vram_build_weighted_plan(avail, kQ4Rows, kQ4BigramEnd, plan),
                           "weighted-PLE plan build");
                const uint32_t ns_cnt = static_cast<uint32_t>(avail.size());
                uint64_t rsum = 0ull, bsum = 0ull;
                std::vector<uint32_t> shard_n_sets(ns_cnt, 0u);
                std::vector<strata::agx::PleFastDiv32> shard_div(ns_cnt);
                for (uint32_t s = 0u; s < ns_cnt; ++s) {
                    rsum += plan.local_n_rows[s];
                    bsum += plan.local_bigram_end[s];
                    const uint32_t ns = strata::agx::ple_vram_select_n_sets(
                        avail[s], strata::agx::PleVramFormat::BF16, 128u, plan.local_n_rows[s]);
                    check_cond(ns > 0u && ((plan.local_n_rows[s] - 1ull) / ns) < 255ull,
                               "weighted-PLE shard satisfies 8-bit quotient bijection (<255)");
                    shard_n_sets[s] = ns;
                    shard_div[s] = strata::agx::ple_make_fast_div32(ns);
                }
                check_cond(rsum == kQ4Rows && bsum == kQ4BigramEnd,
                           "weighted-PLE weighted partition sums exactly to n_rows & bigram_end");
                std::vector<uint32_t> probe_rows;
                for (uint32_t r = 0u; r < 512u; ++r) probe_rows.push_back(r);
                for (uint32_t d = 0u; d < 512u; ++d) probe_rows.push_back(static_cast<uint32_t>(kQ4BigramEnd - 256ull + d));
                for (uint32_t d = 0u; d < 512u; ++d) probe_rows.push_back(static_cast<uint32_t>(kQ4Rows - 512ull + d));
                for (uint64_t r = 0ull; r < kQ4Rows; r += 31337ull) probe_rows.push_back(static_cast<uint32_t>(r));
                bool boundary_ok = true;
                for (uint32_t r : probe_rows) {
                    uint32_t sh = 0u, lrow = r;
                    if (ns_cnt > 1u) {
                        strata::agx::ple_vram_route_weighted(plan, r, sh, lrow);
                        const uint32_t back = strata::agx::ple_vram_unroute_weighted(plan, sh, lrow);
                        if (back != r || sh >= ns_cnt || lrow >= plan.local_n_rows[sh]) {
                            boundary_ok = false;
                            break;
                        }
                    }
                    const uint32_t ns = shard_n_sets[sh];
                    uint32_t q = 0u, rem = 0u;
                    strata::agx::ple_fast_divmod32(lrow, shard_div[sh], q, rem);
                    if (q != (lrow / ns) || rem != (lrow % ns) || q >= 255u) {
                        boundary_ok = false;
                        break;
                    }
                }
                check_cond(boundary_ok, "weighted-PLE 1-shard & 4-shard PleFastDiv32 + weighted boundary bijection exact");
            }
        }
        std::printf("[PASS] 64-bucket capacity-proportional weighted sharding bijection (incl. 512 & 128 MiB + weighted-PLE plans!)\n");
    }

    // ---- 4. Linux --ple-io mmap & ram THP RW anon upgrade + prepare_uva_writable + GPU gather & promotion ----
    int n_dev = 0;
    const bool has_gpu = (cudaGetDeviceCount(&n_dev) == cudaSuccess && n_dev > 0);
    if (!has_gpu) {
        std::printf("[SKIP] GPU phase skipped (no CUDA device)\n");
        return g_fail == 0 ? 0 : 1;
    }
    check_cond(cudaSetDevice(0) == cudaSuccess, "cudaSetDevice(0)");

    constexpr uint64_t kRows = 32768ull;  // 32768 * 256 B = 8 MiB
    constexpr uint32_t kDim = 128u;
    constexpr uint64_t kTableBytes = kRows * kDim * 2ull;
    std::vector<uint16_t> ref_bf16(static_cast<size_t>(kRows * kDim));
    {
        std::mt19937 rng(777u);
        std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
        for (auto& v : ref_bf16) v = f32_to_bf16(dist(rng));
    }

#if !defined(_WIN32)
    {
        // Create temp file with 192-byte fake GGUF header + 8 MiB BF16 table (reproduces subpage=192).
        char tmpl[] = "/tmp/strata_agx_ple_XXXXXX";
        const int fd = ::mkstemp(tmpl);
        check_cond(fd >= 0, "mkstemp for ple mmap/ram upgrade test");
        if (fd >= 0) {
            constexpr uint64_t kHeaderOff = 192ull;
            std::vector<uint8_t> hdr(kHeaderOff, 0x5Au);
            const ssize_t w0 = ::write(fd, hdr.data(), hdr.size());
            const ssize_t w1 = ::write(fd, ref_bf16.data(), static_cast<size_t>(kTableBytes));
            ::close(fd);
            check_cond(w0 == static_cast<ssize_t>(kHeaderOff) && w1 == static_cast<ssize_t>(kTableBytes),
                       "write temp PLE file");

            // (a) Default unset -> ple_try_upgrade_mmap_to_anon_agx returns false (upstream-identical)
            set_env_var("STRATA_PLE_VRAM_PER_GPU_MIB_LIST", nullptr);
            set_env_var("STRATA_PLE_VRAM_PER_GPU_MIB", nullptr);
            set_env_var("STRATA_PLE_VRAM_CACHE_MIB", nullptr);
            strata::agx::reset_env_for_tests();
            uint8_t* anon_ptr = nullptr;
            size_t anon_len = 0;
            check_cond(!strata::agx::ple_try_upgrade_mmap_to_anon_agx(tmpl, kHeaderOff, kTableBytes, anon_ptr, anon_len),
                       "mmap upgrade stays OFF by default when STRATA_PLE_VRAM_* unset");

            // (b) Enabled via STRATA_PLE_VRAM_PER_GPU_MIB_LIST -> upgrades to 2 MiB-aligned RW anon THP, subpage=0.
            set_env_var("STRATA_PLE_VRAM_PER_GPU_MIB_LIST", "17");  // 17 MiB -> non-pow2 n_sets.
            check_cond(strata::agx::ple_try_upgrade_mmap_to_anon_agx(tmpl, kHeaderOff, kTableBytes, anon_ptr, anon_len),
                       "ple_try_upgrade_mmap_to_anon_agx succeeds with live env");
            check_cond(anon_ptr != nullptr && (reinterpret_cast<uintptr_t>(anon_ptr) & 4095u) == 0u,
                       "upgraded anon mapping has subpage == 0");
            check_cond(strata::agx::ple_vma_is_anon_private(reinterpret_cast<uintptr_t>(anon_ptr)),
                       "upgraded VMA is anonymous private");
            check_cond(std::memcmp(anon_ptr, ref_bf16.data(), static_cast<size_t>(kTableBytes)) == 0,
                       "upgraded anon payload byte-exact match");

            // (c) Verify ple_prepare_table_uva_writable_agx succeeds after mprotect(PROT_READ)
            check_cond(::mprotect(anon_ptr, anon_len, PROT_READ) == 0, "mprotect PROT_READ");
            std::string perr;
            check_cond(strata::agx::ple_prepare_table_uva_writable_agx(anon_ptr, anon_ptr, kTableBytes, perr),
                       ("ple_prepare_table_uva_writable_agx failed: " + perr).c_str());

            // (d) Verify non-pow2 GPU cache init (17 MiB -> is_pow2 == 0) + UVA registration (0 EINVAL) +
            //     16B streaming gather parity + live promotion install (promoted > 0)
            strata::agx::reset_env_for_tests();
            strata::agx::DistributedPleVramCache cache;
            strata::agx::DistributedPleVramCache::InitOptions opts{};
            opts.stage_devices = {0};
            opts.primary_ple_device = 0;
            opts.per_gpu_budgets_mib = {17};  // Non-power-of-two.
            opts.min_free_headroom_bytes = 1200ull << 20;  // Hard >=1,200 MiB floor.
            opts.ple_raw_dev_bytes = 16ull << 20;
            opts.head_dim = kDim;
            opts.bigram_end = 1024;
            opts.host_raw_table = anon_ptr;
            opts.n_rows = kRows;
            opts.fmt = strata::agx::PleVramFormat::BF16;

            std::string cerr;
            const bool init_ok = cache.init(opts, cerr);
            check_cond(init_ok, ("DistributedPleVramCache non-pow2 init failed: " + cerr).c_str());
            if (init_ok) {
                check_cond(cache.has_pre_install_event(),
                           "P0 ev_pre_install event must be allocated during DistributedPleVramCache::init");
                check_cond(cache.dev_desc().is_pow2 == 0u && cache.dev_desc().n_sets > 0u,
                           "17 MiB shard uses non-pow2 PleFastDiv32 descriptor");

                // Test cold gather -> trigger promoter -> maybe_install_promoted -> assert promoted > 0 -> hot gather.
                std::vector<uint32_t> q_ids;
                for (uint32_t r = 0; r < 64u; ++r) q_ids.push_back(r * 17u + 3u);  // mix of hot bigram (<1024) + cold
                uint32_t* d_ids = nullptr;
                float* d_out = nullptr;
                cudaStream_t st = nullptr;
                check_cond(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess, "stream");
                check_cond(cudaMalloc(&d_ids, q_ids.size() * 4) == cudaSuccess, "malloc d_ids");
                check_cond(cudaMalloc(&d_out, q_ids.size() * kDim * 4) == cudaSuccess, "malloc d_out");
                check_cond(cudaMemcpyAsync(d_ids, q_ids.data(), q_ids.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess, "h2d ids");

                // Pass 1 & Pass 2: gather (populates miss ring; Bloom admits on 2nd miss + bigrams admit on 1st)
                for (int pass = 0; pass < 3; ++pass) {
                    strata::agx::cuda::ple_gather_hybrid_vram_uva_agx(
                        d_ids, static_cast<int64_t>(q_ids.size()), cache.dev_desc(), d_out, st);
                    check_cond(cudaStreamSynchronize(st) == cudaSuccess, "sync gather");
                    cache.maybe_install_promoted(st);
                    std::this_thread::sleep_for(std::chrono::milliseconds(15));
                    cache.maybe_install_promoted(st);
                    check_cond(cudaStreamSynchronize(st) == cudaSuccess, "sync install");
                }

                const std::string summ = cache.telemetry_summary();
                std::printf("[INFO] PLE telemetry after promotion: %s\n", summ.c_str());
                check_cond(summ.find("promoted=0") == std::string::npos,
                           "maybe_install_promoted must advance promoted > 0");

                // Verify final hot+miss gather output is 0-ULP memcmp == 0 vs host BF16 reference.
                strata::agx::cuda::ple_gather_hybrid_vram_uva_agx(
                    d_ids, static_cast<int64_t>(q_ids.size()), cache.dev_desc(), d_out, st);
                check_cond(cudaStreamSynchronize(st) == cudaSuccess, "sync final gather");
                std::vector<float> got(q_ids.size() * kDim);
                check_cond(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "d2h got");
                std::vector<float> ref(q_ids.size() * kDim);
                for (size_t i = 0; i < q_ids.size(); ++i) {
                    for (uint32_t j = 0; j < kDim; ++j) {
                        ref[i * kDim + j] = bf16_to_f32(ref_bf16[static_cast<size_t>(q_ids[i]) * kDim + j]);
                    }
                }
                check_cond(std::memcmp(got.data(), ref.data(), got.size() * 4) == 0,
                           "non-pow2 16B-streaming PLE gather must be 0-ULP (memcmp == 0)");

                // (d2) 16x mutating CUDA-Graph replay + concurrent lock-free PLE promotion (0-ULP coherent check)
                {
                    cudaGraph_t g = nullptr;
                    cudaGraphExec_t ge = nullptr;
                    check_cond(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
                               "PLE graph begin capture");
                    strata::agx::cuda::ple_gather_hybrid_vram_uva_agx(
                        d_ids, static_cast<int64_t>(q_ids.size()), cache.dev_desc(), d_out, st);
                    check_cond(cudaStreamEndCapture(st, &g) == cudaSuccess, "PLE graph end capture");
                    check_cond(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0) == cudaSuccess,
                               "PLE graph instantiate");
                    cudaGraphDestroy(g);

                    const uint64_t promoted_before = cache.promoted_count();
                    std::vector<uint32_t> step_ids(q_ids.size());
                    for (int rep = 0; rep < 16; ++rep) {
                        // Mutate d_ids in-place with overlapping & novel rows to drive continuous background
                        // promotion + tag4 release-store updates while replaying the captured CUDA Graph.
                        for (size_t i = 0; i < step_ids.size(); ++i) {
                            const uint32_t base = static_cast<uint32_t>((rep / 2) * 37u + i * 29u + 5u);
                            step_ids[i] = base % static_cast<uint32_t>(kRows);
                        }
                        check_cond(cudaMemcpyAsync(d_ids, step_ids.data(), step_ids.size() * 4,
                                                   cudaMemcpyHostToDevice, st) == cudaSuccess,
                                   "replay h2d mutating row_ids");
                        cache.maybe_install_promoted(st);
                        check_cond(cudaGraphLaunch(ge, st) == cudaSuccess, "replay cudaGraphLaunch PLE");
                        check_cond(cudaStreamSynchronize(st) == cudaSuccess, "replay sync");
                        if ((rep & 1) == 0) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(5));
                        }
                        check_cond(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess,
                                   "replay d2h got");
                        for (size_t i = 0; i < step_ids.size(); ++i) {
                            for (uint32_t j = 0; j < kDim; ++j) {
                                ref[i * kDim + j] = bf16_to_f32(ref_bf16[static_cast<size_t>(step_ids[i]) * kDim + j]);
                            }
                        }
                        check_cond(std::memcmp(got.data(), ref.data(), got.size() * 4) == 0,
                                   "16x mutating CUDA-Graph PLE replay must stay 0-ULP under concurrent promotion");
                    }
                    // Drain one final install check after replay burst
                    std::this_thread::sleep_for(std::chrono::milliseconds(15));
                    cache.maybe_install_promoted(st);
                    check_cond(cudaStreamSynchronize(st) == cudaSuccess, "final replay drain sync");
                    check_cond(cache.promoted_count() > promoted_before,
                               "concurrent 16x graph replay must advance promoted_count via lock-free path");
                    std::printf("[PASS] 16x mutating CUDA-Graph PLE replay + concurrent lock-free promotion "
                                "(promoted=%llu->%llu, deferred=%llu, 0-ULP memcmp==0)\n",
                                static_cast<unsigned long long>(promoted_before),
                                static_cast<unsigned long long>(cache.promoted_count()),
                                static_cast<unsigned long long>(cache.deferred_install_count()));
                    cudaGraphExecDestroy(ge);
                }

                cudaFree(d_ids);
                cudaFree(d_out);
                cudaStreamDestroy(st);
                cache.shutdown();
            }

            // (d3) Synthetic 4-shard 64-bucket weighted PleVramDevDesc GPU gather 0-ULP parity
            //      (directly tests verify_kernels_agx.cu weighted routing + ple_lut64_at + ple_weight8_at)
            {
                const std::vector<uint64_t> w_avail = {
                    3584ull << 20, 2560ull << 20, 512ull << 20, 3072ull << 20
                };
                strata::agx::PleVramWeightedPlan wplan{};
                check_cond(strata::agx::ple_vram_build_weighted_plan(w_avail, kRows, 1024ull, wplan),
                           "weighted GPU gather plan");
                const uint32_t rb = kDim * 2u;
                constexpr uint32_t kWLog2 = 10u;
                constexpr uint32_t kWSets = 1u << kWLog2;
                uint32_t* d_wtag = nullptr;
                uint8_t* d_wpool = nullptr;
                uint8_t* h_wuva = nullptr;
                uint8_t* d_wuva = nullptr;
                const bool h_wuva_ok =
                    cudaHostAlloc(&h_wuva, static_cast<size_t>(kTableBytes),
                                  cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                    h_wuva != nullptr;
                check_cond(h_wuva_ok, "weighted host alloc");
                const bool d_wuva_ok =
                    h_wuva_ok && cudaHostGetDevicePointer(&d_wuva, h_wuva, 0) == cudaSuccess && d_wuva != nullptr;
                check_cond(d_wuva_ok, "weighted dev ptr");
                if (h_wuva_ok) std::memcpy(h_wuva, ref_bf16.data(), static_cast<size_t>(kTableBytes));
                const bool d_wtag_ok = cudaMalloc(&d_wtag, kWSets * 4u) == cudaSuccess && d_wtag != nullptr;
                check_cond(d_wtag_ok, "malloc d_wtag");
                const bool d_wpool_ok =
                    cudaMalloc(&d_wpool, static_cast<size_t>(kWSets) * 4u * rb) == cudaSuccess && d_wpool != nullptr;
                check_cond(d_wpool_ok, "malloc d_wpool");
                if (d_wtag_ok) check_cond(cudaMemset(d_wtag, 0xFF, kWSets * 4u) == cudaSuccess, "memset d_wtag");
                if (!h_wuva_ok || !d_wuva_ok || !d_wtag_ok || !d_wpool_ok) {
                    if (d_wtag) (void) cudaFree(d_wtag);
                    if (d_wpool) (void) cudaFree(d_wpool);
                    if (h_wuva) (void) cudaFreeHost(h_wuva);
                    return 1;
                }

                // Install 16 rows that route to shard 0 into d_wpool/d_wtag via ple_install_promoted_agx
                std::vector<uint32_t> q_wids;
                std::vector<uint8_t> h_pr;
                std::vector<uint32_t> h_ps, h_pt;
                std::vector<uint8_t> h_pw;
                std::vector<uint32_t> tag_mirror(kWSets, strata::agx::kPleVramEmptyTag4);
                for (uint32_t r = 0; r < 256u; ++r) {
                    q_wids.push_back((r * 127u + 3u) % static_cast<uint32_t>(kRows));
                }
                for (uint32_t r : q_wids) {
                    uint32_t sh = 0u, lrow = 0u;
                    strata::agx::ple_vram_route_weighted(wplan, r, sh, lrow);
                    if (sh != 0u || h_ps.size() >= 32u) continue;
                    const uint32_t set = lrow & (kWSets - 1u);
                    const uint8_t tag = static_cast<uint8_t>((lrow >> kWLog2) & 0xFFu);
                    if (tag_mirror[set] != strata::agx::kPleVramEmptyTag4) continue;
                    const uint8_t way = static_cast<uint8_t>(h_ps.size() & 3u);
                    const uint32_t nt4 = strata::agx::ple_vram_set_way_tag(tag_mirror[set], way, tag);
                    tag_mirror[set] = nt4;
                    h_pr.insert(h_pr.end(), h_wuva + static_cast<size_t>(r) * rb,
                                h_wuva + static_cast<size_t>(r + 1u) * rb);
                    h_ps.push_back(set);
                    h_pt.push_back(nt4);
                    h_pw.push_back(way);
                }
                uint8_t *d_pr = nullptr, *d_pw = nullptr;
                uint32_t *d_ps = nullptr, *d_pt = nullptr, *d_wids = nullptr, *d_wmiss_head = nullptr;
                float* d_wout = nullptr;
                check_cond(!h_ps.empty(), "weighted test selected shard-0 rows");
                const bool w_alloc_ok =
                    !h_ps.empty() &&
                    cudaMalloc(&d_pr, h_pr.size()) == cudaSuccess &&
                    cudaMalloc(&d_ps, h_ps.size() * 4u) == cudaSuccess &&
                    cudaMalloc(&d_pt, h_pt.size() * 4u) == cudaSuccess &&
                    cudaMalloc(&d_pw, h_pw.size()) == cudaSuccess &&
                    cudaMalloc(&d_wids, q_wids.size() * 4u) == cudaSuccess &&
                    cudaMalloc(&d_wout, q_wids.size() * kDim * 4u) == cudaSuccess &&
                    cudaMalloc(&d_wmiss_head, sizeof(uint32_t)) == cudaSuccess &&
                    cudaMemset(d_wmiss_head, 0, sizeof(uint32_t)) == cudaSuccess;
                check_cond(w_alloc_ok, "weighted test allocs");
                uint32_t *h_wring = nullptr, *m_wring = nullptr;
                const bool w_ring_ok =
                    w_alloc_ok &&
                    cudaHostAlloc(&h_wring, strata::agx::kPleVramMissRingCap * sizeof(uint32_t),
                                  cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                    h_wring != nullptr &&
                    cudaHostGetDevicePointer(&m_wring, h_wring, 0) == cudaSuccess &&
                    m_wring != nullptr;
                check_cond(w_ring_ok, "weighted test miss ring");
                if (!w_alloc_ok || !w_ring_ok) {
                    if (d_wtag) (void) cudaFree(d_wtag);
                    if (d_wpool) (void) cudaFree(d_wpool);
                    if (d_pr) (void) cudaFree(d_pr);
                    if (d_ps) (void) cudaFree(d_ps);
                    if (d_pt) (void) cudaFree(d_pt);
                    if (d_pw) (void) cudaFree(d_pw);
                    if (d_wids) (void) cudaFree(d_wids);
                    if (d_wout) (void) cudaFree(d_wout);
                    if (d_wmiss_head) (void) cudaFree(d_wmiss_head);
                    if (h_wring) (void) cudaFreeHost(h_wring);
                    if (h_wuva) (void) cudaFreeHost(h_wuva);
                    return 1;
                }
                check_cond(cudaMemcpy(d_pr, h_pr.data(), h_pr.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                           cudaMemcpy(d_ps, h_ps.data(), h_ps.size() * 4u, cudaMemcpyHostToDevice) == cudaSuccess &&
                           cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4u, cudaMemcpyHostToDevice) == cudaSuccess &&
                           cudaMemcpy(d_pw, h_pw.data(), h_pw.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                           cudaMemcpy(d_wids, q_wids.data(), q_wids.size() * 4u, cudaMemcpyHostToDevice) == cudaSuccess,
                           "weighted test h2d");
                strata::agx::cuda::ple_install_promoted_agx(
                    d_pr, d_ps, d_pw, d_pt, d_wpool, d_wtag, rb, static_cast<uint32_t>(h_ps.size()), nullptr);

                strata::agx::cuda::PleVramDevDesc wdesc{};
                wdesc.host_uva_ple = d_wuva;
                wdesc.miss_ring = m_wring;
                wdesc.miss_head = d_wmiss_head;
                wdesc.n_rows = kRows;
                wdesc.rb_dev = rb;
                wdesc.rb_host = rb;
                wdesc.head_dim = kDim;
                wdesc.fmt = 0u;
                wdesc.n_shards = 4u;
                wdesc.shard_pow2 = 2u;
                wdesc.weighted_sharding = 1u;
                for (uint32_t s = 0; s < 4u; ++s) wdesc.shard_weight[s] = wplan.shard_weight[s];
                for (uint32_t b = 0; b < 64u; ++b) {
                    wdesc.bucket_shard[b] = wplan.bucket_shard[b];
                    wdesc.bucket_rank[b] = wplan.bucket_rank[b];
                }
                wdesc.shards[0] = {d_wtag, d_wpool, kWSets - 1u, kWLog2, kWSets, 0u, 0u, 0, 1u, 1u};
                for (uint32_t s = 1; s < 4u; ++s) {
                    wdesc.shards[s] = {nullptr, nullptr, 0u, 0u, 0u, 0u, 0u, static_cast<int>(s), 0u, 1u};
                }
                strata::agx::cuda::ple_gather_hybrid_vram_uva_agx(
                    d_wids, static_cast<int64_t>(q_wids.size()), wdesc, d_wout, nullptr);
                check_cond(cudaDeviceSynchronize() == cudaSuccess, "weighted gather sync");
                uint32_t h_wmiss = 0u;
                check_cond(cudaMemcpy(&h_wmiss, d_wmiss_head, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess,
                           "weighted miss head d2h");
                // Count exact expected VRAM hits (all q_wids whose (sh==0, set, tag) was installed in d_wtag)
                uint32_t exp_hits = 0u;
                for (uint32_t r : q_wids) {
                    uint32_t sh = 0u, lrow = 0u;
                    strata::agx::ple_vram_route_weighted(wplan, r, sh, lrow);
                    if (sh == 0u) {
                        const uint32_t set = lrow & (kWSets - 1u);
                        const uint8_t tag = static_cast<uint8_t>((lrow >> kWLog2) & 0xFFu);
                        if (strata::agx::ple_vram_find_way(tag_mirror[set], tag) >= 0) ++exp_hits;
                    }
                }
                check_cond(h_wmiss == static_cast<uint32_t>(q_wids.size()) - exp_hits,
                           "64-bucket weighted GPU gather hit count must match exact host weighted routing");
                std::vector<float> wgot(q_wids.size() * kDim), wref(q_wids.size() * kDim);
                check_cond(cudaMemcpy(wgot.data(), d_wout, wgot.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess,
                           "weighted d2h");
                for (size_t i = 0; i < q_wids.size(); ++i) {
                    for (uint32_t j = 0; j < kDim; ++j) {
                        wref[i * kDim + j] = bf16_to_f32(ref_bf16[static_cast<size_t>(q_wids[i]) * kDim + j]);
                    }
                }
                check_cond(std::memcmp(wgot.data(), wref.data(), wgot.size() * 4u) == 0,
                           "64-bucket weighted 4-shard GPU gather must be 0-ULP (memcmp == 0)");
                std::printf("[PASS] 64-bucket weighted 4-shard GPU gather (0-ULP memcmp==0, exact hits=%u/%zu, misses=%u)\n",
                            exp_hits, q_wids.size(), h_wmiss);
                cudaFree(d_wtag); cudaFree(d_wpool); cudaFree(d_pr); cudaFree(d_ps);
                cudaFree(d_pt); cudaFree(d_pw); cudaFree(d_wids); cudaFree(d_wout);
                cudaFree(d_wmiss_head); cudaFreeHost(h_wring);
                cudaFreeHost(h_wuva);
            }

            // (d4) STRATA_PLE_VRAM_DISTRIBUTED=0 single-GPU narrowing + live `auto:<reserve>` boot init
            {
                set_env_var("STRATA_PLE_VRAM_DISTRIBUTED", "0");
                set_env_var("STRATA_PLE_VRAM_PER_GPU_MIB_LIST", "17,17");
                strata::agx::reset_env_for_tests();
                std::string summ, berr;
                const bool bok = strata::agx::ple_vram_boot_init_agx(
                    {0, 1}, 0, anon_ptr, kRows, kDim, 1024ull, 1024, true, summ, berr);
                check_cond(bok, ("STRATA_PLE_VRAM_DISTRIBUTED=0 boot init failed: " + berr).c_str());
                if (bok) {
                    auto* ptr = strata::agx::active_ple_vram_cache_ptr();
                    check_cond(ptr != nullptr && ptr->shard_count() == 1 && ptr->has_pre_install_event(),
                               "STRATA_PLE_VRAM_DISTRIBUTED=0 strictly narrows to 1 shard on primary GPU");
                    std::printf("[PASS] STRATA_PLE_VRAM_DISTRIBUTED=0 narrowed to 1 shard: %s\n", summ.c_str());
                }
                strata::agx::ple_vram_shutdown_agx();

                // Live `auto:<reserve>` boot test bounded to ~32-64 MiB so unit test stays lightweight on 24 GiB cards
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > (1300ull << 20)) {
                    const uint64_t free_mib = static_cast<uint64_t>(free_b >> 20);
                    const uint64_t auto_res = (free_mib > 1264ull) ? (free_mib - 48ull) : 1200ull;
                    const std::string auto_list = "auto:" + std::to_string(auto_res) + ",0";
                    set_env_var("STRATA_PLE_VRAM_DISTRIBUTED", "1");
                    set_env_var("STRATA_PLE_VRAM_PER_GPU_MIB_LIST", auto_list.c_str());
                    strata::agx::reset_env_for_tests();
                    std::string asumm, aerr;
                    const bool aok = strata::agx::ple_vram_boot_init_agx(
                        {0, 1}, 0, anon_ptr, kRows, kDim, 1024ull, 1024, true, asumm, aerr);
                    check_cond(aok, ("auto:<reserve> live boot init failed: " + aerr).c_str());
                    if (aok) {
                        auto* ptr = strata::agx::active_ple_vram_cache_ptr();
                        check_cond(ptr != nullptr && ptr->shard_count() == 1 && ptr->has_pre_install_event() &&
                                   ptr->total_vram_bytes() > 0ull && ptr->total_vram_bytes() <= (96ull << 20),
                                   "auto:<reserve> allocated strictly within free - reserve headroom");
                        std::printf("[PASS] Live auto:<reserve> (%s): %s\n", auto_list.c_str(), asumm.c_str());
                    }
                    strata::agx::ple_vram_shutdown_agx();
                }

                set_env_var("STRATA_PLE_VRAM_DISTRIBUTED", nullptr);
                set_env_var("STRATA_PLE_VRAM_PER_GPU_MIB_LIST", nullptr);
                strata::agx::reset_env_for_tests();
            }

            // (d4b) Stream-0 (nullptr) live prewarm_rows + forced eviction + maybe_install_promoted(nullptr)
            {
                set_env_var("STRATA_PLE_VRAM_DISTRIBUTED", "0");
                set_env_var("STRATA_PLE_VRAM_PER_GPU_MIB_LIST", "17");
                strata::agx::reset_env_for_tests();
                strata::agx::DistributedPleVramCache s0_cache;
                strata::agx::DistributedPleVramCache::InitOptions s0_opts{};
                s0_opts.stage_devices = {0};
                s0_opts.primary_ple_device = 0;
                s0_opts.per_gpu_budgets_mib = {17};
                s0_opts.min_free_headroom_bytes = 350ull << 20;
                s0_opts.ple_raw_dev_bytes = 16ull << 20;
                s0_opts.head_dim = kDim;
                s0_opts.bigram_end = 1024;
                s0_opts.host_raw_table = anon_ptr;
                s0_opts.n_rows = kRows;
                s0_opts.fmt = strata::agx::PleVramFormat::BF16;
                std::string s0_err;
                check_cond(s0_cache.init(s0_opts, s0_err), ("stream-0 cache init failed: " + s0_err).c_str());
                if (s0_cache.active()) {
                    std::vector<uint32_t> pw_ids(256u);
                    for (uint32_t i = 0u; i < 256u; ++i) pw_ids[i] = i * 37u;
                    const size_t pw_n = s0_cache.prewarm_rows(pw_ids.data(), pw_ids.size(), nullptr);
                    check_cond(pw_n == pw_ids.size(), "stream-0 prewarm_rows installed all 256 rows");

                    uint32_t* d_ids = nullptr;
                    float* d_out = nullptr;
                    const bool s0_alloc_ok =
                        cudaMalloc(&d_ids, pw_ids.size() * 4u) == cudaSuccess && d_ids != nullptr &&
                        cudaMalloc(&d_out, pw_ids.size() * kDim * 4u) == cudaSuccess && d_out != nullptr &&
                        cudaMemcpy(d_ids, pw_ids.data(), pw_ids.size() * 4u, cudaMemcpyHostToDevice) == cudaSuccess;
                    check_cond(s0_alloc_ok, "stream-0 gather alloc");
                    if (s0_alloc_ok) {
                        strata::agx::cuda::ple_gather_hybrid_vram_uva_agx(
                            d_ids, static_cast<int64_t>(pw_ids.size()), s0_cache.dev_desc(), d_out, nullptr);
                        s0_cache.maybe_install_promoted(nullptr);
                        check_cond(cudaDeviceSynchronize() == cudaSuccess, "stream-0 gather sync");
                        std::vector<float> got(pw_ids.size() * kDim), ref(pw_ids.size() * kDim);
                        check_cond(cudaMemcpy(got.data(), d_out, got.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess,
                                   "stream-0 gather d2h");
                        for (size_t i = 0; i < pw_ids.size(); ++i) {
                            for (uint32_t j = 0; j < kDim; ++j) {
                                ref[i * kDim + j] = bf16_to_f32(ref_bf16[static_cast<size_t>(pw_ids[i]) * kDim + j]);
                            }
                        }
                        check_cond(std::memcmp(got.data(), ref.data(), got.size() * 4u) == 0,
                                   "stream-0 prewarm + gather must be 0-ULP (memcmp == 0)");
                    }
                    if (d_ids) (void) cudaFree(d_ids);
                    if (d_out) (void) cudaFree(d_out);
                }
                s0_cache.shutdown();
                set_env_var("STRATA_PLE_VRAM_DISTRIBUTED", nullptr);
                set_env_var("STRATA_PLE_VRAM_PER_GPU_MIB_LIST", nullptr);
                strata::agx::reset_env_for_tests();
                std::printf("[PASS] Stream-0 (nullptr) prewarm_rows + maybe_install_promoted coherence (0-ULP)\n");
            }

            // (e) Verify file-backed PROT_READ mmap is cleanly rejected by ple_prepare_table_uva_writable_agx
            const int rfd = ::open(tmpl, O_RDONLY);
            if (rfd >= 0) {
                void* fmap = ::mmap(nullptr, 4096, PROT_READ, MAP_PRIVATE, rfd, 0);
                ::close(rfd);
                if (fmap != MAP_FAILED) {
                    std::string ferr;
                    check_cond(!strata::agx::ple_prepare_table_uva_writable_agx(
                                   static_cast<const uint8_t*>(fmap), nullptr, 4096, ferr),
                               "file-backed mmap must fail closed in ple_prepare_table_uva_writable_agx");
                    ::munmap(fmap, 4096);
                }
            }

            ::munmap(anon_ptr, anon_len);
            ::unlink(tmpl);
            set_env_var("STRATA_PLE_VRAM_PER_GPU_MIB_LIST", nullptr);
            strata::agx::reset_env_for_tests();
            std::printf("[PASS] Linux THP mmap->anon UVA upgrade, non-pow2 GPU gather (0-ULP), & promoted > 0!\n");
        }
    }
#endif

    // ---- 5. Mutable tag4/vram_pool cross-iteration eviction coherence (ld.acquire.sys + ld.global.cg)
    //         for 1-shard non-pow2 (direct + CUDA Graph), full 4-shard weighted [2560,1856,1792,256],
    //         and compact sharded Q8_0 / Int4-LUT (no stale __ldg or L1 tag/payload hits) ----
    {
        const uint32_t rb = kDim * 2u;
        uint8_t* h_uva = nullptr;
        uint8_t* d_uva = nullptr;
        const bool coh_uva_ok =
            cudaHostAlloc(&h_uva, static_cast<size_t>(kTableBytes),
                          cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
            h_uva != nullptr &&
            cudaHostGetDevicePointer(&d_uva, h_uva, 0) == cudaSuccess &&
            d_uva != nullptr;
        check_cond(coh_uva_ok, "coherence suite host uva alloc");
        if (!coh_uva_ok) {
            if (h_uva) (void) cudaFreeHost(h_uva);
            return 1;
        }
        std::memcpy(h_uva, ref_bf16.data(), static_cast<size_t>(kTableBytes));

        cudaStream_t st = nullptr;
        check_cond(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess, "coherence stream");

        // (5a) 1-shard non-pow2 (n_sets=13) repeated in-place forced eviction across 5 rounds
        //      (tests BOTH direct gather AND replayed CUDA Graph reading mutated tag4 & overwritten vram_pool)
        {
            constexpr uint32_t kSets = 13u;
            constexpr uint32_t kSlots = kSets * 4u;  // 52 slots total
            const auto fdiv = strata::agx::ple_make_fast_div32(kSets);
            uint32_t* d_tag = nullptr;
            uint8_t* d_pool = nullptr;
            uint32_t* d_miss_head = nullptr;
            uint32_t *h_ring = nullptr, *m_ring = nullptr;
            uint8_t *d_pr = nullptr, *d_pw = nullptr;
            uint32_t *d_ps = nullptr, *d_pt = nullptr;
            const bool a5_alloc_ok =
                cudaMalloc(&d_tag, kSets * 4u) == cudaSuccess &&
                cudaMalloc(&d_pool, static_cast<size_t>(kSlots) * rb) == cudaSuccess &&
                cudaMemset(d_tag, 0xFF, kSets * 4u) == cudaSuccess &&
                cudaMalloc(&d_miss_head, 4u) == cudaSuccess &&
                cudaHostAlloc(&h_ring, strata::agx::kPleVramMissRingCap * 4u,
                              cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                cudaHostGetDevicePointer(&m_ring, h_ring, 0) == cudaSuccess &&
                cudaMalloc(&d_pr, static_cast<size_t>(kSets) * rb) == cudaSuccess &&
                cudaMalloc(&d_ps, kSets * 4u) == cudaSuccess &&
                cudaMalloc(&d_pt, kSets * 4u) == cudaSuccess &&
                cudaMalloc(&d_pw, kSets) == cudaSuccess;
            check_cond(a5_alloc_ok, "5a allocs");

            // Query window covers 260 rows (5 full evicting generations of all 52 slots).
            constexpr uint32_t kQ = kSlots * 5u;
            std::vector<uint32_t> q_ids(kQ);
            for (uint32_t i = 0u; i < kQ; ++i) q_ids[i] = i;
            uint32_t* d_qids = nullptr;
            float* d_out_dir = nullptr;
            float* d_out_grp = nullptr;
            const bool a5_qbuf_ok =
                a5_alloc_ok &&
                cudaMalloc(&d_qids, kQ * 4u) == cudaSuccess &&
                cudaMalloc(&d_out_dir, static_cast<size_t>(kQ) * kDim * 4u) == cudaSuccess &&
                cudaMalloc(&d_out_grp, static_cast<size_t>(kQ) * kDim * 4u) == cudaSuccess &&
                cudaMemcpy(d_qids, q_ids.data(), kQ * 4u, cudaMemcpyHostToDevice) == cudaSuccess;
            check_cond(a5_qbuf_ok, "5a qbufs");
            if (!a5_alloc_ok || !a5_qbuf_ok) {
                if (d_tag) (void) cudaFree(d_tag);
                if (d_pool) (void) cudaFree(d_pool);
                if (d_miss_head) (void) cudaFree(d_miss_head);
                if (h_ring) (void) cudaFreeHost(h_ring);
                if (d_pr) (void) cudaFree(d_pr);
                if (d_ps) (void) cudaFree(d_ps);
                if (d_pt) (void) cudaFree(d_pt);
                if (d_pw) (void) cudaFree(d_pw);
                if (d_qids) (void) cudaFree(d_qids);
                if (d_out_dir) (void) cudaFree(d_out_dir);
                if (d_out_grp) (void) cudaFree(d_out_grp);
                if (st) (void) cudaStreamDestroy(st);
                if (h_uva) (void) cudaFreeHost(h_uva);
                return 1;
            }

            strata::agx::cuda::PleVramDevDesc desc{};
            desc.tag4 = d_tag;
            desc.vram_pool = d_pool;
            desc.host_uva_ple = d_uva;
            desc.miss_ring = m_ring;
            desc.miss_head = d_miss_head;
            desc.n_sets = kSets;
            desc.div_m = fdiv.m;
            desc.div_sh = fdiv.sh;
            desc.is_pow2 = 0u;
            desc.n_rows = kRows;
            desc.rb_dev = rb;
            desc.rb_host = rb;
            desc.head_dim = kDim;
            desc.fmt = 0u;
            desc.n_shards = 1u;

            // Capture gather once; replay across 5 generations of in-place tag4 + vram_pool mutation.
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            check_cond(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "5a begin cap");
            strata::agx::cuda::ple_gather_hybrid_vram_uva_agx(d_qids, kQ, desc, d_out_grp, st);
            check_cond(cudaStreamEndCapture(st, &graph) == cudaSuccess &&
                       cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess,
                       "5a end cap");

            std::vector<float> ref_q(static_cast<size_t>(kQ) * kDim);
            for (uint32_t i = 0u; i < kQ; ++i) {
                for (uint32_t j = 0u; j < kDim; ++j) {
                    ref_q[static_cast<size_t>(i) * kDim + j] = bf16_to_f32(ref_bf16[static_cast<size_t>(i) * kDim + j]);
                }
            }

            std::vector<uint32_t> tag_mirror(kSets, strata::agx::kPleVramEmptyTag4);
            std::vector<float> got_dir(ref_q.size()), got_grp(ref_q.size());
            for (uint32_t round = 0u; round < 5u; ++round) {
                // Overwrite all 4 ways of all 13 sets (4 distinct-set batches) with generation `round` rows.
                for (uint32_t way = 0u; way < 4u; ++way) {
                    std::vector<uint8_t> h_pr(static_cast<size_t>(kSets) * rb);
                    std::vector<uint32_t> h_ps(kSets), h_pt(kSets);
                    std::vector<uint8_t> h_pw(kSets);
                    for (uint32_t s = 0u; s < kSets; ++s) {
                        const uint32_t r = round * kSlots + way * kSets + s;
                        const uint8_t tag = static_cast<uint8_t>((r / kSets) & 0xFFu);
                        tag_mirror[s] = strata::agx::ple_vram_set_way_tag(tag_mirror[s], way, tag);
                        std::memcpy(h_pr.data() + static_cast<size_t>(s) * rb,
                                    h_uva + static_cast<size_t>(r) * rb, rb);
                        h_ps[s] = s;
                        h_pt[s] = tag_mirror[s];
                        h_pw[s] = static_cast<uint8_t>(way);
                    }
                    check_cond(cudaMemcpyAsync(d_pr, h_pr.data(), h_pr.size(), cudaMemcpyHostToDevice, st) == cudaSuccess &&
                               cudaMemcpyAsync(d_ps, h_ps.data(), kSets * 4u, cudaMemcpyHostToDevice, st) == cudaSuccess &&
                               cudaMemcpyAsync(d_pt, h_pt.data(), kSets * 4u, cudaMemcpyHostToDevice, st) == cudaSuccess &&
                               cudaMemcpyAsync(d_pw, h_pw.data(), kSets, cudaMemcpyHostToDevice, st) == cudaSuccess,
                               "5a h2d");
                    strata::agx::cuda::ple_install_promoted_agx(d_pr, d_ps, d_pw, d_pt, d_pool, d_tag, rb, kSets, st);
                }
                // Immediately launch BOTH captured graph and direct gather with zero host sync in between.
                check_cond(cudaMemsetAsync(d_miss_head, 0, 4u, st) == cudaSuccess, "5a reset miss");
                check_cond(cudaGraphLaunch(exec, st) == cudaSuccess, "5a graph launch");
                strata::agx::cuda::ple_gather_hybrid_vram_uva_agx(d_qids, kQ, desc, d_out_dir, st);
                check_cond(cudaStreamSynchronize(st) == cudaSuccess, "5a sync");
                uint32_t h_miss = 0u;
                check_cond(cudaMemcpy(&h_miss, d_miss_head, 4u, cudaMemcpyDeviceToHost) == cudaSuccess &&
                           cudaMemcpy(got_grp.data(), d_out_grp, got_grp.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess &&
                           cudaMemcpy(got_dir.data(), d_out_dir, got_dir.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess,
                           "5a d2h");
                // Both graph + direct gather ran once each -> exactly 2 * (kQ - kSlots) misses.
                check_cond(h_miss == 2u * (kQ - kSlots),
                           "5a exact miss count proves newly promoted generation hits and evicted generations miss");
                check_cond(std::memcmp(got_grp.data(), ref_q.data(), ref_q.size() * 4u) == 0,
                           "5a CUDA Graph replay 0-ULP coherence across forced eviction (no stale tag4/L1)");
                check_cond(std::memcmp(got_dir.data(), ref_q.data(), ref_q.size() * 4u) == 0,
                           "5a direct gather 0-ULP coherence across forced eviction");
            }
            cudaGraphExecDestroy(exec); cudaGraphDestroy(graph);
            cudaFree(d_tag); cudaFree(d_pool); cudaFree(d_miss_head); cudaFreeHost(h_ring);
            cudaFree(d_pr); cudaFree(d_ps); cudaFree(d_pt); cudaFree(d_pw);
            cudaFree(d_qids); cudaFree(d_out_dir); cudaFree(d_out_grp);
            std::printf("[PASS] 5a: 1-shard non-pow2 (n_sets=13) 5-round forced eviction + CUDA Graph coherence (0-ULP)\n");
        }

        // (5b) Full 4-shard weighted [2560,1856,1792,256] with ALL 4 shards populated (distinct non-pow2
        //      n_sets={13,17,19,7}) + 2-round forced eviction overwrite across ALL 4 shards.
        {
            const std::vector<uint64_t> avail = {
                2560ull << 20, 1856ull << 20, 1792ull << 20, 256ull << 20
            };
            strata::agx::PleVramWeightedPlan wplan{};
            check_cond(strata::agx::ple_vram_build_weighted_plan(avail, kRows, 1024ull, wplan), "5b plan");
            constexpr uint32_t kShSets[4] = {13u, 17u, 19u, 7u};
            uint32_t* d_tag[4] = {};
            uint8_t* d_pool[4] = {};
            std::vector<uint32_t> tag_mirror[4];
            strata::agx::PleFastDiv32 sdiv[4];
            for (uint32_t s = 0u; s < 4u; ++s) {
                sdiv[s] = strata::agx::ple_make_fast_div32(kShSets[s]);
                tag_mirror[s].assign(kShSets[s], strata::agx::kPleVramEmptyTag4);
                check_cond(cudaMalloc(&d_tag[s], kShSets[s] * 4u) == cudaSuccess &&
                           cudaMalloc(&d_pool[s], static_cast<size_t>(kShSets[s]) * 4u * rb) == cudaSuccess &&
                           cudaMemset(d_tag[s], 0xFF, kShSets[s] * 4u) == cudaSuccess,
                           "5b shard alloc");
            }
            uint32_t* d_miss_head = nullptr;
            uint32_t *h_ring = nullptr, *m_ring = nullptr;
            check_cond(cudaMalloc(&d_miss_head, 4u) == cudaSuccess &&
                       cudaHostAlloc(&h_ring, strata::agx::kPleVramMissRingCap * 4u,
                                     cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                       cudaHostGetDevicePointer(&m_ring, h_ring, 0) == cudaSuccess,
                       "5b miss alloc");

            strata::agx::cuda::PleVramDevDesc wdesc{};
            wdesc.host_uva_ple = d_uva;
            wdesc.miss_ring = m_ring;
            wdesc.miss_head = d_miss_head;
            wdesc.n_rows = kRows;
            wdesc.rb_dev = rb;
            wdesc.rb_host = rb;
            wdesc.head_dim = kDim;
            wdesc.fmt = 0u;
            wdesc.n_shards = 4u;
            wdesc.shard_pow2 = 2u;
            wdesc.weighted_sharding = 1u;
            for (uint32_t s = 0u; s < 4u; ++s) {
                wdesc.shard_weight[s] = wplan.shard_weight[s];
                auto& sd = wdesc.shards[s];
                sd.tag4 = d_tag[s];
                sd.vram_pool = d_pool[s];
                sd.set_mask = 0u;
                sd.log2_sets = 0u;
                sd.n_sets = kShSets[s];
                sd.div_m = sdiv[s].m;
                sd.div_sh = sdiv[s].sh;
                sd.device = 0;
                sd.p2p_readable = 1u;
                sd.is_pow2 = 0u;
            }
            for (uint32_t b = 0u; b < 64u; ++b) {
                wdesc.bucket_shard[b] = wplan.bucket_shard[b];
                wdesc.bucket_rank[b] = wplan.bucket_rank[b];
            }

            // Build query list containing 1024 consecutive rows (covers all 4 weighted shards + multi-quotient sets)
            constexpr uint32_t kQ4 = 1024u;
            std::vector<uint32_t> q4(kQ4);
            for (uint32_t i = 0u; i < kQ4; ++i) q4[i] = i;
            uint32_t* d_q4 = nullptr;
            float* d_o4 = nullptr;
            check_cond(cudaMalloc(&d_q4, kQ4 * 4u) == cudaSuccess &&
                       cudaMalloc(&d_o4, static_cast<size_t>(kQ4) * kDim * 4u) == cudaSuccess &&
                       cudaMemcpy(d_q4, q4.data(), kQ4 * 4u, cudaMemcpyHostToDevice) == cudaSuccess,
                       "5b q4");
            std::vector<float> ref4(static_cast<size_t>(kQ4) * kDim), got4(static_cast<size_t>(kQ4) * kDim);
            for (uint32_t i = 0u; i < kQ4; ++i) {
                for (uint32_t j = 0u; j < kDim; ++j) {
                    ref4[static_cast<size_t>(i) * kDim + j] = bf16_to_f32(ref_bf16[static_cast<size_t>(i) * kDim + j]);
                }
            }

            uint8_t *d_pr = nullptr, *d_pw = nullptr;
            uint32_t *d_ps = nullptr, *d_pt = nullptr;
            check_cond(cudaMalloc(&d_pr, 32u * rb) == cudaSuccess &&
                       cudaMalloc(&d_ps, 32u * 4u) == cudaSuccess &&
                       cudaMalloc(&d_pt, 32u * 4u) == cudaSuccess &&
                       cudaMalloc(&d_pw, 32u) == cudaSuccess,
                       "5b prom bufs");

            // 2 rounds: round 0 installs low local rows (0..4*n_sets-1) on ALL 4 shards;
            //           round 1 force-evicts ALL 4 shards with next generation of local rows.
            for (uint32_t round = 0u; round < 2u; ++round) {
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t ns = kShSets[s];
                    for (uint32_t way = 0u; way < 4u; ++way) {
                        std::vector<uint8_t> h_pr(static_cast<size_t>(ns) * rb);
                        std::vector<uint32_t> h_ps(ns), h_pt(ns);
                        std::vector<uint8_t> h_pw(ns);
                        for (uint32_t set = 0u; set < ns; ++set) {
                            const uint32_t lrow = round * (ns * 4u) + way * ns + set;
                            const uint32_t grow = strata::agx::ple_vram_unroute_weighted(wplan, s, lrow);
                            const uint8_t tag = static_cast<uint8_t>((lrow / ns) & 0xFFu);
                            tag_mirror[s][set] = strata::agx::ple_vram_set_way_tag(tag_mirror[s][set], way, tag);
                            std::memcpy(h_pr.data() + static_cast<size_t>(set) * rb,
                                        h_uva + static_cast<size_t>(grow) * rb, rb);
                            h_ps[set] = set;
                            h_pt[set] = tag_mirror[s][set];
                            h_pw[set] = static_cast<uint8_t>(way);
                        }
                        check_cond(cudaMemcpyAsync(d_pr, h_pr.data(), h_pr.size(), cudaMemcpyHostToDevice, st) == cudaSuccess &&
                                   cudaMemcpyAsync(d_ps, h_ps.data(), ns * 4u, cudaMemcpyHostToDevice, st) == cudaSuccess &&
                                   cudaMemcpyAsync(d_pt, h_pt.data(), ns * 4u, cudaMemcpyHostToDevice, st) == cudaSuccess &&
                                   cudaMemcpyAsync(d_pw, h_pw.data(), ns, cudaMemcpyHostToDevice, st) == cudaSuccess,
                                   "5b h2d");
                        strata::agx::cuda::ple_install_promoted_agx(d_pr, d_ps, d_pw, d_pt, d_pool[s], d_tag[s], rb, ns, st);
                    }
                }
                check_cond(cudaMemsetAsync(d_miss_head, 0, 4u, st) == cudaSuccess, "5b reset miss");
                strata::agx::cuda::ple_gather_hybrid_vram_uva_agx(d_q4, kQ4, wdesc, d_o4, st);
                check_cond(cudaStreamSynchronize(st) == cudaSuccess, "5b sync");
                uint32_t h_miss = 0u;
                check_cond(cudaMemcpy(&h_miss, d_miss_head, 4u, cudaMemcpyDeviceToHost) == cudaSuccess &&
                           cudaMemcpy(got4.data(), d_o4, got4.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess,
                           "5b d2h");
                uint32_t exp_hits_per_shard[4] = {};
                uint32_t exp_hits_total = 0u;
                for (uint32_t r : q4) {
                    uint32_t sh = 0u, lrow = 0u;
                    strata::agx::ple_vram_route_weighted(wplan, r, sh, lrow);
                    const uint32_t set = lrow % kShSets[sh];
                    const uint8_t tag = static_cast<uint8_t>((lrow / kShSets[sh]) & 0xFFu);
                    if (strata::agx::ple_vram_find_way(tag_mirror[sh][set], tag) >= 0) {
                        ++exp_hits_per_shard[sh];
                        ++exp_hits_total;
                    }
                }
                check_cond(exp_hits_per_shard[0] > 0u && exp_hits_per_shard[1] > 0u &&
                           exp_hits_per_shard[2] > 0u && exp_hits_per_shard[3] > 0u,
                           "5b all 4 weighted shards [2560,1856,1792,256] served VRAM hits");
                check_cond(h_miss == kQ4 - exp_hits_total,
                           "5b 4-shard weighted exact hit/miss count matches host routing");
                check_cond(std::memcmp(got4.data(), ref4.data(), ref4.size() * 4u) == 0,
                           "5b 4-shard weighted [2560,1856,1792,256] 2-round forced eviction 0-ULP (memcmp == 0)");
            }
            for (uint32_t s = 0u; s < 4u; ++s) { cudaFree(d_tag[s]); cudaFree(d_pool[s]); }
            cudaFree(d_miss_head); cudaFreeHost(h_ring); cudaFree(d_q4); cudaFree(d_o4);
            cudaFree(d_pr); cudaFree(d_ps); cudaFree(d_pt); cudaFree(d_pw);
            std::printf("[PASS] 5b: Full 4-shard weighted [2560,1856,1792,256] (all 4 shards populated, 2-round eviction) 0-ULP\n");
        }

        // (5c) Compact sharded Q8_0 & Int4-LUT forced-eviction coherence (proves __ldg removal + st.release.sys)
        for (int cmode = 1; cmode <= 2; ++cmode) {
            const auto mode = (cmode == 1) ? strata::agx::PleCompactMode::Q8_0 : strata::agx::PleCompactMode::Int4Lut;
            const uint32_t rb_cmp = strata::agx::ple_compact_row_stride_dev(mode, kDim);
            constexpr uint32_t kCSets = 11u;
            constexpr uint32_t kCSlots = kCSets * 4u;
            const auto cdiv = strata::agx::ple_make_fast_div32(kCSets);
            uint32_t* d_ctag = nullptr;
            uint8_t* d_cpool = nullptr;
            uint8_t *d_cpr = nullptr, *d_cpw = nullptr;
            uint32_t *d_cps = nullptr, *d_cpt = nullptr;
            constexpr uint32_t kCQ = kCSlots * 3u;
            std::vector<uint32_t> cq_ids(kCQ);
            for (uint32_t i = 0u; i < kCQ; ++i) cq_ids[i] = i;
            uint32_t* d_cqids = nullptr;
            float* d_cout = nullptr;
            check_cond(cudaMalloc(&d_ctag, kCSets * 4u) == cudaSuccess &&
                       cudaMalloc(&d_cpool, static_cast<size_t>(kCSlots) * rb_cmp) == cudaSuccess &&
                       cudaMemset(d_ctag, 0xFF, kCSets * 4u) == cudaSuccess &&
                       cudaMalloc(&d_cpr, static_cast<size_t>(kCSets) * rb_cmp) == cudaSuccess &&
                       cudaMalloc(&d_cps, kCSets * 4u) == cudaSuccess &&
                       cudaMalloc(&d_cpt, kCSets * 4u) == cudaSuccess &&
                       cudaMalloc(&d_cpw, kCSets) == cudaSuccess &&
                       cudaMalloc(&d_cqids, kCQ * 4u) == cudaSuccess &&
                       cudaMalloc(&d_cout, static_cast<size_t>(kCQ) * kDim * 4u) == cudaSuccess &&
                       cudaMemcpy(d_cqids, cq_ids.data(), kCQ * 4u, cudaMemcpyHostToDevice) == cudaSuccess,
                       "5c compact alloc");

            std::vector<uint32_t> h_ctag(kCSets, strata::agx::kPleCompactEmptyTag4);
            std::vector<uint8_t> h_cpool(static_cast<size_t>(kCSlots) * rb_cmp, 0u);
            strata::agx::cuda::PleShardedDevDesc cdesc{};
            cdesc.host_uva_ple = d_uva;
            cdesc.n_rows = kRows;
            cdesc.rb_dev = rb_cmp;
            cdesc.rb_host = rb;
            cdesc.head_dim = kDim;
            cdesc.vram_mode = static_cast<uint8_t>(mode);
            cdesc.host_fmt = 0u;
            cdesc.n_shards = 1u;
            cdesc.shards[0] = {d_ctag, d_cpool, kCSets, cdiv.m, cdiv.sh, 0, 1u, {}};

            strata::agx::cuda::PleShardedDevDesc cpu_desc = cdesc;
            cpu_desc.host_uva_ple = h_uva;
            cpu_desc.shards[0].tag4 = h_ctag.data();
            cpu_desc.shards[0].vram_pool = h_cpool.data();

            std::vector<float> got_c(static_cast<size_t>(kCQ) * kDim), ref_c(static_cast<size_t>(kCQ) * kDim);
            for (uint32_t round = 0u; round < 3u; ++round) {
                for (uint32_t way = 0u; way < 4u; ++way) {
                    std::vector<uint8_t> h_pr(static_cast<size_t>(kCSets) * rb_cmp);
                    std::vector<uint32_t> h_ps(kCSets), h_pt(kCSets);
                    std::vector<uint8_t> h_pw(kCSets);
                    for (uint32_t s = 0u; s < kCSets; ++s) {
                        const uint32_t r = round * kCSlots + way * kCSets + s;
                        const uint8_t tag = static_cast<uint8_t>((r / kCSets) & 0xFFu);
                        h_ctag[s] = strata::agx::ple_compact_set_way_tag(h_ctag[s], way, tag);
                        uint8_t* enc_dst = h_pr.data() + static_cast<size_t>(s) * rb_cmp;
                        strata::agx::ple_encode_host_row_to_compact(
                            h_uva + static_cast<size_t>(r) * rb, strata::agx::PleHostTableFormat::BF16,
                            mode, kDim, enc_dst);
                        const size_t slot = (static_cast<size_t>(s) << 2u) | static_cast<size_t>(way);
                        std::memcpy(h_cpool.data() + slot * rb_cmp, enc_dst, rb_cmp);
                        h_ps[s] = s;
                        h_pt[s] = h_ctag[s];
                        h_pw[s] = static_cast<uint8_t>(way);
                    }
                    check_cond(cudaMemcpyAsync(d_cpr, h_pr.data(), h_pr.size(), cudaMemcpyHostToDevice, st) == cudaSuccess &&
                               cudaMemcpyAsync(d_cps, h_ps.data(), kCSets * 4u, cudaMemcpyHostToDevice, st) == cudaSuccess &&
                               cudaMemcpyAsync(d_cpt, h_pt.data(), kCSets * 4u, cudaMemcpyHostToDevice, st) == cudaSuccess &&
                               cudaMemcpyAsync(d_cpw, h_pw.data(), kCSets, cudaMemcpyHostToDevice, st) == cudaSuccess,
                               "5c h2d");
                    strata::agx::cuda::ple_install_promoted_compact_agx(
                        d_cpr, d_cps, d_cpw, d_cpt, d_cpool, d_ctag, rb_cmp, kCSets, st);
                }
                strata::agx::cuda::ple_gather_sharded_compressed_agx(d_cqids, kCQ, cdesc, d_cout, st);
                check_cond(cudaStreamSynchronize(st) == cudaSuccess &&
                           cudaMemcpy(got_c.data(), d_cout, got_c.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess,
                           "5c sync+d2h");
                strata::agx::PleShardedCpuGatherStats cstats{};
                strata::agx::ple_gather_sharded_compressed_cpu_ref(cq_ids.data(), kCQ, cpu_desc, ref_c.data(), &cstats);
                check_cond(cstats.vram_hits == kCSlots && cstats.uva_misses == (kCQ - kCSlots),
                           "5c compact exact VRAM hit/miss count");
                check_cond(std::memcmp(got_c.data(), ref_c.data(), ref_c.size() * 4u) == 0,
                           "5c compact sharded forced eviction GPU vs CPU ref 0-ULP (no stale __ldg)");
            }
            cudaFree(d_ctag); cudaFree(d_cpool); cudaFree(d_cpr); cudaFree(d_cps);
            cudaFree(d_cpt); cudaFree(d_cpw); cudaFree(d_cqids); cudaFree(d_cout);
        }
        std::printf("[PASS] 5c: Compact Q8_0 & Int4-LUT 3-round forced eviction coherence (0-ULP vs CPU ref)\n");

        cudaStreamDestroy(st);
        cudaFreeHost(h_uva);
    }

    if (g_fail == 0) {
        std::printf("[PASS] ALL AGX PLE UVA / ASYMMETRIC / PROMOTION TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] %d failure(s) detected\n", g_fail);
    return 1;
}
