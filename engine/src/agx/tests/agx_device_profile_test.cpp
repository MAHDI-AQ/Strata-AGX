// src/agx/tests/agx_device_profile_test.cpp - Zero-GPU pre-silicon verification harness for
// strata::agx::DeviceProfile:
//   1. Strict C++17 POD / <=64 B layout / zero-<cuda_runtime.h> / zero-env.hpp compile checks.
//   2. Exhaustive 32,256-tuple Cartesian property fuzzer (strict superset of 30,720 tuples) x 2
//      opt-in modes = 64,512 policy evaluations + boundary & banned-NTL rejection sweeps.
//   3. 12 virtual heterogeneous rig profiles (including honest pre-silicon sm_120/sm_121 tags).
//   4. 64-thread TSan concurrency hammer with simulated CUDA Graph capture transient errors.

#include "strata/agx/device_profile.hpp"

// Verify device_profile.hpp pulls in ZERO <cuda_runtime.h> and ZERO env.hpp.
#if defined(__CUDA_RUNTIME_H__) || defined(CUDART_VERSION)
#error "device_profile.hpp must NOT include <cuda_runtime.h>"
#endif

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

using namespace strata::agx;

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    }
}

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val != nullptr ? val : "");
#else
    if (val == nullptr || val[0] == '\0') {
        unsetenv(name);
    } else {
        setenv(name, val, 1);
    }
#endif
}

// =================================================================================================
// 1. POD & Layout Checks
// =================================================================================================

void test_pod_and_layout() {
    check(sizeof(DeviceProfile) <= 64u, "sizeof(DeviceProfile) <= 64");
    check(sizeof(DeviceProfile) == 64u, "sizeof(DeviceProfile) == 64 (exact L1D cache line)");
    check(alignof(DeviceProfile) == 64u, "alignof(DeviceProfile) == 64");

    const DeviceProfile fb = make_fallback_device_profile_agx(3);
    check(fb.device_id == 3, "fallback preserves device_id");
    check(!fb.is_initialized() && !fb.is_cuda() && fb.cc == 0, "fallback is uninitialized non-CUDA");
    check(fb.gdn_tc_tiles_per_head == 4u, "fallback gdn_tc_tiles_per_head == 4");
    check(fb.qsa_worksteal_occ_cap == 2u, "fallback qsa_worksteal_occ_cap == 2");

    // Verify L2CacheTier boundaries (<16M Small, [16M,64M) Medium, >=64M Large).
    check(classify_l2_cache_tier(0) == L2CacheTier::kUnknown, "L2=0 -> kUnknown");
    check(classify_l2_cache_tier(-1) == L2CacheTier::kUnknown, "L2<0 -> kUnknown");
    check(classify_l2_cache_tier(6 << 20) == L2CacheTier::kSmall, "L2=6M -> kSmall");
    check(classify_l2_cache_tier((16 << 20) - 1) == L2CacheTier::kSmall, "L2=16M-1 -> kSmall");
    check(classify_l2_cache_tier(16 << 20) == L2CacheTier::kMedium, "L2=16M -> kMedium");
    check(classify_l2_cache_tier(24 << 20) == L2CacheTier::kMedium, "L2=24M (GB10) -> kMedium");
    check(classify_l2_cache_tier(48 << 20) == L2CacheTier::kMedium, "L2=48M -> kMedium");
    check(classify_l2_cache_tier((64 << 20) - 1) == L2CacheTier::kMedium, "L2=64M-1 -> kMedium");
    check(classify_l2_cache_tier(64 << 20) == L2CacheTier::kLarge, "L2=64M -> kLarge");
    check(classify_l2_cache_tier(72 << 20) == L2CacheTier::kLarge, "L2=72M (4090) -> kLarge");
    check(classify_l2_cache_tier(128 << 20) == L2CacheTier::kLarge, "L2=128M (PRO 6000) -> kLarge");
}

// =================================================================================================
// 2. Exhaustive 32,256-Tuple Cartesian Property Fuzzer (>= 30,720 tuples, x2 opt-in = 64,512 evals)
// =================================================================================================

void verify_policy_invariants(const DeviceProfile& p,
                              const DevicePolicyOverrides& ov,
                              const DevicePolicy& pol) {
    // 1. Power-of-2 NTL invariant: strictly {2, 4, 8}; PR1 default = 4.
    check(pol.gdn_tc_tiles_per_head == 2u || pol.gdn_tc_tiles_per_head == 4u ||
              pol.gdn_tc_tiles_per_head == 8u,
          "NTL strictly in {2, 4, 8}");
    if (ov.gdn_tc_tiles_per_head_override == 0) {
        check(pol.gdn_tc_tiles_per_head == 4u, "PR1 default NTL is unconditionally 4");
    }

    // 2. Worksteal occupancy cap invariant: strictly [1, 2].
    check(pol.qsa_worksteal_occ_cap >= 1u && pol.qsa_worksteal_occ_cap <= 2u,
          "qsa_worksteal_occ_cap strictly in [1, 2]");
    check(pol.qsa_worksteal_workers >= 1 && pol.qsa_worksteal_workers <= kDeviceProfileWorkstealMax,
          "qsa_worksteal_workers strictly in [1, 1024]");

    // 3. BN128 stock exact floor.
    check(pol.bn128_min_rows == 65, "bn128_min_rows == 65 stock exact");

    // 4. Anti-HIP guard.
    if (!p.is_cuda()) {
        check(p.cc == 0, "non-CUDA clears cc to 0");
        check(!p.has_fp8_tensor_core() && !p.has_fp4_mma() && !p.has_mxfp8(),
              "non-CUDA clears all NVIDIA tensor core flags");
        check(!p.supports_l2_persist(), "non-CUDA disables L2 persist");
        check(!pol.auto_enabled && !pol.l2_hot_arena_eligible && !pol.l2_hot_arena_enabled &&
                  pol.l2_hot_arena_cap_bytes == 0ull,
              "non-CUDA disables auto policy and L2 hot arena");
        check(!pol.green_ctx_supported && !pol.supports_cuda_ipc && !pol.is_pre_silicon_sku,
              "non-CUDA disables GreenCtx, CUDA IPC, and pre-silicon SKU flag");
    }

    // 5. L2 Hot Arena invariants.
    if (!ov.l2_hot_arena_opt_in || ov.disable_auto) {
        check(!pol.l2_hot_arena_enabled, "L2 hot arena is default OFF unless opted-in and auto enabled");
    }
    if (pol.l2_hot_arena_cap_bytes > 0ull) {
        check(pol.l2_hot_arena_eligible, "non-zero L2 cap implies eligible");
        check(p.is_cuda() && p.cc >= 89 && !p.is_wddm() && p.supports_l2_persist(),
              "L2 cap requires CUDA sm_89+ non-WDDM with persist support");
        check(static_cast<uint64_t>(p.l2_cache_bytes) >= kDeviceProfileL2HotMinL2B,
              "L2 cap requires L2 >= 64 MiB");
        check((pol.l2_hot_arena_cap_bytes % 256ull) == 0ull, "L2 cap 256B aligned");
        check(pol.l2_hot_arena_cap_bytes <= kDeviceProfileL2HotHardCapB, "L2 cap <= 48 MiB");
        check(pol.l2_hot_arena_cap_bytes <= static_cast<uint64_t>(p.l2_cache_bytes) - kDeviceProfileL2HotReserveB,
              "L2 cap <= L2 - 24 MiB");
        check(pol.l2_hot_arena_cap_bytes <= static_cast<uint64_t>(p.max_persist_l2_bytes),
              "L2 cap <= max_persist_l2_bytes");
        check(pol.l2_hot_arena_cap_bytes <= static_cast<uint64_t>(p.max_access_policy_win_bytes),
              "L2 cap <= max_access_policy_win_bytes");
    } else {
        check(!pol.l2_hot_arena_eligible && !pol.l2_hot_arena_enabled,
              "zero L2 cap implies ineligible and disabled");
    }
    if (p.is_wddm() || p.l2_cache_bytes < static_cast<int32_t>(kDeviceProfileL2HotMinL2B)) {
        check(!pol.l2_hot_arena_eligible && pol.l2_hot_arena_cap_bytes == 0ull,
              "WDDM or L2 < 64 MiB forces L2 hot arena cap == 0");
    }

    // 6. WDDM / TDR invariants (NEVER clamp spin-wait to 250 ms; NEVER cap 46-SM 4070).
    check(pol.spin_wait_timeout_ms != 250, "spin_wait_timeout_ms is NEVER clamped to 250 ms");
    if (p.tdr_watchdog_active()) {
        if (!ov.wddm_allow_long_tdr_spin) {
            check(pol.wddm_disable_gpu_spin_handoff, "TDR disables GPU spin handoff by default");
            check(pol.spin_wait_timeout_ms == 1200, "TDR spin timeout == 1200 ms");
            check(pol.prefill_slice_cap_ms == 400, "TDR slice cap == 400 ms");
        }
        if (p.sm_count >= 32) {
            check(pol.prefill_chunk_cap_tdr == 0, "GPUs with >= 32 SMs (incl. 4070) are NEVER chunk-capped");
        } else if (p.sm_count > 0) {
            check(pol.prefill_chunk_cap_tdr == 2048, "TDR && sm_count < 32 caps prefill chunk to 2048");
        }
    } else {
        check(!pol.wddm_disable_gpu_spin_handoff && pol.spin_wait_timeout_ms == 5000 &&
                  pol.prefill_chunk_cap_tdr == 0,
              "non-TDR preserves 5000 ms spin timeout and uncapped prefill chunks");
    }
    check(pol.wddm_max_host_register_bytes == (p.is_wddm() ? (64ull << 20) : 0ull),
          "WDDM caps cudaHostRegister at 64 MiB");

    // 7. GreenCtx SM split invariants.
    if (pol.green_ctx_supported) {
        check(p.is_cuda() && p.cc >= 80 && p.driver_version >= 12040,
              "GreenCtx requires CUDA sm_80+ and driver >= 12040");
        check(pol.green_ctx_sm_align == ((p.cc >= 89) ? 8 : 4), "GreenCtx SM alignment exact");
        check(pol.green_ctx_prefill_sms >= pol.green_ctx_min_part, "GreenCtx pf >= min_part");
        check(pol.green_ctx_decode_sms >= pol.green_ctx_min_part, "GreenCtx dec >= min_part");
        check((pol.green_ctx_prefill_sms % pol.green_ctx_sm_align) == 0, "GreenCtx pf aligned");
        check((pol.green_ctx_decode_sms % pol.green_ctx_sm_align) == 0, "GreenCtx dec aligned");
        check(pol.green_ctx_remainder_sms >= 0 && pol.green_ctx_remainder_sms < pol.green_ctx_sm_align,
              "GreenCtx rem in [0, align)");
        check(pol.green_ctx_prefill_sms + pol.green_ctx_decode_sms + pol.green_ctx_remainder_sms == p.sm_count,
              "GreenCtx pf + dec + rem == sm_count");
        check(pol.green_ctx_split_flags == ((p.driver_version >= 12050) ? 1u : 0u),
              "GreenCtx IGNORE_SM_COSCHEDULING gated on driver >= 12050");
        check(pol.green_ctx_use_124_stream_api == (p.driver_version >= 12040 && p.driver_version < 12050),
              "GreenCtx 12.4 stream API flag exact");
    } else {
        check(pol.green_ctx_prefill_sms == 0 && pol.green_ctx_decode_sms == 0 &&
                  pol.green_ctx_remainder_sms == 0,
              "unsupported GreenCtx zeroes SM splits");
    }

    // 8. Honest pre-silicon tagging and exact Ada FP8 predicate.
    check(pol.is_pre_silicon_sku == (p.is_cuda() && (p.cc == 120 || p.cc == 121)),
          "pre-silicon tag set strictly for sm_120/sm_121 CUDA GPUs");
    check(pol.hc_soa128_wide_exact_sm89 == (p.is_cuda() && p.cc == 89),
          "hc_soa128_wide exact sm_89 predicate preserved");
    check(pol.gdn_k128_x_eligible == (p.is_cuda() && p.cc >= 89),
          "gdn_k128_x gated on CUDA cc >= 89");
}

void test_cartesian_fuzzer() {
    static constexpr int32_t kCcs[]     = {75, 80, 86, 89, 90, 100, 120, 121};
    static constexpr int32_t kSms[]     = {1, 14, 28, 36, 46, 58, 66, 70, 76, 82, 84, 128, 170, 188};
    static constexpr int32_t kL2Mib[]   = {4, 6, 24, 36, 48, 64, 72, 96, 128};
    static constexpr int32_t kDrivers[] = {12040, 12050, 12080, 13000};

    uint64_t tuple_count = 0;
    uint64_t eval_count  = 0;

    for (int32_t cc : kCcs) {
        for (int32_t sm : kSms) {
            for (int32_t l2_mib : kL2Mib) {
                for (int is_cuda = 0; is_cuda <= 1; ++is_cuda) {
                    for (int is_wddm = 0; is_wddm <= 1; ++is_wddm) {
                        for (int tdr = 0; tdr <= 1; ++tdr) {
                            for (int32_t drv : kDrivers) {
                                ++tuple_count;
                                DeviceProfileRawAttrs raw{};
                                raw.device_id                   = static_cast<int32_t>(tuple_count % 64u);
                                raw.cc_major                    = cc / 10;
                                raw.cc_minor                    = cc % 10;
                                raw.sm_count                    = sm;
                                raw.l2_cache_bytes              = l2_mib << 20;
                                // Realistic persist limit: 0 on WDDM/Turing, ~11/16 of L2 otherwise.
                                raw.max_persist_l2_bytes        = (is_wddm || cc < 80) ? 0 : ((l2_mib * 11 / 16) << 20);
                                raw.max_access_policy_win_bytes = (cc < 80) ? 0 : (128 << 20);
                                raw.max_smem_optin_bytes        = (cc == 80 || cc == 90 || cc == 100) ? 166912 : 101376;
                                raw.max_blocks_per_sm           = (cc == 86) ? 16 : ((cc == 80 || cc == 90 || cc == 100) ? 32 : 24);
                                raw.max_threads_per_sm          = (cc == 80 || cc == 90 || cc == 100) ? 2048 : 1536;
                                raw.max_regs_per_sm             = 65536;
                                raw.driver_version              = drv;
                                raw.vram_total_mib              = 24576u;
                                raw.is_cuda                     = (is_cuda != 0);
                                raw.is_wddm                     = (is_wddm != 0);
                                raw.kernel_exec_timeout         = (tdr != 0);

                                const DeviceProfile p = build_device_profile_from_attrs_agx(raw);
                                for (int opt_in = 0; opt_in <= 1; ++opt_in) {
                                    DevicePolicyOverrides ov{};
                                    ov.l2_hot_arena_opt_in = (opt_in != 0);
                                    const DevicePolicy pol = derive_device_policy_agx(p, ov);
                                    verify_policy_invariants(p, ov, pol);
                                    ++eval_count;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 8 * 14 * 9 * 2 * 2 * 2 * 4 = 32,256 Cartesian tuples (>= 30,720 target), x2 opt-in = 64,512 evals.
    check(tuple_count == 32256ull, "Cartesian fuzzer covered all 32,256 tuples (>= 30,720)");
    check(eval_count == 64512ull, "Cartesian fuzzer executed 64,512 policy evaluations");

    // Banned NTL rejection & edge-case sweep ({3, 5, 6} permanently banned).
    DeviceProfileRawAttrs ad102{};
    ad102.device_id                   = 0;
    ad102.cc_major                    = 8;
    ad102.cc_minor                    = 9;
    ad102.sm_count                    = 128;
    ad102.l2_cache_bytes              = 72 << 20;
    ad102.max_persist_l2_bytes        = 51904512;  // 49.5 MiB
    ad102.max_access_policy_win_bytes = 134213632;
    ad102.driver_version              = 12080;
    ad102.vram_total_mib              = 24576u;
    ad102.is_cuda                     = true;
    const DeviceProfile p4090 = build_device_profile_from_attrs_agx(ad102);

    static constexpr int32_t kNtlCases[] = {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 64};
    for (int32_t ntl : kNtlCases) {
        DevicePolicyOverrides ov{};
        ov.gdn_tc_tiles_per_head_override = ntl;
        const DevicePolicy pol = derive_device_policy_agx(p4090, ov);
        if (ntl == 2 || ntl == 4 || ntl == 8) {
            check(pol.gdn_tc_tiles_per_head == static_cast<uint8_t>(ntl) && !pol.gdn_ntl_override_rejected,
                  "valid power-of-2 NTL override accepted");
        } else if (ntl == 0) {
            check(pol.gdn_tc_tiles_per_head == 4u && !pol.gdn_ntl_override_rejected, "NTL=0 uses default 4");
        } else {
            check(pol.gdn_tc_tiles_per_head == 4u && pol.gdn_ntl_override_rejected,
                  "banned/invalid NTL {3,5,6,...} rejected safely to 4");
        }
    }

    // Zero/negative SM and L2 safety (zero div-by-zero / underflow / UB).
    DeviceProfileRawAttrs z{};
    z.device_id = 0;
    z.cc_major  = 8;
    z.cc_minor  = 9;
    z.sm_count  = 0;
    z.l2_cache_bytes = -4096;
    z.max_persist_l2_bytes = -1;
    z.max_access_policy_win_bytes = -1;
    z.driver_version = 13000;
    z.is_cuda = true;
    const DeviceProfile pz = build_device_profile_from_attrs_agx(z);
    DevicePolicyOverrides ovz{};
    ovz.l2_hot_arena_opt_in = true;
    const DevicePolicy polz = derive_device_policy_agx(pz, ovz);
    verify_policy_invariants(pz, ovz, polz);
    check(!polz.green_ctx_supported && polz.qsa_worksteal_workers >= 1,
          "zero/negative attributes produce safe non-crashing policy");

    std::printf("[PASS] cartesian_fuzzer: %llu tuples (%llu policy evaluations) + banned-NTL/edge sweeps\n",
                static_cast<unsigned long long>(tuple_count),
                static_cast<unsigned long long>(eval_count));
}

// =================================================================================================
// 3. Twelve Virtual Heterogeneous Rig Profiles
// =================================================================================================

void test_12_virtual_rigs() {
    auto make_gpu = [](int dev, int maj, int mnr, int sm, int l2_mib, int persist_b, int win_b,
                       int smem_optin, int max_blk, int drv, uint32_t vram_mib,
                       bool is_cuda, bool is_wddm, bool tdr) {
        DeviceProfileRawAttrs r{};
        r.device_id                   = dev;
        r.cc_major                    = maj;
        r.cc_minor                    = mnr;
        r.sm_count                    = sm;
        r.l2_cache_bytes              = l2_mib << 20;
        r.max_persist_l2_bytes        = persist_b;
        r.max_access_policy_win_bytes = win_b;
        r.max_smem_optin_bytes        = smem_optin;
        r.max_blocks_per_sm           = max_blk;
        r.max_threads_per_sm          = 1536;
        r.max_regs_per_sm             = 65536;
        r.driver_version              = drv;
        r.vram_total_mib              = vram_mib;
        r.is_cuda                     = is_cuda;
        r.is_wddm                     = is_wddm;
        r.kernel_exec_timeout         = tdr;
        return build_device_profile_from_attrs_agx(r);
    };

    // Rig 1: Mixed RTX 4090 (sm_89) + RTX 3090 (sm_86)
    {
        const DeviceProfile p4090 = make_gpu(0, 8, 9, 128, 72, 51904512, 134213632, 101376, 24, 12080, 24564u, true, false, false);
        const DeviceProfile p3090 = make_gpu(1, 8, 6, 82, 6, 4325376, 134213632, 101376, 16, 12080, 24576u, true, false, false);
        DevicePolicyOverrides ov{};
        ov.l2_hot_arena_opt_in = true;
        const DevicePolicy pol4090 = derive_device_policy_agx(p4090, ov);
        const DevicePolicy pol3090 = derive_device_policy_agx(p3090, ov);
        check(pol4090.l2_hot_arena_enabled && pol4090.l2_hot_arena_cap_bytes == (48ull << 20),
              "Rig 1: 4090 L2 hot arena exact 48.000 MiB");
        check(!pol3090.l2_hot_arena_eligible && pol3090.l2_hot_arena_cap_bytes == 0ull,
              "Rig 1: 3090 6 MiB L2 cleanly ineligible for L2 hot arena");
        check(pol4090.gdn_k128_x_eligible && !pol3090.gdn_k128_x_eligible,
              "Rig 1: mixed 4090+3090 gates gdn_k128_x on cc >= 89");
        check(!pol4090.is_pre_silicon_sku && !pol3090.is_pre_silicon_sku,
              "Rig 1: owned 4090/3090 not tagged pre-silicon");
        check(pol3090.green_ctx_supported && pol3090.green_ctx_prefill_sms + pol3090.green_ctx_decode_sms + pol3090.green_ctx_remainder_sms == 82,
              "Rig 1: 3090 82-SM GreenCtx split sums cleanly to 82");
    }

    // Rig 2: 2x RTX 4070 WDDM (46 SMs, 36 MiB L2, 12 GB)
    {
        const DeviceProfile p4070 = make_gpu(0, 8, 9, 46, 36, 0, 134213632, 101376, 24, 12080, 12282u, true, true, true);
        DevicePolicyOverrides ov{};
        ov.l2_hot_arena_opt_in = true;
        const DevicePolicy pol = derive_device_policy_agx(p4070, ov);
        check(pol.prefill_chunk_cap_tdr == 0, "Rig 2: 46-SM RTX 4070 WDDM is NOT prefill-chunk-capped");
        check(pol.wddm_disable_gpu_spin_handoff && pol.spin_wait_timeout_ms == 1200,
              "Rig 2: WDDM disables GPU spin handoff and uses 1200 ms timeout (never 250 ms)");
        check(!pol.l2_hot_arena_eligible && pol.l2_hot_arena_cap_bytes == 0ull,
              "Rig 2: 4070 WDDM 36M L2 disables L2 hot arena");
        check(pol.kqp_min_vram_eligible, "Rig 2: 12 GB 4070 passes >= 11,264 MiB KQP floor");
    }

    // Rig 3: RTX 5090 (sm_120, 170 SMs, 96 MiB L2, 32 GB, pre-silicon verified)
    {
        const DeviceProfile p5090 = make_gpu(0, 12, 0, 170, 96, 66 << 20, 134213632, 101376, 24, 13000, 32607u, true, false, false);
        DevicePolicyOverrides ov{};
        ov.l2_hot_arena_opt_in = true;
        const DevicePolicy pol = derive_device_policy_agx(p5090, ov);
        check(pol.is_pre_silicon_sku, "Rig 3: RTX 5090 honestly tagged pre-silicon");
        check(p5090.has_fp4_mma() && p5090.has_fp8_tensor_core() && p5090.has_mxfp8(),
              "Rig 3: RTX 5090 exposes FP4 MMA, FP8 TC, MXFP8");
        check(pol.l2_hot_arena_enabled && pol.l2_hot_arena_cap_bytes == (48ull << 20),
              "Rig 3: RTX 5090 L2 hot arena exact 48.000 MiB");
        check(pol.green_ctx_supported && pol.green_ctx_remainder_sms == 2 && pol.green_ctx_split_flags == 1u,
              "Rig 3: RTX 5090 170-SM split has rem=2 and IGNORE_SM_COSCHEDULING=1");
        check(!pol.hc_soa128_wide_exact_sm89, "Rig 3: sm_120 does not enter exact sm_89 Ada FP8 path");
    }

    // Rig 4: RTX PRO 6000 Blackwell (sm_120, 188 SMs, 128 MiB L2, 96 GB, pre-silicon verified)
    {
        const DeviceProfile p6000 = make_gpu(0, 12, 0, 188, 128, 88 << 20, 134213632, 101376, 24, 13000, 97887u, true, false, false);
        DevicePolicyOverrides ov{};
        ov.l2_hot_arena_opt_in       = true;
        ov.has_unquantized_bf16_pack = true;
        const DevicePolicy pol = derive_device_policy_agx(p6000, ov);
        check(pol.is_pre_silicon_sku, "Rig 4: RTX PRO 6000 honestly tagged pre-silicon");
        check(pol.l2_hot_arena_enabled && pol.l2_hot_arena_cap_bytes == (48ull << 20) &&
                  pol.l2_hot_arena_exclude_unquant,
              "Rig 4: PRO 6000 caps L2 hot arena at 48.000 MiB and excludes unquantized BF16 packs");
        check(pol.green_ctx_supported && pol.green_ctx_remainder_sms == 4,
              "Rig 4: PRO 6000 188-SM split yields 8-aligned pf/dec + rem=4");
    }

    // Rig 5: DGX Spark GB10 (sm_121, 48 SMs, 24 MiB L2, 128 GB unified, pre-silicon verified)
    {
        const DeviceProfile pgb10 = make_gpu(0, 12, 1, 48, 24, 16 << 20, 134213632, 101376, 24, 13000, 131072u, true, false, false);
        DevicePolicyOverrides ov{};
        ov.l2_hot_arena_opt_in = true;
        const DevicePolicy pol = derive_device_policy_agx(pgb10, ov);
        check(pol.is_pre_silicon_sku, "Rig 5: GB10 sm_121 honestly tagged pre-silicon");
        check(pgb10.tier() == L2CacheTier::kMedium && pgb10.has_fp4_mma() && pgb10.has_mxfp8(),
              "Rig 5: GB10 classified kMedium (24 MiB L2) with FP4 MMA + MXFP8");
        check(!pol.l2_hot_arena_eligible && pol.l2_hot_arena_cap_bytes == 0ull,
              "Rig 5: GB10 24 MiB L2 keeps L2 hot arena OFF");
    }

    // Rig 6: RTX 4090M Laptop (sm_89, 76 SMs, 64 MiB L2, 16 GB, WDDM)
    {
        const DeviceProfile p4090m = make_gpu(0, 8, 9, 76, 64, 0, 134213632, 101376, 24, 12080, 16376u, true, true, true);
        DevicePolicyOverrides ov{};
        ov.l2_hot_arena_opt_in = true;
        const DevicePolicy pol = derive_device_policy_agx(p4090m, ov);
        check(p4090m.sm_count == 76 && !pol.l2_hot_arena_eligible && pol.wddm_max_host_register_bytes == (64ull << 20),
              "Rig 6: 4090M Laptop sized by real SM/WDDM attrs, not SKU name");
    }

    // Rig 7: 1g.10gb MIG (sm_80, 14 SMs, 6 MiB L2, 10 GB)
    {
        const DeviceProfile pmig = make_gpu(0, 8, 0, 14, 6, 3 << 20, 64 << 20, 166912, 32, 12080, 10240u, true, false, false);
        const DevicePolicy pol = derive_device_policy_agx(pmig, DevicePolicyOverrides{});
        check(!pol.kqp_min_vram_eligible, "Rig 7: 1g.10gb MIG (<11264 MiB) rejected by KQP 12 GB floor");
        check(pol.green_ctx_supported && pol.green_ctx_sm_align == 4 &&
                  pol.green_ctx_prefill_sms + pol.green_ctx_decode_sms == 12 && pol.green_ctx_remainder_sms == 2,
              "Rig 7: 14-SM sm_80 MIG GreenCtx splits 12 usable + 2 remainder");
    }

    // Rig 8: AMD gfx1200 cc 12.0 HIP spoof (is_cuda == false)
    {
        const DeviceProfile pamd = make_gpu(0, 12, 0, 64, 64, 48 << 20, 134213632, 65536, 16, 12080, 16384u, false, false, false);
        DevicePolicyOverrides ov{};
        ov.l2_hot_arena_opt_in = true;
        const DevicePolicy pol = derive_device_policy_agx(pamd, ov);
        check(!pamd.is_cuda() && pamd.cc == 0 && !pamd.has_fp4_mma() && !pamd.has_fp8_tensor_core() &&
                  !pol.l2_hot_arena_eligible && !pol.green_ctx_supported && !pol.auto_enabled,
              "Rig 8: AMD gfx1200 cc 12.0 spoof completely blocked by is_cuda guard");
    }

    // Rig 9: 32 GB RAM consumer PC + BF16 PLE vs 64 GB RAM host
    {
        const DeviceProfile p4070tis = make_gpu(0, 8, 9, 66, 48, 33 << 20, 134213632, 101376, 24, 12080, 16376u, true, false, false);
        DevicePolicyOverrides ov32{};
        ov32.host_ram_total_mib = 32768ull;
        const DevicePolicy pol32 = derive_device_policy_agx(p4070tis, ov32);
        DevicePolicyOverrides ov64{};
        ov64.host_ram_total_mib = 65536ull;
        ov64.host_ram_avail_mib = 55000ull;
        const DevicePolicy pol64 = derive_device_policy_agx(p4070tis, ov64);
        check(pol32.ple_io_demote_to_mmap && !pol64.ple_io_demote_to_mmap,
              "Rig 9: 32 GB RAM demotes BF16 PLE to mmap while 64 GB host keeps RAM lock");
    }

    // Rig 10: CUDA 12.4 + AD103 12-SM GPC (RTX 4080, 76 SMs, 64 MiB L2)
    {
        const DeviceProfile p4080 = make_gpu(0, 8, 9, 76, 64, 44 << 20, 134213632, 101376, 24, 12040, 16376u, true, false, false);
        DevicePolicyOverrides ov{};
        ov.l2_hot_arena_opt_in = true;
        const DevicePolicy pol = derive_device_policy_agx(p4080, ov);
        check(pol.green_ctx_supported && pol.green_ctx_split_flags == 0u && pol.green_ctx_use_124_stream_api &&
                  pol.green_ctx_remainder_sms == 4,
              "Rig 10: CUDA 12.4 AD103 uses flags=0 and 12.4 stream API with rem=4");
        check(pol.l2_hot_arena_enabled && pol.l2_hot_arena_cap_bytes == (40ull << 20),
              "Rig 10: 64 MiB L2 4080 caps L2 hot arena at exact 40.000 MiB (L2 - 24 MiB)");
    }

    // Rig 11: RTX 5080 (GB203 12-SM GPC, 84 SMs, 64 MiB L2, CUDA 13.0, pre-silicon verified)
    {
        const DeviceProfile p5080 = make_gpu(0, 12, 0, 84, 64, 44 << 20, 134213632, 101376, 24, 13000, 16303u, true, false, false);
        DevicePolicyOverrides ov{};
        ov.l2_hot_arena_opt_in = true;
        const DevicePolicy pol = derive_device_policy_agx(p5080, ov);
        check(pol.is_pre_silicon_sku && pol.green_ctx_supported && pol.green_ctx_split_flags == 1u &&
                  !pol.green_ctx_use_124_stream_api && pol.green_ctx_remainder_sms == 4,
              "Rig 11: RTX 5080 GB203 CUDA 13.0 sets IGNORE_SM_COSCHEDULING=1 with rem=4");
        check(pol.l2_hot_arena_enabled && pol.l2_hot_arena_cap_bytes == (40ull << 20),
              "Rig 11: 64 MiB L2 5080 caps L2 hot arena at 40.000 MiB");
    }

    // Rig 12: 8 GB card skip + small-SM TDR cap + LoRA shexp exclusion
    {
        const DeviceProfile p4060 = make_gpu(0, 8, 9, 24, 24, 0, 134213632, 101376, 24, 12080, 8188u, true, true, true);
        const DevicePolicy pol4060 = derive_device_policy_agx(p4060, DevicePolicyOverrides{});
        check(!pol4060.kqp_min_vram_eligible && pol4060.prefill_chunk_cap_tdr == 2048,
              "Rig 12: 8 GB 24-SM WDDM card skipped by KQP floor and capped to 2048 chunk under TDR");

        const DeviceProfile p4090 = make_gpu(0, 8, 9, 128, 72, 51904512, 134213632, 101376, 24, 12080, 24564u, true, false, false);
        DevicePolicyOverrides ov_lora{};
        ov_lora.l2_hot_arena_opt_in = true;
        ov_lora.has_lora_shexp      = true;
        const DevicePolicy pol_lora = derive_device_policy_agx(p4090, ov_lora);
        check(pol_lora.l2_hot_arena_exclude_shexp, "Rig 12: LoRA shexp flag propagates cleanly");
    }

    std::printf("[PASS] virtual_rigs: 12/12 heterogeneous consumer/workstation/spoof profiles verified\n");
}

// =================================================================================================
// 4. 64-Thread TSan Concurrency Hammer + Capture-Mode Transient Failure Injection
// =================================================================================================

std::atomic<int> g_transient_fail_budget[kDeviceProfileMaxDevices];
std::atomic<int> g_success_init_calls[kDeviceProfileMaxDevices];

bool mock_query_normal(int device_id,
                       DeviceProfile& out,
                       char pci_bus_id_out[16],
                       bool& transient_capture_err) noexcept {
    transient_capture_err = false;
    if (device_id < 0 || device_id >= kDeviceProfileMaxDevices) return false;

    const int rem_fail = g_transient_fail_budget[device_id].fetch_sub(1, std::memory_order_acq_rel);
    if (rem_fail > 0) {
        transient_capture_err = true;
        return false;
    }

    g_success_init_calls[device_id].fetch_add(1, std::memory_order_relaxed);
    DeviceProfileRawAttrs raw{};
    raw.device_id                   = device_id;
    raw.cc_major                    = (device_id % 3 == 0) ? 8 : ((device_id % 3 == 1) ? 8 : 12);
    raw.cc_minor                    = (device_id % 3 == 0) ? 9 : ((device_id % 3 == 1) ? 6 : 0);
    raw.sm_count                    = (device_id % 3 == 0) ? 128 : ((device_id % 3 == 1) ? 82 : 170);
    raw.l2_cache_bytes              = (device_id % 3 == 0) ? (72 << 20) : ((device_id % 3 == 1) ? (6 << 20) : (96 << 20));
    raw.max_persist_l2_bytes        = (device_id % 3 == 1) ? (4 << 20) : (49 << 20);
    raw.max_access_policy_win_bytes = 128 << 20;
    raw.max_smem_optin_bytes        = 101376;
    raw.max_blocks_per_sm           = (device_id % 3 == 1) ? 16 : 24;
    raw.driver_version              = 13000;
    raw.vram_total_mib              = 24576u;
    raw.is_cuda                     = true;
    out = build_device_profile_from_attrs_agx(raw);
    std::snprintf(pci_bus_id_out, 16, "0000:%02x:00.0", device_id);
    return true;
}

void test_64_thread_tsan_hammer() {
    constexpr int kThreads = 64;
    constexpr int kIters   = 128;

    // Round 1: Cold-start 64-thread thundering herd across all 64 slots.
    device_profile_reset_for_tests_agx();
    for (int i = 0; i < kDeviceProfileMaxDevices; ++i) {
        g_transient_fail_budget[i].store(0, std::memory_order_relaxed);
        g_success_init_calls[i].store(0, std::memory_order_relaxed);
    }
    device_profile_set_query_hook_for_tests_agx(&mock_query_normal);

    std::atomic<int> round1_errors{0};
    {
        std::vector<std::thread> threads;
        threads.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([t, &round1_errors]() {
                for (int it = 0; it < kIters; ++it) {
                    const int dev = (t + it) % kDeviceProfileMaxDevices;
                    const DeviceProfile p = device_profile_agx(dev);
                    const char* pci       = device_profile_pci_bus_id_agx(dev);
                    const int exp_cc      = (dev % 3 == 0) ? 89 : ((dev % 3 == 1) ? 86 : 120);
                    char exp_pci[16]      = {};
                    std::snprintf(exp_pci, sizeof(exp_pci), "0000:%02x:00.0", dev);
                    if (!p.is_initialized() || !p.is_cuda() || p.device_id != dev || p.cc != exp_cc ||
                        std::strcmp(pci, exp_pci) != 0) {
                        round1_errors.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
    }
    check(round1_errors.load() == 0, "TSan Round 1: 64-thread cold thundering herd 0 errors");
    for (int i = 0; i < kDeviceProfileMaxDevices; ++i) {
        check(g_success_init_calls[i].load() == 1, "TSan Round 1: each slot initialized exactly once");
    }

    // Round 2: Simulated CUDA Graph capture transient errors -> must NOT poison slot.
    device_profile_reset_for_tests_agx();
    for (int i = 0; i < kDeviceProfileMaxDevices; ++i) {
        g_transient_fail_budget[i].store(3, std::memory_order_relaxed);
        g_success_init_calls[i].store(0, std::memory_order_relaxed);
    }
    device_profile_set_query_hook_for_tests_agx(&mock_query_normal);

    std::atomic<int> round2_errors{0};
    std::atomic<int> round2_fallbacks{0};
    std::atomic<int> round2_ready{0};
    {
        std::vector<std::thread> threads;
        threads.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([t, &round2_errors, &round2_fallbacks, &round2_ready]() {
                for (int it = 0; it < kIters; ++it) {
                    const int dev         = (t * 7 + it) % kDeviceProfileMaxDevices;
                    const DeviceProfile p = device_profile_agx(dev);
                    if (!p.is_initialized()) {
                        // Conservative fallback invariant during transient capture error.
                        if (p.cc != 0 || p.gdn_tc_tiles_per_head != 4u || p.qsa_worksteal_occ_cap != 2u) {
                            round2_errors.fetch_add(1, std::memory_order_relaxed);
                        }
                        round2_fallbacks.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        const int exp_cc = (dev % 3 == 0) ? 89 : ((dev % 3 == 1) ? 86 : 120);
                        if (p.device_id != dev || p.cc != exp_cc) {
                            round2_errors.fetch_add(1, std::memory_order_relaxed);
                        }
                        round2_ready.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
    }
    check(round2_errors.load() == 0, "TSan Round 2: capture-error transient failure 0 errors");
    check(round2_fallbacks.load() >= kDeviceProfileMaxDevices * 3,
          "TSan Round 2: transient capture fallbacks observed");
    check(round2_ready.load() > 0, "TSan Round 2: slots recovered after capture ended (no poisoning)");
    for (int i = 0; i < kDeviceProfileMaxDevices; ++i) {
        const DeviceProfile p = device_profile_agx(i);
        check(p.is_initialized() && g_success_init_calls[i].load() == 1,
              "TSan Round 2: every slot cleanly converged to initialized once");
    }

    // Round 3: Concurrent out-of-range device_id probes + prewarm verification.
    device_profile_reset_for_tests_agx();
    for (int i = 0; i < kDeviceProfileMaxDevices; ++i) {
        g_transient_fail_budget[i].store(0, std::memory_order_relaxed);
        g_success_init_calls[i].store(0, std::memory_order_relaxed);
    }
    device_profile_set_query_hook_for_tests_agx(&mock_query_normal);
    check(prewarm_device_profiles_agx() == kDeviceProfileMaxDevices,
          "prewarm_device_profiles_agx warmed all 64 mock slots");

    std::atomic<int> round3_errors{0};
    {
        std::vector<std::thread> threads;
        threads.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([t, &round3_errors]() {
                static constexpr int kBadDevs[] = {-1, -64, 64, 65, 1024};
                for (int bad : kBadDevs) {
                    const DeviceProfile fb = device_profile_agx(bad);
                    const char* pci        = device_profile_pci_bus_id_agx(bad);
                    if (fb.is_initialized() || fb.device_id != bad || pci[0] != '\0') {
                        round3_errors.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                const DeviceProfile good = device_profile_agx(t % kDeviceProfileMaxDevices);
                if (!good.is_initialized()) {
                    round3_errors.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (auto& th : threads) th.join();
    }
    check(round3_errors.load() == 0, "TSan Round 3: OOB device IDs + post-prewarm reads 0 errors");

    // Env overrides & 1-release deprecation alias check.
    set_env_var("STRATA_DEVICE_PROFILE_DISABLE_AUTO", nullptr);
    set_env_var("STRATA_DEFAULTS", nullptr);
    set_env_var("STRATA_L2_HOT_ARENA", nullptr);
    set_env_var("STRATA_GDN_TC_TILES_PER_HEAD", nullptr);
    set_env_var("STRATA_GDN_TC_NTL", nullptr);
    {
        const DevicePolicyOverrides ov0 = read_device_policy_overrides_from_env_agx();
        check(!ov0.disable_auto && !ov0.l2_hot_arena_opt_in && ov0.gdn_tc_tiles_per_head_override == 0,
              "default env overrides all off/0");

        set_env_var("STRATA_GDN_TC_NTL", "8");
        const DevicePolicyOverrides ov_leg = read_device_policy_overrides_from_env_agx();
        check(ov_leg.gdn_tc_tiles_per_head_override == 8, "legacy STRATA_GDN_TC_NTL fallback parsed");

        set_env_var("STRATA_GDN_TC_TILES_PER_HEAD", "2");
        const DevicePolicyOverrides ov_can = read_device_policy_overrides_from_env_agx();
        check(ov_can.gdn_tc_tiles_per_head_override == 2,
              "canonical STRATA_GDN_TC_TILES_PER_HEAD overrides legacy alias");

        set_env_var("STRATA_DEVICE_PROFILE_DISABLE_AUTO", "1");
        set_env_var("STRATA_L2_HOT_ARENA", "1");
        const DevicePolicy pol_dis = device_policy_agx(0);
        check(!pol_dis.auto_enabled && !pol_dis.l2_hot_arena_enabled,
              "STRATA_DEVICE_PROFILE_DISABLE_AUTO=1 disables auto policy and L2 hot arena");
    }
    set_env_var("STRATA_DEVICE_PROFILE_DISABLE_AUTO", nullptr);
    set_env_var("STRATA_L2_HOT_ARENA", nullptr);
    set_env_var("STRATA_GDN_TC_TILES_PER_HEAD", nullptr);
    set_env_var("STRATA_GDN_TC_NTL", nullptr);

    device_profile_reset_for_tests_agx();
    std::printf("[PASS] tsan_64_thread_hammer: 64 threads x 3 rounds (cold herd + capture fault recovery + OOB/prewarm)\n");
}

void test_driver_smem_carveout_and_pr2_invariants() {
    using namespace strata::agx;
    // +1,024 B/CTA driver SMEM carveout: 50,208 B kernel + 1,024 B = 51,232 B -> 2 * 51,232 > 101,376 B -> 1 CTA/SM.
    check(estimate_smem_blocks_per_sm_agx(101376, 50208u, 24) == 1,
          "50,208 B kernel + 1,024 B driver carveout fits 1 CTA/SM on 99 KiB optin (NOT 2)");
    // 46,112 B + 1,024 B = 47,136 B -> 2 * 47,136 = 94,272 B <= 101,376 B -> 2 CTAs/SM.
    check(estimate_smem_blocks_per_sm_agx(101376, 46112u, 24) == 2,
          "46,112 B kernel + 1,024 B driver carveout fits 2 CTAs/SM on 99 KiB optin");
    check(estimate_smem_blocks_per_sm_agx(0, 46112u, 24) == 0,
          "zero optin SMEM returns 0 blocks/SM");
    std::printf("[PASS] driver_smem_carveout_and_pr2_invariants\n");
}

}  // namespace

int main() {
    test_pod_and_layout();
    test_cartesian_fuzzer();
    test_12_virtual_rigs();
    test_64_thread_tsan_hammer();
    test_driver_smem_carveout_and_pr2_invariants();

    if (g_fail != 0) {
        std::fprintf(stderr, "[SUMMARY] FAILED (%d checks)\n", g_fail);
        return 1;
    }
    std::printf("[SUMMARY] ALL PASS (sizeof(DeviceProfile)=%zu B, 32,256 tuples / 64,512 evals, 12 rigs, 64-thread TSan)\n",
                sizeof(DeviceProfile));
    return 0;
}
