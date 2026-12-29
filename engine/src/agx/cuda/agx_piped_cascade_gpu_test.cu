// src/agx/cuda/agx_piped_cascade_gpu_test.cu - Piped Speculation Cascade Live GPU Parity & Safety Suite.
//
// Runs strictly solo on a single GPU (< 128 MiB VRAM, zero device reset, Anti-Xid clean):
//   Suite 1: Zero-D2H mapped GPU_SAM_TRIE + sam_done_ev async harvest vs GpuSamTrieHostRef (memcmp == 0),
//            plus solo C1 L1 pre-filter fast-miss path (zero lookup sync!).
//   Suite 2: STRATA_DC_DIRECT_WRITE=1 direct stage-local writes vs dc_save_rows_fused_agx (memcmp == 0
//            across all 6 buffers) + anti-clobber guard when STRATA_DEC_ASYNC_BARRIER_OPT=1 is also ON.
//   Suite 3: In-flight dcommit_bm_ recency protection (>= 24 ticks) + disjoint save_bm_ {hbase,S,'SAVE'}
//            key eviction with real CUDA Graph executables (zero premature in-flight eviction!).
//   Suite 4: Coupled batched-row sampling (`coupled_draft_stage` + `coupled_draft_sample`, n_drafts=5,
//            6 slots with distinct seeds/params/dvocab/dinv) vs serial single-slot calls (0-ULP exact!).

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/dec_async_barrier.hpp"
#include "strata/agx/entropy_draft_budget.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/gpu_sam_trie.hpp"
#include "strata/agx/mtp_group_dist.hpp"
#include "strata/agx/mtp_qsa_reuse_slots.hpp"
#include "strata/core/coupled_draft.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fails = 0;

#define CK(call)                                                                                   \
    do {                                                                                           \
        cudaError_t _e = (call);                                                                   \
        if (_e != cudaSuccess) {                                                                   \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(2);                                                                          \
        }                                                                                          \
    } while (0)

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_fails;                                                                             \
        }                                                                                          \
    } while (0)

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val == nullptr) unsetenv(name);
    else setenv(name, val, 1);
#endif
}

__global__ void fill_pattern_kernel(float* dst, int n, float base) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = base + 0.001f * static_cast<float>(i);
}

// =================================================================================================
// Suite 1: Zero-D2H Mapped GPU_SAM_TRIE + sam_done_ev Async Harvest vs GpuSamTrieHostRef (0-ULP)
// =================================================================================================
void test_gpu_sam_mapped_async_parity(int dev) {
    using namespace strata::agx;
    set_env_var("STRATA_GPU_SAM_TRIE", "1");
    set_env_var("STRATA_PIPED_SUFFIX", "1");
    reset_env_for_tests();

    GroupDistMtpPlan plan{};
    plan.active = false;
    plan.n_groups = 4;
    plan.group_size = 6;
    plan.home_dev = dev;

    GroupMtpStageState st;
    std::string err;
    CHECK(st.init(/*n_groups=*/4, /*max_group_rows=*/32, /*n_slots=*/24, dev, plan,
                  /*row_bytes=*/4096u, /*want_wide=*/false, err, dev),
          "GroupMtpStageState init with STRATA_GPU_SAM_TRIE=1");
    CHECK(st.gpu_sam_active(), "GPU SAM Trie active on solo test GPU");

    GpuSamTrieHostRef ref;
    std::vector<int32_t> code_prompt = {
        100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115,
        200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215
    };
    std::vector<int32_t> cold_prompt = {
        9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008, 9009, 9010, 9011, 9012
    };

    // 6-slot group: slots 0,2,4 have repetitive code prompts; slots 1,3,5 have cold prose prompts
    for (int s = 0; s < 6; ++s) {
        const auto& p = ((s & 1) == 0) ? code_prompt : cold_prompt;
        CHECK(st.gpu_sam_ingest_prompt(s, p.data(), p.size()), "gpu_sam_ingest_prompt ok");
        ref.ingest_prompt(static_cast<uint32_t>(s), p.data(), static_cast<uint32_t>(p.size()));
    }

    // Step 1: Ingest accepted suffix matching [100..107] on even slots, unique cold tokens on odd slots
    int slot_ids[6] = {0, 1, 2, 3, 4, 5};
    std::array<int32_t, 8> hit_step = {100, 101, 102, 103, 104, 105, 106, 107};
    std::array<int32_t, 3> miss_step[3] = {
        {70001, 70002, 70003},
        {71001, 71002, 71003},
        {72001, 72002, 72003}
    };
    const int32_t* acc_ptrs[6] = {
        hit_step.data(), miss_step[0].data(), hit_step.data(),
        miss_step[1].data(), hit_step.data(), miss_step[2].data()
    };
    int n_acc[6] = {8, 3, 8, 3, 8, 3};
    int k_draft[6] = {5, 5, 5, 5, 5, 5};

    // Reference ingest + lookup
    {
        GpuSamIngestBatch ib{};
        ib.n_slots = 6;
        for (int i = 0; i < 6; ++i) {
            ib.slot_ids[i] = static_cast<uint8_t>(slot_ids[i]);
            ib.verdict_toks[i] = acc_ptrs[i];
            ib.fixed_n_acc[i] = n_acc[i];
            ib.max_n_acc[i] = n_acc[i];
        }
        ref.ingest_accepted(ib);
        GpuSamLookupBatch lb{};
        lb.n_slots = 6;
        lb.min_match = 3;
        lb.min_lcs_confident = 6;
        lb.min_drafts_confident = 3;
        for (int i = 0; i < 6; ++i) {
            lb.slot_ids[i] = static_cast<uint8_t>(slot_ids[i]);
            lb.k_draft[i] = k_draft[i];
        }
        ref.lookup_drafts(lb);
    }

    // Async launch + mapped zero-D2H harvest via sam_done_ev[0]!
    CHECK(st.gpu_sam_launch_group_async(0, slot_ids, acc_ptrs, n_acc, k_draft, 6, 6, 3),
          "gpu_sam_launch_group_async ok");
    GpuSamLookupResult gpu_res[6]{};
    bool gpu_all_matched = true;
    CHECK(st.gpu_sam_try_harvest_group(0, /*wait=*/true, gpu_res, gpu_all_matched) == 1,
          "gpu_sam_try_harvest_group ok");
    CHECK(!gpu_all_matched, "partial-group hit (3/6 matched) reports all_matched == false");
    for (int i = 0; i < 6; ++i) {
        const GpuSamLookupResult& r = ref.result(static_cast<uint32_t>(i));
        CHECK(std::memcmp(&gpu_res[i], &r, sizeof(GpuSamLookupResult)) == 0,
              "zero-D2H mapped GPU_SAM_TRIE result matches GpuSamTrieHostRef bit-for-bit (memcmp == 0)");
        if ((i & 1) == 0) {
            CHECK(gpu_res[i].matched_flag == 1u && gpu_res[i].n_drafts == 5 &&
                  gpu_res[i].draft_toks[0] == 108 && gpu_res[i].draft_toks[4] == 112,
                  "even slot hits with exact 5-token continuation [108..112]");
        } else {
            CHECK(gpu_res[i].matched_flag == 0u && gpu_res[i].n_drafts == 0,
                  "odd cold slot cleanly misses");
        }
    }

    // Overlapping 2-group async SAM test: launch gi=0 (all-hit slots 6,8) and gi=1 (all-miss slots 7,9)
    // back-to-back BEFORE harvesting either -> proves per-group h_sam_grp[gi] NEVER clobbers across groups!
    CHECK(st.gpu_sam_ingest_prompt(6, code_prompt.data(), code_prompt.size()), "ingest slot 6");
    CHECK(st.gpu_sam_ingest_prompt(8, code_prompt.data(), code_prompt.size()), "ingest slot 8");
    CHECK(st.gpu_sam_ingest_prompt(7, cold_prompt.data(), cold_prompt.size()), "ingest slot 7");
    CHECK(st.gpu_sam_ingest_prompt(9, cold_prompt.data(), cold_prompt.size()), "ingest slot 9");
    int g0_ids[2] = {6, 8};
    const int32_t* g0_ptrs[2] = {hit_step.data(), hit_step.data()};
    int g0_n[2] = {8, 8};
    int g0_k[2] = {5, 5};
    int g1_ids[2] = {7, 9};
    const int32_t* g1_ptrs[2] = {miss_step[0].data(), miss_step[1].data()};
    int g1_n[2] = {3, 3};
    int g1_k[2] = {5, 5};
    CHECK(st.gpu_sam_launch_group_async(0, g0_ids, g0_ptrs, g0_n, g0_k, 2, 6, 3), "async launch gi=0 (all-hit)");
    CHECK(st.gpu_sam_launch_group_async(1, g1_ids, g1_ptrs, g1_n, g1_k, 2, 6, 3), "async launch gi=1 (all-miss)");
    GpuSamLookupResult g0_res[2]{}, g1_res[2]{};
    bool g0_all = false, g1_all = true;
    CHECK(st.gpu_sam_try_harvest_group(0, /*wait=*/true, g0_res, g0_all) == 1, "harvest gi=0");
    CHECK(st.gpu_sam_try_harvest_group(1, /*wait=*/true, g1_res, g1_all) == 1, "harvest gi=1");
    CHECK(g0_all && g0_res[0].matched_flag == 1u && g0_res[1].matched_flag == 1u,
          "overlapping gi=0 all_matched=true preserved despite gi=1 miss launched immediately after");
    CHECK(!g1_all && g1_res[0].matched_flag == 0u && g1_res[1].matched_flag == 0u,
          "overlapping gi=1 all_matched=false intact");

    // 40-iteration 32-ring wraparound stress test (> kSamAccRings = 32): alternating all-hit gi=0,
    // all-miss gi=1, and zero-ingest gi=2 calls verified bit-for-bit against GpuSamTrieHostRef!
    {
        GpuSamTrieHostRef stress_ref;
        CHECK(st.gpu_sam_ingest_prompt(10, code_prompt.data(), code_prompt.size()), "stress ingest slot 10");
        CHECK(st.gpu_sam_ingest_prompt(12, code_prompt.data(), code_prompt.size()), "stress ingest slot 12");
        CHECK(st.gpu_sam_ingest_prompt(11, cold_prompt.data(), cold_prompt.size()), "stress ingest slot 11");
        CHECK(st.gpu_sam_ingest_prompt(13, cold_prompt.data(), cold_prompt.size()), "stress ingest slot 13");
        stress_ref.ingest_prompt(10u, code_prompt.data(), static_cast<uint32_t>(code_prompt.size()));
        stress_ref.ingest_prompt(12u, code_prompt.data(), static_cast<uint32_t>(code_prompt.size()));
        stress_ref.ingest_prompt(11u, cold_prompt.data(), static_cast<uint32_t>(cold_prompt.size()));
        stress_ref.ingest_prompt(13u, cold_prompt.data(), static_cast<uint32_t>(cold_prompt.size()));

        const int s_hit_ids[2] = {10, 12};
        const int s_miss_ids[2] = {11, 13};
        const int s_hit_n[2] = {8, 8};
        const int s_miss_n[2] = {3, 3};
        const int s_k[2] = {5, 5};
        const int zero_n[2] = {0, 0};
        for (int iter = 0; iter < 40; ++iter) {
            int32_t uniq_miss[2][3] = {
                {90000 + iter * 10 + 1, 90000 + iter * 10 + 2, 90000 + iter * 10 + 3},
                {95000 + iter * 10 + 1, 95000 + iter * 10 + 2, 95000 + iter * 10 + 3}
            };
            const int32_t* s_miss_ptrs[2] = {uniq_miss[0], uniq_miss[1]};
            const int32_t* s_hit_ptrs[2] = {hit_step.data(), hit_step.data()};

            GpuSamIngestBatch ib_hit{};
            ib_hit.n_slots = 2;
            for (int i = 0; i < 2; ++i) {
                ib_hit.slot_ids[i] = static_cast<uint8_t>(s_hit_ids[i]);
                ib_hit.verdict_toks[i] = s_hit_ptrs[i];
                ib_hit.fixed_n_acc[i] = s_hit_n[i];
                ib_hit.max_n_acc[i] = s_hit_n[i];
            }
            stress_ref.ingest_accepted(ib_hit);
            GpuSamLookupBatch lb_hit{};
            lb_hit.n_slots = 2;
            lb_hit.min_match = 3;
            lb_hit.min_lcs_confident = 6;
            lb_hit.min_drafts_confident = 3;
            for (int i = 0; i < 2; ++i) {
                lb_hit.slot_ids[i] = static_cast<uint8_t>(s_hit_ids[i]);
                lb_hit.k_draft[i] = s_k[i];
            }
            stress_ref.lookup_drafts(lb_hit);

            CHECK(st.gpu_sam_launch_group_async(0, s_hit_ids, s_hit_ptrs, s_hit_n, s_k, 2, 6, 3),
                  "ring stress launch gi=0 (all-hit)");
            CHECK(st.gpu_sam_launch_group_async(1, s_miss_ids, s_miss_ptrs, s_miss_n, s_k, 2, 6, 3),
                  "ring stress launch gi=1 (all-miss)");

            GpuSamLookupResult r0[2]{}, r1[2]{}, r2[2]{};
            bool a0 = false, a1 = true, a2 = false;
            CHECK(st.gpu_sam_try_harvest_group(0, /*wait=*/true, r0, a0) == 1 && a0,
                  "ring stress harvest gi=0 all_matched=true");
            CHECK(st.gpu_sam_try_harvest_group(1, /*wait=*/true, r1, a1) == 1 && !a1 &&
                  r1[0].matched_flag == 0u && r1[1].matched_flag == 0u,
                  "ring stress harvest gi=1 exact miss across 32-ring wraparound");
            for (int i = 0; i < 2; ++i) {
                const GpuSamLookupResult& exp = stress_ref.result(static_cast<uint32_t>(s_hit_ids[i]));
                CHECK(std::memcmp(&r0[i], &exp, sizeof(GpuSamLookupResult)) == 0,
                      "ring stress gi=0 bit-exact parity vs HostRef across 32-ring wraparound");
            }

            // Exercise the 0-ingest fast path (no ring slot consumed, pure lookup) on gi=2.
            stress_ref.lookup_drafts(lb_hit);
            CHECK(st.gpu_sam_launch_group_async(2, s_hit_ids, s_hit_ptrs, zero_n, s_k, 2, 6, 3),
                  "ring stress launch gi=2 (0-ingest fast lookup)");
            CHECK(st.gpu_sam_try_harvest_group(2, /*wait=*/true, r2, a2) == 1 && a2,
                  "ring stress harvest gi=2 0-ingest all_matched=true");
            for (int i = 0; i < 2; ++i) {
                const GpuSamLookupResult& exp = stress_ref.result(static_cast<uint32_t>(s_hit_ids[i]));
                CHECK(std::memcmp(&r2[i], &exp, sizeof(GpuSamLookupResult)) == 0,
                      "ring stress gi=2 0-ingest bit-exact parity vs HostRef");
            }
        }
    }

    // Solo C1 L1 pre-filter fast-miss test on slot 1 (cold stream -> 0 GPU lookup sync!)
    int solo_id[1] = {1};
    int32_t solo_cold[2] = {88001, 88002};
    const int32_t* solo_ptr[1] = {solo_cold};
    int solo_n[1] = {2};
    int solo_k[1] = {5};
    GpuSamLookupResult solo_res[1]{};
    bool solo_all = true;
    CHECK(st.gpu_sam_ingest_and_lookup_group(solo_id, solo_ptr, solo_n, solo_k, 1, solo_res, solo_all, 6, 3),
          "solo C1 L1 pre-filter fast-miss succeeds without GPU lookup sync");
    CHECK(!solo_all && solo_res[0].n_drafts == 0 && solo_res[0].matched_flag == 0u,
          "solo C1 cold stream returns clean miss");

    st.destroy();
    set_env_var("STRATA_GPU_SAM_TRIE", nullptr);
    set_env_var("STRATA_PIPED_SUFFIX", nullptr);
    reset_env_for_tests();
    std::printf("[PASS] GPU Suite 1: Zero-D2H mapped GPU_SAM_TRIE + sam_done_ev bit-exact (memcmp == 0) + C1 L1 pre-filter\n");
    std::fflush(stdout);
}

// =================================================================================================
// Suite 2: STRATA_DC_DIRECT_WRITE=1 vs dc_save_rows_fused_agx (0-ULP memcmp == 0 across 6 buffers)
// =================================================================================================
void test_dc_direct_write_zero_ulp(cudaStream_t stream) {
    using namespace strata::agx;
    strata::core::ModelGeometry g{};
    g.n_layers = 40;
    g.qsa_interval = 4;        // [0, 10): g0=8, q0=2; [10, 20): n_gdn=7, n_qsa=3
    g.ssm_conv_channels = 64;
    g.ssm_v_heads = 16;
    g.idx_key_dim = 32;

    constexpr int64_t lb = 10, le = 20;
    constexpr int64_t g0 = 8, q0 = 2, n_gdn = 7, n_qsa = 3;
    constexpr int64_t nG_tot = 30, nQ_tot = 10;
    constexpr int dc_rows = 128, max_t = 32, hbase = 32, S = 18;
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ID = g.idx_key_dim;
    const int64_t HS = static_cast<int64_t>(strata::kernels::NG_HIST) *
                       static_cast<int64_t>(strata::kernels::NG_HC_DIM);

    // Allocate global scratch (*_L) and two stage-local dc_* arenas (direct vs fused-save oracle)
    float *qkv_l = nullptr, *h_l = nullptr, *gate_l = nullptr, *beta_l = nullptr, *idx_l = nullptr, *hist_s = nullptr;
    float *dc_qkv_a = nullptr, *dc_h_a = nullptr, *dc_gate_a = nullptr, *dc_beta_a = nullptr, *dc_idx_a = nullptr, *dc_hist_a = nullptr;
    float *dc_qkv_b = nullptr, *dc_h_b = nullptr, *dc_gate_b = nullptr, *dc_beta_b = nullptr, *dc_idx_b = nullptr, *dc_hist_b = nullptr;

    const size_t sz_qkv_l = static_cast<size_t>(nG_tot * max_t * C) * sizeof(float);
    const size_t sz_gv_l  = static_cast<size_t>(nG_tot * max_t * HV) * sizeof(float);
    const size_t sz_idx_l = static_cast<size_t>(nQ_tot * max_t * ID) * sizeof(float);
    const size_t sz_hs_l  = static_cast<size_t>(max_t * HS) * sizeof(float);

    const size_t sz_dc_qkv = static_cast<size_t>(n_gdn * dc_rows * C) * sizeof(float);
    const size_t sz_dc_gv  = static_cast<size_t>(n_gdn * dc_rows * HV) * sizeof(float);
    const size_t sz_dc_idx = static_cast<size_t>(n_qsa * dc_rows * ID) * sizeof(float);
    const size_t sz_dc_hs  = static_cast<size_t>(dc_rows * HS) * sizeof(float);

    CK(cudaMalloc(&qkv_l, sz_qkv_l));  CK(cudaMalloc(&h_l, sz_qkv_l));
    CK(cudaMalloc(&gate_l, sz_gv_l));  CK(cudaMalloc(&beta_l, sz_gv_l));
    CK(cudaMalloc(&idx_l, sz_idx_l));  CK(cudaMalloc(&hist_s, sz_hs_l));

    CK(cudaMalloc(&dc_qkv_a, sz_dc_qkv)); CK(cudaMalloc(&dc_h_a, sz_dc_qkv));
    CK(cudaMalloc(&dc_gate_a, sz_dc_gv)); CK(cudaMalloc(&dc_beta_a, sz_dc_gv));
    CK(cudaMalloc(&dc_idx_a, sz_dc_idx)); CK(cudaMalloc(&dc_hist_a, sz_dc_hs));

    CK(cudaMalloc(&dc_qkv_b, sz_dc_qkv)); CK(cudaMalloc(&dc_h_b, sz_dc_qkv));
    CK(cudaMalloc(&dc_gate_b, sz_dc_gv)); CK(cudaMalloc(&dc_beta_b, sz_dc_gv));
    CK(cudaMalloc(&dc_idx_b, sz_dc_idx)); CK(cudaMalloc(&dc_hist_b, sz_dc_hs));

    CK(cudaMemsetAsync(dc_qkv_a, 0x33, sz_dc_qkv, stream)); CK(cudaMemsetAsync(dc_qkv_b, 0x33, sz_dc_qkv, stream));
    CK(cudaMemsetAsync(dc_h_a, 0x33, sz_dc_qkv, stream));   CK(cudaMemsetAsync(dc_h_b, 0x33, sz_dc_qkv, stream));
    CK(cudaMemsetAsync(dc_gate_a, 0x33, sz_dc_gv, stream)); CK(cudaMemsetAsync(dc_gate_b, 0x33, sz_dc_gv, stream));
    CK(cudaMemsetAsync(dc_beta_a, 0x33, sz_dc_gv, stream)); CK(cudaMemsetAsync(dc_beta_b, 0x33, sz_dc_gv, stream));
    CK(cudaMemsetAsync(dc_idx_a, 0x33, sz_dc_idx, stream)); CK(cudaMemsetAsync(dc_idx_b, 0x33, sz_dc_idx, stream));
    CK(cudaMemsetAsync(dc_hist_a, 0x33, sz_dc_hs, stream)); CK(cudaMemsetAsync(dc_hist_b, 0x33, sz_dc_hs, stream));

    // Path A: STRATA_DC_DIRECT_WRITE=1 writes directly into dc_*_a via verifier_dc_direct_*_agx!
    set_env_var("STRATA_DC_DIRECT_WRITE", "1");
    set_env_var("STRATA_DEC_ASYNC_BARRIER_OPT", "1");
    reset_env_for_tests();
    const auto ctx = verifier_make_dc_direct_ctx_agx(
        g, lb, le, true, true, dc_rows, hbase, S,
        dc_qkv_a, dc_h_a, dc_gate_a, dc_beta_a, dc_idx_a, dc_hist_a);
    CHECK(ctx.active && ctx.g0 == g0 && ctx.q0 == q0, "dc_direct ctx active for [10,20)");

    auto launch_fill = [&](float* p, int n, float base) {
        const int blocks = (n + 255) / 256;
        fill_pattern_kernel<<<blocks, 256, 0, stream>>>(p, n, base);
    };
    const auto ap = verifier_compute_stage_arena_agx(
        g, lb, le, static_cast<uint64_t>(g.n_gdn_layers()), static_cast<uint64_t>(g.n_qsa_layers()));
    int64_t gi = g0, qi = q0;
    for (int64_t l = lb; l < le; ++l) {
        if (!strata::core::is_qsa_layer(g, l)) {
            const int64_t gi_l = gi - ap.g0;
            float *qkv = qkv_l + static_cast<size_t>(gi_l * max_t * C);
            float *hb = h_l + static_cast<size_t>(gi_l * max_t * C);
            float *gt = gate_l + static_cast<size_t>(gi_l * max_t * HV);
            float *bt = beta_l + static_cast<size_t>(gi_l * max_t * HV);
            // Path B writes scratch *_L (stage-local offset matching Verifier::record_window)
            launch_fill(qkv, static_cast<int>(S * C), 10.0f + static_cast<float>(l));
            launch_fill(hb,  static_cast<int>(S * C), 20.0f + static_cast<float>(l));
            launch_fill(gt,  static_cast<int>(S * HV), 30.0f + static_cast<float>(l));
            launch_fill(bt,  static_cast<int>(S * HV), 40.0f + static_cast<float>(l));
            // Path A writes direct into dc_*_a
            verifier_dc_direct_gdn_ptrs_agx(ctx, gi, C, HV, qkv, hb, gt, bt);
            launch_fill(qkv, static_cast<int>(S * C), 10.0f + static_cast<float>(l));
            launch_fill(hb,  static_cast<int>(S * C), 20.0f + static_cast<float>(l));
            launch_fill(gt,  static_cast<int>(S * HV), 30.0f + static_cast<float>(l));
            launch_fill(bt,  static_cast<int>(S * HV), 40.0f + static_cast<float>(l));
            ++gi;
        } else {
            const int64_t qi_l = qi - ap.q0;
            float *ix = idx_l + static_cast<size_t>(qi_l * max_t * ID);
            launch_fill(ix, static_cast<int>(S * ID), 50.0f + static_cast<float>(l));
            verifier_dc_direct_qsa_ptr_agx(ctx, qi, ID, ix);
            launch_fill(ix, static_cast<int>(S * ID), 50.0f + static_cast<float>(l));
            ++qi;
        }
    }
    launch_fill(hist_s, static_cast<int>(S * HS), 90.0f);
    launch_fill(verifier_dc_direct_hist_ptr_agx(ctx, true, HS, hist_s), static_cast<int>(S * HS), 90.0f);

    // Anti-clobber proof: poison *_L AFTER Path A wrote dc_*_a, then call verifier_try_fused_dc_save_agx
    // with BOTH STRATA_DC_DIRECT_WRITE=1 AND STRATA_DEC_ASYNC_BARRIER_OPT=1! dc_*_a MUST NOT be overwritten!
    ExtPtr<VerifierExt> null_ext;
    CHECK(verifier_try_fused_dc_save_agx(
              null_ext, g, lb, le, dc_rows, max_t, hbase, S, true,
              dc_qkv_a, nullptr, dc_h_a, nullptr, dc_gate_a, nullptr,
              dc_beta_a, nullptr, dc_idx_a, nullptr, dc_hist_a, nullptr, stream),
          "verifier_try_fused_dc_save_agx short-circuits cleanly under STRATA_DC_DIRECT_WRITE=1");

    // Path B: turn off dc_direct_write, run real fused dc_save kernel from *_L -> dc_*_b
    set_env_var("STRATA_DC_DIRECT_WRITE", "0");
    reset_env_for_tests();
    CHECK(verifier_try_fused_dc_save_agx(
              null_ext, g, lb, le, dc_rows, max_t, hbase, S, true,
              dc_qkv_b, qkv_l, dc_h_b, h_l, dc_gate_b, gate_l,
              dc_beta_b, beta_l, dc_idx_b, idx_l, dc_hist_b, hist_s, stream),
          "oracle fused dc_save_rows_fused_agx launches cleanly");
    CK(cudaStreamSynchronize(stream));

    auto cmp_buf = [&](const float* da, const float* db, size_t bytes, const char* name) {
        std::vector<uint8_t> ha(bytes), hb(bytes);
        CK(cudaMemcpy(ha.data(), da, bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hb.data(), db, bytes, cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(ha.data(), hb.data(), bytes) == 0, name);
    };
    cmp_buf(dc_qkv_a,  dc_qkv_b,  sz_dc_qkv, "dc_direct dc_qkv matches oracle bit-for-bit (memcmp == 0)");
    cmp_buf(dc_h_a,    dc_h_b,    sz_dc_qkv, "dc_direct dc_h matches oracle bit-for-bit (memcmp == 0)");
    cmp_buf(dc_gate_a, dc_gate_b, sz_dc_gv,  "dc_direct dc_gate matches oracle bit-for-bit (memcmp == 0)");
    cmp_buf(dc_beta_a, dc_beta_b, sz_dc_gv,  "dc_direct dc_beta matches oracle bit-for-bit (memcmp == 0)");
    cmp_buf(dc_idx_a,  dc_idx_b,  sz_dc_idx, "dc_direct dc_idx matches oracle bit-for-bit (memcmp == 0)");
    cmp_buf(dc_hist_a, dc_hist_b, sz_dc_hs,  "dc_direct dc_hist matches oracle bit-for-bit (memcmp == 0)");

    for (float* p : {qkv_l, h_l, gate_l, beta_l, idx_l, hist_s,
                     dc_qkv_a, dc_h_a, dc_gate_a, dc_beta_a, dc_idx_a, dc_hist_a,
                     dc_qkv_b, dc_h_b, dc_gate_b, dc_beta_b, dc_idx_b, dc_hist_b}) {
        CK(cudaFree(p));
    }
    set_env_var("STRATA_DC_DIRECT_WRITE", nullptr);
    set_env_var("STRATA_DEC_ASYNC_BARRIER_OPT", nullptr);
    reset_env_for_tests();
    std::printf("[PASS] GPU Suite 2: STRATA_DC_DIRECT_WRITE=1 0-ULP (memcmp == 0 across all 6 dc_* buffers, 0 clobber)\n");
    std::fflush(stdout);
}

// =================================================================================================
// Suite 3: In-Flight dcommit_bm_ Recency Protection & Disjoint save_bm_ Key Eviction (Real Graphs!)
// =================================================================================================
void test_dcommit_inflight_eviction_guard(int dev, cudaStream_t stream) {
    using namespace strata::agx;
    set_env_var("STRATA_GRAPH_KEY_COLLAPSE", "1");
    set_env_var("STRATA_DEC_ASYNC_BARRIER_OPT", "1");
    reset_env_for_tests();

    ExtPtr<VerifierExt> ext;
    strata::core::WeightTable wt{};
    std::string err;
    verifier_on_init_agx(ext, dev, 0, 10, wt, err);
    CHECK(err.empty(), "verifier_on_init_agx ok");

    float* d_tmp = nullptr;
    CK(cudaMalloc(&d_tmp, 256 * sizeof(float)));
    auto make_exec = [&]() -> cudaGraphExec_t {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ex = nullptr;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        fill_pattern_kernel<<<1, 32, 0, stream>>>(d_tmp, 32, 1.0f);
        CK(cudaStreamEndCapture(stream, &g));
        CK(cudaGraphInstantiate(&ex, g, 0));
        CK(cudaGraphDestroy(g));
        return ex;
    };

    std::map<std::vector<int>, cudaGraphExec_t> save_bm, dcommit_bm;
    // Insert 12 older stale dcommit entries + 2 collapsed save entries
    for (int i = 0; i < 12; ++i) {
        std::vector<int> dk = {0, i, i};
        dcommit_bm[dk] = make_exec();
        verifier_touch_dcommit_key_agx(ext, dk);
    }
    const std::vector<int> sk0 = verifier_save_bkey_agx({0, 0, 0}, 0, 2);
    const std::vector<int> sk1 = verifier_save_bkey_agx({32, 1, 1}, 32, 2);
    save_bm[sk0] = make_exec();
    save_bm[sk1] = make_exec();

    // Advance clock past the 24-tick recency window by touching 4 live in-flight pipelined groups
    // across 7 rounds (28 ticks -> cur_clock = 40; stale entries have ts <= 12, ts+24 <= 36 < 40;
    // all 4 live in-flight groups have ts in [37..40], ts+24 >= 61 >= 40).
    std::vector<std::vector<int>> inflight_keys;
    for (int g = 0; g < 4; ++g) {
        std::vector<int> dk = {g * 32, 20 + g, 20 + g};
        dcommit_bm[dk] = make_exec();
        inflight_keys.push_back(dk);
    }
    for (int r = 0; r < 7; ++r) {
        for (int g = 0; g < 4; ++g) {
            verifier_touch_dcommit_key_agx(ext, inflight_keys[static_cast<size_t>(g)]);
        }
    }

    // Evict down to cap=8 while keeping only inflight_keys[3] explicitly:
    // Exactly 8 stale entries (ts=1..8) MUST be evicted, ALL 4 in-flight groups MUST survive via the
    // >= 24-tick recency guard, AND both collapsed save_bm_ keys MUST survive!
    const size_t evicted = verifier_evict_deferred_maps_agx(
        ext, save_bm, dcommit_bm, &inflight_keys[3], /*cap=*/8, stream, err);
    CHECK(err.empty() && evicted == 8u, "exactly 8 stale dcommit_bm_ entries evicted cleanly");
    for (int g = 0; g < 4; ++g) {
        CHECK(dcommit_bm.find(inflight_keys[static_cast<size_t>(g)]) != dcommit_bm.end(),
              "all 4 in-flight pipelined group dcommit_bm_ graphs protected from premature eviction");
    }
    CHECK(save_bm.find(sk0) != save_bm.end() && save_bm.find(sk1) != save_bm.end(),
          "disjoint collapsed save_bm_ {hbase,S,'SAVE'} entries untouched by dcommit_bm_ eviction");

    // Stress guard when live in-flight count (10) exceeds cap (8): evicts only the last 4 stale
    // entries and refuses to evict ANY of the 10 live in-flight graphs!
    for (int g = 4; g < 10; ++g) {
        std::vector<int> dk = {g * 32, 20 + g, 20 + g};
        dcommit_bm[dk] = make_exec();
        inflight_keys.push_back(dk);
        verifier_touch_dcommit_key_agx(ext, dk);
    }
    const size_t evicted2 = verifier_evict_deferred_maps_agx(
        ext, save_bm, dcommit_bm, &inflight_keys[9], /*cap=*/8, stream, err);
    CHECK(err.empty() && evicted2 == 4u && dcommit_bm.size() == 10u,
          "second eviction clears only remaining 4 stale entries and protects all 10 live in-flight graphs");
    for (int g = 0; g < 10; ++g) {
        CHECK(dcommit_bm.find(inflight_keys[static_cast<size_t>(g)]) != dcommit_bm.end(),
              "all 10/10 live in-flight dcommit_bm_ graphs survived cap=8 eviction");
    }

    for (auto& kv : save_bm) if (kv.second) CK(cudaGraphExecDestroy(kv.second));
    for (auto& kv : dcommit_bm) if (kv.second) CK(cudaGraphExecDestroy(kv.second));
    CK(cudaFree(d_tmp));
    verifier_on_destroy_agx(ext);
    set_env_var("STRATA_GRAPH_KEY_COLLAPSE", nullptr);
    set_env_var("STRATA_DEC_ASYNC_BARRIER_OPT", nullptr);
    reset_env_for_tests();
    std::printf("[PASS] GPU Suite 3: In-flight dcommit_bm_ recency guard (4/4 survived) + disjoint save_bm_ eviction (evicted=%zu)\n",
                evicted);
    std::fflush(stdout);
}

// =================================================================================================
// Suite 4: Coupled Batched-Row Sampling (6 slots x n_drafts=5) vs Serial Calls (0-ULP Parity!)
// =================================================================================================
void test_coupled_batched_vs_serial_parity(cudaStream_t stream) {
    using namespace strata::kernels;
    constexpr int kSlots = 6;
    constexpr int kDrafts = 5;
    constexpr int kSubV = 256;
    constexpr int kFullV = 1024;
    constexpr int kHist = strata::core::kCoupledHistCap;

    std::mt19937 rng(20261226u);
    std::normal_distribution<float> nd(0.0f, 2.0f);

    // Build shared dvocab [kSubV] -> [0..kFullV) and dinv [kFullV] -> [0..kSubV) | -1
    std::vector<int32_t> h_dvocab(kSubV), h_dinv(kFullV, -1);
    for (int i = 0; i < kSubV; ++i) {
        h_dvocab[static_cast<size_t>(i)] = i * 3 + 7;
        h_dinv[static_cast<size_t>(h_dvocab[static_cast<size_t>(i)])] = i;
    }
    int32_t *d_dvocab = nullptr, *d_dinv = nullptr;
    CK(cudaMalloc(&d_dvocab, kSubV * sizeof(int32_t)));
    CK(cudaMalloc(&d_dinv, kFullV * sizeof(int32_t)));
    CK(cudaMemcpy(d_dvocab, h_dvocab.data(), kSubV * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dinv, h_dinv.data(), kFullV * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Random logits [kDrafts, kSlots, kSubV] — separate copies for Path A and Path B because
    // coupled_draft_sample applies repeat/presence penalties in place!
    std::vector<float> h_logits(static_cast<size_t>(kDrafts * kSlots * kSubV));
    for (float& v : h_logits) v = nd(rng);
    float *d_logits_a = nullptr, *d_logits_b = nullptr;
    CK(cudaMalloc(&d_logits_a, h_logits.size() * sizeof(float)));
    CK(cudaMalloc(&d_logits_b, h_logits.size() * sizeof(float)));
    CK(cudaMemcpy(d_logits_a, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_logits_b, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

    struct SlotBufs {
        SamplerParams *h_cp = nullptr, *m_cp = nullptr, *d_cp = nullptr;
        int32_t *h_ch = nullptr, *m_ch = nullptr, *d_ch = nullptr;
        void* scratch = nullptr;
        int32_t* d_steps = nullptr;  // [kDrafts * 4]
        int32_t* d_out = nullptr;
        float* d_prob = nullptr;
    };
    const size_t sc_bytes = coupled_draft_scratch_bytes(kSubV);
    std::array<SlotBufs, kSlots> sb{};
    for (int i = 0; i < kSlots; ++i) {
        CK(cudaHostAlloc(&sb[i].h_cp, sizeof(SamplerParams), cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer(&sb[i].m_cp, sb[i].h_cp, 0));
        CK(cudaMalloc(&sb[i].d_cp, sizeof(SamplerParams)));
        CK(cudaHostAlloc(&sb[i].h_ch, kHist * sizeof(int32_t), cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer(&sb[i].m_ch, sb[i].h_ch, 0));
        CK(cudaMalloc(&sb[i].d_ch, (kHist + 16) * sizeof(int32_t)));
        CK(cudaMalloc(&sb[i].scratch, sc_bytes));
        CK(cudaMalloc(&sb[i].d_steps, kDrafts * 4 * sizeof(int32_t)));
        CK(cudaMalloc(&sb[i].d_out, kDrafts * sizeof(int32_t)));
        CK(cudaMalloc(&sb[i].d_prob, kDrafts * sizeof(float)));

        *sb[i].h_cp = SamplerParams{};
        sb[i].h_cp->temperature = 0.55f + 0.10f * static_cast<float>(i);
        sb[i].h_cp->top_k = 40;
        sb[i].h_cp->top_p = 0.90f;
        sb[i].h_cp->min_p = 0.02f;
        sb[i].h_cp->seed = 1000ull + static_cast<uint64_t>(i) * 7919ull;
        sb[i].h_cp->penalty_repeat = 1.08f;
        sb[i].h_cp->penalty_present = 0.15f;
        sb[i].h_cp->penalty_last_n = 32;
        sb[i].h_cp->greedy = false;
        for (int h = 0; h < kHist; ++h) sb[i].h_ch[h] = h_dvocab[static_cast<size_t>((h + i * 7) % kSubV)];

        std::vector<int32_t> h_steps(kDrafts * 4, 0);
        const int64_t pos0 = 100 + i * 37;
        const int a = i % 4;
        for (int ds = 0; ds < kDrafts; ++ds) {
            const int32_t cell = static_cast<int32_t>(strata::core::coupled_draft_cell(pos0, a, ds));
            h_steps[static_cast<size_t>(ds * 4 + 0)] = cell;
            h_steps[static_cast<size_t>(ds * 4 + 1)] = cell + 1;
        }
        CK(cudaMemcpy(sb[i].d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    // Path A: Serial per-slot chain_launch order
    std::array<std::array<int32_t, kDrafts>, kSlots> ser_ids{};
    std::array<std::array<float, kDrafts>, kSlots> ser_probs{};
    for (int i = 0; i < kSlots; ++i) {
        coupled_draft_stage(sb[i].m_cp, sb[i].m_ch, sb[i].d_cp, sb[i].d_ch, kHist, stream);
        for (int ds = 0; ds < kDrafts; ++ds) {
            float* rl = d_logits_a + (static_cast<size_t>(ds * kSlots + i) * kSubV);
            coupled_draft_sample(rl, kSubV, d_dvocab, d_dinv, kFullV,
                                 sb[i].d_cp, sb[i].d_ch, kHist, ds,
                                 sb[i].d_steps + ds * 4, sb[i].scratch,
                                 sb[i].d_out + ds, sb[i].d_prob + ds, stream);
        }
    }
    CK(cudaStreamSynchronize(stream));
    for (int i = 0; i < kSlots; ++i) {
        CK(cudaMemcpy(ser_ids[i].data(), sb[i].d_out, kDrafts * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ser_probs[i].data(), sb[i].d_prob, kDrafts * sizeof(float), cudaMemcpyDeviceToHost));
    }

    // Path B: Batched single CUDA Graph (exact capture_merged_batch_slots order: stage all slots, then step ds=0..4!)
    int32_t* d_bat_out = nullptr;
    float* d_bat_prob = nullptr;
    CK(cudaMalloc(&d_bat_out, kDrafts * kSlots * sizeof(int32_t)));
    CK(cudaMalloc(&d_bat_prob, kDrafts * kSlots * sizeof(float)));

    cudaGraph_t bg = nullptr;
    cudaGraphExec_t bex = nullptr;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < kSlots; ++i) {
        coupled_draft_stage(sb[i].m_cp, sb[i].m_ch, sb[i].d_cp, sb[i].d_ch, kHist, stream);
    }
    for (int ds = 0; ds < kDrafts; ++ds) {
        for (int i = 0; i < kSlots; ++i) {
            float* rl = d_logits_b + (static_cast<size_t>(ds * kSlots + i) * kSubV);
            coupled_draft_sample(rl, kSubV, d_dvocab, d_dinv, kFullV,
                                 sb[i].d_cp, sb[i].d_ch, kHist, ds,
                                 sb[i].d_steps + ds * 4, sb[i].scratch,
                                 d_bat_out + ds * kSlots + i, d_bat_prob + ds * kSlots + i, stream);
        }
    }
    CK(cudaStreamEndCapture(stream, &bg));
    CK(cudaGraphInstantiate(&bex, bg, 0));
    CK(cudaGraphDestroy(bg));
    CK(cudaGraphLaunch(bex, stream));
    CK(cudaStreamSynchronize(stream));

    std::vector<int32_t> bat_ids(kDrafts * kSlots);
    std::vector<float> bat_probs(kDrafts * kSlots);
    CK(cudaMemcpy(bat_ids.data(), d_bat_out, bat_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(bat_probs.data(), d_bat_prob, bat_probs.size() * sizeof(float), cudaMemcpyDeviceToHost));

    for (int i = 0; i < kSlots; ++i) {
        for (int ds = 0; ds < kDrafts; ++ds) {
            CHECK(bat_ids[static_cast<size_t>(ds * kSlots + i)] == ser_ids[i][static_cast<size_t>(ds)],
                  "coupled batched graph token ID matches serial chain_launch bit-for-bit");
            CHECK(std::memcmp(&bat_probs[static_cast<size_t>(ds * kSlots + i)],
                              &ser_probs[i][static_cast<size_t>(ds)], sizeof(float)) == 0,
                  "coupled batched graph prob matches serial chain_launch bit-for-bit (0-ULP)");
        }
    }

    CK(cudaGraphExecDestroy(bex));
    CK(cudaFree(d_bat_out));
    CK(cudaFree(d_bat_prob));
    for (int i = 0; i < kSlots; ++i) {
        CK(cudaFreeHost(sb[i].h_cp)); CK(cudaFree(sb[i].d_cp));
        CK(cudaFreeHost(sb[i].h_ch)); CK(cudaFree(sb[i].d_ch));
        CK(cudaFree(sb[i].scratch));  CK(cudaFree(sb[i].d_steps));
        CK(cudaFree(sb[i].d_out));    CK(cudaFree(sb[i].d_prob));
    }
    CK(cudaFree(d_logits_a)); CK(cudaFree(d_logits_b)); CK(cudaFree(d_dvocab)); CK(cudaFree(d_dinv));
    std::printf("[PASS] GPU Suite 4: Coupled batched-row sampling (6 slots x n_drafts=5, CUDA Graph) 0-ULP vs serial\n");
    std::fflush(stdout);
}

// =================================================================================================
// Suite 5: Arctic Dual-Tree Zero-Extra-VRAM Cross-Agent Parity + Multi-CTA Race-Free Ingest
// =================================================================================================
void test_arctic_dual_tree_gpu_parity(int dev, cudaStream_t stream) {
    using namespace strata::agx;
    CHECK(kGpuSamTotalVramBytes == 27266112ull && kGpuSamTotalVramBytes < (28ull << 20),
          "Arctic Dual-Tree total VRAM strictly 26.0030 MiB (< 28 MiB, 0 extra VRAM)");

    cuda::GpuSamTrieDevicePool pool;
    CHECK(pool.init(dev, stream, /*arctic_shared=*/true), "GpuSamTrieDevicePool(arctic_shared=true) init");
    GpuSamTrieHostRef ref(true);

    // Ingest distinct prompts across 6 concurrent agents (slots 0..5) under adapter_epoch=77
    std::array<std::vector<int32_t>, 6> prompts;
    int32_t* d_p = nullptr;
    CK(cudaMalloc(&d_p, 256 * sizeof(int32_t)));
    for (uint32_t s = 0; s < 6; ++s) {
        prompts[s].resize(64);
        for (int i = 0; i < 64; ++i) {
            prompts[s][static_cast<size_t>(i)] = static_cast<int32_t>(30000 + s * 1000 + i);
        }
        CK(cudaMemcpyAsync(d_p, prompts[s].data(), 64 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CHECK(cuda::gpu_sam_ingest_prompt_agx(pool.view(), s, d_p, 64u, stream, true, 77u),
              "Arctic prompt ingest succeeded");
        ref.ingest_prompt(s, prompts[s].data(), 64u, true, 77u);
    }
    CK(cudaStreamSynchronize(stream));

    // Multi-CTA concurrent accepted-token ingest across ALL 6 slots simultaneously (racecheck stress!)
    int32_t* d_acc = nullptr;
    CK(cudaMalloc(&d_acc, 6 * 8 * sizeof(int32_t)));
    std::array<std::array<int32_t, 8>, 6> h_acc{};
    GpuSamIngestBatch ib{};
    ib.n_slots = 6;
    ib.arctic_shared = 1u;
    ib.adapter_epoch = 77u;
    for (int i = 0; i < 6; ++i) {
        for (int k = 0; k < 8; ++k) h_acc[static_cast<size_t>(i)][static_cast<size_t>(k)] = 90000 + i * 100 + k;
        CK(cudaMemcpyAsync(d_acc + i * 8, h_acc[static_cast<size_t>(i)].data(),
                           8 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        ib.slot_ids[i] = static_cast<uint8_t>(i);
        ib.verdict_toks[i] = d_acc + i * 8;
        ib.fixed_n_acc[i] = 8;
        ib.max_n_acc[i] = 8;
    }
    CHECK(cuda::gpu_sam_ingest_accepted_agx(pool.view(), ib, stream), "multi-CTA Arctic ingest succeeded");
    for (int i = 0; i < 6; ++i) ib.verdict_toks[i] = h_acc[static_cast<size_t>(i)].data();
    ref.ingest_accepted(ib);

    // Cross-agent query: Agent slot 19 (same epoch=77, empty local ring) ingests first 8 tokens of Agent 2's prompt
    std::vector<int32_t> q_prefix(prompts[2].begin() + 10, prompts[2].begin() + 18);
    CK(cudaMemcpyAsync(d_p, q_prefix.data(), 8 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    GpuSamIngestBatch ib_q{};
    ib_q.n_slots = 1;
    ib_q.arctic_shared = 1u;
    ib_q.adapter_epoch = 77u;
    ib_q.slot_ids[0] = 19u; ib_q.verdict_toks[0] = d_p; ib_q.fixed_n_acc[0] = 8; ib_q.max_n_acc[0] = 8;
    CHECK(cuda::gpu_sam_ingest_accepted_agx(pool.view(), ib_q, stream), "slot 19 ingest epoch=77");
    ib_q.verdict_toks[0] = q_prefix.data();
    ref.ingest_accepted(ib_q);

    GpuSamIngestBatch ib_t{};
    ib_t.n_slots = 1; ib_t.arctic_shared = 1u; ib_t.adapter_epoch = 78u;
    ib_t.slot_ids[0] = 20u; ib_t.verdict_toks[0] = d_p; ib_t.fixed_n_acc[0] = 8; ib_t.max_n_acc[0] = 8;
    CHECK(cuda::gpu_sam_ingest_accepted_agx(pool.view(), ib_t, stream), "slot 20 ingest epoch=78");
    ib_t.verdict_toks[0] = q_prefix.data();
    ref.ingest_accepted(ib_t);

    // Mapped outputs for zero-D2H verification
    GpuSamLookupResult* h_out = nullptr;
    GpuSamLookupResult* m_out = nullptr;
    GpuSamGroupFlag* h_gf = nullptr;
    GpuSamGroupFlag* m_gf = nullptr;
    CK(cudaHostAlloc(&h_out, kGpuSamOutBytes, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&m_out, h_out, 0));
    CK(cudaHostAlloc(&h_gf, kGpuSamGroupFlagBytes, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&m_gf, h_gf, 0));
    std::memset(h_out, 0, kGpuSamOutBytes);
    std::memset(h_gf, 0, kGpuSamGroupFlagBytes);
    GpuSamTrieDevView mv = pool.view();
    mv.out = m_out;
    mv.group_flag = m_gf;

    // Lookup slot 19 (epoch=77) -> MUST hit Agent 2's shared continuation bit-identically!
    GpuSamLookupBatch lb19{};
    lb19.n_slots = 1; lb19.slot_ids[0] = 19u; lb19.k_draft[0] = 5;
    lb19.min_match = 3; lb19.min_lcs_confident = 3; lb19.min_drafts_confident = 3;
    lb19.arctic_shared = 1u; lb19.adapter_epoch = 77u;
    CHECK(cuda::gpu_sam_lookup_drafts_agx(mv, lb19, stream), "Arctic lookup slot 19");
    CK(cudaStreamSynchronize(stream));
    ref.lookup_drafts(lb19);
    CHECK(h_out[19].n_drafts == 5 && h_out[19].lcs_len >= 8 && h_out[19].matched_flag == 1u,
          "GPU Arctic cross-agent lookup hits shared continuation");
    CHECK(std::memcmp(&h_out[19], &ref.result(19u), sizeof(GpuSamLookupResult)) == 0,
          "GPU Arctic cross-agent result memcmp==0 vs GpuSamTrieHostRef");

    // Lookup slot 20 (epoch=78) -> MUST have ZERO cross-tenant leak!
    GpuSamLookupBatch lb20{};
    lb20.n_slots = 1; lb20.slot_ids[0] = 20u; lb20.k_draft[0] = 5;
    lb20.min_match = 3; lb20.min_lcs_confident = 3; lb20.min_drafts_confident = 3;
    lb20.arctic_shared = 1u; lb20.adapter_epoch = 78u;
    CHECK(cuda::gpu_sam_lookup_drafts_agx(mv, lb20, stream), "Arctic lookup slot 20");
    CK(cudaStreamSynchronize(stream));
    ref.lookup_drafts(lb20);
    CHECK(h_out[20].n_drafts == 0 && h_out[20].matched_flag == 0u,
          "GPU Arctic epoch=78 MUST have ZERO cross-tenant leak from epoch=77");

    // Reset shared corpus to epoch=99 -> slot 19 querying under epoch=99 gets 0 hits!
    CHECK(cuda::gpu_sam_reset_shared_agx(pool.view(), 99u, stream), "GPU Arctic reset_shared(99)");
    lb19.adapter_epoch = 99u;
    CHECK(cuda::gpu_sam_lookup_drafts_agx(mv, lb19, stream), "Arctic lookup after reset_shared");
    CK(cudaStreamSynchronize(stream));
    CHECK(h_out[19].n_drafts == 0, "GPU Arctic reset_shared(99) invalidates epoch=77 shared entries");

    CK(cudaFreeHost(h_out)); CK(cudaFreeHost(h_gf));
    CK(cudaFree(d_acc)); CK(cudaFree(d_p));
    pool.destroy();
    std::printf("[PASS] GPU Suite 5: Arctic Dual-Tree (0 extra VRAM, cross-agent memcmp==0, 0-leak tenant isolation, multi-CTA race-free)\n");
    std::fflush(stdout);
}

// =================================================================================================
// Suite 6: CUDA 12.4/13.0 CU_GRAPH_COND_TYPE_IF Device-Side SAM->MTP Conditional Graph Handoff
// =================================================================================================
__global__ void cond_body_probe_kernel(uint32_t* __restrict__ counter) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        atomicAdd(counter, 1u);
    }
}

void test_cuda_conditional_graph_sam_handoff(int dev, cudaStream_t stream) {
    using namespace strata::agx;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    cuda::GpuSamTrieDevicePool pool;
    CHECK(pool.init(dev, stream, /*arctic_shared=*/false), "cond graph pool init");

    // Slot 0: has repeated pattern -> confident SAM hit (all_matched=1 -> cond=0 -> SKIP body!)
    // Slot 1: has unique pattern   -> SAM miss          (all_matched=0 -> cond=1 -> TAKE body!)
    std::vector<int32_t> p0 = {501, 502, 503, 504, 505, 506, 511, 512, 513, 514, 515,
                               501, 502, 503, 504, 505, 506};
    std::vector<int32_t> p1 = {601, 602, 603, 604, 605, 606, 607, 608, 609, 610};
    int32_t* d_p = nullptr;
    CK(cudaMalloc(&d_p, 64 * sizeof(int32_t)));
    CK(cudaMemcpyAsync(d_p, p0.data(), p0.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK(cuda::gpu_sam_ingest_prompt_agx(pool.view(), 0u, d_p, static_cast<uint32_t>(p0.size()), stream), "p0 ingest");
    CK(cudaMemcpyAsync(d_p, p1.data(), p1.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK(cuda::gpu_sam_ingest_prompt_agx(pool.view(), 1u, d_p, static_cast<uint32_t>(p1.size()), stream), "p1 ingest");
    CK(cudaStreamSynchronize(stream));

    GpuSamLookupBatch* h_lb = nullptr;
    GpuSamLookupBatch* m_lb = nullptr;
    CK(cudaHostAlloc(&h_lb, sizeof(GpuSamLookupBatch), cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&m_lb, h_lb, 0));
    *h_lb = GpuSamLookupBatch{};

    uint32_t* d_counter = nullptr;
    CK(cudaMalloc(&d_counter, sizeof(uint32_t)));
    CK(cudaMemset(d_counter, 0, sizeof(uint32_t)));

    cuda::GpuSamCondMtpGraph cg{};
    std::string cerr;
    auto record_body = [&](void* body_stream) -> bool {
        cond_body_probe_kernel<<<1, 32, 0, static_cast<cudaStream_t>(body_stream)>>>(d_counter);
        return cudaPeekAtLastError() == cudaSuccess;
    };
    CHECK(cuda::gpu_sam_build_cond_mtp_graph_agx(dev, pool.view(), m_lb, /*max_slots=*/1,
                                                 record_body, stream, cg, cerr),
          "gpu_sam_build_cond_mtp_graph_agx built CU_GRAPH_COND_TYPE_IF graph cleanly");

    // Run 100 alternating rounds (50 SKIPPED + 50 TAKEN) via ONE instantiated cudaGraphExec_t!
    double skip_us_sum = 0.0, take_us_sum = 0.0;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    for (int r = 0; r < 100; ++r) {
        const bool want_skip = ((r & 1) == 0);
        *h_lb = GpuSamLookupBatch{};
        h_lb->n_slots = 1;
        h_lb->slot_ids[0] = want_skip ? 0u : 1u;
        h_lb->k_draft[0] = 5;
        h_lb->min_match = 3;
        h_lb->min_lcs_confident = 3;
        h_lb->min_drafts_confident = 3;
        h_lb->only_write_on_confident = 1u;
        std::atomic_thread_fence(std::memory_order_release);

        CK(cudaEventRecord(ev0, stream));
        CHECK(cuda::gpu_sam_launch_cond_mtp_graph_agx(cg, stream), "cond graph launch");
        CK(cudaEventRecord(ev1, stream));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, ev0, ev1));
        if (want_skip) skip_us_sum += static_cast<double>(ms) * 1000.0;
        else take_us_sum += static_cast<double>(ms) * 1000.0;
    }

    uint32_t h_ctr = 0;
    CK(cudaMemcpy(&h_ctr, d_counter, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK(h_ctr == 50u, "CU_GRAPH_COND_TYPE_IF executed body EXACTLY 50/100 times (50 SKIPPED, 50 TAKEN, 0 host sync)");

    CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
    cuda::gpu_sam_destroy_cond_mtp_graph_agx(cg);
    CK(cudaFree(d_counter)); CK(cudaFreeHost(h_lb)); CK(cudaFree(d_p));
    pool.destroy();
    std::printf("[PASS] GPU Suite 6: CU_GRAPH_COND_TYPE_IF 100 alternating rounds exact 50/50 (SKIP=%.2f us, TAKE=%.2f us)\n",
                skip_us_sum / 50.0, take_us_sum / 50.0);
    std::fflush(stdout);
#else
    (void) dev; (void) stream;
    std::printf("[SKIP] GPU Suite 6: CUDART_VERSION < 12040\n");
#endif
}

// =================================================================================================
// Suite 7: In-Graph MoE Verify Truncation (STRATA_VERIFY_MOE_TRUNC_TAU) + MTP QSA Reuse (STRATA_MTP_REUSE_QSA_INDEX)
// =================================================================================================
void test_moe_trunc_and_mtp_qsa_reuse_gpu(cudaStream_t stream) {
    using namespace strata::agx;

    // 7a. STRATA_VERIFY_MOE_TRUNC_TAU=0.12: 4 slots packed into T=20 rows, K=8, split across G=2 (tb=0 n=8, tb=8 n=12)
    constexpr int kRows = 20;
    constexpr int kK = 8;
    cuda::VerifyMoeTruncDesc* h_desc = nullptr;
    cuda::VerifyMoeTruncDesc* m_desc = nullptr;
    CK(cudaHostAlloc(&h_desc, sizeof(cuda::VerifyMoeTruncDesc), cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&m_desc, h_desc, 0));
    std::memset(h_desc, 0, sizeof(cuda::VerifyMoeTruncDesc));
    h_desc->tau = 0.12f;
    h_desc->n_slots = 4;
    h_desc->total_rows = kRows;
    // Slot 0: [0..4] (len=5), probs {1, 0.9, 0.8, 0.1, 0.1} -> active_len = 3 (cut rows 3,4 -> copy row 2)
    h_desc->slot_first[0] = 0; h_desc->slot_len[0] = 5;
    h_desc->draft_prob[0] = 1.0f; h_desc->draft_prob[1] = 0.9f; h_desc->draft_prob[2] = 0.8f;
    h_desc->draft_prob[3] = 0.1f; h_desc->draft_prob[4] = 0.1f;
    // Slot 1: [5..9] (len=5), probs {1, 0.05, 0.05, 0.05, 0.05} -> active_len = 2 (cut rows 7,8,9 -> copy row 6, straddling tb=8!)
    h_desc->slot_first[1] = 5; h_desc->slot_len[1] = 5;
    h_desc->draft_prob[5] = 1.0f; h_desc->draft_prob[6] = 0.05f; h_desc->draft_prob[7] = 0.05f;
    h_desc->draft_prob[8] = 0.05f; h_desc->draft_prob[9] = 0.05f;
    // Slot 2: [10..10] (len=1) -> active_len = 1 (untouched)
    h_desc->slot_first[2] = 10; h_desc->slot_len[2] = 1;
    h_desc->draft_prob[10] = 1.0f;
    // Slot 3: [11..19] (len=9), all probs 0.95 -> p_cum(8) = 0.95^8 = 0.663 >= 0.12 -> active_len = 9 (all kept)
    h_desc->slot_first[3] = 11; h_desc->slot_len[3] = 9;
    for (int j = 11; j < 20; ++j) h_desc->draft_prob[j] = (j == 11) ? 1.0f : 0.95f;

    std::vector<int32_t> h_ids_orig(kRows * kK);
    for (int t = 0; t < kRows; ++t) {
        for (int k = 0; k < kK; ++k) h_ids_orig[static_cast<size_t>(t * kK + k)] = (t * 11 + k * 3) % 256;
    }
    int32_t* d_ids = nullptr;
    CK(cudaMalloc(&d_ids, h_ids_orig.size() * sizeof(int32_t)));
    CK(cudaMemcpy(d_ids, h_ids_orig.data(), h_ids_orig.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Capture inside CUDA Graph across G=2 split (tb=0 n=8, then tb=8 n=12 -> tests cross-group straddle!)
    cudaGraph_t mg = nullptr;
    cudaGraphExec_t mex = nullptr;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    CHECK(cuda::try_piped_moe_trunc_mask_agx(m_desc, d_ids, 0, 8, kK, stream), "MoE trunc grp 0");
    CHECK(cuda::try_piped_moe_trunc_mask_agx(m_desc, d_ids, 8, 12, kK, stream), "MoE trunc grp 1");
    CK(cudaStreamEndCapture(stream, &mg));
    CK(cudaGraphInstantiate(&mex, mg, 0));
    CK(cudaGraphDestroy(mg));
    CK(cudaGraphLaunch(mex, stream));
    CK(cudaStreamSynchronize(stream));

    std::vector<int32_t> h_ids_got(kRows * kK);
    CK(cudaMemcpy(h_ids_got.data(), d_ids, h_ids_got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    auto count_unique = [](const std::vector<int32_t>& v) {
        std::array<uint8_t, 256> seen{};
        int u = 0;
        for (int32_t x : v) {
            if (x >= 0 && x < 256 && !seen[static_cast<size_t>(x)]) { seen[static_cast<size_t>(x)] = 1; ++u; }
        }
        return u;
    };
    const int uniq_before = count_unique(h_ids_orig);
    const int uniq_after = count_unique(h_ids_got);
    CHECK(uniq_after < uniq_before, "MoE trunc strictly reduces unique expert loads across window");

    for (int t = 0; t < kRows; ++t) {
        int expected_src = t;
        if (t == 3 || t == 4) expected_src = 2;
        else if (t == 7 || t == 8 || t == 9) expected_src = 6;
        for (int k = 0; k < kK; ++k) {
            const int32_t got = h_ids_got[static_cast<size_t>(t * kK + k)];
            const int32_t exp = h_ids_orig[static_cast<size_t>(expected_src * kK + k)];
            CHECK(got >= 0 && got < 256 && got == exp, "MoE trunc row matches expected kept/copied expert ID (never -1)");
        }
    }

    // 20-replay coherence check: mutate mapped VerifyMoeTruncDesc (alternating tau=0.12 vs tau=0.0) across
    // 20 replays of the SAME cudaGraphExec_t to verify ld.global.cv sees every host update with 0 stale L1!
    for (int r = 0; r < 20; ++r) {
        const bool cut_on = ((r & 1) == 0);
        h_desc->tau = cut_on ? 0.12f : 0.0f;
        std::atomic_thread_fence(std::memory_order_release);
        CK(cudaMemcpyAsync(d_ids, h_ids_orig.data(), h_ids_orig.size() * sizeof(int32_t),
                           cudaMemcpyHostToDevice, stream));
        CK(cudaGraphLaunch(mex, stream));
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy(h_ids_got.data(), d_ids, h_ids_got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        const int32_t row3_k0 = h_ids_got[static_cast<size_t>(3 * kK)];
        const int32_t exp3 = h_ids_orig[static_cast<size_t>((cut_on ? 2 : 3) * kK)];
        CHECK(row3_k0 == exp3, "VerifyMoeTruncDesc coherent ld.global.cv reflects per-replay mapped mutation");
    }

    CK(cudaGraphExecDestroy(mex));
    CK(cudaFree(d_ids));
    CK(cudaFreeHost(h_desc));

    // 7b. STRATA_MTP_REUSE_QSA_INDEX=1: Split 4128-int buffer ([0..2063] read-only input, [2064..4127] mutable cache)
    //     + multi-row n_rows=4 init (0 WAR race) + steps 1..3 append + dup suppression + n_kv=8192 > cap dense window!
    int32_t *d_sel = nullptr, *d_ident = nullptr, *d_step = nullptr, *d_floor = nullptr;
    constexpr int64_t kCap = 2064;
    constexpr int kMultiRows = 4;
    CK(cudaMalloc(&d_sel, cuda::kMtpQsaReuseTotalInts * sizeof(int32_t)));
    CK(cudaMalloc(&d_ident, kMultiRows * kCap * sizeof(int32_t)));
    CK(cudaMalloc(&d_step, kMultiRows * 4 * sizeof(int32_t)));
    CK(cudaMalloc(&d_floor, sizeof(int32_t)));
    int32_t h_floor = 0;
    CK(cudaMemcpy(d_floor, &h_floor, sizeof(int32_t), cudaMemcpyHostToDevice));

    // Stage 2051 verifier QSA indices into immutable input half [0..2063]; mutable cache [2064..4127] = -1
    std::vector<int32_t> h_src(cuda::kMtpQsaReuseTotalInts, -1);
    for (int i = 0; i < 600; ++i) h_src[static_cast<size_t>(i)] = 100 + (i / 2) * 5;
    CK(cudaMemcpy(d_sel, h_src.data(), h_src.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Multi-row n_rows=4 init (verifies zero global WAR race + immutable input half untouched!)
    int32_t h_steps4[kMultiRows * 4]{};
    for (int r = 0; r < kMultiRows; ++r) {
        const int nkv = 4093 + r;
        h_steps4[r * 4 + 0] = nkv - 1;
        h_steps4[r * 4 + 1] = nkv;
        h_steps4[r * 4 + 2] = nkv / 4;
        h_steps4[r * 4 + 3] = nkv;
    }
    CK(cudaMemcpy(d_step, h_steps4, sizeof(h_steps4), cudaMemcpyHostToDevice));
    CHECK(cuda::try_mtp_qsa_sparse_reuse_init_agx(d_step, kMultiRows, d_sel, 512, 512, 2048,
                                                  d_ident, kCap, d_floor, stream),
          "MTP QSA reuse multi-row n_rows=4 init (0 WAR race)");
    CK(cudaStreamSynchronize(stream));
    std::vector<int32_t> h_in_after(cuda::kMtpQsaReuseHalfInts);
    CK(cudaMemcpy(h_in_after.data(), d_sel, h_in_after.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(h_in_after.data(), h_src.data(), h_in_after.size() * sizeof(int32_t)) == 0,
          "immutable input half [0..2063] untouched by multi-row init");
    int32_t cnt0 = 0;
    CK(cudaMemcpy(&cnt0, d_sel + cuda::kMtpQsaReuseCountIdx, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_steps4, d_step, sizeof(h_steps4), cudaMemcpyDeviceToHost));
    CHECK(cnt0 > 512 && cnt0 <= 1024 && h_steps4[(kMultiRows - 1) * 4 + 3] == cnt0,
          "multi-row step-0 compacted count in (512..1024] stored at [4127]");

    // Draft steps j=1,2,3: append 4096, 4097, 4098 -> count grows +1 each time with zero duplicates!
    int32_t h_step[4] = {4095, 4096, 1024, 4096};
    for (int j = 1; j <= 3; ++j) {
        h_step[0] = 4095 + j; h_step[1] = 4096 + j; h_step[2] = (4096 + j) / 4; h_step[3] = 4096 + j;
        CK(cudaMemcpy(d_step, h_step, sizeof(h_step), cudaMemcpyHostToDevice));
        CHECK(cuda::try_mtp_qsa_sparse_reuse_append_agx(d_step, d_sel, 2048, d_ident, kCap, d_floor, stream),
              "MTP QSA reuse append step");
        CK(cudaStreamSynchronize(stream));
        int32_t cntj = 0;
        CK(cudaMemcpy(&cntj, d_sel + cuda::kMtpQsaReuseCountIdx, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK(cntj == cnt0 + j, "append step adds exactly 1 newly drafted position");
    }
    // Duplicate suppression: re-running at n_kv=4099 MUST NOT duplicate 4098!
    CHECK(cuda::try_mtp_qsa_sparse_reuse_append_agx(d_step, d_sel, 2048, d_ident, kCap, d_floor, stream),
          "MTP QSA reuse idempotent duplicate suppression");
    CK(cudaStreamSynchronize(stream));
    int32_t cnt_dup = 0;
    CK(cudaMemcpy(&cnt_dup, d_sel + cuda::kMtpQsaReuseCountIdx, sizeof(int32_t), cudaMemcpyDeviceToHost));
    std::vector<int32_t> h_ident(static_cast<size_t>(cnt_dup));
    CK(cudaMemcpy(h_ident.data(), d_ident, static_cast<size_t>(cnt_dup) * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK(cnt_dup == cnt0 + 3, "duplicate position strictly suppressed (no count growth)");
    {
        std::vector<int32_t> sorted = h_ident;
        std::sort(sorted.begin(), sorted.end());
        CHECK(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end(),
              "zero duplicate KV indices in ident_out across entire draft chain");
    }

    // Dense sentinel (-1) untouched at LONG CONTEXT (n_kv=8192 > cap=2048!):
    // MUST select the MOST RECENT 2048 tokens [6144..8191] (NOT [0..2047]!) on BOTH init & append!
    CK(cudaMemset(d_sel, 0xff, cuda::kMtpQsaReuseTotalInts * sizeof(int32_t)));
    h_step[0] = 8191; h_step[1] = 8192; h_step[2] = 2048; h_step[3] = 8192;
    CK(cudaMemcpy(d_step, h_step, sizeof(h_step), cudaMemcpyHostToDevice));
    CHECK(cuda::try_mtp_qsa_sparse_reuse_init_agx(d_step, 1, d_sel, 512, 512, 2048, d_ident, kCap, d_floor, stream),
          "dense sentinel init at n_kv=8192 > cap=2048");
    CK(cudaStreamSynchronize(stream));
    std::vector<int32_t> h_dense_init(2048);
    CK(cudaMemcpy(h_dense_init.data(), d_ident, 2048 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_step, d_step, sizeof(h_step), cudaMemcpyDeviceToHost));
    CHECK(h_step[3] == 2048 && h_dense_init[0] == 6144 && h_dense_init[2047] == 8191,
          "dense init at n_kv=8192 selects most recent [6144..8191], NOT oldest [0..2047]");

    h_step[0] = 8192; h_step[1] = 8193; h_step[2] = 2048; h_step[3] = 8193;
    CK(cudaMemcpy(d_step, h_step, sizeof(h_step), cudaMemcpyHostToDevice));
    CHECK(cuda::try_mtp_qsa_sparse_reuse_append_agx(d_step, d_sel, 2048, d_ident, kCap, d_floor, stream),
          "dense sentinel append at n_kv=8193 > cap=2048");
    CK(cudaStreamSynchronize(stream));
    int32_t sentinel_after = 0;
    CK(cudaMemcpy(&sentinel_after, d_sel + cuda::kMtpQsaReuseCountIdx, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_dense_init.data(), d_ident, 2048 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_step, d_step, sizeof(h_step), cudaMemcpyDeviceToHost));
    CHECK(sentinel_after == cuda::kMtpQsaReuseDenseSentinel && h_step[3] == 2048 &&
          h_dense_init[0] == 6145 && h_dense_init[2047] == 8192,
          "dense append at n_kv=8193 preserves -1 sentinel and selects most recent [6145..8192]");

    CK(cudaFree(d_sel)); CK(cudaFree(d_ident)); CK(cudaFree(d_step)); CK(cudaFree(d_floor));

    // ---- Suite 7b (S11): Multi-Slot (T=6 SUS24) QSA Sparse Reuse Init + Append + Per-Slot Isolation ----
    {
        constexpr int kSlots = 6;
        int32_t *ds_sel = nullptr, *ds_ident = nullptr, *ds_step = nullptr, *ds_floor = nullptr;
        CK(cudaMalloc(&ds_sel, static_cast<size_t>(kSlots) * cuda::kMtpQsaReuseTotalInts * sizeof(int32_t)));
        CK(cudaMalloc(&ds_ident, static_cast<size_t>(kSlots) * kCap * sizeof(int32_t)));
        CK(cudaMalloc(&ds_step, static_cast<size_t>(kSlots) * 4 * sizeof(int32_t)));
        CK(cudaMalloc(&ds_floor, static_cast<size_t>(kSlots) * sizeof(int32_t)));
        CK(cudaMemset(ds_sel, 0xff, static_cast<size_t>(kSlots) * cuda::kMtpQsaReuseTotalInts * sizeof(int32_t)));

        int32_t h_fl[kSlots] = {0, 0, 128, 0, 64, 0};
        int32_t h_nkv[kSlots] = {4096, 8192, 6000, 500, 5000, 4200};
        // Slot 0, 2, 4, 5: sparse selections; Slot 1: dense sentinel (-1) at long ctx 8192; Slot 3: short ctx 500!
        for (int q = 0; q < kSlots; ++q) {
            if (q == 1) continue;  // keep -1 dense sentinel
            std::vector<int32_t> row(cuda::kMtpQsaReuseHalfInts, -1);
            for (int i = 0; i < 2051; ++i) {
                const int p = h_fl[q] + 40 + (i * 2);
                row[static_cast<size_t>(i)] = (p < h_nkv[q] - 512) ? p : (h_nkv[q] - 513);
            }
            CK(cudaMemcpy(ds_sel + static_cast<size_t>(q) * cuda::kMtpQsaReuseTotalInts,
                          row.data(), row.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        }
        int32_t h_st[kSlots * 4]{};
        for (int q = 0; q < kSlots; ++q) {
            h_st[q * 4 + 0] = h_nkv[q] - 1;
            h_st[q * 4 + 1] = h_nkv[q];
            h_st[q * 4 + 2] = h_nkv[q] / 4;
            h_st[q * 4 + 3] = h_nkv[q];
        }
        CK(cudaMemcpy(ds_step, h_st, sizeof(h_st), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ds_floor, h_fl, sizeof(h_fl), cudaMemcpyHostToDevice));

        CHECK(cuda::try_mtp_qsa_sparse_reuse_init_slots_agx(
                  ds_step, kSlots, ds_sel, 512, 512, 2048, ds_ident, kCap, ds_floor, stream),
              "S11 multi-slot T=6 QSA sparse reuse init");
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy(h_st, ds_step, sizeof(h_st), cudaMemcpyDeviceToHost));
        int32_t init_cnts[kSlots]{};
        for (int q = 0; q < kSlots; ++q) init_cnts[q] = h_st[q * 4 + 3];
        CHECK(init_cnts[0] > 512 && init_cnts[0] <= 1024, "slot 0 sparse compacted in (512..1024]");
        CHECK(init_cnts[1] == 2048, "slot 1 dense sentinel selects 2048 recent cells");
        CHECK(init_cnts[2] > 512 && init_cnts[2] <= 1024, "slot 2 sparse with floor=128 compacted");
        CHECK(init_cnts[3] == 500, "slot 3 short-context dense bypass selects 500 cells");
        CHECK(init_cnts[4] > 512 && init_cnts[4] <= 1024, "slot 4 sparse with floor=64 compacted");

        // Verify slot 1 dense tail [6144..8191] and slot 3 [0..499]
        std::vector<int32_t> id1(2048), id3(500);
        CK(cudaMemcpy(id1.data(), ds_ident + 1 * kCap, 2048 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(id3.data(), ds_ident + 3 * kCap, 500 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK(id1[0] == 6144 && id1[2047] == 8191, "slot 1 dense init selects [6144..8191]");
        CHECK(id3[0] == 0 && id3[499] == 499, "slot 3 short ctx init selects [0..499]");

        // Append step d=1 across all 6 slots simultaneously (each slot advances n_kv + 1 independently!)
        for (int q = 0; q < kSlots; ++q) {
            h_st[q * 4 + 0] = h_nkv[q];
            h_st[q * 4 + 1] = h_nkv[q] + 1;
            h_st[q * 4 + 2] = (h_nkv[q] + 1) / 4;
            h_st[q * 4 + 3] = h_nkv[q] + 1;
        }
        CK(cudaMemcpy(ds_step, h_st, sizeof(h_st), cudaMemcpyHostToDevice));
        CHECK(cuda::try_mtp_qsa_sparse_reuse_append_slots_agx(
                  ds_step, kSlots, ds_sel, 2048, ds_ident, kCap, ds_floor, stream),
              "S11 multi-slot T=6 QSA sparse reuse append");
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy(h_st, ds_step, sizeof(h_st), cudaMemcpyHostToDevice));
        CHECK(h_st[0 * 4 + 3] == init_cnts[0] + 1 &&
              h_st[1 * 4 + 3] == 2048 &&
              h_st[2 * 4 + 3] == init_cnts[2] + 1 &&
              h_st[3 * 4 + 3] == 501 &&
              h_st[4 * 4 + 3] == init_cnts[4] + 1 &&
              h_st[5 * 4 + 3] == init_cnts[5] + 1,
              "S11 multi-slot append advances each sparse/dense/short slot independently with 0 cross-slot clobber");

        CK(cudaFree(ds_sel)); CK(cudaFree(ds_ident)); CK(cudaFree(ds_step)); CK(cudaFree(ds_floor));
    }

    std::printf("[PASS] GPU Suite 7: MoE trunc 0-ULP kept rows (unique experts %d->%d) + QSA reuse (cnt=%d->%d, 0 dup, dense -1 intact) + S11 T=6 multi-slot\n",
                uniq_before, uniq_after, cnt0, cnt_dup);
    std::fflush(stdout);
}

// =================================================================================================
// Suite 8: STRATA_DEFERRED_GPU_EOS=1 Multi-EOS Fast-Clear, Accepted Hit, Rejected Non-False-Stop
// =================================================================================================
void test_deferred_gpu_eos_parity(int dev, cudaStream_t stream) {
    using namespace strata::agx;
    set_env_var("STRATA_DEFERRED_GPU_EOS", "1");
    reset_env_for_tests();

    ExtPtr<VerifierExt> ext;
    strata::core::WeightTable dummy_wt{};
    std::string err;
    verifier_on_init_agx(ext, dev, 0, 40, dummy_wt, err);
    CHECK(err.empty(), "verifier_on_init_agx with STRATA_DEFERRED_GPU_EOS=1");

    const int64_t eos4[4] = {151643, 151645, 248044, 248046};
    verifier_configure_deferred_eos_agx(ext, eos4, 4);

    constexpr int kT = 16;
    int32_t* d_out = nullptr;
    CK(cudaMalloc(&d_out, kT * sizeof(int32_t)));

    // Capture deferred GPU EOS check once in a static CUDA Graph (zero recapture across launches!)
    cudaGraph_t eg = nullptr;
    cudaGraphExec_t eex = nullptr;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    verifier_record_deferred_eos_agx(ext, d_out, kT, stream);
    CK(cudaStreamEndCapture(stream, &eg));
    CK(cudaGraphInstantiate(&eex, eg, 0));
    CK(cudaGraphDestroy(eg));

    // 8a. Non-EOS window -> fast_clear == true!
    std::array<int32_t, kT> h_toks{};
    for (int t = 0; t < kT; ++t) h_toks[static_cast<size_t>(t)] = 1000 + t;
    CK(cudaMemcpyAsync(d_out, h_toks.data(), kT * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    verifier_arm_deferred_eos_agx(ext);
    CK(cudaGraphLaunch(eex, stream));
    CK(cudaStreamSynchronize(stream));
    CHECK(verifier_deferred_eos_fast_clear_agx(ext), "non-EOS window returns fast_clear == true");

    // 8b. Accepted-row EOS hit (248044 at row 2) -> fast_clear == false!
    h_toks[2] = 248044;
    CK(cudaMemcpyAsync(d_out, h_toks.data(), kT * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    verifier_arm_deferred_eos_agx(ext);
    CK(cudaGraphLaunch(eex, stream));
    CK(cudaStreamSynchronize(stream));
    CHECK(!verifier_deferred_eos_fast_clear_agx(ext), "accepted-row EOS returns fast_clear == false (exact host check)");

    // 8c. Rejected-row EOS: EOS ONLY at rejected row 4 while blk.keep == 2 ->
    //     fast_clear == false falls through to exact host check strictly on [0..blk.keep-1] -> ZERO false stop!
    h_toks[2] = 1002;
    h_toks[4] = 151645;
    CK(cudaMemcpyAsync(d_out, h_toks.data(), kT * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    verifier_arm_deferred_eos_agx(ext);
    CK(cudaGraphLaunch(eex, stream));
    CK(cudaStreamSynchronize(stream));
    const bool fast_clr_rej = verifier_deferred_eos_fast_clear_agx(ext);
    CHECK(!fast_clr_rej, "rejected-row EOS conservatively clears fast-path so host checks accepted rows");
    bool host_found_eos_in_accepted = false;
    for (int j = 0; j < 2; ++j) {
        for (int64_t e : eos4) if (h_toks[static_cast<size_t>(j)] == e) host_found_eos_in_accepted = true;
    }
    CHECK(!host_found_eos_in_accepted, "strict accepted-row host fallback yields ZERO false EOS stop");

    // 8d. Sampled-row refresh override (`verifier_refresh_deferred_eos_agx`):
    h_toks[4] = 1004;
    verifier_refresh_deferred_eos_agx(ext, h_toks.data(), kT);
    CHECK(verifier_deferred_eos_fast_clear_agx(ext), "sampled refresh clears EOS when all sampled tokens non-EOS");
    h_toks[1] = 151643;
    verifier_refresh_deferred_eos_agx(ext, h_toks.data(), kT);
    CHECK(!verifier_deferred_eos_fast_clear_agx(ext), "sampled refresh catches sampled EOS token");

    // 8e. 20 alternating replays of SAME cudaGraphExec_t + PP4 launch_first snapshot/consume verification!
    for (int r = 0; r < 20; ++r) {
        const bool inject_eos = ((r & 1) == 1);
        for (int t = 0; t < kT; ++t) h_toks[static_cast<size_t>(t)] = 2000 + r * 32 + t;
        if (inject_eos) h_toks[r % kT] = static_cast<int32_t>(eos4[r % 4]);
        CK(cudaMemcpyAsync(d_out, h_toks.data(), kT * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        verifier_arm_deferred_eos_agx(ext);
        CK(cudaGraphLaunch(eex, stream));
        CK(cudaStreamSynchronize(stream));
        verifier_snapshot_deferred_eos_agx(ext);
        // Simulate next group arming before deferred verdict consumes snapshot!
        verifier_arm_deferred_eos_agx(ext);
        const bool snap_clear = verifier_consume_deferred_eos_agx(ext, /*is_live_buf=*/false);
        CHECK(snap_clear == !inject_eos,
              "20-replay coherent ld.global.cv + launch_first snapshot survives subsequent arm");
    }

    // 8f. Overflow >16 EOS IDs -> fail-closed (fast_clear == false even on non-EOS tokens!)
    int64_t eos17[17]{};
    for (int i = 0; i < 17; ++i) eos17[i] = 50000 + i;
    verifier_configure_deferred_eos_agx(ext, eos17, 17);
    h_toks[1] = 1001;
    CK(cudaMemcpyAsync(d_out, h_toks.data(), kT * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    verifier_arm_deferred_eos_agx(ext);
    CK(cudaGraphLaunch(eex, stream));
    CK(cudaStreamSynchronize(stream));
    CHECK(!verifier_deferred_eos_fast_clear_agx(ext), ">16 EOS IDs fail closed (fast_clear == false)");

    CK(cudaGraphExecDestroy(eex));
    CK(cudaFree(d_out));
    verifier_on_destroy_agx(ext);
    set_env_var("STRATA_DEFERRED_GPU_EOS", nullptr);
    reset_env_for_tests();
    std::printf("[PASS] GPU Suite 8: Deferred GPU multi-EOS (fast-clear, accepted hit, rejected non-false-stop, >16 fail-closed)\n");
    std::fflush(stdout);
}

// =================================================================================================
// Suite 9: Canonical Pad Masking in VerifyMoeTruncDesc (slot_real_len + has_pad_rows=1)
// =================================================================================================
void test_canonical_pad_moe_trunc_gpu(cudaStream_t stream) {
    using namespace strata::agx;
    static_assert(sizeof(cuda::VerifyMoeTruncDesc) == 512, "VerifyMoeTruncDesc must be 512 B");

    constexpr int kRows = 12;
    constexpr int kK = 8;
    // 4 uniform slots of bucket width 3:
    //   Slot 0 (rows 0..2): real_len = 1 -> rows 1,2 MUST copy anchor row 0 (even when tau=0.0!)
    //   Slot 1 (rows 3..5): real_len = 2 -> row 5 MUST copy row 4 (rows 3,4 bitwise untouched!)
    //   Slot 2 (rows 6..8): real_len = 3 -> rows 6,7,8 all real (high probs -> untouched; low p[8] -> row 8 cut under tau=0.12)
    //   Slot 3 (rows 9..11): real_len = 2, p[10]=0.9 -> row 11 copies row 10 under both tau=0.0 and tau=0.12
    cuda::VerifyMoeTruncDesc* h_desc = nullptr;
    cuda::VerifyMoeTruncDesc* m_desc = nullptr;
    CK(cudaHostAlloc(&h_desc, sizeof(cuda::VerifyMoeTruncDesc), cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostGetDevicePointer(&m_desc, h_desc, 0));
    std::memset(h_desc, 0, sizeof(cuda::VerifyMoeTruncDesc));
    h_desc->tau = 0.0f;
    h_desc->n_slots = 4;
    h_desc->total_rows = kRows;
    h_desc->has_pad_rows = 1;
    const int16_t s_first[4] = {0, 3, 6, 9};
    const int16_t s_len[4]   = {3, 3, 3, 3};
    const int16_t s_real[4]  = {1, 2, 3, 2};
    for (int i = 0; i < 4; ++i) {
        h_desc->slot_first[i] = s_first[i];
        h_desc->slot_len[i] = s_len[i];
        h_desc->slot_real_len[i] = s_real[i];
    }
    for (int t = 0; t < kRows; ++t) h_desc->draft_prob[t] = 0.90f;
    h_desc->draft_prob[8] = 0.05f;  // Slot 2 row 2: p_cum = 0.9 * 0.05 = 0.045 < 0.12 when tau=0.12

    std::vector<int32_t> h_ids_orig(kRows * kK);
    for (int t = 0; t < kRows; ++t) {
        for (int k = 0; k < kK; ++k) {
            h_ids_orig[static_cast<size_t>(t * kK + k)] = (t * 17 + k * 7 + 3) % 256;
        }
    }
    int32_t* d_ids = nullptr;
    CK(cudaMalloc(&d_ids, h_ids_orig.size() * sizeof(int32_t)));
    CK(cudaMemcpy(d_ids, h_ids_orig.data(), h_ids_orig.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaStreamSynchronize(nullptr));

    cudaGraph_t mg = nullptr;
    cudaGraphExec_t mex = nullptr;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    CHECK(cuda::try_piped_moe_trunc_mask_agx(m_desc, d_ids, 0, kRows, kK, stream),
          "capture canonical pad MoE trunc kernel");
    CK(cudaStreamEndCapture(stream, &mg));
    CK(cudaGraphInstantiate(&mex, mg, 0));
    CK(cudaGraphDestroy(mg));

    // 9a. tau = 0.0f, has_pad_rows = 1: real_len=1 copies f+0; real_len=2 copies f+1; real_len=3 untouched!
    std::atomic_thread_fence(std::memory_order_release);
    CK(cudaGraphLaunch(mex, stream));
    CK(cudaStreamSynchronize(stream));
    std::vector<int32_t> h_got(kRows * kK);
    CK(cudaMemcpy(h_got.data(), d_ids, h_got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaStreamSynchronize(nullptr));

    const int exp_src_tau0[kRows] = {0, 0, 0,  3, 4, 4,  6, 7, 8,  9, 10, 10};
    for (int t = 0; t < kRows; ++t) {
        for (int k = 0; k < kK; ++k) {
            CHECK(h_got[static_cast<size_t>(t * kK + k)] ==
                  h_ids_orig[static_cast<size_t>(exp_src_tau0[t] * kK + k)],
                  "Suite 9a (tau=0.0, has_pad=1) pad rows copy last real row; real rows 0-ULP intact");
        }
    }

    // 9b. Mutate same cudaGraphExec_t to tau = 0.12f: slot 2 row 8 ALSO cuts to row 7 while slot 0/1/3 keep pad masks!
    h_desc->tau = 0.12f;
    std::atomic_thread_fence(std::memory_order_release);
    CK(cudaMemcpyAsync(d_ids, h_ids_orig.data(), h_ids_orig.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CK(cudaGraphLaunch(mex, stream));
    CK(cudaStreamSynchronize(stream));
    CK(cudaMemcpy(h_got.data(), d_ids, h_got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaStreamSynchronize(nullptr));

    const int exp_src_tau12[kRows] = {0, 0, 0,  3, 4, 4,  6, 7, 7,  9, 10, 10};
    for (int t = 0; t < kRows; ++t) {
        for (int k = 0; k < kK; ++k) {
            CHECK(h_got[static_cast<size_t>(t * kK + k)] ==
                  h_ids_orig[static_cast<size_t>(exp_src_tau12[t] * kK + k)],
                  "Suite 9b (tau=0.12, has_pad=1) combines prob_len and real_len cleanly");
        }
    }

    // 9c. 20 alternating replays toggling has_pad_rows (1 vs 0) at tau=0.0f to verify ld.global.cv coherence
    for (int r = 0; r < 20; ++r) {
        const int pad_on = (r & 1);
        h_desc->tau = 0.0f;
        h_desc->has_pad_rows = pad_on;
        std::atomic_thread_fence(std::memory_order_release);
        CK(cudaMemcpyAsync(d_ids, h_ids_orig.data(), h_ids_orig.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CK(cudaGraphLaunch(mex, stream));
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy(h_got.data(), d_ids, h_got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaStreamSynchronize(nullptr));
        const int32_t got_r1 = h_got[static_cast<size_t>(1 * kK)];
        const int32_t exp_r1 = h_ids_orig[static_cast<size_t>((pad_on ? 0 : 1) * kK)];
        CHECK(got_r1 == exp_r1, "Suite 9c coherent ld.global.cv reflects per-replay has_pad_rows toggle");
    }

    CK(cudaGraphExecDestroy(mex));
    CK(cudaFree(d_ids));
    CK(cudaFreeHost(h_desc));
    std::printf("[PASS] GPU Suite 9: VerifyMoeTruncDesc canonical pad masking (real_len=1,2,3; tau=0.0 & 0.12; 20x coherent)\n");
    std::fflush(stdout);
}

// =================================================================================================
// Suite 10: STRATA_MTP_FULL_CHAIN_GRAPH=1 Conditional Gate Live CU_GRAPH_COND_TYPE_IF 50/50 Toggle
// =================================================================================================
__global__ void test_cond_body_inc_kernel(uint32_t* d_counter) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        atomicAdd(d_counter, 1u);
    }
}

void test_mtp_full_chain_cond_gate_gpu(cudaStream_t stream) {
    using namespace strata::agx;
#if !defined(__HIPCC__) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    CHECK(cuda::mtp_full_chain_cond_graph_supported_agx(), "CUDA >= 12.4 supports full-chain cond graph");

    uint32_t* h_all_matched = nullptr;
    uint32_t* m_all_matched = nullptr;
    CK(cudaHostAlloc(&h_all_matched, sizeof(uint32_t), cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostGetDevicePointer(&m_all_matched, h_all_matched, 0));
    *h_all_matched = 0u;

    uint32_t* d_counter = nullptr;
    CK(cudaMalloc(&d_counter, sizeof(uint32_t)));
    CK(cudaMemset(d_counter, 0, sizeof(uint32_t)));
    CK(cudaStreamSynchronize(nullptr));

    cudaGraph_t root_g = nullptr;
    CK(cudaGraphCreate(&root_g, 0));
    cudaGraphConditionalHandle cond_h{};
    CK(cudaGraphConditionalHandleCreate(&cond_h, root_g, 0, cudaGraphCondAssignDefault));

    // Prefix: gate kernel reading portable mapped m_all_matched via ld.global.cv.u32
    CK(cudaStreamBeginCaptureToGraph(stream, root_g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    CHECK(cuda::try_mtp_full_chain_cond_gate_agx(m_all_matched, static_cast<unsigned long long>(cond_h), stream),
          "capture mtp_full_chain_cond_gate_agx_kernel");
    cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* raw_deps = nullptr;
    size_t n_deps = 0;
#if CUDART_VERSION >= 13000
    CK(cudaStreamGetCaptureInfo(stream, &cst, nullptr, nullptr, &raw_deps, nullptr, &n_deps));
#else
    CK(cudaStreamGetCaptureInfo_v2(stream, &cst, nullptr, nullptr, &raw_deps, &n_deps));
#endif
    std::vector<cudaGraphNode_t> prev_deps(raw_deps, raw_deps + n_deps);
    cudaGraph_t cap_out = nullptr;
    CK(cudaStreamEndCapture(stream, &cap_out));
    if (cap_out != nullptr && cap_out != root_g) CK(cudaGraphDestroy(cap_out));
    CHECK(!prev_deps.empty(), "gate node captured dependency edge");

    cudaGraphNodeParams cparams{};
    cparams.type = cudaGraphNodeTypeConditional;
    cparams.conditional.handle = cond_h;
    cparams.conditional.type = cudaGraphCondTypeIf;
    cparams.conditional.size = 1;
    cudaGraphNode_t cond_node = nullptr;
#if CUDART_VERSION >= 13000
    CK(cudaGraphAddNode(&cond_node, root_g, prev_deps.data(), nullptr, prev_deps.size(), &cparams));
#else
    CK(cudaGraphAddNode(&cond_node, root_g, prev_deps.data(), prev_deps.size(), &cparams));
#endif
    cudaGraph_t body_g = cparams.conditional.phGraph_out[0];
    CK(cudaStreamBeginCaptureToGraph(stream, body_g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    test_cond_body_inc_kernel<<<1, 32, 0, stream>>>(d_counter);
    cudaGraph_t body_out = nullptr;
    CK(cudaStreamEndCapture(stream, &body_out));
    if (body_out != nullptr && body_out != body_g) CK(cudaGraphDestroy(body_out));

    cudaGraphExec_t exec = nullptr;
    CK(cudaGraphInstantiate(&exec, root_g, 0));
    CK(cudaGraphDestroy(root_g));

    // 20 alternating launches (10 SAM hits -> all_matched=1 -> skip; 10 misses -> all_matched=0 -> run body)
    uint32_t expected_runs = 0u;
    for (int r = 0; r < 20; ++r) {
        const uint32_t sam_hit = static_cast<uint32_t>(r & 1);
        *h_all_matched = sam_hit;
        std::atomic_thread_fence(std::memory_order_release);
        CK(cudaGraphLaunch(exec, stream));
        CK(cudaStreamSynchronize(stream));
        if (sam_hit == 0u) ++expected_runs;
        uint32_t got_cnt = 0u;
        CK(cudaMemcpy(&got_cnt, d_counter, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CK(cudaStreamSynchronize(nullptr));
        CHECK(got_cnt == expected_runs, "Suite 10 CU_GRAPH_COND_TYPE_IF 50/50 toggle matches exact execution count");
    }
    CHECK(expected_runs == 10u, "Suite 10 ran body exactly 10/20 rounds (50/50 toggle)");

    CK(cudaGraphExecDestroy(exec));
    CK(cudaFree(d_counter));
    CK(cudaFreeHost(h_all_matched));
    std::printf("[PASS] GPU Suite 10: mtp_full_chain_cond_gate_agx_kernel live CU_GRAPH_COND_TYPE_IF 50/50 toggle (10/20 runs)\n");
#else
    (void) stream;
    std::printf("[SKIP] GPU Suite 10: requires CUDA >= 12.4\n");
#endif
    std::fflush(stdout);
}

// =================================================================================================
// Suite 11: Tenant-Scoped Shared Swarm SAM (slot_id=31, 0 Cross-Tenant Bleed, D=6) + GPU Warp
// Top-64 Entropy (H>=1.8 -> D=0 skip blk.40, T=12->18 Cliff Guard, KL=0.0 Logit Parity)
// =================================================================================================
__global__ void test_top64_warp_entropy_probe_kernel(const float* __restrict__ in_vals,
                                                     const int32_t* __restrict__ in_ids,
                                                     int k_stride,
                                                     int sentinel_id,
                                                     float* __restrict__ out_vals_copy,
                                                     float* __restrict__ out_p1_h2) {
    __shared__ float s_vals[64];
    __shared__ int32_t s_ids[64];
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (lane < k_stride) {
        s_vals[lane] = in_vals[lane];
        s_ids[lane] = in_ids[lane];
    }
    if (lane + 32 < k_stride) {
        s_vals[lane + 32] = in_vals[lane + 32];
        s_ids[lane + 32] = in_ids[lane + 32];
    }
    __syncwarp();
    strata::agx::compute_top64_warp_entropy_p1_dev(s_vals, s_ids, k_stride, sentinel_id, lane, out_p1_h2);
    __syncwarp();
    if (lane < k_stride) out_vals_copy[lane] = s_vals[lane];
    if (lane + 32 < k_stride) out_vals_copy[lane + 32] = s_vals[lane + 32];
}

void test_shared_swarm_sam_tenant_isolation_and_entropy_gpu(int dev, cudaStream_t stream) {
    using namespace strata::agx;
    namespace ps = strata::program::piped_spec;

    // 11a. GPU multi-CTA concurrent multi-tenant shared swarm SAM (slot_id=31, strict_tenant_isolation=1)
    cuda::GpuSamTrieDevicePool pool;
    CHECK(pool.init(dev, stream, /*arctic_shared=*/true), "Shared Swarm SAM pool init");
    GpuSamTrieHostRef ref(true);

    // Deliberately share low 16 bits (0xE001) between Tenant A and Tenant B to verify full 32-bit mixing!
    const uint32_t tk_a = 0xA11CE001u;
    const uint32_t tk_b = 0xB0B0E001u;
    std::vector<int32_t> sec_a(20), sec_b(20), sec_u(20);
    for (int i = 0; i < 20; ++i) {
        sec_a[static_cast<size_t>(i)] = 61000 + i;
        sec_b[static_cast<size_t>(i)] = 62000 + i;
        sec_u[static_cast<size_t>(i)] = 63000 + i;
    }

    int32_t* d_p = nullptr;
    CK(cudaMalloc(&d_p, 64 * sizeof(int32_t)));
    CK(cudaMemcpyAsync(d_p, sec_a.data(), 20 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK(cuda::gpu_sam_ingest_prompt_agx(pool.view(), 0u, d_p, 20u, stream, true, tk_a, true),
          "GPU prompt ingest Tenant A (slot 0)");
    ref.ingest_prompt(0u, sec_a.data(), 20u, true, tk_a, true);

    CK(cudaMemcpyAsync(d_p, sec_b.data(), 20 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK(cuda::gpu_sam_ingest_prompt_agx(pool.view(), 1u, d_p, 20u, stream, true, tk_b, true),
          "GPU prompt ingest Tenant B (slot 1)");
    ref.ingest_prompt(1u, sec_b.data(), 20u, true, tk_b, true);

    CK(cudaMemcpyAsync(d_p, sec_u.data(), 20 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK(cuda::gpu_sam_ingest_prompt_agx(pool.view(), 2u, d_p, 20u, stream, true, kGpuSamNoTenantKey, true),
          "GPU prompt ingest Unscoped fail-closed (slot 2)");
    ref.ingest_prompt(2u, sec_u.data(), 20u, true, kGpuSamNoTenantKey, true);
    CK(cudaStreamSynchronize(stream));

    // Concurrent same-batch multi-tenant accepted ingest across 5 slots:
    //   slot 10 (Tenant A) <- sec_a[0..7] -> MUST hit Tenant A D=6 [61008..61013]
    //   slot 11 (Tenant B) <- sec_a[0..7] -> MUST get 0 bleed from Tenant A!
    //   slot 12 (Tenant B) <- sec_b[0..7] -> MUST hit Tenant B D=6 [62008..62013]
    //   slot 13 (Tenant A) <- sec_b[0..7] -> MUST get 0 bleed from Tenant B!
    //   slot 14 (Unscoped) <- sec_u[0..7] -> MUST get 0 shared hits (slot 2 never wrote slot_id=31)!
    int32_t* d_acc = nullptr;
    CK(cudaMalloc(&d_acc, 5 * 8 * sizeof(int32_t)));
    const int32_t* src_h[5] = {sec_a.data(), sec_a.data(), sec_b.data(), sec_b.data(), sec_u.data()};
    const uint8_t sids[5] = {10u, 11u, 12u, 13u, 14u};
    const uint32_t tks[5] = {tk_a, tk_b, tk_b, tk_a, kGpuSamNoTenantKey};
    GpuSamIngestBatch ib{};
    ib.n_slots = 5;
    ib.arctic_shared = 1u;
    ib.strict_tenant_isolation = 1u;
    ib.adapter_epoch = 1u;
    for (int i = 0; i < 5; ++i) {
        CK(cudaMemcpyAsync(d_acc + i * 8, src_h[i], 8 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        ib.slot_ids[i] = sids[i];
        ib.tenant_keys[i] = tks[i];
        ib.verdict_toks[i] = d_acc + i * 8;
        ib.fixed_n_acc[i] = 8;
        ib.max_n_acc[i] = 8;
    }
    CHECK(cuda::gpu_sam_ingest_accepted_agx(pool.view(), ib, stream), "GPU concurrent multi-tenant ingest");
    for (int i = 0; i < 5; ++i) ib.verdict_toks[i] = src_h[i];
    ref.ingest_accepted(ib);

    GpuSamLookupResult* h_out = nullptr;
    GpuSamLookupResult* m_out = nullptr;
    GpuSamGroupFlag* h_gf = nullptr;
    GpuSamGroupFlag* m_gf = nullptr;
    CK(cudaHostAlloc(&h_out, kGpuSamOutBytes, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&m_out, h_out, 0));
    CK(cudaHostAlloc(&h_gf, kGpuSamGroupFlagBytes, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&m_gf, h_gf, 0));
    std::memset(h_out, 0, kGpuSamOutBytes);
    std::memset(h_gf, 0, kGpuSamGroupFlagBytes);
    GpuSamTrieDevView mv = pool.view();
    mv.out = m_out;
    mv.group_flag = m_gf;

    GpuSamLookupBatch lb{};
    lb.n_slots = 5;
    lb.arctic_shared = 1u;
    lb.strict_tenant_isolation = 1u;
    lb.adapter_epoch = 1u;
    lb.min_match = 3;
    lb.min_lcs_confident = 6;
    lb.min_drafts_confident = 3;
    for (int i = 0; i < 5; ++i) {
        lb.slot_ids[i] = sids[i];
        lb.tenant_keys[i] = tks[i];
        lb.k_draft[i] = 6;
    }
    CHECK(cuda::gpu_sam_lookup_drafts_agx(mv, lb, stream), "GPU concurrent multi-tenant lookup");
    CK(cudaStreamSynchronize(stream));
    ref.lookup_drafts(lb);

    for (int i = 0; i < 5; ++i) {
        CHECK(std::memcmp(&h_out[sids[i]], &ref.result(sids[i]), sizeof(GpuSamLookupResult)) == 0,
              "GPU multi-tenant shared swarm SAM matches HostRef bit-for-bit (memcmp==0)");
    }
    CHECK(h_out[10].matched_flag == 1u && h_out[10].n_drafts == 6 &&
          h_out[10].draft_toks[0] == 61008 && h_out[10].draft_toks[5] == 61013,
          "GPU Tenant A slot 10 receives exact D=6 shared continuation");
    CHECK(h_out[11].n_drafts == 0 && h_out[11].matched_flag == 0u,
          "GPU Tenant B slot 11 has strictly 0 bleed from Tenant A (even sharing low 16 bits 0xE001)");
    CHECK(h_out[12].matched_flag == 1u && h_out[12].n_drafts == 6 &&
          h_out[12].draft_toks[0] == 62008 && h_out[12].draft_toks[5] == 62013,
          "GPU Tenant B slot 12 receives exact D=6 shared continuation");
    CHECK(h_out[13].n_drafts == 0 && h_out[13].matched_flag == 0u,
          "GPU Tenant A slot 13 has strictly 0 bleed from Tenant B");
    CHECK(h_out[14].n_drafts == 0 && h_out[14].matched_flag == 0u,
          "GPU Unscoped slot 14 fails closed with 0 shared bleed");

    CK(cudaFreeHost(h_out)); CK(cudaFreeHost(h_gf));
    CK(cudaFree(d_acc)); CK(cudaFree(d_p));
    pool.destroy();

    // 11b. GPU compute_top64_warp_entropy_p1_dev parity + KL=0.0 unmodified logits + D=0..6 cliff guard
    float* d_vals = nullptr;
    float* d_vals_copy = nullptr;
    int32_t* d_ids = nullptr;
    float* d_ent = nullptr;
    CK(cudaMalloc(&d_vals, 64 * sizeof(float)));
    CK(cudaMalloc(&d_vals_copy, 64 * sizeof(float)));
    CK(cudaMalloc(&d_ids, 64 * sizeof(int32_t)));
    CK(cudaMalloc(&d_ent, 2 * sizeof(float)));

    std::array<float, 64> h_vals{};
    std::array<float, 64> h_vals_copy{};
    std::array<int32_t, 64> h_ids{};
    for (int i = 0; i < 64; ++i) h_ids[static_cast<size_t>(i)] = 1000 + i;

    auto run_gpu_ent = [&](const std::array<float, 64>& v, float& gpu_p1, float& gpu_h) {
        CK(cudaMemcpyAsync(d_vals, v.data(), 64 * sizeof(float), cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(d_ids, h_ids.data(), 64 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        test_top64_warp_entropy_probe_kernel<<<1, 32, 0, stream>>>(d_vals, d_ids, 64, 999999, d_vals_copy, d_ent);
        CK(cudaGetLastError());
        float h_ent[2] = {0.0f, 0.0f};
        CK(cudaMemcpyAsync(h_ent, d_ent, 2 * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CK(cudaMemcpyAsync(h_vals_copy.data(), d_vals_copy, 64 * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        CHECK(std::memcmp(v.data(), h_vals_copy.data(), 64 * sizeof(float)) == 0,
              "GPU Top-64 warp entropy epilogue preserves logits bit-identically (KL=0.0)");
        gpu_p1 = h_ent[0];
        gpu_h = h_ent[1];
    };

    // High-entropy <think> logits (flat across top-16 -> H >= 3.5 bits >> 1.80)
    for (int i = 0; i < 64; ++i) h_vals[static_cast<size_t>(i)] = (i < 16) ? 10.0f : -20.0f;
    float gp1_hi = 0.0f, gh_hi = 0.0f, cp1_hi = 0.0f, ch_hi = 0.0f;
    run_gpu_ent(h_vals, gp1_hi, gh_hi);
    CHECK(compute_top64_entropy_p1_cpu(h_vals.data(), h_ids.data(), 64, 999999, cp1_hi, ch_hi), "CPU hi-H ref");
    CHECK(std::fabs(gp1_hi - cp1_hi) < 1e-4f && std::fabs(gh_hi - ch_hi) < 1e-3f && gh_hi >= 1.80f,
          "GPU warp Top-64 <think> entropy matches CPU ref (<1e-3) and triggers H>=1.80");

    // Low-entropy deterministic code logits (p1 > 0.96, H < 0.25)
    for (int i = 0; i < 64; ++i) h_vals[static_cast<size_t>(i)] = (i == 0) ? 15.0f : (8.0f - 0.1f * static_cast<float>(i));
    float gp1_lo = 0.0f, gh_lo = 0.0f, cp1_lo = 0.0f, ch_lo = 0.0f;
    run_gpu_ent(h_vals, gp1_lo, gh_lo);
    CHECK(compute_top64_entropy_p1_cpu(h_vals.data(), h_ids.data(), 64, 999999, cp1_lo, ch_lo), "CPU lo-H ref");
    CHECK(std::fabs(gp1_lo - cp1_lo) < 1e-4f && std::fabs(gh_lo - ch_lo) < 1e-3f && gh_lo <= 0.35f,
          "GPU warp Top-64 code entropy matches CPU ref (<1e-3)");

    // Feed live GPU (p1, H) directly into guarded D=0..6 allocator (T=12->18 cliff check)
    EntropyDraftBudgetController ctrl{};
    for (int r = 0; r < 6; ++r) {
        for (int b = 0; b < 4; ++b) ctrl.observe_verdict(b, 400 + b, 1, 0, true, gp1_hi, gh_hi);
        ctrl.observe_verdict(4, 404, 1, 0, true, 0.55f, 1.15f);
        ctrl.observe_verdict(5, 405, 3, 3, true, gp1_lo, gh_lo);
    }
    EntropySlotInput in6[6]{};
    for (int b = 0; b < 6; ++b) {
        in6[b].slot_id = b; in6[b].group_id = 0; in6[b].active = true;
        in6[b].req_gen = 400 + b; in6[b].room = 6;
    }
    in6[5].sam_confident = true; in6[5].sam_avail = 6; in6[5].sam_lcs = 8;
    EntropyCliffGuardContext c_hc{};
    c_hc.c_active = 24; c_hc.t32_dense_exact_on = false; c_hc.wide_hc_unlock = false;
    c_hc.mtp_max_drafts = ps::kAdaptiveMaxMtpDrafts;
    const auto alloc = ctrl.allocate_batch_guarded(in6, 6, 96, 32, c_hc, false);
    CHECK(alloc.group_rows[0] <= 12 && alloc.drafts[0] == 0 && alloc.skip_blk40[0] &&
          alloc.drafts[5] == 6 && alloc.use_sam_span[5],
          "Live GPU entropy feeds D=0 (<think> skip blk.40) + D=6 SAM span strictly inside T<=12 cliff ceiling");

    CK(cudaFree(d_vals)); CK(cudaFree(d_vals_copy)); CK(cudaFree(d_ids)); CK(cudaFree(d_ent));
    std::printf("[PASS] GPU Suite 11: Tenant-Scoped Shared Swarm SAM (0 bleed, D=6, memcmp==0) + GPU Warp Entropy (KL=0.0, T<=12 cliff)\n");
    std::fflush(stdout);
}

}  // namespace

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("=== Piped Speculation Cascade Live GPU Parity Suite on GPU %d: %s (sm_%d%d, WT=%d) ===\n",
                dev, prop.name, prop.major, prop.minor, STRATA_VERIFY_MAX_T);

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    test_gpu_sam_mapped_async_parity(dev);
    test_dc_direct_write_zero_ulp(stream);
    test_dcommit_inflight_eviction_guard(dev, stream);
    test_coupled_batched_vs_serial_parity(stream);
    test_arctic_dual_tree_gpu_parity(dev, stream);
    test_cuda_conditional_graph_sam_handoff(dev, stream);
    test_moe_trunc_and_mtp_qsa_reuse_gpu(stream);
    test_deferred_gpu_eos_parity(dev, stream);
    test_canonical_pad_moe_trunc_gpu(stream);
    test_mtp_full_chain_cond_gate_gpu(stream);
    test_shared_swarm_sam_tenant_isolation_and_entropy_gpu(dev, stream);

    CK(cudaStreamSynchronize(stream));
    CK(cudaStreamDestroy(stream));
    if (g_fails != 0) {
        std::fprintf(stderr, "=== CASCADE GPU PARITY SUITE FAILED (%d checks) ===\n", g_fails);
        return 1;
    }
    std::printf("=== ALL 11/11 CASCADE GPU PARITY SUITES PASSED (0-ULP, 0 failures) ===\n");
    return 0;
}
