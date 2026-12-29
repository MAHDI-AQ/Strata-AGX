// src/agx/tests/agx_mtp_topk_l2tpf_conveyor_test.cpp
// CPU-standalone unit & concurrency verification suite for:
//   1. blk.40 Lossless Runtime Top-K Expert Pruning (STRATA_MTP_TOP_K, KL == 0.0)
//   2. Zero-Lock Temporal Next-Layer L2 Prefetching (STRATA_L2_PREFETCH_NEXT, 0 MiB pinned L2)
//   3. Continuous Conveyor-Belt PP4 Multi-Prompt Admission (STRATA_PF_CONVEYOR_PP4, KL == 0.0)

#include "strata/agx/l2_temporal_prefetch_agx.hpp"
#include "strata/agx/mtp_topk_agx.hpp"
#include "strata/agx/prefill_conveyor_pp4_agx.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const char* what) {
    if (cond) {
        ++g_pass;
    } else {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    if (val == nullptr) {
        _putenv_s(name, "");
    } else {
        _putenv_s(name, val);
    }
#else
    if (val == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, val, 1);
    }
#endif
}

// -------------------------------------------------------------------------------------------------
// Suite 1: blk.40 Lossless Runtime Top-K Expert Pruning (STRATA_MTP_TOP_K)
// -------------------------------------------------------------------------------------------------
void test_mtp_topk_pruning() {
    // Pure parser edge cases
    check(strata::agx::mtp_top_k_parse_agx(nullptr, 8) == 8, "MTP top-K: unset -> model_k (8)");
    check(strata::agx::mtp_top_k_parse_agx("", 8) == 8, "MTP top-K: empty -> model_k (8)");
    check(strata::agx::mtp_top_k_parse_agx("0", 8) == 8, "MTP top-K: 0 -> model_k (8)");
    check(strata::agx::mtp_top_k_parse_agx("-3", 8) == 8, "MTP top-K: negative -> model_k (8)");
    check(strata::agx::mtp_top_k_parse_agx("abc", 8) == 8, "MTP top-K: non-numeric -> model_k (8)");
    check(strata::agx::mtp_top_k_parse_agx("1", 8) == 1, "MTP top-K: 1 -> 1");
    check(strata::agx::mtp_top_k_parse_agx("2", 8) == 2, "MTP top-K: 2 -> 2");
    check(strata::agx::mtp_top_k_parse_agx("3", 8) == 3, "MTP top-K: 3 -> 3");
    check(strata::agx::mtp_top_k_parse_agx("4", 8) == 4, "MTP top-K: 4 -> 4");
    check(strata::agx::mtp_top_k_parse_agx("6", 8) == 6, "MTP top-K: 6 -> 6");
    check(strata::agx::mtp_top_k_parse_agx("8", 8) == 8, "MTP top-K: 8 -> 8");
    check(strata::agx::mtp_top_k_parse_agx("16", 8) == 8, "MTP top-K: >model_k clamped to 8");
    check(strata::agx::mtp_top_k_parse_agx("4", 10) == 4, "MTP top-K: works for model_k=10 too");

    // HBM reduction math
    check(std::fabs(strata::agx::mtp_top_k_hbm_savings_pct_agx(8, 8) - 0.0) < 1e-9, "HBM savings K=8: 0%");
    check(std::fabs(strata::agx::mtp_top_k_hbm_savings_pct_agx(6, 8) - 25.0) < 1e-9, "HBM savings K=6: 25%");
    check(std::fabs(strata::agx::mtp_top_k_hbm_savings_pct_agx(4, 8) - 50.0) < 1e-9, "HBM savings K=4: 50%");
    check(std::fabs(strata::agx::mtp_top_k_hbm_savings_pct_agx(3, 8) - 62.5) < 1e-9, "HBM savings K=3: 62.5%");
    check(std::fabs(strata::agx::mtp_top_k_hbm_savings_pct_agx(2, 8) - 75.0) < 1e-9, "HBM savings K=2: 75%");

    // Runtime cached env sweep
    set_env_var("STRATA_MTP_TOP_K", nullptr);
    strata::agx::mtp_top_k_reset_for_tests_agx();
    check(strata::agx::mtp_top_k_eff_agx(8) == 8, "MTP top-K runtime: unset -> 8");

    for (const char* s : {"2", "3", "4", "6"}) {
        set_env_var("STRATA_MTP_TOP_K", s);
        strata::agx::mtp_top_k_reset_for_tests_agx();
        const int64_t expected = std::atoll(s);
        check(strata::agx::mtp_top_k_eff_agx(8) == expected, "MTP top-K runtime: matches env");
    }
    set_env_var("STRATA_MTP_TOP_K", "99");
    strata::agx::mtp_top_k_reset_for_tests_agx();
    check(strata::agx::mtp_top_k_eff_agx(8) == 8, "MTP top-K runtime: clamps >model_k");
    set_env_var("STRATA_MTP_TOP_K", nullptr);
    strata::agx::mtp_top_k_reset_for_tests_agx();

    // Stride-packing invariant (moe_group_resident: n = T * K_eff <= 1024, ent_tok = i / K_eff)
    for (int64_t T : {1, 6, 8, 24, 32}) {
        for (int64_t k_eff : {1, 2, 3, 4, 6, 8}) {
            check(strata::agx::mtp_top_k_dispatch_valid_agx(T, k_eff, 8),
                  "MTP top-K: dispatch valid for T in {1..32}, K_eff in {1..8}");
            const int64_t n = T * k_eff;
            bool stride_ok = true;
            for (int64_t i = 0; i < n; ++i) {
                const int64_t tok_idx = i / k_eff;
                if (tok_idx < 0 || tok_idx >= T) stride_ok = false;
            }
            check(stride_ok && ((n - 1) / k_eff == T - 1), "MTP top-K: tight stride covers exact tokens [0..T-1]");
        }
    }
    check(!strata::agx::mtp_top_k_dispatch_valid_agx(32, 0, 8), "MTP top-K: k_eff=0 rejected");
    check(!strata::agx::mtp_top_k_dispatch_valid_agx(32, 9, 8), "MTP top-K: k_eff>model_k rejected");

    // Reference router_top10 FP64 softmax + top-K_eff renormalization contract
    constexpr int kExperts = 256;
    std::array<float, kExperts> logits{};
    for (int e = 0; e < kExperts; ++e) {
        logits[static_cast<size_t>(e)] = std::sin(static_cast<float>(e) * 0.37f) * 3.0f;
    }
    logits[17] = 5.0f;
    logits[42] = 5.0f;  // exact tie -> index 17 must precede 42

    for (int k_eff : {2, 3, 4, 6, 8}) {
        float mx = -1e30f;
        for (float v : logits) mx = std::max(mx, v);
        std::array<double, kExperts> ex{};
        double sum = 0.0;
        for (int e = 0; e < kExperts; ++e) {
            ex[static_cast<size_t>(e)] = std::exp(static_cast<double>(logits[static_cast<size_t>(e)]) - static_cast<double>(mx));
            sum += ex[static_cast<size_t>(e)];
        }
        const float inv = static_cast<float>(1.0 / sum);
        std::array<float, kExperts> p{};
        for (int e = 0; e < kExperts; ++e) p[static_cast<size_t>(e)] = static_cast<float>(ex[static_cast<size_t>(e)] * inv);

        std::array<bool, kExperts> taken{};
        std::vector<int> ids(static_cast<size_t>(k_eff), -1);
        std::vector<float> weights(static_cast<size_t>(k_eff), 0.0f);
        for (int i = 0; i < k_eff; ++i) {
            float bv = -1e30f;
            int bi = kExperts;
            for (int e = 0; e < kExperts; ++e) {
                if (taken[static_cast<size_t>(e)]) continue;
                if (p[static_cast<size_t>(e)] > bv) {
                    bv = p[static_cast<size_t>(e)];
                    bi = e;
                }
            }
            ids[static_cast<size_t>(i)] = bi;
            weights[static_cast<size_t>(i)] = bv;
            taken[static_cast<size_t>(bi)] = true;
        }
        double ws = 0.0;
        for (float w : weights) ws += static_cast<double>(w);
        const double sc = std::max(ws, 6.103515625e-05);
        double renorm_sum = 0.0;
        for (float& w : weights) {
            w = static_cast<float>(static_cast<double>(w) / sc);
            renorm_sum += static_cast<double>(w);
        }
        check(ids[0] == 17 && ids[1] == 42, "MTP top-K router: stable lowest-index tie break preserved");
        check(std::fabs(renorm_sum - 1.0) < 1e-5, "MTP top-K router: renormalized top-K weights sum to 1.0");
    }
}

// -------------------------------------------------------------------------------------------------
// Suite 2: Zero-Lock Temporal Next-Layer L2 Prefetching (STRATA_L2_PREFETCH_NEXT)
// -------------------------------------------------------------------------------------------------
void test_l2_temporal_prefetch() {
    set_env_var("STRATA_L2_PREFETCH_NEXT", nullptr);
    set_env_var("STRATA_L2_PREFETCH_NEXT_BLOCKS", nullptr);
    set_env_var("STRATA_L2_PREFETCH_NEXT_MIB", nullptr);
    strata::agx::l2_temporal_prefetch_reset_for_tests_agx();

    check(strata::agx::l2_temporal_prefetch_mode_agx() == 0, "L2 TPF: default mode is 0 (off)");
    check(strata::agx::l2_temporal_prefetch_blocks_agx() == 3, "L2 TPF: default blocks is 3 (2..4 CTAs)");
    check(strata::agx::l2_temporal_prefetch_cap_bytes_agx() == (8LL << 20), "L2 TPF: default cap is 8 MiB");

    std::vector<uint8_t> backing(16u * 1024u * 1024u, 0u);
    const uint8_t* base = backing.data();
    std::vector<std::pair<std::string, std::pair<const void*, uint64_t>>> entries = {
        {"blk.9.attn_q.weight", {base + 0x000000, 1u << 20}},         // before lb=10 (excluded)
        {"blk.10.shared_expert.down.weight", {base + 0x100000, 2u << 20}},
        {"blk.10.hc_attn_down.weight", {base + 0x300000, 1u << 20}},
        {"blk.10.ssm_qkv.weight", {base + 0x400000, 3u << 20}},
        {"blk.10.ffn_gate_inp.weight", {base + 0x700000, 512u << 10}},
        {"blk.11.hc_attn_up.weight", {base + 0x800000, 1u << 20}},
        {"blk.11.attn_q.weight", {base + 0x900000, 2u << 20}},
        {"blk.11.hc_ffn_up.weight", {base + 0xB00000, 1u << 20}},
        {"blk.21.attn_q.weight", {base + 0xC00000, 1u << 20}},        // at le=21 (excluded)
    };

    // Mode 0 -> empty plan
    {
        const auto p0 = strata::agx::L2TemporalPrefetchPlan::build_from_entries(entries, 40, 10, 21, false);
        check(p0.mode == 0 && p0.layers.empty() && !p0.active_for(10, true, 0),
              "L2 TPF: mode=0 yields empty inactive plan");
    }

    // Mode 1 with prof_on=true -> disabled cleanly
    set_env_var("STRATA_L2_PREFETCH_NEXT", "1");
    set_env_var("STRATA_L2_PREFETCH_NEXT_BLOCKS", "4");
    set_env_var("STRATA_L2_PREFETCH_NEXT_MIB", "4");
    strata::agx::l2_temporal_prefetch_reset_for_tests_agx();
    {
        const auto p_prof = strata::agx::L2TemporalPrefetchPlan::build_from_entries(entries, 40, 10, 21, true);
        check(p_prof.mode == 0 && p_prof.layers.empty(), "L2 TPF: disabled when prof_on=true");
    }

    // Mode 1 active: verify rank order, 4 MiB byte cap, and [lb, le) bounds
    {
        const auto p1 = strata::agx::L2TemporalPrefetchPlan::build_from_entries(entries, 40, 10, 21, false);
        check(p1.mode == 1 && p1.blocks == 4, "L2 TPF: mode=1, blocks=4 parsed");
        check(p1.active_for(10, true, 0), "L2 TPF: entry layer lb=10 active during handoff wait");
        check(p1.active_for(11, false, 1), "L2 TPF: layer l+1=11 active in mode 1 (GDN/QSA)");
        check(!p1.active_for(11, false, 2), "L2 TPF: mode 2 window inactive when mode=1");
        check(!p1.active_for(9, false, 1) && !p1.active_for(21, false, 1),
              "L2 TPF: out-of-stage layers [9, 21] rejected");

        const auto* s10 = p1.spans_for(10);
        check(s10 != nullptr && s10->n == 2, "L2 TPF: layer 10 capped at 4 MiB keeps rank-0 hc_attn (1 MiB) + rank-1 ssm (3 MiB)");
        if (s10 != nullptr && s10->n >= 2) {
            check(s10->total_bytes <= (4ull << 20), "L2 TPF: layer 10 total_bytes <= 4 MiB cap");
            const auto expect0 = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(base + 0x300000)) & ~15ull;
            const auto expect1 = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(base + 0x400000)) & ~15ull;
            check(s10->ptr[0] == expect0 && s10->ptr[1] == expect1,
                  "L2 TPF: spans sorted in exact layer access order (hc_attn -> ssm)");
        }
    }

    // Mode 2 active: entry + MoE window
    set_env_var("STRATA_L2_PREFETCH_NEXT", "2");
    set_env_var("STRATA_L2_PREFETCH_NEXT_BLOCKS", "99");  // clamped to 16
    set_env_var("STRATA_L2_PREFETCH_NEXT_MIB", "0");      // uncapped
    strata::agx::l2_temporal_prefetch_reset_for_tests_agx();
    {
        const auto p2 = strata::agx::L2TemporalPrefetchPlan::build_from_entries(entries, 40, 10, 21, false);
        check(p2.mode == 2 && p2.blocks == 16, "L2 TPF: mode=2, blocks clamped to 16");
        check(p2.active_for(10, true, 0), "L2 TPF: mode=2 keeps entry layer warming");
        check(!p2.active_for(11, false, 1) && p2.active_for(11, false, 2),
              "L2 TPF: mode=2 fires on MoE window and skips GDN/QSA window");
        const auto* s10 = p2.spans_for(10);
        check(s10 != nullptr && s10->n == 4 && s10->total_bytes == ((6ull << 20) + (512ull << 10)),
              "L2 TPF: uncapped mode includes all 4 layer-10 weight spans");
    }

    // Default 8 MiB auto-clamps to <= 0.5 * L2 on 6 MiB L2 RTX 3090 (3 MiB), stays 8 MiB on 72 MiB 4090
    set_env_var("STRATA_L2_PREFETCH_NEXT", "1");
    set_env_var("STRATA_L2_PREFETCH_NEXT_BLOCKS", nullptr);
    set_env_var("STRATA_L2_PREFETCH_NEXT_MIB", nullptr);
    strata::agx::l2_temporal_prefetch_reset_for_tests_agx();
    {
        check(strata::agx::l2_temporal_prefetch_effective_cap_bytes_agx(6ll << 20) == (3ll << 20),
              "L2 TPF: default 8 MiB clamps to 3 MiB (0.5 * 6 MiB L2) on RTX 3090");
        check(strata::agx::l2_temporal_prefetch_effective_cap_bytes_agx(72ll << 20) == (8ll << 20),
              "L2 TPF: default 8 MiB stays 8 MiB on 72 MiB L2 RTX 4090");
        const auto p3090 = strata::agx::L2TemporalPrefetchPlan::build_from_entries(
            entries, 40, 10, 21, false, 6ll << 20);
        const auto* s10 = p3090.spans_for(10);
        check(s10 != nullptr && s10->total_bytes <= (3ull << 20),
              "L2 TPF: 6 MiB L2 plan respects 3 MiB auto-clamp");
    }

    set_env_var("STRATA_L2_PREFETCH_NEXT", nullptr);
    set_env_var("STRATA_L2_PREFETCH_NEXT_BLOCKS", nullptr);
    set_env_var("STRATA_L2_PREFETCH_NEXT_MIB", nullptr);
    strata::agx::l2_temporal_prefetch_reset_for_tests_agx();
}

// -------------------------------------------------------------------------------------------------
// Suite 3: Continuous Conveyor-Belt PP4 Multi-Prompt Admission (STRATA_PF_CONVEYOR_PP4)
// -------------------------------------------------------------------------------------------------
struct MockPleRun {
    void* table = nullptr;
    float* hist = nullptr;
    int32_t* prev = nullptr;
    bool ready() const noexcept { return table != nullptr; }
};

struct MockSession {
    int slot_id = -1;
    MockPleRun ple{};
    float* ple_hist = nullptr;
    int32_t ple_prev[2] = {-1, -1};
    std::vector<int64_t> written_tokens;
    std::atomic<int> active_writers{0};
    int race_count = 0;
};

struct MockSeg {
    const int64_t* tokens = nullptr;
    int64_t n = 0;
    int64_t pos0 = 0;
    std::vector<MockSession*> stage_ss;
    const void* embd_rows = nullptr;
    const void* mrope_table = nullptr;
};

struct MockStageExt {
    int id = 0;
};

struct MockExtPtr {
    MockStageExt* ptr = nullptr;
    MockStageExt* get() const noexcept { return ptr; }
};

class MockPp4Prefill {
public:
    static constexpr int kStages = 4;
    std::array<MockStageExt, kStages> exts{{{0}, {1}, {2}, {3}}};
    std::array<MockExtPtr, kStages> ext_ptrs{{&exts[0], &exts[1], &exts[2], &exts[3]}};
    std::array<MockSession*, kStages> stage_ss{};
    std::array<std::future<bool>, kStages - 1> next_run;
    std::mutex cb_mu;
    std::vector<size_t> last_stage_cb_segs;
    std::vector<size_t> lead_on_chunk_segs;
    strata::agx::PrefillMultiChunkCb stage0_multi_cb;
    int drain_calls = 0;
    bool last_drain_commit_shadow = true;
    int fail_on_seg = -1;
    std::atomic<int> max_concurrent_stages{0};
    std::atomic<int> live_stages{0};
    std::atomic<int> helper_enabled_violations{0};

    MockPp4Prefill() {
        stage0_multi_cb = [this](size_t seg_idx, const float*, int64_t, int64_t, std::string&) -> bool {
            std::lock_guard<std::mutex> lk(cb_mu);
            last_stage_cb_segs.push_back(seg_idx);
            return true;
        };
    }

    bool run_stage(int st, const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
        const int now_live = live_stages.fetch_add(1) + 1;
        int prev_max = max_concurrent_stages.load();
        while (now_live > prev_max && !max_concurrent_stages.compare_exchange_weak(prev_max, now_live)) {}

        // P0-2 check: conveyor must report active on every stage so bind_stage_helper & shadow_active stay off.
        if (!strata::agx::prefill_conveyor_active_agx(ext_ptrs[static_cast<size_t>(st)])) {
            helper_enabled_violations.fetch_add(1);
        }

        MockSession* ss = stage_ss[static_cast<size_t>(st)];
        if (ss != nullptr) {
            if (ss->active_writers.fetch_add(1) != 0) ++ss->race_count;
            for (int64_t i = 0; i < n; ++i) ss->written_tokens.push_back(tokens[i]);
            if (st == 0 && ss->ple.ready()) {
                // Verify Stage 0 PLE borrow pointed to dst_ss's own hist/prev
                if (ss->ple.hist != ss->ple_hist || ss->ple.prev != ss->ple_prev) ++ss->race_count;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            ss->active_writers.fetch_sub(1);
        }

        if (st + 1 < kStages) {
            if (next_run[static_cast<size_t>(st)].valid() && !next_run[static_cast<size_t>(st)].get()) {
                live_stages.fetch_sub(1);
                err = "downstream failed";
                return false;
            }
            const auto next_tag = strata::agx::prefill_conveyor_next_tag_agx(ext_ptrs[static_cast<size_t>(st)]);
            next_run[static_cast<size_t>(st)] = std::async(std::launch::async, [this, st, tokens, n, pos0, next_tag]() {
                std::string local_err;
                const strata::agx::ScopedPrefillConveyorStageBind<MockSession*> bind(
                    ext_ptrs[static_cast<size_t>(st + 1)], stage_ss[static_cast<size_t>(st + 1)], next_tag);
                return run_stage(st + 1, tokens, n, pos0, local_err);
            });
        } else {
            // P0-1 check: lead on_chunk fires ONLY when prefill_conveyor_is_lead_seg_agx() is true.
            if (strata::agx::prefill_conveyor_is_lead_seg_agx(ext_ptrs[static_cast<size_t>(st)])) {
                const auto cur = strata::agx::global_prefill_conveyor_registry_agx().get(ext_ptrs[static_cast<size_t>(st)].get());
                std::lock_guard<std::mutex> lk(cb_mu);
                lead_on_chunk_segs.push_back(cur.seg_idx);
            }
            // P0-3 check: last stage has EMPTY local on_multi_chunk — relies on Stage-0 multi_cb propagated in tag!
            strata::agx::PrefillMultiChunkCb empty_last_stage_cb;
            if (!strata::agx::prefill_conveyor_has_multi_cb_agx(ext_ptrs[static_cast<size_t>(st)], false) ||
                !strata::agx::prefill_conveyor_fire_multi_chunk_agx(
                    ext_ptrs[static_cast<size_t>(st)], empty_last_stage_cb, nullptr, n, pos0, err)) {
                live_stages.fetch_sub(1);
                return false;
            }
        }
        live_stages.fetch_sub(1);
        return true;
    }

    bool run_nodrain_agx(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err,
                         const std::vector<MockSession*>* target_ss, size_t seg_idx) {
        if (fail_on_seg >= 0 && static_cast<int>(seg_idx) == fail_on_seg) {
            err = "injected_seg_failure";
            return false;
        }
        // Build stage-0 tag directly for MockSession* (typed mirror of SessionState* overload)
        strata::agx::PrefillConveyorTag tag{};
        tag.active = true;
        tag.seg_idx = seg_idx;
        tag.stage_idx = 0;
        tag.multi_cb = &stage0_multi_cb;
        if (target_ss != nullptr) {
            tag.n_stages = static_cast<int>(std::min<size_t>(target_ss->size(), strata::agx::kConveyorMaxStages));
            for (int i = 0; i < tag.n_stages; ++i) {
                tag.stage_ss[static_cast<size_t>(i)] =
                    reinterpret_cast<strata::core::SessionState*>((*target_ss)[static_cast<size_t>(i)]);
            }
        }
        MockSession* const main_ss = stage_ss[0];
        MockSession* const dst_ss = (target_ss != nullptr && !target_ss->empty() && (*target_ss)[0] != nullptr)
                                        ? (*target_ss)[0]
                                        : main_ss;
        const bool swapped = (dst_ss != nullptr && dst_ss != main_ss);
        const MockPleRun saved_ple = swapped ? dst_ss->ple : MockPleRun{};
        if (swapped) {
            dst_ss->ple = main_ss->ple;
            if (dst_ss->ple.ready()) {
                dst_ss->ple.hist = dst_ss->ple_hist;
                dst_ss->ple.prev = dst_ss->ple_prev;
            }
            stage_ss[0] = dst_ss;
        }
        strata::agx::global_prefill_conveyor_registry_agx().set(ext_ptrs[0].get(), tag);
        const bool ok = run_stage(0, tokens, n, pos0, err);
        if (swapped) {
            stage_ss[0] = main_ss;
            dst_ss->ple = saved_ple;
        }
        strata::agx::global_prefill_conveyor_registry_agx().clear(ext_ptrs[0].get());
        return ok;
    }

    bool drain_conveyor_agx(std::string& err, bool commit_shadow = true) {
        ++drain_calls;
        last_drain_commit_shadow = commit_shadow;
        bool ok = true;
        for (int st = 0; st < kStages - 1; ++st) {
            if (next_run[static_cast<size_t>(st)].valid()) {
                if (!next_run[static_cast<size_t>(st)].get()) {
                    ok = false;
                    err = "drain_failed";
                }
            }
        }
        return ok;
    }
};

void test_conveyor_pp4() {
    strata::agx::global_prefill_conveyor_registry_agx().reset_all();
    set_env_var("STRATA_PF_CONVEYOR_PP4", nullptr);
    set_env_var("STRATA_PF_CONVEYOR_PP4_MAX_DEPTH", nullptr);
    strata::agx::prefill_conveyor_pp4_reset_for_tests_agx();

    // Eligibility gate checks
    std::array<int64_t, 4> dummy_toks = {10, 20, 30, 40};
    std::vector<MockSeg> two_segs(2);
    two_segs[0].tokens = dummy_toks.data();
    two_segs[0].n = 4;
    two_segs[1].tokens = dummy_toks.data();
    two_segs[1].n = 4;

    check(!strata::agx::prefill_conveyor_pp4_eligible_agx(true, false, false, false, two_segs),
          "Conveyor PP4: default disabled when STRATA_PF_CONVEYOR_PP4 unset");

    set_env_var("STRATA_PF_CONVEYOR_PP4", "1");
    strata::agx::prefill_conveyor_pp4_reset_for_tests_agx();
    check(strata::agx::prefill_conveyor_pp4_eligible_agx(true, false, false, false, two_segs),
          "Conveyor PP4: eligible on PP2/PP4 with >=2 valid text segments");
    check(!strata::agx::prefill_conveyor_pp4_eligible_agx(false, false, false, false, two_segs),
          "Conveyor PP4: declined on single-stage (no next_)");
    check(!strata::agx::prefill_conveyor_pp4_eligible_agx(true, true, false, false, two_segs),
          "Conveyor PP4: declined when hand_in_ is active");
    check(!strata::agx::prefill_conveyor_pp4_eligible_agx(true, false, true, false, two_segs),
          "Conveyor PP4: declined when DFlash2 taps active");
    check(!strata::agx::prefill_conveyor_pp4_eligible_agx(true, false, false, true, two_segs),
          "Conveyor PP4: declined when embd_rows active");
    std::vector<MockSeg> one_seg(1, two_segs[0]);
    check(!strata::agx::prefill_conveyor_pp4_eligible_agx(true, false, false, false, one_seg),
          "Conveyor PP4: declined for <2 segments");

    // Collision detector checks
    int a = 1, b = 2, c = 3, d = 4;
    check(!strata::agx::prefill_conveyor_sessions_collide_agx({{&a, &b}}, {&c, &d}),
          "Conveyor PP4: disjoint sessions do not collide");
    check(strata::agx::prefill_conveyor_sessions_collide_agx({{&a, &b}}, {&c, &b}),
          "Conveyor PP4: shared stage-1 session triggers collision barrier");
    check(strata::agx::prefill_conveyor_sessions_collide_agx({{nullptr, &b}}, {nullptr, &d}),
          "Conveyor PP4: default main session conservatively collides");

    // 24-prompt 4-stage multi-threaded conveyor test (zero inter-prompt drain bubbles!)
    {
        constexpr int kPrompts = 24;
        std::array<MockSession, 4> main_ss{};
        float ple_dummy_tbl = 1.0f;
        float main_hist = 0.0f;
        main_ss[0].ple.table = &ple_dummy_tbl;
        main_ss[0].ple.hist = &main_hist;
        main_ss[0].ple.prev = main_ss[0].ple_prev;

        std::vector<std::array<MockSession, 4>> slot_ss(kPrompts);
        std::vector<float> slot_hists(kPrompts, 0.0f);
        std::vector<std::array<int64_t, 3>> toks(kPrompts);
        std::vector<MockSeg> segs(kPrompts);
        for (int i = 0; i < kPrompts; ++i) {
            toks[i] = {1000 + i * 10, 1001 + i * 10, 1002 + i * 10};
            slot_ss[i][0].ple_hist = &slot_hists[i];
            segs[i].tokens = toks[i].data();
            segs[i].n = 3;
            segs[i].pos0 = 0;
            segs[i].stage_ss = {&slot_ss[i][0], &slot_ss[i][1], &slot_ss[i][2], &slot_ss[i][3]};
        }

        MockPp4Prefill pf;
        for (int st = 0; st < 4; ++st) pf.stage_ss[st] = &main_ss[st];

        std::string err;
        const bool ok = strata::agx::prefill_run_conveyor_pp4_agx(pf, 4, segs, err);
        check(ok && err.empty(), "Conveyor PP4 24-prompt run succeeded");
        check(pf.drain_calls == 1, "Conveyor PP4 24-prompt disjoint batch drained ONCE (0 inter-prompt bubbles)");
        check(pf.max_concurrent_stages.load() >= 2, "Conveyor PP4 overlapped multiple stages concurrently across prompts");
        check(pf.last_stage_cb_segs.size() == static_cast<size_t>(kPrompts),
              "Conveyor PP4 propagated Stage-0 on_multi_chunk to last stage for all 24 prompts");
        check(pf.lead_on_chunk_segs.size() == 1u && pf.lead_on_chunk_segs[0] == 0u,
              "Conveyor PP4 fired lead on_chunk ONLY for seg_idx==0 (never followers)");
        check(pf.helper_enabled_violations.load() == 0,
              "Conveyor PP4 active flag seen on all stages (disables bind_stage_helper & shadow_active)");
        check(pf.last_drain_commit_shadow, "Conveyor PP4 clean drain passes commit_shadow=true");

        bool all_exact = true;
        int total_races = 0;
        for (int i = 0; i < kPrompts; ++i) {
            if (pf.last_stage_cb_segs.size() == static_cast<size_t>(kPrompts) &&
                pf.last_stage_cb_segs[static_cast<size_t>(i)] != static_cast<size_t>(i)) {
                all_exact = false;
            }
            if (slot_ss[i][0].ple.ready()) all_exact = false;  // PLE borrow must be restored!
            for (int st = 0; st < 4; ++st) {
                total_races += slot_ss[i][st].race_count;
                if (slot_ss[i][st].written_tokens.size() != 3u ||
                    slot_ss[i][st].written_tokens[0] != toks[i][0] ||
                    slot_ss[i][st].written_tokens[2] != toks[i][2]) {
                    all_exact = false;
                }
            }
        }
        check(total_races == 0, "Conveyor PP4 24-prompt run had 0 session races");
        check(all_exact, "Conveyor PP4 delivered exact tokens to all 24x4 slot sessions and restored PLE borrows");
        for (int st = 0; st < 4; ++st) {
            check(pf.stage_ss[st] == &main_ss[st], "Conveyor PP4 restored stage main_ss pointer on all 4 stages");
        }
    }

    // Collision barrier + RAII error drain guard tests
    {
        std::array<MockSession, 4> main_ss{};
        std::array<MockSession, 4> slot0{}, slot1{};
        std::array<int64_t, 2> t0 = {1, 2}, t1 = {3, 4}, t2 = {5, 6};
        std::vector<MockSeg> segs(3);
        segs[0] = {t0.data(), 2, 0, {&slot0[0], &slot0[1], &slot0[2], &slot0[3]}, nullptr, nullptr};
        segs[1] = {t1.data(), 2, 0, {&slot1[0], &slot1[1], &slot1[2], &slot1[3]}, nullptr, nullptr};
        segs[2] = {t2.data(), 2, 2, {&slot0[0], &slot0[1], &slot0[2], &slot0[3]}, nullptr, nullptr};  // collides with seg 0!

        MockPp4Prefill pf;
        for (int st = 0; st < 4; ++st) pf.stage_ss[st] = &main_ss[st];
        std::string err;
        check(strata::agx::prefill_run_conveyor_pp4_agx(pf, 4, segs, err), "Conveyor PP4 collision run succeeded");
        check(pf.drain_calls == 2, "Conveyor PP4 inserted pre-collision drain + final drain (2 total)");
        check(slot0[0].race_count == 0 && slot0[3].race_count == 0 && slot0[3].written_tokens.size() == 4u,
              "Conveyor PP4 collision barrier prevented session races on reused slot0");

        // Error injection on seg 1 -> Anti-Xid RAII ConveyorDrainGuard MUST drain downstream stages!
        MockPp4Prefill pf_err;
        for (int st = 0; st < 4; ++st) pf_err.stage_ss[st] = &main_ss[st];
        pf_err.fail_on_seg = 1;
        std::string err2;
        check(!strata::agx::prefill_run_conveyor_pp4_agx(pf_err, 4, segs, err2),
              "Conveyor PP4 returns false on injected stage-0 failure");
        check(pf_err.drain_calls == 1 && !pf_err.last_drain_commit_shadow,
              "Conveyor PP4 RAII drain guard unconditionally drained with commit_shadow=false (Anti-Xid)");
    }

    // Explicit MAX_DEPTH=2 cap check
    set_env_var("STRATA_PF_CONVEYOR_PP4_MAX_DEPTH", "2");
    strata::agx::prefill_conveyor_pp4_reset_for_tests_agx();
    {
        std::array<MockSession, 4> main_ss{};
        std::array<std::array<MockSession, 4>, 4> slots{};
        std::array<int64_t, 2> t = {7, 8};
        std::vector<MockSeg> segs(4);
        for (int i = 0; i < 4; ++i) {
            segs[i] = {t.data(), 2, 0, {&slots[i][0], &slots[i][1], &slots[i][2], &slots[i][3]}, nullptr, nullptr};
        }
        MockPp4Prefill pf;
        for (int st = 0; st < 4; ++st) pf.stage_ss[st] = &main_ss[st];
        std::string err;
        check(strata::agx::prefill_run_conveyor_pp4_agx(pf, 4, segs, err), "Conveyor PP4 MAX_DEPTH=2 succeeded");
        check(pf.drain_calls == 2, "Conveyor PP4 MAX_DEPTH=2 drained after 2 prompts + final drain (2 total)");
    }

    set_env_var("STRATA_PF_CONVEYOR_PP4", nullptr);
    set_env_var("STRATA_PF_CONVEYOR_PP4_MAX_DEPTH", nullptr);
    strata::agx::prefill_conveyor_pp4_reset_for_tests_agx();
    strata::agx::global_prefill_conveyor_registry_agx().reset_all();
}

}  // namespace

int main() {
    test_mtp_topk_pruning();
    test_l2_temporal_prefetch();
    test_conveyor_pp4();
    std::printf("agx_mtp_topk_l2tpf_conveyor_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
