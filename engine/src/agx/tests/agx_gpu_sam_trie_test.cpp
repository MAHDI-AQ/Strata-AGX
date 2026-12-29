// src/agx/tests/agx_gpu_sam_trie_test.cpp - Offline CPU bit-exact simulation, multi-slot isolation,
// collision resilience, code/JSON repetition hit-rate, VRAM cap, and abort/reset verification
// for `STRATA_GPU_SAM_TRIE=1` (< 32 MiB GPU-Resident Lock-Free N-Gram Hash-Trie).
//
// Runs strictly on CPU (zero live GPU required) using the exact shared `__host__ __device__`
// hashing, 64-bit bucket packing, 24-bit ring I/O, 4-way set-associative replacement, cursor hint,
// and longest-match-first (8 -> 6 -> 4 -> 3) logic compiled into `gpu_sam_trie_agx.cu`.

#include "strata/agx/env.hpp"
#include "strata/agx/gpu_sam_trie.hpp"
#include "strata/agx/piped_spec_cascade.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));    \
            ++g_failures;                                                             \
        }                                                                             \
    } while (0)

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, val, 1);
    }
#endif
}

// =================================================================================================
// Suite 1: Opt-in Default=0 Behavior, Exact < 28 MiB / <= 32 MiB VRAM Budget & Piped-Spec Hook
// =================================================================================================
void test_opt_in_default_off_and_vram_budget() {
    using namespace strata::agx;
    namespace ps = strata::program::piped_spec;

    set_env_var("STRATA_GPU_SAM_TRIE", nullptr);
    reset_env_for_tests();
    CHECK(!gpu_sam_trie_enabled_agx(), "STRATA_GPU_SAM_TRIE must default to OFF (0)");
    CHECK(!env().gpu_sam_trie, "env().gpu_sam_trie must default to false");
    CHECK(!ps::should_skip_group_blk40_gpu_sam(gpu_sam_trie_enabled_agx(), true, false),
          "blk.40 GPU SAM skip hook must stay disabled when STRATA_GPU_SAM_TRIE=0");

    set_env_var("STRATA_GPU_SAM_TRIE", "1");
    reset_env_for_tests();
    CHECK(gpu_sam_trie_enabled_agx(), "STRATA_GPU_SAM_TRIE=1 must enable opt-in path");
    CHECK(ps::should_skip_group_blk40_gpu_sam(gpu_sam_trie_enabled_agx(), true, false),
          "blk.40 GPU SAM skip hook must fire when enabled + all_matched + !has_rd_ended");
    CHECK(!ps::should_skip_group_blk40_gpu_sam(gpu_sam_trie_enabled_agx(), false, false),
          "blk.40 GPU SAM skip hook must not fire when group_all_matched == false");
    CHECK(!ps::should_skip_group_blk40_gpu_sam(gpu_sam_trie_enabled_agx(), true, true),
          "blk.40 GPU SAM skip hook must not fire when slot read ended");

    set_env_var("STRATA_GPU_SAM_TRIE", "0");
    reset_env_for_tests();
    CHECK(!gpu_sam_trie_enabled_agx(), "STRATA_GPU_SAM_TRIE=0 must cleanly disable path");
    set_env_var("STRATA_GPU_SAM_TRIE", nullptr);
    reset_env_for_tests();

    const uint64_t total_vram = GpuSamTrieHostRef::vram_bytes();
    CHECK(kGpuSamMaxSlots == 24u, "Max concurrent slots == 24");
    CHECK(kGpuSamRingCap == 262144u, "Per-slot rolling ring == 262,144 tokens (262K)");
    CHECK(kGpuSamTableEntries == (1u << 20), "Open-addressed 64-bit hash-trie == 2^20 entries");
    CHECK(kGpuSamRingTotalBytes == 18874368ull, "24 x 262K x 3B ring == exactly 18.00 MiB");
    CHECK(kGpuSamTableBytes == 8388608ull, "2^20 x 8B table == exactly 8.00 MiB");
    CHECK(total_vram == 27266112ull, "Exact total VRAM == 27,266,112 B (26.0030 MiB)");
    CHECK(total_vram < kGpuSamTargetVramBytes, "Total VRAM strictly < 28 MiB");
    CHECK(total_vram <= kGpuSamMaxVramBytes, "Total VRAM strictly <= 32 MiB");

    std::printf("[PASS] Suite 1: opt-in default=0, blk.40 skip hook, VRAM=%.4f MiB (%llu B < 28 MiB <= 32 MiB)\n",
                static_cast<double>(total_vram) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(total_vram));
}

// =================================================================================================
// Suite 2: Bit-Exact 64-bit Packing, 24-bit Token Ring Wrap (>262K), & Adversarial Collision Audit
// =================================================================================================
void test_bit_exact_hash_pack_ring_wrap_and_collisions() {
    using namespace strata::agx;
    using namespace strata::agx::gpu_sam;

    // 2a. Exact 64-bit entry pack/unpack boundary round-trip
    const uint32_t test_tags[] = {0u, 1u, 0x12345678u, 0xDEADBEEFu, 0xFFFFFFFFu};
    const uint32_t test_pos[]  = {0u, 1u, 262143u, 262144u, 0xFFFFEFu, 0xFFFFFFu};
    for (uint32_t tag : test_tags) {
        for (uint32_t s = 0; s < kGpuSamMaxSlots; s += 5) {
            for (uint32_t o = 0; o < static_cast<uint32_t>(kGpuSamNumOrders); ++o) {
                for (uint32_t p : test_pos) {
                    const uint64_t e = pack_entry64(tag, s, o, p);
                    CHECK(e != 0ull, "Valid packed 64-bit entry must never equal 0ULL EMPTY sentinel");
                    CHECK(entry_tag32(e) == tag, "tag32 round-trip exact");
                    CHECK(entry_slot_id(e) == s, "slot_id round-trip exact");
                    CHECK(entry_order_idx(e) == o, "order_idx round-trip exact");
                    CHECK(entry_pos24(e) == p, "pos24 round-trip exact");
                    CHECK(entry_key_bits(e) == pack_entry64(tag, s, o, 0u), "key mask matches independent of pos24");
                }
            }
        }
    }

    // 2b. 24-bit token packing covers full Qwen4 vocab (248,320) up to 16.7M + invalid sentinels
    std::vector<uint8_t> mini_ring(kGpuSamRingBytesPerSlot, 0u);
    const int32_t tok_cases[] = {0, 1, 42, 151643, 248319, 1000000, 16777214};
    for (uint32_t i = 0; i < sizeof(tok_cases) / sizeof(tok_cases[0]); ++i) {
        store_tok24(mini_ring.data(), i, tok_cases[i]);
        CHECK(load_tok24(mini_ring.data(), i) == tok_cases[i], "24-bit token round-trip exact");
    }
    const int32_t bad_cases[] = {-1, -999, 0xFFFFFF, 0x2000000};
    for (uint32_t i = 0; i < sizeof(bad_cases) / sizeof(bad_cases[0]); ++i) {
        store_tok24(mini_ring.data(), 100u + i, bad_cases[i]);
        CHECK(load_tok24(mini_ring.data(), 100u + i) == -1, "Out-of-range/negative token decodes cleanly to -1");
    }

    // 2c. Full 262,144-token ring wrap-around: stale overwritten tokens [0..7855] must NEVER match!
    GpuSamTrieHostRef sim;
    std::vector<int32_t> long_stream(270000);
    // Unique signature at [10..25] that will be evicted after total_len reaches 270,000 (ring_min = 7,856)
    for (int i = 0; i < 270000; ++i) long_stream[static_cast<size_t>(i)] = 1000 + (i % 199999);
    const std::array<int32_t, 12> old_sig = {220001, 220002, 220003, 220004, 220005, 220006,
                                             220007, 220008, 220009, 220010, 220011, 220012};
    for (size_t i = 0; i < old_sig.size(); ++i) long_stream[10 + i] = old_sig[i];
    // Recent signature straddling the 262,144 wrap seam at [262140..262155] (MUST match!)
    const std::array<int32_t, 14> seam_sig = {230001, 230002, 230003, 230004, 230005, 230006, 230007,
                                              230008, 230009, 230010, 230011, 230012, 230013, 230014};
    for (size_t i = 0; i < seam_sig.size(); ++i) long_stream[262140 + i] = seam_sig[i];

    // Feed in 2 chunks so old_sig WAS genuinely indexed into `table_` before being overwritten in `ring_`!
    sim.ingest_prompt(0u, long_stream.data(), 100000u);
    sim.ingest_prompt(0u, long_stream.data() + 100000, 170000u);
    CHECK(sim.meta(0u).total_len == 270000u, "total_len tracks 270,000 across 262K ring wrap");

    // Append first 8 tokens of `old_sig`: its stale bucket exists in table_ at pos=17 < ring_min=7856!
    // Must be cleanly REJECTED (zero stale wrapped match!).
    {
        int32_t n_acc = 8;
        GpuSamIngestBatch ib{};
        ib.n_slots = 1;
        ib.slot_ids[0] = 0u;
        ib.verdict_toks[0] = old_sig.data();
        ib.n_acc_dev[0] = &n_acc;
        ib.max_n_acc[0] = 8;
        sim.ingest_accepted(ib);

        GpuSamLookupBatch lb{};
        lb.n_slots = 1;
        lb.slot_ids[0] = 0u;
        lb.k_draft[0] = 5;
        sim.lookup_drafts(lb);
        CHECK(sim.result(0u).n_drafts == 0 && sim.result(0u).matched_flag == 0u,
              "Overwritten pre-wrap ring positions must NEVER produce stale matches");
    }

    // Now append first 8 tokens of `seam_sig` (which straddles ring indices 262140..262143 -> 0..3!):
    // Must match with exact lcs >= 8 and emit seam_sig[8..12]!
    {
        int32_t n_acc = 8;
        GpuSamIngestBatch ib{};
        ib.n_slots = 1;
        ib.slot_ids[0] = 0u;
        ib.verdict_toks[0] = seam_sig.data();
        ib.n_acc_dev[0] = &n_acc;
        ib.max_n_acc[0] = 8;
        sim.ingest_accepted(ib);

        GpuSamLookupBatch lb{};
        lb.n_slots = 1;
        lb.slot_ids[0] = 0u;
        lb.k_draft[0] = 5;
        sim.lookup_drafts(lb);
        const auto& r = sim.result(0u);
        CHECK(r.matched_flag == 1u && r.lcs_len == 8 && r.n_drafts == 5,
              "Match straddling 262,144 ring wrap seam must hit cleanly");
        for (int k = 0; k < 5; ++k) {
            CHECK(r.draft_toks[k] == seam_sig[static_cast<size_t>(8 + k)],
                  "Wrap-seam continuation draft token must be bit-exact");
        }
    }

    // 2d. Adversarial hash-collision injection: fill ALL 4 ways of a query's set with fake entries
    // carrying the exact matching (tag32, slot_id, order_idx) pointing to non-matching ring positions!
    {
        GpuSamTrieHostRef col_sim;
        std::vector<int32_t> base(64);
        for (int i = 0; i < 64; ++i) base[static_cast<size_t>(i)] = 5000 + i;
        col_sim.ingest_prompt(2u, base.data(), 64u);

        // Compute exact 8-gram hash for tail ending at pos=63, then poison ALL 4 ways with bogus pos24={15,25,35,45}!
        uint32_t set_idx = 0u, tag32 = 0u, wh = 0u;
        const uint8_t* slot_ring = col_sim.ring().data() + 2u * kGpuSamRingBytesPerSlot;
        CHECK(hash_ngram_ring(slot_ring, 63u, 8, 2u, col_sim.meta(2u).epoch, 0u, set_idx, tag32, wh),
              "hash_ngram_ring succeeds on valid tail");
        auto& tbl = col_sim.table_mut_for_tests();
        for (uint32_t w = 0; w < kGpuSamNumWays; ++w) {
            tbl[(static_cast<size_t>(set_idx) << 2) + w] = pack_entry64(tag32, 2u, 0u, 15u + w * 10u);
        }
        GpuSamLookupBatch lb{};
        lb.n_slots = 1;
        lb.slot_ids[0] = 2u;
        lb.k_draft[0] = 5;
        col_sim.lookup_drafts(lb);
        CHECK(col_sim.result(2u).n_drafts == 0 && col_sim.result(2u).lcs_len == 0 &&
                  col_sim.result(2u).matched_flag == 0u,
              "Exact token verification must reject 100% of adversarial tag32 hash collisions");
    }

    std::printf("[PASS] Suite 2: 64-bit pack/unpack, 24-bit ring wrap (>262K), and 0-FP collision defense\n");
}

// =================================================================================================
// Suite 3: Longest-Match-First (8 -> 6 -> 4 -> 3), Direct Verify Buffer Write & Full-Group Skip
// =================================================================================================
void test_longest_match_first_and_verify_buffer_write() {
    using namespace strata::agx;

    GpuSamTrieHostRef sim;
    // Build slot 1 history with 4 nested suffix occurrences ending with the same 3-gram [1006, 1007, 1008]:
    //   - 3-gram match -> continuation [301, 302, 303, 304, 305]
    //   - 4-gram match -> continuation [401, 402, 403, 404, 405]
    //   - 6-gram match -> continuation [601, 602, 603, 604, 605]
    //   - 8-gram match (10-token exact LCS!) -> continuation [801, 802, 803, 804, 805]
    // Place longest match OLDEST and shorter matches MORE RECENTLY so every probe proves BOTH:
    //   (a) longest-match-first (8 -> 6 -> 4 -> 3) strictly overrides more recent shorter matches, and
    //   (b) equal-LCS matches tie-break by recency!
    std::vector<int32_t> h;
    auto push = [&](std::initializer_list<int32_t> xs) { h.insert(h.end(), xs.begin(), xs.end()); };
    // 10-gram (oldest, contains 8-gram!) -> continuation [801..805]
    push({1000, 1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 801, 802, 803, 804, 805, 9994});
    // 6-gram (more recent than 10-gram!) -> continuation [601..605]
    push({9021, 9022, 1003, 1004, 1005, 1006, 1007, 1008, 601, 602, 603, 604, 605, 9993});
    // 4-gram (more recent than 6-gram!) -> continuation [401..405]
    push({9011, 9012, 9013, 9014, 1005, 1006, 1007, 1008, 401, 402, 403, 404, 405, 9992});
    // 3-gram (most recent!) -> continuation [391..395]
    push({9031, 9032, 9033, 9034, 9035, 1006, 1007, 1008, 391, 392, 393, 394, 395, 9995});

    sim.ingest_prompt(1u, h.data(), static_cast<uint32_t>(h.size()));

    // Query with 10-token match -> MUST pick 10-token match (801..805), NOT newer 3-gram (391..395)!
    auto run_probe = [&](const std::vector<int32_t>& query_suffix, int expected_lcs, int expected_d0,
                         uint32_t expected_conf) {
        // Fresh copy of slot 1 history on slot 3 to avoid cursor carryover between sub-cases
        sim.reset_slot(3u);
        sim.ingest_prompt(3u, h.data(), static_cast<uint32_t>(h.size()));
        int32_t n_acc = static_cast<int32_t>(query_suffix.size());
        GpuSamIngestBatch ib{};
        ib.n_slots = 1;
        ib.slot_ids[0] = 3u;
        ib.verdict_toks[0] = query_suffix.data();
        ib.n_acc_dev[0] = &n_acc;
        ib.max_n_acc[0] = 16;
        sim.ingest_accepted(ib);

        int32_t verify_buf[8] = {query_suffix.back(), 7770, 7771, 7772, 7773, 7774, 7775, 7776};
        uint32_t matched_out[1] = {99u};
        int32_t ndrafts_out[1] = {-1};
        uint32_t grp_all = 99u;

        GpuSamLookupBatch lb{};
        lb.n_slots = 1;
        lb.slot_ids[0] = 3u;
        lb.k_draft[0] = 5;
        lb.verify_tok_dst[0] = verify_buf;
        lb.verify_matched_dst = matched_out;
        lb.verify_ndrafts_dst = ndrafts_out;
        lb.group_all_matched_dst = &grp_all;
        lb.draft_dst_offset = 1u;
        lb.only_write_on_confident = 1u;
        sim.lookup_drafts(lb);

        const auto& r = sim.result(3u);
        CHECK(r.lcs_len == expected_lcs, "Exact LCS length matches longest-match-first order");
        CHECK(r.n_drafts == 5 && ndrafts_out[0] == 5, "Emits 5 drafts");
        CHECK(r.draft_toks[0] == expected_d0, "Continuation token 0 matches expected order");
        CHECK(r.matched_flag == expected_conf && matched_out[0] == expected_conf && grp_all == expected_conf,
              "matched_flag and group_all_matched agree with confidence gate");
        CHECK(verify_buf[0] == query_suffix.back(), "Verify buffer base token [0] preserved untouched");
        if (expected_conf == 1u) {
            for (int k = 0; k < 5; ++k) {
                CHECK(verify_buf[1 + k] == expected_d0 + k,
                      "Confident hit writes lookahead drafts straight into verify_tok_dst[1..k]");
            }
        } else {
            for (int k = 0; k < 5; ++k) {
                CHECK(verify_buf[1 + k] == 7770 + k,
                      "Non-confident hit preserves fallback MTP drafts in verify_tok_dst[1..k]");
            }
        }
    };

    run_probe({8888, 1000, 1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008}, 10, 801, 1u);
    run_probe({8888, 8889, 1003, 1004, 1005, 1006, 1007, 1008}, 6, 601, 1u);
    run_probe({8888, 8889, 8890, 8891, 1005, 1006, 1007, 1008}, 4, 401, 0u);
    run_probe({8888, 8889, 8890, 8891, 8892, 1006, 1007, 1008}, 3, 391, 0u);

    // Multi-slot group blk.40 skip aggregation: 4 slots confident -> group_all == 1; 1 miss -> group_all == 0!
    {
        for (uint32_t s = 4; s < 8; ++s) {
            sim.reset_slot(s);
            sim.ingest_prompt(s, h.data(), static_cast<uint32_t>(h.size()));
            std::vector<int32_t> q = {8888, 1000, 1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008};
            sim.ingest_prompt(s, q.data(), static_cast<uint32_t>(q.size()));
        }
        uint32_t grp_all = 0u;
        GpuSamLookupBatch lb{};
        lb.n_slots = 4;
        lb.group_all_matched_dst = &grp_all;
        for (int i = 0; i < 4; ++i) {
            lb.slot_ids[i] = static_cast<uint8_t>(4 + i);
            lb.k_draft[i] = 5;
        }
        sim.lookup_drafts(lb);
        CHECK(grp_all == 1u && sim.group_flag().all_matched == 1u && sim.group_flag().matched_count == 4u,
              "4/4 confident group sets group_all_matched == 1 (blk.40 skip eligible)");

        // Make slot 6 diverge to unseen tokens -> group_all MUST drop to 0!
        std::vector<int32_t> novel = {77001, 77002, 77003, 77004, 77005, 77006, 77007, 77008};
        sim.ingest_prompt(6u, novel.data(), static_cast<uint32_t>(novel.size()));
        sim.lookup_drafts(lb);
        CHECK(grp_all == 0u && sim.group_flag().all_matched == 0u && sim.group_flag().matched_count == 3u,
              "3/4 confident group sets group_all_matched == 0 (safe blk.40 fallback)");
    }

    std::printf("[PASS] Suite 3: longest-match-first (8->6->4->3), verify-buffer direct write & group skip\n");
}

// =================================================================================================
// Suite 4: 24 Concurrent Slots Zero Cross-Slot Contamination Under Heavy Shared-Table Pressure
// =================================================================================================
void test_24_concurrent_slots_zero_contamination() {
    using namespace strata::agx;

    GpuSamTrieHostRef sim;
    std::mt19937 rng(20261225u);

    // Every slot s in [0..23] uses a strictly disjoint vocab band [s*10000 + 100 .. s*10000 + 9000],
    // EXCEPT for deliberate identical shared-trigger suffixes [990001..990008] ingested ONLY in even slots
    // and queried in odd slots to verify zero cross-slot leakage!
    std::array<std::vector<int32_t>, kGpuSamMaxSlots> prompts;
    const std::array<int32_t, 8> shared_trigger = {240001, 240002, 240003, 240004,
                                                   240005, 240006, 240007, 240008};

    for (uint32_t s = 0; s < kGpuSamMaxSlots; ++s) {
        const int32_t base = static_cast<int32_t>(s) * 10000 + 100;
        auto& p = prompts[s];
        p.reserve(2400);
        // Generate 30 distinct 64-token blocks per slot in slot s's private band
        for (int b = 0; b < 30; ++b) {
            for (int k = 0; k < 64; ++k) {
                p.push_back(base + ((b * 131 + k * 7) % 8000));
            }
        }
        if ((s & 1u) == 0u) {
            // Even slots have shared_trigger -> even-slot continuation
            for (int32_t t : shared_trigger) p.push_back(t);
            for (int k = 0; k < 8; ++k) p.push_back(base + 8500 + k);
        }
        sim.ingest_prompt(s, p.data(), static_cast<uint32_t>(p.size()));
    }

    // Odd slots now ingest `shared_trigger` (never seen in odd slots before!): MUST NOT match even slots!
    {
        int32_t n_acc = 8;
        GpuSamIngestBatch ib{};
        GpuSamLookupBatch lb{};
        for (uint32_t s = 1; s < kGpuSamMaxSlots; s += 2) {
            const int bi = ib.n_slots++;
            ib.slot_ids[bi] = static_cast<uint8_t>(s);
            ib.verdict_toks[bi] = shared_trigger.data();
            ib.n_acc_dev[bi] = &n_acc;
            ib.max_n_acc[bi] = 8;

            lb.slot_ids[bi] = static_cast<uint8_t>(s);
            lb.k_draft[bi] = 5;
        }
        lb.n_slots = ib.n_slots;
        sim.ingest_accepted(ib);
        sim.lookup_drafts(lb);

        for (uint32_t s = 1; s < kGpuSamMaxSlots; s += 2) {
            CHECK(sim.result(s).n_drafts == 0 && sim.result(s).matched_flag == 0u,
                  "Odd slot must NEVER match even slot's identical 8-gram (zero cross-slot contamination)");
        }
    }

    // Now run 120 interleaved multi-slot steps across ALL 24 concurrent slots, checking every single
    // emitted draft token belongs STRICTLY to slot s's private band [s*10000+100 .. s*10000+9000]!
    int total_drafts_checked = 0;
    int contamination_hits = 0;
    for (int step = 0; step < 120; ++step) {
        std::array<std::array<int32_t, 6>, kGpuSamMaxSlots> step_toks{};
        std::array<int32_t, kGpuSamMaxSlots> step_n{};
        GpuSamIngestBatch ib{};
        GpuSamLookupBatch lb{};
        ib.n_slots = static_cast<int32_t>(kGpuSamMaxSlots);
        lb.n_slots = static_cast<int32_t>(kGpuSamMaxSlots);

        for (uint32_t s = 0; s < kGpuSamMaxSlots; ++s) {
            const int block_idx = (step / 6 + static_cast<int>(s)) % 30;
            const int off = block_idx * 64 + ((step % 6) * 4);
            const int32_t n = 4;
            step_n[s] = n;
            for (int k = 0; k < n; ++k) {
                step_toks[s][static_cast<size_t>(k)] = prompts[s][static_cast<size_t>(off + k)];
            }
            ib.slot_ids[s] = static_cast<uint8_t>(s);
            ib.verdict_toks[s] = step_toks[s].data();
            ib.n_acc_dev[s] = &step_n[s];
            ib.max_n_acc[s] = 6;

            lb.slot_ids[s] = static_cast<uint8_t>(s);
            lb.k_draft[s] = 5;
        }
        sim.ingest_accepted(ib);
        sim.lookup_drafts(lb);

        for (uint32_t s = 0; s < kGpuSamMaxSlots; ++s) {
            const int32_t lo = static_cast<int32_t>(s) * 10000 + 100;
            const int32_t hi = lo + 9000;
            const auto& r = sim.result(s);
            for (int k = 0; k < r.n_drafts; ++k) {
                ++total_drafts_checked;
                if (r.draft_toks[k] < lo || r.draft_toks[k] > hi) {
                    ++contamination_hits;
                }
            }
        }
    }
    CHECK(total_drafts_checked > 5000, "Substantial multi-slot draft volume checked");
    CHECK(contamination_hits == 0, "ZERO cross-slot contamination across all 24 concurrent slots");

    std::printf("[PASS] Suite 4: 24 concurrent slots zero contamination (%d drafts verified, 0 leaks)\n",
                total_drafts_checked);
}

// =================================================================================================
// Suite 5: 24-Slot Code/JSON Repetition Corpus Proving >= 75% Longest-Match Hit Rate
// =================================================================================================
void test_24_slot_code_json_repetition_hit_rate() {
    using namespace strata::agx;

    GpuSamTrieHostRef sim;
    std::mt19937 rng(424242u);

    // Build realistic per-slot tokenized Code (C++/CUDA/Python edits) & JSON (API/tool-call payload
    // copying & schema transforms) corpora across all 24 concurrent slots simultaneously.
    // Vocabulary layout mimics BPE subwords:
    //   - Common syntax/JSON punctuation tokens [10..99] shared across files (indents, braces, quotes, colons)
    //   - Per-slot identifier & string tokens [1000 + s*6000 .. 1000 + s*6000 + 5999]
    struct SlotWorkload {
        std::vector<int32_t> prompt;
        std::vector<int32_t> reply;
    };
    std::array<SlotWorkload, kGpuSamMaxSlots> workloads;

    for (uint32_t s = 0; s < kGpuSamMaxSlots; ++s) {
        const int32_t id_base = 1000 + static_cast<int32_t>(s) * 6000;
        const bool is_json = ((s & 1u) != 0u);
        auto& wl = workloads[s];
        wl.prompt.reserve(3600);
        wl.reply.reserve(512);

        // Prompt: 32 structured code functions or JSON records (132 tokens each = 4,224 tokens/slot;
        // total across 24 slots = 101,376 prompt tokens x 4 orders = ~405,500 active N-gram insertions
        // into the shared 1,048,576-bucket table!).
        std::vector<std::vector<int32_t>> blocks;
        blocks.reserve(32);
        for (int b = 0; b < 32; ++b) {
            std::vector<int32_t> blk;
            blk.reserve(132);
            if (!is_json) {
                // C++/CUDA function / struct signature + 10-line body with common syntax + unique identifiers
                const int32_t fn_id = id_base + b * 60;
                blk.insert(blk.end(), {11, 12, fn_id, 13, 14, fn_id + 1, 15, 16, fn_id + 2, 17, 18, 19});
                for (int line = 0; line < 10; ++line) {
                    const int32_t v = fn_id + 4 + line * 5;
                    blk.insert(blk.end(), {20, 21, v, 22, v + 1, 23, v + 2, 24, v + 3, 25, 26, 19});
                }
            } else {
                // JSON record with schema keys, nested objects, 10 fields, and quoted string values
                const int32_t rec_id = id_base + b * 60;
                blk.insert(blk.end(), {30, 31, 32, 33, rec_id, 34, 35, 36, 33, rec_id + 1, 34, 37});
                for (int field = 0; field < 10; ++field) {
                    const int32_t fv = rec_id + 4 + field * 5;
                    blk.insert(blk.end(), {38, 39 + field, 33, fv, 34, 45, 46, fv + 1, 34, 47, fv + 2, 37});
                }
            }
            wl.prompt.insert(wl.prompt.end(), blk.begin(), blk.end());
            blocks.push_back(std::move(blk));
        }

        // Reply: realistic edit/copy trace (5 copied functions/records = 660 tokens/slot, ~15.8K total)
        // with a 2-token novel edit injected inside each copied block.
        for (int c = 0; c < 5; ++c) {
            const int src_b = (c * 7 + static_cast<int>(s)) % 32;
            const auto& blk = blocks[static_cast<size_t>(src_b)];
            for (size_t i = 0; i < blk.size(); ++i) {
                if (i == 66 || i == 67) {
                    wl.reply.push_back(id_base + 5000 + c * 10 + static_cast<int32_t>(i - 66));
                } else {
                    wl.reply.push_back(blk[i]);
                }
            }
        }

        sim.ingest_prompt(s, wl.prompt.data(), static_cast<uint32_t>(wl.prompt.size()));
    }

    // Run lock-step speculative decode verification + GPU SAM ingest/lookup across ALL 24 slots!
    std::array<size_t, kGpuSamMaxSlots> cursor{};
    std::array<std::array<int32_t, 8>, kGpuSamMaxSlots> verify_buf{};

    // Seed each slot with its first 8 reply tokens (like initial prefill + first decode steps)
    for (uint32_t s = 0; s < kGpuSamMaxSlots; ++s) {
        sim.ingest_prompt(s, workloads[s].reply.data(), 8u);
        cursor[s] = 8u;
    }

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t total_lookups = 0;
    uint64_t total_hits = 0;
    uint64_t total_confident_hits = 0;
    uint64_t total_drafts_proposed = 0;
    uint64_t total_drafts_accepted = 0;
    uint64_t total_groups_checked = 0;
    uint64_t total_groups_blk40_skipped = 0;

    bool any_active = true;
    while (any_active) {
        any_active = false;
        GpuSamLookupBatch lb{};
        std::array<uint32_t, kGpuSamMaxSlots> matched_arr{};
        std::array<int32_t, kGpuSamMaxSlots> ndrafts_arr{};

        for (uint32_t s = 0; s < kGpuSamMaxSlots; ++s) {
            if (cursor[s] >= workloads[s].reply.size()) continue;
            any_active = true;
            const int bi = lb.n_slots++;
            lb.slot_ids[bi] = static_cast<uint8_t>(s);
            lb.k_draft[bi] = 5;
            verify_buf[s][0] = workloads[s].reply[cursor[s] - 1];
            for (int k = 1; k < 8; ++k) verify_buf[s][static_cast<size_t>(k)] = -999;
            lb.verify_tok_dst[bi] = verify_buf[s].data();
        }
        if (!any_active) break;

        lb.verify_matched_dst = matched_arr.data();
        lb.verify_ndrafts_dst = ndrafts_arr.data();
        lb.draft_dst_offset = 1u;
        lb.only_write_on_confident = 0u;  // Write all lookup drafts into verify buffer for acceptance audit
        sim.lookup_drafts(lb);

        // Check 4 groups of 6 slots for full-group blk.40 MTP skip eligibility!
        for (int g = 0; g < 4; ++g) {
            int g_act = 0, g_conf = 0;
            for (int t = 0; t < 6; ++t) {
                const uint32_t s = static_cast<uint32_t>(g * 6 + t);
                if (cursor[s] < workloads[s].reply.size()) {
                    ++g_act;
                    if (sim.result(s).matched_flag == 1u) ++g_conf;
                }
            }
            if (g_act > 0) {
                ++total_groups_checked;
                if (g_conf == g_act) ++total_groups_blk40_skipped;
            }
        }

        // Simulate speculative verification on each active slot -> produce GPU verdict [0..n_acc-1] ->
        // call `ingest_accepted` directly with zero CPU sync!
        GpuSamIngestBatch ib{};
        std::array<std::array<int32_t, 8>, kGpuSamMaxSlots> accepted_buf{};
        std::array<int32_t, kGpuSamMaxSlots> accepted_n{};

        for (int bi = 0; bi < lb.n_slots; ++bi) {
            const uint32_t s = lb.slot_ids[bi];
            const auto& r = sim.result(s);
            ++total_lookups;
            if (r.n_drafts > 0) ++total_hits;
            if (r.matched_flag == 1u) ++total_confident_hits;

            const auto& rep = workloads[s].reply;
            int acc = 0;
            // Verify each proposed draft token against ground-truth reply
            const int n_prop = std::min<int>(r.n_drafts, static_cast<int>(rep.size() - cursor[s]));
            total_drafts_proposed += static_cast<uint64_t>(n_prop);
            for (int k = 0; k < n_prop; ++k) {
                const int32_t gt = rep[cursor[s] + static_cast<size_t>(k)];
                const int32_t drafted = verify_buf[s][static_cast<size_t>(1 + k)];
                if (drafted == gt) {
                    accepted_buf[s][static_cast<size_t>(acc++)] = gt;
                    ++total_drafts_accepted;
                } else {
                    // Rejection emits exact ground-truth bonus token and ends this verify step
                    accepted_buf[s][static_cast<size_t>(acc++)] = gt;
                    break;
                }
            }
            if (acc == n_prop && cursor[s] + static_cast<size_t>(acc) < rep.size()) {
                // All drafts accepted -> verifier also emits 1 bonus token!
                accepted_buf[s][static_cast<size_t>(acc)] = rep[cursor[s] + static_cast<size_t>(acc)];
                ++acc;
            }
            if (acc == 0 && cursor[s] < rep.size()) {
                accepted_buf[s][0] = rep[cursor[s]];
                acc = 1;
            }
            cursor[s] += static_cast<size_t>(acc);
            accepted_n[s] = acc;

            const int ii = ib.n_slots++;
            ib.slot_ids[ii] = static_cast<uint8_t>(s);
            ib.verdict_toks[ii] = accepted_buf[s].data();
            ib.n_acc_dev[ii] = &accepted_n[s];
            ib.max_n_acc[ii] = 8;
        }
        sim.ingest_accepted(ib);
    }
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    const double hit_rate = 100.0 * static_cast<double>(total_hits) / static_cast<double>(total_lookups);
    const double conf_rate = 100.0 * static_cast<double>(total_confident_hits) / static_cast<double>(total_lookups);
    const double draft_acc_rate =
        100.0 * static_cast<double>(total_drafts_accepted) / std::max<double>(1.0, static_cast<double>(total_drafts_proposed));
    const double grp_skip_rate =
        100.0 * static_cast<double>(total_groups_blk40_skipped) / std::max<double>(1.0, static_cast<double>(total_groups_checked));

    CHECK(hit_rate >= 75.0, "24-slot code/JSON corpus longest-match hit rate must be >= 75%");
    CHECK(conf_rate >= 75.0, "24-slot code/JSON corpus confident (LCS>=6, k>=3) hit rate must be >= 75%");
    CHECK(draft_acc_rate >= 85.0, "Draft token exact acceptance accuracy must be >= 85%");
    CHECK(grp_skip_rate >= 50.0, "Full-group blk.40 skip eligibility rate must be >= 50% on code/JSON copies");

    std::printf("[PASS] Suite 5: 24-slot code/JSON corpus hit=%.2f%% conf=%.2f%% draft_acc=%.2f%% "
                "blk40_group_skip=%.2f%% (lookups=%llu, cpu_sim=%.2f ms)\n",
                hit_rate, conf_rate, draft_acc_rate, grp_skip_rate,
                static_cast<unsigned long long>(total_lookups), elapsed_ms);
}

// =================================================================================================
// Suite 6: O(1) Abort / Reset Epoch Isolation & Multi-Cycle Slot Reuse
// =================================================================================================
void test_abort_reset_o1_epoch_isolation_and_reuse() {
    using namespace strata::agx;

    GpuSamTrieHostRef sim;
    // Populate all 24 slots with distinct repeating sequences so all 24 slots get confident hits
    std::array<std::vector<int32_t>, kGpuSamMaxSlots> seqs;
    for (uint32_t s = 0; s < kGpuSamMaxSlots; ++s) {
        const int32_t base = 30000 + static_cast<int32_t>(s) * 200;
        for (int r = 0; r < 2; ++r) {
            for (int k = 0; k < 24; ++k) seqs[s].push_back(base + k);
        }
        // End at first 8 tokens of pattern so lookup matches with LCS >= 8
        for (int k = 0; k < 8; ++k) seqs[s].push_back(base + k);
        sim.ingest_prompt(s, seqs[s].data(), static_cast<uint32_t>(seqs[s].size()));
    }

    GpuSamLookupBatch all_lb{};
    all_lb.n_slots = static_cast<int32_t>(kGpuSamMaxSlots);
    for (uint32_t s = 0; s < kGpuSamMaxSlots; ++s) {
        all_lb.slot_ids[s] = static_cast<uint8_t>(s);
        all_lb.k_draft[s] = 5;
    }
    sim.lookup_drafts(all_lb);
    CHECK(sim.group_flag().all_matched == 1u && sim.group_flag().matched_count == 24u,
          "All 24 slots must hit before abort/reset");

    // Abort / reset 8 slots via O(1) epoch bump (NO table clear!)
    const std::array<uint8_t, 8> abort_ids = {0, 3, 7, 11, 14, 17, 20, 23};
    GpuSamResetBatch rb{};
    rb.n_slots = static_cast<int32_t>(abort_ids.size());
    for (size_t i = 0; i < abort_ids.size(); ++i) rb.slot_ids[i] = abort_ids[i];
    sim.reset_slots(rb);

    // 6a. Immediately after reset: all 8 reset slots have total_len==0, epoch==2, 0 drafts;
    //     all 16 surviving slots still hit cleanly!
    sim.lookup_drafts(all_lb);
    auto is_aborted = [&](uint32_t s) {
        return std::find(abort_ids.begin(), abort_ids.end(), static_cast<uint8_t>(s)) != abort_ids.end();
    };
    for (uint32_t s = 0; s < kGpuSamMaxSlots; ++s) {
        if (is_aborted(s)) {
            CHECK(sim.meta(s).total_len == 0u && sim.meta(s).epoch == 2u,
                  "Reset slot bumped epoch and zeroed total_len");
            CHECK(sim.result(s).n_drafts == 0 && sim.result(s).matched_flag == 0u,
                  "Reset slot returns 0 drafts immediately");
        } else {
            CHECK(sim.meta(s).epoch == 1u && sim.result(s).matched_flag == 1u && sim.result(s).n_drafts == 5,
                  "Surviving sibling slot untouched by O(1) epoch reset");
        }
    }

    // 6b. Feed ONLY the old 8-token prefix into aborted slots in new epoch=2 (WITHOUT repeating it!):
    //     Old epoch=1 entries still sit physically in the 8 MiB table, so this directly proves epoch
    //     gating prevents 100% of stale ghost hits after abort/reuse!
    for (uint8_t s : abort_ids) {
        const int32_t base = 30000 + static_cast<int32_t>(s) * 200;
        std::vector<int32_t> prefix(8);
        for (int k = 0; k < 8; ++k) prefix[static_cast<size_t>(k)] = base + k;
        sim.ingest_prompt(s, prefix.data(), 8u);
    }
    sim.lookup_drafts(all_lb);
    for (uint8_t s : abort_ids) {
        CHECK(sim.result(s).n_drafts == 0 && sim.result(s).matched_flag == 0u,
              "Reused slot in new epoch must NEVER match stale pre-abort entries in shared table");
    }

    // 6c. Multi-cycle reuse (20 reset+repopulate cycles) stays clean and monotonic
    for (int cyc = 0; cyc < 20; ++cyc) {
        sim.reset_slot(7u);
        const int32_t base = 80000 + cyc * 100;
        std::vector<int32_t> pat;
        for (int k = 0; k < 20; ++k) pat.push_back(base + k);
        for (int k = 0; k < 8; ++k) pat.push_back(base + k);
        sim.ingest_prompt(7u, pat.data(), static_cast<uint32_t>(pat.size()));
        GpuSamLookupBatch lb{};
        lb.n_slots = 1;
        lb.slot_ids[0] = 7u;
        lb.k_draft[0] = 5;
        sim.lookup_drafts(lb);
        CHECK(sim.result(7u).matched_flag == 1u && sim.result(7u).draft_toks[0] == base + 8,
              "Multi-cycle reset+reuse yields exact new-epoch drafts");
    }
    CHECK(sim.meta(7u).epoch == 22u, "Epoch advanced monotonically across 21 total resets");

    std::printf("[PASS] Suite 6: O(1) epoch-bump abort/reset isolation (0 ghost hits, 16 siblings intact, 20 reuse cycles)\n");
}

// =================================================================================================
// Suite 7: 4-Way Eviction Anti-Flooding, Clamping, Invalid Tokens & Defensive OOB Guards
// =================================================================================================
void test_eviction_anti_flood_and_edge_guards() {
    using namespace strata::agx;
    using namespace strata::agx::gpu_sam;

    // 7a. Hot repeated key in a full 4-way set must NEVER evict the 3 other distinct keys!
    uint64_t set4[4] = {
        pack_entry64(0x11111111u, 0u, 0u, 100u),
        pack_entry64(0x22222222u, 1u, 0u, 200u),
        pack_entry64(0x33333333u, 2u, 0u, 300u),
        pack_entry64(0x44444444u, 3u, 0u, 400u),
    };
    const uint64_t hot_key = entry_key_bits(set4[1]);
    for (uint32_t p = 201u; p < 300u; ++p) {
        const uint32_t w = select_insert_way(set4[0], set4[1], set4[2], set4[3], hot_key, p & 3u);
        CHECK(w == 1u, "Hot key in full set must always update its own way (never evicting neighbors)");
        set4[w] = pack_entry64(0x22222222u, 1u, 0u, p);
    }
    CHECK(entry_tag32(set4[0]) == 0x11111111u && entry_tag32(set4[2]) == 0x33333333u &&
              entry_tag32(set4[3]) == 0x44444444u && entry_pos24(set4[1]) == 299u,
          "All 3 neighbor keys preserved while hot key tracked newest pos24");

    // 7b. Sparse set retains 2 recent occurrences of same key, then evicts the OLDER of the two!
    uint64_t sp4[4] = {pack_entry64(0xAAAAAAAAu, 0u, 0u, 50u), 0ull, 0ull, 0ull};
    const uint64_t k_a = entry_key_bits(sp4[0]);
    const uint32_t w_second = select_insert_way(sp4[0], sp4[1], sp4[2], sp4[3], k_a, 1u);
    CHECK(w_second == 1u, "Second occurrence in sparse set claims empty way");
    sp4[w_second] = pack_entry64(0xAAAAAAAAu, 0u, 0u, 90u);
    const uint32_t w_third = select_insert_way(sp4[0], sp4[1], sp4[2], sp4[3], k_a, 2u);
    CHECK(w_third == 0u, "Third occurrence evicts OLDER duplicate (pos=50) rather than hogging way 2");
    CHECK(sp4[2] == 0ull && sp4[3] == 0ull, "Ways 2 and 3 remain free for distinct N-grams");

    // 7c. Defensive edge cases: n_acc <= 0, n_acc > max_n_acc, OOB slot_id >= 24, invalid token truncation
    GpuSamTrieHostRef sim;
    std::vector<int32_t> with_invalid = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, -1, 21, 22,
                                         10, 11, 12, 13, 14, 15, 16, 17};
    sim.ingest_prompt(0u, with_invalid.data(), static_cast<uint32_t>(with_invalid.size()));

    // Zero / negative n_acc and OOB slot_id must be safe no-ops
    {
        int32_t zero_n = 0;
        int32_t neg_n = -5;
        int32_t dummy_tok = 42;
        GpuSamIngestBatch ib{};
        ib.n_slots = 3;
        ib.slot_ids[0] = 0u;  ib.verdict_toks[0] = &dummy_tok; ib.n_acc_dev[0] = &zero_n;
        ib.slot_ids[1] = 0u;  ib.verdict_toks[1] = &dummy_tok; ib.n_acc_dev[1] = &neg_n;
        ib.slot_ids[2] = 24u; ib.verdict_toks[2] = &dummy_tok; ib.fixed_n_acc[2] = 1;
        sim.ingest_accepted(ib);
        CHECK(sim.meta(0u).total_len == static_cast<uint32_t>(with_invalid.size()),
              "Zero/negative n_acc and OOB slot_id do not mutate valid slot");
    }

    // Lookup after [10..17]: continuation is [18, 19, -1, ...] -> MUST truncate cleanly to n_drafts == 2!
    {
        GpuSamLookupBatch lb{};
        lb.n_slots = 2;
        lb.slot_ids[0] = 0u;  lb.k_draft[0] = 5;
        lb.slot_ids[1] = 25u; lb.k_draft[1] = 5;  // OOB slot_id guard
        uint32_t matched_out[2] = {9u, 9u};
        int32_t ndrafts_out[2] = {-1, -1};
        lb.verify_matched_dst = matched_out;
        lb.verify_ndrafts_dst = ndrafts_out;
        sim.lookup_drafts(lb);
        CHECK(sim.result(0u).n_drafts == 2 && sim.result(0u).draft_toks[0] == 18 &&
                  sim.result(0u).draft_toks[1] == 19 && sim.result(0u).draft_toks[2] == -1,
              "Continuation cleanly truncates before invalid token (-1)");
        CHECK(matched_out[1] == 0u && ndrafts_out[1] == 0, "OOB slot_id safely emits miss");
    }

    std::printf("[PASS] Suite 7: 4-way anti-flooding, sparse dual-recency, invalid-tok truncation & OOB guards\n");
}

// =================================================================================================
// Suite 8: Per-Slot SAM Skip Flag Matrix & Zero-FN 512-B HostSam4GramPrefilter (C1 0-Sync)
// =================================================================================================
void test_per_slot_skip_and_host_l1_prefilter() {
    using namespace strata::agx;
    namespace ps = strata::program::piped_spec;

    // 8a. STRATA_GPU_SAM_PER_SLOT_SKIP default=0, auto-enables on piped_suffix+gpu_sam_trie, honors =0 override
    set_env_var("STRATA_PIPED_SUFFIX", nullptr);
    set_env_var("STRATA_GPU_SAM_TRIE", nullptr);
    set_env_var("STRATA_GPU_SAM_PER_SLOT_SKIP", nullptr);
    reset_env_for_tests();
    CHECK(!env().gpu_sam_per_slot_skip, "STRATA_GPU_SAM_PER_SLOT_SKIP defaults to OFF (0)");

    set_env_var("STRATA_PIPED_SUFFIX", "1");
    set_env_var("STRATA_GPU_SAM_TRIE", "1");
    reset_env_for_tests();
    CHECK(env().gpu_sam_per_slot_skip, "STRATA_GPU_SAM_PER_SLOT_SKIP auto-enables with PIPED_SUFFIX=1 + GPU_SAM_TRIE=1");

    set_env_var("STRATA_GPU_SAM_PER_SLOT_SKIP", "0");
    reset_env_for_tests();
    CHECK(!env().gpu_sam_per_slot_skip, "Explicit STRATA_GPU_SAM_PER_SLOT_SKIP=0 overrides auto-enable");

    set_env_var("STRATA_PIPED_SUFFIX", nullptr);
    set_env_var("STRATA_GPU_SAM_TRIE", nullptr);
    set_env_var("STRATA_GPU_SAM_PER_SLOT_SKIP", "1");
    reset_env_for_tests();
    CHECK(env().gpu_sam_per_slot_skip, "Explicit STRATA_GPU_SAM_PER_SLOT_SKIP=1 enables standalone");

    set_env_var("STRATA_GPU_SAM_PER_SLOT_SKIP", nullptr);
    reset_env_for_tests();

    // 8b. HostSam4GramPrefilter: 100% zero false negatives against GpuSamTrieHostRef + high cold-miss skip rate
    ps::HostSam4GramPrefilter pf{};
    GpuSamTrieHostRef sim;
    // Cold unique prose stream (1000 distinct tokens): MUST return 100% misses (0 GPU syncs on C1!)
    int cold_fp = 0;
    for (int i = 0; i < 1000; ++i) {
        const int32_t tok = 50000 + i;
        pf.push_token(tok);
        if (pf.maybe_has_prior_match()) ++cold_fp;
    }
    CHECK(cold_fp < 80, "Cold unique <think>/prose stream skips >92% of GPU lookups via 512-B L1 filter");

    // Repeated structured code stream: EVERY real GpuSamTrieHostRef hit MUST return maybe_has_prior_match() == true!
    pf.reset();
    sim.reset_slot(0u);
    std::mt19937 rng(20260601u);
    std::vector<int32_t> pattern = {101, 102, 103, 104, 105, 106, 107, 108, 109, 110};
    int true_hits = 0;
    int false_negatives = 0;
    for (int step = 0; step < 300; ++step) {
        int32_t tok = ((step % 25) < 10) ? pattern[static_cast<size_t>(step % 25)]
                                         : static_cast<int32_t>(10000 + (rng() % 50000));
        pf.push_token(tok);
        GpuSamIngestBatch ib{};
        ib.n_slots = 1;
        ib.slot_ids[0] = 0u;
        ib.verdict_toks[0] = &tok;
        ib.fixed_n_acc[0] = 1;
        ib.max_n_acc[0] = 1;
        sim.ingest_accepted(ib);

        GpuSamLookupBatch lb{};
        lb.n_slots = 1;
        lb.slot_ids[0] = 0u;
        lb.k_draft[0] = 5;
        sim.lookup_drafts(lb);
        if (sim.result(0u).n_drafts > 0) {
            ++true_hits;
            if (!pf.maybe_has_prior_match()) ++false_negatives;
        }
    }
    CHECK(true_hits > 50, "Test stream generated >50 real SAM hits");
    CHECK(false_negatives == 0, "HostSam4GramPrefilter MUST have strictly ZERO false negatives");

    pf.reset();
    CHECK(!pf.maybe_has_prior_match(), "Reset clears HostSam4GramPrefilter cleanly");

    // 8c. Cycle-1 D3a Multi-Slot (6-slot SUS24 group & 16-slot max group) HostSam4GramPrefilter batching:
    //     - 0/6 cold hits -> filtered lb.n_slots == 0 (0 GPU lookup launch & 0 host sync!)
    //     - 1/6 hot hit  -> filtered lb.n_slots == 1 (only hot slot dispatched, exact continuation, 0 FN!)
    {
        constexpr int kGrpSlots = 6;
        ps::HostSam4GramPrefilter grp_pf[kGrpSlots]{};
        GpuSamTrieHostRef grp_sim;
        for (int s = 0; s < kGrpSlots; ++s) grp_sim.reset_slot(static_cast<uint32_t>(s));

        // Phase 1: 6 cold slots ingest distinct non-repeating prose tokens -> 0/6 prefilter hits -> lb.n_slots == 0!
        for (int s = 0; s < kGrpSlots; ++s) {
            std::vector<int32_t> cold(12);
            for (int i = 0; i < 12; ++i) {
                cold[static_cast<size_t>(i)] = 200000 + s * 1000 + i;
                grp_pf[s].push_token(cold[static_cast<size_t>(i)]);
            }
            grp_sim.ingest_prompt(static_cast<uint32_t>(s), cold.data(), static_cast<uint32_t>(cold.size()));
        }
        GpuSamLookupBatch lb_cold{};
        for (int s = 0; s < kGrpSlots; ++s) {
            if (grp_pf[s].maybe_has_prior_match()) {
                lb_cold.slot_ids[lb_cold.n_slots] = static_cast<uint32_t>(s);
                lb_cold.k_draft[lb_cold.n_slots] = 5;
                ++lb_cold.n_slots;
            }
        }
        CHECK(lb_cold.n_slots == 0, "D3a 6-slot all-cold group produces lb.n_slots == 0 (0 GPU lookup launches)");

        // Phase 2: Slot 3 repeats a prior 6-token JSON motif while slots {0,1,2,4,5} stay cold -> lb.n_slots == 1!
        const int32_t motif[9] = {9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008, 9009};
        for (int i = 0; i < 9; ++i) grp_pf[3].push_token(motif[i]);
        grp_sim.ingest_prompt(3u, motif, 9u);
        for (int i = 0; i < 4; ++i) grp_pf[3].push_token(motif[i]);
        {
            GpuSamIngestBatch ib{};
            ib.n_slots = 1;
            ib.slot_ids[0] = 3u;
            ib.verdict_toks[0] = motif;
            ib.fixed_n_acc[0] = 4;
            ib.max_n_acc[0] = 4;
            grp_sim.ingest_accepted(ib);
        }
        GpuSamLookupBatch lb_one{};
        for (int s = 0; s < kGrpSlots; ++s) {
            if (grp_pf[s].maybe_has_prior_match()) {
                lb_one.slot_ids[lb_one.n_slots] = static_cast<uint32_t>(s);
                lb_one.k_draft[lb_one.n_slots] = 5;
                ++lb_one.n_slots;
            }
        }
        CHECK(lb_one.n_slots == 1 && lb_one.slot_ids[0] == 3u,
              "D3a 1/6 hot-slot group compacts strictly to lb.n_slots == 1 (slot_id=3)");
        grp_sim.lookup_drafts(lb_one);
        CHECK(grp_sim.result(3u).n_drafts == 5 && grp_sim.result(3u).draft_toks[0] == 9005 &&
                  grp_sim.result(3u).draft_toks[4] == 9009,
              "D3a compacted 1/6 slot lookup returns exact 5-token continuation");

        // Phase 3: 16-slot max-group zero-false-negative invariant across mixed repeating & cold slots
        constexpr int kMaxGrp = 16;
        ps::HostSam4GramPrefilter pf16[kMaxGrp]{};
        GpuSamTrieHostRef sim16;
        for (int s = 0; s < kMaxGrp; ++s) sim16.reset_slot(static_cast<uint32_t>(s));
        int grp_hits = 0, grp_fn = 0;
        for (int step = 0; step < 80; ++step) {
            for (int s = 0; s < kMaxGrp; ++s) {
                const int32_t tok = (s % 4 == 0 && (step % 12) < 6)
                                        ? (40000 + s * 100 + (step % 12))
                                        : (500000 + s * 10000 + step);
                pf16[s].push_token(tok);
                GpuSamIngestBatch ib{};
                ib.n_slots = 1;
                ib.slot_ids[0] = static_cast<uint32_t>(s);
                ib.verdict_toks[0] = &tok;
                ib.fixed_n_acc[0] = 1;
                ib.max_n_acc[0] = 1;
                sim16.ingest_accepted(ib);

                GpuSamLookupBatch lb{};
                lb.n_slots = 1;
                lb.slot_ids[0] = static_cast<uint32_t>(s);
                lb.k_draft[0] = 4;
                sim16.lookup_drafts(lb);
                if (sim16.result(static_cast<uint32_t>(s)).n_drafts > 0) {
                    ++grp_hits;
                    if (!pf16[s].maybe_has_prior_match()) ++grp_fn;
                }
            }
        }
        CHECK(grp_hits > 40 && grp_fn == 0,
              "D3a 16-slot multi-slot HostSam4GramPrefilter maintains strictly 0 false negatives");
    }

    std::printf("[PASS] Suite 8: Per-slot SAM skip matrix + 0-FN 1..16-slot HostSam4GramPrefilter (%d hits, 0 FN, cold_fp=%d/1000)\n",
                true_hits, cold_fp);
}

// =================================================================================================
// Suite 9: Arctic Dual-Tree Zero-Extra-VRAM Cross-Agent Shared Corpus & Tenant Epoch Isolation
// =================================================================================================
void test_arctic_dual_tree_shared_corpus_and_isolation() {
    using namespace strata::agx;

    // 9a. Default OFF & Zero-Extra-VRAM budget invariants
    set_env_var("STRATA_GPU_SAM_ARCTIC_SHARED", nullptr);
    set_env_var("STRATA_MTP_SAM_DIRECT_HANDOFF", nullptr);
    reset_env_for_tests();
    CHECK(!env().gpu_sam_arctic_shared, "STRATA_GPU_SAM_ARCTIC_SHARED defaults OFF");
    CHECK(!env().mtp_sam_direct_handoff, "STRATA_MTP_SAM_DIRECT_HANDOFF defaults OFF");
    CHECK(kGpuSamTotalVramBytes == 27266112ull && kGpuSamTotalVramBytes < (28ull << 20),
          "Total VRAM stays strictly 26.0030 MiB (< 28 MiB) with Arctic Dual-Tree enabled");
    CHECK(kGpuSamArcticSharedMetaOffset + sizeof(GpuSamSharedMeta) <= kGpuSamRingTotalBytes,
          "Arctic Dual-Tree ring + per-token adapter_epoch + meta fits inside existing 18.00 MiB ring (0 extra VRAM)");
    CHECK(kGpuSamSharedSlotId == 31u, "Shared corpus uses reserved slot_id=31");

    // 9b. Cross-agent hit: Agent A (slot 0, epoch=100) ingests a shared schema; Agent B (slot 7, epoch=100)
    //     has never seen that schema locally, ingests the 8-token prefix, and hits the shared tree!
    GpuSamTrieHostRef sim(true);
    std::vector<int32_t> agent_a_prompt = {
        7001, 7002, 7003, 7004, 7005, 7006, 7007, 7008,
        7101, 7102, 7103, 7104, 7105, 7106, 7107, 7108
    };
    sim.ingest_prompt(0u, agent_a_prompt.data(), static_cast<uint32_t>(agent_a_prompt.size()), true, 100u);

    std::vector<int32_t> agent_b_prefix = {7001, 7002, 7003, 7004, 7005, 7006, 7007, 7008};
    {
        GpuSamIngestBatch ib{};
        ib.n_slots = 1;
        ib.slot_ids[0] = 7u;
        ib.verdict_toks[0] = agent_b_prefix.data();
        ib.fixed_n_acc[0] = 8;
        ib.max_n_acc[0] = 8;
        ib.arctic_shared = 1u;
        ib.adapter_epoch = 100u;
        sim.ingest_accepted(ib);

        GpuSamLookupBatch lb{};
        lb.n_slots = 1;
        lb.slot_ids[0] = 7u;
        lb.k_draft[0] = 5;
        lb.arctic_shared = 1u;
        lb.adapter_epoch = 100u;
        sim.lookup_drafts(lb);

        const auto& r = sim.result(7u);
        CHECK(r.n_drafts == 5 && r.lcs_len == 8 && r.matched_flag == 1u,
              "Agent B hits Agent A's shared corpus continuation with lcs=8, n_drafts=5");
        CHECK(r.draft_toks[0] == 7101 && r.draft_toks[1] == 7102 && r.draft_toks[2] == 7103 &&
              r.draft_toks[3] == 7104 && r.draft_toks[4] == 7105,
              "Agent B receives exact shared continuation tokens [7101..7105]");
    }

    // 9c. Local-first precedence: shared fallback wins ONLY if shared_lcs >= max(6, local_lcs + 1)!
    {
        // Slot 3 has local 4-gram [8001, 8002, 8003, 8004] -> [8101..8105]
        std::vector<int32_t> local_p = {8001, 8002, 8003, 8004, 8101, 8102, 8103, 8104, 8105};
        sim.ingest_prompt(3u, local_p.data(), static_cast<uint32_t>(local_p.size()), false, 100u);
        // Slot 4 ingests 5-gram [8000, 8001, 8002, 8003, 8004] -> [8201..8205] into shared (shared_lcs=5 < 6!)
        std::vector<int32_t> sh5 = {8000, 8001, 8002, 8003, 8004, 8201, 8202, 8203, 8204, 8205};
        sim.ingest_prompt(4u, sh5.data(), static_cast<uint32_t>(sh5.size()), true, 100u);
        // Slot 3 now sees [8000..8004]: local_lcs=4, shared_lcs=5 (< 6) -> MUST stay LOCAL ([8101..])!
        std::vector<int32_t> q5 = {8000, 8001, 8002, 8003, 8004};
        GpuSamIngestBatch ib{};
        ib.n_slots = 1; ib.slot_ids[0] = 3u; ib.verdict_toks[0] = q5.data();
        ib.fixed_n_acc[0] = 5; ib.max_n_acc[0] = 5; ib.arctic_shared = 1u; ib.adapter_epoch = 100u;
        sim.ingest_accepted(ib);
        GpuSamLookupBatch lb{};
        lb.n_slots = 1; lb.slot_ids[0] = 3u; lb.k_draft[0] = 5; lb.arctic_shared = 1u; lb.adapter_epoch = 100u;
        sim.lookup_drafts(lb);
        CHECK(sim.result(3u).draft_toks[0] == 8101,
              "shared_lcs=5 (< 6) MUST NOT override local_lcs=4 match");

        // Now Slot 5 puts a 6-gram [8888, 8000, 8001, 8002, 8003, 8004] -> [8301..8305] into shared
        // and Slot 3 queries [8888, 8000, 8001, 8002, 8003, 8004] (local_lcs=5, shared_lcs=6 >= max(6, 5+1))!
        std::vector<int32_t> sh6 = {8888, 8000, 8001, 8002, 8003, 8004, 8301, 8302, 8303, 8304, 8305};
        sim.ingest_prompt(5u, sh6.data(), static_cast<uint32_t>(sh6.size()), true, 100u);
        std::vector<int32_t> q6 = {8888, 8000, 8001, 8002, 8003, 8004};
        ib.verdict_toks[0] = q6.data(); ib.fixed_n_acc[0] = 6; ib.max_n_acc[0] = 6;
        sim.ingest_accepted(ib);
        sim.lookup_drafts(lb);
        CHECK(sim.result(3u).lcs_len == 6 && sim.result(3u).draft_toks[0] == 8301,
              "shared_lcs=6 >= max(6, local_lcs+1) cleanly upgrades to shared continuation [8301..]");

        // Regression: an UNCONFIDENT longer shared match (lcs=7, n_drafts=1, matched_flag=0) MUST NOT
        // clobber a CONFIDENT local match (lcs=6, n_drafts=5, matched_flag=1)!
        std::vector<int32_t> loc6 = {9101, 9102, 9103, 9104, 9105, 9106, 9201, 9202, 9203, 9204, 9205};
        sim.ingest_prompt(6u, loc6.data(), static_cast<uint32_t>(loc6.size()), false, 100u);
        std::vector<int32_t> sh7_short = {9100, 9101, 9102, 9103, 9104, 9105, 9106, 9301};  // only 1 continuation token!
        sim.ingest_prompt(8u, sh7_short.data(), static_cast<uint32_t>(sh7_short.size()), true, 100u);
        std::vector<int32_t> q7 = {9100, 9101, 9102, 9103, 9104, 9105, 9106};
        GpuSamIngestBatch ib_c{};
        ib_c.n_slots = 1; ib_c.slot_ids[0] = 6u; ib_c.verdict_toks[0] = q7.data();
        ib_c.fixed_n_acc[0] = 7; ib_c.max_n_acc[0] = 7; ib_c.arctic_shared = 1u; ib_c.adapter_epoch = 100u;
        sim.ingest_accepted(ib_c);
        GpuSamLookupBatch lb_c{};
        lb_c.n_slots = 1; lb_c.slot_ids[0] = 6u; lb_c.k_draft[0] = 5;
        lb_c.min_match = 3; lb_c.min_lcs_confident = 6; lb_c.min_drafts_confident = 3;
        lb_c.arctic_shared = 1u; lb_c.adapter_epoch = 100u;
        sim.lookup_drafts(lb_c);
        CHECK(sim.result(6u).matched_flag == 1u && sim.result(6u).n_drafts == 5 &&
              sim.result(6u).draft_toks[0] == 9201,
              "unconfident 1-token shared match (lcs=7) MUST NOT clobber confident 5-token local match (lcs=6)");
    }

    // 9d. Strict Tenant / Adapter-Epoch Isolation (epoch=101 MUST NEVER read epoch=100 shared entries!)
    {
        GpuSamIngestBatch ib{};
        ib.n_slots = 1; ib.slot_ids[0] = 12u; ib.verdict_toks[0] = agent_b_prefix.data();
        ib.fixed_n_acc[0] = 8; ib.max_n_acc[0] = 8; ib.arctic_shared = 1u; ib.adapter_epoch = 101u;
        sim.ingest_accepted(ib);

        GpuSamLookupBatch lb{};
        lb.n_slots = 1; lb.slot_ids[0] = 12u; lb.k_draft[0] = 5; lb.arctic_shared = 1u; lb.adapter_epoch = 101u;
        sim.lookup_drafts(lb);
        CHECK(sim.result(12u).n_drafts == 0 && sim.result(12u).matched_flag == 0u,
              "Different adapter_epoch (101 vs 100) MUST have ZERO cross-tenant shared leakage");
    }

    // 9e. O(1) Shared Corpus Reset invalidates prior epoch entries completely
    sim.reset_shared(200u);
    {
        GpuSamLookupBatch lb{};
        lb.n_slots = 1; lb.slot_ids[0] = 7u; lb.k_draft[0] = 5; lb.arctic_shared = 1u; lb.adapter_epoch = 200u;
        sim.lookup_drafts(lb);
        CHECK(sim.result(7u).n_drafts == 0,
              "reset_shared(200) invalidates prior epoch=100 shared corpus entries in O(1)");
    }

    std::printf("[PASS] Suite 9: Arctic Dual-Tree (0 extra VRAM, cross-agent hit, local-first precedence, epoch isolation)\n");
}

// =================================================================================================
// Suite 10: Tenant-Scoped Shared Swarm SAM (`STRATA_SHARED_SWARM_SAM=1`, slot_id=31, 0 Cross-Tenant Bleed)
// =================================================================================================
void test_shared_swarm_sam_tenant_scoping_and_zero_bleed() {
    using namespace strata::agx;

    // 10a. Opt-in default=0 via std::getenv (no env.hpp bloat) & <think> early-exit disabled by default
    set_env_var("STRATA_SHARED_SWARM_SAM", nullptr);
    set_env_var("STRATA_GPU_SAM_TRIE", nullptr);
    set_env_var("STRATA_GPU_SAM_ARCTIC_SHARED", nullptr);
    reset_env_for_tests();
    shared_swarm_sam_reset_for_tests_agx();
    CHECK(!shared_swarm_sam_enabled_agx(), "STRATA_SHARED_SWARM_SAM must default to OFF (0)");
    CHECK(!gpu_sam_trie_enabled_agx() && !gpu_sam_arctic_shared_enabled_agx(),
          "GPU SAM & shared corpus stay OFF when STRATA_SHARED_SWARM_SAM is unset");
    CHECK(!kGpuSamThinkEarlyExitDefault,
          "<think> early-exit (lcs_len loop collapse) MUST stay disabled by default (KL=0.0)");
    CHECK(kGpuSamSharedSlotId == 31u, "Shared swarm corpus uses dedicated reserved slot_id=31");

    set_env_var("STRATA_SHARED_SWARM_SAM", "1");
    shared_swarm_sam_reset_for_tests_agx();
    CHECK(shared_swarm_sam_enabled_agx() && gpu_sam_trie_enabled_agx() && gpu_sam_arctic_shared_enabled_agx(),
          "STRATA_SHARED_SWARM_SAM=1 enables opt-in tenant-scoped shared swarm SAM");

    set_env_var("STRATA_SHARED_SWARM_SAM", "0");
    shared_swarm_sam_reset_for_tests_agx();
    CHECK(!shared_swarm_sam_enabled_agx(), "STRATA_SHARED_SWARM_SAM=0 disables opt-in cleanly");
    set_env_var("STRATA_SHARED_SWARM_SAM", nullptr);
    shared_swarm_sam_reset_for_tests_agx();

    // 10b. Deterministic tenant key derivation & fail-closed empty tenant
    const uint32_t key_a = gpu_sam_derive_tenant_key("tenant-alpha-ws1", 1u);
    const uint32_t key_b = gpu_sam_derive_tenant_key("tenant-beta-ws2", 1u);
    const uint32_t key_a_ep2 = gpu_sam_derive_tenant_key("tenant-alpha-ws1", 2u);
    const uint32_t key_empty = gpu_sam_derive_tenant_key("", 1u);
    const uint32_t key_null = gpu_sam_derive_tenant_key(nullptr, 0u, 1u);
    CHECK(key_a != kGpuSamNoTenantKey && key_b != kGpuSamNoTenantKey && key_a != key_b,
          "Distinct tenants derive distinct non-zero 32-bit tenant keys");
    CHECK(key_a != key_a_ep2, "Adapter epoch change derives distinct tenant key");
    CHECK(key_empty == kGpuSamNoTenantKey && key_null == kGpuSamNoTenantKey,
          "Empty/null tenant ID fails closed to kGpuSamNoTenantKey (0)");

    // 10c. Same-batch concurrent multi-tenant ingest & lookup (strict_tenant_isolation=1):
    //      Tenant A (slots 0, 2), Tenant B (slots 1, 3), Unscoped fail-closed (slots 4, 5)
    GpuSamTrieHostRef sim(true);
    std::vector<int32_t> secret_a = {
        41001, 41002, 41003, 41004, 41005, 41006, 41007, 41008,
        41101, 41102, 41103, 41104, 41105, 41106, 41107, 41108
    };
    std::vector<int32_t> secret_b = {
        42001, 42002, 42003, 42004, 42005, 42006, 42007, 42008,
        42101, 42102, 42103, 42104, 42105, 42106, 42107, 42108
    };
    std::vector<int32_t> secret_unscoped = {
        43001, 43002, 43003, 43004, 43005, 43006, 43007, 43008,
        43101, 43102, 43103, 43104, 43105, 43106, 43107, 43108
    };
    // Prompt ingest: slot 0 (Tenant A), slot 1 (Tenant B), slot 4 (Unscoped strict -> NOT shared!)
    sim.ingest_prompt(0u, secret_a.data(), static_cast<uint32_t>(secret_a.size()), true, key_a, /*strict_tenant=*/true);
    sim.ingest_prompt(1u, secret_b.data(), static_cast<uint32_t>(secret_b.size()), true, key_b, /*strict_tenant=*/true);
    sim.ingest_prompt(4u, secret_unscoped.data(), static_cast<uint32_t>(secret_unscoped.size()), true, kGpuSamNoTenantKey, /*strict_tenant=*/true);

    // Concurrent multi-tenant accepted-token batch:
    //   - Slot 2 (Tenant A) ingests secret_a[0..7] -> MUST hit Tenant A's shared D=6 continuation [41101..41106]!
    //   - Slot 3 (Tenant B) ingests secret_a[0..7] -> MUST get 0 drafts (0 cross-tenant bleed from A to B)!
    //   - Slot 5 (Unscoped) ingests secret_a[0..7] -> MUST get 0 drafts (fail-closed unscoped)!
    //   - Slot 6 (Tenant B) ingests secret_b[0..7] -> MUST hit Tenant B's shared D=6 continuation [42101..42106]!
    //   - Slot 7 (Tenant A) ingests secret_b[0..7] -> MUST get 0 drafts (0 cross-tenant bleed from B to A)!
    //   - Slot 8 (Unscoped) ingests secret_unscoped[0..7] -> MUST get 0 drafts (slot 4 never shared)!
    {
        GpuSamIngestBatch ib{};
        ib.n_slots = 6;
        ib.arctic_shared = 1u;
        ib.strict_tenant_isolation = 1u;
        ib.adapter_epoch = 1u;  // Deliberately non-zero fallback to prove strict_tenant ignores it for key=0!
        const uint8_t sids[6] = {2u, 3u, 5u, 6u, 7u, 8u};
        const uint32_t tks[6] = {key_a, key_b, kGpuSamNoTenantKey, key_b, key_a, kGpuSamNoTenantKey};
        const int32_t* ptrs[6] = {secret_a.data(), secret_a.data(), secret_a.data(),
                                  secret_b.data(), secret_b.data(), secret_unscoped.data()};
        for (int i = 0; i < 6; ++i) {
            ib.slot_ids[i] = sids[i];
            ib.tenant_keys[i] = tks[i];
            ib.verdict_toks[i] = ptrs[i];
            ib.fixed_n_acc[i] = 8;
            ib.max_n_acc[i] = 8;
        }
        sim.ingest_accepted(ib);

        std::array<std::array<int32_t, 8>, 6> verify_buf{};
        for (int i = 0; i < 6; ++i) {
            verify_buf[static_cast<size_t>(i)].fill(-999);
            verify_buf[static_cast<size_t>(i)][0] = 77700 + i;  // Anchor token (must NEVER be mutated: KL=0.0)
        }
        GpuSamLookupBatch lb{};
        lb.n_slots = 6;
        lb.arctic_shared = 1u;
        lb.strict_tenant_isolation = 1u;
        lb.adapter_epoch = 1u;
        lb.min_match = 3;
        lb.min_lcs_confident = 6;
        lb.min_drafts_confident = 3;
        for (int i = 0; i < 6; ++i) {
            lb.slot_ids[i] = sids[i];
            lb.tenant_keys[i] = tks[i];
            lb.k_draft[i] = 6;  // Full D=6 SAM span
            lb.verify_tok_dst[i] = verify_buf[static_cast<size_t>(i)].data();
        }
        sim.lookup_drafts(lb);

        // Tenant A sibling (slot 2) hits Tenant A shared D=6 continuation bit-exact
        const auto& r2 = sim.result(2u);
        CHECK(r2.matched_flag == 1u && r2.n_drafts == 6 && r2.lcs_len == 8,
              "Tenant A sibling slot 2 achieves confident D=6 shared swarm SAM hit");
        CHECK(r2.draft_toks[0] == 41101 && r2.draft_toks[5] == 41106 &&
              verify_buf[0][0] == 77700 && verify_buf[0][1] == 41101 && verify_buf[0][6] == 41106,
              "Tenant A receives exact D=6 continuation while preserving anchor token (KL=0.0)");

        // Tenant B (slot 3) querying Tenant A's prefix -> STRICTLY 0 BLEED!
        const auto& r3 = sim.result(3u);
        CHECK(r3.n_drafts == 0 && r3.matched_flag == 0u && verify_buf[1][1] == -999,
              "Tenant B querying Tenant A prefix gets strictly 0 cross-tenant bleed");

        // Unscoped (slot 5) querying Tenant A's prefix -> STRICTLY 0 BLEED!
        const auto& r5 = sim.result(5u);
        CHECK(r5.n_drafts == 0 && r5.matched_flag == 0u && verify_buf[2][1] == -999,
              "Unscoped slot (tenant_key=0) fails closed with 0 bleed from Tenant A");

        // Tenant B sibling (slot 6) hits Tenant B shared D=6 continuation bit-exact
        const auto& r6 = sim.result(6u);
        CHECK(r6.matched_flag == 1u && r6.n_drafts == 6 && r6.lcs_len == 8 &&
              r6.draft_toks[0] == 42101 && r6.draft_toks[5] == 42106,
              "Tenant B sibling slot 6 achieves confident D=6 shared swarm SAM hit inside same batch");

        // Tenant A (slot 7) querying Tenant B's prefix -> STRICTLY 0 BLEED!
        const auto& r7 = sim.result(7u);
        CHECK(r7.n_drafts == 0 && r7.matched_flag == 0u && verify_buf[4][1] == -999,
              "Tenant A querying Tenant B prefix gets strictly 0 cross-tenant bleed");

        // Unscoped (slot 8) querying unscoped slot 4's prefix -> STRICTLY 0 BLEED (slot 4 never entered slot_id=31)!
        const auto& r8 = sim.result(8u);
        CHECK(r8.n_drafts == 0 && r8.matched_flag == 0u,
              "Unscoped slot 4 never writes into shared slot_id=31 under strict_tenant_isolation=1");
    }

    // 10d. Adversarial low-16-bit collision resilience (upper-16-bit tenant domain mixing)
    {
        const uint32_t tk_x = 0xAAAA1234u;
        const uint32_t tk_y = 0xBBBB1234u;  // Identical low 16 bits!
        const uint64_t hx = gpu_sam::hash_finalize(0x123456789ABCDEF0ull, kGpuSamSharedSlotId, tk_x, 0u);
        const uint64_t hy = gpu_sam::hash_finalize(0x123456789ABCDEF0ull, kGpuSamSharedSlotId, tk_y, 0u);
        CHECK(hx != hy, "32-bit tenant keys sharing identical low 16 bits hash to distinct buckets");

        std::vector<int32_t> sec_x = {55001, 55002, 55003, 55004, 55005, 55006, 55007, 55008,
                                      55101, 55102, 55103, 55104, 55105, 55106};
        sim.ingest_prompt(10u, sec_x.data(), static_cast<uint32_t>(sec_x.size()), true, tk_x, /*strict_tenant=*/true);
        GpuSamIngestBatch ib{};
        ib.n_slots = 1; ib.arctic_shared = 1u; ib.strict_tenant_isolation = 1u;
        ib.slot_ids[0] = 11u; ib.tenant_keys[0] = tk_y;
        ib.verdict_toks[0] = sec_x.data(); ib.fixed_n_acc[0] = 8; ib.max_n_acc[0] = 8;
        sim.ingest_accepted(ib);
        GpuSamLookupBatch lb{};
        lb.n_slots = 1; lb.arctic_shared = 1u; lb.strict_tenant_isolation = 1u;
        lb.slot_ids[0] = 11u; lb.tenant_keys[0] = tk_y; lb.k_draft[0] = 6;
        sim.lookup_drafts(lb);
        CHECK(sim.result(11u).n_drafts == 0 && sim.result(11u).matched_flag == 0u,
              "Tenants sharing low 16 bits (0xAAAA1234 vs 0xBBBB1234) have strictly 0 bleed");
    }

    std::printf("[PASS] Suite 10: Tenant-Scoped Shared Swarm SAM (slot_id=31, D=6, 0 bleed A vs B, fail-closed key=0, KL=0.0)\n");
}

}  // namespace

int main() {
    std::printf("=== Strata-AGX Offline CPU Test Suite (GPU-Resident Lock-Free SAM Trie) ===\n");
    test_opt_in_default_off_and_vram_budget();
    test_bit_exact_hash_pack_ring_wrap_and_collisions();
    test_longest_match_first_and_verify_buffer_write();
    test_24_concurrent_slots_zero_contamination();
    test_24_slot_code_json_repetition_hit_rate();
    test_abort_reset_o1_epoch_isolation_and_reuse();
    test_eviction_anti_flood_and_edge_guards();
    test_per_slot_skip_and_host_l1_prefilter();
    test_arctic_dual_tree_shared_corpus_and_isolation();
    test_shared_swarm_sam_tenant_scoping_and_zero_bleed();

    if (g_failures != 0) {
        std::fprintf(stderr, "=== FAILED: %d check(s) failed ===\n", g_failures);
        return 1;
    }
    std::printf("=== ALL 10/10 GPU SAM TRIE SUITES PASSED (0 failures) ===\n");
    return 0;
}
