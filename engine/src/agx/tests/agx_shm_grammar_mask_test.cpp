// src/agx/tests/agx_shm_grammar_mask_test.cpp - Unit tests for lock-free zero-copy SHM grammar mask pool.

#include "strata/agx/env.hpp"
#include "strata/agx/shm_grammar_mask.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                                      \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

#define EXPECT_EQ(a, b)                                                                        \
    do {                                                                                       \
        const auto _va = (a);                                                                  \
        const auto _vb = (b);                                                                  \
        if (!(_va == _vb)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s != %s\n", __FILE__, __LINE__, #a, #b);        \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val != nullptr) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

void test_abi_geometry_and_env_defaults() {
    set_env_var("STRATA_SHM_GRAMMAR_MASK", nullptr);
    set_env_var("STRATA_SHM_GRAMMAR_MASK_MAX_SLOTS", nullptr);
    set_env_var("STRATA_SHM_GRAMMAR_MASK_MAX_ROWS", nullptr);
    set_env_var("STRATA_SHM_GRAMMAR_MASK_THREADS", nullptr);
    strata::agx::reset_env_for_tests();

    EXPECT_TRUE(!strata::agx::env().shm_grammar_mask);
    EXPECT_EQ(strata::agx::env().shm_grammar_mask_max_slots, 64);
    EXPECT_EQ(strata::agx::env().shm_grammar_mask_max_rows, 8);
    EXPECT_EQ(strata::agx::env().shm_grammar_mask_threads, 0);

    // 248,320 vocab -> 7,760 uint32 words = 31,040 B (exact 485 x 64 B cacheline multiple!).
    EXPECT_EQ(strata::agx::ShmGrammarMaskPool::aligned_words_per_row(248320u), 7760u);
    EXPECT_EQ(strata::agx::ShmGrammarMaskPool::aligned_words_per_row(248320u) * 4u, 31040u);
    EXPECT_EQ(strata::agx::ShmGrammarMaskPool::aligned_words_per_row(64u), 16u);
    EXPECT_EQ(strata::agx::ShmGrammarMaskPool::compute_slab_offset(64u), 256ull + 64ull * 128ull);
    EXPECT_EQ(strata::agx::ShmGrammarMaskPool::compute_slab_offset(64u) % 64ull, 0ull);
    const uint64_t default_bytes = strata::agx::ShmGrammarMaskPool::compute_total_bytes(64u, 8u, 248320u);
    EXPECT_EQ(default_bytes, 8448ull + 64ull * 2ull * 8ull * 31040ull);

    set_env_var("STRATA_SHM_GRAMMAR_MASK", "1");
    set_env_var("STRATA_SHM_GRAMMAR_MASK_MAX_SLOTS", "36");
    set_env_var("STRATA_SHM_GRAMMAR_MASK_MAX_ROWS", "12");
    set_env_var("STRATA_SHM_GRAMMAR_MASK_THREADS", "16");
    strata::agx::reset_env_for_tests();
    EXPECT_TRUE(strata::agx::env().shm_grammar_mask);
    EXPECT_EQ(strata::agx::env().shm_grammar_mask_max_slots, 36);
    EXPECT_EQ(strata::agx::env().shm_grammar_mask_max_rows, 12);
    EXPECT_EQ(strata::agx::env().shm_grammar_mask_threads, 16);

    set_env_var("STRATA_SHM_GRAMMAR_MASK", nullptr);
    set_env_var("STRATA_SHM_GRAMMAR_MASK_MAX_SLOTS", nullptr);
    set_env_var("STRATA_SHM_GRAMMAR_MASK_MAX_ROWS", nullptr);
    set_env_var("STRATA_SHM_GRAMMAR_MASK_THREADS", nullptr);
    strata::agx::reset_env_for_tests();
}

void test_wire_codecs_mqs_mks_mqb_mkb() {
    EXPECT_EQ(strata::agx::format_mqs_line_agx(0u, 42ull, 5), "MQS 0 42 5\n");

    strata::agx::ShmMksReply r{};
    std::string err;
    EXPECT_TRUE(strata::agx::parse_mks_reply_agx("MKS 0 42 7\n", r, err));
    EXPECT_EQ(r.slot, 0u);
    EXPECT_EQ(r.req_gen, 42ull);
    EXPECT_EQ(r.seq, 7ull);

    EXPECT_TRUE(!strata::agx::parse_mks_reply_agx("MKS 99 42 7", r, err));
    EXPECT_TRUE(!strata::agx::parse_mks_reply_agx("MKS 0 -1 7", r, err));
    EXPECT_TRUE(!strata::agx::parse_mks_reply_agx("MK AAAA", r, err));

    const std::string mqb = strata::agx::format_mqb_line_agx(3u, {{0u, 11ull}, {5u, 22ull}, {23u, 99ull}});
    EXPECT_EQ(mqb, "MQB 3 3 0:11 5:22 23:99\n");

    strata::agx::ShmMkbReply mkb{};
    EXPECT_TRUE(strata::agx::parse_mkb_reply_agx("MKB 3 3 0:101 5:102 23:103\n", mkb, err));
    EXPECT_EQ(mkb.gid, 3u);
    EXPECT_TRUE(!mkb.compact_batch_seq);
    EXPECT_EQ(mkb.entries.size(), 3u);
    EXPECT_EQ(mkb.entries[2].slot, 23u);
    EXPECT_EQ(mkb.entries[2].seq, 103ull);

    EXPECT_TRUE(strata::agx::parse_mkb_reply_agx("MKB 3 555\n", mkb, err));
    EXPECT_EQ(mkb.gid, 3u);
    EXPECT_TRUE(mkb.compact_batch_seq);
    EXPECT_EQ(mkb.batch_seq, 555ull);

    EXPECT_TRUE(!strata::agx::parse_mkb_reply_agx("MKB 3 2 0:10", mkb, err));
}

void test_posix_shm_and_memfd_roundtrip() {
#if defined(_WIN32)
    EXPECT_TRUE(!strata::agx::ShmGrammarMaskPool::is_supported());
    strata::agx::ShmGrammarMaskPool p;
    std::string err;
    EXPECT_TRUE(!p.create_shm("/strata_test_win", 4, 4, 256, true, err));
#else
    EXPECT_TRUE(strata::agx::ShmGrammarMaskPool::is_supported());
    const uint32_t kSlots = 8u;
    const uint32_t kRows = 4u;
    const uint32_t kVocab = 248320u;
    const uint32_t kWords = strata::agx::ShmGrammarMaskPool::aligned_words_per_row(kVocab);
    const std::string shm_name =
        "/strata_gm_test_" + std::to_string(static_cast<long>(::getpid()));

    strata::agx::ShmGrammarMaskPool srv, eng;
    std::string err;
    EXPECT_TRUE(srv.create_shm(shm_name, kSlots, kRows, kVocab, /*allow_memfd_fallback=*/false, err));
    EXPECT_TRUE(eng.attach_shm(shm_name, /*as_engine=*/true, err));
    // Immediate unlink after both peers attached -> mappings remain valid, 0 /dev/shm leak!
    EXPECT_TRUE(srv.unlink_shm());

    // 1. Engine writes speculative drafts into slot 0 CL1; server reads them, publishes 3 rows into buf 0.
    const int32_t drafts[2] = {1234, 5678};
    EXPECT_TRUE(eng.write_engine_query(0u, 1001ull, drafts, 2u));
    EXPECT_EQ(srv.slot_ctrl(0u)->engine_req_gen, 1001ull);
    EXPECT_EQ(srv.slot_ctrl(0u)->draft_count, 2u);
    EXPECT_EQ(srv.slot_ctrl(0u)->draft_ids[0], 1234);
    EXPECT_EQ(srv.slot_ctrl(0u)->draft_ids[1], 5678);

    std::vector<uint32_t> pattern(3u * kWords, 0u);
    for (size_t i = 0; i < pattern.size(); ++i) {
        pattern[i] = static_cast<uint32_t>((i * 2654435761u) ^ 0xA5A55A5Au);
    }
    uint64_t seq1 = 0;
    EXPECT_TRUE(srv.publish_slot(0u, 1001ull, strata::agx::kShmMaskPhaseMasked,
                                 pattern.data(), 3u, nullptr, 0u, seq1));
    EXPECT_EQ(seq1, 1ull);

    // 2. Recycled-slot stale req_gen guard (MUST fail closed and bump stale_gen_drops!).
    strata::agx::ShmGrammarSlotView bad_view{};
    EXPECT_TRUE(!eng.acquire_published_slot(0u, 9999ull, seq1, bad_view, err));
    EXPECT_EQ(eng.header()->stale_gen_drops.load(), 1ull);

    // 3. Exact req_gen & seq match -> bit-exact zero-copy read!
    strata::agx::ShmGrammarSlotView view1{};
    EXPECT_TRUE(eng.acquire_published_slot(0u, 1001ull, seq1, view1, err));
    EXPECT_EQ(view1.phase, strata::agx::kShmMaskPhaseMasked);
    EXPECT_EQ(view1.num_rows, 3u);
    EXPECT_EQ(view1.active_buf, 0u);
    EXPECT_EQ(std::memcmp(view1.rows_ptr, pattern.data(), pattern.size() * sizeof(uint32_t)), 0);
    eng.ack_consumed(0u, view1.seq);

    // 4. Ping-pong flip to buf 1 with CUT_ONLY phase (`MF cut=151668,151657`).
    const int32_t cuts[2] = {151668, 151657};
    uint64_t seq2 = 0;
    EXPECT_TRUE(srv.publish_slot(0u, 1002ull, strata::agx::kShmMaskPhaseCutOnly,
                                 nullptr, 0u, cuts, 2u, seq2));
    EXPECT_EQ(seq2, 2ull);
    strata::agx::ShmGrammarSlotView view2{};
    EXPECT_TRUE(eng.acquire_published_slot(0u, 1002ull, seq2, view2, err));
    EXPECT_EQ(view2.phase, strata::agx::kShmMaskPhaseCutOnly);
    EXPECT_EQ(view2.active_buf, 1u);
    EXPECT_EQ(view2.n_cut_ids, 2u);
    EXPECT_EQ(view2.cut_ids[0], 151668);
    EXPECT_EQ(view2.cut_ids[1], 151657);
    eng.ack_consumed(0u, view2.seq);

    // 5. Phase ERROR fails closed.
    uint64_t seq3 = 0;
    EXPECT_TRUE(srv.publish_slot(0u, 1003ull, strata::agx::kShmMaskPhaseError,
                                 nullptr, 0u, nullptr, 0u, seq3));
    EXPECT_TRUE(!eng.acquire_published_slot(0u, 1003ull, seq3, bad_view, err));

    // 6. Parallel multi-slot stress across all 8 slots x 64 ping-pong iterations (0 torn reads!).
    std::vector<std::thread> workers;
    std::atomic<int> stress_errs{0};
    for (uint32_t s = 1; s < kSlots; ++s) {
        workers.emplace_back([&, s]() {
            std::vector<uint32_t> row(kWords, 0u);
            for (uint64_t it = 1; it <= 64; ++it) {
                const uint32_t magic = static_cast<uint32_t>((s << 16) | it);
                std::fill(row.begin(), row.end(), magic);
                uint64_t sq = 0;
                if (!srv.publish_slot(s, it, strata::agx::kShmMaskPhaseMasked,
                                      row.data(), 1u, nullptr, 0u, sq)) {
                    stress_errs.fetch_add(1);
                    return;
                }
                strata::agx::ShmGrammarSlotView vw{};
                std::string lerr;
                if (!eng.acquire_published_slot(s, it, sq, vw, lerr) ||
                    vw.rows_ptr[0] != magic || vw.rows_ptr[kWords - 1] != magic) {
                    stress_errs.fetch_add(1);
                    return;
                }
                eng.ack_consumed(s, vw.seq);
            }
        });
    }
    for (auto& th : workers) th.join();
    EXPECT_EQ(stress_errs.load(), 0);

    eng.close();
    srv.close();

    // 7. Linux memfd_create + open_from_env() round-trip!
    strata::agx::ShmGrammarMaskPool msrv, meng;
    EXPECT_TRUE(msrv.create_memfd(4u, 4u, 1024u, /*inheritable_fd=*/false, err));
    const std::string fd_str = std::to_string(msrv.shm_fd());
    set_env_var("STRATA_SHM_GRAMMAR_MASK", "1");
    set_env_var("STRATA_SHM_GRAMMAR_MASK_FD", fd_str.c_str());
    strata::agx::reset_env_for_tests();
    EXPECT_TRUE(meng.open_from_env(1024u, err));
    EXPECT_EQ(meng.backend(), strata::agx::ShmGrammarMaskBackend::Memfd);
    EXPECT_EQ(meng.vocab_size(), 1024u);
    meng.close();
    msrv.close();
    set_env_var("STRATA_SHM_GRAMMAR_MASK", nullptr);
    set_env_var("STRATA_SHM_GRAMMAR_MASK_FD", nullptr);
    strata::agx::reset_env_for_tests();
#endif
}

void test_phase_b_batch_mqb_mkb_and_bm64_adapter() {
#if !defined(_WIN32)
    constexpr uint32_t kSlots = 8u;
    constexpr uint32_t kRows = 8u;
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kWords = 128u;

    strata::agx::ShmGrammarMaskPool srv, eng;
    std::string err;
    EXPECT_TRUE(srv.create_memfd(kSlots, kRows, kVocab, /*inheritable_fd=*/false, err));
    EXPECT_TRUE(eng.attach_fd(srv.shm_fd(), /*take_fd_ownership=*/false, /*as_engine=*/true, err));

    // Structural mock matching Bm64BatchSlotMaskView fields identically.
    struct MockBm64View {
        const uint32_t* rows_ptr = nullptr;
        int32_t num_rows = 0;
        int64_t words_per_row = 0;
        int64_t row_stride_words = 0;
    };

    // 1. Happy path: 8 slots x variable multi-row T=1..8 (draft_count=0..7) across Phase-B MQB/MKB exchange.
    std::vector<std::vector<int32_t>> drafts(kSlots);
    std::vector<strata::agx::ShmBatchSlotQuery> queries(kSlots);
    for (uint32_t s = 0; s < kSlots; ++s) {
        drafts[s].resize(s);
        for (uint32_t j = 0; j < s; ++j) drafts[s][j] = static_cast<int32_t>(100 + s * 10 + j);
        queries[s].slot = s;
        queries[s].req_gen = 5000ull + s;
        queries[s].draft_ids = (s > 0u) ? drafts[s].data() : nullptr;
        queries[s].draft_count = s;
    }

    std::string captured_mqb;
    std::vector<std::vector<uint32_t>> expected_masks(kSlots);
    auto send_cb = [&](const std::string& line) -> bool {
        captured_mqb = line;
        return line.rfind("MQB 1 8 ", 0) == 0;
    };
    auto recv_cb = [&](std::string& reply) -> bool {
        // Server reads CL1 queries written by engine and publishes T = 1 + draft_count (1..8) rows per slot.
        reply = "MKB 1 8";
        for (uint32_t s = 0; s < kSlots; ++s) {
            const auto* c = srv.slot_ctrl(s);
            if (c == nullptr || c->engine_req_gen != 5000ull + s || c->draft_count != s) return false;
            const uint32_t nrows = s + 1u;
            expected_masks[s].resize(nrows * kWords);
            for (size_t i = 0; i < expected_masks[s].size(); ++i) {
                expected_masks[s][i] = static_cast<uint32_t>((s << 20) ^ (i * 1315423911u) ^ 0x55AA33CCu);
            }
            uint64_t sq = 0;
            if (!srv.publish_slot(s, c->engine_req_gen, strata::agx::kShmMaskPhaseMasked,
                                  expected_masks[s].data(), nrows, nullptr, 0u, sq)) {
                return false;
            }
            reply += " " + std::to_string(s) + ":" + std::to_string(sq);
        }
        reply.push_back('\n');
        return true;
    };

    std::vector<strata::agx::ShmBatchSlotMaskResult> results;
    const bool ex_ok = strata::agx::shm_grammar_mask_exchange_batch_pool_agx(
        eng, 1u, queries.data(), queries.size(), send_cb, recv_cb, results, err);
    EXPECT_TRUE(ex_ok);
    EXPECT_EQ(results.size(), static_cast<size_t>(kSlots));
    if (ex_ok && results.size() == kSlots) {
        for (uint32_t s = 0; s < kSlots; ++s) {
            EXPECT_EQ(results[s].slot, s);
            EXPECT_EQ(results[s].req_gen, 5000ull + s);
            EXPECT_EQ(results[s].view.phase, strata::agx::kShmMaskPhaseMasked);
            EXPECT_EQ(results[s].view.num_rows, s + 1u);
            EXPECT_EQ(results[s].view.words_per_row, kWords);
            EXPECT_EQ(results[s].view.row_stride_bytes, kWords * 4u);
            EXPECT_EQ(std::memcmp(results[s].view.rows_ptr, expected_masks[s].data(),
                                  expected_masks[s].size() * sizeof(uint32_t)), 0);

            MockBm64View bv{};
            strata::agx::shm_grammar_fill_bm64_view_agx(results[s].view, bv);
            EXPECT_EQ(bv.rows_ptr, results[s].view.rows_ptr);
            EXPECT_EQ(bv.num_rows, static_cast<int32_t>(s + 1u));
            EXPECT_EQ(bv.words_per_row, static_cast<int64_t>(kWords));
            EXPECT_EQ(bv.row_stride_words, static_cast<int64_t>(kWords));
        }

        // Before ack, consumed_seq is still 0 (must stay 0 until H2D staging finishes!).
        EXPECT_EQ(eng.slot_ctrl(0u)->consumed_seq.load(), 0ull);
        strata::agx::shm_grammar_mask_ack_batch_pool_agx(eng, results);
        for (uint32_t s = 0; s < kSlots; ++s) {
            EXPECT_EQ(eng.slot_ctrl(s)->consumed_seq.load(), results[s].seq);
        }
    }

    // 2. Fail-closed: draft_count > 10 MUST be rejected before sending MQB.
    int32_t too_many[11]{};
    strata::agx::ShmBatchSlotQuery bad_q{};
    bad_q.slot = 0u;
    bad_q.req_gen = 6001ull;
    bad_q.draft_ids = too_many;
    bad_q.draft_count = 11u;
    bool sent_bad = false;
    EXPECT_TRUE(!strata::agx::shm_grammar_mask_exchange_batch_pool_agx(
        eng, 2u, &bad_q, 1u,
        [&](const std::string&) { sent_bad = true; return true; },
        [&](std::string&) { return false; },
        results, err));
    EXPECT_TRUE(!sent_bad);

    // 3. Fail-closed: ping-pong overflow (published_seq > consumed_seq + 1) rejected.
    uint64_t s_a = 0, s_b = 0;
    EXPECT_TRUE(srv.publish_slot(0u, 7001ull, strata::agx::kShmMaskPhaseFree, nullptr, 0u, nullptr, 0u, s_a));
    EXPECT_TRUE(srv.publish_slot(0u, 7002ull, strata::agx::kShmMaskPhaseFree, nullptr, 0u, nullptr, 0u, s_b));
    strata::agx::ShmBatchSlotQuery ovf_q{};
    ovf_q.slot = 0u;
    ovf_q.req_gen = 7003ull;
    EXPECT_TRUE(!strata::agx::shm_grammar_mask_exchange_batch_pool_agx(
        eng, 3u, &ovf_q, 1u,
        [&](const std::string&) { return true; },
        [&](std::string&) { return false; },
        results, err));
    eng.ack_consumed(0u, s_b);

    // 4. Fail-closed: stale req_gen published by peer rejected cleanly.
    strata::agx::ShmBatchSlotQuery stale_q{};
    stale_q.slot = 1u;
    stale_q.req_gen = 8001ull;
    EXPECT_TRUE(!strata::agx::shm_grammar_mask_exchange_batch_pool_agx(
        eng, 4u, &stale_q, 1u,
        [&](const std::string&) { return true; },
        [&](std::string& rep) {
            uint64_t sq = 0;
            if (!srv.publish_slot(1u, 9999ull, strata::agx::kShmMaskPhaseFree, nullptr, 0u, nullptr, 0u, sq)) return false;
            rep = "MKB 4 1 1:" + std::to_string(sq) + "\n";
            return true;
        },
        results, err));
    EXPECT_TRUE(results.empty());

    // 5. Adapter on PhaseFree clears view safely.
    strata::agx::ShmGrammarSlotView free_v{};
    free_v.phase = strata::agx::kShmMaskPhaseFree;
    MockBm64View bv_free{};
    bv_free.num_rows = 4;
    strata::agx::shm_grammar_fill_bm64_view_agx(free_v, bv_free);
    EXPECT_EQ(bv_free.rows_ptr, nullptr);
    EXPECT_EQ(bv_free.num_rows, 0);
    EXPECT_EQ(bv_free.words_per_row, 0);
    EXPECT_EQ(bv_free.row_stride_words, 0);

    eng.close();
    srv.close();
#endif
}

}  // namespace

int main() {
    test_abi_geometry_and_env_defaults();
    test_wire_codecs_mqs_mks_mqb_mkb();
    test_posix_shm_and_memfd_roundtrip();
    test_phase_b_batch_mqb_mkb_and_bm64_adapter();
    if (g_failures == 0) {
        std::printf("PASS: agx_shm_grammar_mask_test (all 4 suites passed)\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL: agx_shm_grammar_mask_test (%d failures)\n", g_failures);
    return 1;
}
