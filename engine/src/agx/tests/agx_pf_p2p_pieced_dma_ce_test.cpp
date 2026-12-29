// engine/src/agx/tests/agx_pf_p2p_pieced_dma_ce_test.cpp
// Pure CPU unit tests for Early-Queued Pieced Hardware DMA Copy Engine P2P prefill handoff
// (`STRATA_PF_P2P_PIECED_DMA_CE=1`, default 0). Zero GPU required (`CUDA_VISIBLE_DEVICES=""`).

#include "strata/agx/env.hpp"
#include "strata/agx/pf_p2p_pieced_dma_ce.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

using namespace strata::agx;

int g_fail = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d] %s (%s)\n", __FILE__, __LINE__, (msg), #cond);      \
            ++g_fail;                                                                              \
        }                                                                                          \
    } while (0)

void set_env_str(const char* key, const char* val) {
#if defined(_WIN32)
    _putenv_s(key, val ? val : "");
#else
    if (val == nullptr || val[0] == '\0') unsetenv(key);
    else setenv(key, val, 1);
#endif
}

void test_env_default_strictly_off() {
    set_env_str("STRATA_PF_P2P_PIECED_DMA_CE", "");
    reset_env_for_tests();
    CHECK(!env().pf_p2p_pieced_dma_ce, "STRATA_PF_P2P_PIECED_DMA_CE must default OFF");
    CHECK(!global_pf_p2p_pieced_dma_ce_router().enabled(), "router defaults OFF");

    set_env_str("STRATA_PF_P2P_PIECED_DMA_CE", "1");
    reset_env_for_tests();
    CHECK(env().pf_p2p_pieced_dma_ce, "STRATA_PF_P2P_PIECED_DMA_CE=1 enables flag");
    CHECK(global_pf_p2p_pieced_dma_ce_router().enabled(), "router tracks env=1");

    set_env_str("STRATA_PF_P2P_PIECED_DMA_CE", "");
    reset_env_for_tests();
}

void test_pieced_plan_partition_and_alignment() {
    // 1. Disabled / no-P2P / capturing / below-crossover all fail closed.
    {
        const auto p0 = pf_p2p_compute_pieced_plan(false, true, false, 4096, 16384u, 4, true);
        CHECK(!p0.active && p0.num_pieces == 0, "disabled plan stays inactive");
        const auto p1 = pf_p2p_compute_pieced_plan(true, false, false, 4096, 16384u, 4, true);
        CHECK(!p1.active, "non-P2P hop fails closed");
        const auto p2 = pf_p2p_compute_pieced_plan(true, true, true, 4096, 16384u, 4, true);
        CHECK(!p2.active, "capturing stream fails closed");
        const auto p3 = pf_p2p_compute_pieced_plan(true, true, false, 2, 16384u, 4, true);
        CHECK(!p3.active, "32 KiB < 64 KiB crossover stays inline");
    }

    // 2. Full 4096-token BF16 chunk (4096 x 8192 x 2 = 64 MiB): 4 exact 16 MiB pieces, early-queued!
    {
        const size_t row_bytes = 8192u * 2u;  // 16 KiB/row BF16
        const auto p = pf_p2p_compute_pieced_plan(true, true, false, 4096, row_bytes, 4, true);
        CHECK(p.active && p.can_early_enqueue, "4096-tok BF16 preallocated early-enqueues");
        CHECK(p.num_pieces == 4, "4096-tok splits into 4 pieces");
        CHECK(p.total_bytes == 4096u * row_bytes, "total bytes exact 64 MiB");
        int64_t sum_rows = 0;
        size_t sum_bytes = 0;
        for (int i = 0; i < p.num_pieces; ++i) {
            const auto& r = p.pieces[static_cast<size_t>(i)];
            CHECK(r.row_begin == sum_rows, "piece row_begin contiguous");
            CHECK(r.byte_offset == sum_bytes, "piece byte_offset contiguous");
            CHECK(r.num_rows == 1024, "each piece is 1024 rows");
            CHECK(r.byte_len == 16u * 1024u * 1024u, "each piece is 16 MiB");
            sum_rows += r.num_rows;
            sum_bytes += r.byte_len;
        }
        CHECK(sum_rows == 4096 && sum_bytes == p.total_bytes, "exact coverage of 4096 rows");
    }

    // 3. Odd prime token count (T=1337, BF16 16 KiB/row): exact partition with zero dropped/overlapping rows!
    {
        const size_t row_bytes = 16384u;
        const auto p = pf_p2p_compute_pieced_plan(true, true, false, 1337, row_bytes, 4, false);
        CHECK(p.active && !p.can_early_enqueue, "unallocated chunk defers to finish_agx");
        CHECK(p.num_pieces == 4, "1337 rows >= 256 splits into 4 pieces");
        int64_t cur_row = 0;
        size_t cur_off = 0;
        for (int i = 0; i < p.num_pieces; ++i) {
            const auto& r = p.pieces[static_cast<size_t>(i)];
            CHECK(r.row_begin == cur_row, "odd-T row_begin contiguous");
            CHECK(r.byte_offset == cur_off, "odd-T byte_offset contiguous");
            CHECK(r.byte_len == static_cast<size_t>(r.num_rows) * row_bytes, "odd-T byte_len exact");
            CHECK(r.byte_len >= kPfP2pPiecedMinSliceBytes, "odd-T piece >= 64 KiB");
            cur_row += r.num_rows;
            cur_off += r.byte_len;
        }
        CHECK(cur_row == 1337 && cur_off == 1337u * row_bytes, "odd-T exact full coverage");
    }

    // 4. Medium token count below kPfP2pPiecedMinTokens (T=128, 16 KiB/row = 2 MiB): single piece!
    {
        const auto p = pf_p2p_compute_pieced_plan(true, true, false, 128, 16384u, 4, true);
        CHECK(p.active && p.num_pieces == 1, "T=128 < 256 emits 1 contiguous piece");
        CHECK(p.pieces[0].row_begin == 0 && p.pieces[0].num_rows == 128, "T=128 exact range");
    }

    // 5. Small per-row width causing piece-count halving (T=256, row_bytes=512 -> 128 KiB total -> 2 pieces of 64 KiB!)
    {
        const auto p = pf_p2p_compute_pieced_plan(true, true, false, 256, 512u, 4, true);
        CHECK(p.active && p.num_pieces == 2, "128 KiB halves 4 -> 2 pieces to keep each >= 64 KiB");
        CHECK(p.pieces[0].byte_len == 65536u && p.pieces[1].byte_len == 65536u, "each piece exactly 64 KiB");
    }

    // 6. Clamping requested_pieces > kPfP2pPiecedMaxPieces (16 -> 8).
    {
        const auto p = pf_p2p_compute_pieced_plan(true, true, false, 4096, 16384u, 16, true);
        CHECK(p.active && p.num_pieces == kPfP2pPiecedMaxPieces, "requested_pieces clamped to max=8");
    }
}

void test_router_host_guards_and_stats() {
    PfP2pPiecedDmaCeRouter r;
    r.set_override_for_tests(0);
    CHECK(!r.enabled(), "override 0 disables router");
    r.set_override_for_tests(1);
    CHECK(r.enabled(), "override 1 enables router");

    // Invalid GPU index & null pointers fail closed cleanly with stats increment.
    std::string err;
    int pieces = 99;
    CHECK(!r.enqueue_pieced_p2p_async(-1, 0, nullptr, nullptr, 1024, 16384u, 4,
                                      nullptr, nullptr, nullptr, 0, nullptr, true, pieces, err),
          "invalid src_dev fails closed");
    CHECK(pieces == 0, "out_pieces_issued zeroed on failure");
    CHECK(r.stats().fallbacks == 1u, "fallback counter incremented");
    // Same-device D2D MUST be rejected fail-closed (`allow_same_dev_d2d=false`).
    int dummy_src = 0, dummy_dst = 0, dummy_ev = 0;
    int issued_same = -1;
    std::string err_same;
    const bool ok_same = r.enqueue_pieced_p2p_async(
        0, 0, &dummy_src, &dummy_dst, 4096, 16384u, 4,
        nullptr, nullptr, nullptr, 0, &dummy_ev, true, issued_same, err_same);
    CHECK(!ok_same && issued_same == 0, "same-device src_dev==dst_dev rejected fail-closed");
    CHECK(r.stats().fallbacks == 2u, "same-device rejection increments fallback counter");
    r.reset_stats();
    CHECK(r.stats().fallbacks == 0u, "reset_stats clears counters");
    r.shutdown();
}

}  // namespace

int main() {
    test_env_default_strictly_off();
    test_pieced_plan_partition_and_alignment();
    test_router_host_guards_and_stats();

    if (g_fail != 0) {
        std::fprintf(stderr, "agx_pf_p2p_pieced_dma_ce_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("agx_pf_p2p_pieced_dma_ce_test: ALL PASS\n");
    return 0;
}
