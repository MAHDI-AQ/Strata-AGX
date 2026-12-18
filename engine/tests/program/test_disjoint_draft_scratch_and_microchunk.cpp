// engine/tests/program/test_disjoint_draft_scratch_and_microchunk.cpp
// Unit tests for disjoint GPU1 draft_kv setup and concurrent prefill micro-chunking (batch_read.hpp).
#include "strata/program/batch_read.hpp"
#include "strata/program/draft_kv_plan.hpp"

#include <cstdio>
#include <cstring>

using strata::program::concurrent_read_off;
using strata::program::ConcurrentReadSetup;
#ifdef STRATA_Q4_OPT
using strata::program::concurrent_prefill_micro_chunk;
using strata::program::disjoint_draft_scratch_bytes;
#endif

static int g_fails = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);          \
            ++g_fails;                                                        \
        }                                                                     \
    } while (0)

int main() {
    // 1. Default disjoint_draft_scratch=false still blocks split_mtp_batch (byte-identical default).
    {
        ConcurrentReadSetup s;
        s.split_mtp_batch = true;
        const char* why = concurrent_read_off(s);
        CHECK(why != nullptr && std::strcmp(why, "STRATA_SPLIT_MTP_BATCH") == 0);
    }

#ifdef STRATA_Q4_OPT
    // 2. STRATA_PREFILL_DISJOINT_DRAFT_SCRATCH=1 unlocks split_mtp_batch alongside STRATA_PIPED_CONCURRENT=1.
    {
        ConcurrentReadSetup s;
        s.split_mtp_batch = true;
        s.disjoint_draft_scratch = true;
        CHECK(concurrent_read_off(s) == nullptr);

        // Other hazards MUST still block concurrent read!
        s.prefill_help = true;
        CHECK(concurrent_read_off(s) != nullptr && std::strcmp(concurrent_read_off(s), "STRATA_PREFILL_HELP") == 0);
        s.prefill_help = false;
        s.fs_slots = true;
        CHECK(concurrent_read_off(s) != nullptr && std::strcmp(concurrent_read_off(s), "STRATA_FS_SLOTS") == 0);
        s.fs_slots = false;
        s.pcie_dma = true;
        CHECK(concurrent_read_off(s) != nullptr && std::strcmp(concurrent_read_off(s), "--pcie-mode dma") == 0);
    }

    // 3. Dynamic concurrent prefill micro-chunk budget (active_decodes >= 1; 0% solo regression).
    {
        // Solo prefill (active_decodes == 0): untouched at every KV horizon!
        CHECK(concurrent_prefill_micro_chunk(2048, 0, 4096) == 2048);
        CHECK(concurrent_prefill_micro_chunk(2048, 0, 131072) == 2048);
        CHECK(concurrent_prefill_micro_chunk(2048, 0, 327680) == 2048);
        CHECK(concurrent_prefill_micro_chunk(4096, 0, 524288) == 4096);

        // Active decode >= 1:
        // < 64K: unchanged
        CHECK(concurrent_prefill_micro_chunk(2048, 1, 65535) == 2048);
        // [64K, 192K): capped to 1024
        CHECK(concurrent_prefill_micro_chunk(2048, 1, 65536) == 1024);
        CHECK(concurrent_prefill_micro_chunk(4096, 1, 131072) == 1024);
        CHECK(concurrent_prefill_micro_chunk(2048, 15, 196607) == 1024);
        // >= 192K: capped to 512 (keeps QSA prompt_attn wave <= 8 ms)
        CHECK(concurrent_prefill_micro_chunk(2048, 1, 196608) == 512);
        CHECK(concurrent_prefill_micro_chunk(2048, 15, 327680) == 512);
        // Never grows base_chunk upward
        CHECK(concurrent_prefill_micro_chunk(512, 1, 131072) == 512);
        CHECK(concurrent_prefill_micro_chunk(256, 4, 327680) == 256);
    }

    // 4. GPU1 disjoint draft_kv scratch slab sizing (>= 24 MiB, strictly fits 64-row blk.40 peak + 8 MiB gs + 2 MiB ws).
    {
        // Qwen4 (N=2048, HC=4, LR=256, KV=512)
        const uint64_t qwen4_bytes = disjoint_draft_scratch_bytes(2048, 4, 256, 512, 64);
        CHECK(qwen4_bytes == (uint64_t(24) << 20));
        // Subtract gs (8 MiB) + ws (2 MiB) + metadata (< 16 KiB) -> remaining region MUST fit >= 64 rows!
        const uint64_t qwen4_per_row = 4ull * (2 * 2048 + 4 * 8192 + 256 + 4 + 2048 + 2 * 512 + 1) +
                                       2ull * (2048 + 2 * 8192 + 256 + 2048) + 64ull;
        const uint64_t qwen4_region = qwen4_bytes - (uint64_t(8) << 20) - (uint64_t(2) << 20) - 4096ull;
        CHECK((qwen4_region / qwen4_per_row) >= 64ull);

        // Wider Qwen3.8 geometry (N=2560, HC=4, LR=320, KV=512) scales cleanly above 24 MiB and still fits >= 64 rows!
        const uint64_t qwen38_bytes = disjoint_draft_scratch_bytes(2560, 4, 320, 512, 64);
        CHECK(qwen38_bytes > (uint64_t(24) << 20));
        const uint64_t qwen38_per_row = 4ull * (2 * 2560 + 4 * 10240 + 320 + 4 + 2560 + 2 * 512 + 1) +
                                        2ull * (2560 + 2 * 10240 + 320 + 2560) + 64ull;
        const uint64_t qwen38_gs = 2560ull * 2560ull * 2ull;
        const uint64_t qwen38_region = qwen38_bytes - ((qwen38_gs + 255ull) & ~255ull) - (uint64_t(2) << 20) - 8192ull;
        CHECK((qwen38_region / qwen38_per_row) >= 64ull);
    }

    // 5. Regression test for Blocker #5: disjoint draft scratch readiness gate blocks
    // STRATA_PIPED_CONCURRENT + STRATA_SPLIT_MTP_BATCH whenever boot prealloc failed / is unready.
    {
        int fake_prefill_inst = 0;
        const void* pf_ptr = static_cast<const void*>(&fake_prefill_inst);
        strata::program::set_prefill_disjoint_draft_scratch_ready(pf_ptr, false);
        CHECK(!strata::program::prefill_disjoint_draft_scratch_ready(pf_ptr));
        CHECK(!strata::program::prefill_disjoint_draft_scratch_ready(nullptr));

        ConcurrentReadSetup s;
        s.split_mtp_batch = true;
        s.disjoint_draft_scratch = strata::program::prefill_disjoint_draft_scratch_ready(pf_ptr);
        const char* why_unready = concurrent_read_off(s);
        CHECK(why_unready != nullptr && std::strcmp(why_unready, "STRATA_SPLIT_MTP_BATCH") == 0);

        strata::program::set_prefill_disjoint_draft_scratch_ready(pf_ptr, true);
        CHECK(strata::program::prefill_disjoint_draft_scratch_ready(pf_ptr));
        s.disjoint_draft_scratch = strata::program::prefill_disjoint_draft_scratch_ready(pf_ptr);
        CHECK(concurrent_read_off(s) == nullptr);

        strata::program::set_prefill_disjoint_draft_scratch_ready(pf_ptr, false);
        CHECK(!strata::program::prefill_disjoint_draft_scratch_ready(pf_ptr));
    }

    // 6. Cross-feature seam: Prefill::draft_kv ring+sink range planning preserves [0..sink_tokens)
    //    even when STRATA_SPLIT_MTP_BATCH=1 + STRATA_PREFILL_DISJOINT_DRAFT_SCRATCH=1 runs on >16K prompts.
    {
        using strata::program::draft_kv::plan_ring_sink_ranges;
        using strata::program::draft_kv::ring_batch_cap_rows;

        // 6a. 64K cold prompt chunk 0 (cell0=0, n=4096, first_needed=49152, sink=128):
        //     MUST preserve [0..128) and record skipped [128..4096).
        auto p = plan_ring_sink_ranges(0, 4096, 49152, true, 128);
        CHECK(p.n_ranges == 1);
        CHECK(p.ranges[0].begin == 0 && p.ranges[0].end == 128);
        CHECK(p.skipped_end_cell == 4096);

        // 6b. 64K cold prompt middle chunk (cell0=4096, n=4096, first_needed=49152, sink=128):
        //     No sink overlap, no tail overlap -> 0 ranges, skipped_end_cell=8192.
        p = plan_ring_sink_ranges(4096, 4096, 49152, true, 128);
        CHECK(p.n_ranges == 0);
        CHECK(p.skipped_end_cell == 8192);

        // 6c. 64K prompt boundary chunk (cell0=48128, n=4096, first_needed=49152, sink=128):
        //     Tail starts at local 1024 -> 1 range [1024, 4096), skipped_end_cell=49152.
        p = plan_ring_sink_ranges(48128, 4096, 49152, true, 128);
        CHECK(p.n_ranges == 1);
        CHECK(p.ranges[0].begin == 1024 && p.ranges[0].end == 4096);
        CHECK(p.skipped_end_cell == 49152);

        // 6d. Single 20K chunk (cell0=0, n=20000, first_needed=3616, sink=128):
        //     Disjoint sink [0, 128) + skipped_end_cell=3616 + tail [3616, 20000).
        p = plan_ring_sink_ranges(0, 20000, 3616, true, 128);
        CHECK(p.n_ranges == 2);
        CHECK(p.ranges[0].begin == 0 && p.ranges[0].end == 128);
        CHECK(p.ranges[1].begin == 3616 && p.ranges[1].end == 20000);
        CHECK(p.skipped_end_cell == 3616);

        // 6e. Short prompt where tail touches/overlaps sink (cell0=0, n=4096, first_needed=64, sink=128):
        //     Merged into one contiguous range [0, 4096), zero skipped gap.
        p = plan_ring_sink_ranges(0, 4096, 64, true, 128);
        CHECK(p.n_ranges == 1);
        CHECK(p.ranges[0].begin == 0 && p.ranges[0].end == 4096);
        CHECK(p.skipped_end_cell == -1);

        // 6f. Partial sink chunk (cell0=96, n=64, first_needed=49152, sink=128):
        //     Preserves [0, 32) (cells 96..128) and records skipped_end_cell=160.
        p = plan_ring_sink_ranges(96, 64, 49152, true, 128);
        CHECK(p.n_ranges == 1);
        CHECK(p.ranges[0].begin == 0 && p.ranges[0].end == 32);
        CHECK(p.skipped_end_cell == 160);

        // 6g. Ring/sink disabled (rs_on=false or sink=0): byte-identical baseline skip behavior.
        p = plan_ring_sink_ranges(0, 4096, 49152, false, 128);
        CHECK(p.n_ranges == 0 && p.skipped_end_cell == 4096);
        p = plan_ring_sink_ranges(0, 4096, 49152, true, 0);
        CHECK(p.n_ranges == 0 && p.skipped_end_cell == 4096);

        // 6h. Ring batch cap subtracts sink pages so one batch never collides on a rolling slot.
        //     16K ring (4096 slots, page_size=4) + 128-tok sink (32 pages): eff_slots=4064 -> ((4063*4)&~63)=16192.
        CHECK(ring_batch_cap_rows(4096, 4, true, 128) == 16192);
        CHECK(ring_batch_cap_rows(4096, 4, false, 128) == 16320);
        //     Small test ring (128 slots, page_size=4) + 128-tok sink (32 pages): eff_slots=96 -> ((95*4)&~63)=320.
        CHECK(ring_batch_cap_rows(128, 4, true, 128) == 320);
        //     Fail-closed underflow / zero or one rolling slot (must NEVER clamp up to 2!).
        CHECK(ring_batch_cap_rows(32, 4, true, 128) == 0);      // n_slots == sink_pages
        CHECK(ring_batch_cap_rows(16, 4, true, 128) == 0);      // n_slots < sink_pages
        CHECK(ring_batch_cap_rows(33, 4, true, 128) == 0);      // n_slots - sink_pages == 1
        CHECK(ring_batch_cap_rows(16, 64, true, 1024) == 0);    // page_size=64, n_slots == sink_pages
        CHECK(ring_batch_cap_rows(8, 64, true, 1024) == 0);     // page_size=64, n_slots < sink_pages
        CHECK(ring_batch_cap_rows(17, 64, true, 1024) == 0);    // page_size=64, n_slots - sink_pages == 1
        CHECK(ring_batch_cap_rows(18, 64, true, 1024) == 64);   // page_size=64, eff_slots == 2 -> 64
        //     Non-page-aligned rs_sink_tok uses ceiling division (65 tok @ page_size=64 -> 2 sink pages).
        CHECK(ring_batch_cap_rows(10, 64, true, 65) == 448);    // eff_slots=8 -> 7*64=448 (not 512!)
        CHECK(ring_batch_cap_rows(3, 64, true, 65) == 0);       // eff_slots=1 -> 0
        CHECK(ring_batch_cap_rows(4, 64, true, 65) == 64);      // eff_slots=2 -> 64
        CHECK(ring_batch_cap_rows(128, 4, true, 129) == 320);   // ceil(129/4)=33 -> eff=95 -> (94*4)&~63=320
    }
#endif

    if (g_fails == 0) {
        std::printf("test_disjoint_draft_scratch_and_microchunk: ALL PASSED\n");
        return 0;
    }
    std::printf("test_disjoint_draft_scratch_and_microchunk: %d FAILED\n", g_fails);
    return 1;
}
