// engine/tests/program/test_disjoint_draft_scratch_and_microchunk.cpp
// Unit tests for disjoint GPU1 draft_kv setup and concurrent prefill micro-chunking (batch_read.hpp).
#include "strata/program/batch_read.hpp"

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
#endif

    if (g_fails == 0) {
        std::printf("test_disjoint_draft_scratch_and_microchunk: ALL PASSED\n");
        return 0;
    }
    std::printf("test_disjoint_draft_scratch_and_microchunk: %d FAILED\n", g_fails);
    return 1;
}
