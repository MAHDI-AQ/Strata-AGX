// Unit tests for zero-copy checkpoints and async park:
// - Immutable ConvCheckpointPayload + ConvCheckpointPayloadPool custom deleter (0 memcpy, 0 UAF)
// - Multi-threaded share/drop + split/merge parity
// - PinnedParkStagingRing + AsyncParkWorker + inflight_parks_ read-through + async victim drop
// - Pre-alloc base_dedup_len slicing + Phase C turn_k preservation
#include "strata/core/async_park_worker.hpp"
#include "strata/core/conversation_cache.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

namespace {

int g_fails = 0;
int g_checks = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

using namespace strata::core;

#ifdef STRATA_Q4_OPT
ConversationCheckpoint make_raw_4stage_ckpt(int32_t n_tok, uint8_t tag_byte, size_t gdn_bytes = 64 * 1024) {
    ConversationCheckpoint c;
    c.ids.resize(static_cast<size_t>(n_tok));
    for (int32_t i = 0; i < n_tok; ++i) c.ids[static_cast<size_t>(i)] = 100 + i;
    c.gdn.assign(gdn_bytes, tag_byte);
    c.ple.assign(1024, static_cast<uint8_t>(tag_byte + 1));
    c.tails.assign(512, static_cast<uint8_t>(tag_byte + 2));
    c.dead.assign(256, static_cast<uint8_t>(tag_byte + 3));
    c.block_pos.assign(64, static_cast<uint8_t>(tag_byte + 4));
    c.used = 7;
    c.stage_parts.resize(3);
    for (size_t k = 0; k < 3; ++k) {
        auto& p = c.stage_parts[k];
        p.ids = c.ids;
        p.gdn.assign(gdn_bytes, static_cast<uint8_t>(tag_byte + 10 + k));
        p.ple.assign(1024, static_cast<uint8_t>(tag_byte + 20 + k));
        p.tails.assign(512, static_cast<uint8_t>(tag_byte + 30 + k));
        p.dead.assign(256, static_cast<uint8_t>(tag_byte + 40 + k));
        p.block_pos.assign(64, static_cast<uint8_t>(tag_byte + 50 + k));
    }
    return c;
}

void test_payload_pool_and_zero_copy_sharing() {
    auto pool = std::make_shared<ConvCheckpointPayloadPool>(true, 16);
    ConversationCheckpoint raw = make_raw_4stage_ckpt(4096, 0x33, 128 * 1024);
    ConversationCheckpoint h0 = freeze_shared_checkpoint(std::move(raw), pool);

    check(h0.is_shared(), "frozen checkpoint is shared");
    check(h0.ids.size() == 4096 && h0.ids_view().size() == 4096, "stage 0 handle keeps exact ids");
    check(h0.gdn.empty() && h0.gdn_view().size() == 128 * 1024, "stage 0 owns zero raw gdn vector; view points to payload");
    check(h0.stage_parts.size() == 3, "stage_parts has 3 lightweight handles");
    for (size_t k = 0; k < 3; ++k) {
        check(h0.stage_parts[k].is_shared(), "stage part handle is shared");
        check(h0.stage_parts[k].ids.empty(), "stage part does NOT duplicate ids vector");
        check(h0.stage_parts[k].ids_view().size() == 4096, "stage part ids_view shares parent ids");
        check(h0.stage_parts[k].ids_view().data() == h0.shared_payload->ids_ref().data(),
              "stage part shares exact single shared_ids buffer");
    }

    // Simulate BYIELD + gave_back + ConversationCache copies: pointers must be identical (0 memcpy!).
    const uint8_t* p0_gdn = h0.gdn_view().data();
    const uint8_t* p2_gdn = h0.stage_parts[1].gdn_view().data();
    {
        ConversationCheckpoint h_byield = h0;
        ConversationCheckpoint h_slot = h0;
        h_byield.used = 99;
        h_slot.pinned = true;
        check(h_byield.gdn_view().data() == p0_gdn, "BYIELD copy shares exact stage 0 GDN pointer (0 memcpy)");
        check(h_slot.stage_parts[1].gdn_view().data() == p2_gdn, "slot copy shares exact stage 2 GDN pointer (0 memcpy)");
        check(h0.used == 7 && !h0.pinned, "mutable handle metadata stays isolated per handle");
        check(h0.shared_payload.use_count() == 3, "refcount == 3 across 3 handles");
        check(pool->recycle_count() == 0, "pool does NOT recycle while refcount > 0");
    }
    check(h0.shared_payload.use_count() == 1, "refcount drops back to 1 after siblings released");
    check(pool->recycle_count() == 0, "still not recycled at refcount == 1");

    // Split + merge round-trip stays 100% zero-copy.
    std::vector<ConversationCheckpoint> vec;
    vec.push_back(std::move(h0));
    auto sp = conversation_checkpoints_split(std::move(vec), 3);
    check(sp.stage0.size() == 1 && sp.parts.size() == 3 && sp.parts[1].size() == 1, "split preserves all stages");
    check(sp.stage0[0].gdn_view().data() == p0_gdn, "split stage 0 zero-copy");
    check(sp.parts[1][0].gdn_view().data() == p2_gdn, "split stage 2 zero-copy");

    std::vector<ConversationCheckpoint> merged;
    check(conversation_checkpoints_merge(std::move(sp), merged), "merge succeeds");
    check(merged.size() == 1 && merged[0].stage_parts.size() == 3, "merged structure restored");
    check(merged[0].gdn_view().data() == p0_gdn && merged[0].stage_parts[1].gdn_view().data() == p2_gdn,
          "merge preserves exact zero-copy pointers");

    // Final drop (1 -> 0) recycles all 4 stage payloads cleanly into pool!
    merged.clear();
    check(pool->recycle_count() == 4, "custom deleter recycled all 4 stage payloads on 1 -> 0 drop");
    check(pool->held() == 4, "pool holds 4 recycled hot buffers");

    // Next freeze reuses recycled buffers!
    ConversationCheckpoint raw2 = make_raw_4stage_ckpt(2048, 0x55, 64 * 1024);
    ConversationCheckpoint h2 = freeze_shared_checkpoint(std::move(raw2), pool);
    check(pool->reuse_hits() == 4, "next 4-stage checkpoint reused all 4 pooled slots");

    // Outliving pool destruction must be 100% UAF-free (weak_ptr fallback).
    pool.reset();
    check(h2.gdn_view().size() == 64 * 1024 && h2.gdn_view()[0] == 0x55, "handle remains valid after pool destroyed");
    h2 = ConversationCheckpoint{};
}

void test_multithread_shared_ckpt_stress() {
    auto pool = std::make_shared<ConvCheckpointPayloadPool>(true, 32);
    ConversationCheckpoint root = freeze_shared_checkpoint(make_raw_4stage_ckpt(1024, 0x7A, 32 * 1024), pool);
    std::atomic<int> bad{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&, t] {
            for (int it = 0; it < 200; ++it) {
                ConversationCheckpoint copy = root;
                copy.used = static_cast<uint64_t>(t * 1000 + it);
                if (copy.gdn_view()[0] != 0x7A || copy.stage_parts[2].gdn_view()[0] != static_cast<uint8_t>(0x7A + 12)) {
                    bad.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    check(bad.load() == 0, "8-thread concurrent copy/read/drop had 0 corruptions");
    check(root.shared_payload.use_count() == 1, "refcount returned to 1 cleanly after MT stress");
}

void test_async_park_worker_read_through_and_async_evict() {
    auto ring = std::make_shared<PinnedParkStagingRing>(2, 4096);
    {
        auto s1 = ring->acquire(2048);
        check(s1 != nullptr && s1->ptr != nullptr && s1->cap >= 4096, "staging ring acquired slot 1");
        std::memset(s1->ptr, 0xAB, 2048);
    }
    check(ring->free_count() == 1 && ring->alloc_count() == 1, "staging ring returned slot via RAII");
    {
        auto s2 = ring->acquire(1024);
        check(ring->reuse_count() == 1 && ring->alloc_count() == 1, "staging ring reused pre-allocated slot");
    }

    ConversationCache cache(size_t(16) << 20, 4);
    AsyncParkWorker worker;
    worker.start();
    cache.set_async_drop_sink([&](std::shared_ptr<SavedConversation> v) { worker.enqueue_drop(std::move(v)); });

    auto commit = [&](AsyncParkWorker::CompletedPark&& item) {
        (void) cache.put_shared(std::move(item.conv), item.held);
    };

    // Submit a deliberately delayed park (simulating slow host assembly) and immediately read-through!
    std::vector<int32_t> tok_a(512);
    for (size_t i = 0; i < tok_a.size(); ++i) tok_a[i] = static_cast<int32_t>(1000 + i);
    auto pool = std::make_shared<ConvCheckpointPayloadPool>(true, 8);
    ConversationCheckpoint turn_k_ck = freeze_shared_checkpoint(make_raw_4stage_ckpt(384, 0x11, 16 * 1024), pool);
    turn_k_ck.turn_k_preserved = true;

    worker.submit_park("sess-phase-c-0", tok_a, 384, 0, [&, tok_a, turn_k_ck]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        auto conv = std::make_shared<SavedConversation>();
        conv->nvme_key = "sess-phase-c-0";
        conv->live.ids = tok_a;
        conv->live.gdn.assign(16 * 1024, 0x22);
        conv->checkpoints.push_back(turn_k_ck);
        return conv;
    });

    check(worker.has_inflight_key("sess-phase-c-0"), "inflight_parks_ immediately tracks submitted park");
    const bool hit_rt = worker.wait_and_drain_key("sess-phase-c-0", commit);
    check(hit_rt && worker.read_through_hits() == 1, "Phase C immediate rehydrate hits inflight_parks_ read-through");
    auto found = cache.find_by_nvme_key("sess-phase-c-0");
    check(found != nullptr && found->live.ids.size() == 512, "committed conversation immediately visible after read-through");
    check(found->checkpoints.size() == 1 && found->checkpoints[0].turn_k_preserved &&
          found->checkpoints[0].ids_view().size() == 384, "turn_k checkpoint preserved inside ConversationCache");

    // Prefix read-through test
    std::vector<int32_t> tok_b(512);
    for (size_t i = 0; i < tok_b.size(); ++i) tok_b[i] = static_cast<int32_t>(5000 + i);
    worker.submit_park("sess-phase-c-1", tok_b, 400, 0, [&, tok_b]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        auto conv = std::make_shared<SavedConversation>();
        conv->nvme_key = "sess-phase-c-1";
        conv->live.ids = tok_b;
        conv->live.gdn.assign(16 * 1024, 0x33);
        return conv;
    });
    std::vector<int32_t> req_b = tok_b;
    req_b.push_back(9999);
    check(worker.wait_and_drain_prefix(req_b.data(), req_b.size(), 256, commit),
          "prefix read-through fences matching in-flight park");

    // Fill cache past slot cap (4) to verify victims route through async_drop_sink -> park_worker free_queue_
    for (int i = 2; i < 8; ++i) {
        auto c = std::make_shared<SavedConversation>();
        c->nvme_key = "evict-" + std::to_string(i);
        c->live.ids = {9000 + i, 9001 + i};
        c->live.gdn.assign(8192, static_cast<uint8_t>(i));
        (void) cache.put_shared(std::move(c));
    }
    check(worker.async_drop_count() >= 2, "evicted SavedConversations offloaded to async free_queue_");
    worker.drain_all(commit);
    worker.stop();
}

void test_prealloc_base_dedup_and_turn_k_keep_policy() {
    // 1. Verify select_kept_checkpoint_indices preserves turn_k_preserved even when keep_total == 2!
    std::vector<ConversationCheckpoint> cps(3);
    cps[0].ids.resize(1024);                        // root
    cps[1].ids.resize(4096);                        // middle unpinned
    cps[2].ids.resize(10000);                       // pre-<think> turn_k!
    cps[2].turn_k_preserved = true;
    const auto kept = select_kept_checkpoint_indices(cps, 2);
    bool has_root = false, has_turn_k = false;
    for (size_t idx : kept) {
        if (idx == 0) has_root = true;
        if (idx == 2) has_turn_k = true;
    }
    check(has_root && has_turn_k, "keep_total==2 retains BOTH root AND turn_k_preserved checkpoint");

    // 2. Verify ConversationCache::find_dedup_base + prepare_base_dedup_reuse pre-attaches [0..whole_toks)
    ConversationCache cache(size_t(32) << 20, 8);
    cache.set_ram_base_dedup_for_test(true);

    auto base = std::make_shared<SavedConversation>();
    base->is_immutable_base = true;
    base->nvme_key = "base-sys-4k";
    base->cvec = true;
    base->live.ids.resize(128);
    for (size_t i = 0; i < 128; ++i) base->live.ids[i] = static_cast<int32_t>(i + 1);
    base->kv.resize(1);
    auto& bk = base->kv[0];
    bk.format = 1; bk.cells = 128; bk.heads = 2; bk.head_dim = 64; bk.page_size = 4; bk.pooled_rows = 33; bk.idx_dim = 16;
    bk.k.resize(128 * 16);
    bk.v.resize(128 * 16);
    bk.k_scale.resize(128 * 4);
    bk.v_scale.resize(128 * 4);
    bk.pooled.resize(33 * 32);
    check(cache.put_shared(base), "immutable base admitted");

    std::vector<int32_t> child_ids(256);
    for (size_t i = 0; i < 128; ++i) child_ids[i] = static_cast<int32_t>(i + 1);
    for (size_t i = 128; i < 256; ++i) child_ids[i] = static_cast<int32_t>(5000 + i);
    auto found_base = cache.find_dedup_base(child_ids, true, 0);
    check(found_base.get() == base.get(), "find_dedup_base locates matching immutable base before alloc");

    int64_t whole_toks = 0;
    auto reuse = ConversationCache::prepare_base_dedup_reuse(found_base, child_ids, whole_toks);
    check(whole_toks == 128 && reuse.unchanged_tokens == 128, "prepare_base_dedup_reuse computes exact whole_toks");
    check(reuse.kv.size() == 1 && reuse.kv[0].k.has_shared_prefix() &&
          reuse.kv[0].k.shared_prefix_bytes() == 128 * 16 &&
          reuse.kv[0].k.private_size() == 0,
          "pre-attached base reuse holds shared prefix with 0 private bytes allocated");
}
#endif

}  // namespace

int main() {
#ifdef STRATA_Q4_OPT
    test_payload_pool_and_zero_copy_sharing();
    test_multithread_shared_ckpt_stress();
    test_async_park_worker_read_through_and_async_evict();
    test_prealloc_base_dedup_and_turn_k_keep_policy();

    // Regression 1: prepare_base_dedup_reuse respects true idx_block != page_size (no suffix over-attach)
    // and skips ck.pooled attachment when idx_block is unverified (0).
    {
        auto base = std::make_shared<SavedConversation>();
        base->live.ids.resize(256, 7);
        ConversationKv bkv;
        bkv.cells = 256;
        bkv.page_size = 16;
        bkv.idx_dim = 4;
        bkv.pooled_rows = 4;  // idx_block = 64 -> 256 / 64 = 4 rows (page_size=16 != idx_block=64!)
        bkv.k.resize(256 * 16);
        bkv.v.resize(256 * 16);
        bkv.pooled.resize(4 * 32);
        base->kv.push_back(std::move(bkv));

        std::vector<int32_t> child_ids(320, 7);
        int64_t whole_no_idx = 0;
        auto r0 = ConversationCache::prepare_base_dedup_reuse(base, child_ids, whole_no_idx, 0);
        check(whole_no_idx == 256, "base_dedup without idx_block aligns to page_size");
        check(r0.kv.size() == 1 && r0.kv[0].k.shared_prefix_bytes() == 256 * 16, "k prefix attached");
        check(r0.kv[0].pooled.shared_prefix_bytes() == 0, "unverified idx_block=0 skips pooled prefix attach");

        int64_t whole_idx64 = 0;
        auto r64 = ConversationCache::prepare_base_dedup_reuse(base, child_ids, whole_idx64, 64);
        check(whole_idx64 == 256, "base_dedup with idx_block=64 aligns to lcm(16,64)=64");
        check(r64.kv[0].pooled.shared_prefix_bytes() == 4 * 32, "verified idx_block=64 attaches exact 4 pooled rows");

        // Partial base (200 toks) with page_size=16, idx_block=64 -> lcm=64 -> whole_toks=192 -> 3 pooled rows (never 12!)
        auto base_partial = std::make_shared<SavedConversation>();
        base_partial->live.ids.resize(200, 7);
        ConversationKv pkv;
        pkv.cells = 200;
        pkv.page_size = 16;
        pkv.idx_dim = 4;
        pkv.pooled_rows = 4;  // ceil(200/64) = 4
        pkv.k.resize(200 * 16);
        pkv.v.resize(200 * 16);
        pkv.pooled.resize(4 * 32);
        base_partial->kv.push_back(std::move(pkv));
        int64_t whole_part = 0;
        auto rp = ConversationCache::prepare_base_dedup_reuse(base_partial, child_ids, whole_part, 64);
        check(whole_part == 192, "partial base aligns strictly to lcm(16,64)=192");
        check(rp.kv[0].pooled.shared_prefix_bytes() == 3 * 32, "pooled attaches strictly 3 complete rows (never diverged 4th row)");
    }

    // Regression 2: AsyncParkWorker::stop() clears inflight_by_key_ & jobs_ completely
    {
        AsyncParkWorker w;
        w.start();
        std::atomic<bool> gate{false};
        w.submit_park("k_stop_1", {1, 2, 3}, 0, 0, [&]() {
            while (!gate.load(std::memory_order_acquire)) std::this_thread::yield();
            return std::make_shared<SavedConversation>();
        });
        w.submit_park("k_stop_2", {4, 5, 6}, 0, 0, [&]() {
            return std::make_shared<SavedConversation>();
        });
        gate.store(true, std::memory_order_release);
        w.stop();
        check(!w.has_inflight_key("k_stop_1") && !w.has_inflight_key("k_stop_2"),
              "stop() clears inflight_by_key_ completely");
        check(w.inflight_count() == 0, "stop() clears inflight_parks_ completely");
    }

    // Regression 3: Frozen multi-stage checkpoint bytes() does not double-count stage-0 ids across stages
    {
        auto pool = std::make_shared<ConvCheckpointPayloadPool>(true, 8);
        ConversationCheckpoint raw;
        raw.ids.assign(1024, 42);
        raw.gdn.assign(4096, 1);
        for (int k = 0; k < 3; ++k) {
            ConversationCheckpoint p;
            p.gdn.assign(4096, static_cast<uint8_t>(k + 2));
            raw.stage_parts.push_back(std::move(p));
        }
        const size_t raw_b = raw.bytes();
        ConversationCheckpoint frozen = freeze_shared_checkpoint(std::move(raw), pool);
        const size_t frozen_b = frozen.bytes();
        check(frozen_b <= raw_b + 512, "frozen multi-stage checkpoint bytes() does not double-count ids");
    }

    // Regression 4: 4-stage frozen checkpoint with post-freeze turn_k_preserved=true + STRATA_CONV_PARK_KEEP_CKPTS=2
    // split -> select_kept_checkpoint_indices on all 4 stages -> merge MUST stay aligned (prevents L3004 restore crash).
    {
        auto pool = std::make_shared<ConvCheckpointPayloadPool>(true, 16);
        auto make_4stage = [&](size_t len, uint8_t tag) {
            ConversationCheckpoint raw;
            raw.ids.resize(len);
            for (size_t i = 0; i < len; ++i) raw.ids[i] = static_cast<int32_t>(i + 10);
            raw.gdn.assign(2048, tag);
            raw.ple.assign(64, tag);
            for (int k = 0; k < 3; ++k) {
                ConversationCheckpoint p;
                p.gdn.assign(2048, static_cast<uint8_t>(tag + k + 1));
                p.ple.assign(64, static_cast<uint8_t>(tag + k + 1));
                raw.stage_parts.push_back(std::move(p));
            }
            return freeze_shared_checkpoint(std::move(raw), pool);
        };
        std::vector<ConversationCheckpoint> checks;
        checks.push_back(make_4stage(2775, 11));  // root checkpoint (unpinned, turn_k_preserved=false)
        checks.push_back(make_4stage(9491, 22));  // turn_k checkpoint (initially frozen with turn_k_preserved=false)

        // Simulate async-park marking deepest checkpoint turn_k_preserved=true AFTER freeze!
        checks[1].turn_k_preserved = true;
        checks[1] = freeze_shared_checkpoint(std::move(checks[1]), pool);
        check(checks[1].stage_parts.size() == 3, "4-stage frozen checkpoint retains 3 stage_parts");
        for (size_t k = 0; k < 3; ++k) {
            check(checks[1].stage_parts[k].turn_k_preserved, "freeze_shared_checkpoint propagates turn_k_preserved to stage_parts");
        }

        // Also simulate root pinned mutation directly before split (without re-calling freeze)
        checks[0].pinned = true;
        auto split = conversation_checkpoints_split(std::move(checks), 3);
        check(split.stage0.size() == 2, "split stage0 has 2 checkpoints");

        // Prune stage0 and each stage_part independently under STRATA_CONV_PARK_KEEP_CKPTS=2
        SavedConversation saved;
        auto keep0 = select_kept_checkpoint_indices(split.stage0, 2);
        for (size_t idx : keep0) saved.checkpoints.push_back(split.stage0[idx]);
        saved.stage_images.resize(3);
        for (size_t k = 0; k < 3; ++k) {
            auto keepk = select_kept_checkpoint_indices(split.parts[k], 2);
            check(keepk.size() == keep0.size(), "every stage keeps identical checkpoint count under keep_ckpts=2");
            for (size_t idx : keepk) saved.stage_images[k].checkpoints.push_back(split.parts[k][idx]);
        }

        // Restore merge MUST succeed and expose checkpoint 9491 with all 3 stage_parts intact!
        ConversationCheckpointSplit mcs;
        mcs.stage0 = saved.checkpoints;
        for (const auto& si : saved.stage_images) mcs.parts.push_back(si.checkpoints);
        std::vector<ConversationCheckpoint> merged;
        check(conversation_checkpoints_merge(std::move(mcs), merged), "4-stage frozen checkpoint merge succeeds after keep_ckpts=2");
        check(merged.size() == 2, "merged checkpoint vector retains both root and turn_k checkpoints");
        check(merged[1].ids_view().size() == 9491 && merged[1].stage_parts.size() == 3,
              "merged turn_k=9491 checkpoint has all 3 stage_parts");
        for (size_t k = 0; k < 3; ++k) {
            check(merged[1].stage_parts[k].ids_view().size() == 9491 &&
                  merged[1].stage_parts[k].gdn_view().size() == 2048,
                  "merged stage_part exposes valid ids_view and gdn_view");
        }

        // Regression 5: BADMIT warm rewind when STRATA_WARM_DELTA_CKPT_MIN skips intermediate turn_k (9563 -> 9491)
        check(badmit_find_slot_rewind_ckpt(merged, 3, 9491, 64, 2048) == 9491,
              "BADMIT slot rewind exact match returns 9491");
        check(badmit_find_slot_rewind_ckpt(merged, 3, 9563, 65, 2048) == 9491,
              "BADMIT slot rewind rewinds skipped 9563 back to deepest valid checkpoint 9491");
        check(badmit_find_slot_rewind_ckpt(merged, 3, 9563, 2000, 2048) == 0,
              "BADMIT slot rewind rejects when rewound delta (72 + 2000) exceeds max_delta (2048)");
        check(badmit_find_saved_rewind_ckpt(saved, 3, 9563, 65, 2048) == 9491,
              "BADMIT parked SavedConversation rewind rewinds skipped 9563 back to 9491 across all 4 stages");
        check(badmit_find_saved_rewind_ckpt(saved, 3, 9563, 2000, 2048) == 0,
              "BADMIT parked SavedConversation rewind respects max_delta");
    }
#else
    check(true, "non-q4_lite CPU build smoke pass");
#endif
    if (g_fails == 0) {
        std::printf("PASS: zero_copy_async_park_test (%d checks)\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "FAIL: zero_copy_async_park_test (%d/%d failed)\n", g_fails, g_checks);
    return 1;
}
