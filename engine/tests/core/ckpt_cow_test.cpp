// tests/core/ckpt_cow_test.cpp - standalone CPU unit tests for STRATA_CKPT_COW=1 (header-only, no GPU).
#include "strata/core/ckpt_cow.hpp"
#include "strata/core/conversation_cache.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(cond)                                                                                    \
    do {                                                                                               \
        if (!(cond)) {                                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                       \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

using strata::core::ConversationCheckpoint;
using strata::core::ckpt_block_pos;
using strata::core::ckpt_cow_parse;
using strata::core::ckpt_dead;
using strata::core::ckpt_freeze_shared;
using strata::core::ckpt_gdn;
using strata::core::ckpt_is_shared;
using strata::core::ckpt_ple;
using strata::core::ckpt_reset_shared;
using strata::core::ckpt_tails;

static ConversationCheckpoint make_ckpt(uint8_t seed, size_t n_gdn = 4096) {
    ConversationCheckpoint c;
    c.ids = {10, 20, 30, 40};
    c.used = 7;
    c.pinned = true;
    c.dev_tag = 42;
    c.gdn.resize(n_gdn);
    for (size_t i = 0; i < n_gdn; ++i) c.gdn[i] = (uint8_t) ((seed + i) & 0xFFu);
    c.ple = {seed, (uint8_t) (seed + 1)};
    c.tails = {(uint8_t) (seed + 2), (uint8_t) (seed + 3), (uint8_t) (seed + 4)};
    c.dead = {(uint8_t) (seed + 5)};
    c.block_pos = {(uint8_t) (seed + 6), (uint8_t) (seed + 7), 0, 0};
    return c;
}

static void test_strict_env_parser() {
    CHECK(!ckpt_cow_parse(nullptr));
    CHECK(!ckpt_cow_parse(""));
    CHECK(!ckpt_cow_parse("0"));
    CHECK(!ckpt_cow_parse("2"));
    CHECK(!ckpt_cow_parse("true"));
    CHECK(!ckpt_cow_parse("10"));
    CHECK(!ckpt_cow_parse(" 1"));
    CHECK(!ckpt_cow_parse("1 "));
    CHECK(ckpt_cow_parse("1"));
}

static void test_default_off_unfrozen_identity() {
    ConversationCheckpoint a = make_ckpt(0x11);
    CHECK(!ckpt_is_shared(a));
    const uint8_t* p_a = ckpt_gdn(a).data();
    ConversationCheckpoint b = a;
    CHECK(!ckpt_is_shared(b));
    CHECK(ckpt_gdn(b).data() != p_a);   // legacy deep copy when not frozen
    CHECK(ckpt_gdn(a) == ckpt_gdn(b));
    CHECK(a.bytes() == b.bytes());
}

static void test_freeze_zero_copy_and_immutability() {
    ConversationCheckpoint orig = make_ckpt(0x37, 8192);
    const uint8_t* raw_gdn = orig.gdn.data();
    const uint8_t* raw_ple = orig.ple.data();
    const size_t expected_bytes = orig.bytes();

    // Freeze moves vectors into shared_payload with zero memcpy!
    ckpt_freeze_shared(orig);
    CHECK(ckpt_is_shared(orig));
    CHECK(orig.gdn.empty() && orig.ple.empty() && orig.tails.empty() && orig.dead.empty() && orig.block_pos.empty());
    CHECK(ckpt_gdn(orig).data() == raw_gdn);
    CHECK(ckpt_ple(orig).data() == raw_ple);
    CHECK(ckpt_gdn(orig).size() == 8192);
    CHECK(orig.shared_payload.use_count() == 1);
    CHECK(orig.bytes() >= expected_bytes);

    // 32 slots copying orig share the exact same backing pointer (0 bytes copied)!
    std::vector<ConversationCheckpoint> slots;
    slots.reserve(32);
    for (int s = 0; s < 32; ++s) slots.push_back(orig);
    CHECK(orig.shared_payload.use_count() == 33);
    for (int s = 0; s < 32; ++s) {
        CHECK(ckpt_is_shared(slots[(size_t) s]));
        CHECK(ckpt_gdn(slots[(size_t) s]).data() == raw_gdn);
        CHECK(ckpt_ple(slots[(size_t) s]).data() == raw_ple);
        CHECK(ckpt_tails(slots[(size_t) s]).size() == 3);
        CHECK(ckpt_dead(slots[(size_t) s]).size() == 1);
        CHECK(ckpt_block_pos(slots[(size_t) s]).size() == 4);
        CHECK(slots[(size_t) s].dev_tag == 42);
        CHECK(slots[(size_t) s].pinned);
    }

    // Reusing one checkpoint via ckpt_reset_shared + overwrite NEVER mutates any other slot!
    ConversationCheckpoint reused = slots[0];
    CHECK(orig.shared_payload.use_count() == 34);
    ckpt_reset_shared(reused);
    CHECK(!ckpt_is_shared(reused));
    CHECK(orig.shared_payload.use_count() == 33);
    reused.gdn.assign(8192, 0xAA);
    CHECK(ckpt_gdn(reused)[0] == 0xAA);
    CHECK(ckpt_gdn(slots[1])[0] == 0x37);   // untouched!
    CHECK(ckpt_gdn(orig)[0] == 0x37);

    // Idempotent second freeze on already-shared checkpoint and empty checkpoint.
    ckpt_freeze_shared(orig);
    CHECK(ckpt_gdn(orig).data() == raw_gdn);
    ConversationCheckpoint empty;
    ckpt_freeze_shared(empty);
    CHECK(!ckpt_is_shared(empty));
}

static void test_recursive_stage_parts() {
    ConversationCheckpoint root = make_ckpt(0x55, 1024);
    root.stage_parts.push_back(make_ckpt(0x66, 512));
    root.stage_parts.push_back(make_ckpt(0x77, 256));
    const uint8_t* p0 = root.stage_parts[0].gdn.data();
    const uint8_t* p1 = root.stage_parts[1].gdn.data();

    ckpt_freeze_shared(root);
    CHECK(ckpt_is_shared(root));
    CHECK(ckpt_is_shared(root.stage_parts[0]));
    CHECK(ckpt_is_shared(root.stage_parts[1]));
    CHECK(ckpt_gdn(root.stage_parts[0]).data() == p0);
    CHECK(ckpt_gdn(root.stage_parts[1]).data() == p1);

    ConversationCheckpoint copy = root;
    CHECK(copy.stage_parts.size() == 2);
    CHECK(ckpt_gdn(copy.stage_parts[0]).data() == p0);
    CHECK(ckpt_gdn(copy.stage_parts[1]).data() == p1);
    CHECK(root.stage_parts[0].shared_payload.use_count() == 2);

    ckpt_reset_shared(copy);
    CHECK(!ckpt_is_shared(copy));
    CHECK(!ckpt_is_shared(copy.stage_parts[0]));
    CHECK(root.stage_parts[0].shared_payload.use_count() == 1);

    // Multi-GPU layer-split round trip (conversation_checkpoints_split -> conversation_checkpoints_merge)
    // MUST preserve frozen stage_parts shared_payload without dropping or copying bytes!
    std::vector<ConversationCheckpoint> checks;
    checks.push_back(root);
    auto split = strata::core::conversation_checkpoints_split(std::move(checks), 2);
    CHECK(split.stage0.size() == 1);
    CHECK(split.parts.size() == 2 && split.parts[0].size() == 1 && split.parts[1].size() == 1);
    CHECK(ckpt_is_shared(split.stage0[0]));
    CHECK(ckpt_is_shared(split.parts[0][0]));
    CHECK(ckpt_is_shared(split.parts[1][0]));
    CHECK(ckpt_gdn(split.parts[0][0]).data() == p0);
    CHECK(ckpt_gdn(split.parts[1][0]).data() == p1);

    std::vector<ConversationCheckpoint> merged;
    CHECK(strata::core::conversation_checkpoints_merge(std::move(split), merged));
    CHECK(merged.size() == 1 && merged[0].stage_parts.size() == 2);
    CHECK(ckpt_gdn(merged[0].stage_parts[0]).data() == p0);
    CHECK(ckpt_gdn(merged[0].stage_parts[1]).data() == p1);
    CHECK(ckpt_gdn(merged[0].stage_parts[0])[0] == 0x66);
    CHECK(ckpt_gdn(merged[0].stage_parts[1])[0] == 0x77);
}

static void test_join_before_freeze_ordering_and_no_zombie() {
    // Simulate a 4-stage pipeline checkpoint (stage 0 + 3 stage_parts) with in-flight D2H copies.
    // Every stage's join MUST execute strictly BEFORE ckpt_freeze_shared moves its vectors into
    // shared_payload, so async D2H bytes written up to join completion land in the immutable payload.
    ConversationCheckpoint root = make_ckpt(0x10, 512);
    root.stage_parts.push_back(make_ckpt(0x20, 256));
    root.stage_parts.push_back(make_ckpt(0x30, 256));
    root.stage_parts.push_back(make_ckpt(0x40, 256));

    const uint8_t* ptrs[4] = {
        root.gdn.data(),
        root.stage_parts[0].gdn.data(),
        root.stage_parts[1].gdn.data(),
        root.stage_parts[2].gdn.data(),
    };
    std::vector<const uint8_t*> joined_ptrs;

    // 1. Simulate park_ring multi-stage join strictly before ckpt_join_and_freeze_shared.
    std::vector<const uint8_t*> ring_joined_ptrs;
    auto fake_park_ring_join = [&](ConversationCheckpoint& ck) {
        CHECK(!ck.shared_payload);
        CHECK(!ck.gdn.empty());
        ring_joined_ptrs.push_back(ck.gdn.data());
        ck.gdn[0] = 0xE0;   // final async D2H byte landing on ring join
        for (size_t i = 0; i < ck.stage_parts.size(); ++i) {
            auto& p = ck.stage_parts[i];
            CHECK(!p.shared_payload);
            CHECK(!p.gdn.empty());
            ring_joined_ptrs.push_back(p.gdn.data());
            p.gdn[0] = (uint8_t) (0xE1 + i);
        }
    };
    fake_park_ring_join(root);

    // 2. Join upstream async D2H and freeze strictly afterward.
    strata::core::ckpt_join_and_freeze_shared(root, [&](ConversationCheckpoint& part) {
        CHECK(!part.shared_payload);
        CHECK(!part.gdn.empty());
        joined_ptrs.push_back(part.gdn.data());
        part.gdn[1] = 0xFE;   // byte finalized during conversation_checkpoint_join
    });

    CHECK(ring_joined_ptrs.size() == 4);
    CHECK(joined_ptrs.size() == 4);
    for (int i = 0; i < 4; ++i) {
        CHECK(ring_joined_ptrs[(size_t) i] == ptrs[i]);
        CHECK(joined_ptrs[(size_t) i] == ptrs[i]);
    }
    CHECK(ckpt_is_shared(root));
    CHECK(ckpt_gdn(root).data() == ptrs[0]);
    CHECK(ckpt_gdn(root)[0] == 0xE0 && ckpt_gdn(root)[1] == 0xFE);
    for (size_t i = 0; i < 3; ++i) {
        CHECK(ckpt_is_shared(root.stage_parts[i]));
        CHECK(ckpt_gdn(root.stage_parts[i]).data() == ptrs[i + 1]);
        CHECK(ckpt_gdn(root.stage_parts[i])[0] == (uint8_t) (0xE1 + i));
        CHECK(ckpt_gdn(root.stage_parts[i])[1] == 0xFE);
    }

    // 3. O(1) copy into slot checks leaves NO moved-from zombie in main `checks`.
    std::vector<ConversationCheckpoint> main_checks;
    main_checks.push_back(root);
    std::vector<ConversationCheckpoint> slot_checks;
    slot_checks.push_back(main_checks[0]);
    CHECK(!main_checks[0].ids.empty());
    CHECK(main_checks[0].ids == slot_checks[0].ids);
    CHECK(ckpt_gdn(main_checks[0]).data() == ptrs[0]);
    CHECK(ckpt_gdn(slot_checks[0]).data() == ptrs[0]);
    CHECK(main_checks[0].shared_payload.use_count() == 3);   // root + main_checks[0] + slot_checks[0]

    // 4. Second call on already-frozen checkpoint does NOT re-join already-frozen stages.
    size_t extra_joins = 0;
    strata::core::ckpt_join_and_freeze_shared(main_checks[0], [&](ConversationCheckpoint&) {
        ++extra_joins;
    });
    CHECK(extra_joins == 0);
}

static void test_self_prefix_park_elision_predicate() {
    struct FakeSlot {
        bool active = false;
        bool cached = true;
        bool tainted = false;
        bool img = false;
        bool cvec = true;
        std::vector<int32_t> ids;
    };

    const std::vector<int32_t> target = {1, 2, 3, 4, 5, 6};
    auto no_richer = [](const FakeSlot&) { return false; };
    auto has_richer = [](const FakeSlot&) { return true; };

    FakeSlot sl;
    sl.ids = {1, 2, 3, 4};
    CHECK(strata::core::ckpt_can_elide_self_prefix_park(sl, target, false, true, no_richer));

    // Exact-length match is also a valid self-prefix.
    FakeSlot exact = sl;
    exact.ids = target;
    CHECK(strata::core::ckpt_can_elide_self_prefix_park(exact, target, false, true, no_richer));

    // Every negative guard MUST disable elision.
    { FakeSlot s = sl; s.active = true; CHECK(!strata::core::ckpt_can_elide_self_prefix_park(s, target, false, true, no_richer)); }
    { FakeSlot s = sl; s.cached = false; CHECK(!strata::core::ckpt_can_elide_self_prefix_park(s, target, false, true, no_richer)); }
    { FakeSlot s = sl; s.tainted = true; CHECK(!strata::core::ckpt_can_elide_self_prefix_park(s, target, false, true, no_richer)); }
    { FakeSlot s = sl; s.img = true; CHECK(!strata::core::ckpt_can_elide_self_prefix_park(s, target, false, true, no_richer)); }
    CHECK(!strata::core::ckpt_can_elide_self_prefix_park(sl, target, true, true, no_richer));
    CHECK(!strata::core::ckpt_can_elide_self_prefix_park(sl, target, false, false, no_richer));
    { FakeSlot s = sl; s.ids.clear(); CHECK(!strata::core::ckpt_can_elide_self_prefix_park(s, target, false, true, no_richer)); }
    { FakeSlot s = sl; s.ids = {1, 2, 3, 4, 5, 6, 7}; CHECK(!strata::core::ckpt_can_elide_self_prefix_park(s, target, false, true, no_richer)); }
    { FakeSlot s = sl; s.ids = {1, 2, 99, 4}; CHECK(!strata::core::ckpt_can_elide_self_prefix_park(s, target, false, true, no_richer)); }
    CHECK(!strata::core::ckpt_can_elide_self_prefix_park(sl, target, false, true, has_richer));
}

static void test_decompress_l2_gdn_preserves_cow_fields() {
#ifdef STRATA_AGX_EXT
    strata::core::SavedConversation img;
    ConversationCheckpoint orig = make_ckpt(0x42, 4096);
    const std::vector<uint8_t> expected_gdn = orig.gdn;
    const std::vector<uint8_t> expected_ple = orig.ple;
    const std::vector<uint8_t> expected_tails = orig.tails;
    const std::vector<uint8_t> expected_dead = orig.dead;
    const std::vector<uint8_t> expected_bpos = orig.block_pos;

    std::vector<uint8_t> comp;
    std::string err;
    CHECK(strata::core::gdn_l2_compress_raw_bytes(
        orig.gdn.data(), orig.gdn.size(), comp, err, 1));
    orig.gdn = std::move(comp);
    orig.gdn_l2_compressed = true;
    orig.gdn_uncompressed_bytes = expected_gdn.size();
    ckpt_freeze_shared(orig);
    CHECK(ckpt_is_shared(orig));
    CHECK(orig.ple.empty() && orig.tails.empty() && orig.dead.empty() && orig.block_pos.empty());

    img.live = orig;
    CHECK(strata::core::decompress_l2_gdn_fail_closed(img, err));
    CHECK(!img.live.gdn_l2_compressed);
    CHECK(!ckpt_is_shared(img.live));
    CHECK(img.live.gdn == expected_gdn);
    CHECK(img.live.ple == expected_ple);
    CHECK(img.live.tails == expected_tails);
    CHECK(img.live.dead == expected_dead);
    CHECK(img.live.block_pos == expected_bpos);
    // Original frozen sibling must remain untouched.
    CHECK(ckpt_is_shared(orig));
    CHECK(ckpt_ple(orig) == expected_ple);
#endif
}

int main() {
    test_strict_env_parser();
    test_default_off_unfrozen_identity();
    test_freeze_zero_copy_and_immutability();
    test_recursive_stage_parts();
    test_join_before_freeze_ordering_and_no_zombie();
    test_self_prefix_park_elision_predicate();
    test_decompress_l2_gdn_preserves_cow_fields();
    std::printf("ckpt_cow_test: ALL PASS\n");
    return 0;
}
