#include <algorithm>
// src/program/conv_cache_test.cpp - the conversation cache's retention policy: the shared root survives,
// the leaves rotate by least recent use.
//
// The scenarios, in the serve loop's terms (generate.cpp): checkpoints are a prefix chain - stamps[0] is
// the root, the deepest point every request so far has shared (the end of the system prompt, in practice).
// A stamp advances on creation, when a new checkpoint lands on an existing length, and when a request
// mounts through the checkpoint.
//
//   1. one conversation over its budget: the oldest leaf leaves - with fresh stamps in creation order this
//      is exactly the previous first-in-first-out behaviour;
//   2. the root survives arbitrarily many newer checkpoints however old its stamp is;
//   3. a mount advances a checkpoint's stamp and the rotation then takes a different leaf;
//   4. a one-slot budget has no room for root and leaf, so the pin is off and the oldest leaves (the
//      newest point stays, as before);
//   5. the policy is pure: the same stamps, the same victim.
#include "strata/program/conv_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using strata::program::conv_cache::eviction_victim;
using strata::program::conv_cache::restore_fits;
using strata::program::conv_cache::rewind_keep;
using strata::program::conv_cache::spread_victim;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

// a conversation of `turns` turns of `turn` tokens each after a `root`-token system prompt, a checkpoint at every turn's
// end and at most `cap` kept; returns how many tokens a request whose prompt differs `back` tokens before the end reuses
int64_t reuse_after_edit(bool spread, int64_t root, int64_t turn, int turns, int64_t cap, int64_t back) {
    std::vector<int64_t> lens = {root};
    std::vector<uint64_t> stamps = {1};
    for (int t = 1; t <= turns; ++t) {
        lens.push_back(root + t * turn);
        stamps.push_back(uint64_t(t + 1));
        while ((int64_t) lens.size() > cap) {
            const size_t v = spread ? spread_victim(lens.data(), stamps.data(), lens.size(), cap, nullptr, nullptr)
                                    : eviction_victim(stamps.data(), stamps.size(), cap);
            lens.erase(lens.begin() + (std::ptrdiff_t) v);
            stamps.erase(stamps.begin() + (std::ptrdiff_t) v);
        }
    }
    const int64_t edit = lens.back() - back;
    int64_t reuse = 0;
    for (int64_t l : lens)
        if (l <= edit) reuse = l;
    return reuse;
}

int main() {
    std::printf("conv_cache_test\n");
    {   // --prompt-cache-spread: 200 turns of 1,000 tokens after a 9,525-token system prompt, 6 checkpoints
        const int64_t end = 9525 + 200 * 1000;
        const int64_t lru6 = reuse_after_edit(false, 9525, 1000, 200, 6, 6000);
        const int64_t spread6 = reuse_after_edit(true, 9525, 1000, 200, 6, 6000);
        std::printf("  an edit 6K before the end: least recent use reuses %lld, spread %lld of %lld\n", (long long) lru6,
                    (long long) spread6, (long long) end);
        check(lru6 == 9525, "least recent use: an edit 6K back falls through to the root");
        check(end - spread6 < 4 * 6000, "spread: an edit 6K back reads less than 24K again");
        const int64_t spread42 = reuse_after_edit(true, 9525, 1000, 200, 6, 42000);
        check(end - spread42 < 4 * 42000, "spread: an edit 42K back reads less than 168K again");
        check(reuse_after_edit(true, 9525, 1000, 200, 6, 500) == end - 1000, "spread: the turn before is still kept");
    }
    {
        const std::vector<int64_t> lens = {100, 200, 300, 400};
        const std::vector<uint64_t> stamps = {1, 2, 3, 4};
        const bool pinned[] = {false, true, true, false};
        check(spread_victim(lens.data(), stamps.data(), 4, 3, nullptr, pinned) ==
                  eviction_victim(stamps.data(), 4, 3, nullptr, pinned),
              "spread: every candidate pinned - the plain policy");
        check(spread_victim(lens.data(), stamps.data(), 2, 1, nullptr, nullptr) == 0,
              "spread: two items, one slot - the plain policy");
    }
    {
        const std::vector<uint64_t> stamps = {1, 2, 3, 4, 5, 6, 7};   // chat A: root + six turns, one over
        check(eviction_victim(stamps.data(), stamps.size(), 6) == 1,
              "over budget with fresh stamps: the oldest leaf leaves (the FIFO it was)");
    }
    {
        // chat B mounts through the root long after it was created; its stamp stays ancient
        const std::vector<uint64_t> stamps = {1, 100, 101, 102, 103, 104, 105};
        const size_t v = eviction_victim(stamps.data(), stamps.size(), 6);
        check(v == 1, "the root's stale stamp never makes it the victim");
        check(v != 0, "the root - the shared prefix - is never the victim");
    }
    {
        // the same chain after mounting checkpoint 1: its stamp jumps, the rotation moves to the next leaf
        const std::vector<uint64_t> stamped = {1, 8, 3, 4, 5, 6, 7};
        check(eviction_victim(stamped.data(), stamped.size(), 6) == 2,
              "after a mount, the rotation takes the next least recently used leaf");
    }
    {
        const std::vector<uint64_t> stamps = {1, 90, 91, 92};
        check(eviction_victim(stamps.data(), stamps.size(), 2) == 1,
              "a two-slot budget keeps root + newest and drops the leaf in between");
        check(eviction_victim(stamps.data(), stamps.size(), 1) == 0,
              "a one-slot budget has no pin: the oldest leaves, the newest point stays");
    }
    {
        const std::vector<uint64_t> stamps = {7, 3, 3, 5};
        const size_t a = eviction_victim(stamps.data(), stamps.size(), 4);
        const size_t b = eviction_victim(stamps.data(), stamps.size(), 4);
        check(a == 1 && b == 1, "ties among equally stale leaves: the earlier index, deterministically");
    }
    {   // --prompt-cache-tail: the tail checkpoint goes first; never the root, never the newest item
        const std::vector<uint64_t> st = {1, 2, 3, 4, 5, 6, 7};
        const bool t2[7] = {false, false, false, true, false, false, false};
        check(eviction_victim(st.data(), st.size(), 6, t2) == 3, "a stale tail checkpoint leaves before the oldest leaf");
        const bool t3[7] = {false, false, false, false, false, false, true};
        check(eviction_victim(st.data(), st.size(), 6, t3) == 1, "the newest item, even a tail, is not the victim");
        const bool t4[7] = {true, false, false, false, false, false, false};
        check(eviction_victim(st.data(), st.size(), 6, t4) == 1, "the root is never the victim, tail flag or not");
        check(eviction_victim(st.data(), st.size(), 6, nullptr) == 1, "no tail flags: the plain policy");
    }
    {   // pin=N: a pinned shared prefix is never the victim, however stale its stamp
        const std::vector<uint64_t> st = {1, 2, 30, 4, 5, 6, 7};
        const bool pin1[7] = {false, true, false, false, false, false, false};
        check(eviction_victim(st.data(), st.size(), 6, nullptr, pin1) == 3,
              "the oldest checkpoint is pinned: the next least recently used leaves");
        check(eviction_victim(st.data(), st.size(), 6, nullptr, nullptr) == 1, "no pin flags: the plain policy");
        const bool pin2[7] = {false, true, false, true, false, false, false};
        check(eviction_victim(st.data(), st.size(), 6, nullptr, pin2) == 4, "two pins: the third oldest leaves");
        const bool tail3[7] = {false, false, false, true, false, false, false};
        check(eviction_victim(st.data(), st.size(), 6, tail3, pin2) == 4, "a pinned item is not taken as the tail either");
        const bool all[4] = {false, true, true, true};
        const std::vector<uint64_t> s4 = {1, 9, 3, 5};
        check(eviction_victim(s4.data(), s4.size(), 4, nullptr, all) == 2, "everything pinned: the oldest pin leaves, never the root");
        check(eviction_victim(s4.data(), s4.size(), 1, nullptr, all) == 0, "a one-slot budget keeps no pin: the oldest leaves");
    }
    {   // #2409: a restore is refused only for a card that must create its copy stream and has no room for it
        constexpr uint64_t need = strata::program::conv_cache::kRestoreFirstUseMib << 20;
        const uint64_t loaded[] = {300ull << 20, 104ull << 20};         // a loaded card: far under --vram-reserve-mib
        const uint8_t ready[] = {1, 1};
        check(restore_fits(loaded, ready, 2, need), "cards with their stream already: any amount free admits (the #2409 review's case)");
        const uint8_t later_new[] = {1, 0};
        check(restore_fits(loaded, later_new, 2, need), "a card that must create its stream, with 104 MiB free: admitted");
        const uint64_t full[] = {300ull << 20, 20ull << 20};
        check(!restore_fits(full, later_new, 2, need), "a card that must create its stream, with 20 MiB free: reread instead");
        check(restore_fits(full, ready, 2, need), "the same full card with its stream: admitted");
        const uint64_t edge[] = {need, need - 1};
        const uint8_t none[] = {0, 0};
        check(!restore_fits(edge, none, 2, need), "one byte under the need refuses");
        check(restore_fits(edge, none, 1, need), "exactly the need admits");
        check(restore_fits(nullptr, none, 2, need) && restore_fits(full, nullptr, 2, need) && restore_fits(full, none, 0, need) &&
                  restore_fits(full, none, 2, 0),
              "no sample, no cards, no need: do not refuse");
    }
    {   // --conversation-cache-rewind-keep: a short private suffix skips the park; a different conversation parks
        std::vector<int32_t> live(200, 7);
        std::vector<int64_t> prompt(200, 7);
        check(rewind_keep(live.data(), 200, prompt.data(), 198, 4096),
              "198 of 200 live: the rewind keeps the conversation, no park");
        check(!rewind_keep(live.data(), 200, prompt.data(), 198, 0), "max_suffix 0: never skips");
        check(!rewind_keep(live.data(), 200, prompt.data(), 198, 1), "2 past the resume with max_suffix 1: parks");
        prompt[100] = 8;
        check(!rewind_keep(live.data(), 200, prompt.data(), 198, 4096),
              "a different conversation (diverges before resume): parks");
        prompt[100] = 7;
        std::vector<int32_t> long_live(10000, 7);
        std::vector<int64_t> long_prompt(10000, 7);
        check(!rewind_keep(long_live.data(), 10000, long_prompt.data(), 100, 4096),
              "9,900 past the resume (max_suffix; also under half): parks");
        check(!rewind_keep(long_live.data(), 10000, long_prompt.data(), 2000, 4096),
              "8,000 tokens past the resume: parks (max_suffix)");
        check(!rewind_keep(long_live.data(), 10000, long_prompt.data(), 4000, 8192),
              "6,000 past the resume, within max_suffix 8192, but the resume point is under half: parks");
        check(rewind_keep(long_live.data(), 10000, long_prompt.data(), 8000, 4096),
              "2,000 past the resume and the prefix is the bulk: skips");
        // (a batch slot holding 5,000 tokens of which the request shares a 2,000-token system prompt: the suffix is within
        // the cap but the shared prefix is not the bulk, so the slot is parked before its overwrite)
        std::vector<int32_t> slot_live(5000, 7);
        std::vector<int64_t> slot_prompt(5000, 7);
        check(!rewind_keep(slot_live.data(), 5000, slot_prompt.data(), 2000, 4096), "5K slot sharing a 2K prefix: parks");
        check(rewind_keep(slot_live.data(), 5000, slot_prompt.data(), 4500, 4096), "5K slot, 500 past the resume: skips");
        slot_prompt[3000] = 8;   // equal up to 3,000 only: the resume point 4,500 is not a shared prefix
        check(!rewind_keep(slot_live.data(), 5000, slot_prompt.data(), 4500, 4096), "the slot's tokens differ below the resume: parks");
        check(!rewind_keep(live.data(), 200, prompt.data(), 200, 4096), "resume at the end: parked (strict bound)");
        check(!rewind_keep(live.data(), 0, prompt.data(), 0, 4096), "empty live session: never skips");
    }
    {   // P1-2: sorting checkpoints ascending by token length keeps the 2048 root at index 0
        struct FakeCk { size_t len; uint64_t stamp; };
        std::vector<FakeCk> cks = {{8192, 10}, {2048, 1}, {4096, 5}};
        std::sort(cks.begin(), cks.end(), [](const FakeCk& a, const FakeCk& b) { return a.len < b.len; });
        std::vector<uint64_t> st;
        for (const auto& c : cks) st.push_back(c.stamp);
        const size_t v = eviction_victim(st.data(), st.size(), 2);
        check(cks[0].len == 2048 && v != 0, "sorted ascending by ids.size(): 2048 root stays at index 0 and is never evicted");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    
    {   // Phase 1B: FIPS 180-4 SHA-256 + 2048-chunk Merkle ladder H_0..H_k
        using namespace strata::program::conv_cache;
        const std::string empty_hex = sha256_hex(sha256_bytes("", 0));
        check(empty_hex == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
              "sha256(\"\") matches FIPS 180-4 test vector");
        const std::string abc_hex = sha256_hex(sha256_bytes("abc", 3));
        check(abc_hex == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
              "sha256(\"abc\") matches FIPS 180-4 test vector");
        const auto h0 = merkle_h0("qwen4-test-model-sha256");
        std::vector<int32_t> toks(4109);
        for (size_t i = 0; i < toks.size(); ++i) toks[i] = static_cast<int32_t>(100 + (i % 50000));
        const auto ladder = merkle_ladder(h0, toks.data(), toks.size());
        check(ladder.size() == 2, "merkle_ladder(4109) produces 2 full 2048-token chunks");
        check(ladder[0] == merkle_next(h0, toks.data(), 2048), "H_1 equals merkle_next(H_0, tok[0..2048))");
        check(ladder[1] == merkle_next(ladder[0], toks.data() + 2048, 2048), "H_2 chains H_1 with tok[2048..4096)");
        // Flipping 1 token inside chunk 2 must preserve H_1 and change H_2
        std::vector<int32_t> toks2 = toks;
        toks2[2048] ^= 1;
        const auto ladder2 = merkle_ladder(h0, toks2.data(), toks2.size());
        check(ladder2[0] == ladder[0] && ladder2[1] != ladder[1],
              "Merkle ladder preserves shared H_1 and diverges at modified chunk H_2");
    }
    {   // Phase 1B: 1.5 MiB (65,536 x 24 B) flat open-addressed ring table + integer decay
        using namespace strata::program::conv_cache;
        check(sizeof(MerkleRingEntry) == 24, "MerkleRingEntry is exactly 24 bytes");
        check(MerkleRingTable::size_bytes() == 1572864, "MerkleRingTable is exactly 1.5 MiB (65,536 x 24 B)");
        MerkleRingTable tbl;
        const uint64_t k1 = 0x123456789abcdef0ull;
        check(tbl.observe(k1, 2048, 10) == 1, "1st sight returns hits=1 (no capture tax on one-offs)");
        check(tbl.observe(k1, 2048, 11) == 2, "2nd sight returns hits=2 (triggers capture)");
        check(tbl.mark_captured(k1, kMerkleFlagCapturedRam), "mark_captured sets RAM flag");
        MerkleRingEntry e{};
        check(tbl.lookup(k1, 11, &e) && (e.flags & kMerkleFlagCapturedRam) != 0 && e.score == 32,
              "lookup returns captured entry with exact integer score");
        MerkleRingEntry e_dec{};
        check(tbl.lookup(k1, 11 + MerkleRingTable::kDecayTicks * 2, &e_dec) && e_dec.score == 8,
              "integer right-shift decay quarters score after 2 decay intervals");
    }
    {   // Phase 1B: Mid-flight follower atomic capture bit (InflightMerkleCapture + InflightBaseRegistry)
        using namespace strata::program::conv_cache;
        InflightBaseRegistry reg;
        auto cap = std::make_shared<InflightMerkleCapture>();
        const auto h1 = sha256_bytes("chunk1", 6);
        reg.register_leader(h1, cap);
        cap->advance_chunk(2048);
        check(!reg.signal_follower(h1, 2048), "follower targeting past/current chunk is ignored");
        check(reg.signal_follower(h1, 4096), "follower targeting upcoming 2K boundary flips atomic capture bit");
        check(cap->capture_requested.load(), "capture_requested atomic bit is set");
        check(!cap->consume_if_due(2048), "capture does not fire before target boundary");
        check(cap->consume_if_due(4096), "capture fires cleanly at upcoming 2K boundary 4096");
        check(!cap->capture_requested.load(), "capture_requested clears atomically after consume");
        reg.unregister_leader(h1, cap.get());
        check(!reg.signal_follower(h1, 6144), "unregistered leader ignores late follower");
    }
    {   // Phase 1B: #9729 Qwen4 12-tok preamble fix + <2K 4-tok-aligned semantic root finder
        using namespace strata::program::conv_cache;
        constexpr int64_t kTurn = 248046;
        std::vector<int64_t> ids(4096, 42);
        ids[12] = kTurn;     // Qwen4 12-tok reasoning-effort preamble <|im_end|>
        ids[2500] = kTurn;   // real system+tools end
        ids[3900] = kTurn;   // last turn
        check(find_prompt_cache_root(ids.data(), 3900, kTurn, 2048, false) == 2500,
              "#9729 skips Qwen4 12-tok preamble and finds real root at 2500");
        // Sub-2K semantic root (e.g. 903 tokens -> aligned down to 900, multiple of 4)
        std::vector<int64_t> short_ids(1800, 42);
        short_ids[12] = kTurn;
        short_ids[903] = kTurn;
        short_ids[1700] = kTurn;
        check(find_prompt_cache_root(short_ids.data(), 1700, kTurn, 2048, false) == -1,
              "strict mode ignores <2K root");
        check(find_prompt_cache_root(short_ids.data(), 1700, kTurn, 2048, true) == 900,
              "#9729 <2K semantic mode finds 4-tok-aligned system root at 900");
        check(find_prompt_cache_root(short_ids.data(), 1700, kTurn, 2048, true, 64, 256, 605) == 604,
              "#9729 <2K semantic mode aligns </tools> boundary 605 -> 604");
    }
    {   // Phase 1B: #9255 MTP over-commit stop-bound (common >= fed)
        using namespace strata::program::conv_cache;
        auto is_eos = [](int32_t t) { return t == 248046 || t == 248044; };
        const int32_t prod_eos[] = {101, 248046, 202, 303};
        check(mtp_bounded_keep(4, 16, prod_eos, is_eos) == 2,
              "#9255 clamps committed window rows at first EOS (preserving common >= fed)");
        const int32_t prod_ok[] = {101, 102, 103, 104};
        check(mtp_bounded_keep(4, 2, prod_ok, is_eos) == 2,
              "#9255 clamps committed window rows to remaining max_new");
        check(mtp_bounded_keep(4, 10, prod_ok, is_eos) == 4,
              "#9255 keeps full accepted window when no EOS and within remaining");

        // Blocker 1 regression tests: mtp_plan_greedy_window must NEVER route N==1 (or unsupported graph N)
        // to forward_spec (which aborts on N < 2); must select PlainOne (1-token eng_.forward) instead.
        auto all_win_ok = [](int wn) { return wn >= 2 && wn <= 16; };
        auto only_2_and_4_ok = [](int wn) { return wn == 2 || wn == 4; };
        auto only_4_ok = [](int wn) { return wn == 4; };
        const int32_t win_no_eos[] = {50, 101, 102, 103};
        const int32_t win_eos_at_1[] = {50, 248046, 102, 103};
        const int32_t win_eos_at_2[] = {50, 101, 248044, 103};
        const int32_t win_eos_at_3[] = {50, 101, 102, 248046};

        const auto p_rem1 = mtp_plan_greedy_window(4, 1, win_no_eos, true, is_eos, all_win_ok);
        check(p_rem1.n == 1 && p_rem1.kind == MtpGreedyStepKind::PlainOne,
              "limit - made == 1 plans PlainOne (never forward_spec(1))");

        const auto p_eos1 = mtp_plan_greedy_window(4, 16, win_eos_at_1, true, is_eos, all_win_ok);
        check(p_eos1.n == 1 && p_eos1.kind == MtpGreedyStepKind::PlainOne,
              "win[1] == EOS plans PlainOne (never forward_spec(1))");

        const auto p_eos1_eager = mtp_plan_greedy_window(4, 16, win_eos_at_1, false, is_eos, all_win_ok);
        check(p_eos1_eager.n == 1 && p_eos1_eager.kind == MtpGreedyStepKind::PlainOne,
              "win[1] == EOS in eager mode plans PlainOne (never forward_spec(1))");

        const auto p_eos2 = mtp_plan_greedy_window(4, 16, win_eos_at_2, true, is_eos, only_2_and_4_ok);
        check(p_eos2.n == 2 && p_eos2.kind == MtpGreedyStepKind::GraphSpec,
              "win[2] == EOS truncates to N=2 GraphSpec when window_ok(2)");

        const auto p_eos3_shrink = mtp_plan_greedy_window(4, 16, win_eos_at_3, true, is_eos, only_2_and_4_ok);
        check(p_eos3_shrink.n == 2 && p_eos3_shrink.kind == MtpGreedyStepKind::GraphSpec,
              "win[3] == EOS with !window_ok(3) shrinks cleanly to N=2 GraphSpec");

        const auto p_eos3_plain = mtp_plan_greedy_window(4, 16, win_eos_at_3, true, is_eos, only_4_ok);
        check(p_eos3_plain.n == 1 && p_eos3_plain.kind == MtpGreedyStepKind::PlainOne,
              "win[3] == EOS with no smaller window_ok falls back to PlainOne (never forward_spec)");

        const auto p_full = mtp_plan_greedy_window(4, 16, win_no_eos, true, is_eos, only_4_ok);
        check(p_full.n == 4 && p_full.kind == MtpGreedyStepKind::GraphSpec,
              "no EOS + sufficient remaining keeps full N=4 GraphSpec");
    }

#ifdef STRATA_Q4_OPT
    // ---- Merkle BGEND non-inflation, O(1) base capture planning, BaseClone 4096 preservation, and Tier-0 gate ----
    {
        using namespace strata::program::conv_cache;
        MerkleRingTable ring;
        const auto h0 = merkle_h0("qwen4-unit-test");
        std::vector<int32_t> prompt_400k(380013);
        for (size_t i = 0; i < prompt_400k.size(); ++i) prompt_400k[i] = static_cast<int32_t>((i * 1315423911u) & 0xFFFFu);
        const auto ladder = merkle_ladder(h0, prompt_400k.data(), prompt_400k.size());
        check(ladder.size() == 185, "380,013-token prompt produces 185 2K Merkle boundaries");

        // Initial cold dispatch (is_bdelta=false) observes all 185 boundaries -> hits == 1.
        std::vector<uint16_t> hits_cold(ladder.size(), 0);
        for (size_t k = 0; k < ladder.size(); ++k) {
            const uint64_t k64 = merkle_key64(ladder[k]);
            hits_cold[k] = merkle_observe_or_lookup(ring, k64, static_cast<uint32_t>((k + 1) * 2048), 1, false);
        }
        bool all_one = true;
        for (uint16_t h : hits_cold) if (h != 1) all_one = false;
        check(all_one, "cold prompt dispatch records hits == 1 at every boundary");

        // Eight consecutive BGEND resumes (is_bdelta=true) MUST NOT inflate hit counts!
        std::vector<uint16_t> hits_after_bgend(ladder.size(), 0);
        for (uint32_t cycle = 0; cycle < 8; ++cycle) {
            for (size_t k = 0; k < ladder.size(); ++k) {
                const uint64_t k64 = merkle_key64(ladder[k]);
                hits_after_bgend[k] = merkle_observe_or_lookup(ring, k64, static_cast<uint32_t>((k + 1) * 2048), 2 + cycle, true);
            }
        }
        bool still_one = true;
        for (uint16_t h : hits_after_bgend) if (h != 1) still_one = false;
        check(still_one, "8x BGEND resumes never self-inflate merkle_ring hits past 1");

        // Real Qwen4 snapshot size formula: 67,088,384 + 14,327,808 * (mdone / 2048).
        auto qwen4_est_bytes = [](int64_t mdone) -> uint64_t {
            const uint64_t k = static_cast<uint64_t>(mdone / kMerkleChunkTokens);
            return 67088384ULL + 14327808ULL * k;
        };
        std::vector<uint8_t> none_captured(ladder.size(), 0);

        // Cold BYIELDed 400K prompt schedules 0 NVMe base captures.
        const auto plan_cold = plan_merkle_nvme_capture_targets(
            380013, 55296, hits_after_bgend, none_captured, qwen4_est_bytes);
        check(plan_cold.empty(), "cold 400K prompt after 8x BGEND schedules 0 NVMe base captures");

        // Second genuinely distinct 400K prompt sharing all 185 boundaries raises hits to 2.
        std::vector<uint16_t> hits_shared(ladder.size(), 0);
        for (size_t k = 0; k < ladder.size(); ++k) {
            const uint64_t k64 = merkle_key64(ladder[k]);
            hits_shared[k] = merkle_observe_or_lookup(ring, k64, static_cast<uint32_t>((k + 1) * 2048), 10, false);
        }
        check(hits_shared.front() == 2 && hits_shared.back() == 2,
              "second distinct prompt raises shared prefix hits to 2");

        // Planner MUST emit O(1) (<= 2) captures totaling <= 2 GiB instead of 185 O(N^2) captures!
        const auto plan_400k = plan_merkle_nvme_capture_targets(
            380013, 0, hits_shared, none_captured, qwen4_est_bytes);
        uint64_t plan_400k_bytes = 0;
        for (int64_t t : plan_400k) plan_400k_bytes += qwen4_est_bytes(t);
        check(!plan_400k.empty() && plan_400k.size() <= kMerkleMaxBaseWritesPerReq,
              "400K prompt with 185 hits>=2 boundaries emits O(1) (<= 2) NVMe base captures");
        check(plan_400k_bytes <= kMerkleMaxBaseBytesPerReq,
              "400K planned NVMe base captures stay <= 2 GiB total");

        // Smaller per-token byte model where both mid-anchor and deepest fit <= 2 GiB: emits <= 2 with geometric stride.
        auto compact_est_bytes = [](int64_t mdone) -> uint64_t {
            return (16ULL << 20) + static_cast<uint64_t>(mdone) * 2048ULL;
        };
        const auto plan_geom = plan_merkle_nvme_capture_targets(
            380013, 0, hits_shared, none_captured, compact_est_bytes);
        check(plan_geom.size() == 2, "compact 400K prompt emits exactly 2 geometric base anchors");
        check(plan_geom[1] == 185 * 2048 &&
              (plan_geom[1] - plan_geom[0]) >= std::max<int64_t>(kMerkleMinGeometricStride, plan_geom[1] / 2),
              "geometric anchors preserve stride >= max(32768, deep/2) and deepest reuse boundary");

        // BaseClone 4608-token shared prefix (hits >= 2 at 2048 and 4096): MUST capture cleanly at 4096!
        std::vector<uint16_t> bc_hits = {2, 2};
        std::vector<uint8_t> bc_cap = {0, 0};
        const auto plan_bc = plan_merkle_nvme_capture_targets(4608, 0, bc_hits, bc_cap, qwen4_est_bytes);
        check(plan_bc.size() == 1 && plan_bc[0] == 4096,
              "BaseClone 4608-token shared prefix captures cleanly at deepest boundary 4096");

        // Runtime budget caps follower + planned writes to <= 2 writes / <= 2 GiB / geometric stride.
        MerkleReqBaseBudget budget;
        check(!budget.allow(2048, qwen4_est_bytes(2048), false, true),
              "runtime budget rejects 2048-token NVMe base below 4096 min");
        check(budget.allow(4096, qwen4_est_bytes(4096), true, false),
              "runtime budget allows BaseClone 4096 capture");
        budget.record(4096, qwen4_est_bytes(4096));
        check(!budget.allow(6144, qwen4_est_bytes(6144), false, true),
              "runtime budget rejects consecutive 2K capture violating geometric stride");
        check(budget.allow(65536, qwen4_est_bytes(65536), false, true),
              "runtime budget allows second capture once geometric stride is satisfied");
        budget.record(65536, qwen4_est_bytes(65536));
        check(!budget.allow(131072, qwen4_est_bytes(131072), true, true),
              "runtime budget enforces hard cap of <= 2 base writes per request");

        // Tier-0 capture gate: cold 400K prompt captures ONLY 8 coarse anchors (16K..128K), never every 2K!
        size_t cold_tier0_count = 0;
        for (size_t k = 0; k < ladder.size(); ++k) {
            const int64_t mdone = static_cast<int64_t>((k + 1) * kMerkleChunkTokens);
            if (should_capture_merkle_tier0(mdone, 1, 0, false)) ++cold_tier0_count;
        }
        check(cold_tier0_count == 8,
              "cold 400K prompt gates Tier-0 to 8 coarse anchors <= 128K (not 185 per-2K syncs)");
        check(!should_capture_merkle_tier0(2048, 1, 0, false) &&
              !should_capture_merkle_tier0(4096, 1, 0, false) &&
              !should_capture_merkle_tier0(147456, 1, 0, false),
              "cold prompt skips Tier-0 at 2K, 4K, and > 128K");
        // BaseClone 4608 2nd hit: skips 2048 and captures 4096 cleanly!
        const int64_t bc_deep = find_deepest_merkle_hit2_boundary(4608, bc_hits);
        check(bc_deep == 4096, "find_deepest_merkle_hit2_boundary finds 4096 for BaseClone");
        check(!should_capture_merkle_tier0(2048, 2, bc_deep, false) &&
              should_capture_merkle_tier0(4096, 2, bc_deep, false),
              "Tier-0 captures BaseClone 4096 boundary cleanly on reuse without stalling at 2048");
        check(should_capture_merkle_tier0(4096, 1, 0, true),
              "Tier-0 honors mid-flight follower trigger");
    }
#endif

return g_fail ? 1 : 0;
}
