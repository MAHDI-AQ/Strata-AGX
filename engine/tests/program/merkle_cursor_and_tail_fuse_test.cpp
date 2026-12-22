// Unit tests for MerkleCursor-cpp (tail-anchor + MerkleCursor AVX2 MerkleCursor + BADMIT turn_k)
// and tail-fuse (tail-chunk prefill fusion + depth-gated ACTIVE_1K_KV_MIN).
#include "strata/core/merkle_cursor.hpp"

#include <chrono>
#include <cstdio>
#include <cstdint>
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

void test_merkle_cursor_exact_and_unaligned() {
    // Exhaustive lengths 0..131, all mismatch positions, plus unaligned offsets 0..3.
    std::vector<int32_t> a(140), b(140);
    std::vector<int64_t> b64(140);
    for (size_t i = 0; i < 140; ++i) {
        a[i] = static_cast<int32_t>(i * 17 + 3);
        b[i] = a[i];
        b64[i] = a[i];
    }
    for (size_t off = 0; off < 4; ++off) {
        for (size_t n = 0; n <= 131; ++n) {
            check(merkle_cursor_mismatch_i32(a.data() + off, b.data() + off, n) == n, "full match i32");
            check(merkle_cursor_mismatch_i32_i64(a.data() + off, b64.data() + off, n) == n, "full match i32_i64");
            if (n > 0) {
                for (size_t pos : {size_t(0), n / 2, n - 1}) {
                    b[off + pos] ^= 1;
                    b64[off + pos] ^= 1;
                    check(merkle_cursor_mismatch_i32(a.data() + off, b.data() + off, n) == pos, "1-bit mutation i32 exact pos");
                    check(merkle_cursor_mismatch_i32_i64(a.data() + off, b64.data() + off, n) == pos, "1-bit mutation i32_i64 exact pos");
                    b[off + pos] = a[off + pos];
                    b64[off + pos] = a[off + pos];
                }
            }
        }
    }
    // High-32-bit difference in int64 must NOT false-match int32!
    b64[5] = (int64_t(1) << 33) | static_cast<int64_t>(a[5]);
    check(merkle_cursor_mismatch_i32_i64(a.data(), b64.data(), 32) == 5, "upper-32-bit int64 diff detected");
}

void test_merkle_cursor_512k_speed_and_badmit_turn_k() {
    constexpr size_t kN = 524288;  // 512K tokens = 2 MiB
    std::vector<int32_t> cached(kN), req(kN);
    for (size_t i = 0; i < kN; ++i) {
        const int32_t v = static_cast<int32_t>((i * 2654435761u) >> 1);
        cached[i] = v;
        req[i] = v;
    }
    MerkleCursor cur(2048);

    // Warmup + timed 512K full match
    auto m0 = cur.compare(cached.data(), kN, req.data(), kN);
    check(m0.exact_prefix && m0.lcp_tokens == kN && m0.valid_k_chunks == 256 && m0.aligned_tokens == kN,
          "512K exact match reports 256 chunks");

    const auto t0 = std::chrono::steady_clock::now();
    size_t sink = 0;
    for (int r = 0; r < 10; ++r) sink += cur.compare(cached.data(), kN, req.data(), kN).lcp_tokens;
    const double avg_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 10.0;
    std::printf("[MerkleCursor] 512K (2 MiB) avg=%.1f us (sink=%zu)\n", avg_us, sink);
    check(sink == kN * 10, "512K benchmark sink exact");

    // Mid-fork at 262,145 (chunk 128 complete, byte 1 of chunk 128+1 mutated)
    req[262145] ^= 0x80;
    auto m1 = cur.compare(cached.data(), kN, req.data(), kN);
    check(!m1.exact_prefix && m1.lcp_tokens == 262145 && m1.valid_k_chunks == 128 && m1.aligned_tokens == 262144,
          "512K mid-fork identifies exact valid_k_chunks=128");

    // BADMIT turn_k verification: succeeds on exact turn_k prefix, rejects single-bit mutation!
    std::vector<int32_t> ckpt(cached.begin(), cached.begin() + 10000);
    check(MerkleCursor::verify_badmit_turn_k(cached.data(), kN, ckpt.data(), ckpt.size(), 10000),
          "verify_badmit_turn_k passes exact turn_k prefix");
    ckpt[9999] ^= 1;
    check(!MerkleCursor::verify_badmit_turn_k(cached.data(), kN, ckpt.data(), ckpt.size(), 10000),
          "verify_badmit_turn_k rejects 1-bit tail mutation (0 collision risk)");
    check(!MerkleCursor::verify_badmit_turn_k(cached.data(), 5000, ckpt.data(), ckpt.size(), 10000),
          "verify_badmit_turn_k rejects turn_k > slot_n");
}

void test_ag03_tail_2k_floor_and_ephemeral() {
    // L1 = 60K (61,440) -> tail 2K floor strictly < 61440 is 59,392!
    check(merkle_tail_2k_floor(61440) == 59392, "60K prompt tail 2K floor is 59392");
    check(merkle_tail_2k_floor(60000) == 59392, "60000 prompt tail 2K floor is 59392");
    check(merkle_tail_2k_floor(2048) == 0, "2048 prompt has no strictly-smaller 2K floor");
    check(merkle_tail_2k_floor(2049) == 2048, "2049 prompt tail 2K floor is 2048");

    // Non-ephemeral captures BOTH sparse geometric 16K/32K/48K AND prompt-tail 2K floor 59,392!
    check(should_capture_merkle_tier0_ag03(16384, 60000, 1, 0, false, false), "cold captures 16K geometric anchor");
    check(should_capture_merkle_tier0_ag03(59392, 60000, 1, 0, false, false), "cold captures 59392 tail 2K floor");
    check(!should_capture_merkle_tier0_ag03(10240, 60000, 1, 0, false, false), "cold skips unhit non-geometric interior");
    // Ephemeral request skips cold/tail pollution!
    check(!should_capture_merkle_tier0_ag03(16384, 60000, 1, 0, false, true), "ephemeral skips geometric Tier-0 anchor");
    check(!should_capture_merkle_tier0_ag03(59392, 60000, 1, 0, false, true), "ephemeral skips tail 2K Tier-0 anchor");
    // Follower-triggered still allowed
    check(should_capture_merkle_tier0_ag03(10240, 60000, 1, 0, true, true), "follower_due still triggers capture");
}

void test_w9_l6_tail_fuse_and_depth_gated_micro_chunk() {
    // 130K solo prompt: turn_at=129024, target_end=130054 -> tail=1030 (<2048) fuses into 1 sp.run()!
    check(plan_pf_tail_fuse_cut(0, 129024, 130054, 2048, false, 0, 0), "1030-tok tail fuses cleanly");
    check(!plan_pf_tail_fuse_cut(0, 127000, 130054, 2048, false, 0, 0), "3054-tok tail does not fuse");
    check(!plan_pf_tail_fuse_cut(0, 129024, 129024, 2048, false, 0, 0), "0-tok tail does not fuse");
    check(!plan_pf_tail_fuse_cut(0, 129024, 129500, 2048, true, 1024, 256), "fused_bufs bad tail (256<476<1024) refused");
    check(plan_pf_tail_fuse_cut(0, 129024, 130054, 2048, true, 1024, 256), "fused_bufs good tail (1030>=1024) accepted");

    // Depth-gated ACTIVE_1K_KV_MIN=65536 (4x4090):
    // kv=32768 (<65536), active_decodes=8, want_yield=false -> keeps 2048!
    check(resolve_depth_gated_active_micro_chunk(32768, 32768, 8192, 2048, 1024, 8, false, 65536) == 2048,
          "kv < 65536 keeps 2048 micro-chunk even with 8 active decodes");
    // kv=65536 (>=65536), active_decodes=8 -> steps down to 1024!
    check(resolve_depth_gated_active_micro_chunk(65536, 32768, 8192, 2048, 1024, 8, false, 65536) == 1024,
          "kv >= 65536 steps down to 1024 under active decode");
    // want_yield=true overrides kv_min immediately -> 1024!
    check(resolve_depth_gated_active_micro_chunk(8192, 32768, 8192, 2048, 1024, 1, true, 65536) == 1024,
          "want_yield immediately steps down to 1024");
    // 2x3090 threshold=32768: kv=32768 steps down to 1024!
    check(resolve_depth_gated_active_micro_chunk(32768, 32768, 8192, 2048, 1024, 4, false, 32768) == 1024,
          "3090 kv_min=32768 steps down at 32K");
}

}  // namespace

int main() {
    test_merkle_cursor_exact_and_unaligned();
    test_merkle_cursor_512k_speed_and_badmit_turn_k();
    test_ag03_tail_2k_floor_and_ephemeral();
    test_w9_l6_tail_fuse_and_depth_gated_micro_chunk();
    if (g_fails == 0) {
        std::printf("PASS: merkle_cursor_and_tail_fuse_test (%d checks)\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "FAIL: merkle_cursor_and_tail_fuse_test (%d/%d failed)\n", g_fails, g_checks);
    return 1;
}
