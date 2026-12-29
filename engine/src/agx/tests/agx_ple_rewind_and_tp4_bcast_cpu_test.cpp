// src/agx/tests/agx_ple_rewind_and_tp4_bcast_cpu_test.cpp
// Pure CPU unit test (zero CUDA headers/runtime) verifying:
//   1. `ple_history_rewind_ref`: bit-exact (`memcmp == 0`) channel-major `[D][9]` reconstruction
//      across D = 8192 & 10240, accepted = 0, 1, 2, 8, 9, 10, 16, 17, 31, 32, `-0.0f`, subnormals,
//      NaNs, in-place aliasing (`dst == prev`), multi-slot runs, and Stage-0 VRAM savings math.
//   2. `Tp4HeadEpilogueBcastBinding` registry lifecycle: ABI macro, bind/lookup (exact + wildcard +
//      isolation), nullable `d_saved_xq`/`peer_d_xq[p]` + `peer_written_mask`, cross-stream
//      isolation, one-shot consume, `reset_pending`, `unbind`, and hybrid `!all_p2p_direct`.
//   3. Default=0 environment flags for `STRATA_DEC_P2P_DIRECT_W32` and `STRATA_PLE_HISTORY_REWIND`.

#include "strata/agx/env.hpp"
#include "strata/agx/ple_history_rewind.hpp"
#include "strata/agx/tp4_head_p2p.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static_assert(STRATA_TP4_HEAD_EPILOGUE_BCAST_ABI == 1,
              "STRATA_TP4_HEAD_EPILOGUE_BCAST_ABI must be defined to 1");

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));         \
            ++g_fail;                                                                      \
        }                                                                                  \
    } while (0)

void set_env_var(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

uint32_t make_adversarial_u32(std::mt19937& rng, size_t idx) {
    static const uint32_t kSpecials[] = {
        0x00000000u,  // +0.0f
        0x80000000u,  // -0.0f
        0x00000001u,  // +min subnormal
        0x80000001u,  // -min subnormal
        0x007fffffu,  // +max subnormal
        0x807fffffu,  // -max subnormal
        0x7f800000u,  // +Inf
        0xff800000u,  // -Inf
        0x7fc12345u,  // quiet NaN with payload
        0xffc54321u,  // negative quiet NaN with payload
        0x7f800001u,  // signaling NaN bit pattern
    };
    if ((idx % 11u) == 0u) {
        return kSpecials[(idx / 11u + rng()) % (sizeof(kSpecials) / sizeof(kSpecials[0]))];
    }
    return rng();
}

void test_ple_rewind_reference() {
    using namespace strata::agx::ple_history_rewind_ref;
    constexpr int kDepth = strata::agx::kPleRewindHistDepth;
    const int dims[] = {8192, 10240};
    const int acc_cases[] = {-3, 0, 1, 2, 8, 9, 10, 16, 17, 31, 32, 40};

    std::mt19937 rng(20261226u);
    for (int dim : dims) {
        constexpr int kRunLen = 32;
        constexpr int kTotalRows = 48;
        constexpr int kFirstRow = 7;

        std::vector<uint32_t> prev(static_cast<size_t>(dim) * kDepth);
        std::vector<uint32_t> norm_rows(static_cast<size_t>(kTotalRows) * dim);
        for (size_t i = 0; i < prev.size(); ++i) prev[i] = make_adversarial_u32(rng, i);
        for (size_t i = 0; i < norm_rows.size(); ++i) norm_rows[i] = make_adversarial_u32(rng, i + 77u);

        for (int acc : acc_cases) {
            const int clamped = (acc < 0) ? 0 : ((acc > kRunLen) ? kRunLen : acc);
            // Reference: step-by-step advance `clamped` times from `prev`.
            std::vector<uint32_t> ref = prev;
            for (int u = 0; u < clamped; ++u) {
                advance_channel_major_u32(
                    ref.data(),
                    norm_rows.data() + static_cast<size_t>(kFirstRow + u) * dim,
                    dim);
            }

            // Out-of-place rewind
            std::vector<uint32_t> dst(prev.size(), 0xA5A5A5A5u);
            rewind_channel_major_u32(dst.data(), prev.data(), norm_rows.data(), dim, kFirstRow, kRunLen, acc);
            CHECK(std::memcmp(ref.data(), dst.data(), ref.size() * sizeof(uint32_t)) == 0,
                  "out-of-place ple_history_rewind_ref bit-exact mismatch");

            // In-place rewind (dst == prev)
            std::vector<uint32_t> inplace = prev;
            rewind_channel_major_u32(inplace.data(), inplace.data(), norm_rows.data(), dim, kFirstRow, kRunLen, acc);
            CHECK(std::memcmp(ref.data(), inplace.data(), ref.size() * sizeof(uint32_t)) == 0,
                  "in-place ple_history_rewind_ref bit-exact mismatch");
        }
    }

    // Multi-slot contiguous runs verification (4 slots, mixed run lengths & accepted counts).
    {
        constexpr int kDim = 8192;
        constexpr int kSlots = 4;
        const int run_lens[kSlots] = {1, 5, 11, 15};
        const int first_rows[kSlots] = {0, 1, 6, 17};
        const int accepted[kSlots] = {0, 5, 9, 12};
        const int total_T = 32;

        std::vector<uint32_t> norm_rows(static_cast<size_t>(total_T) * kDim);
        for (size_t i = 0; i < norm_rows.size(); ++i) norm_rows[i] = make_adversarial_u32(rng, i);

        for (int s = 0; s < kSlots; ++s) {
            std::vector<uint32_t> prev(static_cast<size_t>(kDim) * kDepth);
            for (size_t i = 0; i < prev.size(); ++i) prev[i] = make_adversarial_u32(rng, i + static_cast<size_t>(s) * 19u);
            std::vector<uint32_t> ref = prev;
            for (int u = 0; u < accepted[s]; ++u) {
                advance_channel_major_u32(ref.data(), norm_rows.data() + static_cast<size_t>(first_rows[s] + u) * kDim, kDim);
            }
            std::vector<uint32_t> dst(prev.size(), 0u);
            rewind_channel_major_u32(dst.data(), prev.data(), norm_rows.data(), kDim, first_rows[s], run_lens[s], accepted[s]);
            CHECK(std::memcmp(ref.data(), dst.data(), ref.size() * sizeof(uint32_t)) == 0,
                  "multi-slot ple_history_rewind_ref mismatch");
        }
    }

    // Stage-0 VRAM savings math check (24 slots x WT=32 -> dc_rows=768):
    //   D=8192:  baseline 216.00 MiB -> 24.00 + 6.75 = 30.75 MiB -> saved 185.25 MiB (194,248,704 B)
    //   D=10240: baseline 270.00 MiB -> 30.00 + 8.4375 = 38.4375 MiB -> saved 231.5625 MiB (242,810,880 B)
    {
        const auto a8k = compute_vram_audit(768, 24, 8192);
        CHECK(a8k.baseline_dc_bytes == 226492416ull, "D=8192 baseline dc_hist bytes");
        CHECK(a8k.rewind_dc_bytes   == 25165824ull,  "D=8192 rewind dc_hist bytes");
        CHECK(a8k.prev_b_bytes      == 7077888ull,   "D=8192 prev_b bytes");
        CHECK(a8k.saved_bytes       == 194248704ll,  "D=8192 saved 185.25 MiB");

        const auto a10k = compute_vram_audit(768, 24, 10240);
        CHECK(a10k.baseline_dc_bytes == 283115520ull, "D=10240 baseline dc_hist bytes");
        CHECK(a10k.rewind_dc_bytes   == 31457280ull,  "D=10240 rewind dc_hist bytes");
        CHECK(a10k.prev_b_bytes      == 8847360ull,   "D=10240 prev_b bytes");
        CHECK(a10k.saved_bytes       == 242810880ll,  "D=10240 saved 231.5625 MiB");
    }
    std::printf("[PASS] ple_history_rewind_ref bit-exact (D=8192/10240, a=0..32, -0.0f/subnorm/NaN, VRAM math)\n");
}

void test_tp4_epilogue_bcast_registry() {
    using namespace strata::agx;

    int dummy_owner_a = 1;
    int dummy_owner_b = 2;
    int dummy_s1 = 10, dummy_s2 = 20;
    int dummy_xq = 30, dummy_saved = 40;
    int dummy_p0 = 50, dummy_p1 = 51, dummy_p2 = 52;
    int dummy_ev = 60;

    // Clean start
    tp4_head_unbind_epilogue_bcast_agx(0, nullptr);
    tp4_head_unbind_epilogue_bcast_agx(3, nullptr);

    Tp4HeadEpilogueBcastBinding out{};
    CHECK(!tp4_head_lookup_epilogue_bcast_agx(3, &dummy_owner_a, out), "empty registry lookup returns false");

    // 1. Exact owner binding + non-wildcard isolation when caller passes owner_key=nullptr
    Tp4HeadEpilogueBcastBinding b_a{};
    b_a.owner_key      = &dummy_owner_a;
    b_a.master_device  = 3;
    b_a.max_t          = 64;
    b_a.q8_row_bytes   = 2304;
    b_a.d_saved_xq     = &dummy_saved;
    b_a.peer_d_xq[0]   = &dummy_p0;
    b_a.peer_d_xq[1]   = nullptr;  // nullable peer slot (e.g., non-P2P host-bounce peer)
    b_a.peer_d_xq[2]   = &dummy_p2;
    b_a.n_peers        = 3;
    b_a.all_p2p_direct = false;    // hybrid topology
    b_a.sync_mode      = Tp4SyncMode::kGraphEvents;
    b_a.ev_xq_ready    = &dummy_ev;
    tp4_head_bind_epilogue_bcast_agx(b_a);

    CHECK(tp4_head_lookup_epilogue_bcast_agx(3, &dummy_owner_a, out), "exact owner lookup succeeds");
    CHECK(out.d_saved_xq == &dummy_saved && out.peer_d_xq[0] == &dummy_p0 &&
          out.peer_d_xq[1] == nullptr && out.peer_d_xq[2] == &dummy_p2 && out.n_peers == 3,
          "exact binding fields preserved");
    CHECK(!tp4_head_lookup_epilogue_bcast_agx(3, &dummy_owner_b, out), "different owner_key does not match");
    CHECK(!tp4_head_lookup_epilogue_bcast_agx(3, nullptr, out),
          "null owner_key must NOT match non-wildcard binding");

    // 2. Wildcard binding fallback (exact takes precedence over wildcard)
    Tp4HeadEpilogueBcastBinding b_wild{};
    b_wild.owner_key      = nullptr;
    b_wild.master_device  = 3;
    b_wild.max_t          = 32;
    b_wild.q8_row_bytes   = 2304;
    b_wild.d_saved_xq     = nullptr;  // nullable d_saved_xq
    b_wild.peer_d_xq[0]   = &dummy_p1;
    b_wild.n_peers        = 1;
    b_wild.all_p2p_direct = true;
    b_wild.sync_mode      = Tp4SyncMode::kBar1LocalSem;
    tp4_head_bind_epilogue_bcast_agx(b_wild);

    CHECK(tp4_head_lookup_epilogue_bcast_agx(3, &dummy_owner_a, out) && out.owner_key == &dummy_owner_a,
          "exact owner binding takes priority over wildcard");
    CHECK(tp4_head_lookup_epilogue_bcast_agx(3, &dummy_owner_b, out) && out.owner_key == nullptr &&
          out.d_saved_xq == nullptr && out.peer_d_xq[0] == &dummy_p1,
          "unmatched non-null owner falls back to wildcard");
    CHECK(tp4_head_lookup_epilogue_bcast_agx(3, nullptr, out) && out.owner_key == nullptr,
          "null owner matches wildcard binding");

    // 3. Cross-stream isolation, hybrid !all_p2p_direct receipt, peer_written_mask, one-shot consume
    Tp4HeadEpilogueBcastConsumed info_hybrid{};
    info_hybrid.saved_xq_done        = true;
    info_hybrid.peer_written_mask    = (1u << 0) | (1u << 2);  // peers 0 and 2 written; peer 1 skipped
    info_hybrid.all_peers_done       = false;
    info_hybrid.ev_xq_ready_recorded = false;  // hybrid !all_p2p_direct MUST leave event unrecorded!
    info_hybrid.sync_mode            = Tp4SyncMode::kGraphEvents;

    Tp4HeadEpilogueBcastConsumed info_s2{};
    info_s2.saved_xq_done        = false;
    info_s2.peer_written_mask    = (1u << 0);
    info_s2.all_peers_done       = true;
    info_s2.ev_xq_ready_recorded = true;
    info_s2.sync_mode            = Tp4SyncMode::kGraphEvents;

    tp4_head_note_epilogue_bcast_done_agx(3, &dummy_owner_a, &dummy_s1, &dummy_xq, 16, 16, info_hybrid);
    tp4_head_note_epilogue_bcast_done_agx(3, &dummy_owner_b, &dummy_s2, &dummy_xq, 0, 8, info_s2);

    Tp4HeadEpilogueBcastConsumed got{};
    // Wrong stream / wrong h0 / wrong T / wrong xq must fail closed without consuming!
    CHECK(!tp4_head_consume_epilogue_bcast_done_agx(3, &dummy_s2, &dummy_xq, 16, 16, &got, &dummy_owner_a),
          "cross-stream isolation rejects mismatched stream");
    CHECK(!tp4_head_consume_epilogue_bcast_done_agx(3, &dummy_s1, &dummy_xq, 0, 16, &got, &dummy_owner_a),
          "mismatched h0 rejected");
    CHECK(!tp4_head_consume_epilogue_bcast_done_agx(3, &dummy_s1, &dummy_xq, 16, 8, &got, &dummy_owner_a),
          "mismatched T rejected");
    CHECK(!tp4_head_consume_epilogue_bcast_done_agx(3, &dummy_s1, &dummy_saved, 16, 16, &got, &dummy_owner_a),
          "mismatched xq_ptr rejected");

    // Exact consume on stream 1
    CHECK(tp4_head_consume_epilogue_bcast_done_agx(3, &dummy_s1, &dummy_xq, 16, 16, &got, &dummy_owner_a),
          "exact stream1 consume succeeds");
    CHECK(got.saved_xq_done && got.peer_written_mask == 0x5u &&
          !got.all_peers_done && !got.ev_xq_ready_recorded,
          "hybrid receipt mask & ev_xq_ready_recorded=false preserved");

    // Strict one-shot: 2nd consume fails and resets output struct
    CHECK(!tp4_head_consume_epilogue_bcast_done_agx(3, &dummy_s1, &dummy_xq, 16, 16, &got, &dummy_owner_a),
          "second consume fails closed (one-shot)");
    CHECK(!got.saved_xq_done && got.peer_written_mask == 0u, "failed consume clears out struct");

    // Stream 2 receipt still intact!
    CHECK(tp4_head_consume_epilogue_bcast_done_agx(3, &dummy_s2, &dummy_xq, 0, 8, &got, &dummy_owner_b),
          "stream2 receipt survived stream1 consume");
    CHECK(!got.saved_xq_done && got.peer_written_mask == 0x1u && got.all_peers_done && got.ev_xq_ready_recorded,
          "stream2 receipt fields preserved");

    // 4. reset_pending clears pending receipts while keeping bindings intact
    tp4_head_note_epilogue_bcast_done_agx(3, &dummy_owner_a, &dummy_s1, &dummy_xq, 0, 32, info_hybrid);
    tp4_head_reset_epilogue_bcast_pending_agx(3);
    CHECK(!tp4_head_consume_epilogue_bcast_done_agx(3, &dummy_s1, &dummy_xq, 0, 32, &got, &dummy_owner_a),
          "reset_pending cleared pending receipt");
    CHECK(tp4_head_lookup_epilogue_bcast_agx(3, &dummy_owner_a, out),
          "reset_pending kept binding intact");

    // 5. Targeted unbind removes only owner_a; wildcard unbind removes remaining
    tp4_head_unbind_epilogue_bcast_agx(3, &dummy_owner_a);
    CHECK(tp4_head_lookup_epilogue_bcast_agx(3, &dummy_owner_a, out) && out.owner_key == nullptr,
          "after unbind(owner_a), lookup falls back to wildcard only");
    tp4_head_unbind_epilogue_bcast_agx(3, nullptr);
    CHECK(!tp4_head_lookup_epilogue_bcast_agx(3, &dummy_owner_a, out),
          "after unbind(nullptr), all bindings for device 3 are removed");

    std::printf("[PASS] Tp4HeadEpilogueBcastBinding registry lifecycle (exact/wildcard/nullable/cross-stream/one-shot/reset/unbind)\n");
}

void test_env_defaults() {
    set_env_var("STRATA_DEC_P2P_DIRECT_W32", nullptr);
    set_env_var("STRATA_PLE_HISTORY_REWIND", nullptr);
    strata::agx::reset_env_for_tests();
    CHECK(!strata::agx::env().dec_p2p_direct_w32, "STRATA_DEC_P2P_DIRECT_W32 default == false");
    CHECK(!strata::agx::env().ple_history_rewind, "STRATA_PLE_HISTORY_REWIND default == false");

    set_env_var("STRATA_DEC_P2P_DIRECT_W32", "1");
    set_env_var("STRATA_PLE_HISTORY_REWIND", "1");
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::env().dec_p2p_direct_w32, "STRATA_DEC_P2P_DIRECT_W32=1 parsed");
    CHECK(strata::agx::env().ple_history_rewind, "STRATA_PLE_HISTORY_REWIND=1 parsed");

    set_env_var("STRATA_DEC_P2P_DIRECT_W32", "0");
    set_env_var("STRATA_PLE_HISTORY_REWIND", "0");
    strata::agx::reset_env_for_tests();
    CHECK(!strata::agx::env().dec_p2p_direct_w32, "STRATA_DEC_P2P_DIRECT_W32=0 parsed");
    CHECK(!strata::agx::env().ple_history_rewind, "STRATA_PLE_HISTORY_REWIND=0 parsed");
    std::printf("[PASS] EnvFlags defaults & toggles (STRATA_DEC_P2P_DIRECT_W32, STRATA_PLE_HISTORY_REWIND)\n");
}

}  // namespace

int main() {
    test_ple_rewind_reference();
    test_tp4_epilogue_bcast_registry();
    test_env_defaults();
    if (g_fail == 0) {
        std::printf("[PASS] ALL PLE REWIND & TP4 EPILOGUE BCAST CPU TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] %d failure(s) detected\n", g_fail);
    return 1;
}
