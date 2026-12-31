// src/agx/tests/agx_badmit_vision_concurrency_test.cpp
// Standalone C++20 CPU unit tests (ASan+UBSan) for Vision Cohort Concurrency:
//   1. Sub-Part (A): Opt-in STRATA_BADMIT_VISION_SARATHI_YIELD=1 between-segment conveyor gate,
//      check_packed = !vision_cohort && n_segs >= 2, and bypassed-guard fail-closed refusals.
//   2. Sub-Part (B): Opt-in STRATA_BADMIT_VISION_SNAPSHOT_CLONE=1 (requiring IMAGE_KEYS=1),
//      MTP snapshot disable on vision cohorts, 2-different-FHD-screenshot 0-FOREIGN_LEAK isolation,
//      mrope_delta capture/restore, multi-image divergence clamping, and boundary-overlap refusal.

#define STRATA_BADMIT_CPU_STANDALONE 1

#include "strata/agx/badmit_driver.hpp"
#include "strata/agx/contig_snapshot_clone.hpp"
#include "strata/agx/mrope_decoupled.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>

namespace {

int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s (%s)\n", __FILE__, __LINE__, #cond, (msg));     \
            ++g_fails;                                                                             \
        }                                                                                          \
    } while (0)

void set_env_var(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v == nullptr) unsetenv(k);
    else setenv(k, v, 1);
#endif
}

struct FakeVisionSeg {
    const int64_t* tokens = nullptr;
    int64_t n = 0;
    int64_t pos0 = 0;
    std::vector<void*> stage_ss;
    const float* const* embd_rows = nullptr;
    const int32_t* mrope_table = nullptr;
    int64_t mrope_cells = 0;
};

struct MockVram {
    size_t free_bytes = 4096ULL << 20;
    size_t total_bytes = 24000ULL << 20;
    uintptr_t next_ptr = 0x20000000ULL;
    std::unordered_map<void*, size_t> allocs;

    strata::agx::ContigPoolOps make_ops() {
        strata::agx::ContigPoolOps ops{};
        ops.mem_info = [this](int, size_t& f, size_t& t) {
            f = free_bytes;
            t = total_bytes;
            return true;
        };
        ops.alloc_slab = [this](int, size_t bytes) -> void* {
            if (bytes > free_bytes) return nullptr;
            free_bytes -= bytes;
            void* p = reinterpret_cast<void*>(next_ptr);
            next_ptr += ((bytes + 4095ULL) & ~4095ULL);
            allocs[p] = bytes;
            return p;
        };
        ops.free_slab = [this](int, void* ptr) {
            auto it = allocs.find(ptr);
            if (it != allocs.end()) {
                free_bytes += it->second;
                allocs.erase(it);
            }
        };
        return ops;
    }
};

// Build a synthetic 1920x1080 FHD vision prompt (60x34 = 2040 <|image_pad|> tokens at `img_start`)
// with exact 3D M-RoPE coordinates `(t, h, w)` matching Qwen4 vision layout.
struct SyntheticFhdPrompt {
    static constexpr int64_t kImgPadId = 248056;
    static constexpr int64_t kNx = 60;
    static constexpr int64_t kNy = 34;
    static constexpr int64_t kImgToks = kNx * kNy;  // 2040

    std::vector<int64_t> ids;
    std::vector<int32_t> mrope;
    std::vector<int64_t> img_starts;
    std::vector<uint64_t> img_hashes;
    std::vector<strata::agx::ContigImageSpan> spans;
    int32_t mrope_delta = 0;
    bool delta_clean = false;

    static SyntheticFhdPrompt build(int64_t prefix_text,
                                    const std::vector<uint64_t>& digests,
                                    int64_t gap_text,
                                    int64_t suffix_text,
                                    int64_t suffix_seed = 7000,
                                    int64_t idx_block = 4) {
        SyntheticFhdPrompt p{};
        int32_t pos = 0;
        auto push_text = [&](int64_t tok) {
            p.ids.push_back(tok);
            p.mrope.push_back(pos);
            p.mrope.push_back(pos);
            p.mrope.push_back(pos);
            ++pos;
        };
        for (int64_t i = 0; i < prefix_text; ++i) push_text(100 + i);
        for (size_t k = 0; k < digests.size(); ++k) {
            if (k > 0) {
                for (int64_t g = 0; g < gap_text; ++g) push_text(5000 + static_cast<int64_t>(k) * 100 + g);
            }
            p.img_starts.push_back(static_cast<int64_t>(p.ids.size()));
            p.img_hashes.push_back(digests[k]);
            for (int64_t y = 0; y < kNy; ++y) {
                for (int64_t x = 0; x < kNx; ++x) {
                    p.ids.push_back(kImgPadId);
                    p.mrope.push_back(pos);
                    p.mrope.push_back(pos + static_cast<int32_t>(y));
                    p.mrope.push_back(pos + static_cast<int32_t>(x));
                }
            }
            pos += static_cast<int32_t>(kNx > kNy ? kNx : kNy);  // +60
        }
        for (int64_t i = 0; i < suffix_text; ++i) push_text(suffix_seed + i);
        // Append one post-prompt decode cell (n-th cell) matching badmit_load_vision_embeddings_agx.
        p.mrope.push_back(pos);
        p.mrope.push_back(pos);
        p.mrope.push_back(pos);

        const int64_t n = static_cast<int64_t>(p.ids.size());
        const bool built = strata::agx::contig_build_image_spans_agx(
            p.ids.data(), n, kImgPadId, p.img_starts.data(), p.img_hashes.data(),
            p.img_starts.size(), p.mrope.data(), static_cast<int64_t>(p.mrope.size() / 3u),
            /*encoder_rev=*/1u, p.spans);
        CHECK(built, "contig_build_image_spans_agx succeeds on valid FHD prompt");
        p.delta_clean = strata::agx::mrope_decoupled_compute_delta_agx(
            p.ids, kImgPadId, p.mrope, n, idx_block, p.mrope_delta);
        return p;
    }
};

void test_subpart_a_between_seg_vision_sarathi_guards() {
    using namespace strata::agx;

    set_env_var("STRATA_BADMIT_VISION_SARATHI_YIELD", nullptr);
    CHECK(!badmit_vision_sarathi_yield_env_agx(), "STRATA_BADMIT_VISION_SARATHI_YIELD defaults OFF");
    set_env_var("STRATA_BADMIT_VISION_SARATHI_YIELD", "0");
    CHECK(!badmit_vision_sarathi_yield_env_agx(), "STRATA_BADMIT_VISION_SARATHI_YIELD=0 stays OFF");
    set_env_var("STRATA_BADMIT_VISION_SARATHI_YIELD", "1");
    CHECK(badmit_vision_sarathi_yield_env_agx(), "STRATA_BADMIT_VISION_SARATHI_YIELD=1 enables");

    // check_packed MUST ALWAYS be false on vision cohorts.
    CHECK(!badmit_vision_conveyor_check_packed_agx(true, 1u), "vision 1-seg check_packed is false");
    CHECK(!badmit_vision_conveyor_check_packed_agx(true, 2u), "vision 2-seg check_packed is false");
    CHECK(!badmit_vision_conveyor_check_packed_agx(true, 4u), "vision 4-seg check_packed is false");
    CHECK(!badmit_vision_conveyor_check_packed_agx(false, 1u), "text 1-seg check_packed is false");
    CHECK(badmit_vision_conveyor_check_packed_agx(false, 2u), "text 2-seg check_packed is true");

    std::vector<int64_t> toks(2100, 42);
    std::vector<const float*> embd_ptrs(2100, nullptr);
    std::vector<int32_t> mrope(2101 * 3, 0);
    auto make_valid_segs = [&]() {
        std::vector<FakeVisionSeg> segs(2);
        for (auto& sg : segs) {
            sg.tokens = toks.data();
            sg.n = 2099;
            sg.pos0 = 0;
            sg.stage_ss = {reinterpret_cast<void*>(0x1), reinterpret_cast<void*>(0x2)};
            sg.embd_rows = embd_ptrs.data();
            sg.mrope_table = mrope.data();
            sg.mrope_cells = 2101;
        }
        return segs;
    };

    const auto ok_segs = make_valid_segs();
    CHECK(badmit_vision_sarathi_conveyor_eligible_agx(
              true, true, false, false, false, true, true, false, 0, ok_segs),
          "valid 2-seg FHD vision cohort passes all explicit prefill_conveyor_pp4_eligible_agx guards");

    // Bypassed-guard refusals (EVERY guard individually flipped -> MUST refuse fail-closed):
    CHECK(!badmit_vision_sarathi_conveyor_eligible_agx(
              false, true, false, false, false, true, true, false, 0, ok_segs),
          "refuse when STRATA_BADMIT_VISION_SARATHI_YIELD is off");
    CHECK(!badmit_vision_sarathi_conveyor_eligible_agx(
              true, false, false, false, false, true, true, false, 0, ok_segs),
          "refuse on single-stage (!has_next_stage)");
    CHECK(!badmit_vision_sarathi_conveyor_eligible_agx(
              true, true, true, false, false, true, true, false, 0, ok_segs),
          "refuse when hand_in active");
    CHECK(!badmit_vision_sarathi_conveyor_eligible_agx(
              true, true, false, true, false, true, true, false, 0, ok_segs),
          "refuse when DFlash2 taps active");
    CHECK(!badmit_vision_sarathi_conveyor_eligible_agx(
              true, true, false, false, true, true, true, false, 0, ok_segs),
          "refuse when stage0 embd_rows already bound");
    CHECK(!badmit_vision_sarathi_conveyor_eligible_agx(
              true, true, false, false, false, false, true, false, 0, ok_segs),
          "refuse when badmit_vision_pack is off");
    CHECK(!badmit_vision_sarathi_conveyor_eligible_agx(
              true, true, false, false, false, true, false, false, 0, ok_segs),
          "refuse when mrope_decoupled_prefill is off");
    CHECK(!badmit_vision_sarathi_conveyor_eligible_agx(
              true, true, false, false, false, true, true, true, 0, ok_segs),
          "refuse when mrope_force_global is active");
    CHECK(!badmit_vision_sarathi_conveyor_eligible_agx(
              true, true, false, false, false, true, true, false, 1, ok_segs),
          "refuse when pf_cuda_graph > 0");

    // 1-segment vision cohort MUST refuse (no between-segment boundary; matches prefill_conveyor_pp4_eligible_agx).
    {
        auto one_seg = make_valid_segs();
        one_seg.resize(1);
        CHECK(!badmit_vision_sarathi_conveyor_eligible_agx(
                  true, true, false, false, false, true, true, false, 0, one_seg),
              "refuse 1-seg vision cohort");
    }
    // Missing per-segment mrope_table, embd_rows, or short mrope_cells MUST refuse.
    {
        auto bad = make_valid_segs();
        bad[1].embd_rows = nullptr;
        CHECK(!badmit_vision_sarathi_conveyor_eligible_agx(
                  true, true, false, false, false, true, true, false, 0, bad),
              "refuse when any seg has null embd_rows");
    }
    {
        auto bad = make_valid_segs();
        bad[1].mrope_table = nullptr;
        CHECK(!badmit_vision_sarathi_conveyor_eligible_agx(
                  true, true, false, false, false, true, true, false, 0, bad),
              "refuse when any seg has null mrope_table");
    }
    {
        auto bad = make_valid_segs();
        bad[1].pos0 = 16;
        bad[1].mrope_cells = 2099 + 15;  // 1 cell short of pos0 + n.
        CHECK(!badmit_vision_sarathi_conveyor_eligible_agx(
                  true, true, false, false, false, true, true, false, 0, bad),
              "refuse when mrope_cells < pos0 + n");
    }
    {
        auto bad = make_valid_segs();
        bad[0].stage_ss.resize(kBadmitConveyorMaxStages + 1u, nullptr);
        CHECK(!badmit_vision_sarathi_conveyor_eligible_agx(
                  true, true, false, false, false, true, true, false, 0, bad),
              "refuse when stage_ss exceeds max stages");
    }

    set_env_var("STRATA_BADMIT_VISION_SARATHI_YIELD", nullptr);
}

void test_subpart_b_two_fhd_screenshots_zero_foreign_leak_and_mrope_delta() {
    using namespace strata::agx;

    // 1. Opt-in flag discipline & MTP disable on vision cohorts.
    set_env_var("STRATA_BADMIT_VISION_SNAPSHOT_CLONE", nullptr);
    CHECK(!badmit_vision_snapshot_clone_env_agx(), "STRATA_BADMIT_VISION_SNAPSHOT_CLONE defaults OFF");
    CHECK(!badmit_vision_snapshot_clone_eligible_agx(true, true, false), "default OFF blocks vision clone");
    CHECK(!badmit_vision_snapshot_clone_eligible_agx(true, false, true),
          "STRATA_CONTIG_SNAPSHOT_IMAGE_KEYS=0 blocks vision clone (0-FOREIGN_LEAK guard)");
    CHECK(!badmit_vision_snapshot_clone_eligible_agx(false, true, true), "CONTIG_SNAPSHOT_CLONE=0 blocks");
    CHECK(badmit_vision_snapshot_clone_eligible_agx(true, true, true), "all 3 flags enable vision clone");

    CHECK(!badmit_vision_snapshot_mtp_allowed_agx(true, true),
          "contig_snapshot_mtp MUST be disabled on vision cohorts");
    CHECK(!badmit_vision_snapshot_mtp_allowed_agx(true, false), "vision MTP disabled");
    CHECK(badmit_vision_snapshot_mtp_allowed_agx(false, true), "text MTP snapshot still allowed");

    set_env_var("STRATA_BADMIT_VISION_SNAPSHOT_CLONE", "1");
    CHECK(badmit_vision_snapshot_clone_env_agx(), "STRATA_BADMIT_VISION_SNAPSHOT_CLONE=1 enables");

    // 2. Mandatory 2-different-FHD-screenshot 0-FOREIGN_LEAK test.
    //    Image A and Image B are BOTH 1920x1080 (60x34 = 2040 <|image_pad|> tokens),
    //    with 100% IDENTICAL token IDs AND 100% IDENTICAL 3D M-RoPE coordinates, differing ONLY
    //    in their content digest.
    constexpr uint64_t kDigestFhdA = 0xA11CE00019201080ULL;
    constexpr uint64_t kDigestFhdB = 0xB0B0000019201080ULL;
    const auto fhd_a = SyntheticFhdPrompt::build(12, {kDigestFhdA}, 0, 48, 7000, 4);
    const auto fhd_b = SyntheticFhdPrompt::build(12, {kDigestFhdB}, 0, 48, 7000, 4);
    CHECK(fhd_a.ids == fhd_b.ids, "FHD A and FHD B intentionally share 100% identical token IDs");
    CHECK(fhd_a.mrope == fhd_b.mrope, "FHD A and FHD B share identical 1920x1080 M-RoPE grid");
    CHECK(fhd_a.delta_clean && fhd_b.delta_clean, "both FHD prompts pass mrope_decoupled_compute_delta_agx");
    CHECK(fhd_a.mrope_delta == (60 - 2040), "exact FHD mrope_delta = 60 - 2040 = -1980");

    const int64_t prompt_end = static_cast<int64_t>(fhd_a.ids.size()) - 1;
    uint64_t key_a = 0, key_b = 0;
    CHECK(contig_compute_image_prefix_key_agx(fhd_a.spans, prompt_end, key_a), "FHD A key computed");
    CHECK(contig_compute_image_prefix_key_agx(fhd_b.spans, prompt_end, key_b), "FHD B key computed");
    CHECK(key_a != 0 && key_b != 0 && key_a != key_b, "FHD A and FHD B have distinct non-zero image_key_hash");

    // Capture FHD A into ContigSnapshotPool + ContigPrefixTrie with exact mrope_delta (-1980).
    MockVram mock;
    ContigSnapshotPool pool(256ULL << 20, 1200ULL << 20, mock.make_ops());
    ContigPrefixTrie trie(64u);
    const uint64_t reg_bytes[] = {16ULL << 20};
    ContigSlabLayout layout{};
    CHECK(contig_compute_slab_layout(reg_bytes, 1, layout), "slab layout computed");

    auto make_vis_key = [&](const std::vector<int64_t>& ids, int64_t plen, uint64_t img_h) {
        ContigSnapshotKey k{};
        contig_prefix_hash128_i64(ids.data(), plen, k.prefix_hash_lo, k.prefix_hash_hi);
        k.prefix_len = plen;
        k.lora_epoch = 42;
        k.image_key_hash = img_h;
        k.kv_format = 2;
        k.stage_idx = 0;
        k.device = 0;
        return k;
    };

    const int32_t ple_a[2] = {static_cast<int32_t>(fhd_a.ids[prompt_end - 2]),
                              static_cast<int32_t>(fhd_a.ids[prompt_end - 1])};
    bool existed = false;
    auto* ent_a = pool.create_pinned(make_vis_key(fhd_a.ids, prompt_end, key_a), layout, ple_a, existed, fhd_a.mrope_delta);
    CHECK(ent_a != nullptr && !existed, "FHD A snapshot inserted");
    pool.release_sync(ent_a, false);
    trie.insert_i64(fhd_a.ids.data(), prompt_end, /*lora_epoch=*/42, key_a);

    // CRITICAL 0-FOREIGN_LEAK ASSERTION: FHD B (same resolution, identical tokens) MUST NEVER HIT FHD A.
    CHECK(pool.acquire(make_vis_key(fhd_b.ids, prompt_end, key_b)) == nullptr,
          "0-FOREIGN_LEAK: FHD B misses FHD A snapshot in pool");
    CHECK(pool.acquire(make_vis_key(fhd_b.ids, prompt_end, 0ULL)) == nullptr,
          "0-FOREIGN_LEAK: image_key_hash=0 misses FHD A snapshot in pool");
    CHECK(trie.find_matches_descending_i64(fhd_b.ids.data(), prompt_end, 42, key_b).empty(),
          "0-FOREIGN_LEAK: FHD B gets 0 matches from FHD A trie entry");
    CHECK(trie.find_matches_descending_i64(fhd_b.ids.data(), prompt_end, 42, 0ULL).empty(),
          "0-FOREIGN_LEAK: image_key_hash=0 gets 0 matches from FHD A trie entry");

    // Repeated FHD A MUST HIT both trie and pool AND restore exact mrope_delta == -1980.
    auto hits_a = trie.find_matches_descending_i64(fhd_a.ids.data(), prompt_end, 42, key_a);
    CHECK(hits_a.size() == 1u && hits_a[0].prefix_len == prompt_end, "repeated FHD A hits trie");
    auto* restored_a = pool.acquire(make_vis_key(fhd_a.ids, prompt_end, key_a));
    CHECK(restored_a != nullptr, "repeated FHD A hits snapshot pool");
    if (restored_a != nullptr) {
        CHECK(restored_a->mrope_delta == fhd_a.mrope_delta, "mrope_delta (-1980) restored bit-exact");
        pool.release_sync(restored_a, false);
    }

    // 3. Phase B image-keyed clustering:
    //    (a) [FHD A, FHD B] with identical tokens MUST NOT cluster (0 clusters -> 0 FOREIGN_LEAK).
    {
        const int64_t* seqs[2] = {fhd_a.ids.data(), fhd_b.ids.data()};
        const int64_t lens[2] = {static_cast<int64_t>(fhd_a.ids.size()), static_cast<int64_t>(fhd_b.ids.size())};
        const int64_t bp[2] = {0, 0};
        const std::vector<ContigImageSpan>* sp[2] = {&fhd_a.spans, &fhd_b.spans};
        const uint8_t dc[2] = {1u, 1u};
        auto cl = contig_cluster_vision_prefixes_agx(seqs, lens, bp, sp, dc, 2, 4, 256);
        CHECK(cl.empty(), "0-FOREIGN_LEAK: 2 different same-res FHD screenshots NEVER cluster together");
    }

    //    (b) [FHD A q1, FHD B q1, FHD A q2] (two requests on FHD A w/ different questions + stray FHD B)
    //        MUST cluster ONLY {0, 2} with key_a and exclude FHD B.
    {
        const auto fhd_a2 = SyntheticFhdPrompt::build(12, {kDigestFhdA}, 0, 64, 9000, 4);
        const int64_t* seqs[3] = {fhd_a.ids.data(), fhd_b.ids.data(), fhd_a2.ids.data()};
        const int64_t lens[3] = {static_cast<int64_t>(fhd_a.ids.size()),
                                 static_cast<int64_t>(fhd_b.ids.size()),
                                 static_cast<int64_t>(fhd_a2.ids.size())};
        const int64_t bp[3] = {0, 0, 0};
        const std::vector<ContigImageSpan>* sp[3] = {&fhd_a.spans, &fhd_b.spans, &fhd_a2.spans};
        const uint8_t dc[3] = {1u, 1u, 1u};
        auto cl = contig_cluster_vision_prefixes_agx(seqs, lens, bp, sp, dc, 3, 4, 256);
        CHECK(cl.size() == 1u, "exactly 1 cluster formed for the 2 repeated FHD A requests");
        if (cl.size() == 1u) {
            CHECK(cl[0].member_indices.size() == 2u &&
                      cl[0].member_indices[0] == 0 && cl[0].member_indices[1] == 2,
                  "cluster contains ONLY FHD A members {0, 2}, strictly excluding FHD B {1}");
            CHECK(cl[0].shared_len == 2052, "shared_len = align_down(12 + 2040, 4) = 2052");
            CHECK(cl[0].image_key_hash == key_a, "cluster carries exact non-zero FHD A image_key_hash");
        }
    }

    //    (c) Multi-image divergence: [FHD A + FHD X, FHD A + FHD Y] with identical <|image_pad|> tokens
    //        MUST clamp shared_len strictly BEFORE the diverging 2nd image.
    {
        const auto m1 = SyntheticFhdPrompt::build(12, {kDigestFhdA, 0x1111ULL}, 20, 40, 7000, 4);
        const auto m2 = SyntheticFhdPrompt::build(12, {kDigestFhdA, 0x2222ULL}, 20, 40, 7000, 4);
        CHECK(m1.ids == m2.ids, "multi-image prompts have identical token IDs across both images");
        const int64_t* seqs[2] = {m1.ids.data(), m2.ids.data()};
        const int64_t lens[2] = {static_cast<int64_t>(m1.ids.size()), static_cast<int64_t>(m2.ids.size())};
        const int64_t bp[2] = {0, 0};
        const std::vector<ContigImageSpan>* sp[2] = {&m1.spans, &m2.spans};
        const uint8_t dc[2] = {1u, 1u};
        auto cl = contig_cluster_vision_prefixes_agx(seqs, lens, bp, sp, dc, 2, 4, 256);
        CHECK(cl.size() == 1u, "multi-image shared-first-frame cluster forms cleanly");
        if (cl.size() == 1u) {
            CHECK(cl[0].shared_len <= m1.img_starts[1],
                  "0-FOREIGN_LEAK: shared_len clamped strictly before diverging 2nd image");
            CHECK(cl[0].image_key_hash == key_a, "cluster hash matches ONLY shared 1st image FHD A");
        }
    }

    //    (d) Boundary-overlap prompt (`mrope_decoupled_compute_delta_agx == false`: prefix=10,
    //        2040 image tokens -> last_img=2049, +2 trailing text tokens -> n=2052, n-1=2051,
    //        trailing idx_block=4 starts at 2048 <= 2049) MUST be rejected.
    {
        const auto boundary_a1 = SyntheticFhdPrompt::build(10, {kDigestFhdA}, 0, 2, 7000, 4);
        const auto boundary_a2 = SyntheticFhdPrompt::build(10, {kDigestFhdA}, 0, 2, 7000, 4);
        CHECK(!boundary_a1.delta_clean, "trailing QSA block overlap sets delta_clean=false");
        const int64_t* seqs[2] = {boundary_a1.ids.data(), boundary_a2.ids.data()};
        const int64_t lens[2] = {static_cast<int64_t>(boundary_a1.ids.size()),
                                 static_cast<int64_t>(boundary_a2.ids.size())};
        const int64_t bp[2] = {0, 0};
        const std::vector<ContigImageSpan>* sp[2] = {&boundary_a1.spans, &boundary_a2.spans};
        const uint8_t dc[2] = {static_cast<uint8_t>(boundary_a1.delta_clean ? 1u : 0u),
                               static_cast<uint8_t>(boundary_a2.delta_clean ? 1u : 0u)};
        auto cl = contig_cluster_vision_prefixes_agx(seqs, lens, bp, sp, dc, 2, 4, 256);
        CHECK(cl.empty(), "delta_clean=false vision prompts are excluded fail-closed from Phase B clustering");
    }

    set_env_var("STRATA_BADMIT_VISION_SNAPSHOT_CLONE", nullptr);
}

}  // namespace

int main() {
    test_subpart_a_between_seg_vision_sarathi_guards();
    test_subpart_b_two_fhd_screenshots_zero_foreign_leak_and_mrope_delta();
    if (g_fails != 0) {
        std::fprintf(stderr, "agx_badmit_vision_concurrency_test: %d FAILED\n", g_fails);
        return 1;
    }
    std::printf("agx_badmit_vision_concurrency_test: ALL PASSED (0-FOREIGN_LEAK + guards verified)\n");
    return 0;
}
