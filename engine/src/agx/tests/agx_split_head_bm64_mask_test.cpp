// src/agx/tests/agx_split_head_bm64_mask_test.cpp - Offline CPU Bit-Exact Parity & Edge-Case Suite
// for Zero-DRAM Split-Head BM=64 Per-Row Penalties & Post-</think> XGrammar Bitmask.
//
// Runs strictly offline on CPU (CUDA_VISIBLE_DEVICES="", zero GPU required) to verify:
//   1. Opt-in STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK defaults OFF (default=0, upstream-identical).
//   2. Per-verify-row exact penalties (single-slot speculative drafts + multi-slot heterogeneous
//      batches) with exact repeat_penalty=1.0 no-op fast path and fail-closed overflow (>128 unique).
//   3. Strict post-</think> XGrammar packed uint32_t bitmask isolation (31,040 B / 248,320 bits):
//      NULL inside <think>...</think> and unconstrained rows; active strictly post-</think>.
//   4. Full vocab=248,320 (124,160 + 124,160) bit-exact Top-64, argmax, non-finite, and tie-break
//      parity across T=1, 4, 8, 9, 16, 17, 32 against independent naive full-vocab DRAM oracle.
//   5. All-masked deterministic fallback (0 valid tokens, or allowed tokens all NaN/-Inf) with
//      zero NaN/garbage/OOB, plus single-allowed extreme negative finite logit survival (-1e30f).
//   6. Exact sampler.cu Top-64 host tail parity (greedy, temp, top_k, top_p, min_p, Philox, Gumbel)
//      confirming 100% grammar-valid draws even when valid_count < top_k.
//   7. Non-32-aligned split boundary (124,157 + 124,163 = 248,320) bit-exact parity.

#include "strata/agx/env.hpp"
#include "strata/agx/split_head_bm64_mask.hpp"
#include "strata/agx/split_head_tp_agx.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_failures;                                                                          \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    if (val == nullptr) _putenv_s(name, "");
    else                _putenv_s(name, val);
#else
    if (val == nullptr) unsetenv(name);
    else                setenv(name, val, 1);
#endif
}

void set_bit(std::vector<uint32_t>& words, int32_t tok) {
    const size_t w = static_cast<size_t>(tok >> 5);
    if (w < words.size()) words[w] |= (1u << (static_cast<uint32_t>(tok) & 31u));
}

bool compare_pipeline_bitexact(const strata::agx::bm64_ref::PipelineResult& got,
                               const strata::agx::bm64_ref::PipelineResult& ref,
                               int T, int k_stride, const char* label) {
    CHECK(got.out_ids.size() == ref.out_ids.size(), label);
    CHECK(got.out_vals.size() == ref.out_vals.size(), label);
    CHECK(got.argmax.size() == ref.argmax.size(), label);
    CHECK(got.all_masked.size() == ref.all_masked.size(), label);
    CHECK(got.nonfinite_row.size() == ref.nonfinite_row.size(), label);

    for (int t = 0; t < T; ++t) {
        if (got.argmax[static_cast<size_t>(t)] != ref.argmax[static_cast<size_t>(t)]) {
            std::fprintf(stderr, "[FAIL] %s row=%d argmax got=%d ref=%d\n",
                         label, t, got.argmax[static_cast<size_t>(t)], ref.argmax[static_cast<size_t>(t)]);
            ++g_failures;
            return false;
        }
        if (got.all_masked[static_cast<size_t>(t)] != ref.all_masked[static_cast<size_t>(t)]) {
            std::fprintf(stderr, "[FAIL] %s row=%d all_masked got=%u ref=%u\n",
                         label, t, got.all_masked[static_cast<size_t>(t)], ref.all_masked[static_cast<size_t>(t)]);
            ++g_failures;
            return false;
        }
        if (got.nonfinite_row[static_cast<size_t>(t)] != ref.nonfinite_row[static_cast<size_t>(t)]) {
            std::fprintf(stderr, "[FAIL] %s row=%d nonfinite got=%u ref=%u\n",
                         label, t, got.nonfinite_row[static_cast<size_t>(t)], ref.nonfinite_row[static_cast<size_t>(t)]);
            ++g_failures;
            return false;
        }
        for (int r = 0; r < k_stride; ++r) {
            const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(k_stride) + static_cast<size_t>(r);
            const int32_t gid = got.out_ids[idx];
            const int32_t rid = ref.out_ids[idx];
            const uint32_t gbits = strata::agx::bm64_f32_to_u32(got.out_vals[idx]);
            const uint32_t rbits = strata::agx::bm64_f32_to_u32(ref.out_vals[idx]);
            if (gid != rid || gbits != rbits) {
                std::fprintf(stderr,
                             "[FAIL] %s row=%d rank=%d got=(id=%d,bits=0x%08x,val=%.6g) ref=(id=%d,bits=0x%08x,val=%.6g)\n",
                             label, t, r, gid, gbits, got.out_vals[idx], rid, rbits, ref.out_vals[idx]);
                ++g_failures;
                return false;
            }
            // Output Top-64 values must NEVER contain NaN.
            if (std::isnan(got.out_vals[idx])) {
                std::fprintf(stderr, "[FAIL] %s row=%d rank=%d produced NaN\n", label, t, r);
                ++g_failures;
                return false;
            }
        }
    }
    return true;
}

bool test_1_default_off_and_env_toggle() {
    set_env_var("STRATA_SPLIT_HEAD_BM64_TOPK64", nullptr);
    set_env_var("STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK", nullptr);
    strata::agx::reset_env_for_tests();
    CHECK(!strata::agx::env().split_head_bm64_topk64, "STRATA_SPLIT_HEAD_BM64_TOPK64 must default OFF");
    CHECK(!strata::agx::env().split_head_bm64_grammar_mask, "STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK must default OFF");

    set_env_var("STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK", "1");
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::env().split_head_bm64_grammar_mask, "STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK=1 must enable");

    set_env_var("STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK", "0");
    strata::agx::reset_env_for_tests();
    CHECK(!strata::agx::env().split_head_bm64_grammar_mask, "STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK=0 must disable");

    set_env_var("STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK", nullptr);
    strata::agx::reset_env_for_tests();
    std::printf("[PASS] Test 1: default=0 opt-in gate & env toggle\n");
    return true;
}

bool test_2_penalties_noop_and_overflow() {
    using namespace strata::agx;
    constexpr int V = kBm64DefaultVocab;

    // 1. Exact repeat_penalty=1.0 && freq=0.0 && present=0.0 no-op fast path.
    const int32_t hist[] = {10, 20, 10, 30, -1, V + 5, 10};
    cuda::Topk64PenaltyRow row{};
    CHECK(pack_bm64_penalty_row_exact(hist, 7, 64, 1.0f, 0.0f, 0.0f, V, row) == Bm64PenaltyPackStatus::kNoOp,
          "repeat=1.0/freq=0/present=0 must take exact kNoOp fast path");
    CHECK(row.n_entries == 0, "kNoOp must leave n_entries==0");
    CHECK(!cuda::pack_topk64_penalty_row(hist, 7, 64, 1.0f, 0.0f, 0.0f, V, row),
          "legacy pack_topk64_penalty_row agrees on kNoOp");

    // 2. Exact deduplication, counting, and invalid-ID filtering.
    CHECK(pack_bm64_penalty_row_exact(hist, 7, 64, 1.15f, 0.2f, 0.5f, V, row) == Bm64PenaltyPackStatus::kActive,
          "active penalties must pack cleanly");
    CHECK(row.n_entries == 3 && row.tok_id[0] == 10 && row.count[0] == 3 &&
          row.tok_id[1] == 20 && row.count[1] == 1 && row.tok_id[2] == 30 && row.count[2] == 1,
          "deduplicated token counts must be exact");

    // 3. Exact 128-unique capacity passes, 129-unique fails closed with kOverflow.
    std::vector<int32_t> h128(128);
    for (int i = 0; i < 128; ++i) h128[static_cast<size_t>(i)] = i * 19 + 3;
    CHECK(pack_bm64_penalty_row_exact(h128.data(), 128, 256, 1.1f, 0.0f, 0.0f, V, row) == Bm64PenaltyPackStatus::kActive,
          "128 unique tokens in penalty_last_n=256 window must pack cleanly");
    CHECK(row.n_entries == 128, "all 128 unique tokens retained");

    std::vector<int32_t> h129 = h128;
    h129.push_back(248319);
    CHECK(pack_bm64_penalty_row_exact(h129.data(), 129, 256, 1.1f, 0.0f, 0.0f, V, row) == Bm64PenaltyPackStatus::kOverflow,
          "129 unique tokens must fail closed with kOverflow");

    // 4. Invalid repeat <= 0 or NaN fails closed with kOverflow.
    CHECK(pack_bm64_penalty_row_exact(hist, 7, 64, 0.0f, 0.1f, 0.0f, V, row) == Bm64PenaltyPackStatus::kOverflow,
          "repeat=0.0 must fail closed");
    CHECK(pack_bm64_penalty_row_exact(hist, 7, 64, -1.2f, 0.0f, 0.0f, V, row) == Bm64PenaltyPackStatus::kOverflow,
          "negative repeat must fail closed");
    CHECK(pack_bm64_penalty_row_exact(hist, 7, 64, std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f, V, row) ==
              Bm64PenaltyPackStatus::kOverflow,
          "NaN repeat must fail closed");

    // 5. IEEE-754 exact sign behavior (multiply non-positive, divide positive; repeat=1.0 bit-identical).
    const float test_vals[] = {-12.5f, -0.0f, +0.0f, 0.125f, 7.25f};
    for (float x : test_vals) {
        const float y_noop = bm64_apply_penalties_exact(x, 3, 1.0f, 0.0f, 0.0f);
        CHECK(bm64_f32_to_u32(y_noop) == bm64_f32_to_u32(x), "repeat=1.0/freq=0/present=0 must preserve float bits");
        const float y_fp = bm64_apply_penalties_exact(x, 4, 1.25f, 0.15f, 0.35f);
        float expected = (x <= 0.0f) ? (x * 1.25f) : (x / 1.25f);
        expected -= 4.0f * 0.15f + 0.35f;
        CHECK(bm64_f32_to_u32(y_fp) == bm64_f32_to_u32(expected), "penalty formula must match sampler.cu bit-for-bit");
    }

    // 6. Per-verify-row speculative history accumulation (SGLang #52054):
    //    Slot 0 (penalized, 3 draft rows) + Slot 1 (repeat=1.0 no-op, 2 draft rows).
    const int row_slots[5] = {0, 0, 0, 1, 1};
    const int32_t win_toks[5] = {500, 500, 600, 700, 700};
    const int32_t tail0[2] = {400, 500};
    const int32_t tail1[2] = {700, 800};
    const int32_t* tails[2] = {tail0, tail1};
    const int64_t tail_lens[2] = {2, 2};
    const Bm64PenaltyParams sparams[2] = {
        {64, 1.2f, 0.1f, 0.3f},  // slot 0: active penalties
        {64, 1.0f, 0.0f, 0.0f},  // slot 1: exact no-op fast path
    };
    cuda::Topk64PenaltyTable ptab{};
    CHECK(pack_bm64_verify_window_penalties(5, row_slots, win_toks, 2, tails, tail_lens, sparams, V, ptab),
          "mixed multi-slot speculative window must pack cleanly");
    CHECK(ptab.active_mask == 0x7ull, "only slot 0 rows (bits 0..2) active; slot 1 rows (bits 3..4) strictly no-op");
    // Row 0 sees {400, 500, 500} -> count(500)=2
    // Row 1 sees {400, 500, 500, 500} -> count(500)=3
    // Row 2 sees {400, 500, 500, 500, 600} -> count(500)=3, count(600)=1
    auto find_cnt = [](const cuda::Topk64PenaltyRow& pr, int32_t tok) -> int {
        for (int e = 0; e < pr.n_entries; ++e) if (pr.tok_id[e] == tok) return static_cast<int>(pr.count[e]);
        return 0;
    };
    CHECK(find_cnt(ptab.rows[0], 500) == 2 && find_cnt(ptab.rows[0], 400) == 1 && find_cnt(ptab.rows[0], 600) == 0,
          "spec row 0 progressive count mismatch");
    CHECK(find_cnt(ptab.rows[1], 500) == 3 && find_cnt(ptab.rows[1], 600) == 0,
          "spec row 1 progressive count mismatch");
    CHECK(find_cnt(ptab.rows[2], 500) == 3 && find_cnt(ptab.rows[2], 600) == 1,
          "spec row 2 progressive count mismatch");

    std::printf("[PASS] Test 2: repeat_penalty=1.0 fast path, overflow guard, & SGLang #52054 per-row spec counts\n");
    return true;
}

bool test_3_post_think_grammar_isolation() {
    using namespace strata::agx;
    constexpr int V = kBm64DefaultVocab;
    constexpr uint32_t kWords = bm64_bitmask_words_for_vocab(V);
    CHECK(kWords == 7760u && bm64_bitmask_bytes_for_vocab(V) == 31040u,
          "vocab=248,320 bitmask geometry must be 7760 words / 31,040 B");

    std::vector<uint32_t> json_mask(kWords, 0u);
    set_bit(json_mask, 123);
    set_bit(json_mask, 248319);

    cuda::Topk64GrammarMaskTable gtab{};
    // Row 0: unconstrained (even if caller passes non-null pointer -> MUST be forced NULL!)
    pack_bm64_grammar_row_mask(gtab, 0, Bm64GrammarPhase::kUnconstrained, json_mask.data(), kWords);
    // Row 1: inside <think>...</think> (even if caller passes non-null pointer -> MUST be forced NULL!)
    pack_bm64_grammar_row_mask(gtab, 1, Bm64GrammarPhase::kInThink, json_mask.data(), kWords);
    // Row 2: strictly post-</think> JSON schema -> MUST activate!
    pack_bm64_grammar_row_mask(gtab, 2, Bm64GrammarPhase::kPostThinkMask, json_mask.data(), kWords);

    CHECK(gtab.row_bitmask[0] == nullptr && ((gtab.active_mask >> 0) & 1ull) == 0ull,
          "unconstrained row must keep NULL bitmask pointer");
    CHECK(gtab.row_bitmask[1] == nullptr && ((gtab.active_mask >> 1) & 1ull) == 0ull,
          "in-<think> row must strictly force NULL bitmask pointer");
    CHECK(gtab.row_bitmask[2] == json_mask.data() && ((gtab.active_mask >> 2) & 1ull) == 1ull &&
          gtab.mask_words == kWords,
          "post-</think> row must activate exact 31,040 B bitmask");

    std::printf("[PASS] Test 3: strict post-</think> grammar bitmask isolation (31,040 B / 248,320 bits)\n");
    return true;
}

bool run_mixed_batch_parity_for_T(int T, int split0, int split1, uint32_t seed, const char* label) {
    using namespace strata::agx;
    const int V = split0 + split1;
    const uint32_t n_words = bm64_bitmask_words_for_vocab(V);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 3.5f);

    // Raw FP32 logits [T, V]
    std::vector<float> raw_logits(static_cast<size_t>(T) * static_cast<size_t>(V));
    for (float& x : raw_logits) x = nd(rng);

    // Build heterogeneous rows:
    //   mode 0: unconstrained + repeat=1.0 no-op
    //   mode 1: inside <think>...</think> + active speculative penalties (NULL grammar mask)
    //   mode 2: post-</think> JSON sparse mask (1..500 allowed tokens) + repeat=1.0 no-op
    //   mode 3: post-</think> JSON mask + active per-row speculative penalties (progressive draft counts!)
    //   mode 4: post-</think> tie-breaking + boundary-straddling allowed tokens + raw NaN/Inf injection
    std::vector<std::vector<uint32_t>> masks(static_cast<size_t>(T));
    std::vector<const uint32_t*> mask_ptrs(static_cast<size_t>(T), nullptr);
    std::vector<Bm64GrammarPhase> phases(static_cast<size_t>(T), Bm64GrammarPhase::kUnconstrained);
    std::vector<std::vector<int32_t>> row_histories(static_cast<size_t>(T));
    std::vector<Bm64PenaltyParams> row_pen_params(static_cast<size_t>(T));

    cuda::Topk64PenaltyTable ptab{};
    cuda::Topk64GrammarMaskTable gtab{};
    gtab.mask_words = n_words;

    // Boundary tokens touching 0, 31/32, 511/512, 4095/4096, half-split boundary, and V-1.
    const int32_t edge_toks[] = {
        0, 1, 31, 32, 63, 64, 511, 512, 4095, 4096,
        split0 - 2, split0 - 1, split0, split0 + 1, split0 + 31, split0 + 32,
        V - 65, V - 64, V - 32, V - 2, V - 1};

    for (int t = 0; t < T; ++t) {
        const int mode = t % 5;
        float* row = raw_logits.data() + static_cast<size_t>(t) * static_cast<size_t>(V);

        if (mode == 0) {
            phases[static_cast<size_t>(t)] = Bm64GrammarPhase::kUnconstrained;
            row_pen_params[static_cast<size_t>(t)] = {64, 1.0f, 0.0f, 0.0f};
            // Populate unused history to verify no-op skips it.
            row_histories[static_cast<size_t>(t)] = {10, 20, 30, 10};
        } else if (mode == 1) {
            phases[static_cast<size_t>(t)] = Bm64GrammarPhase::kInThink;
            // Even with a dummy mask vector passed to packer, kInThink MUST stay NULL!
            masks[static_cast<size_t>(t)].assign(n_words, 0u);
            set_bit(masks[static_cast<size_t>(t)], 42);
            mask_ptrs[static_cast<size_t>(t)] = masks[static_cast<size_t>(t)].data();
            row_pen_params[static_cast<size_t>(t)] = {64, 1.18f, 0.25f, 0.40f};
            // Simulate progressive speculative draft tokens plus high-logit tokens that get penalized.
            std::vector<int32_t> h;
            for (int j = 0; j < 12 + (t % 7); ++j) {
                const int32_t tok = edge_toks[static_cast<size_t>((j + t) % (sizeof(edge_toks) / sizeof(edge_toks[0])))];
                h.push_back(tok);
                if (j % 3 == 0) h.push_back(tok);  // repeat to test count > 1
                row[tok] = (j % 2 == 0) ? 14.5f : -2.5f;
            }
            row_histories[static_cast<size_t>(t)] = std::move(h);
        } else if (mode == 2) {
            phases[static_cast<size_t>(t)] = Bm64GrammarPhase::kPostThinkMask;
            masks[static_cast<size_t>(t)].assign(n_words, 0u);
            // Sparse JSON allowed set: e.g. 7, 35, 90, or 600 allowed tokens across both halves.
            const int n_allow = (t == 2) ? 7 : ((t == 7) ? 35 : ((t == 12) ? 1 : 180));
            for (int j = 0; j < n_allow; ++j) {
                const int32_t tok = (j < static_cast<int>(sizeof(edge_toks) / sizeof(edge_toks[0])))
                                        ? edge_toks[static_cast<size_t>(j)]
                                        : static_cast<int32_t>((static_cast<uint32_t>(j) * 7919u + static_cast<uint32_t>(t) * 131u) %
                                                               static_cast<uint32_t>(V));
                set_bit(masks[static_cast<size_t>(t)], tok);
            }
            // Place giant logits on forbidden tokens to prove bitmask suppresses them completely!
            for (int f = 0; f < 32; ++f) {
                const int32_t bad = (f * 6151 + 17) % V;
                if (!bm64_bitmask_allows(masks[static_cast<size_t>(t)].data(), n_words, bad)) {
                    row[bad] = 999.0f;
                }
            }
            mask_ptrs[static_cast<size_t>(t)] = masks[static_cast<size_t>(t)].data();
            row_pen_params[static_cast<size_t>(t)] = {0, 1.0f, 0.0f, 0.0f};
        } else if (mode == 3) {
            phases[static_cast<size_t>(t)] = Bm64GrammarPhase::kPostThinkMask;
            masks[static_cast<size_t>(t)].assign(n_words, 0u);
            // Allow 128 tokens including all edge tokens; penalize half of them so ranking swaps!
            std::vector<int32_t> h;
            for (int j = 0; j < 128; ++j) {
                const int32_t tok = (j < static_cast<int>(sizeof(edge_toks) / sizeof(edge_toks[0])))
                                        ? edge_toks[static_cast<size_t>(j)]
                                        : static_cast<int32_t>((static_cast<uint32_t>(j) * 1777u + static_cast<uint32_t>(t) * 257u) %
                                                               static_cast<uint32_t>(V));
                set_bit(masks[static_cast<size_t>(t)], tok);
                if (j % 4 == 0 && h.size() < 60) {
                    row[tok] = 15.0f;
                    h.push_back(tok);
                    h.push_back(tok);
                    h.push_back(tok);  // repeated 3x -> penalized below unpenalized peers!
                } else if (j % 4 == 1) {
                    row[tok] = 12.0f;  // unpenalized allowed peer should beat penalized 15.0!
                }
            }
            mask_ptrs[static_cast<size_t>(t)] = masks[static_cast<size_t>(t)].data();
            row_pen_params[static_cast<size_t>(t)] = {64, 1.35f, 0.45f, 0.80f};
            row_histories[static_cast<size_t>(t)] = std::move(h);
        } else {
            // mode 4: exact tie-breaking across halves + raw NaN/Inf on masked-out AND allowed tokens!
            phases[static_cast<size_t>(t)] = Bm64GrammarPhase::kPostThinkMask;
            masks[static_cast<size_t>(t)].assign(n_words, 0u);
            for (int32_t tok : edge_toks) set_bit(masks[static_cast<size_t>(t)], tok);
            // Inject exact equal logits across both halves -> smaller global ID MUST win!
            row[31] = 22.0f;
            row[split0 - 1] = 22.0f;
            row[split0] = 22.0f;
            row[V - 1] = 22.0f;
            // Inject raw NaN on a masked-out token (must still set raw nonfinite_row==1!)
            const int32_t masked_nan_tok = 777;
            if (!bm64_bitmask_allows(masks[static_cast<size_t>(t)].data(), n_words, masked_nan_tok)) {
                row[masked_nan_tok] = std::numeric_limits<float>::quiet_NaN();
            }
            // Inject raw -Inf on an allowed token (must be dropped from Top-64, not corrupting sort!)
            row[split0 + 1] = -std::numeric_limits<float>::infinity();
            mask_ptrs[static_cast<size_t>(t)] = masks[static_cast<size_t>(t)].data();
            row_pen_params[static_cast<size_t>(t)] = {32, 1.0f, 0.30f, 0.25f};  // repeat=1.0 with freq+present!
            row_histories[static_cast<size_t>(t)] = {31, split0, split0};
        }

        const Bm64PenaltyPackStatus pst = pack_bm64_penalty_row_exact(
            row_histories[static_cast<size_t>(t)].data(),
            static_cast<int>(row_histories[static_cast<size_t>(t)].size()),
            row_pen_params[static_cast<size_t>(t)].penalty_last_n,
            row_pen_params[static_cast<size_t>(t)].penalty_repeat,
            row_pen_params[static_cast<size_t>(t)].penalty_freq,
            row_pen_params[static_cast<size_t>(t)].penalty_present,
            V, ptab.rows[t]);
        CHECK(pst != Bm64PenaltyPackStatus::kOverflow, "test row unexpectedly overflowed");
        if (pst == Bm64PenaltyPackStatus::kActive) ptab.active_mask |= (1ull << t);
        pack_bm64_grammar_row_mask(gtab, t, phases[static_cast<size_t>(t)], mask_ptrs[static_cast<size_t>(t)], n_words);
    }

    const auto got = bm64_ref::run_bm64_split_head_cpu(
        raw_logits.data(), T, split0, split1, cuda::kTopk64MaxK, &ptab, &gtab);
    const auto ref = bm64_ref::run_naive_full_vocab_oracle_cpu(
        raw_logits.data(), T, V, cuda::kTopk64MaxK, row_histories, row_pen_params, phases, mask_ptrs, n_words);

    if (!compare_pipeline_bitexact(got, ref, T, cuda::kTopk64MaxK, label)) return false;

    // Extra grammar-validity check: EVERY non-sentinel token in Top-64 for every post-</think> row MUST satisfy the mask!
    for (int t = 0; t < T; ++t) {
        if (phases[static_cast<size_t>(t)] != Bm64GrammarPhase::kPostThinkMask) continue;
        for (int r = 0; r < cuda::kTopk64MaxK; ++r) {
            const int32_t id = got.out_ids[static_cast<size_t>(t) * cuda::kTopk64MaxK + static_cast<size_t>(r)];
            if (id == V) continue;  // sentinel
            CHECK(bm64_bitmask_allows(mask_ptrs[static_cast<size_t>(t)], n_words, id),
                  "Top-64 emitted a grammar-forbidden token!");
        }
        if ((t % 5) == 4) {
            CHECK(got.nonfinite_row[static_cast<size_t>(t)] == 1u,
                  "raw NaN on masked-out token must still trigger raw nonfinite_row");
        }
    }
    return true;
}

bool test_4_full_vocab_T1_to_T32_parity() {
    using namespace strata::agx;
    constexpr int V = kBm64DefaultVocab;
    constexpr int H0 = V / 2;  // 124,160
    constexpr int H1 = V - H0; // 124,160
    const int Ts[] = {1, 4, 8, 9, 16, 17, 32};
    for (int T : Ts) {
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "vocab=248320 split=124160+124160 T=%d", T);
        if (!run_mixed_batch_parity_for_T(T, H0, H1, 20261225u + static_cast<uint32_t>(T) * 97u, lbl)) return false;
    }
    std::printf("[PASS] Test 4: vocab=248,320 bit-exact parity across T=1,4,8,9,16,17,32 (mixed <think>/JSON/penalties/NaN)\n");
    return true;
}

bool test_5_all_masked_and_extreme_negative_fallback() {
    using namespace strata::agx;
    constexpr int V = kBm64DefaultVocab;
    constexpr int H0 = V / 2;
    constexpr int H1 = V - H0;
    constexpr uint32_t kWords = bm64_bitmask_words_for_vocab(V);
    constexpr int T = 4;

    std::vector<float> raw(static_cast<size_t>(T) * static_cast<size_t>(V), 1.5f);
    std::vector<uint32_t> mask_empty(kWords, 0u);
    std::vector<uint32_t> mask_nan_only(kWords, 0u);
    set_bit(mask_nan_only, 500);
    set_bit(mask_nan_only, H0 + 700);
    std::vector<uint32_t> mask_one_neg(kWords, 0u);
    set_bit(mask_one_neg, H0 + 12345);
    std::vector<uint32_t> mask_valid(kWords, 0u);
    set_bit(mask_valid, 77);
    set_bit(mask_valid, V - 1);

    // Row 0: all-zero bitmask -> all_masked=1, argmax=0, all sentinels, zero NaN!
    // Row 1: 2 allowed tokens, one is NaN and one is -Inf -> all_masked=1, nonfinite=1, argmax=0, zero NaN!
    raw[1 * static_cast<size_t>(V) + 500] = std::numeric_limits<float>::quiet_NaN();
    raw[1 * static_cast<size_t>(V) + H0 + 700] = -std::numeric_limits<float>::infinity();
    // Row 2: 1 allowed token with huge negative finite logit -1e30f -> NOT all-masked! Must survive!
    raw[2 * static_cast<size_t>(V) + H0 + 12345] = -1e30f;
    // Row 3: 2 allowed finite tokens, tie at +0.0f vs -0.0f -> smaller global id (77) wins!
    raw[3 * static_cast<size_t>(V) + 77] = -0.0f;
    raw[3 * static_cast<size_t>(V) + V - 1] = +0.0f;

    cuda::Topk64GrammarMaskTable gtab{};
    gtab.mask_words = kWords;
    pack_bm64_grammar_row_mask(gtab, 0, Bm64GrammarPhase::kPostThinkMask, mask_empty.data(), kWords);
    pack_bm64_grammar_row_mask(gtab, 1, Bm64GrammarPhase::kPostThinkMask, mask_nan_only.data(), kWords);
    pack_bm64_grammar_row_mask(gtab, 2, Bm64GrammarPhase::kPostThinkMask, mask_one_neg.data(), kWords);
    pack_bm64_grammar_row_mask(gtab, 3, Bm64GrammarPhase::kPostThinkMask, mask_valid.data(), kWords);

    const auto got = bm64_ref::run_bm64_split_head_cpu(raw.data(), T, H0, H1, cuda::kTopk64MaxK, nullptr, &gtab);
    const std::vector<std::vector<int32_t>> empty_h(T);
    const std::vector<Bm64PenaltyParams> empty_p(T);
    const std::vector<Bm64GrammarPhase> ph(T, Bm64GrammarPhase::kPostThinkMask);
    const std::vector<const uint32_t*> mps = {
        mask_empty.data(), mask_nan_only.data(), mask_one_neg.data(), mask_valid.data()};
    const auto ref = bm64_ref::run_naive_full_vocab_oracle_cpu(
        raw.data(), T, V, cuda::kTopk64MaxK, empty_h, empty_p, ph, mps, kWords);

    if (!compare_pipeline_bitexact(got, ref, T, cuda::kTopk64MaxK, "all_masked_edge_cases")) return false;

    CHECK(got.all_masked[0] == 1u && got.argmax[0] == 0 && got.out_ids[0] == V &&
          bm64_f32_to_u32(got.out_vals[0]) == 0xff800000u,
          "row 0 all-zero bitmask must flag all_masked=1 with deterministic argmax=0 and -inf sentinel");
    CHECK(got.all_masked[1] == 1u && got.nonfinite_row[1] == 1u && got.argmax[1] == 0,
          "row 1 allowed-tokens-all-NaN/-Inf must flag all_masked=1 and nonfinite=1");
    CHECK(got.all_masked[2] == 0u && got.argmax[2] == H0 + 12345 && got.out_ids[2 * 64 + 1] == V,
          "row 2 single -1e30f allowed token must survive as rank-0 candidate");
    CHECK(got.all_masked[3] == 0u && got.argmax[3] == 77,
          "row 3 -0.0f/+0.0f tie must resolve to smaller global vocab ID");

    // Verify host sampler deterministic fallback on all-masked rows (zero NaN/garbage).
    strata::kernels::SamplerParams sp{};
    sp.greedy = false;
    sp.temperature = 0.8f;
    sp.top_k = 20;
    sp.top_p = 0.9f;
    sp.seed = 42u;
    const auto sr0 = bm64_sample_from_topk64_host(got.out_ids.data(), got.out_vals.data(), 64, V, V, sp, 0u,
                                                  got.all_masked[0] != 0u, /*fallback=*/0);
    CHECK(sr0.all_masked && sr0.valid_count == 0 && sr0.token == 0,
          "sampler must return deterministic all_masked fallback without NaN/garbage");
    const auto sr2 = bm64_sample_from_topk64_host(got.out_ids.data() + 2 * 64, got.out_vals.data() + 2 * 64,
                                                  64, V, V, sp, 2u, got.all_masked[2] != 0u, 0);
    CHECK(!sr2.all_masked && sr2.valid_count == 1 && sr2.token == H0 + 12345,
          "sampler on 1-token sparse mask must pick that exact token");

    std::printf("[PASS] Test 5: all-masked deterministic fallback, NaN/-Inf allowed guard, & -1e30f survival\n");
    return true;
}

bool test_6_sampler_tail_parity_on_sparse_grammar_masks() {
    using namespace strata::agx;
    constexpr int V = kBm64DefaultVocab;
    constexpr int H0 = V / 2;
    constexpr int H1 = V - H0;
    constexpr uint32_t kWords = bm64_bitmask_words_for_vocab(V);

    std::mt19937 rng(987654321u);
    std::normal_distribution<float> nd(0.0f, 2.5f);
    std::vector<float> raw(static_cast<size_t>(V));
    for (float& x : raw) x = nd(rng);

    const int valid_counts[] = {1, 3, 12, 64, 500};
    for (int vc : valid_counts) {
        std::vector<uint32_t> mask(kWords, 0u);
        for (int j = 0; j < vc; ++j) {
            const int32_t tok = static_cast<int32_t>((static_cast<uint32_t>(j) * 499u + 13u) % static_cast<uint32_t>(V));
            set_bit(mask, tok);
        }
        cuda::Topk64GrammarMaskTable gtab{};
        gtab.mask_words = kWords;
        pack_bm64_grammar_row_mask(gtab, 0, Bm64GrammarPhase::kPostThinkMask, mask.data(), kWords);

        const auto bm = bm64_ref::run_bm64_split_head_cpu(raw.data(), 1, H0, H1, cuda::kTopk64MaxK, nullptr, &gtab);
        const auto rf = bm64_ref::run_naive_full_vocab_oracle_cpu(
            raw.data(), 1, V, cuda::kTopk64MaxK, {{}}, {Bm64PenaltyParams{}},
            {Bm64GrammarPhase::kPostThinkMask}, {mask.data()}, kWords);

        strata::kernels::SamplerParams configs[4]{};
        // Config 0: greedy
        configs[0].greedy = true; configs[0].temperature = 0.0f;
        // Config 1: top_k=20, top_p=0.9, min_p=0.05, temp=0.7, Philox
        configs[1].greedy = false; configs[1].top_k = 20; configs[1].top_p = 0.9f;
        configs[1].min_p = 0.05f; configs[1].temperature = 0.7f; configs[1].seed = 1234567ull;
        // Config 2: top_k=0 (capped at 64), top_p=0.95, temp=1.0, Philox
        configs[2].greedy = false; configs[2].top_k = 0; configs[2].top_p = 0.95f;
        configs[2].min_p = 0.0f; configs[2].temperature = 1.0f; configs[2].seed = 7654321ull;
        // Config 3: Gumbel-max coupling
        configs[3].greedy = false; configs[3].top_k = 40; configs[3].top_p = 0.92f;
        configs[3].min_p = 0.02f; configs[3].temperature = 0.85f; configs[3].seed = 0xCAFEBABEull; configs[3].gumbel = true;

        for (int c = 0; c < 4; ++c) {
            for (uint64_t ctr = 0; ctr < 16; ++ctr) {
                const auto s_bm = bm64_sample_from_topk64_host(
                    bm.out_ids.data(), bm.out_vals.data(), 64, V, V, configs[c], ctr, bm.all_masked[0] != 0u, 0);
                const auto s_rf = bm64_sample_from_topk64_host(
                    rf.out_ids.data(), rf.out_vals.data(), 64, V, V, configs[c], ctr, rf.all_masked[0] != 0u, 0);
                CHECK(!s_bm.all_masked && s_bm.token == s_rf.token && s_bm.valid_count == s_rf.valid_count,
                      "sampler draw from BM=64 Top-64 must match full-vocab oracle identically");
                CHECK(bm64_bitmask_allows(mask.data(), kWords, s_bm.token),
                      "sampled token MUST be 100% grammar-valid");
            }
        }
    }

    std::printf("[PASS] Test 6: exact sampler.cu Top-64 tail parity (greedy/top_k/top_p/min_p/Philox/Gumbel, 100%% grammar-valid)\n");
    return true;
}

bool test_7_non32_aligned_split_boundary() {
    using namespace strata::agx;
    // Odd split: 124,157 + 124,163 = 248,320 (non-32-aligned vocab_offset!) across T=18 (2 chunks: 16 + 2).
    if (!run_mixed_batch_parity_for_T(18, 124157, 124163, 20269999u, "non32_aligned_split_124157+124163_T18")) {
        return false;
    }
    std::printf("[PASS] Test 7: non-32-aligned split boundary (124,157 + 124,163 = 248,320, T=18) bit-exact parity\n");
    return true;
}

bool test_8_stride_and_sampling_eligibility_guards() {
    using namespace strata::agx;
    CHECK(bm64_bitmask_words_for_vocab(248320) == 7760u, "logical words for 248,320 must be 7760");
    CHECK(bm64_bitmask_stride_words(248320) == 7776u, "128B-padded stride for 248,320 must be 7776 u32 words");
    CHECK((bm64_bitmask_stride_words(248320) * sizeof(uint32_t)) % 128u == 0u, "stride must be 128B aligned");

    strata::kernels::SamplerParams sp{};
    sp.greedy = true; sp.temperature = 0.0f; sp.top_k = 0;
    CHECK(bm64_sampling_top64_exact_eligible(sp), "greedy top_k=0 must be 0-ULP Top-64 eligible");

    sp.greedy = false; sp.temperature = 0.7f; sp.top_k = 20;
    CHECK(bm64_sampling_top64_exact_eligible(sp), "sampled top_k=20 must be eligible");

    sp.top_k = 64;
    CHECK(bm64_sampling_top64_exact_eligible(sp), "sampled top_k=64 must be eligible");

    sp.top_k = 65;
    CHECK(!bm64_sampling_top64_exact_eligible(sp), "sampled top_k=65 must fail closed to full logits");

    sp.top_k = 0;
    CHECK(!bm64_sampling_top64_exact_eligible(sp), "sampled top_k<=0 (full-vocab top_p) must fail closed");

    float dummy_bias = 1.0f;
    sp.top_k = 20; sp.logit_bias = &dummy_bias;
    CHECK(!bm64_sampling_top64_exact_eligible(sp), "non-null logit_bias must fail closed");

    std::printf("[PASS] Test 8: 128B-padded stride (7776 u32) & strict 0-ULP sampling eligibility guards\n");
    return true;
}

bool test_9_tp_topology_planner_and_flash_sampling_ref() {
    using namespace strata::agx;
    constexpr int V = 248320;
    constexpr uint64_t kRowB = 1680ull;  // Q6_K K=2048 -> 8 * 210 B
    constexpr uint64_t kScratch = 28ull * 1024ull * 1024ull;
    const int devs4[4] = {0, 1, 2, 3};

    // 1. All 5 new TP/FlashSampling env flags must default OFF / safe values.
    set_env_var("STRATA_SPLIT_HEAD_TP4", nullptr);
    set_env_var("STRATA_SPLIT_HEAD_TP4_MASK", nullptr);
    set_env_var("STRATA_SPLIT_HEAD_TP4_ROWS", nullptr);
    set_env_var("STRATA_SPLIT_HEAD_TP4_MIN_FREE_MIB", nullptr);
    set_env_var("STRATA_SPLIT_HEAD_FLASH_SAMPLING", nullptr);
    reset_env_for_tests();
    CHECK(!env().split_head_tp4, "STRATA_SPLIT_HEAD_TP4 must default OFF");
    CHECK(!env().split_head_flash_sampling, "STRATA_SPLIT_HEAD_FLASH_SAMPLING must default OFF");
    CHECK(env().split_head_tp4_mask == 0x9u, "STRATA_SPLIT_HEAD_TP4_MASK must default to 0x9 (2-way safe)");
    CHECK(env().split_head_tp4_min_free_mib == 900ull, "STRATA_SPLIT_HEAD_TP4_MIN_FREE_MIB must default to 900");

    // 2. Default 2-way (0x9): {stage0, master=stage3}, 124,160 + 124,160.
    const uint64_t plenty[4] = {4ull << 30, 4ull << 30, 4ull << 30, 4ull << 30};
    const auto p_tp2 = plan_split_head_tp_topology(devs4, plenty, 4, 3, V, kRowB, kScratch, 0x9u, false, "", 900ull);
    CHECK(p_tp2.active && p_tp2.n_shards == 2 && p_tp2.master_idx == 1 && p_tp2.mask_used == 0x9u,
          "default TP2 0x9 plan must activate 2 shards");
    CHECK(p_tp2.shards[0].device == 0 && p_tp2.shards[0].vocab_offset == 0 && p_tp2.shards[0].vocab_rows == 124160 &&
          p_tp2.shards[1].device == 3 && p_tp2.shards[1].vocab_offset == 124160 && p_tp2.shards[1].vocab_rows == 124160,
          "TP2 0x9 shard bounds mismatch");

    // 3. Explicit TP3-Asym-910M (0xD, 100352:47616:100352) and TP3-Asym-896M (0xD, 99328:49664:99328).
    const auto p_910 = plan_split_head_tp_topology(devs4, plenty, 4, 3, V, kRowB, kScratch, 0xDu, true,
                                                   "100352:47616:100352", 900ull);
    CHECK(p_910.active && p_910.n_shards == 3 && p_910.master_idx == 2 && p_910.mask_used == 0xDu,
          "TP3-Asym-910M plan must activate");
    CHECK(p_910.shards[0].vocab_rows == 100352 && p_910.shards[1].vocab_rows == 47616 &&
          p_910.shards[2].vocab_rows == 100352 && p_910.shards[2].vocab_offset == 147968,
          "TP3-Asym-910M shard offsets mismatch");

    const auto p_896 = plan_split_head_tp_topology(devs4, plenty, 4, 3, V, kRowB, kScratch, 0xDu, true,
                                                   "99328:49664:99328", 900ull);
    CHECK(p_896.active && p_896.n_shards == 3 &&
          p_896.shards[0].vocab_rows == 99328 && p_896.shards[1].vocab_rows == 49664 &&
          p_896.shards[2].vocab_rows == 99328,
          "TP3-Asym-896M shard rows mismatch");

    // 4. Balanced TP3-Sym (0xD) and TP4 (0xF): 64-row aligned and exact sum == 248,320.
    const auto p_tp3s = plan_split_head_tp_topology(devs4, plenty, 4, 3, V, kRowB, kScratch, 0xDu, true, "", 900ull);
    CHECK(p_tp3s.active && p_tp3s.n_shards == 3 &&
          (p_tp3s.shards[0].vocab_rows % 64) == 0 && (p_tp3s.shards[1].vocab_rows % 64) == 0 &&
          (p_tp3s.shards[2].vocab_rows % 64) == 0 &&
          (p_tp3s.shards[0].vocab_rows + p_tp3s.shards[1].vocab_rows + p_tp3s.shards[2].vocab_rows) == V,
          "TP3-Sym balanced split must be 64-aligned and sum to 248,320");

    const auto p_tp4 = plan_split_head_tp_topology(devs4, plenty, 4, 3, V, kRowB, kScratch, 0xFu, true, "", 900ull);
    CHECK(p_tp4.active && p_tp4.n_shards == 4 && p_tp4.master_idx == 3 && p_tp4.mask_used == 0xFu &&
          p_tp4.shards[0].vocab_rows == 62080 && p_tp4.shards[1].vocab_rows == 62080 &&
          p_tp4.shards[2].vocab_rows == 62080 && p_tp4.shards[3].vocab_rows == 62080,
          "TP4 0xF must split 248,320 into 4 x 62,080");

    // 5. Auto-clamp on constrained peer (stage 2 only has 1,004 MiB free with 900 MiB floor -> ~76 MiB avail -> ~47,616 rows).
    const uint64_t tight_stage2[4] = {3000ull << 20, 400ull << 20, 1004ull << 20, 2000ull << 20};
    const auto p_clamp = plan_split_head_tp_topology(devs4, tight_stage2, 4, 3, V, kRowB, kScratch, 0xFu, true, "", 900ull);
    CHECK(p_clamp.active && p_clamp.n_shards == 3 && p_clamp.mask_used == 0xDu,
          "stage 1 below 900 MiB floor must be auto-excluded while stage 2 is auto-clamped");
    CHECK(p_clamp.shards[1].device == 2 && p_clamp.shards[1].vocab_rows > 0 && p_clamp.shards[1].vocab_rows < 62080 &&
          (p_clamp.shards[1].vocab_rows % 64) == 0 &&
          (p_clamp.shards[0].vocab_rows + p_clamp.shards[1].vocab_rows + p_clamp.shards[2].vocab_rows) == V,
          "auto-clamped peer must stay within min_free_mib and redistribute remainder cleanly");

    // 6. Fail-closed on invalid explicit ROWS (non-64-aligned, wrong sum, or violating min_free_mib).
    const auto p_bad_align = plan_split_head_tp_topology(devs4, plenty, 4, 3, V, kRowB, kScratch, 0xDu, true,
                                                         "100000:48320:100000", 900ull);
    CHECK(!p_bad_align.active, "non-64-aligned explicit ROWS must fail closed");
    const auto p_bad_sum = plan_split_head_tp_topology(devs4, plenty, 4, 3, V, kRowB, kScratch, 0xDu, true,
                                                       "100352:47616:100000", 900ull);
    CHECK(!p_bad_sum.active, "mismatched-sum explicit ROWS must fail closed");
    const auto p_bad_floor = plan_split_head_tp_topology(devs4, tight_stage2, 4, 3, V, kRowB, kScratch, 0xDu, true,
                                                         "82752:82752:82816", 900ull);
    CHECK(!p_bad_floor.active, "explicit ROWS exceeding peer min_free_mib floor must fail closed");

    // 7. FlashSampling eligibility gate (greedy, unconstrained categorical, rejection of top_k/top_p/min_p/gumbel/logit_bias).
    strata::kernels::SamplerParams fsp{};
    fsp.greedy = true; fsp.temperature = 0.0f;
    CHECK(split_head_flash_sampling_eligible(fsp, false), "greedy must be Flash16 eligible");
    fsp.greedy = false; fsp.temperature = 0.8f; fsp.top_k = 0; fsp.top_p = 1.0f; fsp.min_p = 0.0f; fsp.gumbel = false;
    CHECK(!split_head_flash_sampling_eligible(fsp, false), "categorical must require flash_env_enabled=true");
    CHECK(split_head_flash_sampling_eligible(fsp, true), "unconstrained categorical must be Flash16 eligible when enabled");
    fsp.top_k = 1;
    CHECK(split_head_flash_sampling_eligible(fsp, false), "top_k=1 greedy must be Flash16 eligible");
    fsp.top_k = 20;
    CHECK(!split_head_flash_sampling_eligible(fsp, true), "top_k=20 must fail closed to kTopk64_576B");
    fsp.top_k = 0; fsp.top_p = 0.9f;
    CHECK(!split_head_flash_sampling_eligible(fsp, true), "top_p<1.0 must fail closed");
    fsp.top_p = 1.0f; fsp.min_p = 0.05f;
    CHECK(!split_head_flash_sampling_eligible(fsp, true), "min_p>0 must fail closed");
    fsp.min_p = 0.0f; fsp.gumbel = true;
    CHECK(!split_head_flash_sampling_eligible(fsp, true), "legacy gumbel flag must fail closed");
    fsp.gumbel = false;
    float dummy_lb = 0.5f;
    fsp.logit_bias = &dummy_lb;
    CHECK(!split_head_flash_sampling_eligible(fsp, true), "non-null sp.logit_bias must fail closed");

    // 8. Host Philox4x32_10 & zero-FP64 two-sided Gumbel finiteness across extreme uint32_t boundaries.
    const uint32_t edge_u32[] = {
        0u, 1u, 2u, 0x7FFFFFFEu, 0x7FFFFFFFu, 0x80000000u, 0x80000001u, 0xFFFFFFFEu, 0xFFFFFFFFu};
    for (uint32_t r : edge_u32) {
        const float g = split_head_tp_host_gumbel_u32(r);
        CHECK(std::isfinite(g) && g >= -3.5f && g <= 23.5f, "two-sided FP32 Gumbel must stay finite in [-3.5, 23.5]");
    }
    const uint32_t p0 = split_head_tp_host_philox_u32(0x123456789ABCDEF0ull, 42ull, 124160u);
    const uint32_t p1 = split_head_tp_host_philox_u32(0x123456789ABCDEF0ull, 42ull, 124161u);
    const uint32_t p0_rep = split_head_tp_host_philox_u32(0x123456789ABCDEF0ull, 42ull, 124160u);
    CHECK(p0 == p0_rep && p0 != p1, "host Philox4x32_10 must be deterministic and token-distinct");

    std::printf("[PASS] Test 9: TP2/TP3/TP4 topology planner, min_free_mib auto-clamp, FlashSampling gate & Gumbel edge finiteness\n");
    return true;
}

}  // namespace

int main() {
    bool ok = true;
    ok = test_1_default_off_and_env_toggle() && ok;
    ok = test_2_penalties_noop_and_overflow() && ok;
    ok = test_3_post_think_grammar_isolation() && ok;
    ok = test_4_full_vocab_T1_to_T32_parity() && ok;
    ok = test_5_all_masked_and_extreme_negative_fallback() && ok;
    ok = test_6_sampler_tail_parity_on_sparse_grammar_masks() && ok;
    ok = test_7_non32_aligned_split_boundary() && ok;
    ok = test_8_stride_and_sampling_eligibility_guards() && ok;
    ok = test_9_tp_topology_planner_and_flash_sampling_ref() && ok;

    if (!ok || g_failures != 0) {
        std::fprintf(stderr, "agx_split_head_bm64_mask_test: FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("ALL BM=64 + TP HEAD TOPOLOGY & FLASH SAMPLING CPU TESTS PASSED (9/9)\n");
    return 0;
}
