// src/kernels/qsa_topk_parity.cpp - the QSA top-k the engine dispatches (qsa_block_topk) against the original kernel
// (qsa_block_topk_ref): the selected cells must be identical (GPU, synthetic, no model).
//
// A case is a context under a capacity (the engine's --max-context; max_blocks = capacity / 4 + 2, and without an
// active-block count the dispatch follows it), with consecutive queries at the context's end so that the tail block
// holds 0 to 3 cells.  Three score sets per case: continuous, 64 levels (many ties at the threshold) and all equal
// (the rule's ties go to the lowest index).  The dispatch is called as a decode window calls it (no block count) and as
// the prompt path does (with the call's largest block count).  The reference and the dispatched kernel are also timed.
//
// Usage: qsa_topk_parity --selftest
//        qsa_topk_parity CONTEXT [QUERIES=256] [REPS=10] [CAPACITY=CONTEXT] [COUNT=1]   (COUNT=0: no block count)
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/batch_meta.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}

bool run_case(int64_t ctx, int64_t nq, int reps, int64_t capacity, bool counted) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t max_blocks = capacity / s.idx_block + 2, cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    std::vector<int32_t> steps((size_t) (nq * k::kStepCount));
    for (int64_t i = 0; i < nq; ++i) {
        int32_t* st = steps.data() + i * k::kStepCount;
        const int64_t pos = ctx - nq + i;
        st[k::kStepPos] = (int32_t) pos;
        st[k::kStepNKv] = (int32_t) (pos + 1);
        st[k::kStepNBid] = (int32_t) ((pos + 1) / s.idx_block);
        st[k::kStepWidth] = (int32_t) k::qsa_selection_width(pos + 1, s);
    }
    std::mt19937 rng((uint32_t) (ctx * 31 + capacity));
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> scores((size_t) (nq * max_blocks)), tied(scores.size()), equal(scores.size(), 0.25f);
    for (int64_t i = 0; i < nq; ++i) {
        const int32_t* st = steps.data() + i * k::kStepCount;
        float* row = scores.data() + i * max_blocks;
        for (int64_t b = 0; b < max_blocks; ++b) row[b] = nd(rng);
        // the tail block as the scorers leave it: far above the others when it holds cells
        if (st[k::kStepNKv] % s.idx_block != 0) row[st[k::kStepNBid]] += 1e9f;
        for (int64_t b = 0; b < max_blocks; ++b)
            tied[(size_t) (i * max_blocks + b)] = row[b] > 1e8f ? row[b] : std::floor(row[b] * 8.0f) / 8.0f;   // ~64 levels
    }
    int32_t *d_steps = nullptr, *ids_ref = nullptr, *ids_new = nullptr;
    float* d_scores = nullptr;
    ck(cudaMalloc(&d_steps, steps.size() * 4), "malloc");
    ck(cudaMalloc(&d_scores, scores.size() * 4), "malloc");
    ck(cudaMalloc(&ids_ref, (size_t) (nq * cap) * 4), "malloc");
    ck(cudaMalloc(&ids_new, (size_t) (nq * cap) * 4), "malloc");
    ck(cudaMemcpy(d_steps, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice), "upload");
    const int64_t active = counted ? steps[(size_t) ((nq - 1) * k::kStepCount + k::kStepNBid)] + 1 : -1;
    std::vector<int32_t> a((size_t) (nq * cap)), b(a.size());
    auto same = [&](const std::vector<float>& sc) -> int64_t {
        ck(cudaMemcpy(d_scores, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice), "upload");
        ck(cudaMemset(ids_ref, 0xff, a.size() * 4), "memset");
        ck(cudaMemset(ids_new, 0xff, a.size() * 4), "memset");
        k::qsa_block_topk_ref(d_scores, d_steps, nq, max_blocks, cap, s, ids_ref, nullptr);
        k::qsa_block_topk(d_scores, d_steps, nq, max_blocks, cap, s, ids_new, nullptr, active);
        ck(cudaDeviceSynchronize(), "sync");
        ck(cudaMemcpy(a.data(), ids_ref, a.size() * 4, cudaMemcpyDeviceToHost), "down");
        ck(cudaMemcpy(b.data(), ids_new, b.size() * 4, cudaMemcpyDeviceToHost), "down");
        int64_t n = 0;
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t w = steps[(size_t) (i * k::kStepCount + k::kStepWidth)];
            n += std::equal(a.begin() + i * cap, a.begin() + i * cap + w, b.begin() + i * cap);
        }
        return n;
    };
    const int64_t same_tied = same(tied), same_equal = same(equal), same_cont = same(scores);   // d_scores: continuous
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    auto timed = [&](auto f) {
        ck(cudaEventRecord(e0), "record");
        for (int r = 0; r < reps; ++r) f();
        ck(cudaEventRecord(e1), "record");
        ck(cudaEventSynchronize(e1), "time");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        return ms / (float) reps;
    };
    const float t_ref = timed([&] { k::qsa_block_topk_ref(d_scores, d_steps, nq, max_blocks, cap, s, ids_ref, nullptr); });
    const float t_new = timed([&] { k::qsa_block_topk(d_scores, d_steps, nq, max_blocks, cap, s, ids_new, nullptr, active); });
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_steps); cudaFree(d_scores); cudaFree(ids_ref); cudaFree(ids_new);
    const bool ok = same_cont == nq && same_tied == nq && same_equal == nq;
    std::printf("%s context %lld under a capacity of %lld (%lld blocks), %lld queries %s: reference %.3f ms, "
                "dispatched %.3f ms (%.1fx); identical ids: continuous %lld/%lld, 64 levels %lld/%lld, equal scores "
                "%lld/%lld\n", ok ? "PASS" : "FAIL", (long long) ctx, (long long) capacity, (long long) max_blocks,
                (long long) nq, counted ? "with their block count" : "without a block count", t_ref, t_new, t_ref / t_new,
                (long long) same_cont, (long long) nq, (long long) same_tied,
                (long long) nq, (long long) same_equal, (long long) nq);
    return ok;
}

void set_long_meta_env(const char* val) {
#if defined(_WIN32)
    _putenv_s("STRATA_SELECT_LONG_META", val ? val : "");
#else
    if (val != nullptr) ::setenv("STRATA_SELECT_LONG_META", val, 1);
    else ::unsetenv("STRATA_SELECT_LONG_META");
#endif
}

bool run_meta_case(const std::vector<int64_t>& row_ctx, int64_t active_S, int64_t capacity, bool enable_long_meta,
                   bool& scratch_touched_out) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t cap_S = (int64_t) row_ctx.size();
    const int64_t max_blocks = capacity / s.idx_block + 2;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int64_t scratch_ints = std::max<int64_t>(1, k::qsa_topk_multi_scratch_ints(cap_S));

    std::vector<int32_t> steps((size_t) (cap_S * k::kStepCount), 0);
    for (int64_t i = 0; i < cap_S; ++i) {
        int32_t* st = steps.data() + i * k::kStepCount;
        const int64_t pos = row_ctx[(size_t) i] - 1;
        st[k::kStepPos] = (int32_t) pos;
        st[k::kStepNKv] = (int32_t) (pos + 1);
        st[k::kStepNBid] = (int32_t) ((pos + 1) / s.idx_block);
        st[k::kStepWidth] = (int32_t) k::qsa_selection_width(pos + 1, s);
    }

    k::BatchStepMeta h_meta{};
    h_meta.active_S = (int32_t) active_S;
    h_meta.cap_S = (int32_t) cap_S;
    h_meta.n_runs = (int32_t) active_S;
    for (int64_t i = 0; i < cap_S && i < k::kBatchMaxRows; ++i) {
        h_meta.row_slot[i] = (int32_t) (i < active_S ? i : 0);
        h_meta.row_is_run_head[i] = (i < active_S) ? 1 : 0;
    }
    for (int64_t i = 0; i < active_S && i < k::kBatchMaxRuns; ++i) {
        h_meta.run_slot[i] = (int32_t) i;
        h_meta.run_first[i] = (int32_t) i;
        h_meta.run_ntok[i] = 1;
    }

    std::mt19937 rng((uint32_t) (row_ctx[0] * 131 + capacity * 17 + cap_S * 7 + active_S));
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> scores((size_t) (cap_S * max_blocks)), tied(scores.size()), equal(scores.size(), 0.25f);
    for (int64_t i = 0; i < cap_S; ++i) {
        const int32_t* st = steps.data() + i * k::kStepCount;
        float* row = scores.data() + i * max_blocks;
        for (int64_t b = 0; b < max_blocks; ++b) row[b] = nd(rng);
        if (st[k::kStepNKv] % s.idx_block != 0) row[st[k::kStepNBid]] += 1e9f;
        for (int64_t b = 0; b < max_blocks; ++b)
            tied[(size_t) (i * max_blocks + b)] = row[b] > 1e8f ? row[b] : std::floor(row[b] * 8.0f) / 8.0f;
    }

    k::BatchStepMeta* d_meta = nullptr;
    int32_t *d_steps = nullptr, *ids_ref = nullptr, *ids_new = nullptr, *d_scratch = nullptr;
    float* d_scores = nullptr;
    ck(cudaMalloc(&d_meta, sizeof(k::BatchStepMeta)), "malloc meta");
    ck(cudaMalloc(&d_steps, steps.size() * 4), "malloc steps");
    ck(cudaMalloc(&d_scores, scores.size() * 4), "malloc scores");
    ck(cudaMalloc(&ids_ref, (size_t) (cap_S * cap) * 4), "malloc ids_ref");
    ck(cudaMalloc(&ids_new, (size_t) (cap_S * cap) * 4), "malloc ids_new");
    ck(cudaMalloc(&d_scratch, (size_t) scratch_ints * 4), "malloc scratch");
    ck(cudaMemcpy(d_meta, &h_meta, sizeof(k::BatchStepMeta), cudaMemcpyHostToDevice), "upload meta");
    ck(cudaMemcpy(d_steps, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice), "upload steps");

    set_long_meta_env(enable_long_meta ? "1" : "0");
    if (k::qsa_select_long_meta_on() != enable_long_meta) {
        std::fprintf(stderr, "qsa_topk_parity: qsa_select_long_meta_on mismatch (expected %d)\n",
                     enable_long_meta ? 1 : 0);
        return false;
    }

    std::vector<int32_t> a((size_t) (cap_S * cap)), b(a.size()), hs((size_t) scratch_ints);
    constexpr int32_t kInactiveSentinel = -842150451; // 0xcdcdcdcd
    auto check_dist = [&](const std::vector<float>& sc, const char* tag) -> bool {
        ck(cudaMemcpy(d_scores, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice), "upload scores");
        ck(cudaMemset(ids_ref, 0xff, a.size() * 4), "memset ref");
        ck(cudaMemset(ids_new, 0xcd, b.size() * 4), "memset new");
        ck(cudaMemset(d_scratch, 0xff, (size_t) scratch_ints * 4), "memset scratch");
        if (active_S > 0)
            k::qsa_block_topk_ref(d_scores, d_steps, active_S, max_blocks, cap, s, ids_ref, nullptr);
        k::qsa_block_topk_long_meta(d_meta, d_scores, d_steps, cap_S, max_blocks, cap, s, ids_new, nullptr, d_scratch);
        ck(cudaDeviceSynchronize(), "sync meta");
        ck(cudaMemcpy(a.data(), ids_ref, a.size() * 4, cudaMemcpyDeviceToHost), "down ref");
        ck(cudaMemcpy(b.data(), ids_new, b.size() * 4, cudaMemcpyDeviceToHost), "down new");
        ck(cudaMemcpy(hs.data(), d_scratch, hs.size() * 4, cudaMemcpyDeviceToHost), "down scratch");

        const bool touched = std::any_of(hs.begin(), hs.end(), [](int32_t v) { return v != -1; });
        if (!enable_long_meta && touched) {
            std::fprintf(stderr, "FAIL meta(%s) flag=0 touched multi_scratch (cap_S=%lld cap=%lld)\n",
                         tag, (long long) cap_S, (long long) capacity);
            return false;
        }
        if (touched) scratch_touched_out = true;

        for (int64_t i = 0; i < active_S; ++i) {
            const int64_t w = steps[(size_t) (i * k::kStepCount + k::kStepWidth)];
            if (!std::equal(a.begin() + i * cap, a.begin() + i * cap + w, b.begin() + i * cap)) {
                size_t first = 0;
                while (first < (size_t) w && a[(size_t) (i * cap) + first] == b[(size_t) (i * cap) + first]) ++first;
                std::fprintf(stderr,
                             "FAIL meta(%s) flag=%d cap_S=%lld active_S=%lld ctx=%lld cap=%lld row=%lld idx=%zu: ref=%d got=%d\n",
                             tag, enable_long_meta ? 1 : 0, (long long) cap_S, (long long) active_S,
                             (long long) row_ctx[(size_t) i], (long long) capacity, (long long) i, first,
                             a[(size_t) (i * cap) + first], b[(size_t) (i * cap) + first]);
                return false;
            }
        }
        for (int64_t i = active_S; i < cap_S; ++i) {
            for (int64_t j = 0; j < cap; ++j) {
                if (b[(size_t) (i * cap + j)] != kInactiveSentinel) {
                    std::fprintf(stderr, "FAIL meta(%s) inactive row %lld modified at %lld\n",
                                 tag, (long long) i, (long long) j);
                    return false;
                }
            }
        }
        return true;
    };

    const bool ok = check_dist(scores, "cont") && check_dist(tied, "tied") && check_dist(equal, "equal");
    cudaFree(d_meta);
    cudaFree(d_steps);
    cudaFree(d_scores);
    cudaFree(ids_ref);
    cudaFree(ids_new);
    cudaFree(d_scratch);
    return ok;
}

bool run_meta_selftest() {
    const char* saved_env = std::getenv("STRATA_SELECT_LONG_META");
    const std::string saved_str = saved_env ? saved_env : "";
    const bool had_env = saved_env != nullptr;

    bool ok = true;
    bool dummy_touched = false;
    bool on_touched = false;

    // 1. Default / flag=0 path unchanged across c=1,4,8 and short/long capacities (scratch must stay untouched)
    for (int64_t c : {(int64_t) 1, (int64_t) 4, (int64_t) 8}) {
        for (const auto& shape : {std::pair<int64_t, int64_t>{9000, 9000},
                                  std::pair<int64_t, int64_t>{9000, 262144},
                                  std::pair<int64_t, int64_t>{262144, 262144}}) {
            std::vector<int64_t> ctxs((size_t) c);
            for (int64_t i = 0; i < c; ++i) ctxs[(size_t) i] = shape.first - i;
            ok = run_meta_case(ctxs, c, shape.second, false, dummy_touched) && ok;
        }
    }

    // 2. STRATA_SELECT_LONG_META=1 bitwise parity across c=1,4,8,16 and short & long n_blocks + tail lengths 0..3
    const std::pair<int64_t, int64_t> meta_shapes[] = {
        {1000, 262144},    {2051, 262144},   {2052, 262144},   {2055, 262144},
        {9000, 9000},      {9000, 262144},   {32768, 262144},  {70001, 262144},
        {135160, 135160},  {135176, 135176}, {262144, 262144}, {300003, 524288},
        {524288, 524288}
    };
    for (int64_t c : {(int64_t) 1, (int64_t) 4, (int64_t) 8}) {
        for (const auto& sh : meta_shapes) {
            std::vector<int64_t> ctxs((size_t) c);
            for (int64_t i = 0; i < c; ++i) ctxs[(size_t) i] = sh.first - (c - 1 - i);
            ok = run_meta_case(ctxs, c, sh.second, true, on_touched) && ok;
        }
    }
    // 16-row max batch window at 262k
    {
        std::vector<int64_t> ctx16(16);
        for (int64_t i = 0; i < 16; ++i) ctx16[(size_t) i] = 262144 - i;
        ok = run_meta_case(ctx16, 16, 262144, true, on_touched) && ok;
    }
    // Mixed-context cohort + BatchStepMeta active_S < cap_S guard (active_S = 0, 1, 4, 8 inside cap_S = 8)
    {
        const std::vector<int64_t> mixed = {262144, 1000, 2051, 2053, 9000, 32768, 135176, 262143};
        for (int64_t act : {(int64_t) 0, (int64_t) 1, (int64_t) 4, (int64_t) 8}) {
            ok = run_meta_case(mixed, act, 524288, true, on_touched) && ok;
        }
    }

    if (!on_touched) {
        std::fprintf(stderr, "FAIL: STRATA_SELECT_LONG_META=1 never wrote multi_scratch\n");
        ok = false;
    }

    set_long_meta_env(had_env ? saved_str.c_str() : nullptr);
    std::printf("qsa_topk_long_meta_parity: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--selftest-meta") == 0) {
        const bool ok = run_meta_selftest();
        std::printf("%s\n", ok ? "qsa_topk_parity: PASS" : "qsa_topk_parity: FAIL");
        return ok ? 0 : 1;
    }
    if (argc > 1 && std::strcmp(argv[1], "--selftest") == 0) {
        // {context, capacity}: both sides of the register kernel's reach (33,792 blocks = 135,168 cells), short
        // contexts under a long capacity (fewer blocks than the kernel's threads; a prompt batch below the dispatch's
        // 4,608 blocks), and the long contexts themselves
        const int64_t cases[][2] = {{9000, 9000},    {135160, 135160}, {135176, 135176}, {2100, 262144},
                                    {9000, 262144},  {32768, 262144},  {262144, 262144}, {300001, 524288},
                                    {524288, 524288}};
        bool ok = true;
        for (const auto& c : cases) {
            ok = run_case(c[0], 8, 3, c[1], false) && ok;     // a decode window's call
            ok = run_case(c[0], 64, 3, c[1], true) && ok;     // the prompt path's
        }
        ok = run_meta_selftest() && ok;
        std::printf("%s\n", ok ? "qsa_topk_parity: PASS" : "qsa_topk_parity: FAIL");
        return ok ? 0 : 1;
    }
    if (argc < 2) {
        std::fprintf(stderr, "usage: qsa_topk_parity --selftest | CONTEXT [QUERIES=256] [REPS=10] [CAPACITY=CONTEXT] "
                             "[COUNT=1]\n");
        return 2;
    }
    const int64_t ctx = std::atoll(argv[1]);
    const int64_t nq = argc > 2 ? std::atoll(argv[2]) : 256;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 10;
    const int64_t capacity = argc > 4 ? std::atoll(argv[4]) : ctx;
    if (ctx < nq || nq <= 0 || reps <= 0 || capacity < ctx) {
        std::fprintf(stderr, "qsa_topk_parity: CONTEXT >= QUERIES > 0, REPS > 0, CAPACITY >= CONTEXT\n");
        return 2;
    }
    return run_case(ctx, nq, reps, capacity, argc <= 5 || std::atoi(argv[5]) != 0) ? 0 : 1;
}
