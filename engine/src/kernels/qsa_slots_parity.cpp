// src/kernels/qsa_slots_parity.cpp - STRATA_QSA_SLOTS: a batch window's block scores, top-k and attention as one
// launch over rows of different slots (qsa_block_scores_slots, qsa_block_topk over the rows, qsa_decode_attn_slots)
// against one call per row, as verify.cpp makes them without the switch.  Every slot has its own indexer keys, page
// table and K/V pools (fp16, int8, q4_0 and int8-K/q4_0-V) and its own context length; scores, selected ids and the
// attention output must be bitwise identical.  Synthetic data, no model.  Run it once more with
// STRATA_ATTN_LANECELL=1 for the lane-cell kernels.  Where a launcher declines by design (STRATA_SCORES_MULTI=0, the
// pre-sm_75 attention, the gfx906 query swizzle) the engine keeps its per-row calls and the test skips (77).
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/batch_meta.hpp"
#include "strata/kernels/qsa_select.hpp"
#ifdef STRATA_Q4_OPT
#include "strata/kernels/qsa_two_pass.hpp"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace {

void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e));
        std::exit(2);
    }
}
template <typename T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T)));
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}
// a finite fp16 of magnitude 2^-5 .. 2^2
uint16_t rnd_half(std::mt19937& r) {
    const uint32_t x = r();
    return (uint16_t) (((x & 1u) << 15) | ((10u + (x >> 1) % 7u) << 10) | ((x >> 4) & 0x3ffu));
}

struct Slot {
    float *pooled = nullptr, *dead = nullptr;
    int32_t* page_table = nullptr;
    void* bufs[6] = {};
    k::QsaAttnPools pools;
};

Slot make_slot(int fmt, const k::QsaShapes& s, int64_t max_blocks, int64_t max_cells, std::mt19937& r) {
    Slot sl;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> pooled((size_t) (max_blocks * s.idx_dim)), dead((size_t) s.idx_dim);
    for (auto& v : pooled) v = nd(r);
    for (auto& v : dead) v = nd(r);
    sl.pooled = up(pooled);
    sl.dead = up(dead);
    const int64_t pages = (max_cells + s.page_size - 1) / s.page_size;
    std::vector<int32_t> pt((size_t) pages);
    std::iota(pt.begin(), pt.end(), 0);
    std::shuffle(pt.begin(), pt.end(), r);
    for (int i = 0; i < 3; ++i) pt[(size_t) (r() % pages)] = -1;   // a few non-resident pages (masked cells)
    sl.page_table = up(pt);
    sl.pools.page_table = sl.page_table;
    const size_t rows = (size_t) (pages * s.n_head_kv * s.page_size), hd = (size_t) s.head_dim;
    auto halves = [&](size_t n) { std::vector<uint16_t> h(n); for (auto& v : h) v = rnd_half(r); return h; };
    auto codes = [&](size_t n) { std::vector<int8_t> h(n); for (auto& v : h) v = (int8_t) (r() & 0xff); return h; };
    auto q4 = [&](size_t n_rows) {
        std::vector<uint8_t> h(n_rows * (size_t) k::kv_q4_bytes_per_head((int) hd));
        k::block_q4_0* b = reinterpret_cast<k::block_q4_0*>(h.data());
        for (size_t i = 0; i < h.size() / sizeof(k::block_q4_0); ++i) {
            b[i].d = rnd_half(r);
            for (auto& q : b[i].qs) q = (uint8_t) (r() & 0xff);
        }
        return h;
    };
    if (fmt == 0) {
        sl.pools.k_pool = (const uint16_t*) (sl.bufs[0] = up(halves(rows * hd)));
        sl.pools.v_pool = (const uint16_t*) (sl.bufs[1] = up(halves(rows * hd)));
    } else if (fmt == 1 || fmt == 3) {
        sl.pools.k_q = (const int8_t*) (sl.bufs[0] = up(codes(rows * hd)));
        sl.pools.k_scale = (const uint16_t*) (sl.bufs[1] = up(halves(rows * hd / k::KV_Q8_GROUP)));
        if (fmt == 1) {
            sl.pools.v_q = (const int8_t*) (sl.bufs[2] = up(codes(rows * hd)));
            sl.pools.v_scale = (const uint16_t*) (sl.bufs[3] = up(halves(rows * hd / k::KV_Q8_GROUP)));
        } else {
            sl.pools.v_q4 = (const uint8_t*) (sl.bufs[2] = up(q4(rows)));
        }
    } else {
        sl.pools.k_q4 = (const uint8_t*) (sl.bufs[0] = up(q4(rows)));
        sl.pools.v_q4 = (const uint8_t*) (sl.bufs[1] = up(q4(rows)));
    }
    return sl;
}

void free_slot(Slot& sl) {
    ck(cudaFree(sl.pooled)); ck(cudaFree(sl.dead)); ck(cudaFree(sl.page_table));
    for (void* b : sl.bufs) if (b) ck(cudaFree(b));
}

enum Result { kPass, kFail, kSkip };

// one case: `m` rows of different slots, KV format `fmt`, contexts `ctx[i]`
Result check(int fmt, int m, const int64_t* ctx, uint32_t seed) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int64_t max_cells = *std::max_element(ctx, ctx + m);
    const int64_t max_blocks = max_cells / s.idx_block + 2;
    const int64_t NH = s.n_head, HD = s.head_dim, QI = s.idx_n_head * s.idx_dim;
    const int64_t sf = (int64_t) k::qsa_decode_attn_scratch_floats(cap, s);
    std::mt19937 r(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<Slot> slots;
    for (int i = 0; i < m; ++i) {
        slots.push_back(make_slot(fmt == 4 ? 1 : fmt, s, max_blocks, max_cells, r));
#if defined(STRATA_KV_FP8)
        if (fmt == 4) slots.back().pools.fp8 = true;
#endif
    }
    std::vector<float> qidx((size_t) (m * QI)), qcur((size_t) (m * NH * HD));
    for (auto& v : qidx) v = nd(r);
    for (auto& v : qcur) v = nd(r);
    std::vector<int32_t> steps((size_t) (m * k::kStepCount));
    for (int i = 0; i < m; ++i) k::qsa_step_fill(steps.data() + i * k::kStepCount, ctx[i] - 1, s);
    float* d_qidx = up(qidx);
    float* d_qcur = up(qcur);
    int32_t* d_steps = up(steps);
    float *sc[2], *scratch[2], *attn[2];
    int32_t* sel[2];
    for (int v = 0; v < 2; ++v) {
        ck(cudaMalloc(&sc[v], (size_t) (m * max_blocks) * 4));
        ck(cudaMalloc(&sel[v], (size_t) (m * cap) * 4));
        ck(cudaMalloc(&scratch[v], (size_t) (m * sf) * 4));
        ck(cudaMalloc(&attn[v], (size_t) (m * NH * HD) * 4));
        ck(cudaMemset(sc[v], 0, (size_t) (m * max_blocks) * 4));
        ck(cudaMemset(sel[v], 0, (size_t) (m * cap) * 4));
        ck(cudaMemset(attn[v], 0, (size_t) (m * NH * HD) * 4));
    }
    // 0: one call per row (verify.cpp's batch-window loop)
    for (int t = 0; t < m; ++t) {
        k::qsa_block_scores(slots[t].pooled, slots[t].dead, d_qidx + t * QI, d_steps + t * k::kStepCount, 1,
                            max_blocks, s, sc[0] + t * max_blocks, nullptr);
        k::qsa_block_topk(sc[0] + t * max_blocks, d_steps + t * k::kStepCount, 1, max_blocks, cap, s, sel[0] + t * cap,
                          nullptr);
        k::qsa_decode_attn_batch(d_qcur + t * NH * HD, slots[t].pools, sel[0] + t * cap, d_steps + t * k::kStepCount,
                                 cap, s, scratch[0] + t * sf, attn[0] + t * NH * HD, 1, nullptr);
    }
    // 1: one launch per step over the rows
    const float* pooled[k::kQsaAttnMaxSlots];
    const float* dead[k::kQsaAttnMaxSlots];
    k::QsaAttnSlotPools px;
    for (int t = 0; t < m; ++t) { pooled[t] = slots[t].pooled; dead[t] = slots[t].dead; px.p[t] = slots[t].pools; }
    // a declined launch is no failure: the engine runs the per-row calls there (STRATA_SCORES_MULTI=0, the pre-sm_75
    // attention, the gfx906 query swizzle)
    Result res = kPass;
    for (int base = 0; base < m; base += 8) {
        const int count = std::min(8, m - base);
        if (!k::qsa_block_scores_slots(pooled + base, dead + base, d_qidx + base * QI,
                                       d_steps + base * k::kStepCount, count, max_blocks, s, sc[1] + base * max_blocks, nullptr)) {
            std::puts("SKIP: qsa_block_scores_slots declined"); res = kSkip; break;
        }
    }
    if (res == kPass) {
        k::qsa_block_topk(sc[1], d_steps, m, max_blocks, cap, s, sel[1], nullptr);
        if (!k::qsa_decode_attn_slots(d_qcur, px, sel[1], d_steps, cap, s, scratch[1], attn[1], m, nullptr)) {
            std::puts("SKIP: qsa_decode_attn_slots declined (the pre-sm_75 or gfx906 query-swizzle attention); the "
                      "engine keeps the per-row calls");
            res = kSkip;
        }
    }
    ck(cudaDeviceSynchronize());
    bool ok = res == kPass;
    if (ok && m > 8 && fmt == 1) {
        const char* flag = std::getenv("STRATA_QSA_ATTN_BATCH64");
        if (flag && std::strcmp(flag, "1") == 0) {
            auto mixed = px;
            mixed.p[1].k_q4 = reinterpret_cast<const uint8_t*>(mixed.p[1].k_q);
            if (k::qsa_decode_attn_slots(d_qcur, mixed, sel[1], d_steps, cap, s, scratch[1], attn[1], m, nullptr)) {
                std::fprintf(stderr, "FAIL: mixed KV modes were not declined\n"); ok = false;
            }
        }
    }
    const auto s0 = down(sc[0], (size_t) (m * max_blocks)), s1 = down(sc[1], (size_t) (m * max_blocks));
    const auto i0 = down(sel[0], (size_t) (m * cap)), i1 = down(sel[1], (size_t) (m * cap));
    const auto a0 = down(attn[0], (size_t) (m * NH * HD)), a1 = down(attn[1], (size_t) (m * NH * HD));
    for (int t = 0; t < m && ok; ++t) {
        const int64_t nb = steps[(size_t) (t * k::kStepCount + k::kStepNBid)] + 1;
        const int64_t w = steps[(size_t) (t * k::kStepCount + k::kStepWidth)];
        const char* what = nullptr;
        if (std::memcmp(&s0[(size_t) (t * max_blocks)], &s1[(size_t) (t * max_blocks)], (size_t) nb * 4)) what = "scores";
        else if (std::memcmp(&i0[(size_t) (t * cap)], &i1[(size_t) (t * cap)], (size_t) w * 4)) what = "ids";
        else if (std::memcmp(&a0[(size_t) (t * NH * HD)], &a1[(size_t) (t * NH * HD)], (size_t) (NH * HD) * 4))
            what = "attention";
        if (what) {
            std::fprintf(stderr, "FAIL fmt=%d rows=%d row=%d ctx=%lld: %s differ\n", fmt, m, t, (long long) ctx[t], what);
            ok = false;
        }
    }
    if (ok && m > 8) {
        cudaStream_t stream; cudaGraph_t graph; cudaGraphExec_t exec;
        ck(cudaStreamCreate(&stream)); ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        if (!k::qsa_decode_attn_slots(d_qcur, px, sel[1], d_steps, cap, s, scratch[1], attn[1], m, stream)) {
            std::fprintf(stderr, "FAIL: attention declined during graph capture\n"); std::exit(1);
        }
        ck(cudaStreamEndCapture(stream, &graph));
        const char* flag = std::getenv("STRATA_QSA_ATTN_BATCH64");
        const bool wide = flag && std::strcmp(flag, "1") == 0;
        size_t nodes = 0; ck(cudaGraphGetNodes(graph, nullptr, &nodes));
        const size_t expected = wide && fmt != 4 ? 2 : (size_t) (2 * ((m + 7) / 8));
        if (nodes != expected) { std::fprintf(stderr, "FAIL: expected %zu nodes, got %zu\n", expected, nodes); ok = false; }
        ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int i = 0; i < 10; ++i) ck(cudaGraphLaunch(exec, stream));
        ck(cudaStreamSynchronize(stream));
        const auto replay = down(attn[1], (size_t) (m * NH * HD));
        if (std::memcmp(a0.data(), replay.data(), replay.size() * sizeof(float))) {
            std::fprintf(stderr, "FAIL: captured attention replay differs\n"); ok = false;
        }
        cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(stream);
    }
    double mag = 0;   // the attention output is not trivially zero
    for (float v : a0) mag += std::fabs(v);
    if (ok && !(mag > 0)) { std::fprintf(stderr, "FAIL fmt=%d rows=%d: attention output is zero\n", fmt, m); ok = false; }
    if (res == kPass && !ok) res = kFail;
    for (int v = 0; v < 2; ++v) { ck(cudaFree(sc[v])); ck(cudaFree(sel[v])); ck(cudaFree(scratch[v])); ck(cudaFree(attn[v])); }
    ck(cudaFree(d_qidx)); ck(cudaFree(d_qcur)); ck(cudaFree(d_steps));
    for (auto& sl : slots) free_slot(sl);
    return res;
}

}  // namespace

int main(int argc, char** argv) {
    const bool wide = argc == 2 && std::strcmp(argv[1], "--wide64") == 0;
    const bool wide_default = argc == 2 && std::strcmp(argv[1], "--wide-default") == 0;
    if (argc > 1 && !wide && !wide_default) { std::fprintf(stderr, "usage: qsa_slots_parity [--wide64|--wide-default]\n"); return 2; }
#ifdef _WIN32
    _putenv_s("STRATA_QSA_ATTN_BATCH64", wide ? "1" : "0");
#else
    setenv("STRATA_QSA_ATTN_BATCH64", wide ? "1" : "0", 1);
#endif
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("SKIP: no CUDA device");
        return 77;
    }
    if (const char* v = std::getenv("STRATA_SCORES_MULTI"); v && std::atoi(v) == 0) {
        std::puts("SKIP: STRATA_SCORES_MULTI=0 (the slots launch is off; the engine keeps the per-row calls)");
        return 77;
    }
    if (wide || wide_default) {
        std::vector<int64_t> contexts(64, 320);
        for (int m : {8, 24, 64}) {
            const Result res = check(1, m, contexts.data(), 4242u + (uint32_t)m);
            if (res != kPass) return res == kSkip ? 77 : 1;
        }
        if (wide) for (int fmt : {0, 2, 3}) {
            const Result res = check(fmt, 25, contexts.data(), 9000u + (uint32_t)fmt);
            if (res != kPass) return res == kSkip ? 77 : 1;
        }
#if defined(STRATA_KV_FP8)
        if (wide) {
            const Result res = check(4, 25, contexts.data(), 9044u);
            if (res != kPass) return res == kSkip ? 77 : 1;
        }
#endif
        std::puts("PASS: wide QSA attention matches per-row and captured replay");
        return 0;
    }
    // contexts per row: under and over the selection width (2048 cells), partial and complete indexer blocks
    const int64_t ctx[8] = {1500, 37, 9000, 2049, 32768, 300, 20001, 4096};
    int cases = 0, skipped = 0;   // the gfx906 query swizzle declines only the int8 K/V format
    for (int fmt = 0; fmt < 4; ++fmt)
        for (int m : {1, 2, 4, 8}) {
            const Result res = check(fmt, m, ctx, 1000u * (uint32_t) fmt + (uint32_t) m);
            if (res == kFail) return 1;
            ++(res == kSkip ? skipped : cases);
        }
    if (cases == 0) return 77;

    // STRATA_QSA_SCORES_META_RUN_SHARE=1: verify qsa_block_scores_meta bitwise parity against per-run qsa_block_scores
    // across cap_S=2 (MAX_NQ=2) and cap_S=8 (MAX_NQ=4, including ntok=1,2,3,4,6), FP32 and FP16 pooled keys, partial
    // tail blocks (ctx % 4 != 0), and CUDA Graph capture + multi-window replay.
    {
        #if defined(_WIN32)
        _putenv_s("STRATA_QSA_SCORES_META_RUN_SHARE", "1");
        #else
        setenv("STRATA_QSA_SCORES_META_RUN_SHARE", "1", 1);
        #endif
        const k::QsaShapes s = k::qsa_real_shapes();
        const int64_t max_blocks = k::kTopkMaxCells / s.idx_block + 2;
        const int64_t QI = s.idx_n_head * s.idx_dim;
        std::mt19937 r(20261202u);
        std::normal_distribution<float> nd(0.f, 1.f);
        constexpr int kSlots = 4;
        constexpr int kRows = 8;
        float *d_pooled[kSlots] = {}, *d_pooled16[kSlots] = {}, *d_dead[kSlots] = {};
        for (int sl = 0; sl < kSlots; ++sl) {
            std::vector<float> hp((size_t) (max_blocks * s.idx_dim)), hd((size_t) s.idx_dim);
            std::vector<uint16_t> hp16((size_t) (max_blocks * s.idx_dim));
            for (size_t i = 0; i < hp.size(); ++i) {
                hp16[i] = rnd_half(r);
                hp[i] = nd(r);
            }
            for (auto& v : hd) v = nd(r);
            d_pooled[sl] = up(hp);
            d_pooled16[sl] = reinterpret_cast<float*>(up(hp16));
            d_dead[sl] = up(hd);
        }
        k::SlotQsaPtrs* d_sq = nullptr;
        ck(cudaMalloc(&d_sq, kSlots * sizeof(k::SlotQsaPtrs)));
        std::vector<float> h_qidx((size_t) (kRows * QI));
        for (auto& v : h_qidx) v = nd(r);
        float* d_qidx = up(h_qidx);
        float *d_sc_ref = nullptr, *d_sc_got = nullptr;
        ck(cudaMalloc(&d_sc_ref, (size_t) (kRows * max_blocks) * sizeof(float)));
        ck(cudaMalloc(&d_sc_got, (size_t) (kRows * max_blocks) * sizeof(float)));
        k::BatchStepMeta* d_meta = nullptr;
        ck(cudaMalloc(&d_meta, sizeof(k::BatchStepMeta)));
        int32_t* d_steps = nullptr;
        ck(cudaMalloc(&d_steps, (size_t) (kRows * k::kStepCount) * sizeof(int32_t)));

        struct RunCfg { int cap_S; int cap_runs; int n_runs; int slot[4]; int ntok[4]; int64_t base_ctx[4]; };
        const RunCfg cfgs[] = {
            {2, 2, 1, {0, 0, 0, 0}, {2, 0, 0, 0}, {4097, 0, 0, 0}},          // cap_S=2 -> MAX_NQ=2, partial tail
            {2, 2, 2, {1, 2, 0, 0}, {1, 1, 0, 0}, {1500, 20003, 0, 0}},      // cap_S=2, 2 single-token runs
            {8, 4, 2, {0, 3, 0, 0}, {4, 4, 0, 0}, {16385, 8192, 0, 0}},      // cap_S=8 -> MAX_NQ=4, c=8 2x4-row runs
            {8, 4, 3, {2, 0, 1, 0}, {3, 2, 1, 0}, {37, 19999, 2048, 0}},     // heterogeneous ntok=3,2,1
            {8, 2, 2, {1, 3, 0, 0}, {6, 2, 0, 0}, {9001, 513, 0, 0}},        // ntok=6 > MAX_NQ=4 multi-slice + ntok=2
        };

        cudaStream_t gs = nullptr;
        ck(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
        for (bool fp16 : {false, true}) {
            std::vector<k::SlotQsaPtrs> h_sq(kSlots);
            for (int sl = 0; sl < kSlots; ++sl) {
                h_sq[sl] = k::SlotQsaPtrs{};
                h_sq[sl].idx_pooled = fp16 ? d_pooled16[sl] : d_pooled[sl];
                h_sq[sl].idx_dead = d_dead[sl];
            }
            ck(cudaMemcpyAsync(d_sq, h_sq.data(), kSlots * sizeof(k::SlotQsaPtrs), cudaMemcpyHostToDevice, gs));
            cudaGraphExec_t gexec8 = nullptr;
            for (size_t ci = 0; ci < sizeof(cfgs) / sizeof(cfgs[0]); ++ci) {
                const RunCfg& c = cfgs[ci];
                k::BatchStepMeta hm{};
                hm.n_runs = c.n_runs;
                hm.cap_S = c.cap_S;
                std::vector<int32_t> h_steps((size_t) (kRows * k::kStepCount), 0);
                int cur = 0;
                for (int ri = 0; ri < c.n_runs; ++ri) {
                    hm.run_slot[ri] = c.slot[ri];
                    hm.run_first[ri] = cur;
                    hm.run_ntok[ri] = c.ntok[ri];
                    hm.row_is_run_head[cur] = 1;
                    for (int j = 0; j < c.ntok[ri]; ++j) {
                        hm.row_slot[cur + j] = c.slot[ri];
                        k::qsa_step_fill(h_steps.data() + (cur + j) * k::kStepCount, c.base_ctx[ri] + j, s);
                    }
                    cur += c.ntok[ri];
                }
                hm.active_S = cur;
                ck(cudaMemcpyAsync(d_meta, &hm, sizeof(hm), cudaMemcpyHostToDevice, gs));
                ck(cudaMemcpyAsync(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice, gs));
                ck(cudaMemsetAsync(d_sc_ref, 0, (size_t) (kRows * max_blocks) * sizeof(float), gs));
                ck(cudaMemsetAsync(d_sc_got, 0, (size_t) (kRows * max_blocks) * sizeof(float), gs));

                for (int ri = 0; ri < c.n_runs; ++ri) {
                    const int f = hm.run_first[ri], m = hm.run_ntok[ri], sl = c.slot[ri];
                    k::qsa_block_scores(fp16 ? d_pooled16[sl] : d_pooled[sl], d_dead[sl], d_qidx + f * QI, d_steps + f * k::kStepCount, m,
                                        max_blocks, s, d_sc_ref + f * max_blocks, gs, -1, fp16);
                }
                if (c.cap_S == 8 && c.cap_runs == 4) {
                    if (gexec8 == nullptr) {
                        cudaGraph_t gr = nullptr;
                        ck(cudaStreamBeginCapture(gs, cudaStreamCaptureModeThreadLocal));
                        k::qsa_block_scores_meta(d_meta, d_sq, d_qidx, d_steps, 8, 4, max_blocks, s, d_sc_got, gs, fp16);
                        ck(cudaStreamEndCapture(gs, &gr));
                        ck(cudaGraphInstantiate(&gexec8, gr, 0));
                        ck(cudaGraphDestroy(gr));
                    }
                    ck(cudaGraphLaunch(gexec8, gs));
                } else {
                    k::qsa_block_scores_meta(d_meta, d_sq, d_qidx, d_steps, c.cap_S, c.cap_runs, max_blocks, s, d_sc_got,
                                             gs, fp16);
                }
                ck(cudaStreamSynchronize(gs));
                const auto ref_v = down(d_sc_ref, (size_t) (cur * max_blocks));
                const auto got_v = down(d_sc_got, (size_t) (cur * max_blocks));
                for (int t = 0; t < cur; ++t) {
                    const int64_t nb = h_steps[(size_t) (t * k::kStepCount + k::kStepNBid)] + 1;
                    if (std::memcmp(&ref_v[(size_t) (t * max_blocks)], &got_v[(size_t) (t * max_blocks)],
                                    (size_t) nb * sizeof(float)) != 0) {
                        std::fprintf(stderr, "FAIL qsa_block_scores_meta run_share cfg=%zu fp16=%d row=%d\n",
                                     ci, (int) fp16, t);
                        return 1;
                    }
                }
            }
            if (gexec8 != nullptr) ck(cudaGraphExecDestroy(gexec8));
        }
        ck(cudaStreamDestroy(gs));
        ck(cudaFree(d_steps)); ck(cudaFree(d_meta)); ck(cudaFree(d_sc_got)); ck(cudaFree(d_sc_ref));
        ck(cudaFree(d_qidx)); ck(cudaFree(d_sq));
        for (int sl = 0; sl < kSlots; ++sl) { ck(cudaFree(d_pooled[sl])); ck(cudaFree(d_pooled16[sl])); ck(cudaFree(d_dead[sl])); }
    }

#ifdef STRATA_Q4_OPT
    // STRATA_QWEN4_QSA_IDX_I8=1: sm_80+ INT8 IMMA.16832.S8.S8 32-query QSA block scorer parity test.
    // Verifies odd/tail query and block shapes (nq in {1, 7, 31, 32, 33, 65}, max_blocks in {97, 320}),
    // FP32 and FP16 pooled keys, zero query/key rows (no NaN/Inf), dual-canary OOB protection, independent
    // CPU exact INT8 oracle (max_rel <= 5e-3), FP32 reference NMSE (<= 2e-3), and CUDA Graph capture/replay.
    {
        int dev = 0, major = 0, minor = 0;
        ck(cudaGetDevice(&dev));
        ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
        ck(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
        const char* q4_opt_env = std::getenv("STRATA_Q4_OPT");
        const bool q4_opt_on = (q4_opt_env == nullptr || q4_opt_env[0] != '0');
        if (major >= 8 && q4_opt_on) {
            auto f16_to_f32_host = [](uint16_t h) -> float {
                const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
                const uint32_t exp = (h >> 10) & 0x1fu;
                const uint32_t mant = h & 0x3ffu;
                uint32_t bits = 0u;
                if (exp == 0u) {
                    if (mant != 0u) {
                        const float v = std::ldexp((float) mant, -24);
                        return (h & 0x8000u) ? -v : v;
                    }
                    bits = sign;
                } else if (exp == 31u) {
                    bits = sign | 0x7f800000u | (mant << 13);
                } else {
                    bits = sign | ((exp + 112u) << 23) | (mant << 13);
                }
                float f = 0.0f;
                std::memcpy(&f, &bits, 4);
                return f;
            };
            auto set_i8_env = [](const char* val) {
#if defined(_WIN32)
                _putenv_s("STRATA_QWEN4_QSA_IDX_I8", val);
#else
                setenv("STRATA_QWEN4_QSA_IDX_I8", val, 1);
#endif
            };

            const k::QsaShapes s = k::qsa_real_shapes();
            const int64_t D = s.idx_dim;
            const int64_t H = s.idx_n_head;
            const int64_t R = s.idx_block;
            constexpr size_t kCanary = 64;
            const uint32_t kCanaryBits = 0xDEADC0DEu;
            float kCanaryVal = 0.0f;
            std::memcpy(&kCanaryVal, &kCanaryBits, 4);

            std::mt19937 rng(20261221u);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            cudaStream_t st_i8 = nullptr;
            ck(cudaStreamCreateWithFlags(&st_i8, cudaStreamNonBlocking));

            struct ShapeCase { int64_t nq; int64_t max_blocks; bool fp16; };
            const ShapeCase shape_cases[] = {
                {1,  97,  false},
                {7,  97,  true},
                {31, 97,  false},
                {32, 320, false},
                {33, 320, true},
                {65, 320, false},
            };

            for (const ShapeCase& sc : shape_cases) {
                const int64_t nq = sc.nq, mb = sc.max_blocks;
                std::vector<float> h_pooled((size_t) (mb * D));
                std::vector<uint16_t> h_pooled16((size_t) (mb * D));
                std::vector<float> h_dead((size_t) D);
                std::vector<float> h_q((size_t) (nq * H * D));
                for (size_t i = 0; i < h_pooled.size(); ++i) {
                    if (sc.fp16) {
                        h_pooled16[i] = rnd_half(rng);
                        h_pooled[i] = f16_to_f32_host(h_pooled16[i]);
                    } else {
                        h_pooled[i] = nd(rng);
                    }
                }
                // Inject an all-zero key block (block 3 when mb > 4) to verify 0-amax safety
                if (mb > 4) {
                    for (int64_t d = 0; d < D; ++d) {
                        h_pooled[(size_t) (3 * D + d)] = 0.0f;
                        if (sc.fp16) h_pooled16[(size_t) (3 * D + d)] = 0u;
                    }
                }
                for (auto& v : h_dead) v = nd(rng);
                for (auto& v : h_q) v = nd(rng);
                // Inject an all-zero query head row (row 0, head 1) to verify 0-amax safety
                for (int64_t d = 0; d < D; ++d) h_q[(size_t) (1 * D + d)] = 0.0f;

                std::vector<int32_t> h_steps((size_t) (nq * k::kStepCount), 0);
                int64_t active_blocks = 0;
                for (int64_t qi = 0; qi < nq; ++qi) {
                    // Mix odd contexts spanning partial and multi-tile block counts
                    const int64_t pos = std::min<int64_t>((mb - 1) * R - 1, 25 + qi * 19 + (qi % 3));
                    k::qsa_step_fill(h_steps.data() + qi * k::kStepCount, pos, s);
                    const int64_t nb = h_steps[(size_t) (qi * k::kStepCount + k::kStepNBid)] + 1;
                    if (nb > active_blocks) active_blocks = nb;
                }

                // Independent CPU exact symmetric INT8 oracle matching block_scores_tc_q32_i8_kernel
                std::vector<float> h_oracle((size_t) (nq * mb), 0.0f);
                std::vector<int8_t> k_q8((size_t) (mb * D), 0);
                std::vector<float> k_sc((size_t) mb, 0.0f);
                for (int64_t b = 0; b < mb; ++b) {
                    float amax = 0.0f;
                    for (int64_t d = 0; d < D; ++d) amax = std::max(amax, std::fabs(h_pooled[(size_t) (b * D + d)]));
                    const float inv = (amax > 1e-35f) ? (127.0f / amax) : 0.0f;
                    k_sc[(size_t) b] = (amax > 1e-35f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                    for (int64_t d = 0; d < D; ++d) {
                        const long qv = std::lrintf(h_pooled[(size_t) (b * D + d)] * inv);
                        k_q8[(size_t) (b * D + d)] = (int8_t) std::max(-127L, std::min(127L, qv));
                    }
                }
                for (int64_t qi = 0; qi < nq; ++qi) {
                    const int64_t n_kv = h_steps[(size_t) (qi * k::kStepCount + k::kStepNKv)];
                    const int64_t n_bid = h_steps[(size_t) (qi * k::kStepCount + k::kStepNBid)];
                    std::vector<int8_t> q_q8((size_t) (H * D), 0);
                    std::vector<float> q_sc((size_t) H, 0.0f);
                    for (int64_t h = 0; h < H; ++h) {
                        float amax = 0.0f;
                        for (int64_t d = 0; d < D; ++d)
                            amax = std::max(amax, std::fabs(h_q[(size_t) ((qi * H + h) * D + d)]));
                        const float inv = (amax > 1e-35f) ? (127.0f / amax) : 0.0f;
                        q_sc[(size_t) h] = (amax > 1e-35f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                        for (int64_t d = 0; d < D; ++d) {
                            const long qv = std::lrintf(h_q[(size_t) ((qi * H + h) * D + d)] * inv);
                            q_q8[(size_t) (h * D + d)] = (int8_t) std::max(-127L, std::min(127L, qv));
                        }
                    }
                    for (int64_t b = 0; b < n_bid; ++b) {
                        float score = 0.0f;
                        for (int64_t h = 0; h < H; ++h) {
                            int32_t acc = 0;
                            for (int64_t d = 0; d < D; ++d)
                                acc += (int32_t) q_q8[(size_t) (h * D + d)] * (int32_t) k_q8[(size_t) (b * D + d)];
                            score += (float) (acc > 0 ? acc : 0) * (q_sc[(size_t) h] * k_sc[(size_t) b]);
                        }
                        h_oracle[(size_t) (qi * mb + b)] = score;
                    }
                    // Tail block n_bid: exact FP32 dot against dead + 1e9 when partial
                    float tscore = 0.0f;
                    for (int64_t h = 0; h < H; ++h) {
                        float acc = 0.0f;
                        for (int64_t d = 0; d < D; ++d)
                            acc += h_dead[(size_t) d] * h_q[(size_t) ((qi * H + h) * D + d)];
                        tscore += acc > 0.0f ? acc : 0.0f;
                    }
                    if (n_kv % R != 0) tscore += 1e9f;
                    h_oracle[(size_t) (qi * mb + n_bid)] = tscore;
                }

                float* d_p = sc.fp16 ? reinterpret_cast<float*>(up(h_pooled16)) : up(h_pooled);
                float* d_d = up(h_dead);
                float* d_q = up(h_q);
                int32_t* d_st = up(h_steps);
                const size_t sc_elems = (size_t) (nq * mb);
                std::vector<float> h_can(sc_elems + 2 * kCanary, kCanaryVal);
                float* d_sc_i8_raw = up(h_can);
                float* d_sc_ref = nullptr;
                ck(cudaMalloc(&d_sc_ref, sc_elems * sizeof(float)));
                ck(cudaMemsetAsync(d_sc_ref, 0, sc_elems * sizeof(float), st_i8));
                ck(cudaMemsetAsync(d_sc_i8_raw + kCanary, 0, sc_elems * sizeof(float), st_i8));

                // Reference exact FP32 GPU scores
                set_i8_env("0");
                k::qsa_block_scores(d_p, d_d, d_q, d_st, nq, mb, s, d_sc_ref, st_i8, active_blocks, sc.fp16);

                // Opt-in INT8 IMMA scorer
                set_i8_env("1");
                const bool ok_launch = k::qsa_block_scores_tc(d_p, d_d, d_q, d_st, nq, mb, s, d_sc_i8_raw + kCanary,
                                                              st_i8, active_blocks, sc.fp16, false);
                ck(cudaStreamSynchronize(st_i8));
                if (!ok_launch) {
                    set_i8_env("0");
                    std::fprintf(stderr, "FAIL qsa_idx_i8: qsa_block_scores_tc returned false on sm_%d%d\n", major, minor);
                    return 1;
                }
                const auto got_all = down(d_sc_i8_raw, sc_elems + 2 * kCanary);
                const auto ref_f32 = down(d_sc_ref, sc_elems);
                for (size_t c = 0; c < kCanary; ++c) {
                    uint32_t b0 = 0, b1 = 0;
                    std::memcpy(&b0, &got_all[c], 4);
                    std::memcpy(&b1, &got_all[kCanary + sc_elems + c], 4);
                    if (b0 != kCanaryBits || b1 != kCanaryBits) {
                        set_i8_env("0");
                        std::fprintf(stderr, "FAIL qsa_idx_i8: canary corrupted (nq=%lld mb=%lld fp16=%d)\n",
                                     (long long) nq, (long long) mb, (int) sc.fp16);
                        return 1;
                    }
                }
                double sum_sq_err = 0.0, sum_sq_ref = 0.0;
                float max_rel_oracle = 0.0f;
                for (int64_t qi = 0; qi < nq; ++qi) {
                    const int64_t n_bid = h_steps[(size_t) (qi * k::kStepCount + k::kStepNBid)];
                    for (int64_t b = 0; b <= n_bid; ++b) {
                        const float g = got_all[kCanary + (size_t) (qi * mb + b)];
                        const float o = h_oracle[(size_t) (qi * mb + b)];
                        const float r = ref_f32[(size_t) (qi * mb + b)];
                        if (!std::isfinite(g)) {
                            set_i8_env("0");
                            std::fprintf(stderr, "FAIL qsa_idx_i8: non-finite output qi=%lld b=%lld\n",
                                         (long long) qi, (long long) b);
                            return 1;
                        }
                        const float rel = std::fabs(g - o) / std::max(1.0f, std::fabs(o));
                        if (rel > max_rel_oracle) max_rel_oracle = rel;
                        if (rel > 5e-3f) {
                            set_i8_env("0");
                            std::fprintf(stderr,
                                         "FAIL qsa_idx_i8 oracle drift (nq=%lld mb=%lld fp16=%d qi=%lld b=%lld): "
                                         "got=%.6f oracle=%.6f ref=%.6f rel=%.6f\n",
                                         (long long) nq, (long long) mb, (int) sc.fp16, (long long) qi, (long long) b,
                                         g, o, r, rel);
                            return 1;
                        }
                        if (b < n_bid) {
                            const double diff = (double) g - (double) r;
                            sum_sq_err += diff * diff;
                            sum_sq_ref += (double) r * (double) r;
                        }
                    }
                }
                const double nmse = sum_sq_ref > 0.0 ? (sum_sq_err / sum_sq_ref) : 0.0;
                if (!(nmse <= 2e-3)) {
                    set_i8_env("0");
                    std::fprintf(stderr, "FAIL qsa_idx_i8 FP32 NMSE too high (nq=%lld mb=%lld fp16=%d): nmse=%.6e\n",
                                 (long long) nq, (long long) mb, (int) sc.fp16, nmse);
                    return 1;
                }

                // CUDA Graph capture + replay parity on the largest case
                if (nq == 65 && mb == 320) {
                    float* d_sc_graph = nullptr;
                    ck(cudaMalloc(&d_sc_graph, sc_elems * sizeof(float)));
                    ck(cudaMemsetAsync(d_sc_graph, 0, sc_elems * sizeof(float), st_i8));
                    cudaGraph_t gr = nullptr;
                    cudaGraphExec_t gexec = nullptr;
                    ck(cudaStreamBeginCapture(st_i8, cudaStreamCaptureModeThreadLocal));
                    const bool g_ok = k::qsa_block_scores_tc(d_p, d_d, d_q, d_st, nq, mb, s, d_sc_graph, st_i8,
                                                             active_blocks, sc.fp16, false);
                    ck(cudaStreamEndCapture(st_i8, &gr));
                    if (!g_ok) {
                        set_i8_env("0");
                        std::fprintf(stderr, "FAIL qsa_idx_i8: graph capture returned false\n");
                        return 1;
                    }
                    ck(cudaGraphInstantiate(&gexec, gr, 0));
                    ck(cudaGraphDestroy(gr));
                    ck(cudaGraphLaunch(gexec, st_i8));
                    ck(cudaStreamSynchronize(st_i8));
                    const auto g_out = down(d_sc_graph, sc_elems);
                    for (int64_t qi = 0; qi < nq; ++qi) {
                        const int64_t nb = h_steps[(size_t) (qi * k::kStepCount + k::kStepNBid)] + 1;
                        if (std::memcmp(&got_all[kCanary + (size_t) (qi * mb)], &g_out[(size_t) (qi * mb)],
                                        (size_t) nb * sizeof(float)) != 0) {
                            set_i8_env("0");
                            std::fprintf(stderr, "FAIL qsa_idx_i8: captured graph replay differs on row %lld\n",
                                         (long long) qi);
                            return 1;
                        }
                    }
                    ck(cudaGraphExecDestroy(gexec));
                    ck(cudaFree(d_sc_graph));
                }

                ck(cudaFree(d_sc_ref));
                ck(cudaFree(d_sc_i8_raw));
                ck(cudaFree(d_st));
                ck(cudaFree(d_q));
                ck(cudaFree(d_d));
                ck(cudaFree(d_p));
            }
            set_i8_env("0");
            ck(cudaStreamDestroy(st_i8));

            // Opt-in Pass-1 INT8 IMMA.16832 + FP16-out two-pass parity (STRATA_QWEN4_TP_SCORE1_I8=1):
            // verifies raw Pass-1 FP16 scores vs CPU oracle + FP32 NMSE, 100% exact top-k match vs baseline
            // tp_score1_fp16tc_kernel and 3xTF32 qsa_block_scores_tc across all 6 adversarial distributions
            // (including near-duplicate, exact-tie, and wide-magnitude FP16 overflow fallback), plus graph capture.
            auto set_env = [](const char* name, const char* val) {
#if defined(_WIN32)
                _putenv_s(name, val ? val : "");
#else
                if (val) setenv(name, val, 1);
                else unsetenv(name);
#endif
            };
            const char* prev_tp_i8 = std::getenv("STRATA_QWEN4_TP_SCORE1_I8");
            char prev_tp_i8_buf[64] = {};
            const bool had_prev_tp_i8 = prev_tp_i8 != nullptr;
            if (had_prev_tp_i8) std::strncpy(prev_tp_i8_buf, prev_tp_i8, sizeof(prev_tp_i8_buf) - 1);

            set_env("STRATA_SELECT_TWO_PASS", "1");
            set_env("STRATA_SELECT_TWO_PASS_MIN", "0");
            set_env("STRATA_QWEN4_QSA_TPSCORE_FP16_TC", "1");

            if (k::qsa_two_pass_on()) {
                cudaStream_t st_tp = nullptr;
                ck(cudaStreamCreateWithFlags(&st_tp, cudaStreamNonBlocking));
                const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
                auto f32_to_f16_rne_host = [](float x) -> uint16_t {
                    uint32_t u = 0;
                    std::memcpy(&u, &x, 4);
                    const uint32_t sign = (u >> 16) & 0x8000u;
                    const uint32_t exp = (u >> 23) & 0xffu;
                    const uint32_t mant = u & 0x7fffffu;
                    if (exp == 255u) return (uint16_t) (sign | 0x7c00u | (mant ? 0x0200u : 0u));
                    const int e = (int) exp - 127 + 15;
                    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
                    if (e <= 0) {
                        if (e < -10) return (uint16_t) sign;
                        const uint32_t m = mant | 0x800000u;
                        const int shift = 14 - e;
                        const uint32_t half = 1u << (shift - 1);
                        const uint32_t r = (m + half - 1u + ((m >> shift) & 1u)) >> shift;
                        return (uint16_t) (sign | r);
                    }
                    const uint32_t round_bit = mant & 0x1fffu;
                    uint32_t h = ((uint32_t) e << 10) | (mant >> 13);
                    if (round_bit > 0x1000u || (round_bit == 0x1000u && (h & 1u))) ++h;
                    return (uint16_t) (sign | h);
                };

                // Part A: Raw Pass-1 tp_score1_i8_kernel FP16 accuracy (n_kv <= width -> band exits without touching row_h).
                for (bool fp16 : {false, true}) {
                    const int64_t nq = 33, mb = 320, nq_cap = 256;
                    std::vector<float> h_pooled((size_t) (mb * D)), h_dead((size_t) D), h_q((size_t) (nq * H * D));
                    std::vector<uint16_t> h_pooled16((size_t) (mb * D));
                    for (size_t i = 0; i < h_pooled.size(); ++i) {
                        if (fp16) { h_pooled16[i] = rnd_half(rng); h_pooled[i] = f16_to_f32_host(h_pooled16[i]); }
                        else h_pooled[i] = nd(rng);
                    }
                    for (int64_t d = 0; d < D; ++d) { h_pooled[(size_t) (5 * D + d)] = 0.0f; h_pooled16[(size_t) (5 * D + d)] = 0u; }
                    for (auto& v : h_dead) v = nd(rng);
                    for (auto& v : h_q) v = nd(rng);
                    for (int64_t d = 0; d < D; ++d) h_q[(size_t) (2 * D + d)] = 0.0f;

                    std::vector<int32_t> h_steps((size_t) (nq * k::kStepCount), 0);
                    int64_t active = 0;
                    for (int64_t qi = 0; qi < nq; ++qi) {
                        const int64_t pos = 200 + qi * 23;   // n_kv <= 1024 <= width (2048): raw Pass-1 FP16 output preserved
                        k::qsa_step_fill(h_steps.data() + qi * k::kStepCount, pos, s);
                        active = std::max<int64_t>(active, h_steps[(size_t) (qi * k::kStepCount + k::kStepNBid)] + 1);
                    }
                    const int64_t last_nbid = active - 1;
                    const uint64_t sbytes = k::qsa_two_pass_scratch_bytes(nq_cap, mb);
                    float* d_p = fp16 ? reinterpret_cast<float*>(up(h_pooled16)) : up(h_pooled);
                    float* d_d = up(h_dead);
                    float* d_q = up(h_q);
                    int32_t* d_st = up(h_steps);
                    void* d_scr = nullptr;
                    ck(cudaMalloc(&d_scr, sbytes));
                    const size_t sc_elems = (size_t) (nq * mb);
                    std::vector<float> h_can(sc_elems + 2 * kCanary, kCanaryVal);
                    float* d_sc_i8_raw = up(h_can);
                    float* d_sc_ref = nullptr;
                    ck(cudaMalloc(&d_sc_ref, sc_elems * sizeof(float)));

                    k::qsa_block_scores(d_p, d_d, d_q, d_st, nq, mb, s, d_sc_ref, st_tp, active, fp16);
                    set_env("STRATA_QWEN4_TP_SCORE1_I8", "1");
                    const bool ok_k = k::qsa_two_pass_keys(d_p, last_nbid, nq_cap, mb, d_scr, sbytes, st_tp, fp16);
                    const bool ok_s = k::qsa_block_scores_two_pass(d_p, d_d, d_q, d_st, nq, nq_cap, mb, s,
                                                                   d_sc_i8_raw + kCanary, d_scr, sbytes, st_tp, active, fp16);
                    ck(cudaStreamSynchronize(st_tp));
                    if (!ok_k || !ok_s) {
                        set_env("STRATA_QWEN4_TP_SCORE1_I8", had_prev_tp_i8 ? prev_tp_i8_buf : nullptr);
                        std::fprintf(stderr, "FAIL tp_score1_i8 pass1: launch returned false (fp16=%d)\n", (int) fp16);
                        return 1;
                    }
                    const auto got_raw = down(d_sc_i8_raw, sc_elems + 2 * kCanary);
                    const auto ref_f32 = down(d_sc_ref, sc_elems);
                    for (size_t c = 0; c < kCanary; ++c) {
                        uint32_t b0 = 0, b1 = 0;
                        std::memcpy(&b0, &got_raw[c], 4);
                        std::memcpy(&b1, &got_raw[kCanary + sc_elems + c], 4);
                        if (b0 != kCanaryBits || b1 != kCanaryBits) {
                            set_env("STRATA_QWEN4_TP_SCORE1_I8", had_prev_tp_i8 ? prev_tp_i8_buf : nullptr);
                            std::fprintf(stderr, "FAIL tp_score1_i8 pass1: canary corrupted (fp16=%d)\n", (int) fp16);
                            return 1;
                        }
                    }
                    // Independent CPU exact 3-pass split2 INT8 IMMA (qh*kh + qh*kl + ql*kh) + FP16 oracle
                    std::vector<int8_t> k_qh((size_t) (mb * D), 0), k_ql((size_t) (mb * D), 0);
                    std::vector<float> k_sc((size_t) mb, 0.0f);
                    for (int64_t b = 0; b < mb; ++b) {
                        float amax = 0.0f;
                        for (int64_t d = 0; d < D; ++d) amax = std::max(amax, std::fabs(h_pooled[(size_t) (b * D + d)]));
                        const float inv256 = (amax > 1e-35f) ? (32512.0f / amax) : 0.0f;
                        k_sc[(size_t) b] = (amax > 1e-35f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                        for (int64_t d = 0; d < D; ++d) {
                            long X = std::lrintf(h_pooled[(size_t) (b * D + d)] * inv256);
                            X = std::max(-32512L, std::min(32512L, X));
                            const long hi = (X + 128L) >> 8;
                            k_qh[(size_t) (b * D + d)] = (int8_t) hi;
                            k_ql[(size_t) (b * D + d)] = (int8_t) (X - (hi << 8));
                        }
                    }
                    double sse = 0.0, ssr = 0.0;
                    for (int64_t qi = 0; qi < nq; ++qi) {
                        const int64_t n_bid = h_steps[(size_t) (qi * k::kStepCount + k::kStepNBid)];
                        std::vector<int8_t> q_qh((size_t) (H * D), 0), q_ql((size_t) (H * D), 0);
                        std::vector<float> q_sc((size_t) H, 0.0f);
                        for (int64_t h = 0; h < H; ++h) {
                            float amax = 0.0f;
                            for (int64_t d = 0; d < D; ++d) amax = std::max(amax, std::fabs(h_q[(size_t) ((qi * H + h) * D + d)]));
                            const float inv256 = (amax > 1e-35f) ? (32512.0f / amax) : 0.0f;
                            q_sc[(size_t) h] = (amax > 1e-35f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                            for (int64_t d = 0; d < D; ++d) {
                                long X = std::lrintf(h_q[(size_t) ((qi * H + h) * D + d)] * inv256);
                                X = std::max(-32512L, std::min(32512L, X));
                                const long hi = (X + 128L) >> 8;
                                q_qh[(size_t) (h * D + d)] = (int8_t) hi;
                                q_ql[(size_t) (h * D + d)] = (int8_t) (X - (hi << 8));
                            }
                        }
                        const uint16_t* row_h = reinterpret_cast<const uint16_t*>(&got_raw[kCanary + (size_t) (qi * mb)]);
                        for (int64_t b = 0; b < n_bid; ++b) {
                            float o = 0.0f;
                            for (int64_t h = 0; h < H; ++h) {
                                int32_t acc_hi = 0, acc_lo = 0;
                                for (int64_t d = 0; d < D; ++d) {
                                    const int32_t qh = (int32_t) q_qh[(size_t) (h * D + d)];
                                    const int32_t ql = (int32_t) q_ql[(size_t) (h * D + d)];
                                    const int32_t kh = (int32_t) k_qh[(size_t) (b * D + d)];
                                    const int32_t kl = (int32_t) k_ql[(size_t) (b * D + d)];
                                    acc_hi += qh * kh;
                                    acc_lo += qh * kl + ql * kh;
                                }
                                const float dot = (float) acc_hi + (float) acc_lo * (1.0f / 256.0f);
                                o += (dot > 0.0f ? dot : 0.0f) * (q_sc[(size_t) h] * k_sc[(size_t) b]);
                            }
                            const float o16 = f16_to_f32_host(f32_to_f16_rne_host(o));
                            const float g = f16_to_f32_host(row_h[b]);
                            const float r = ref_f32[(size_t) (qi * mb + b)];
                            if (!std::isfinite(g) || std::fabs(g - o16) / std::max(1.0f, std::fabs(o16)) > 2e-3f) {
                                set_env("STRATA_QWEN4_TP_SCORE1_I8", had_prev_tp_i8 ? prev_tp_i8_buf : nullptr);
                                std::fprintf(stderr, "FAIL tp_score1_i8 pass1 oracle drift (fp16=%d qi=%lld b=%lld): got=%.5f o16=%.5f ref=%.5f\n",
                                             (int) fp16, (long long) qi, (long long) b, g, o16, r);
                                return 1;
                            }
                            const double diff = (double) g - (double) r;
                            sse += diff * diff;
                            ssr += (double) r * (double) r;
                        }
                    }
                    const double nmse = ssr > 0.0 ? (sse / ssr) : 0.0;
                    if (!(nmse <= 1e-5)) {
                        set_env("STRATA_QWEN4_TP_SCORE1_I8", had_prev_tp_i8 ? prev_tp_i8_buf : nullptr);
                        std::fprintf(stderr, "FAIL tp_score1_i8 pass1 NMSE=%.6e > 1e-5 (fp16=%d)\n", nmse, (int) fp16);
                        return 1;
                    }
                    ck(cudaFree(d_sc_ref)); ck(cudaFree(d_sc_i8_raw)); ck(cudaFree(d_scr));
                    ck(cudaFree(d_st)); ck(cudaFree(d_q)); ck(cudaFree(d_d)); ck(cudaFree(d_p));
                }

                // Part B: Full 2-pass top-k recall parity (100% exact match vs baseline tp_score1_fp16tc_kernel AND 3xTF32).
                enum TpKind { kTpNormal, kTpIndexer, kTpSmall, kTpNear, kTpDup, kTpWide, kTpOutlierSink, kTpAdversarialEq };
                struct TpCase { int64_t ctx; int64_t nq; int64_t extra_stride; TpKind kind; bool fp16; bool graph; bool require_zero_fb; };
                const TpCase tp_cases[] = {
                    {16384, 33, 1, kTpNormal,        false, true,  true},   // odd nq=33, odd max_blocks (4097), + CUDA Graph replay
                    {16384, 33, 2, kTpIndexer,       true,  false, true},   // pooled FP16, even max_blocks (4098)
                    {16384, 32, 2, kTpSmall,         false, false, true},   // small integer exact ties
                    {16384, 32, 2, kTpNear,          false, false, true},   // 1e-6 near-duplicates (tests exact FP32 band rescore!)
                    {16384, 32, 2, kTpDup,           false, false, true},   // exact duplicate keys
                    {16384, 32, 2, kTpWide,          false, false, false},  // wide magnitudes (>65504 FP16 overflow -> full tile fallback!)
                    {65536, 64, 2, kTpIndexer,       true,  false, true},   // full 64K (nb=16,384) serving regime!
                    {65536, 32, 2, kTpOutlierSink,   true,  false, true},   // 64K 12x outlier channels + 15x attention sinks (0% fallback!)
                    {16384, 16, 2, kTpAdversarialEq, false, false, false},  // rank-1 correlated q == k (proves deterministic CS soundness!)
                };
                for (size_t ci = 0; ci < sizeof(tp_cases) / sizeof(tp_cases[0]); ++ci) {
                    const TpCase& tc = tp_cases[ci];
                    const int64_t nq = tc.nq, nq_cap = 256;
                    const int64_t mb = tc.ctx / R + tc.extra_stride;
                    std::mt19937 trng(88001u + (unsigned) ci * 1009u);
                    std::uniform_int_distribution<int> small(-3, 3), expo(-16, 16), coin(0, 9);
                    std::vector<float> h_pooled((size_t) (mb * D), 0.0f), h_dead((size_t) D), h_q((size_t) (nq * H * D));
                    std::vector<uint16_t> h_pooled16((size_t) (mb * D), 0u);
                    std::vector<float> common_dir((size_t) D, 0.0f);
                    if (tc.kind == kTpOutlierSink) {
                        for (int i = 0; i < D; ++i) common_dir[(size_t) i] = nd(trng) * (i < 4 ? 12.0f : 1.0f) * 0.4f;
                    }
                    auto unit = [&](float* v, int n, float norm) {
                        double ss = 0.0;
                        for (int i = 0; i < n; ++i) ss += (double) v[i] * v[i];
                        const float f = ss > 0.0 ? (float) (norm / std::sqrt(ss)) : 0.0f;
                        for (int i = 0; i < n; ++i) v[i] *= f;
                    };
                    for (int64_t b = 0; b < mb; ++b) {
                        float* kb = h_pooled.data() + b * D;
                        if (tc.kind == kTpIndexer) {
                            for (int cell = 0; cell < 4; ++cell) {
                                float ck_[128];
                                for (int i = 0; i < D; ++i) ck_[i] = nd(trng);
                                unit(ck_, (int) D, std::sqrt((float) D));
                                for (int i = 0; i < D; ++i) kb[i] += 0.25f * ck_[i];
                            }
                        } else if (tc.kind == kTpOutlierSink) {
                            const float sink = (b < 4) ? 15.0f : 1.0f;
                            for (int i = 0; i < D; ++i) {
                                const float ch = (i < 4) ? 12.0f : 1.0f;
                                kb[i] = (nd(trng) * ch + common_dir[(size_t) i]) * sink;
                            }
                        } else if (tc.kind == kTpAdversarialEq) {
                            for (int i = 0; i < D; ++i) kb[i] = (i == 0) ? 3.0f : 1.000123f;
                        } else if (tc.kind == kTpNear && b > 0 && coin(trng) < 5) {
                            for (int i = 0; i < D; ++i) kb[i] = kb[i - D] * (1.0f + 1e-6f * nd(trng));
                        } else if (tc.kind == kTpDup && b >= 8 && coin(trng) < 5) {
                            const int64_t src = (int64_t) (trng() % (uint32_t) b);
                            std::memcpy(kb, h_pooled.data() + src * D, (size_t) D * 4);
                        } else {
                            for (int i = 0; i < D; ++i) {
                                if (tc.kind == kTpWide) kb[i] = coin(trng) == 0 ? 0.0f : std::ldexp(nd(trng), expo(trng));
                                else if (tc.kind == kTpSmall) kb[i] = (float) small(trng);
                                else kb[i] = nd(trng);
                            }
                        }
                        if (tc.fp16) {
                            for (int i = 0; i < D; ++i) {
                                h_pooled16[(size_t) (b * D + i)] = f32_to_f16_rne_host(kb[i]);
                                kb[i] = f16_to_f32_host(h_pooled16[(size_t) (b * D + i)]);
                            }
                        }
                    }
                    for (auto& v : h_dead) v = nd(trng);
                    for (int64_t i = 0; i < nq; ++i) {
                        for (int64_t h = 0; h < H; ++h) {
                            float* qh = h_q.data() + (i * H + h) * D;
                            if (tc.kind == kTpIndexer) {
                                for (int j = 0; j < D; ++j) qh[j] = nd(trng);
                                for (int r = 0; r < 3; ++r) {
                                    const float* kb = h_pooled.data() + (int64_t) (trng() % (uint32_t) (mb - 2)) * D;
                                    for (int j = 0; j < D; ++j) qh[j] += 0.5f * kb[j];
                                }
                                unit(qh, (int) D, std::sqrt((float) D));
                            } else if (tc.kind == kTpOutlierSink) {
                                for (int j = 0; j < D; ++j) {
                                    const float ch = (j < 4) ? 12.0f : 1.0f;
                                    qh[j] = nd(trng) * ch + common_dir[(size_t) j] * 0.6f;
                                }
                            } else if (tc.kind == kTpAdversarialEq) {
                                for (int j = 0; j < D; ++j) qh[j] = (j == 0) ? 3.0f : 1.000123f;
                            } else {
                                for (int j = 0; j < D; ++j) {
                                    if (tc.kind == kTpWide) qh[j] = coin(trng) == 0 ? 0.0f : std::ldexp(nd(trng), expo(trng));
                                    else if (tc.kind == kTpSmall) qh[j] = (float) small(trng);
                                    else qh[j] = nd(trng);
                                }
                            }
                        }
                    }
                    std::vector<int32_t> h_steps((size_t) (nq * k::kStepCount), 0);
                    for (int64_t i = 0; i < nq; ++i) {
                        const int64_t pos = tc.ctx - nq + i;
                        k::qsa_step_fill(h_steps.data() + i * k::kStepCount, pos, s);
                    }
                    const int64_t last_nbid = h_steps[(size_t) ((nq - 1) * k::kStepCount + k::kStepNBid)];
                    const int64_t active = last_nbid + 1;
                    const uint64_t sbytes = k::qsa_two_pass_scratch_bytes(nq_cap, mb);
                    const size_t n_sc = (size_t) (nq * mb), n_id = (size_t) (nq * cap);

                    float* d_p = tc.fp16 ? reinterpret_cast<float*>(up(h_pooled16)) : up(h_pooled);
                    float* d_d = up(h_dead);
                    float* d_q = up(h_q);
                    int32_t* d_st = up(h_steps);
                    float *d_ref_sc = nullptr, *d_base_sc = nullptr, *d_i8_sc = nullptr;
                    int32_t *d_ref_ids = nullptr, *d_base_ids = nullptr, *d_i8_ids = nullptr;
                    void *d_scr_base = nullptr, *d_scr_i8 = nullptr;
                    ck(cudaMalloc(&d_ref_sc, n_sc * 4)); ck(cudaMalloc(&d_base_sc, n_sc * 4)); ck(cudaMalloc(&d_i8_sc, n_sc * 4));
                    ck(cudaMalloc(&d_ref_ids, n_id * 4)); ck(cudaMalloc(&d_base_ids, n_id * 4)); ck(cudaMalloc(&d_i8_ids, n_id * 4));
                    ck(cudaMalloc(&d_scr_base, sbytes)); ck(cudaMalloc(&d_scr_i8, sbytes));

                    // 1. Exact 3xTF32 reference
                    set_env("STRATA_QWEN4_TP_SCORE1_I8", "0");
                    if (!k::qsa_block_scores_tc(d_p, d_d, d_q, d_st, nq, mb, s, d_ref_sc, st_tp, active, tc.fp16)) {
                        set_env("STRATA_QWEN4_TP_SCORE1_I8", had_prev_tp_i8 ? prev_tp_i8_buf : nullptr);
                        std::fprintf(stderr, "FAIL tp_score1_i8: ref qsa_block_scores_tc declined\n");
                        return 1;
                    }
                    k::qsa_block_topk(d_ref_sc, d_st, nq, mb, cap, s, d_ref_ids, st_tp, active);

                    // 2. Baseline 2-pass (tp_score1_fp16tc_kernel)
                    if (!k::qsa_two_pass_keys(d_p, last_nbid, nq_cap, mb, d_scr_base, sbytes, st_tp, tc.fp16) ||
                        !k::qsa_block_scores_two_pass(d_p, d_d, d_q, d_st, nq, nq_cap, mb, s, d_base_sc, d_scr_base, sbytes, st_tp, active, tc.fp16)) {
                        set_env("STRATA_QWEN4_TP_SCORE1_I8", had_prev_tp_i8 ? prev_tp_i8_buf : nullptr);
                        std::fprintf(stderr, "FAIL tp_score1_i8: baseline two-pass declined (case %zu)\n", ci);
                        return 1;
                    }
                    k::qsa_block_topk(d_base_sc, d_st, nq, mb, cap, s, d_base_ids, st_tp, active);

                    // 3. New tp_score1_i8 (IMMA.16832 + FP16 out)
                    unsigned long long st0[k::two_pass::kStatCount];
                    k::qsa_two_pass_stats(st0, true, st_tp);
                    set_env("STRATA_QWEN4_TP_SCORE1_I8", "1");
                    if (!k::qsa_two_pass_keys(d_p, last_nbid, nq_cap, mb, d_scr_i8, sbytes, st_tp, tc.fp16) ||
                        !k::qsa_block_scores_two_pass(d_p, d_d, d_q, d_st, nq, nq_cap, mb, s, d_i8_sc, d_scr_i8, sbytes, st_tp, active, tc.fp16)) {
                        set_env("STRATA_QWEN4_TP_SCORE1_I8", had_prev_tp_i8 ? prev_tp_i8_buf : nullptr);
                        std::fprintf(stderr, "FAIL tp_score1_i8: i8 two-pass declined (case %zu)\n", ci);
                        return 1;
                    }
                    k::qsa_block_topk(d_i8_sc, d_st, nq, mb, cap, s, d_i8_ids, st_tp, active);
                    k::qsa_two_pass_check(d_i8_sc, d_i8_ids, d_ref_sc, d_ref_ids, d_st, nq, nq_cap, mb, cap, d_scr_i8, st_tp);
                    ck(cudaStreamSynchronize(st_tp));

                    unsigned long long tp_st[k::two_pass::kStatCount];
                    k::qsa_two_pass_stats(tp_st, true, st_tp);
                    const auto h_ref_ids = down(d_ref_ids, n_id);
                    const auto h_base_ids = down(d_base_ids, n_id);
                    const auto h_i8_ids = down(d_i8_ids, n_id);
                    int64_t diff_base = 0, diff_ref = 0;
                    for (int64_t i = 0; i < nq; ++i) {
                        const int64_t n_kv = h_steps[(size_t) (i * k::kStepCount + k::kStepNKv)];
                        const int64_t w = std::min<int64_t>(n_kv, h_steps[(size_t) (i * k::kStepCount + k::kStepWidth)]);
                        if (!std::equal(h_base_ids.begin() + i * cap, h_base_ids.begin() + i * cap + w, h_i8_ids.begin() + i * cap)) ++diff_base;
                        if (!std::equal(h_ref_ids.begin() + i * cap, h_ref_ids.begin() + i * cap + w, h_i8_ids.begin() + i * cap)) ++diff_ref;
                    }
                    float chk_ratio_max = 0.0f;
                    const uint32_t ratio_bits = (uint32_t) tp_st[k::two_pass::kChkRatioMax];
                    std::memcpy(&chk_ratio_max, &ratio_bits, 4);
                    if (diff_base != 0 || diff_ref != 0 || tp_st[k::two_pass::kChkIdQueries] != 0 ||
                        tp_st[k::two_pass::kChkRescoredDiff] != 0 || tp_st[k::two_pass::kChkKeptOut] != 0 ||
                        !(chk_ratio_max < 1.0f) || (tc.require_zero_fb && tp_st[k::two_pass::kStFull] != 0)) {
                        set_env("STRATA_QWEN4_TP_SCORE1_I8", had_prev_tp_i8 ? prev_tp_i8_buf : nullptr);
                        std::fprintf(stderr,
                                     "FAIL tp_score1_i8 case %zu (ctx=%lld nq=%lld mb=%lld fp16=%d): diff_base=%lld diff_ref=%lld "
                                     "chk_id=%llu chk_resc=%llu chk_out=%llu ratio_max=%.4f full=%llu band=%llu\n",
                                     ci, (long long) tc.ctx, (long long) nq, (long long) mb, (int) tc.fp16,
                                     (long long) diff_base, (long long) diff_ref, tp_st[k::two_pass::kChkIdQueries],
                                     tp_st[k::two_pass::kChkRescoredDiff], tp_st[k::two_pass::kChkKeptOut],
                                     chk_ratio_max, tp_st[k::two_pass::kStFull], tp_st[k::two_pass::kStBand]);
                        return 1;
                    }

                    // CUDA Graph capture + replay check
                    if (tc.graph) {
                        int32_t* d_gr_ids = nullptr;
                        ck(cudaMalloc(&d_gr_ids, n_id * 4));
                        ck(cudaMemsetAsync(d_gr_ids, 0, n_id * 4, st_tp));
                        cudaGraph_t gr = nullptr;
                        cudaGraphExec_t gexec = nullptr;
                        ck(cudaStreamBeginCapture(st_tp, cudaStreamCaptureModeThreadLocal));
                        const bool g1 = k::qsa_two_pass_keys(d_p, last_nbid, nq_cap, mb, d_scr_i8, sbytes, st_tp, tc.fp16);
                        const bool g2 = k::qsa_block_scores_two_pass(d_p, d_d, d_q, d_st, nq, nq_cap, mb, s, d_i8_sc, d_scr_i8, sbytes, st_tp, active, tc.fp16);
                        k::qsa_block_topk(d_i8_sc, d_st, nq, mb, cap, s, d_gr_ids, st_tp, active);
                        ck(cudaStreamEndCapture(st_tp, &gr));
                        if (!g1 || !g2) {
                            set_env("STRATA_QWEN4_TP_SCORE1_I8", had_prev_tp_i8 ? prev_tp_i8_buf : nullptr);
                            std::fprintf(stderr, "FAIL tp_score1_i8: graph capture returned false\n");
                            return 1;
                        }
                        ck(cudaGraphInstantiate(&gexec, gr, 0));
                        ck(cudaGraphDestroy(gr));
                        ck(cudaGraphLaunch(gexec, st_tp));
                        ck(cudaStreamSynchronize(st_tp));
                        const auto h_gr_ids = down(d_gr_ids, n_id);
                        for (int64_t i = 0; i < nq; ++i) {
                            const int64_t n_kv = h_steps[(size_t) (i * k::kStepCount + k::kStepNKv)];
                            const int64_t w = std::min<int64_t>(n_kv, h_steps[(size_t) (i * k::kStepCount + k::kStepWidth)]);
                            if (!std::equal(h_i8_ids.begin() + i * cap, h_i8_ids.begin() + i * cap + w, h_gr_ids.begin() + i * cap)) {
                                set_env("STRATA_QWEN4_TP_SCORE1_I8", had_prev_tp_i8 ? prev_tp_i8_buf : nullptr);
                                std::fprintf(stderr, "FAIL tp_score1_i8: graph replay differs on row %lld\n", (long long) i);
                                return 1;
                            }
                        }
                        ck(cudaGraphExecDestroy(gexec));
                        ck(cudaFree(d_gr_ids));
                    }

                    ck(cudaFree(d_scr_i8)); ck(cudaFree(d_scr_base));
                    ck(cudaFree(d_i8_ids)); ck(cudaFree(d_base_ids)); ck(cudaFree(d_ref_ids));
                    ck(cudaFree(d_i8_sc)); ck(cudaFree(d_base_sc)); ck(cudaFree(d_ref_sc));
                    ck(cudaFree(d_st)); ck(cudaFree(d_q)); ck(cudaFree(d_d)); ck(cudaFree(d_p));
                }
                ck(cudaStreamDestroy(st_tp));
            }
            set_env("STRATA_QWEN4_TP_SCORE1_I8", had_prev_tp_i8 ? prev_tp_i8_buf : nullptr);
        }
    }
#endif

    std::printf("PASS: %d cases (4 KV formats x 1/2/4/8 rows of different slots + scores_meta run_share%s, %d declined): scores, ids and "
                "attention bitwise identical to one call per row\n", cases,
                std::getenv("STRATA_ATTN_LANECELL") ? ", lane-cell" : "", skipped);
    return 0;
}
