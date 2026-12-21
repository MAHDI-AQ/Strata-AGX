// src/kernels/qsa_prompt_attn_parity.cpp - perf-review D-1: the tensor-core prompt attention (qsa_prompt_attn.hpp)
// against the FP32 kernel it replaces (`qsa_decode_attn_batch`) and an FP64 host reference (GPU, synthetic, no model).
//
// Int8, FP16 and Q4_0 pools with random codes, scales and queries; selections shaped like the prompt path's (the 2,051
// widest, a recent window plus older cells that drift slowly from one query to the next, so neighbours share most
// of them as they do in a real prompt; short contexts take every cell). Checks:
//   1. against FP64, the new kernel's error is no larger than a small multiple of the old kernel's (both FP32 math);
//   2. the new and old outputs agree to a relative 1e-4 of the output scale;
// then times both over a prompt chunk (the old one in batches of 32, as prefill.cpp calls it).
// HIP builds (S6): the same checks for the RDNA4 matrix-core kernel (STRATA_HIP_WMMA), skipped (77) off gfx12.
// Usage: qsa_prompt_attn_parity [context=32768] [queries=2048] [reps=5]
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/core/emulate.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T) + 64), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
float h2f(uint16_t b) { __half h; *reinterpret_cast<uint16_t*>(&h) = b; return __half2float(h); }
uint16_t f2h(float f) { __half h = __float2half(f); return *reinterpret_cast<uint16_t*>(&h); }
#ifdef STRATA_Q4_OPT
struct ScopedEnvOverride {
    const char* name = nullptr;
    bool had_prev = false;
    char prev[64] = {};
    static void set_var(const char* k, const char* v) {
#if defined(_WIN32)
        _putenv_s(k, v ? v : "");
#else
        if (v) setenv(k, v, 1);
        else unsetenv(k);
#endif
    }
    ScopedEnvOverride(const char* k, const char* v) : name(k) {
        const char* cur = std::getenv(k);
        if (cur != nullptr) {
            had_prev = true;
            std::strncpy(prev, cur, sizeof(prev) - 1);
        }
        set_var(k, v);
    }
    ~ScopedEnvOverride() {
        if (name != nullptr) set_var(name, had_prev ? prev : nullptr);
    }
    ScopedEnvOverride(const ScopedEnvOverride&) = delete;
    ScopedEnvOverride& operator=(const ScopedEnvOverride&) = delete;
};
#endif

int run(int fmt, int64_t ctx, int64_t nq, int reps) {   // fmt 1 int8, 0 fp16, 2 q4_0
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (fmt == 2) {   // mode 4 (Q4_0 KV) runs on sm_80 and newer only: below that the dispatcher keeps the old kernel
        int dev = 0, major = 0;
        ck(cudaGetDevice(&dev), "device");
        ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "cc");
        const int eff_major = strata::cc_major_of(major);
        if (eff_major < 8) {
            std::printf("SKIP q4_0 ctx %lld: the tensor-core kernel takes Q4_0 KV on sm_80+ only (this device: sm_%d)\n",
                        (long long) ctx, eff_major);
            return 0;
        }
    }
#endif
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t HD = s.head_dim, NKV = s.n_head_kv, NH = s.n_head, PS = s.page_size;
    const int64_t pages = (ctx + PS - 1) / PS, rows = pages * NKV * PS;
    std::mt19937 rng(1234 + fmt);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> code(-127, 127);
    std::uniform_real_distribution<float> sc(0.005f, 0.03f);
    // pools; page table a shuffled permutation (the readers must follow it)
    std::vector<int8_t> kq, vq;
    std::vector<uint16_t> ks, vs, kh, vh;
    std::vector<uint8_t> k4, v4;   // q4_0: 8 blocks of {fp16 d, 16 code bytes} per row (kv_q4.hpp)
    constexpr int64_t B4 = 18, ROW4 = 8 * B4;
    if (fmt == 2) {
        std::uniform_int_distribution<int> byte(0, 255);
        // the scales as a q4_0 pool holds them: signed (ggml's d = max / -8) and spread over two decades, so a chunk's
        // cells mix signs and magnitudes (a positive-only bound on them overflowed FP16 on real K/V)
        std::uniform_real_distribution<float> lg(std::log(0.01f), std::log(1.0f));
        auto sc4 = [&](std::mt19937& r) { return std::exp(lg(r)) * (byte(r) & 1 ? -1.0f : 1.0f); };
        k4.resize(rows * ROW4); v4.resize(rows * ROW4);
        for (auto* pool : {&k4, &v4})
            for (int64_t b = 0; b < rows * 8; ++b) {
                const uint16_t d = f2h(sc4(rng));
                std::memcpy(pool->data() + b * B4, &d, 2);
                for (int j = 0; j < 16; ++j) (*pool)[b * B4 + 2 + j] = (uint8_t) byte(rng);
            }
    } else if (fmt == 1) {
        kq.resize(rows * HD); vq.resize(rows * HD); ks.resize(rows * 4); vs.resize(rows * 4);
        for (auto& x : kq) x = (int8_t) code(rng);
        for (auto& x : vq) x = (int8_t) code(rng);
        for (auto& x : ks) x = f2h(sc(rng));
        for (auto& x : vs) x = f2h(sc(rng));
    } else {
        kh.resize(rows * HD); vh.resize(rows * HD);
        for (auto& x : kh) x = f2h(nd(rng) * 1.5f);
        for (auto& x : vh) x = f2h(nd(rng));
    }
    std::vector<int32_t> table(pages);
    for (int64_t i = 0; i < pages; ++i) table[i] = (int32_t) i;
    std::shuffle(table.begin(), table.end(), rng);
    // queries at positions ctx - nq .. ctx - 1
    const int64_t cap = k::qsa_selection_width(ctx, s);
    std::vector<int32_t> ids((size_t) (nq * cap), 0), steps((size_t) (nq * k::kStepCount), 0);
    std::vector<float> q((size_t) (nq * NH * HD));
    for (auto& x : q) x = nd(rng) * 2.0f;
    std::vector<int32_t> old_cells;
    for (int64_t i = 0; i < nq; ++i) {
        const int64_t pos = ctx - nq + i, nkv = pos + 1;
        const int64_t w = k::qsa_selection_width(nkv, s);
        int32_t* sel = ids.data() + i * cap;
        steps[i * k::kStepCount + k::kStepWidth] = (int32_t) w;
        if (w == nkv) {
            for (int64_t c = 0; c < w; ++c) sel[c] = (int32_t) c;
            continue;
        }
        const int64_t recent = 512, older = w - recent;
        if ((int64_t) old_cells.size() != older) {   // the older cells: a set that drifts ~3% per query
            std::vector<int32_t> all((size_t) (nkv - recent));
            for (int64_t c = 0; c < nkv - recent; ++c) all[c] = (int32_t) c;
            std::shuffle(all.begin(), all.end(), rng);
            old_cells.assign(all.begin(), all.begin() + older);
        } else {
            std::uniform_int_distribution<int64_t> pick(0, older - 1), any(0, nkv - recent - 1);
            for (int r = 0; r < older / 32; ++r) {
                const int32_t c = (int32_t) any(rng);
                if (std::find(old_cells.begin(), old_cells.end(), c) == old_cells.end()) old_cells[pick(rng)] = c;
            }
        }
        std::vector<int32_t> v(old_cells);
        for (int64_t c = nkv - recent; c < nkv; ++c) v.push_back((int32_t) c);
        std::sort(v.begin(), v.end());
        std::copy(v.begin(), v.end(), sel);
    }
    // QA_SAME=1 (S23 probe): every query reads the same first-w cells - the best case of any K/V sharing between queries
    // (all loads hit the caches); QA_SAME=2: query i reads a window of w cells at i / 4 * 64 (neighbours share ~90%)
    if (const char* sm = std::getenv("QA_SAME")) {
        const int mode = std::atoi(sm);
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t w = steps[i * k::kStepCount + k::kStepWidth], nkv = ctx - nq + i + 1;
            if (w == nkv) continue;
            if (mode == 3 || mode == 4) {   // 3: w random cells per query (no overlap beyond chance); 4: a 4-query group shares
                // one random set of w - 512 cells (the union of 4 queries = 1x), the last 512 cells recent
                std::mt19937 r3((unsigned) (mode == 3 ? i : i / 4) * 2654435761u + 7);
                std::vector<int32_t> all((size_t) (nkv - 512));
                for (int64_t c = 0; c < nkv - 512; ++c) all[c] = (int32_t) c;
                std::shuffle(all.begin(), all.end(), r3);
                std::vector<int32_t> v(all.begin(), all.begin() + (w - 512));
                for (int64_t c = nkv - 512; c < nkv; ++c) v.push_back((int32_t) c);
                std::sort(v.begin(), v.end());
                std::copy(v.begin(), v.end(), ids.data() + i * cap);
                continue;
            }
            const int64_t base = mode == 1 ? 0 : std::min<int64_t>(i / 4 * 64, nkv - w);
            for (int64_t c = 0; c < w; ++c) ids[i * cap + c] = (int32_t) (base + c);
        }
    }
    // QA_DUMP=<file> QA_LAYER=n (S23 probe): the engine's own selections (STRATA_QSA_DUMP records {layer, pos0, T, cap} +
    // T*cap cells): the last record of that layer, whose T must be nq and pos0 + T ctx
    if (const char* df = std::getenv("QA_DUMP")) {
        const int want = std::getenv("QA_LAYER") ? std::atoi(std::getenv("QA_LAYER")) : 3;
        std::FILE* f = std::fopen(df, "rb");
        if (!f) { std::fprintf(stderr, "QA_DUMP: cannot open\n"); std::exit(2); }
        int32_t h[4];
        long at = -1;
        while (std::fread(h, 4, 4, f) == 4) {
            const long data = std::ftell(f);
            if (h[0] == want && h[2] == nq && h[1] + h[2] == ctx && h[3] == cap) at = data;
            std::fseek(f, (long) h[2] * h[3] * 4, SEEK_CUR);
        }
        if (at < 0) { std::fprintf(stderr, "QA_DUMP: no record for layer %d, T %lld, ctx %lld\n", want, (long long) nq, (long long) ctx); std::exit(2); }
        std::fseek(f, at, SEEK_SET);
        if (std::fread(ids.data(), 4, ids.size(), f) != ids.size()) std::exit(2);
        std::fclose(f);
        for (int grp : {2, 4, 8, 16}) {   // the union of `grp` neighbouring queries' cells against grp x the width
            double su = 0, sw = 0;
            for (int64_t i0 = 0; i0 + grp <= nq; i0 += grp * 16) {
                std::vector<int32_t> u;
                for (int g2 = 0; g2 < grp; ++g2) {
                    const int64_t w = steps[(i0 + g2) * k::kStepCount + k::kStepWidth];
                    u.insert(u.end(), ids.begin() + (i0 + g2) * cap, ids.begin() + (i0 + g2) * cap + w);
                    sw += (double) w;
                }
                std::sort(u.begin(), u.end());
                su += (double) (std::unique(u.begin(), u.end()) - u.begin());
            }
            std::printf("QA_DUMP overlap: %d-query groups read %.2fx the cells of one query (%.1f%% of %d x)\n", grp,
                        su * grp / sw, 100.0 * su / sw, grp);
        }
    }
    k::QsaAttnPools pl;
    if (fmt == 2) { pl.k_q4 = up(k4); pl.v_q4 = up(v4); }
    else if (fmt == 1) { pl.k_q = up(kq); pl.v_q = up(vq); pl.k_scale = up(ks); pl.v_scale = up(vs); }
    else { pl.k_pool = up(kh); pl.v_pool = up(vh); }
    // a q4_0 value: block d / 32 of the row, element j = d % 32 in the low nibble of byte j (j < 16), else the high
    // nibble of byte j - 16, minus 8, times the block's scale
    auto q4v = [&](const std::vector<uint8_t>& pool, int64_t row, int64_t d) {
        const uint8_t* blk = pool.data() + row * ROW4 + (d / 32) * B4;
        uint16_t sc;
        std::memcpy(&sc, blk, 2);
        const int j = (int) (d % 32);
        const int code = j < 16 ? (blk[2 + j] & 0x0F) : (blk[2 + j - 16] >> 4);
        return (double) (code - 8) * h2f(sc);
    };
    pl.page_table = up(table);
    const int32_t* d_ids = up(ids);
    const int32_t* d_steps = up(steps);
    const float* d_q = up(q);
    float *d_old = nullptr, *d_new = nullptr, *scratch = nullptr;
    const int64_t batch = 32;
    ck(cudaMalloc(&d_old, nq * NH * HD * 4), "malloc");
    ck(cudaMalloc(&d_new, nq * NH * HD * 4), "malloc");
    ck(cudaMalloc(&scratch, batch * k::qsa_decode_attn_scratch_floats(cap, s) * 4), "malloc");
    auto old_run = [&]() {
        for (int64_t t0 = 0; t0 < nq; t0 += batch)
            k::qsa_decode_attn_batch(d_q + t0 * NH * HD, pl, d_ids + t0 * cap, d_steps + t0 * k::kStepCount, cap, s,
                                     scratch, d_old + t0 * NH * HD, std::min(batch, nq - t0), nullptr);
    };
    // int8 KV: v2 here, and the opt-in INT8-MMA kernel (STRATA_PROMPT_ATTN_IMMA) checked and timed below beside it.
    // q4_0 KV: isolate STRATA_QWEN4_QSA_PA_IMMA=0 during baseline/q4v3 comparison so running the binary with
    // STRATA_QWEN4_QSA_PA_IMMA=1 does not hijack `new_run` (baseline launch<4>) into Q4-IMMA-v4 while `imma_run`
    // runs legacy q4v3 (which previously inverted both the error check and the ms speedup readout).
#ifdef STRATA_Q4_OPT
    const char* q4v4_env_init = (fmt == 2) ? std::getenv("STRATA_QWEN4_QSA_PA_IMMA") : nullptr;
    const bool q4v4_requested = (fmt == 2) && (q4v4_env_init != nullptr && q4v4_env_init[0] == '1' && q4v4_env_init[1] == '\0');
    ScopedEnvOverride q4v4_guard("STRATA_QWEN4_QSA_PA_IMMA", fmt == 2 ? "0" : q4v4_env_init);
#endif
    if (fmt == 1) k::qsa_prompt_attn_set_imma(0); else if (fmt == 2) k::qsa_prompt_attn_set_q4_imma(0);
    auto new_run = [&]() {
        if (!k::qsa_prompt_attn_batch(d_q, pl, d_ids, d_steps, cap, s, d_new, nq, nullptr)) {
            std::fprintf(stderr, "qsa_prompt_attn_batch refused the pools\n");
            std::exit(2);
        }
    };
    float* d_im = nullptr;
    ck(cudaMalloc(&d_im, nq * NH * HD * 4), "malloc");
    auto imma_run = [&]() {
        if (fmt == 2) k::qsa_prompt_attn_set_q4_imma(1); else k::qsa_prompt_attn_set_imma(1);
        const bool ok = k::qsa_prompt_attn_batch(d_q, pl, d_ids, d_steps, cap, s, d_im, nq, nullptr);
        if (fmt == 2) k::qsa_prompt_attn_set_q4_imma(0); else k::qsa_prompt_attn_set_imma(0);
        if (!ok) { std::fprintf(stderr, "qsa_prompt_attn_batch refused the pools (imma)\n"); std::exit(2); }
    };
    old_run();
    new_run();
    if (fmt == 1 || fmt == 2) imma_run();
    ck(cudaDeviceSynchronize(), "run");
    std::vector<float> o((size_t) (nq * NH * HD)), nw(o.size()), im((fmt == 1 || fmt == 2) ? o.size() : 0);
    if (fmt == 1 || fmt == 2) ck(cudaMemcpy(im.data(), d_im, im.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(o.data(), d_old, o.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(nw.data(), d_new, nw.size() * 4, cudaMemcpyDeviceToHost), "down");
    {   // a hash of the new kernel's output bits (bitwise A/B of two builds / switches)
        uint64_t hh = 1469598103934665603ull;
        for (float x : nw) { uint32_t u; std::memcpy(&u, &x, 4); hh = (hh ^ u) * 1099511628211ull; }
        std::printf("NEWHASH %016llx\n", (unsigned long long) hh);
    }
    {   // a non-finite output fails every comparison below silently (NaN > x is false): count them first
        long long bad = 0;
        for (float x : nw) bad += !std::isfinite(x);
        for (float x : im) bad += !std::isfinite(x);
        if (bad) { std::printf("FAIL ctx %lld, %lld queries: %lld non-finite outputs\n", (long long) ctx, (long long) nq, bad); return 1; }
    }
    // 1. FP64 reference on a sample of queries
    double err_old = 0, err_new = 0, err_im = 0, ref_scale = 0;
    double blk_fp64[8] = {}, blk_base[8] = {};   // fmt==2: error per 32-dim q4_0 scale block (b0..b7)
    for (int64_t i = 0; i < nq; i += std::max<int64_t>(1, nq / 16)) {
        const int64_t w = steps[i * k::kStepCount + k::kStepWidth];
        const int32_t* sel = ids.data() + i * cap;
        for (int64_t h = 0; h < NH; ++h) {
            const int64_t kvh = h / (NH / NKV);
            std::vector<double> sco((size_t) w);
            double mx = -1e300;
            for (int64_t c = 0; c < w; ++c) {
                const int64_t cell = sel[c], row = ((int64_t) table[cell / PS] * NKV + kvh) * PS + cell % PS;
                double a = 0;
                for (int64_t d = 0; d < HD; ++d) {
                    const double kv = fmt == 2 ? q4v(k4, row, d)
                                      : fmt == 1 ? (double) kq[row * HD + d] * h2f(ks[row * 4 + d / 64]) : h2f(kh[row * HD + d]);
                    a += (double) q[(i * NH + h) * HD + d] * kv;
                }
                sco[c] = a / 16.0;
                mx = std::max(mx, sco[c]);
            }
            double l = 0;
            for (auto& x : sco) { x = std::exp(x - mx); l += x; }
            for (int64_t d = 0; d < HD; ++d) {
                double a = 0;
                for (int64_t c = 0; c < w; ++c) {
                    const int64_t cell = sel[c], row = ((int64_t) table[cell / PS] * NKV + kvh) * PS + cell % PS;
                    const double vv = fmt == 2 ? q4v(v4, row, d)
                                      : fmt == 1 ? (double) vq[row * HD + d] * h2f(vs[row * 4 + d / 64]) : h2f(vh[row * HD + d]);
                    a += sco[c] * vv;
                }
                const double r = a / l;
                const size_t at = (size_t) ((i * NH + h) * HD + d);
                ref_scale = std::max(ref_scale, std::fabs(r));
                err_old = std::max(err_old, std::fabs(o[at] - r));
                err_new = std::max(err_new, std::fabs(nw[at] - r));
                if (fmt == 1 || fmt == 2) err_im = std::max(err_im, std::fabs(im[at] - r));
                if (fmt == 2) blk_fp64[d / 32] = std::max(blk_fp64[d / 32], std::fabs(im[at] - r));
            }
        }
    }
    // 2. new vs old everywhere
    double diff = 0, scale = 0;
    for (size_t i = 0; i < o.size(); ++i) {
        diff = std::max(diff, (double) std::fabs(o[i] - nw[i]));
        scale = std::max(scale, (double) std::fabs(o[i]));
    }
    // 3. speed
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float ms_old = 0, ms_new = 0;
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) old_run();
    cudaEventRecord(e1);
    ck(cudaEventSynchronize(e1), "time");
    cudaEventElapsedTime(&ms_old, e0, e1);
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) new_run();
    cudaEventRecord(e1);
    ck(cudaEventSynchronize(e1), "time");
    cudaEventElapsedTime(&ms_new, e0, e1);
    bool ok_im = true;
    if (fmt == 1 || fmt == 2) {   // the INT8/Q4_0 MMA kernel: the FP32 path's bounds, vs FP64 and vs the FP32 path
#ifdef STRATA_Q4_OPT
        // For q4_0, compare IMMA (q4v3) against exact FP32 decode `o` rather than `nw` so opt-in lower-precision
        // baseline modes (e.g. STRATA_QWEN4_PA_F16TC_FAST=1) cannot falsely fail the tighter IMMA kernel.
        const std::vector<float>& im_ref = (fmt == 2) ? o : nw;
        const char* im_ref_label = (fmt == 2) ? "FP32" : "baseline";
#else
        const std::vector<float>& im_ref = nw;
        const char* im_ref_label = "baseline";
#endif
        double d_iv = 0;
        for (size_t i = 0; i < o.size(); ++i) {
            const double e = (double) std::fabs(im[i] - im_ref[i]);
            d_iv = std::max(d_iv, e);
            if (fmt == 2) {
                const int bi = (int) ((i % (size_t) HD) / 32);
                blk_base[bi] = std::max(blk_base[bi], e);
            }
        }
        float ms_im = 0, ms_v2 = 0;
        for (int round = 0; round < 2; ++round) {   // alternating, v2 then imma, twice; the second round counts
            cudaEventRecord(e0);
            for (int r = 0; r < reps; ++r) new_run();
            cudaEventRecord(e1);
            ck(cudaEventSynchronize(e1), "time");
            cudaEventElapsedTime(&ms_v2, e0, e1);
            cudaEventRecord(e0);
            for (int r = 0; r < reps; ++r) imma_run();
            cudaEventRecord(e1);
            ck(cudaEventSynchronize(e1), "time");
            cudaEventElapsedTime(&ms_im, e0, e1);
        }
        const double bound_fp = std::max(4.0 * err_old, 1e-6 * ref_scale), bound_base = 1e-4 * scale;
        bool blocks_ok = true;
        if (fmt == 2) {
            std::printf("q4_0 per-32-dim-block max error (b0..b7, vs FP64 / vs %s):", im_ref_label);
            for (int b = 0; b < 8; ++b) {
                std::printf(" b%d %.3g/%.3g", b, blk_fp64[b], blk_base[b]);
                if (blk_fp64[b] > bound_fp || blk_base[b] > bound_base) blocks_ok = false;
            }
            std::printf("\n");
        }
        ok_im = err_im <= bound_fp && d_iv <= bound_base && blocks_ok;
        std::printf("%s %s IMMA ctx %lld, %lld queries: vs FP64 %.3g (%s %.3g, FP32 %.3g); IMMA vs %s %.3g (%.2g of scale); "
                    "baseline %.3f -> IMMA %.3f ms per chunk (%.2fx)\n", ok_im ? "PASS" : "FAIL", fmt == 2 ? "q4_0" : "int8",
                    (long long) ctx, (long long) nq, err_im, fmt == 2 ? "q4_0" : "v2", err_new, err_old,
                    im_ref_label, d_iv, d_iv / scale,
                    ms_v2 / reps, ms_im / reps, ms_v2 / ms_im);
#ifdef STRATA_Q4_OPT
        if (q4v4_requested) {
            // Measure and verify Q4-IMMA-v4 directly against exact FP32 `o` and baseline `launch<4>` (`ms_v2`).
            ScopedEnvOverride enable_v4("STRATA_QWEN4_QSA_PA_IMMA", "1");
            k::qsa_prompt_attn_set_q4_imma(0);
            auto v4_run = [&]() {
                if (!k::qsa_prompt_attn_batch(d_q, pl, d_ids, d_steps, cap, s, d_im, nq, nullptr)) {
                    std::fprintf(stderr, "qsa_prompt_attn_batch refused the pools (q4_imma_v4)\n");
                    std::exit(2);
                }
            };
            v4_run();
            ck(cudaDeviceSynchronize(), "q4_imma_v4 run");
            std::vector<float> v4_out(o.size());
            ck(cudaMemcpy(v4_out.data(), d_im, v4_out.size() * 4, cudaMemcpyDeviceToHost), "down q4_imma_v4");
            long long v4_nan = 0;
            double v4_max = 0.0, v4_e2 = 0.0, v4_r2 = 0.0;
            for (size_t i = 0; i < o.size(); ++i) {
                if (!std::isfinite(v4_out[i])) { ++v4_nan; continue; }
                const double d = std::fabs((double) v4_out[i] - (double) o[i]);
                v4_max = std::max(v4_max, d);
                v4_e2 += d * d;
                v4_r2 += (double) o[i] * (double) o[i];
            }
            const double v4_rel_rms = std::sqrt(v4_e2 / std::max(v4_r2, 1e-30));
            float ms_v4 = 0.0f;
            for (int round = 0; round < 2; ++round) {
                cudaEventRecord(e0);
                for (int r = 0; r < reps; ++r) v4_run();
                cudaEventRecord(e1);
                ck(cudaEventSynchronize(e1), "time q4_imma_v4");
                cudaEventElapsedTime(&ms_v4, e0, e1);
            }
            const bool ok_v4 = v4_nan == 0 && v4_max <= std::max(5e-5 * scale, 1e-6) && v4_rel_rms <= 5e-6;
            ok_im = ok_im && ok_v4;
            std::printf("%s q4_0 IMMA-v4 ctx %lld, %lld queries: vs FP32 max_abs=%.3g (%.2g of scale) rel_rms=%.3g nan=%lld; "
                        "baseline %.3f -> IMMA-v4 %.3f ms per chunk (%.2fx)\n",
                        ok_v4 ? "PASS" : "FAIL", (long long) ctx, (long long) nq, v4_max,
                        scale > 0.0 ? v4_max / scale : 0.0, v4_rel_rms, (long long) v4_nan,
                        ms_v2 / reps, ms_v4 / reps, ms_v4 > 0.0f ? (ms_v2 / ms_v4) : 0.0f);
        }
#endif
    }
    k::qsa_prompt_attn_set_imma(-1);
    k::qsa_prompt_attn_set_q4_imma(-1);
    cudaFree(d_im);
    bool ok_gate = true;
    if (fmt == 0) {
        std::vector<float> qf((size_t) (nq * NH * 2 * HD));
        std::normal_distribution<float> gd(0.f, 2.f);
        for (int64_t i = 0; i < nq * NH; ++i) {
            for (int64_t d = 0; d < HD; ++d) {
                qf[(size_t) (i * 2 * HD + d)] = q[(size_t) (i * HD + d)];
                float g = gd(rng);
                if (i == 0 && d == 0) g = -100.0f;
                else if (i == 0 && d == 1) g = 100.0f;
                else if (i == 0 && d == 2) g = 0.0f;
                qf[(size_t) (i * 2 * HD + HD + d)] = g;
            }
        }
        const float* d_qf = up(qf);
        const int64_t ld_pad = NH * HD + 64;
        uint16_t* d_o16 = nullptr;
        ck(cudaMalloc(&d_o16, (size_t) (nq * ld_pad) * sizeof(uint16_t)), "malloc o16");
        ck(cudaMemset(d_o16, 0x5a, (size_t) (nq * ld_pad) * sizeof(uint16_t)), "memset o16");
        const bool took = k::qsa_prompt_attn_batch_gated(d_q, pl, d_ids, d_steps, cap, s, d_qf, d_o16, ld_pad, nq, nullptr);
        if (took) {
            ck(cudaDeviceSynchronize(), "gated sync");
            std::vector<uint16_t> o16((size_t) (nq * ld_pad));
            ck(cudaMemcpy(o16.data(), d_o16, o16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "down o16");
            int max_ulp = 0;
            int64_t diff_bits = 0;
            double max_abs = 0.0;
            for (int64_t t = 0; t < nq; ++t) {
                for (int64_t h = 0; h < NH; ++h) {
                    for (int64_t d = 0; d < HD; ++d) {
                        const float a = nw[(size_t) ((t * NH + h) * HD + d)];
                        const float g = qf[(size_t) ((t * NH + h) * 2 * HD + HD + d)];
                        const float ref_f = a * (1.0f / (1.0f + std::exp(-g)));
                        const uint16_t ref_u = f2h(ref_f);
                        const uint16_t got_u = o16[(size_t) (t * ld_pad + h * HD + d)];
                        if (got_u != ref_u) {
                            ++diff_bits;
                            const float gf = h2f(got_u);
                            max_abs = std::max(max_abs, (double) std::fabs(gf - h2f(ref_u)));
                            const int si_ref = (ref_u & 0x8000u) ? -(int) (ref_u & 0x7fffu) : (int) (ref_u & 0x7fffu);
                            const int si_got = (got_u & 0x8000u) ? -(int) (got_u & 0x7fffu) : (int) (got_u & 0x7fffu);
                            max_ulp = std::max(max_ulp, std::abs(si_ref - si_got));
                        }
                    }
                }
            }
            float ms_gated = 0.0f;
            cudaEventRecord(e0);
            for (int r = 0; r < reps; ++r)
                k::qsa_prompt_attn_batch_gated(d_q, pl, d_ids, d_steps, cap, s, d_qf, d_o16, NH * HD, nq, nullptr);
            cudaEventRecord(e1);
            ck(cudaEventSynchronize(e1), "time gated");
            cudaEventElapsedTime(&ms_gated, e0, e1);
            ok_gate = max_ulp <= 1;
            std::printf("%s fp16 gated ctx %lld, %lld queries (ld=%lld): max_h16_ulp=%d diff_bits=%lld/%lld max_abs=%.3g; "
                        "gated %.3f ms (ungated %.3f ms, old %.3f ms, %.2fx vs old)\n",
                        ok_gate ? "PASS" : "FAIL", (long long) ctx, (long long) nq, (long long) ld_pad, max_ulp,
                        (long long) diff_bits, (long long) (nq * NH * HD), max_abs, ms_gated / reps, ms_new / reps,
                        ms_old / reps, ms_old / ms_gated);
        }
        cudaFree(d_o16);
        cudaFree((void*) d_qf);
    }
#if !defined(__HIP_PLATFORM_AMD__) && defined(STRATA_Q4_OPT)
    if (fmt == 2) {
        const char* pf_env = std::getenv("STRATA_PF_FUSE_GATE_ATTN");
        const bool expect_gated = pf_env != nullptr && pf_env[0] == '1' && pf_env[1] == '\0';
        std::vector<float> qf((size_t) (nq * NH * 2 * HD));
        std::normal_distribution<float> gd(0.f, 2.f);
        for (int64_t i = 0; i < nq * NH; ++i) {
            for (int64_t d = 0; d < HD; ++d) {
                qf[(size_t) (i * 2 * HD + d)] = q[(size_t) (i * HD + d)];
                float g = gd(rng);
                if (i == 0 && d == 0) g = -100.0f;
                else if (i == 0 && d == 1) g = 100.0f;
                else if (i == 0 && d == 2) g = 0.0f;
                qf[(size_t) (i * 2 * HD + HD + d)] = g;
            }
        }
        const float* d_qf = up(qf);
        const int64_t ld_pad = NH * HD + 64;
        uint16_t* d_o16 = nullptr;
        ck(cudaMalloc(&d_o16, (size_t) (nq * ld_pad) * sizeof(uint16_t)), "malloc q4 o16");
        for (int rot = 0; rot <= 1; ++rot) {
            const bool rot_out = rot != 0;
            ck(cudaMemset(d_o16, 0x5a, (size_t) (nq * ld_pad) * sizeof(uint16_t)), "memset q4 o16");
            const bool took = k::qsa_prompt_attn_batch_gated(d_q, pl, d_ids, d_steps, cap, s, d_qf, d_o16, ld_pad, nq,
                                                             nullptr, nullptr, rot_out);
            if (expect_gated && !took) {
                std::printf("FAIL q4_0 gated (rot=%d) ctx %lld, %lld queries: dispatcher returned false\n",
                            rot, (long long) ctx, (long long) nq);
                ok_gate = false;
                continue;
            }
            if (!took) continue;
            ck(cudaDeviceSynchronize(), "q4 gated sync");
            std::vector<uint16_t> o16((size_t) (nq * ld_pad));
            ck(cudaMemcpy(o16.data(), d_o16, o16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "down q4 o16");
            int max_ulp = 0;
            int64_t diff_bits = 0;
            int64_t pad_corrupt = 0;
            double max_abs = 0.0;
            std::vector<float> tmp((size_t) HD);
            for (int64_t t = 0; t < nq; ++t) {
                for (int64_t d = NH * HD; d < ld_pad; ++d) {
                    if (o16[(size_t) (t * ld_pad + d)] != 0x5a5au) ++pad_corrupt;
                }
                for (int64_t h = 0; h < NH; ++h) {
                    for (int64_t d = 0; d < HD; ++d) tmp[(size_t) d] = nw[(size_t) ((t * NH + h) * HD + d)];
                    if (rot_out) {
                        for (int64_t d = 0; d < HD; ++d) tmp[(size_t) d] *= (1.0f / 16.0f);
                        for (int b = 1; b < (int) HD; b <<= 1) {
                            for (int i = 0; i < (int) HD; i += 2 * b) {
                                for (int kk = 0; kk < b; ++kk) {
                                    const float u = tmp[(size_t) (i + kk)], v = tmp[(size_t) (i + kk + b)];
                                    tmp[(size_t) (i + kk)] = u + v;
                                    tmp[(size_t) (i + kk + b)] = u - v;
                                }
                            }
                        }
                    }
                    for (int64_t d = 0; d < HD; ++d) {
                        const float g = qf[(size_t) ((t * NH + h) * 2 * HD + HD + d)];
                        const float ref_f = tmp[(size_t) d] * (1.0f / (1.0f + std::exp(-g)));
                        const uint16_t ref_u = f2h(ref_f);
                        const uint16_t got_u = o16[(size_t) (t * ld_pad + h * HD + d)];
                        if (got_u != ref_u) {
                            ++diff_bits;
                            const float gf = h2f(got_u);
                            max_abs = std::max(max_abs, (double) std::fabs(gf - h2f(ref_u)));
                            const int si_ref = (ref_u & 0x8000u) ? -(int) (ref_u & 0x7fffu) : (int) (ref_u & 0x7fffu);
                            const int si_got = (got_u & 0x8000u) ? -(int) (got_u & 0x7fffu) : (int) (got_u & 0x7fffu);
                            max_ulp = std::max(max_ulp, std::abs(si_ref - si_got));
                        }
                    }
                }
            }
            float ms_gated = 0.0f;
            cudaEventRecord(e0);
            for (int r = 0; r < reps; ++r)
                k::qsa_prompt_attn_batch_gated(d_q, pl, d_ids, d_steps, cap, s, d_qf, d_o16, NH * HD, nq, nullptr,
                                               nullptr, rot_out);
            cudaEventRecord(e1);
            ck(cudaEventSynchronize(e1), "time q4 gated");
            cudaEventElapsedTime(&ms_gated, e0, e1);
            const bool ok_this = max_ulp <= 1 && pad_corrupt == 0;
            ok_gate = ok_gate && ok_this;
            std::printf("%s q4_0 gated(rot=%d) ctx %lld, %lld queries (ld=%lld): max_h16_ulp=%d diff_bits=%lld/%lld "
                        "pad_corrupt=%lld max_abs=%.3g; gated %.3f ms (ungated %.3f ms, old %.3f ms, %.2fx vs old)\n",
                        ok_this ? "PASS" : "FAIL", rot, (long long) ctx, (long long) nq, (long long) ld_pad, max_ulp,
                        (long long) diff_bits, (long long) (nq * NH * HD), (long long) pad_corrupt, max_abs,
                        ms_gated / reps, ms_new / reps, ms_old / reps, ms_old / ms_gated);
        }
        cudaFree(d_o16);
        cudaFree((void*) d_qf);
    }
#endif
    const bool ok1 = err_new <= std::max(4.0 * err_old, 1e-6 * ref_scale) && ok_im && ok_gate;
    const bool ok2 = diff <= 1e-4 * scale;
    uint64_t sum = 1469598103934665603ull;   // the new kernel's output bits: two builds of it compare by this
    for (float f : nw) {
        uint32_t b;
        std::memcpy(&b, &f, 4);
        sum = (sum ^ b) * 1099511628211ull;
    }
    std::printf("%s %s ctx %lld, %lld queries: vs FP64 old %.3g new %.3g (output scale %.3g); new vs old %.3g (%.2g of "
                "scale); %.3f -> %.3f ms per chunk (%.2fx); new output checksum %016llx\n",
                ok1 && ok2 ? "PASS" : "FAIL", fmt == 2 ? "q4_0" : fmt == 1 ? "int8" : "fp16", (long long) ctx, (long long) nq, err_old,
                err_new, ref_scale, diff, diff / scale, ms_old / reps, ms_new / reps, ms_old / ms_new, (unsigned long long) sum);
    cudaFree((void*) d_ids); cudaFree((void*) d_steps); cudaFree((void*) d_q); cudaFree(d_old); cudaFree(d_new);
    cudaFree(scratch);
    cudaFree((void*) pl.k_q); cudaFree((void*) pl.v_q); cudaFree((void*) pl.k_scale); cudaFree((void*) pl.v_scale);
    cudaFree((void*) pl.k_pool); cudaFree((void*) pl.v_pool); cudaFree((void*) pl.page_table);
    cudaFree((void*) pl.k_q4); cudaFree((void*) pl.v_q4);
    return ok1 && ok2 ? 0 : 1;
}

#if !defined(__HIP_PLATFORM_AMD__)
int run_fp16_edges() {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t HD = s.head_dim, NKV = s.n_head_kv, NH = s.n_head, PS = s.page_size;
    const int64_t ctx = 128, nq = 257, cap = 64;   // >= V3_MIN_Q (256) and non-multiple of V3_WARPS (4)
    const int64_t pages = (ctx + PS - 1) / PS, rows = pages * NKV * PS;
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> kh((size_t) (rows * HD)), vh((size_t) (rows * HD));
    for (auto& x : kh) x = f2h(nd(rng) * 0.25f);
    for (auto& x : vh) x = f2h(nd(rng) * 0.25f);
    std::vector<int32_t> table((size_t) pages);
    for (int64_t i = 0; i < pages; ++i) table[(size_t) i] = (int32_t) (pages - 1 - i);
    std::vector<float> q((size_t) (nq * NH * HD)), qf((size_t) (nq * NH * 2 * HD));
    for (size_t i = 0; i < q.size(); ++i) q[i] = nd(rng);
    // Query 2: all-zero q
    for (int64_t i = 0; i < NH * HD; ++i) q[(size_t) (2 * NH * HD + i)] = 0.0f;
    for (int64_t i = 0; i < nq * NH; ++i) {
        for (int64_t d = 0; d < HD; ++d) {
            qf[(size_t) (i * 2 * HD + d)] = q[(size_t) (i * HD + d)];
            qf[(size_t) (i * 2 * HD + HD + d)] = nd(rng) * 3.0f;
        }
    }
    const int widths[7] = {0, 1, 15, 16, 17, 31, 33};
    std::vector<int32_t> ids((size_t) (nq * cap), 0), steps((size_t) (nq * k::kStepCount), 0);
    for (int64_t i = 0; i < nq; ++i) {
        const int w = widths[i % 7];
        steps[(size_t) (i * k::kStepCount + k::kStepWidth)] = w;
        for (int c = 0; c < w; ++c) ids[(size_t) (i * cap + c)] = (c * 3) % (int) ctx;
    }
    k::QsaAttnPools pl;
    pl.k_pool = up(kh); pl.v_pool = up(vh); pl.page_table = up(table);
    const int32_t* d_ids = up(ids);
    const int32_t* d_steps = up(steps);
    const float* d_q = up(q);
    const float* d_qf = up(qf);
    float *d_old = nullptr, *d_new = nullptr, *scratch = nullptr;
    uint16_t* d_o16 = nullptr;
    ck(cudaMalloc(&d_old, q.size() * 4), "malloc");
    ck(cudaMalloc(&d_new, q.size() * 4), "malloc");
    ck(cudaMalloc(&d_o16, q.size() * 2), "malloc");
    ck(cudaMalloc(&scratch, nq * k::qsa_decode_attn_scratch_floats(cap, s) * 4), "malloc");
    k::qsa_decode_attn_batch(d_q, pl, d_ids, d_steps, cap, s, scratch, d_old, nq, nullptr);
    const bool ok_u = k::qsa_prompt_attn_batch(d_q, pl, d_ids, d_steps, cap, s, d_new, nq, nullptr);
    const bool ok_g = k::qsa_prompt_attn_batch_gated(d_q, pl, d_ids, d_steps, cap, s, d_qf, d_o16, NH * HD, nq, nullptr);
    ck(cudaDeviceSynchronize(), "edges sync");
    std::vector<float> o(q.size()), nw(q.size());
    std::vector<uint16_t> o16(q.size());
    ck(cudaMemcpy(o.data(), d_old, o.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(nw.data(), d_new, nw.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(o16.data(), d_o16, o16.size() * 2, cudaMemcpyDeviceToHost), "down");
    double diff = 0.0, scale = 0.0;
    int max_ulp = 0;
    bool finite_ok = true;
    for (size_t i = 0; i < o.size(); ++i) {
        if (!std::isfinite(nw[i])) finite_ok = false;
        diff = std::max(diff, (double) std::fabs(o[i] - nw[i]));
        scale = std::max(scale, (double) std::fabs(o[i]));
    }
    if (ok_g) {
        for (int64_t i = 0; i < nq * NH; ++i) {
            for (int64_t d = 0; d < HD; ++d) {
                const size_t idx = (size_t) (i * HD + d);
                const float g = qf[(size_t) (i * 2 * HD + HD + d)];
                const uint16_t ref_u = f2h(nw[idx] * (1.0f / (1.0f + std::exp(-g))));
                const uint16_t got_u = o16[idx];
                const int si_ref = (ref_u & 0x8000u) ? -(int) (ref_u & 0x7fffu) : (int) (ref_u & 0x7fffu);
                const int si_got = (got_u & 0x8000u) ? -(int) (got_u & 0x7fffu) : (int) (got_u & 0x7fffu);
                max_ulp = std::max(max_ulp, std::abs(si_ref - si_got));
            }
        }
    }
    const bool pass = ok_u && finite_ok && diff <= std::max(1e-4 * scale, 1e-6) && (!ok_g || max_ulp <= 1);
    std::printf("%s fp16 edges (w=0,1,15,16,17,31,33; q=0; nq=257): diff=%.3g scale=%.3g gated=%d max_ulp=%d\n",
                pass ? "PASS" : "FAIL", diff, scale, (int) ok_g, max_ulp);
    cudaFree((void*) d_ids); cudaFree((void*) d_steps); cudaFree((void*) d_q); cudaFree((void*) d_qf);
    cudaFree(d_old); cudaFree(d_new); cudaFree(d_o16); cudaFree(scratch);
    cudaFree((void*) pl.k_pool); cudaFree((void*) pl.v_pool); cudaFree((void*) pl.page_table);
    return pass ? 0 : 1;
}
#ifdef STRATA_Q4_OPT
int run_q4_edges() {
    // Isolate Q4-IMMA-v4 here so q4_0 edges verifies the baseline / FP16-TC path at 1e-4;
    // run_q4_imma_v4_parity() immediately after verifies Q4-IMMA-v4 edges, holes, gated, and graph capture.
    ScopedEnvOverride q4v4_guard("STRATA_QWEN4_QSA_PA_IMMA", "0");
    int dev = 0, major = 0;
    ck(cudaGetDevice(&dev), "device");
    ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "cc");
    if (strata::cc_major_of(major) < 8) return 0;
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t HD = s.head_dim, NKV = s.n_head_kv, NH = s.n_head, PS = s.page_size;
    const int64_t ctx = 128, nq = 257, cap = 64;   // non-multiple of V3_WARPS (4), covers w=0,1,15,16,17,31,33 and q=0
    const int64_t pages = (ctx + PS - 1) / PS, rows = pages * NKV * PS;
    const int64_t row_bytes = (HD / k::QK4_0) * (int64_t) sizeof(k::block_q4_0);
    std::mt19937 rng(4243);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> q4b(0, 255);
    std::vector<uint8_t> k4((size_t) (rows * row_bytes)), v4((size_t) (rows * row_bytes));
    auto fill_q4 = [&](std::vector<uint8_t>& buf) {
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t b = 0; b < HD / k::QK4_0; ++b) {
                uint8_t* blk = buf.data() + (size_t) (r * row_bytes + b * (int64_t) sizeof(k::block_q4_0));
                const uint16_t d = f2h(nd(rng) * 0.05f);
                std::memcpy(blk, &d, 2);
                for (int j = 0; j < 16; ++j) blk[2 + j] = (uint8_t) q4b(rng);
            }
        }
    };
    fill_q4(k4);
    fill_q4(v4);
    std::vector<int32_t> table((size_t) pages);
    for (int64_t i = 0; i < pages; ++i) table[(size_t) i] = (int32_t) (pages - 1 - i);
    std::vector<float> q((size_t) (nq * NH * HD)), qf((size_t) (nq * NH * 2 * HD));
    for (size_t i = 0; i < q.size(); ++i) q[i] = nd(rng);
    for (int64_t i = 0; i < NH * HD; ++i) q[(size_t) (2 * NH * HD + i)] = 0.0f;   // all-zero query
    for (int64_t i = 0; i < nq * NH; ++i) {
        for (int64_t d = 0; d < HD; ++d) {
            qf[(size_t) (i * 2 * HD + d)] = q[(size_t) (i * HD + d)];
            qf[(size_t) (i * 2 * HD + HD + d)] = nd(rng) * 3.0f;
        }
    }
    const int widths[7] = {0, 1, 15, 16, 17, 31, 33};
    std::vector<int32_t> ids((size_t) (nq * cap), 0), steps((size_t) (nq * k::kStepCount), 0);
    for (int64_t i = 0; i < nq; ++i) {
        const int w = widths[i % 7];
        steps[(size_t) (i * k::kStepCount + k::kStepWidth)] = w;
        for (int c = 0; c < w; ++c) ids[(size_t) (i * cap + c)] = (c * 3) % (int) ctx;
    }
    k::QsaAttnPools pl;
    pl.k_q4 = up(k4); pl.v_q4 = up(v4); pl.page_table = up(table);
    const int32_t* d_ids = up(ids);
    const int32_t* d_steps = up(steps);
    const float* d_q = up(q);
    const float* d_qf = up(qf);
    float *d_old = nullptr, *d_new = nullptr, *scratch = nullptr;
    uint16_t *d_o16_0 = nullptr, *d_o16_1 = nullptr;
    const int64_t ld_pad = NH * HD + 64;
    ck(cudaMalloc(&d_old, q.size() * 4), "malloc");
    ck(cudaMalloc(&d_new, q.size() * 4), "malloc");
    ck(cudaMalloc(&d_o16_0, (size_t) (nq * ld_pad) * 2), "malloc");
    ck(cudaMalloc(&d_o16_1, (size_t) (nq * ld_pad) * 2), "malloc");
    ck(cudaMemset(d_o16_0, 0x5a, (size_t) (nq * ld_pad) * 2), "memset");
    ck(cudaMemset(d_o16_1, 0x5a, (size_t) (nq * ld_pad) * 2), "memset");
    ck(cudaMalloc(&scratch, nq * k::qsa_decode_attn_scratch_floats(cap, s) * 4), "malloc");
    k::qsa_decode_attn_batch(d_q, pl, d_ids, d_steps, cap, s, scratch, d_old, nq, nullptr);
    const bool ok_u = k::qsa_prompt_attn_batch(d_q, pl, d_ids, d_steps, cap, s, d_new, nq, nullptr);
    const bool ok_g0 = k::qsa_prompt_attn_batch_gated(d_q, pl, d_ids, d_steps, cap, s, d_qf, d_o16_0, ld_pad, nq, nullptr, nullptr, false);
    const bool ok_g1 = k::qsa_prompt_attn_batch_gated(d_q, pl, d_ids, d_steps, cap, s, d_qf, d_o16_1, ld_pad, nq, nullptr, nullptr, true);
    ck(cudaDeviceSynchronize(), "q4 edges sync");
    std::vector<float> o(q.size()), nw(q.size());
    std::vector<uint16_t> o16_0((size_t) (nq * ld_pad)), o16_1((size_t) (nq * ld_pad));
    ck(cudaMemcpy(o.data(), d_old, o.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(nw.data(), d_new, nw.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(o16_0.data(), d_o16_0, o16_0.size() * 2, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(o16_1.data(), d_o16_1, o16_1.size() * 2, cudaMemcpyDeviceToHost), "down");
    double diff = 0.0, scale = 0.0;
    bool finite_ok = true;
    for (size_t i = 0; i < o.size(); ++i) {
        if (!std::isfinite(nw[i])) finite_ok = false;
        diff = std::max(diff, (double) std::fabs(o[i] - nw[i]));
        scale = std::max(scale, (double) std::fabs(o[i]));
    }
    auto check_g = [&](const std::vector<uint16_t>& o16, bool rot_out, int& max_ulp, int64_t& pad_bad) {
        max_ulp = 0;
        pad_bad = 0;
        std::vector<float> tmp((size_t) HD);
        for (int64_t t = 0; t < nq; ++t) {
            for (int64_t d = NH * HD; d < ld_pad; ++d) {
                if (o16[(size_t) (t * ld_pad + d)] != 0x5a5au) ++pad_bad;
            }
            for (int64_t h = 0; h < NH; ++h) {
                for (int64_t d = 0; d < HD; ++d) tmp[(size_t) d] = nw[(size_t) ((t * NH + h) * HD + d)];
                if (rot_out) {
                    for (int64_t d = 0; d < HD; ++d) tmp[(size_t) d] *= (1.0f / 16.0f);
                    for (int b = 1; b < (int) HD; b <<= 1) {
                        for (int i = 0; i < (int) HD; i += 2 * b) {
                            for (int kk = 0; kk < b; ++kk) {
                                const float u = tmp[(size_t) (i + kk)], v = tmp[(size_t) (i + kk + b)];
                                tmp[(size_t) (i + kk)] = u + v;
                                tmp[(size_t) (i + kk + b)] = u - v;
                            }
                        }
                    }
                }
                for (int64_t d = 0; d < HD; ++d) {
                    const float g = qf[(size_t) ((t * NH + h) * 2 * HD + HD + d)];
                    const uint16_t ref_u = f2h(tmp[(size_t) d] * (1.0f / (1.0f + std::exp(-g))));
                    const uint16_t got_u = o16[(size_t) (t * ld_pad + h * HD + d)];
                    const int si_ref = (ref_u & 0x8000u) ? -(int) (ref_u & 0x7fffu) : (int) (ref_u & 0x7fffu);
                    const int si_got = (got_u & 0x8000u) ? -(int) (got_u & 0x7fffu) : (int) (got_u & 0x7fffu);
                    max_ulp = std::max(max_ulp, std::abs(si_ref - si_got));
                }
            }
        }
    };
    int max_ulp0 = 0, max_ulp1 = 0;
    int64_t pad_bad0 = 0, pad_bad1 = 0;
    if (ok_g0) check_g(o16_0, false, max_ulp0, pad_bad0);
    if (ok_g1) check_g(o16_1, true, max_ulp1, pad_bad1);
    const char* pf_env = std::getenv("STRATA_PF_FUSE_GATE_ATTN");
    const bool expect_gated = pf_env != nullptr && pf_env[0] == '1' && pf_env[1] == '\0';
    const bool gate_ok = (!expect_gated || (ok_g0 && ok_g1)) && (!ok_g0 || (max_ulp0 <= 1 && pad_bad0 == 0)) &&
                         (!ok_g1 || (max_ulp1 <= 1 && pad_bad1 == 0));
    const bool pass = ok_u && finite_ok && diff <= std::max(1e-4 * scale, 1e-6) && gate_ok;
    std::printf("%s q4_0 edges (w=0,1,15,16,17,31,33; q=0; nq=257; ld=%lld): diff=%.3g scale=%.3g "
                "g0=%d(ulp=%d,pad=%lld) g1=%d(ulp=%d,pad=%lld)\n",
                pass ? "PASS" : "FAIL", (long long) ld_pad, diff, scale, (int) ok_g0, max_ulp0, (long long) pad_bad0,
                (int) ok_g1, max_ulp1, (long long) pad_bad1);
    cudaFree((void*) d_ids); cudaFree((void*) d_steps); cudaFree((void*) d_q); cudaFree((void*) d_qf);
    cudaFree(d_old); cudaFree(d_new); cudaFree(d_o16_0); cudaFree(d_o16_1); cudaFree(scratch);
    cudaFree((void*) pl.k_q4); cudaFree((void*) pl.v_q4); cudaFree((void*) pl.page_table);
    return pass ? 0 : 1;
}

int run_q4_imma_v4_parity() {
    int dev = 0, major = 0;
    ck(cudaGetDevice(&dev), "device");
    ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "cc");
    if (strata::cc_major_of(major) < 8) return 0;
    const char* q4_opt_env = std::getenv("STRATA_Q4_OPT");
    if (q4_opt_env != nullptr && q4_opt_env[0] == '0') return 0;

    auto set_env = [](const char* k, const char* v) {
#if defined(_WIN32)
        _putenv_s(k, v ? v : "");
#else
        if (v) setenv(k, v, 1);
        else unsetenv(k);
#endif
    };
    const char* prev_imma_ptr = std::getenv("STRATA_QWEN4_QSA_PA_IMMA");
    const bool had_prev = prev_imma_ptr != nullptr;
    char prev_imma[64] = {};
    if (had_prev) std::strncpy(prev_imma, prev_imma_ptr, sizeof(prev_imma) - 1);

    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t HD = s.head_dim, NKV = s.n_head_kv, NH = s.n_head, PS = s.page_size;
    const int64_t row_bytes = (HD / k::QK4_0) * (int64_t) sizeof(k::block_q4_0);

    struct V4Case {
        const char* name;
        int64_t ctx;
        int64_t nq;
        float sc_min;
        float sc_max;
        float hole_prob;
        bool test_edges;
        bool test_graph;
    };
    const V4Case cases[] = {
        {"odd_edges_holes",   256,   257, 0.01f,  1.0f,  0.15f, true,  false},
        {"small_scales_1e-4", 513,    33, 1e-5f,  1e-3f, 0.0f,  false, false},
        {"ctx_4k_causal",    4096,    65, 0.01f,  1.0f,  0.0f,  false, true},
        {"ctx_16k_holes",   16384,    33, 0.01f,  1.0f,  0.10f, false, false},
        {"ctx_64k_causal",  65536,    17, 0.01f,  1.0f,  0.05f, false, false},
    };

    int fails = 0;
    // Always exercise live Qwen4 GATE=true, ROT_OUT=false (g0) and GATE=true, ROT_OUT=true (g1) epilogues!
    ScopedEnvOverride force_fuse_gate("STRATA_PF_FUSE_GATE_ATTN", "1");
    const bool expect_gated = true;

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const V4Case& vc = cases[ci];
        const int64_t ctx = vc.ctx, nq = vc.nq;
        const int64_t pages = (ctx + PS - 1) / PS, rows = pages * NKV * PS;
        const int64_t cap = vc.test_edges ? 96 : k::qsa_selection_width(ctx, s);
        std::mt19937 rng(20261221u + (unsigned) ci * 997u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::uniform_int_distribution<int> q4b(0, 255);
        std::uniform_real_distribution<float> lg(std::log(vc.sc_min), std::log(vc.sc_max));
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);

        std::vector<uint8_t> k4((size_t) (rows * row_bytes)), v4((size_t) (rows * row_bytes));
        for (auto* pool : {&k4, &v4}) {
            for (int64_t b = 0; b < rows * (HD / k::QK4_0); ++b) {
                const float sc = std::exp(lg(rng)) * ((q4b(rng) & 1) ? -1.0f : 1.0f);
                const uint16_t d = f2h(sc);
                uint8_t* blk = pool->data() + (size_t) (b * (int64_t) sizeof(k::block_q4_0));
                std::memcpy(blk, &d, 2);
                for (int j = 0; j < 16; ++j) blk[2 + j] = (uint8_t) q4b(rng);
            }
        }

        std::vector<int32_t> table((size_t) pages);
        for (int64_t i = 0; i < pages; ++i) table[(size_t) i] = (int32_t) i;
        std::shuffle(table.begin(), table.end(), rng);
        int32_t hole_page = -1;
        if (vc.hole_prob > 0.0f) {
            for (int64_t i = 0; i < pages; ++i) {
                if (u01(rng) < vc.hole_prob) {
                    table[(size_t) i] = -1;
                    if (hole_page < 0) hole_page = (int32_t) i;
                }
            }
            if (hole_page < 0 && pages > 1) { table[0] = -1; hole_page = 0; }
        }

        std::vector<float> q((size_t) (nq * NH * HD)), qf((size_t) (nq * NH * 2 * HD));
        for (size_t i = 0; i < q.size(); ++i) q[i] = nd(rng) * 2.0f;
        if (vc.test_edges && nq > 3) {
            for (int64_t i = 0; i < NH * HD; ++i) q[(size_t) (2 * NH * HD + i)] = 0.0f;  // all-zero query
        }
        for (int64_t i = 0; i < nq * NH; ++i) {
            for (int64_t d = 0; d < HD; ++d) {
                qf[(size_t) (i * 2 * HD + d)] = q[(size_t) (i * HD + d)];
                qf[(size_t) (i * 2 * HD + HD + d)] = nd(rng) * 3.0f;
            }
        }

        std::vector<int32_t> ids((size_t) (nq * cap), 0), steps((size_t) (nq * k::kStepCount), 0);
        const int edge_widths[10] = {0, 1, 15, 16, 17, 31, 32, 33, 63, 65};
        for (int64_t i = 0; i < nq; ++i) {
            int32_t* sel = ids.data() + i * cap;
            if (vc.test_edges) {
                const int w = edge_widths[i % 10];
                steps[(size_t) (i * k::kStepCount + k::kStepWidth)] = w;
                if (i == 5 && hole_page >= 0) {
                    // All-hole query: every selected cell lands on an unmapped page_table entry (-1)
                    const int hw = 35;
                    steps[(size_t) (i * k::kStepCount + k::kStepWidth)] = hw;
                    for (int c = 0; c < hw; ++c) sel[c] = (int32_t) (hole_page * PS + (c % PS));
                } else {
                    for (int c = 0; c < w; ++c) sel[c] = (c * 3) % (int) ctx;
                }
            } else {
                const int64_t pos = ctx - nq + i, nkv = pos + 1;
                const int64_t w = k::qsa_selection_width(nkv, s);
                steps[(size_t) (i * k::kStepCount + k::kStepWidth)] = (int32_t) w;
                if (w == nkv) {
                    for (int64_t c = 0; c < w; ++c) sel[c] = (int32_t) c;
                } else {
                    const int64_t recent = 512, older = w - recent;
                    std::vector<int32_t> v;
                    v.reserve((size_t) w);
                    const int64_t stride_o = std::max<int64_t>(1, (nkv - recent) / older);
                    for (int64_t c = 0; c < older; ++c) {
                        const int64_t cell = std::min<int64_t>(nkv - recent - 1, c * stride_o + (i % stride_o));
                        v.push_back((int32_t) cell);
                    }
                    for (int64_t c = nkv - recent; c < nkv; ++c) v.push_back((int32_t) c);
                    std::sort(v.begin(), v.end());
                    std::copy(v.begin(), v.end(), sel);
                }
            }
        }

        k::QsaAttnPools pl;
        pl.k_q4 = up(k4); pl.v_q4 = up(v4); pl.page_table = up(table);
        const int32_t* d_ids = up(ids);
        const int32_t* d_steps = up(steps);
        const float* d_q = up(q);
        const float* d_qf = up(qf);
        const int64_t ld_pad = NH * HD + 64;
        float *d_ref = nullptr, *d_v4 = nullptr, *scratch = nullptr;
        uint16_t *d_o16_0 = nullptr, *d_o16_1 = nullptr;
        const int64_t ref_batch = std::min<int64_t>(nq, 32);
        ck(cudaMalloc(&d_ref, q.size() * 4), "malloc ref");
        ck(cudaMalloc(&d_v4, q.size() * 4), "malloc v4");
        ck(cudaMalloc(&d_o16_0, (size_t) (nq * ld_pad) * 2), "malloc o16_0");
        ck(cudaMalloc(&d_o16_1, (size_t) (nq * ld_pad) * 2), "malloc o16_1");
        ck(cudaMemset(d_o16_0, 0x5a, (size_t) (nq * ld_pad) * 2), "memset o16_0");
        ck(cudaMemset(d_o16_1, 0x5a, (size_t) (nq * ld_pad) * 2), "memset o16_1");
        ck(cudaMalloc(&scratch, (size_t) ref_batch * k::qsa_decode_attn_scratch_floats(cap, s) * 4), "malloc scratch");

        for (int64_t t0 = 0; t0 < nq; t0 += ref_batch) {
            k::qsa_decode_attn_batch(d_q + t0 * NH * HD, pl, d_ids + t0 * cap, d_steps + t0 * k::kStepCount, cap, s,
                                     scratch, d_ref + t0 * NH * HD, std::min(ref_batch, nq - t0), nullptr);
        }

        k::qsa_prompt_attn_set_q4_imma(-1);
        set_env("STRATA_QWEN4_QSA_PA_IMMA", "1");
        const bool ok_u = k::qsa_prompt_attn_batch(d_q, pl, d_ids, d_steps, cap, s, d_v4, nq, nullptr);
        const bool ok_g0 = k::qsa_prompt_attn_batch_gated(d_q, pl, d_ids, d_steps, cap, s, d_qf, d_o16_0, ld_pad, nq,
                                                          nullptr, nullptr, false);
        const bool ok_g1 = k::qsa_prompt_attn_batch_gated(d_q, pl, d_ids, d_steps, cap, s, d_qf, d_o16_1, ld_pad, nq,
                                                          nullptr, nullptr, true);
        ck(cudaDeviceSynchronize(), "q4 imma v4 sync");

        std::vector<float> h_ref(q.size()), h_v4(q.size());
        std::vector<uint16_t> o16_0((size_t) (nq * ld_pad)), o16_1((size_t) (nq * ld_pad));
        ck(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * 4, cudaMemcpyDeviceToHost), "down ref");
        ck(cudaMemcpy(h_v4.data(), d_v4, h_v4.size() * 4, cudaMemcpyDeviceToHost), "down v4");
        ck(cudaMemcpy(o16_0.data(), d_o16_0, o16_0.size() * 2, cudaMemcpyDeviceToHost), "down o16_0");
        ck(cudaMemcpy(o16_1.data(), d_o16_1, o16_1.size() * 2, cudaMemcpyDeviceToHost), "down o16_1");

        double max_abs = 0.0, scale = 0.0, sse = 0.0, ssr = 0.0;
        int64_t bad_nan = 0;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            if (!std::isfinite(h_v4[i])) ++bad_nan;
            const double e = std::fabs((double) h_v4[i] - (double) h_ref[i]);
            max_abs = std::max(max_abs, e);
            scale = std::max(scale, (double) std::fabs(h_ref[i]));
            sse += e * e;
            ssr += (double) h_ref[i] * (double) h_ref[i];
        }
        const double rel_rms = ssr > 0.0 ? std::sqrt(sse / ssr) : 0.0;

        auto check_g = [&](const std::vector<uint16_t>& o16, bool rot_out, int& max_ulp, double& g_rel_rms, double& g_max_abs, int64_t& pad_bad) {
            max_ulp = 0;
            g_rel_rms = 0.0;
            g_max_abs = 0.0;
            pad_bad = 0;
            double g_sse = 0.0, g_ssr = 0.0;
            std::vector<float> tmp_ref((size_t) HD), tmp_v4((size_t) HD);
            auto fwht_inplace = [&](std::vector<float>& v) {
                for (int64_t d = 0; d < HD; ++d) v[(size_t) d] *= (1.0f / 16.0f);
                for (int b = 1; b < (int) HD; b <<= 1) {
                    for (int i = 0; i < (int) HD; i += 2 * b) {
                        for (int kk = 0; kk < b; ++kk) {
                            const float u = v[(size_t) (i + kk)], w = v[(size_t) (i + kk + b)];
                            v[(size_t) (i + kk)] = u + w;
                            v[(size_t) (i + kk + b)] = u - w;
                        }
                    }
                }
            };
            for (int64_t t = 0; t < nq; ++t) {
                for (int64_t d = NH * HD; d < ld_pad; ++d) {
                    if (o16[(size_t) (t * ld_pad + d)] != 0x5a5au) ++pad_bad;
                }
                for (int64_t h = 0; h < NH; ++h) {
                    // Verify BOTH: (a) fused epilogue/fwht256 matches ungated h_v4 to <= 1 FP16 ULP, and
                    // (b) end-to-end gated/rotated FP16 output matches exact FP32 h_ref tightly (rel_rms <= 1e-4).
                    for (int64_t d = 0; d < HD; ++d) {
                        tmp_ref[(size_t) d] = h_ref[(size_t) ((t * NH + h) * HD + d)];
                        tmp_v4[(size_t) d] = h_v4[(size_t) ((t * NH + h) * HD + d)];
                    }
                    if (rot_out) {
                        fwht_inplace(tmp_ref);
                        fwht_inplace(tmp_v4);
                    }
                    for (int64_t d = 0; d < HD; ++d) {
                        const float g = qf[(size_t) ((t * NH + h) * 2 * HD + HD + d)];
                        const float sig = 1.0f / (1.0f + std::exp(-g));
                        const uint16_t ref_u = f2h(tmp_ref[(size_t) d] * sig);
                        const uint16_t v4_u = f2h(tmp_v4[(size_t) d] * sig);
                        const uint16_t got_u = o16[(size_t) (t * ld_pad + h * HD + d)];
                        const double rf = (double) h2f(ref_u);
                        const double gf = (double) h2f(got_u);
                        const double df = gf - rf;
                        g_sse += df * df;
                        g_ssr += rf * rf;
                        g_max_abs = std::max(g_max_abs, std::fabs(df));
                        const int si_v4 = (v4_u & 0x8000u) ? -(int) (v4_u & 0x7fffu) : (int) (v4_u & 0x7fffu);
                        const int si_got = (got_u & 0x8000u) ? -(int) (got_u & 0x7fffu) : (int) (got_u & 0x7fffu);
                        max_ulp = std::max(max_ulp, std::abs(si_v4 - si_got));
                    }
                }
            }
            g_rel_rms = g_ssr > 0.0 ? std::sqrt(g_sse / g_ssr) : 0.0;
        };
        int ulp0 = 0, ulp1 = 0;
        double g_rms0 = 0.0, g_rms1 = 0.0, g_max0 = 0.0, g_max1 = 0.0;
        int64_t pad0 = 0, pad1 = 0;
        if (ok_g0) check_g(o16_0, false, ulp0, g_rms0, g_max0, pad0);
        if (ok_g1) check_g(o16_1, true, ulp1, g_rms1, g_max1, pad1);

        bool graph_ok = true;
        if (vc.test_graph) {
            cudaStream_t gst = nullptr;
            ck(cudaStreamCreateWithFlags(&gst, cudaStreamNonBlocking), "graph stream");
            float* d_gr = nullptr;
            uint16_t* d_gr_g1 = nullptr;
            ck(cudaMalloc(&d_gr, q.size() * 4), "malloc gr");
            ck(cudaMalloc(&d_gr_g1, (size_t) (nq * ld_pad) * 2), "malloc gr_g1");
            ck(cudaMemsetAsync(d_gr, 0, q.size() * 4, gst), "memset gr");
            ck(cudaMemsetAsync(d_gr_g1, 0x5a, (size_t) (nq * ld_pad) * 2, gst), "memset gr_g1");
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t gexec = nullptr;
            ck(cudaStreamBeginCapture(gst, cudaStreamCaptureModeThreadLocal), "begin capture");
            const bool g_launch = k::qsa_prompt_attn_batch(d_q, pl, d_ids, d_steps, cap, s, d_gr, nq, gst);
            const bool g_launch_rot = k::qsa_prompt_attn_batch_gated(d_q, pl, d_ids, d_steps, cap, s, d_qf, d_gr_g1,
                                                                     ld_pad, nq, gst, nullptr, true);
            ck(cudaStreamEndCapture(gst, &gr), "end capture");
            if (!g_launch || !g_launch_rot) {
                graph_ok = false;
            } else {
                ck(cudaGraphInstantiate(&gexec, gr, 0), "instantiate");
                ck(cudaGraphDestroy(gr), "destroy graph");
                ck(cudaGraphLaunch(gexec, gst), "launch graph");
                ck(cudaStreamSynchronize(gst), "sync graph");
                std::vector<float> h_gr(q.size());
                std::vector<uint16_t> h_gr_g1((size_t) (nq * ld_pad));
                ck(cudaMemcpy(h_gr.data(), d_gr, h_gr.size() * 4, cudaMemcpyDeviceToHost), "down gr");
                ck(cudaMemcpy(h_gr_g1.data(), d_gr_g1, h_gr_g1.size() * 2, cudaMemcpyDeviceToHost), "down gr_g1");
                if (std::memcmp(h_gr.data(), h_v4.data(), h_v4.size() * 4) != 0) graph_ok = false;
                if (std::memcmp(h_gr_g1.data(), o16_1.data(), o16_1.size() * 2) != 0) graph_ok = false;
                ck(cudaGraphExecDestroy(gexec), "destroy exec");
            }
            cudaFree(d_gr_g1);
            cudaFree(d_gr);
            cudaStreamDestroy(gst);
        }

        const double g_max_lim = std::max(1e-3 * scale, 1e-5);
        const bool gate_ok = (!expect_gated || (ok_g0 && ok_g1)) &&
                             (!ok_g0 || (ulp0 <= 1 && g_rms0 <= 1e-4 && g_max0 <= g_max_lim && pad0 == 0)) &&
                             (!ok_g1 || (ulp1 <= 1 && g_rms1 <= 1e-4 && g_max1 <= g_max_lim && pad1 == 0));
        const bool pass = ok_u && bad_nan == 0 && max_abs <= std::max(5e-5 * scale, 1e-6) && rel_rms <= 5e-6 &&
                          gate_ok && graph_ok;
        std::printf("%s q4_imma_v4 %-18s (ctx=%5lld nq=%3lld holes=%.2f): max_abs=%.3g rel_max=%.3g rel_rms=%.3g "
                    "nan=%lld g0=%d(ulp=%d,rms=%.2g,pad=%lld) g1=%d(ulp=%d,rms=%.2g,pad=%lld) graph=%d\n",
                    pass ? "PASS" : "FAIL", vc.name, (long long) ctx, (long long) nq, (double) vc.hole_prob,
                    max_abs, scale > 0.0 ? max_abs / scale : 0.0, rel_rms, (long long) bad_nan,
                    (int) ok_g0, ulp0, g_rms0, (long long) pad0, (int) ok_g1, ulp1, g_rms1, (long long) pad1, (int) graph_ok);
        if (!pass) ++fails;

        cudaFree((void*) d_ids); cudaFree((void*) d_steps); cudaFree((void*) d_q); cudaFree((void*) d_qf);
        cudaFree(d_ref); cudaFree(d_v4); cudaFree(d_o16_0); cudaFree(d_o16_1); cudaFree(scratch);
        cudaFree((void*) pl.k_q4); cudaFree((void*) pl.v_q4); cudaFree((void*) pl.page_table);
    }

    set_env("STRATA_QWEN4_QSA_PA_IMMA", had_prev ? prev_imma : nullptr);
    return fails;
}
#endif
#endif

}  // namespace

int main(int argc, char** argv) {
#if defined(__HIP_PLATFORM_AMD__)
    // S6: on AMD the kernel under test is the RDNA4 matrix-core one (opt-in in the engine); other cards skip
    {
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess) return 2;
        if (std::strncmp(prop.gcnArchName, "gfx12", 5) != 0 && std::strncmp(prop.gcnArchName, "gfx11", 5) != 0) {
            std::printf("SKIP: %s is not gfx11 / gfx12 (the matrix-core prompt attention)\n", prop.gcnArchName);
            return 77;
        }
#if defined(_WIN32)
        _putenv_s("STRATA_HIP_WMMA", "1");
#else
        setenv("STRATA_HIP_WMMA", "1", 1);
#endif
    }
#else
    {
        int dev = 0, major = 0;
        ck(cudaGetDevice(&dev), "device");
        ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "cc");
        const int eff_major = strata::cc_major_of(major);
        if (eff_major < 7) {
            std::printf("SKIP: qsa_prompt_attn requires sm_70+ Tensor Cores (this device: sm_%d)\n", eff_major);
            return 77;
        }
    }
#endif
    const int64_t ctx = argc > 1 ? std::atoll(argv[1]) : 32768;
    const int64_t nq = argc > 2 ? std::atoll(argv[2]) : 2048;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 5;
    int fails = 0;
    fails += run(1, ctx, nq, reps);
#if !defined(__HIP_PLATFORM_AMD__)
    fails += run(0, ctx, nq, reps);   // FP16 KV: the RDNA4 kernel takes int8 KV only
    fails += run(0, 1500, std::min<int64_t>(nq, 1500), reps);
    fails += run_fp16_edges();
    fails += run(2, ctx, nq, reps);   // Q4_0 KV (mode 4)
    fails += run(2, 1500, std::min<int64_t>(nq, 1500), reps);
    fails += run(2, 2100, std::min<int64_t>(nq, 256), reps);   // identity-to-sparse edge, w % 32 == 20
    fails += run(2, 65, std::min<int64_t>(nq, 17), 1);         // nq = 17; w % 32 in {17..31, 0, 1}
    fails += run(2, 33, 1, 1);                                 // n_q = 1; one full chunk + one-cell tail
#ifdef STRATA_Q4_OPT
    fails += run_q4_edges();
    fails += run_q4_imma_v4_parity();
#endif
#endif
    fails += run(1, 1500, std::min<int64_t>(nq, 1500), reps);   // short context: the selection is every cell
    fails += run(1, 2100, std::min<int64_t>(nq, 256), reps);    // the identity-to-sparse edge
    std::printf("FAILURES: %d\n", fails);
    return fails;
}
