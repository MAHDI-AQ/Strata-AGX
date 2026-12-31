// src/agx/cuda/agx_qsa_dec_gate_epilogue_test.cu - REAL-UPSTREAM GPU-vs-GPU memcmp == 0 Parity,
// CUDA-Graph Capture, #442 Racecheck Fix, qsa_select.cu:8192 Zero-Shadow Two-Pass Guard,
// and Cold-L2 Microbenchmark for Fused QSA Decode Epilogue (`STRATA_DEC_QSA_GATE_EPILOGUE=1`).

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/qsa_flashdec_worksteal.hpp"
#include "strata/agx/qsa_indexer_tc.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::agx::cuda;
using namespace strata::kernels;

constexpr int kNH   = static_cast<int>(strata::core::kCompiledGeometry.n_head);      // 16
constexpr int kNKV  = static_cast<int>(strata::core::kCompiledGeometry.n_head_kv);   // 2
constexpr int kHD   = static_cast<int>(strata::core::kCompiledGeometry.head_dim);    // 256
constexpr int kChunk = 64;
constexpr size_t kQ81BlkBytes = 36u;
constexpr size_t kCanaryBytes = 4096u;  // 4 KiB dual canaries before & after EVERY buffer.

#define CK(expr)                                                                                       \
    do {                                                                                               \
        cudaError_t _e = (expr);                                                                       \
        if (_e != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "FAIL CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

template <typename T>
struct GuardedBuf4K {
    uint8_t* raw = nullptr;
    T*       ptr = nullptr;
    size_t   count = 0;
    size_t   payload_bytes = 0;

    static std::vector<uint8_t> make_pat() {
        std::vector<uint8_t> p(kCanaryBytes);
        for (size_t i = 0; i < kCanaryBytes; ++i) p[i] = static_cast<uint8_t>((i * 37u + 0xA5u) & 0xFFu);
        return p;
    }

    void alloc(size_t n) {
        free_buf();
        count = n;
        payload_bytes = n * sizeof(T);
        const size_t total = kCanaryBytes + payload_bytes + kCanaryBytes;
        CK(cudaMalloc(&raw, total));
        ptr = reinterpret_cast<T*>(raw + kCanaryBytes);
        const auto pat = make_pat();
        CK(cudaMemcpy(raw, pat.data(), kCanaryBytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(raw + kCanaryBytes + payload_bytes, pat.data(), kCanaryBytes, cudaMemcpyHostToDevice));
    }

    bool check_canaries(const char* tag) const {
        const auto pat = make_pat();
        std::vector<uint8_t> lo(kCanaryBytes), hi(kCanaryBytes);
        CK(cudaMemcpy(lo.data(), raw, kCanaryBytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hi.data(), raw + kCanaryBytes + payload_bytes, kCanaryBytes, cudaMemcpyDeviceToHost));
        if (lo != pat || hi != pat) {
            std::fprintf(stderr, "FAIL CANARY [%s]: lo_ok=%d hi_ok=%d\n", tag, int(lo == pat), int(hi == pat));
            return false;
        }
        return true;
    }

    void upload(const std::vector<T>& h) {
        CK(cudaMemcpy(ptr, h.data(), payload_bytes, cudaMemcpyHostToDevice));
    }
    void download(std::vector<T>& h) const {
        h.resize(count);
        CK(cudaMemcpy(h.data(), ptr, payload_bytes, cudaMemcpyDeviceToHost));
    }
    void zero() { CK(cudaMemset(ptr, 0, payload_bytes)); }
    void free_buf() {
        if (raw) { (void) cudaFree(raw); raw = nullptr; ptr = nullptr; count = 0; payload_bytes = 0; }
    }
    ~GuardedBuf4K() { free_buf(); }
};

QsaShapes make_shapes() {
    QsaShapes s{};
    s.n_head     = kNH;
    s.n_head_kv  = kNKV;
    s.head_dim   = kHD;
    s.idx_dim    = 128;
    s.idx_n_head = 4;
    s.idx_block  = 4;
    s.n_rot      = 64;
    s.idx_top_k  = 2048;
    return s;
}

void quantize_q8_1_upstream_chunked(const float* d_in, void* d_out, int n_in, int n_q, cudaStream_t st) {
#ifdef STRATA_VERIFY_MAX_T
    const int max_cols = std::max(1, static_cast<int>(STRATA_VERIFY_MAX_T));
#else
    const int max_cols = 16;
#endif
    const size_t row_q8_bytes = static_cast<size_t>(n_in / 32) * kQ81BlkBytes;
    for (int q0 = 0; q0 < n_q; q0 += max_cols) {
        const int m = std::min(max_cols, n_q - q0);
        native_quantize_q8_1(d_in + static_cast<size_t>(q0) * n_in,
                             static_cast<uint8_t*>(d_out) + static_cast<size_t>(q0) * row_q8_bytes,
                             n_in, m, st);
    }
}

void fill_adversarial_partials_and_qfull(
    int n_q, int n_chunks, int64_t scratch_floats, const std::vector<int>& widths,
    std::vector<float>& h_scratch, std::vector<int32_t>& h_steps, std::vector<float>& h_qfull,
    std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::uniform_real_distribution<float> ud_m(-8.0f, 8.0f);
    std::uniform_real_distribution<float> ud_l(0.05f, 4.0f);

    h_scratch.assign(static_cast<size_t>(n_q) * static_cast<size_t>(scratch_floats), 0.0f);
    h_steps.assign(static_cast<size_t>(n_q) * kStepCount, 0);
    h_qfull.assign(static_cast<size_t>(n_q) * kNH * 2 * kHD, 0.0f);

    const size_t acc_floats = static_cast<size_t>(n_chunks) * kNH * kHD;
    const size_t ml_floats  = static_cast<size_t>(n_chunks) * kNH;

    const float adv_gates[] = {
        -80.0f, -10.0f, -1.5f, -0.5f, -0.0f, 0.0f, 0.5f, 1.5f, 10.0f, 80.0f, -100.0f, 100.0f, 1e-40f, -1e-40f
    };
    const int n_adv = static_cast<int>(sizeof(adv_gates) / sizeof(adv_gates[0]));

    for (int q = 0; q < n_q; ++q) {
        const int w = widths[q];
        h_steps[static_cast<size_t>(q) * kStepCount + kStepPos]   = std::max(0, w - 1);
        h_steps[static_cast<size_t>(q) * kStepCount + kStepNKv]   = w;
        h_steps[static_cast<size_t>(q) * kStepCount + kStepNBid]  = w / 4;
        h_steps[static_cast<size_t>(q) * kStepCount + kStepWidth] = w;

        const int n_act = (w > 0) ? std::min(n_chunks, (w - 1) / kChunk + 1) : 0;
        float* base = h_scratch.data() + static_cast<size_t>(q) * static_cast<size_t>(scratch_floats);
        float* pa = base;
        float* pm = base + acc_floats;
        float* pl = pm + ml_floats;

        for (int kvh = 0; kvh < kNKV; ++kvh) {
            constexpr int G = kNH / kNKV;
            for (int c = 0; c < n_chunks; ++c) {
                for (int hl = 0; hl < G; ++hl) {
                    const size_t slot_h = (static_cast<size_t>(kvh) * n_chunks + c) * G + hl;
                    // Inactive chunks or intentional sparse holes get -FLT_MAX / 0.0f (same as chunk kernel)
                    const bool hole = (c >= n_act) || ((q == n_q - 1) && (hl == 3) && ((c % 5) == 2));
                    if (hole) {
                        pm[slot_h] = -FLT_MAX;
                        pl[slot_h] = 0.0f;
                        for (int d = 0; d < kHD; ++d) pa[slot_h * kHD + d] = 0.0f;
                    } else {
                        pm[slot_h] = ud_m(rng);
                        pl[slot_h] = ud_l(rng);
                        // Mix normal values, massive values (>65504 clamp), exact-0 rows, and subnormals
                        const bool zero_head = (q == 0 && kvh == 1 && hl == 7);
                        const bool huge_head = (q == 0 && kvh == 0 && hl == 5);
                        for (int d = 0; d < kHD; ++d) {
                            float v = zero_head ? 0.0f : nd(rng);
                            if (huge_head && (d == 0 || d == 17)) v = (d == 0) ? 90000.0f : -90000.0f;
                            if (q == 0 && kvh == 0 && hl == 2 && d == 11) v = 1e-40f;
                            if (q == 0 && kvh == 0 && hl == 2 && d == 12) v = -0.0f;
                            pa[slot_h * kHD + d] = v * pl[slot_h];
                        }
                    }
                }
            }
        }

        // Fill q_full [n_q, NH, 2*HD]: second half [HD .. 2*HD) holds gate values
        for (int h = 0; h < kNH; ++h) {
            float* qr = h_qfull.data() + (static_cast<size_t>(q) * kNH + h) * (2 * kHD);
            for (int d = 0; d < kHD; ++d) {
                qr[d] = nd(rng);
                if (d < n_adv) {
                    qr[kHD + d] = adv_gates[d];
                } else if (d == 31) {
                    qr[kHD + d] = 0.49999997f;
                } else {
                    qr[kHD + d] = nd(rng) * 4.0f;
                }
            }
        }
    }
}

// =================================================================================================
// Suite 1: REAL-UPSTREAM GPU-vs-GPU memcmp == 0 Matrix (Direct API)
// =================================================================================================

bool test_suite1_real_upstream_memcmp0() {
    std::printf("\n[Suite 1] REAL-UPSTREAM GPU-vs-GPU memcmp==0 (merge + fwht256 + native_qsa_gate + native_quantize_q8_1)\n");
    const QsaShapes s = make_shapes();
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));

    const int nq_list[]     = {1, 5, 7, 16, 24, 32};
    const int nchunk_list[] = {1, 2, 16, 32};
    const int odd_widths[]  = {1, 63, 64, 65, 191, 513, 1025, 2048, 2051};
    constexpr int n_ow      = static_cast<int>(sizeof(odd_widths) / sizeof(odd_widths[0]));

    std::mt19937 rng(61001u);
    int total_cases = 0;
    int passed_cases = 0;

    for (int n_q : nq_list) {
        for (int n_chunks : nchunk_list) {
            const int64_t cap = static_cast<int64_t>(n_chunks) * kChunk;
            const int64_t sc_floats = static_cast<int64_t>(qsa_decode_attn_scratch_floats(cap, s));
            std::vector<int> widths(n_q);
            for (int q = 0; q < n_q; ++q) {
                const int w = odd_widths[(q + n_chunks) % n_ow];
                widths[q] = std::min(w, static_cast<int>(cap));
                if (q == n_q - 1 && n_q > 1 && n_chunks >= 2) widths[q] = 0;  // 0-width edge case.
            }

            std::vector<float> h_scratch, h_qfull;
            std::vector<int32_t> h_steps;
            fill_adversarial_partials_and_qfull(n_q, n_chunks, sc_floats, widths, h_scratch, h_steps, h_qfull, rng);

            GuardedBuf4K<float> d_scratch, d_qfull, d_attn_ref, d_attn32_ref;
            GuardedBuf4K<int32_t> d_steps;
            GuardedBuf4K<uint8_t> d_xq_ref, d_xq_got;
            const size_t attn_elems = static_cast<size_t>(n_q) * kNH * kHD;
            const size_t xq_bytes   = static_cast<size_t>(n_q) * kNH * (kHD / 32) * kQ81BlkBytes;

            d_scratch.alloc(h_scratch.size());    d_scratch.upload(h_scratch);
            d_qfull.alloc(h_qfull.size());        d_qfull.upload(h_qfull);
            d_steps.alloc(h_steps.size());        d_steps.upload(h_steps);
            d_attn_ref.alloc(attn_elems);
            d_attn32_ref.alloc(attn_elems);
            d_xq_ref.alloc(xq_bytes);
            d_xq_got.alloc(xq_bytes);

            const float* part_acc = d_scratch.ptr;
            const float* part_m   = part_acc + static_cast<size_t>(n_chunks) * kNH * kHD;
            const float* part_l   = part_m   + static_cast<size_t>(n_chunks) * kNH;

            for (int v2 : {1, 0}) {
                for (int rot : {0, 1}) {
                    ++total_cases;
                    d_attn_ref.zero();
                    d_attn32_ref.zero();
                    d_xq_ref.zero();
                    d_xq_got.zero();

                    // 1. REAL UPSTREAM 4/5-kernel pipeline
                    qsa_decode_attn_merge_only(d_steps.ptr, cap, s, d_scratch.ptr, d_attn_ref.ptr, n_q, v2, st);
                    if (rot) fwht256_inplace_cuda(d_attn_ref.ptr, static_cast<int64_t>(n_q) * kNH, st);
                    native_qsa_gate_apply(d_attn_ref.ptr, d_qfull.ptr, d_attn32_ref.ptr, n_q * kNH, kHD, st);
                    quantize_q8_1_upstream_chunked(d_attn32_ref.ptr, d_xq_ref.ptr, kNH * kHD, n_q, st);

                    // 2. FUSED AGX 1-kernel epilogue
                    const bool ok_launch = try_qsa_decode_merge_fwht_gate_q8_direct_agx(
                        v2, part_acc, part_m, part_l, n_chunks, d_steps.ptr, d_qfull.ptr, d_xq_got.ptr,
                        sc_floats, static_cast<unsigned>(kNH), static_cast<unsigned>(n_q), rot != 0, st);
                    CK(cudaStreamSynchronize(st));

                    std::vector<uint8_t> h_ref, h_got;
                    d_xq_ref.download(h_ref);
                    d_xq_got.download(h_got);
                    const bool eq = ok_launch && (std::memcmp(h_ref.data(), h_got.data(), xq_bytes) == 0);
                    const bool can_ok = d_xq_got.check_canaries("s1_xq_got") &&
                                        d_xq_ref.check_canaries("s1_xq_ref") &&
                                        d_scratch.check_canaries("s1_scratch");
                    if (!eq || !can_ok) {
                        size_t first_diff = 0;
                        size_t diff_cnt = 0;
                        for (size_t i = 0; i < xq_bytes; ++i) {
                            if (h_ref[i] != h_got[i]) {
                                if (diff_cnt == 0) first_diff = i;
                                ++diff_cnt;
                            }
                        }
                        std::fprintf(stderr,
                            "FAIL Suite 1 (n_q=%d n_chunks=%d v2=%d rot=%d): launch=%d can=%d diff_bytes=%zu/%zu first_at=%zu (ref=0x%02x got=0x%02x, blk_off=%zu)\n",
                            n_q, n_chunks, v2, rot, int(ok_launch), int(can_ok), diff_cnt, xq_bytes,
                            first_diff, h_ref[first_diff], h_got[first_diff], first_diff % kQ81BlkBytes);
                        CK(cudaStreamDestroy(st));
                        return false;
                    }
                    ++passed_cases;
                }
            }
        }
    }

    CK(cudaStreamDestroy(st));
    std::printf("  -> Suite 1: %d/%d REAL-UPSTREAM cases memcmp==0 (0 byte diffs, 4 KiB canaries intact) -> PASS\n",
                passed_cases, total_cases);
    return passed_cases == total_cases;
}

// =================================================================================================
// Suite 2: launch_merge Hook (Multi-Chunk 16+7=23) + CUDA Graph Capture Multi-Replay memcmp == 0
// =================================================================================================

bool test_suite2_hook_multichunk_and_graph() {
    std::printf("\n[Suite 2] launch_merge Hook (n_q=23 split 16+7) + CUDA Graph Capture Replay memcmp==0\n");
    const QsaShapes s = make_shapes();
    constexpr int n_q = 23;
    constexpr int n_chunks = 32;
    const int64_t cap = static_cast<int64_t>(n_chunks) * kChunk;
    const int64_t sc_floats = static_cast<int64_t>(qsa_decode_attn_scratch_floats(cap, s));

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));

    std::mt19937 rng(61002u);
    std::vector<int> widths(n_q);
    for (int q = 0; q < n_q; ++q) widths[q] = 1 + ((q * 137) % static_cast<int>(cap));

    std::vector<float> h_scratch, h_qfull;
    std::vector<int32_t> h_steps;
    fill_adversarial_partials_and_qfull(n_q, n_chunks, sc_floats, widths, h_scratch, h_steps, h_qfull, rng);

    const size_t attn_elems = static_cast<size_t>(n_q) * kNH * kHD;
    const size_t xq_bytes   = static_cast<size_t>(n_q) * kNH * (kHD / 32) * kQ81BlkBytes;

    GuardedBuf4K<float> d_scratch, d_qfull, d_attn_ref, d_attn32_ref, d_attn_dummy;
    GuardedBuf4K<int32_t> d_steps;
    GuardedBuf4K<uint8_t> d_xq_ref, d_xq_hook, d_xq_graph;
    d_scratch.alloc(h_scratch.size()); d_scratch.upload(h_scratch);
    d_qfull.alloc(h_qfull.size());     d_qfull.upload(h_qfull);
    d_steps.alloc(h_steps.size());     d_steps.upload(h_steps);
    d_attn_ref.alloc(attn_elems);
    d_attn32_ref.alloc(attn_elems);
    d_attn_dummy.alloc(attn_elems);
    d_xq_ref.alloc(xq_bytes);
    d_xq_hook.alloc(xq_bytes);
    d_xq_graph.alloc(xq_bytes);

    for (int rot : {0, 1}) {
        // Upstream ref
        d_attn_ref.zero(); d_attn32_ref.zero(); d_xq_ref.zero();
        qsa_decode_attn_merge_only(d_steps.ptr, cap, s, d_scratch.ptr, d_attn_ref.ptr, n_q, 1, st);
        if (rot) fwht256_inplace_cuda(d_attn_ref.ptr, static_cast<int64_t>(n_q) * kNH, st);
        native_qsa_gate_apply(d_attn_ref.ptr, d_qfull.ptr, d_attn32_ref.ptr, n_q * kNH, kHD, st);
        quantize_q8_1_upstream_chunked(d_attn32_ref.ptr, d_xq_ref.ptr, kNH * kHD, n_q, st);

        // Hook path with 2 sub-chunks (16 + 7) matching rows_ok kAttnRowsMax=16 loop.
        d_xq_hook.zero();
        const auto prev = qsa_dec_gate_epilogue_push_agx(
            d_attn_dummy.ptr, d_qfull.ptr, d_xq_hook.ptr, st, n_q, kNH, kHD, rot != 0);
        qsa_decode_attn_merge_only(d_steps.ptr, cap, s, d_scratch.ptr, d_attn_dummy.ptr, 16, 1, st);
        qsa_decode_attn_merge_only(d_steps.ptr + 16 * kStepCount, cap, s,
                                   d_scratch.ptr + 16 * sc_floats,
                                   d_attn_dummy.ptr + 16 * kNH * kHD, 7, 1, st);
        const int consumed = qsa_dec_gate_epilogue_pop_agx(prev);
        CK(cudaStreamSynchronize(st));

        // CUDA Graph capture + 3 replays
        d_xq_graph.zero();
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        const auto prev_g = qsa_dec_gate_epilogue_push_agx(
            d_attn_dummy.ptr, d_qfull.ptr, d_xq_graph.ptr, st, n_q, kNH, kHD, rot != 0);
        qsa_decode_attn_merge_only(d_steps.ptr, cap, s, d_scratch.ptr, d_attn_dummy.ptr, 16, 1, st);
        qsa_decode_attn_merge_only(d_steps.ptr + 16 * kStepCount, cap, s,
                                   d_scratch.ptr + 16 * sc_floats,
                                   d_attn_dummy.ptr + 16 * kNH * kHD, 7, 1, st);
        const int consumed_g = qsa_dec_gate_epilogue_pop_agx(prev_g);
        CK(cudaStreamEndCapture(st, &graph));
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int rep = 0; rep < 3; ++rep) {
            CK(cudaGraphLaunch(exec, st));
        }
        CK(cudaStreamSynchronize(st));
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));

        std::vector<uint8_t> h_ref, h_hook, h_graph;
        d_xq_ref.download(h_ref);
        d_xq_hook.download(h_hook);
        d_xq_graph.download(h_graph);

        const bool ok_h = (consumed == n_q) && (h_ref == h_hook);
        const bool ok_g = (consumed_g == n_q) && (h_ref == h_graph);
        const bool can  = d_xq_hook.check_canaries("s2_hook") && d_xq_graph.check_canaries("s2_graph");
        std::printf("  rot=%d: hook_consumed=%d/%d memcmp0=%d | graph_consumed=%d/%d memcmp0=%d | canaries=%d -> %s\n",
                    rot, consumed, n_q, int(ok_h), consumed_g, n_q, int(ok_g), int(can),
                    (ok_h && ok_g && can) ? "PASS" : "FAIL");
        if (!ok_h || !ok_g || !can) {
            CK(cudaStreamDestroy(st));
            return false;
        }
    }

    CK(cudaStreamDestroy(st));
    return true;
}

// =================================================================================================
// Suite 3: #442 Racecheck Fix Verification + qsa_select.cu:8192 Zero-Shadow Two-Pass Guard
// =================================================================================================

bool test_suite3_hygiene_racecheck_and_zs_guard() {
    std::printf("\n[Suite 3] #442 qsa_decode_attn_agx Racecheck Fix + qsa_select.cu:8192 Zero-Shadow 2P Guard\n");
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));

    // 3a. Exercise try_qsa_decode_attn_agx across all 4 kv_fmt modes (multi-iteration topk=32 -> racecheck)
    constexpr int batch = 3, nh = 16, nkvh = 2, hd = 256, topk = 32, n_slots = 64;
    std::mt19937 rng(61003u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> h_q(batch * nh * hd), h_kf(n_slots * nkvh * hd), h_vf(n_slots * nkvh * hd);
    for (auto& v : h_q) v = nd(rng);
    for (auto& v : h_kf) v = nd(rng);
    for (auto& v : h_vf) v = nd(rng);

    std::vector<int32_t> h_idx(batch * topk), h_stab(n_slots);
    for (int i = 0; i < n_slots; ++i) h_stab[i] = n_slots - 1 - i;
    for (int b = 0; b < batch; ++b) {
        for (int j = 0; j < topk; ++j) h_idx[b * topk + j] = (b * 7 + j) % n_slots;
    }

    GuardedBuf4K<float> d_q, d_kf, d_vf, d_out;
    GuardedBuf4K<uint8_t> d_kbytes, d_vbytes;
    GuardedBuf4K<int32_t> d_idx, d_stab;
    d_q.alloc(h_q.size());         d_q.upload(h_q);
    d_kf.alloc(h_kf.size());       d_kf.upload(h_kf);
    d_vf.alloc(h_vf.size());       d_vf.upload(h_vf);
    d_out.alloc(h_q.size());
    const size_t max_kv_row_bytes = std::max<size_t>(static_cast<size_t>(hd) * 2u, static_cast<size_t>(hd / 32) * 34u);
    d_kbytes.alloc(static_cast<size_t>(n_slots) * nkvh * max_kv_row_bytes); d_kbytes.zero();
    d_vbytes.alloc(static_cast<size_t>(n_slots) * nkvh * max_kv_row_bytes); d_vbytes.zero();
    d_idx.alloc(h_idx.size());     d_idx.upload(h_idx);
    d_stab.alloc(h_stab.size());   d_stab.upload(h_stab);

    bool ok_attn = true;
    for (int fmt : {0, 1, 2, 3}) {
        const void* kc = (fmt == 0) ? static_cast<const void*>(d_kf.ptr) : static_cast<const void*>(d_kbytes.ptr);
        const void* vc = (fmt == 0) ? static_cast<const void*>(d_vf.ptr) : static_cast<const void*>(d_vbytes.ptr);
        ok_attn = ok_attn && try_qsa_decode_attn_agx(d_q.ptr, kc, vc, d_idx.ptr, d_stab.ptr, d_out.ptr,
                                                     batch, nh, nkvh, hd, topk, fmt, st);
    }
    CK(cudaStreamSynchronize(st));
    const bool ok_can_a = d_out.check_canaries("s3_decode_attn_out");
    std::printf("  3a. try_qsa_decode_attn_agx (kv_fmt 0..3, topk=32): ok=%d canaries=%d -> %s\n",
                int(ok_attn), int(ok_can_a), (ok_attn && ok_can_a) ? "PASS" : "FAIL");

    // 3b. Verify qsa_block_scores_two_pass fails closed (returns false, zero OOB) on a registered 144 B/blk ZS buffer.
    const QsaShapes s = make_shapes();
    constexpr int64_t n_blocks = 128;
    constexpr int64_t nq = 32;
    GuardedBuf4K<uint8_t> d_zs_pool, d_2p_scratch;
    GuardedBuf4K<float> d_dead, d_qidx, d_scores;
    GuardedBuf4K<int32_t> d_steps;
    d_zs_pool.alloc(static_cast<size_t>(n_blocks) * strata::agx::kQsaZsInt8RowBytes);
    d_zs_pool.zero();
    d_dead.alloc(128);                    d_dead.zero();
    d_qidx.alloc(nq * 4 * 128);           d_qidx.zero();
    d_scores.alloc(nq * n_blocks);        d_scores.zero();
    d_steps.alloc(nq * kStepCount);       d_steps.zero();
    const uint64_t sb = std::max<uint64_t>(4096u, qsa_two_pass_scratch_bytes(nq, n_blocks));
    d_2p_scratch.alloc(static_cast<size_t>(sb)); d_2p_scratch.zero();

    auto* zs_ptr = reinterpret_cast<const float*>(d_zs_pool.ptr);
    qsa_zs_register_inplace(zs_ptr, n_blocks, -1, strata::agx::kQsaZsInt8KGrp32);
    const bool ret_keys   = qsa_two_pass_keys(zs_ptr, n_blocks, nq, n_blocks, d_2p_scratch.ptr, sb, st);
    const bool ret_scores = qsa_block_scores_two_pass(
        zs_ptr, d_dead.ptr, d_qidx.ptr, d_steps.ptr, nq, nq, n_blocks, s, d_scores.ptr,
        d_2p_scratch.ptr, sb, st, n_blocks);
    CK(cudaStreamSynchronize(st));
    qsa_zs_unregister_inplace(zs_ptr);

    const bool ok_can_b = d_zs_pool.check_canaries("s3_zs_pool") && d_scores.check_canaries("s3_zs_scores");
    const bool ok_guard = (!ret_keys) && (!ret_scores) && ok_can_b;
    std::printf("  3b. qsa_select.cu:8192 Zero-Shadow 2P guard: keys_ret=%d scores_ret=%d canaries=%d -> %s\n",
                int(ret_keys), int(ret_scores), int(ok_can_b), ok_guard ? "PASS" : "FAIL");

    CK(cudaStreamDestroy(st));
    return ok_attn && ok_can_a && ok_guard;
}

// =================================================================================================
// Suite 4: Cold-L2 Microbenchmark (Fused 1-Kernel vs Upstream 4/5-Kernel Chain)
// =================================================================================================

__global__ void flush_l2_ep_kernel(uint4* __restrict__ buf, size_t n_u4, uint32_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_u4) {
        const uint32_t v = static_cast<uint32_t>(i) ^ seed;
        buf[i] = make_uint4(v, v + 1u, v + 2u, v + 3u);
    }
}

void run_suite4_bench() {
    std::printf("\n[Suite 4] Cold-L2 Timing: Fused 1-Kernel Epilogue vs Upstream 4-Kernel (rot=0) / 5-Kernel (rot=1)\n");
    const QsaShapes s = make_shapes();
    constexpr int n_chunks = 32;
    const int64_t cap = static_cast<int64_t>(n_chunks) * kChunk;
    const int64_t sc_floats = static_cast<int64_t>(qsa_decode_attn_scratch_floats(cap, s));

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));

    // 96 MiB L2 flush buffer
    constexpr size_t kFlushU4 = (96u << 20) / sizeof(uint4);
    uint4* d_flush = nullptr;
    CK(cudaMalloc(&d_flush, kFlushU4 * sizeof(uint4)));

    std::mt19937 rng(61004u);
    std::printf("  %-14s | %10s | %10s | %8s | %10s | %10s | %8s\n",
                "Shape", "Up(rot=0)", "Agx(rot=0)", "Gain", "Up(rot=1)", "Agx(rot=1)", "Gain");
    std::printf("  ---------------+------------+------------+----------+------------+------------+---------\n");

    for (int n_q : {1, 5, 12, 24, 32}) {
        std::vector<int> widths(n_q, static_cast<int>(cap));
        std::vector<float> h_scratch, h_qfull;
        std::vector<int32_t> h_steps;
        fill_adversarial_partials_and_qfull(n_q, n_chunks, sc_floats, widths, h_scratch, h_steps, h_qfull, rng);

        const size_t attn_elems = static_cast<size_t>(n_q) * kNH * kHD;
        const size_t xq_bytes   = static_cast<size_t>(n_q) * kNH * (kHD / 32) * kQ81BlkBytes;
        GuardedBuf4K<float> d_scratch, d_qfull, d_attn, d_attn32;
        GuardedBuf4K<int32_t> d_steps;
        GuardedBuf4K<uint8_t> d_xq;
        d_scratch.alloc(h_scratch.size()); d_scratch.upload(h_scratch);
        d_qfull.alloc(h_qfull.size());     d_qfull.upload(h_qfull);
        d_steps.alloc(h_steps.size());     d_steps.upload(h_steps);
        d_attn.alloc(attn_elems);
        d_attn32.alloc(attn_elems);
        d_xq.alloc(xq_bytes);

        const float* part_acc = d_scratch.ptr;
        const float* part_m   = part_acc + static_cast<size_t>(n_chunks) * kNH * kHD;
        const float* part_l   = part_m   + static_cast<size_t>(n_chunks) * kNH;

        auto bench_us = [&](auto&& fn) {
            for (int w = 0; w < 3; ++w) { fn(); }
            CK(cudaStreamSynchronize(st));
            std::vector<float> ms_list;
            for (int it = 0; it < 15; ++it) {
                flush_l2_ep_kernel<<<static_cast<unsigned>((kFlushU4 + 255) / 256), 256, 0, st>>>(d_flush, kFlushU4, static_cast<uint32_t>(it));
                CK(cudaEventRecord(ev0, st));
                fn();
                CK(cudaEventRecord(ev1, st));
                CK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, ev0, ev1));
                ms_list.push_back(ms * 1000.0f);
            }
            std::sort(ms_list.begin(), ms_list.end());
            return ms_list[ms_list.size() / 2];
        };

        const float up0 = bench_us([&]() {
            qsa_decode_attn_merge_only(d_steps.ptr, cap, s, d_scratch.ptr, d_attn.ptr, n_q, 1, st);
            native_qsa_gate_apply(d_attn.ptr, d_qfull.ptr, d_attn32.ptr, n_q * kNH, kHD, st);
            quantize_q8_1_upstream_chunked(d_attn32.ptr, d_xq.ptr, kNH * kHD, n_q, st);
        });
        const float fx0 = bench_us([&]() {
            (void) try_qsa_decode_merge_fwht_gate_q8_direct_agx(
                1, part_acc, part_m, part_l, n_chunks, d_steps.ptr, d_qfull.ptr, d_xq.ptr,
                sc_floats, static_cast<unsigned>(kNH), static_cast<unsigned>(n_q), false, st);
        });
        const float up1 = bench_us([&]() {
            qsa_decode_attn_merge_only(d_steps.ptr, cap, s, d_scratch.ptr, d_attn.ptr, n_q, 1, st);
            fwht256_inplace_cuda(d_attn.ptr, static_cast<int64_t>(n_q) * kNH, st);
            native_qsa_gate_apply(d_attn.ptr, d_qfull.ptr, d_attn32.ptr, n_q * kNH, kHD, st);
            quantize_q8_1_upstream_chunked(d_attn32.ptr, d_xq.ptr, kNH * kHD, n_q, st);
        });
        const float fx1 = bench_us([&]() {
            (void) try_qsa_decode_merge_fwht_gate_q8_direct_agx(
                1, part_acc, part_m, part_l, n_chunks, d_steps.ptr, d_qfull.ptr, d_xq.ptr,
                sc_floats, static_cast<unsigned>(kNH), static_cast<unsigned>(n_q), true, st);
        });
        char label[32];
        std::snprintf(label, sizeof(label), "nq=%2d c=32", n_q);
        std::printf("  %-14s | %7.2f us | %7.2f us | %6.2fx | %7.2f us | %7.2f us | %6.2fx\n",
                    label, up0, fx0, up0 / fx0, up1, fx1, up1 / fx1);
    }

    CK(cudaFree(d_flush));
    CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
    CK(cudaStreamDestroy(st));
}

// =================================================================================================
// Suite 5: Worksteal 4xU16 Q4_0 + VC=4 V-Prefetch + Fused lse_merge_epilogue_agx_kernel
//          (0-ULP memcmp == 0, odd-tail/odd-block alignment, Base2Sfu x ROT x WRITE_FP32_ATTN,
//           CUDA Graph capture replay, T32/dec_qsa_gate_epilogue guard matrix, Cold-L2 timing)
// =================================================================================================

void ws_set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val == nullptr) unsetenv(name);
    else setenv(name, val, 1);
#endif
}

uint16_t ws_f32_to_f16_bits(float f) {
    const __half h = __float2half(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

void ws_fill_q4_pool_host(std::vector<uint8_t>& buf, size_t n_rows, std::mt19937& rng) {
    constexpr size_t kRowBytes = static_cast<size_t>(kHD / QK4_0) * sizeof(block_q4_0);
    buf.assign(n_rows * kRowBytes, 0u);
    std::uniform_real_distribution<float> sd(0.02f, 0.35f);
    std::uniform_int_distribution<int> qd(0, 255);
    for (size_t r = 0; r < n_rows; ++r) {
        auto* blks = reinterpret_cast<block_q4_0*>(buf.data() + r * kRowBytes);
        for (int b = 0; b < kHD / QK4_0; ++b) {
            // Exercise every block b in 0..7 (even and odd 18B offsets) with distinct scales/nibbles.
            blks[b].d = ws_f32_to_f16_bits(sd(rng) * ((b & 1) ? -1.0f : 1.0f));
            for (int j = 0; j < QK4_0 / 2; ++j) {
                blks[b].qs[j] = static_cast<uint8_t>(qd(rng));
            }
        }
    }
}

void ws_fill_q8_pool_host(std::vector<int8_t>& codes, std::vector<uint16_t>& scales, size_t n_rows, std::mt19937& rng) {
    codes.resize(n_rows * kHD);
    scales.resize(n_rows * (kHD / KV_Q8_GROUP));
    std::uniform_real_distribution<float> sd(0.005f, 0.08f);
    std::uniform_int_distribution<int> cd(-127, 127);
    for (size_t i = 0; i < codes.size(); ++i) codes[i] = static_cast<int8_t>(cd(rng));
    for (size_t i = 0; i < scales.size(); ++i) scales[i] = ws_f32_to_f16_bits(sd(rng));
}

void ws_fill_f16_pool_host(std::vector<uint16_t>& buf, size_t n_rows, std::mt19937& rng) {
    buf.resize(n_rows * kHD);
    std::normal_distribution<float> nd(0.0f, 0.75f);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = ws_f32_to_f16_bits(nd(rng));
}

bool test_suite5_worksteal_vec4u16_and_fused_epilogue(bool run_bench) {
    std::printf("\n[Suite 5] Worksteal 4xU16 Q4_0 + VC=4 V-Prefetch + Fused lse_merge_epilogue (0-ULP memcmp==0)\n");
    QsaShapes s = make_shapes();
    s.page_size = 4;

    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));

    auto restore_env = [&]() {
        ws_set_env_var("STRATA_WS_Q4_VEC_EPILOGUE", nullptr);
        ws_set_env_var("STRATA_QSA_SPLITKV_WORKSTEAL", nullptr);
        ws_set_env_var("STRATA_QSA_WORKSTEAL_T32", nullptr);
        ws_set_env_var("STRATA_DEC_QSA_GATE_EPILOGUE", nullptr);
        ws_set_env_var("STRATA_BASE2_EX2_SFU", nullptr);
        strata::agx::reset_env_for_tests();
        strata::agx::qsa_ws_q4_vec_epilogue_reset_for_tests_agx();
        strata::agx::qsa_flashdec_worksteal_release_agx(dev);
    };

    ws_set_env_var("STRATA_QSA_SPLITKV_WORKSTEAL", "1");
    ws_set_env_var("STRATA_WS_Q4_VEC_EPILOGUE", "0");
    ws_set_env_var("STRATA_BASE2_EX2_SFU", "0");
    strata::agx::reset_env_for_tests();
    strata::agx::qsa_ws_q4_vec_epilogue_reset_for_tests_agx();
    if (!strata::agx::qsa_flashdec_worksteal_prepare_agx(dev)) {
        std::fprintf(stderr, "FAIL Suite 5: qsa_flashdec_worksteal_prepare_agx failed\n");
        restore_env();
        CK(cudaStreamDestroy(st));
        return false;
    }

    constexpr int64_t kCap = 389;  // Odd cap (not %64, not %4) to stress odd-tail & VC=4 remainder.
    constexpr int kNumPages = 112; // 112 * 4 = 448 cells >= 389
    constexpr int kNumPools = 4;
    const size_t kPhysRows = static_cast<size_t>(kNumPages) * static_cast<size_t>(kNKV) * static_cast<size_t>(s.page_size);

    std::mt19937 rng(141001u);
    std::normal_distribution<float> nd(0.0f, 0.9f);

    GuardedBuf4K<uint8_t>  d_k_q4[kNumPools], d_v_q4[kNumPools];
    GuardedBuf4K<int8_t>   d_k_q8[kNumPools];
    GuardedBuf4K<uint16_t> d_k_sc[kNumPools], d_k_f16[kNumPools], d_v_f16[kNumPools];
    GuardedBuf4K<int32_t>  d_pt[kNumPools];

    for (int p = 0; p < kNumPools; ++p) {
        std::vector<uint8_t> hk4, hv4;
        std::vector<int8_t> hk8;
        std::vector<uint16_t> hks, hkf16, hvf16;
        ws_fill_q4_pool_host(hk4, kPhysRows, rng);
        ws_fill_q4_pool_host(hv4, kPhysRows, rng);
        ws_fill_q8_pool_host(hk8, hks, kPhysRows, rng);
        ws_fill_f16_pool_host(hkf16, kPhysRows, rng);
        ws_fill_f16_pool_host(hvf16, kPhysRows, rng);

        std::vector<int32_t> hpt(kNumPages);
        for (int pg = 0; pg < kNumPages; ++pg) hpt[pg] = (pg * 17 + p * 7) % kNumPages;
        // Inject non-resident (-1) pages to stress masked VC=4 prefetch and skip paths.
        hpt[5] = -1;
        hpt[37] = -1;

        d_k_q4[p].alloc(hk4.size());     d_k_q4[p].upload(hk4);
        d_v_q4[p].alloc(hv4.size());     d_v_q4[p].upload(hv4);
        d_k_q8[p].alloc(hk8.size());     d_k_q8[p].upload(hk8);
        d_k_sc[p].alloc(hks.size());     d_k_sc[p].upload(hks);
        d_k_f16[p].alloc(hkf16.size());  d_k_f16[p].upload(hkf16);
        d_v_f16[p].alloc(hvf16.size());  d_v_f16[p].upload(hvf16);
        d_pt[p].alloc(hpt.size());       d_pt[p].upload(hpt);
    }

    auto make_pool = [&](int p, int kv_mode) {
        QsaAttnPools qp{};
        qp.page_table = d_pt[p].ptr;
        qp.storage = strata::memory::KvFormat::Fp16;
        if (kv_mode == 2) {
            qp.k_q4 = d_k_q4[p].ptr;
            qp.v_q4 = d_v_q4[p].ptr;
        } else if (kv_mode == 3) {
            qp.k_q = d_k_q8[p].ptr;
            qp.k_scale = d_k_sc[p].ptr;
            qp.v_q4 = d_v_q4[p].ptr;
        } else {
            qp.k_pool = d_k_f16[p].ptr;
            qp.v_pool = d_v_f16[p].ptr;
        }
        return qp;
    };

    const int64_t sc_floats = static_cast<int64_t>(qsa_decode_attn_scratch_floats(kCap, s));
    const int odd_widths[] = {0, 1, 3, 5, 63, 64, 65, 127, 131, 389};
    constexpr int n_ow = static_cast<int>(sizeof(odd_widths) / sizeof(odd_widths[0]));

    // 5a + 5b: Odd-tail Q4_0 / K8V4 / FP16 worker parity + 8x fused epilogue template matrix
    const int nq_cases[] = {1, 7, 23};
    int checks_passed = 0;
    for (int n_q : nq_cases) {
        std::vector<float> h_q(static_cast<size_t>(n_q) * kNH * kHD);
        std::vector<float> h_qfull(static_cast<size_t>(n_q) * kNH * 2 * kHD);
        std::vector<int32_t> h_ids(static_cast<size_t>(n_q) * static_cast<size_t>(kCap), 0);
        std::vector<int32_t> h_steps(static_cast<size_t>(n_q) * kStepCount, 0);

        for (float& v : h_q) v = nd(rng);
        for (float& v : h_qfull) v = nd(rng) * 3.0f;
        for (int r = 0; r < n_q; ++r) {
            const int w = (n_q == 1) ? 389 : odd_widths[(r * 3 + n_q) % n_ow];
            h_steps[static_cast<size_t>(r) * kStepCount + kStepPos]   = std::max(0, w - 1);
            h_steps[static_cast<size_t>(r) * kStepCount + kStepNKv]   = w;
            h_steps[static_cast<size_t>(r) * kStepCount + kStepNBid]  = w / 4;
            h_steps[static_cast<size_t>(r) * kStepCount + kStepWidth] = w;
            for (int c = 0; c < kCap; ++c) {
                // Inject periodic -1 masked cell indices inside VC=4 windows & odd tails.
                h_ids[static_cast<size_t>(r) * static_cast<size_t>(kCap) + c] =
                    (c > 0 && (c % 29 == 11)) ? -1 : ((c * 5 + r * 3) % (kNumPages * 4));
            }
        }

        const size_t attn_elems = static_cast<size_t>(n_q) * kNH * kHD;
        const size_t xq_bytes   = static_cast<size_t>(n_q) * kNH * (kHD / 32) * kQ81BlkBytes;
        GuardedBuf4K<float> d_q, d_qfull, d_scratch, d_attn_ref, d_attn_got, d_attn32_ref;
        GuardedBuf4K<int32_t> d_ids, d_steps;
        GuardedBuf4K<uint8_t> d_xq_ref, d_xq_got;
        GuardedBuf4K<QsaAttnPools> d_pools_d;

        d_q.alloc(h_q.size());             d_q.upload(h_q);
        d_qfull.alloc(h_qfull.size());     d_qfull.upload(h_qfull);
        d_ids.alloc(h_ids.size());         d_ids.upload(h_ids);
        d_steps.alloc(h_steps.size());     d_steps.upload(h_steps);
        d_scratch.alloc(static_cast<size_t>(n_q) * static_cast<size_t>(sc_floats));
        d_attn_ref.alloc(attn_elems);
        d_attn_got.alloc(attn_elems);
        d_attn32_ref.alloc(attn_elems);
        d_xq_ref.alloc(xq_bytes);
        d_xq_got.alloc(xq_bytes);

        // 5a: Worker 0-ULP memcmp == 0 parity across KV modes {2=Q4_0, 3=K8V4, 0=FP16}, Base2Sfu {0,1}, slots+indirect
        for (int kv_mode : {2, 3, 0}) {
            QsaAttnSlotPools sp{};
            std::vector<QsaAttnPools> h_pools(n_q);
            for (int r = 0; r < n_q; ++r) {
                sp.p[r] = make_pool(r % kNumPools, kv_mode);
                h_pools[r] = sp.p[r];
            }
            d_pools_d.alloc(h_pools.size());
            d_pools_d.upload(h_pools);

            for (int base2 : {0, 1}) {
                ws_set_env_var("STRATA_BASE2_EX2_SFU", base2 ? "1" : "0");
                strata::agx::reset_env_for_tests();

                for (int indirect : {0, 1}) {
                    ws_set_env_var("STRATA_WS_Q4_VEC_EPILOGUE", "0");
                    strata::agx::qsa_ws_q4_vec_epilogue_reset_for_tests_agx();
                    d_scratch.zero();
                    d_attn_ref.zero();
                    const bool ok0 = indirect
                        ? strata::agx::try_qsa_decode_attn_worksteal_indirect_agx(
                              d_q.ptr, d_pools_d.ptr, kv_mode, false, d_ids.ptr, d_steps.ptr, kCap, s,
                              d_scratch.ptr, d_attn_ref.ptr, n_q, st)
                        : strata::agx::try_qsa_decode_attn_worksteal_slots_agx(
                              d_q.ptr, sp, d_ids.ptr, d_steps.ptr, kCap, s,
                              d_scratch.ptr, d_attn_ref.ptr, n_q, st);

                    ws_set_env_var("STRATA_WS_Q4_VEC_EPILOGUE", "1");
                    strata::agx::qsa_ws_q4_vec_epilogue_reset_for_tests_agx();
                    d_scratch.zero();
                    d_attn_got.zero();
                    const bool ok1 = indirect
                        ? strata::agx::try_qsa_decode_attn_worksteal_indirect_agx(
                              d_q.ptr, d_pools_d.ptr, kv_mode, false, d_ids.ptr, d_steps.ptr, kCap, s,
                              d_scratch.ptr, d_attn_got.ptr, n_q, st)
                        : strata::agx::try_qsa_decode_attn_worksteal_slots_agx(
                              d_q.ptr, sp, d_ids.ptr, d_steps.ptr, kCap, s,
                              d_scratch.ptr, d_attn_got.ptr, n_q, st);
                    CK(cudaStreamSynchronize(st));

                    std::vector<float> h_ref, h_got;
                    d_attn_ref.download(h_ref);
                    d_attn_got.download(h_got);
                    const bool eq = ok0 && ok1 &&
                                    (std::memcmp(h_ref.data(), h_got.data(), attn_elems * sizeof(float)) == 0);
                    const bool can = d_attn_ref.check_canaries("s5a_ref") && d_attn_got.check_canaries("s5a_got");
                    if (!eq || !can) {
                        std::fprintf(stderr,
                            "FAIL Suite 5a (nq=%d kv_mode=%d base2=%d ind=%d): ok0=%d ok1=%d eq=%d can=%d\n",
                            n_q, kv_mode, base2, indirect, int(ok0), int(ok1), int(eq), int(can));
                        restore_env();
                        CK(cudaStreamDestroy(st));
                        return false;
                    }
                    ++checks_passed;
                }
            }
        }

        // 5b: Fused lse_merge_epilogue_agx_kernel<Base2Sfu, ROT, WRITE_FP32_ATTN> 8x matrix (Q4_0)
        QsaAttnSlotPools sp_q4{};
        for (int r = 0; r < n_q; ++r) sp_q4.p[r] = make_pool(r % kNumPools, 2);

        for (int base2 : {0, 1}) {
            ws_set_env_var("STRATA_BASE2_EX2_SFU", base2 ? "1" : "0");
            strata::agx::reset_env_for_tests();

            // Reference worksteal output (VEC_EPILOGUE=0)
            ws_set_env_var("STRATA_WS_Q4_VEC_EPILOGUE", "0");
            strata::agx::qsa_ws_q4_vec_epilogue_reset_for_tests_agx();
            d_scratch.zero();
            d_attn_ref.zero();
            const bool ok_ref_ws = strata::agx::try_qsa_decode_attn_worksteal_slots_agx(
                d_q.ptr, sp_q4, d_ids.ptr, d_steps.ptr, kCap, s, d_scratch.ptr, d_attn_ref.ptr, n_q, st);
            CK(cudaStreamSynchronize(st));
            std::vector<float> h_attn_ref_pre;
            d_attn_ref.download(h_attn_ref_pre);

            for (int rot : {0, 1}) {
                // Real upstream post-merge chain: optional fwht256 -> native_qsa_gate_apply -> native_quantize_q8_1
                d_attn_got.upload(h_attn_ref_pre);
                d_attn32_ref.zero();
                d_xq_ref.zero();
                if (rot) fwht256_inplace_cuda(d_attn_got.ptr, static_cast<int64_t>(n_q) * kNH, st);
                native_qsa_gate_apply(d_attn_got.ptr, d_qfull.ptr, d_attn32_ref.ptr, n_q * kNH, kHD, st);
                quantize_q8_1_upstream_chunked(d_attn32_ref.ptr, d_xq_ref.ptr, kNH * kHD, n_q, st);
                CK(cudaStreamSynchronize(st));
                std::vector<uint8_t> h_xq_ref;
                d_xq_ref.download(h_xq_ref);

                for (int write_fp32 : {0, 1}) {
                    ws_set_env_var("STRATA_WS_Q4_VEC_EPILOGUE", "1");
                    strata::agx::qsa_ws_q4_vec_epilogue_reset_for_tests_agx();
                    d_scratch.zero();
                    d_xq_got.zero();
                    // Poison d_attn_got with 0x5A to prove WRITE_FP32_ATTN=0 writes 0 bytes to attn_!
                    CK(cudaMemset(d_attn_got.ptr, 0x5A, attn_elems * sizeof(float)));

                    const auto prev = strata::agx::qsa_ws_gate_epilogue_push_agx(
                        d_attn_got.ptr, d_qfull.ptr, d_xq_got.ptr, st, n_q, kNH, kHD,
                        rot != 0, write_fp32 != 0, /*allow_partial_chunks=*/true);
                    const bool ok_f = strata::agx::try_qsa_decode_attn_worksteal_slots_agx(
                        d_q.ptr, sp_q4, d_ids.ptr, d_steps.ptr, kCap, s, d_scratch.ptr, d_attn_got.ptr, n_q, st);
                    const int consumed = strata::agx::qsa_ws_gate_epilogue_pop_agx(prev);
                    CK(cudaStreamSynchronize(st));

                    std::vector<uint8_t> h_xq_got;
                    std::vector<float> h_attn_got;
                    d_xq_got.download(h_xq_got);
                    d_attn_got.download(h_attn_got);

                    bool attn_ok = true;
                    if (write_fp32) {
                        attn_ok = (std::memcmp(h_attn_ref_pre.data(), h_attn_got.data(),
                                               attn_elems * sizeof(float)) == 0);
                    } else {
                        const auto* raw_b = reinterpret_cast<const uint8_t*>(h_attn_got.data());
                        for (size_t i = 0; i < attn_elems * sizeof(float); ++i) {
                            if (raw_b[i] != 0x5Au) { attn_ok = false; break; }
                        }
                    }
                    const bool xq_ok = (h_xq_ref == h_xq_got);
                    const bool can = d_xq_got.check_canaries("s5b_xq") && d_attn_got.check_canaries("s5b_attn");
                    if (!ok_ref_ws || !ok_f || consumed != n_q || !xq_ok || !attn_ok || !can) {
                        std::fprintf(stderr,
                            "FAIL Suite 5b (nq=%d base2=%d rot=%d wf32=%d): ok=%d consumed=%d/%d xq=%d attn=%d can=%d\n",
                            n_q, base2, rot, write_fp32, int(ok_f), consumed, n_q, int(xq_ok), int(attn_ok), int(can));
                        restore_env();
                        CK(cudaStreamDestroy(st));
                        return false;
                    }
                    ++checks_passed;
                }
            }
        }

        // 5c: Multi-chunk (16+7=23), allow_partial_chunks=false auto-fp32 safety, and CUDA Graph capture replay
        if (n_q == 23) {
            ws_set_env_var("STRATA_BASE2_EX2_SFU", "0");
            ws_set_env_var("STRATA_WS_Q4_VEC_EPILOGUE", "0");
            strata::agx::reset_env_for_tests();
            strata::agx::qsa_ws_q4_vec_epilogue_reset_for_tests_agx();

            d_scratch.zero();
            d_attn_ref.zero();
            d_attn32_ref.zero();
            d_xq_ref.zero();
            const bool ok_r0 = strata::agx::try_qsa_decode_attn_worksteal_slots_agx(
                d_q.ptr, sp_q4, d_ids.ptr, d_steps.ptr, kCap, s, d_scratch.ptr, d_attn_ref.ptr, n_q, st);
            CK(cudaStreamSynchronize(st));
            std::vector<float> h_attn_ref23;
            d_attn_ref.download(h_attn_ref23);
            fwht256_inplace_cuda(d_attn_ref.ptr, static_cast<int64_t>(n_q) * kNH, st);
            native_qsa_gate_apply(d_attn_ref.ptr, d_qfull.ptr, d_attn32_ref.ptr, n_q * kNH, kHD, st);
            quantize_q8_1_upstream_chunked(d_attn32_ref.ptr, d_xq_ref.ptr, kNH * kHD, n_q, st);
            CK(cudaStreamSynchronize(st));
            std::vector<uint8_t> h_xq_ref23;
            d_xq_ref.download(h_xq_ref23);

            ws_set_env_var("STRATA_WS_Q4_VEC_EPILOGUE", "1");
            strata::agx::qsa_ws_q4_vec_epilogue_reset_for_tests_agx();

            // Sub-chunk 16 + 7 with allow_partial_chunks=false -> auto-promotes WRITE_FP32_ATTN=true.
            QsaAttnSlotPools sp_hi{};
            for (int r = 0; r < 7; ++r) sp_hi.p[r] = sp_q4.p[16 + r];
            d_xq_got.zero();
            CK(cudaMemset(d_attn_got.ptr, 0x5A, attn_elems * sizeof(float)));
            const auto prev_sub = strata::agx::qsa_ws_gate_epilogue_push_agx(
                d_attn_got.ptr, d_qfull.ptr, d_xq_got.ptr, st, 23, kNH, kHD,
                /*rot=*/true, /*write_fp32_attn=*/false, /*allow_partial_chunks=*/false);
            const bool ok_c1 = strata::agx::try_qsa_decode_attn_worksteal_slots_agx(
                d_q.ptr, sp_q4, d_ids.ptr, d_steps.ptr, kCap, s, d_scratch.ptr, d_attn_got.ptr, 16, st);
            const bool ok_c2 = strata::agx::try_qsa_decode_attn_worksteal_slots_agx(
                d_q.ptr + 16 * kNH * kHD, sp_hi, d_ids.ptr + 16 * kCap, d_steps.ptr + 16 * kStepCount, kCap, s,
                d_scratch.ptr + 16 * sc_floats, d_attn_got.ptr + 16 * kNH * kHD, 7, st);
            const int consumed_sub = strata::agx::qsa_ws_gate_epilogue_pop_agx(prev_sub);
            CK(cudaStreamSynchronize(st));

            std::vector<uint8_t> h_xq_sub;
            std::vector<float> h_attn_sub;
            d_xq_got.download(h_xq_sub);
            d_attn_got.download(h_attn_sub);
            if (!ok_r0 || !ok_c1 || !ok_c2 || consumed_sub != 23 || h_xq_sub != h_xq_ref23 ||
                std::memcmp(h_attn_sub.data(), h_attn_ref23.data(), attn_elems * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL Suite 5c multi-chunk auto-fp32 safety (consumed=%d/23)\n", consumed_sub);
                restore_env();
                CK(cudaStreamDestroy(st));
                return false;
            }

            // CUDA Graph capture + 3 replays of fused worksteal pipeline
            d_xq_got.zero();
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            const auto prev_g = strata::agx::qsa_ws_gate_epilogue_push_agx(
                d_attn_got.ptr, d_qfull.ptr, d_xq_got.ptr, st, 23, kNH, kHD,
                /*rot=*/true, /*write_fp32_attn=*/false, /*allow_partial_chunks=*/true);
            const bool ok_g = strata::agx::try_qsa_decode_attn_worksteal_slots_agx(
                d_q.ptr, sp_q4, d_ids.ptr, d_steps.ptr, kCap, s, d_scratch.ptr, d_attn_got.ptr, 23, st);
            const int consumed_g = strata::agx::qsa_ws_gate_epilogue_pop_agx(prev_g);
            CK(cudaStreamEndCapture(st, &graph));
            CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            for (int rep = 0; rep < 3; ++rep) CK(cudaGraphLaunch(exec, st));
            CK(cudaStreamSynchronize(st));
            CK(cudaGraphExecDestroy(exec));
            CK(cudaGraphDestroy(graph));

            std::vector<uint8_t> h_xq_g;
            d_xq_got.download(h_xq_g);
            if (!ok_g || consumed_g != 23 || h_xq_g != h_xq_ref23 || !d_xq_got.check_canaries("s5c_graph")) {
                std::fprintf(stderr, "FAIL Suite 5c CUDA Graph replay (ok=%d consumed=%d/23)\n",
                             int(ok_g), consumed_g);
                restore_env();
                CK(cudaStreamDestroy(st));
                return false;
            }

            // Guard-site matrix: STRATA_QSA_WORKSTEAL_T32=1 + STRATA_DEC_QSA_GATE_EPILOGUE=1
            ws_set_env_var("STRATA_QSA_SPLITKV_WORKSTEAL", "0");
            ws_set_env_var("STRATA_QSA_WORKSTEAL_T32", "1");
            ws_set_env_var("STRATA_DEC_QSA_GATE_EPILOGUE", "1");
            ws_set_env_var("STRATA_WS_Q4_VEC_EPILOGUE", "0");
            strata::agx::reset_env_for_tests();
            strata::agx::qsa_ws_q4_vec_epilogue_reset_for_tests_agx();
            const bool yield_off = !strata::agx::try_qsa_decode_attn_worksteal_slots_agx(
                d_q.ptr, sp_q4, d_ids.ptr, d_steps.ptr, kCap, s, d_scratch.ptr, d_attn_got.ptr, 23, st);

            ws_set_env_var("STRATA_WS_Q4_VEC_EPILOGUE", "1");
            strata::agx::qsa_ws_q4_vec_epilogue_reset_for_tests_agx();
            const bool stay_off_16 = !strata::agx::try_qsa_decode_attn_worksteal_slots_agx(
                d_q.ptr, sp_q4, d_ids.ptr, d_steps.ptr, kCap, s, d_scratch.ptr, d_attn_got.ptr, 16, st);
            const bool active_on_23 = strata::agx::try_qsa_decode_attn_worksteal_slots_agx(
                d_q.ptr, sp_q4, d_ids.ptr, d_steps.ptr, kCap, s, d_scratch.ptr, d_attn_got.ptr, 23, st);
            CK(cudaStreamSynchronize(st));

            if (!yield_off || !stay_off_16 || !active_on_23) {
                std::fprintf(stderr, "FAIL Suite 5c guard matrix: yield_off=%d stay_off_16=%d active_on_23=%d\n",
                             int(yield_off), int(stay_off_16), int(active_on_23));
                restore_env();
                CK(cudaStreamDestroy(st));
                return false;
            }
            ws_set_env_var("STRATA_QSA_SPLITKV_WORKSTEAL", "1");
            ws_set_env_var("STRATA_QSA_WORKSTEAL_T32", "0");
            ws_set_env_var("STRATA_DEC_QSA_GATE_EPILOGUE", "0");
            strata::agx::reset_env_for_tests();
            checks_passed += 3;
        }
    }

    std::printf("  -> Suite 5a-5c: %d/%d checks PASS (0-ULP memcmp==0, 4xU16 Q4_0/K8V4/FP16, 8x epilogue, graph, guards)\n",
                checks_passed, checks_passed);

    // 5d: Cold-L2 Microbenchmark (Q4_0 worksteal + fwht + gate + q8_1 vs vectorized fused pipeline)
    if (run_bench) {
        std::printf("  [Suite 5d] Cold-L2 Q4_0 Worksteal+Epilogue Timing (width=512 / 2048):\n");
        std::printf("    %-16s | %10s | %10s | %8s\n", "Shape", "Base(us)", "VecEp(us)", "Speedup");
        std::printf("    -----------------+------------+------------+---------\n");

        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CK(cudaEventCreate(&ev0));
        CK(cudaEventCreate(&ev1));
        constexpr size_t kFlushU4 = (96u << 20) / sizeof(uint4);
        uint4* d_flush = nullptr;
        CK(cudaMalloc(&d_flush, kFlushU4 * sizeof(uint4)));

        constexpr int64_t kBenchCap = 2048;
        constexpr int kBenchPages = 512;
        const size_t kBenchPhys = static_cast<size_t>(kBenchPages) * static_cast<size_t>(kNKV) * static_cast<size_t>(s.page_size);
        GuardedBuf4K<uint8_t> d_bk, d_bv;
        GuardedBuf4K<int32_t> d_bpt;
        {
            std::vector<uint8_t> hk, hv;
            ws_fill_q4_pool_host(hk, kBenchPhys, rng);
            ws_fill_q4_pool_host(hv, kBenchPhys, rng);
            std::vector<int32_t> hpt(kBenchPages);
            for (int pg = 0; pg < kBenchPages; ++pg) hpt[pg] = pg;
            d_bk.alloc(hk.size()); d_bk.upload(hk);
            d_bv.alloc(hv.size()); d_bv.upload(hv);
            d_bpt.alloc(hpt.size()); d_bpt.upload(hpt);
        }
        const int64_t bsc_floats = static_cast<int64_t>(qsa_decode_attn_scratch_floats(kBenchCap, s));

        ws_set_env_var("STRATA_QSA_SPLITKV_WORKSTEAL", "1");
        ws_set_env_var("STRATA_BASE2_EX2_SFU", "0");
        strata::agx::reset_env_for_tests();

        for (int width : {512, 2048}) {
            for (int n_q : {12, 24, 32}) {
                std::vector<float> hq(static_cast<size_t>(n_q) * kNH * kHD, 0.1f);
                std::vector<float> hqf(static_cast<size_t>(n_q) * kNH * 2 * kHD, 0.2f);
                std::vector<int32_t> hids(static_cast<size_t>(n_q) * static_cast<size_t>(kBenchCap));
                std::vector<int32_t> hst(static_cast<size_t>(n_q) * kStepCount, 0);
                for (int r = 0; r < n_q; ++r) {
                    hst[static_cast<size_t>(r) * kStepCount + kStepPos] = width - 1;
                    hst[static_cast<size_t>(r) * kStepCount + kStepNKv] = width;
                    hst[static_cast<size_t>(r) * kStepCount + kStepNBid] = width / 4;
                    hst[static_cast<size_t>(r) * kStepCount + kStepWidth] = width;
                    for (int c = 0; c < kBenchCap; ++c) hids[static_cast<size_t>(r) * kBenchCap + c] = c;
                }
                GuardedBuf4K<float> dq, dqf, dsc, da, da32;
                GuardedBuf4K<int32_t> dids, dst;
                GuardedBuf4K<uint8_t> dxq;
                dq.alloc(hq.size()); dq.upload(hq);
                dqf.alloc(hqf.size()); dqf.upload(hqf);
                dids.alloc(hids.size()); dids.upload(hids);
                dst.alloc(hst.size()); dst.upload(hst);
                dsc.alloc(static_cast<size_t>(n_q) * static_cast<size_t>(bsc_floats));
                da.alloc(static_cast<size_t>(n_q) * kNH * kHD);
                da32.alloc(static_cast<size_t>(n_q) * kNH * kHD);
                dxq.alloc(static_cast<size_t>(n_q) * kNH * (kHD / 32) * kQ81BlkBytes);

                QsaAttnSlotPools sp{};
                for (int r = 0; r < n_q; ++r) {
                    sp.p[r].k_q4 = d_bk.ptr;
                    sp.p[r].v_q4 = d_bv.ptr;
                    sp.p[r].page_table = d_bpt.ptr;
                    sp.p[r].storage = strata::memory::KvFormat::Fp16;
                }

                auto bench_us = [&](auto&& fn) {
                    for (int w = 0; w < 3; ++w) fn();
                    CK(cudaStreamSynchronize(st));
                    std::vector<float> us_list;
                    for (int it = 0; it < 15; ++it) {
                        flush_l2_ep_kernel<<<static_cast<unsigned>((kFlushU4 + 255) / 256), 256, 0, st>>>(
                            d_flush, kFlushU4, static_cast<uint32_t>(it + 100));
                        CK(cudaEventRecord(ev0, st));
                        fn();
                        CK(cudaEventRecord(ev1, st));
                        CK(cudaEventSynchronize(ev1));
                        float ms = 0.0f;
                        CK(cudaEventElapsedTime(&ms, ev0, ev1));
                        us_list.push_back(ms * 1000.0f);
                    }
                    std::sort(us_list.begin(), us_list.end());
                    return us_list[us_list.size() / 2];
                };

                ws_set_env_var("STRATA_WS_Q4_VEC_EPILOGUE", "0");
                strata::agx::qsa_ws_q4_vec_epilogue_reset_for_tests_agx();
                const float base_us = bench_us([&]() {
                    (void) strata::agx::try_qsa_decode_attn_worksteal_slots_agx(
                        dq.ptr, sp, dids.ptr, dst.ptr, kBenchCap, s, dsc.ptr, da.ptr, n_q, st);
                    fwht256_inplace_cuda(da.ptr, static_cast<int64_t>(n_q) * kNH, st);
                    native_qsa_gate_apply(da.ptr, dqf.ptr, da32.ptr, n_q * kNH, kHD, st);
                    quantize_q8_1_upstream_chunked(da32.ptr, dxq.ptr, kNH * kHD, n_q, st);
                });

                ws_set_env_var("STRATA_WS_Q4_VEC_EPILOGUE", "1");
                strata::agx::qsa_ws_q4_vec_epilogue_reset_for_tests_agx();
                const float vecep_us = bench_us([&]() {
                    const auto pr = strata::agx::qsa_ws_gate_epilogue_push_agx(
                        da.ptr, dqf.ptr, dxq.ptr, st, n_q, kNH, kHD, true, false, true);
                    (void) strata::agx::try_qsa_decode_attn_worksteal_slots_agx(
                        dq.ptr, sp, dids.ptr, dst.ptr, kBenchCap, s, dsc.ptr, da.ptr, n_q, st);
                    (void) strata::agx::qsa_ws_gate_epilogue_pop_agx(pr);
                });

                char lbl[32];
                std::snprintf(lbl, sizeof(lbl), "nq=%2d w=%4d", n_q, width);
                std::printf("    %-16s | %7.2f us | %7.2f us | %6.2fx\n",
                            lbl, base_us, vecep_us, base_us / vecep_us);
            }
        }
        CK(cudaFree(d_flush));
        CK(cudaEventDestroy(ev0));
        CK(cudaEventDestroy(ev1));
    }

    restore_env();
    CK(cudaStreamDestroy(st));
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    bool run_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--no-bench") run_bench = false;
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("agx_qsa_dec_gate_epilogue_test: skipped (no CUDA device)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== agx_qsa_dec_gate_epilogue_test on %s (sm_%d%d) ===\n", prop.name, prop.major, prop.minor);

    bool ok = true;
    ok = test_suite1_real_upstream_memcmp0() && ok;
    ok = test_suite2_hook_multichunk_and_graph() && ok;
    ok = test_suite3_hygiene_racecheck_and_zs_guard() && ok;
    if (run_bench) {
        run_suite4_bench();
    } else {
        std::printf("\n[Suite 4] Skipped (--no-bench)\n");
    }
    ok = test_suite5_worksteal_vec4u16_and_fused_epilogue(run_bench) && ok;
    std::printf("\n=== agx_qsa_dec_gate_epilogue_test: %s ===\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
