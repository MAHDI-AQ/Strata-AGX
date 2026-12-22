// tests/cuda/r4_t16_handoff_parity.cu - Parity, boundary & CUDA-graph tests for Round-4 kernels:
//   1. bf16_gemv_fp32_mmvf_multi_aux for n_tok = 9..16 (0-ULP vs per-row bf16_gemv_fp32_mmvf)
//   2. router_gemv_and_plan_256x8 for n_tok = 9, 12, 16 (0-ULP logits/aux/ids/weights, exact plan,
//      partial d_active_S + row_off, zero-active chunk, and missing-expert plan_err)
//   3. Compressed inter-stage decode handoff (mode 1 BF16 2.00x, mode 2 Q8_0 3.76x):
//      pack/unpack, fused d_seq doorbell, BatchStepMeta active_S masking, publish/drop,
//      ping-pong u64 publish/consume, exact 0-ULP inj2_, NMSE < 1e-4, and CUDA graph capture/replay
//   4. Wide MTP kernels: copy_rows_gather_quad (n_slots = 6, 8) and mtp_select_wide_ctrl (n_slots = 6, 8)

#include "strata/agx/core/batch_meta.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_CUDA(expr)                                                                                   \
    do {                                                                                                   \
        const cudaError_t e_ = (expr);                                                                     \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
            return 1;                                                                                      \
        }                                                                                                  \
    } while (0)

namespace {

void set_env_var(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

#ifdef STRATA_Q4_OPT

bool fail_if(bool cond, const char* msg) {
    if (cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        return true;
    }
    return false;
}

inline uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline bool f32_bit_eq(float a, float b) {
    if (a == 0.0f && b == 0.0f) return true;
    return f32_bits(a) == f32_bits(b);
}

inline uint16_t f32_to_bf16_host(float v) {
    uint32_t u = f32_bits(v);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

int test_layout_invariants_host() {
    using strata::kernels::DecHandoffLayout;
    using strata::kernels::dec_handoff_layout;
    for (int64_t N : {2048ll, 2560ll}) {
        const int64_t HC = 4;
        const int64_t hb_bytes = ((HC + 1) * N + HC) * 4ll;
        const DecHandoffLayout l1 = dec_handoff_layout(N, HC, 1);
        const DecHandoffLayout l2 = dec_handoff_layout(N, HC, 2);
        if (fail_if(l1.row_bytes <= 0 || l1.row_bytes > hb_bytes || (l1.row_bytes & 15ll) != 0,
                    "BF16 DecHandoffLayout row_bytes alignment/bounds"))
            return 1;
        if (fail_if((l1.bo_off & 15ll) != 0 || (l1.inj_off & 15ll) != 0 || (l1.r_sc_off & 15ll) != 0,
                    "FP16 DecHandoffLayout field alignment"))
            return 1;
        if (fail_if(l2.row_bytes <= 0 || l2.row_bytes > hb_bytes || (l2.row_bytes & 15ll) != 0,
                    "Q8 DecHandoffLayout row_bytes alignment/bounds"))
            return 1;
        if (fail_if((l2.r_sc_off & 15ll) != 0 || (l2.bo_off & 15ll) != 0 ||
                        (l2.bo_sc_off & 15ll) != 0 || (l2.inj_off & 15ll) != 0,
                    "Q8 DecHandoffLayout field alignment"))
            return 1;
        if (N == 2048) {
            if (fail_if(l1.row_bytes != 20528, "N=2048 pow2-FP16 row_bytes must equal 20528")) return 1;
            if (fail_if(l2.row_bytes != 11536, "N=2048 Q8-f32scale row_bytes must equal 11536")) return 1;
        }
    }
    std::printf("  host DecHandoffLayout invariants (pow2-FP16=20528B, Q8=11536B): OK\n");
    return 0;
}

#if STRATA_VERIFY_MAX_T >= 16
int test_bf16_mmvf_multi_aux_t16(cudaStream_t st) {
    constexpr int64_t N_IN = 2048;
    constexpr int64_t N_OUT = 256;
    constexpr int64_t LDX = N_IN + 16;
    constexpr int64_t LDY = N_OUT + 16;
    constexpr int64_t LDY_AUX = 4;
    constexpr int MAX_T = 16;
    constexpr uint32_t kCanaryBits = 0x7FC01234u;
    float kCanary = 0.0f;
    std::memcpy(&kCanary, &kCanaryBits, sizeof(kCanary));

    std::mt19937 rng(0x4160001u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<float> h_x((size_t) (MAX_T + 1) * LDX, kCanary);
    std::vector<uint16_t> h_w((size_t) N_OUT * N_IN);
    std::vector<uint16_t> h_waux((size_t) N_IN);
    for (int t = 0; t < MAX_T; ++t) {
        for (int64_t i = 0; i < N_IN; ++i) h_x[(size_t) t * LDX + i] = nd(rng);
    }
    for (auto& v : h_w) v = f32_to_bf16_host(nd(rng) * 0.25f);
    for (auto& v : h_waux) v = f32_to_bf16_host(nd(rng) * 0.25f);

    float* d_x = nullptr;
    uint16_t* d_w = nullptr;
    uint16_t* d_waux = nullptr;
    float* d_y = nullptr;
    float* d_yaux = nullptr;
    float* d_y_ref = nullptr;
    float* d_yaux_ref = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_waux, h_waux.size() * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_y, (size_t) (MAX_T + 1) * LDY * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_yaux, (size_t) (MAX_T + 1) * LDY_AUX * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_ref, (size_t) MAX_T * LDY * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_yaux_ref, (size_t) MAX_T * LDY_AUX * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_waux, h_waux.data(), h_waux.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    // Per-row 0-ULP reference via single-token bf16_gemv_fp32_mmvf.
    for (int t = 0; t < MAX_T; ++t) {
        strata::kernels::bf16_gemv_fp32_mmvf(d_x + (size_t) t * LDX, d_w, d_y_ref + (size_t) t * LDY, N_IN, N_OUT, st);
        strata::kernels::bf16_gemv_fp32_mmvf(d_x + (size_t) t * LDX, d_waux, d_yaux_ref + (size_t) t * LDY_AUX, N_IN, 1,
                                             st);
    }
    CHECK_CUDA(cudaStreamSynchronize(st));
    std::vector<float> h_y_ref((size_t) MAX_T * LDY);
    std::vector<float> h_yaux_ref((size_t) MAX_T * LDY_AUX);
    CHECK_CUDA(cudaMemcpy(h_y_ref.data(), d_y_ref, h_y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_yaux_ref.data(), d_yaux_ref, h_yaux_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<float> h_y_init((size_t) (MAX_T + 1) * LDY, kCanary);
    std::vector<float> h_yaux_init((size_t) (MAX_T + 1) * LDY_AUX, kCanary);
    std::vector<float> h_y(h_y_init.size());
    std::vector<float> h_yaux(h_yaux_init.size());

    int rc = 0;
    for (int n_tok : {9, 10, 12, 14, 16}) {
        CHECK_CUDA(cudaMemcpy(d_y, h_y_init.data(), h_y_init.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_yaux, h_yaux_init.data(), h_yaux_init.size() * sizeof(float), cudaMemcpyHostToDevice));
        const bool ok = strata::kernels::bf16_gemv_fp32_mmvf_multi_aux(
            d_x, LDX, d_w, d_y, LDY, N_IN, N_OUT, n_tok, d_waux, d_yaux, LDY_AUX, st);
        if (fail_if(!ok, "bf16_gemv_fp32_mmvf_multi_aux must return true for n_tok=9..16")) {
            rc = 1;
            break;
        }
        CHECK_CUDA(cudaStreamSynchronize(st));
        CHECK_CUDA(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_yaux.data(), d_yaux, h_yaux.size() * sizeof(float), cudaMemcpyDeviceToHost));

        for (int t = 0; t < n_tok && rc == 0; ++t) {
            for (int64_t j = 0; j < N_OUT; ++j) {
                if (!f32_bit_eq(h_y[(size_t) t * LDY + j], h_y_ref[(size_t) t * LDY + j])) {
                    std::fprintf(stderr, "FAIL: mmvf_multi_aux y mismatch n_tok=%d t=%d j=%lld got=%g ref=%g\n",
                                 n_tok, t, (long long) j, h_y[(size_t) t * LDY + j], h_y_ref[(size_t) t * LDY + j]);
                    rc = 1;
                    break;
                }
            }
            for (int64_t j = N_OUT; j < LDY && rc == 0; ++j) {
                if (f32_bits(h_y[(size_t) t * LDY + j]) != kCanaryBits) {
                    std::fprintf(stderr, "FAIL: mmvf_multi_aux y padding clobbered n_tok=%d t=%d j=%lld\n",
                                 n_tok, t, (long long) j);
                    rc = 1;
                    break;
                }
            }
            if (rc == 0 && !f32_bit_eq(h_yaux[(size_t) t * LDY_AUX], h_yaux_ref[(size_t) t * LDY_AUX])) {
                std::fprintf(stderr, "FAIL: mmvf_multi_aux y_aux mismatch n_tok=%d t=%d got=%g ref=%g\n",
                             n_tok, t, h_yaux[(size_t) t * LDY_AUX], h_yaux_ref[(size_t) t * LDY_AUX]);
                rc = 1;
            }
        }
        // Check tail canary row n_tok is untouched.
        if (rc == 0 && f32_bits(h_y[(size_t) n_tok * LDY]) != kCanaryBits) {
            std::fprintf(stderr, "FAIL: mmvf_multi_aux OOB write past n_tok=%d\n", n_tok);
            rc = 1;
        }
        if (rc == 0 && f32_bits(h_yaux[(size_t) n_tok * LDY_AUX]) != kCanaryBits) {
            std::fprintf(stderr, "FAIL: mmvf_multi_aux y_aux OOB write past n_tok=%d\n", n_tok);
            rc = 1;
        }
        if (rc != 0) break;
    }

    cudaFree(d_x);
    cudaFree(d_w);
    cudaFree(d_waux);
    cudaFree(d_y);
    cudaFree(d_yaux);
    cudaFree(d_y_ref);
    cudaFree(d_yaux_ref);
    if (rc == 0) std::printf("  bf16_gemv_fp32_mmvf_multi_aux (n_tok=9,10,12,14,16, 0-ULP): OK\n");
    return rc;
}

struct PlanOracle {
    int32_t groups = 0;
    int32_t entries = 0;
    std::vector<int32_t> start;
    std::vector<int32_t> dst;
    std::vector<int32_t> tok;
    std::vector<uint64_t> ptr;
};

PlanOracle build_resident_plan_oracle(const int32_t* ids, int active_rows, int K, const int32_t* res_layer,
                                      uint64_t cache_base, const uint64_t* slot_off) {
    PlanOracle out;
    const int n = active_rows * K;
    out.dst.resize((size_t) n);
    out.tok.resize((size_t) n);
    std::vector<int> first(n, 0), rank(n, 0), size(n, 0);
    for (int i = 0; i < n; ++i) {
        int f = i, r = 0, sz = 0;
        for (int j = 0; j < n; ++j) {
            if (ids[j] == ids[i]) {
                if (j < f) f = j;
                if (j < i) ++r;
                ++sz;
            }
        }
        first[i] = f;
        rank[i] = r;
        size[i] = sz;
    }
    int gcnt = 0;
    for (int i = 0; i < n; ++i)
        if (first[i] == i) ++gcnt;
    out.groups = gcnt;
    out.entries = n;
    out.start.resize((size_t) gcnt + 1);
    out.ptr.resize((size_t) gcnt);
    for (int i = 0; i < n; ++i) {
        int grp = 0, gstart = 0;
        for (int j = 0; j < first[i]; ++j) {
            if (first[j] == j) {
                ++grp;
                gstart += size[j];
            }
        }
        if (i == first[i]) {
            out.start[(size_t) grp] = gstart;
            out.ptr[(size_t) grp] = cache_base + slot_off[res_layer[ids[i]]];
        }
        out.dst[(size_t) (gstart + rank[i])] = i;
        out.tok[(size_t) (gstart + rank[i])] = i / K;
    }
    out.start[(size_t) gcnt] = n;
    return out;
}

int test_router_gemv_and_plan_t16(cudaStream_t st) {
    if (!strata::kernels::router_gemv_and_plan_256x8_enabled()) {
        std::printf("  router_gemv_and_plan_256x8 skipped (unsupported arch or STRATA_ROUTER_FUSED=0)\n");
        return 0;
    }
    constexpr int64_t N = 2048;
    constexpr int64_t NE = 256;
    constexpr int K = 8;
    constexpr int64_t LDX = N + 16;
    constexpr int64_t LDY = NE;
    constexpr int64_t LDY_AUX = 4;
    constexpr int MAX_T = 16;
    constexpr long long CAPX = 128;
    const long long ptr_off = ((4 + (CAPX + 1) + 2 * CAPX) + 1) & ~1ll;
    const long long plan_words = ptr_off + 4 * CAPX + CAPX + 16;

    std::mt19937 rng(0x4160002u);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    std::vector<float> h_x((size_t) MAX_T * LDX, 0.0f);
    std::vector<uint16_t> h_w((size_t) NE * N);
    std::vector<uint16_t> h_waux((size_t) N);
    for (int t = 0; t < MAX_T; ++t) {
        for (int64_t i = 0; i < N; ++i) h_x[(size_t) t * LDX + i] = nd(rng);
    }
    for (auto& v : h_w) v = f32_to_bf16_host(nd(rng) * 0.25f);
    for (auto& v : h_waux) v = f32_to_bf16_host(nd(rng) * 0.25f);

    std::vector<int32_t> h_res((size_t) NE);
    std::vector<unsigned long long> h_slot_off((size_t) NE);
    for (int e = 0; e < NE; ++e) {
        h_res[(size_t) e] = (e * 17 + 5) % NE;
        h_slot_off[(size_t) e] = (unsigned long long) e * 4096ull;
    }

    float *d_x = nullptr, *d_logits = nullptr, *d_logits_ref = nullptr, *d_yaux = nullptr, *d_yaux_ref = nullptr;
    uint16_t *d_w = nullptr, *d_waux = nullptr;
    int32_t *d_ids = nullptr, *d_ids_ref = nullptr, *d_res = nullptr, *d_plan = nullptr, *d_plan_ref = nullptr,
            *d_active_S = nullptr;
    float *d_wts = nullptr, *d_wts_ref = nullptr;
    unsigned long long* d_slot_off = nullptr;
    uint32_t *d_plan_err = nullptr, *d_plan_err_ref = nullptr, *d_ctr = nullptr;
    const uint8_t* fake_cache = reinterpret_cast<const uint8_t*>(0x10000000ull);

    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_waux, h_waux.size() * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_logits, (size_t) MAX_T * LDY * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_logits_ref, (size_t) MAX_T * LDY * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_yaux, (size_t) MAX_T * LDY_AUX * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_yaux_ref, (size_t) MAX_T * LDY_AUX * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids, (size_t) MAX_T * K * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ids_ref, (size_t) MAX_T * K * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_wts, (size_t) MAX_T * K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_wts_ref, (size_t) MAX_T * K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_res, (size_t) NE * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_slot_off, (size_t) NE * sizeof(unsigned long long)));
    CHECK_CUDA(cudaMalloc(&d_plan, (size_t) plan_words * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_plan_ref, (size_t) plan_words * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_active_S, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_plan_err, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_plan_err_ref, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_ctr, sizeof(uint32_t)));

    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_waux, h_waux.data(), h_waux.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_res, h_res.data(), h_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_slot_off, h_slot_off.data(), h_slot_off.size() * sizeof(unsigned long long),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_ctr, 0, sizeof(uint32_t)));

    for (int t = 0; t < MAX_T; ++t) {
        strata::kernels::bf16_gemv_fp32_mmvf(d_x + (size_t) t * LDX, d_w, d_logits_ref + (size_t) t * LDY, N, NE, st);
        strata::kernels::bf16_gemv_fp32_mmvf(d_x + (size_t) t * LDX, d_waux, d_yaux_ref + (size_t) t * LDY_AUX, N, 1,
                                             st);
    }
    CHECK_CUDA(cudaStreamSynchronize(st));
    std::vector<float> h_logits_ref((size_t) MAX_T * LDY);
    std::vector<float> h_yaux_ref((size_t) MAX_T * LDY_AUX);
    CHECK_CUDA(cudaMemcpy(h_logits_ref.data(), d_logits_ref, h_logits_ref.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_yaux_ref.data(), d_yaux_ref, h_yaux_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

    int rc = 0;
    const bool have_rap = strata::kernels::route_and_plan_256x8_supported();

    struct Case {
        int n_tok;
        bool do_plan;
        int active_S;  // <0 means nullptr (all n_tok active)
        int row_off;
        bool miss_expert;
    };
    const std::vector<Case> cases = {
        {9, false, -1, 0, false},
        {9, true, -1, 0, false},
        {12, true, -1, 0, false},
        {16, true, -1, 0, false},
        {16, true, 11, 0, false},
        {12, true, 10, 4, false},
        {12, true, 4, 4, false},
        {12, true, -1, 0, true},
    };

    for (const Case& c : cases) {
        std::vector<int32_t> res_cur = h_res;
        if (c.miss_expert) {
            // Find the top expert of row 0 from reference logits and mark it non-resident (-1).
            int best_e = 0;
            float best_v = h_logits_ref[0];
            for (int e = 1; e < NE; ++e) {
                if (h_logits_ref[(size_t) e] > best_v) {
                    best_v = h_logits_ref[(size_t) e];
                    best_e = e;
                }
            }
            res_cur[(size_t) best_e] = -1;
        }
        CHECK_CUDA(cudaMemcpy(d_res, res_cur.data(), res_cur.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_logits, 0x7F, (size_t) MAX_T * LDY * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_yaux, 0x7F, (size_t) MAX_T * LDY_AUX * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_ids, 0xFF, (size_t) MAX_T * K * sizeof(int32_t)));
        CHECK_CUDA(cudaMemset(d_wts, 0, (size_t) MAX_T * K * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_plan, 0x55, (size_t) plan_words * sizeof(int32_t)));
        CHECK_CUDA(cudaMemset(d_plan_err, 0, sizeof(uint32_t)));

        const int32_t* act_ptr = nullptr;
        if (c.active_S >= 0) {
            CHECK_CUDA(cudaMemcpy(d_active_S, &c.active_S, sizeof(int32_t), cudaMemcpyHostToDevice));
            act_ptr = d_active_S;
        }

        const bool ok = strata::kernels::router_gemv_and_plan_256x8(
            d_x, LDX, d_w, d_logits, LDY, d_waux, d_yaux, LDY_AUX, d_ids, d_wts, c.n_tok, c.do_plan,
            d_res, fake_cache, d_slot_off, 0, d_plan, CAPX, d_plan_err, d_ctr, st, act_ptr, c.row_off);
        if (fail_if(!ok, "router_gemv_and_plan_256x8 returned false for T=9..16")) {
            rc = 1;
            break;
        }
        CHECK_CUDA(cudaStreamSynchronize(st));

        uint32_t h_ctr = 999, h_perr = 999;
        CHECK_CUDA(cudaMemcpy(&h_ctr, d_ctr, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_perr, d_plan_err, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (fail_if(h_ctr != 0, "router_gemv_and_plan_256x8 failed to reset arrival counter to 0")) {
            rc = 1;
            break;
        }

        std::vector<float> h_logits((size_t) c.n_tok * LDY);
        std::vector<float> h_yaux((size_t) c.n_tok * LDY_AUX);
        std::vector<int32_t> h_ids((size_t) c.n_tok * K);
        std::vector<float> h_wts((size_t) c.n_tok * K);
        std::vector<int32_t> h_plan((size_t) plan_words);
        CHECK_CUDA(cudaMemcpy(h_logits.data(), d_logits, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_yaux.data(), d_yaux, h_yaux.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_wts.data(), d_wts, h_wts.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_plan.data(), d_plan, h_plan.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

        // 0-ULP logits & aux check for all n_tok rows.
        for (int t = 0; t < c.n_tok && rc == 0; ++t) {
            for (int e = 0; e < NE; ++e) {
                if (!f32_bit_eq(h_logits[(size_t) t * LDY + e], h_logits_ref[(size_t) t * LDY + e])) {
                    std::fprintf(stderr, "FAIL: router logits mismatch T=%d t=%d e=%d got=%g ref=%g\n",
                                 c.n_tok, t, e, h_logits[(size_t) t * LDY + e], h_logits_ref[(size_t) t * LDY + e]);
                    rc = 1;
                    break;
                }
            }
            if (rc == 0 && !f32_bit_eq(h_yaux[(size_t) t * LDY_AUX], h_yaux_ref[(size_t) t * LDY_AUX])) {
                std::fprintf(stderr, "FAIL: router aux mismatch T=%d t=%d got=%g ref=%g\n",
                             c.n_tok, t, h_yaux[(size_t) t * LDY_AUX], h_yaux_ref[(size_t) t * LDY_AUX]);
                rc = 1;
            }
        }
        if (rc != 0) break;

        // Cross-check routing ids & weights against route_and_plan_256x8 (if supported) + host top-8 oracle.
        if (have_rap && !c.miss_expert) {
            CHECK_CUDA(cudaMemset(d_plan_err_ref, 0, sizeof(uint32_t)));
            strata::kernels::route_and_plan_256x8(d_logits_ref, d_ids_ref, d_wts_ref, c.n_tok, d_res, fake_cache,
                                                  d_slot_off, 0, d_plan_ref, CAPX, st, d_plan_err_ref, act_ptr,
                                                  c.row_off);
            CHECK_CUDA(cudaStreamSynchronize(st));
            std::vector<int32_t> h_ids_ref((size_t) c.n_tok * K);
            std::vector<float> h_wts_ref((size_t) c.n_tok * K);
            CHECK_CUDA(cudaMemcpy(h_ids_ref.data(), d_ids_ref, h_ids_ref.size() * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_wts_ref.data(), d_wts_ref, h_wts_ref.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            for (int i = 0; i < c.n_tok * K && rc == 0; ++i) {
                if (h_ids[(size_t) i] != h_ids_ref[(size_t) i] ||
                    std::fabs(h_wts[(size_t) i] - h_wts_ref[(size_t) i]) > 1e-6f) {
                    std::fprintf(stderr, "FAIL: router top-8 mismatch T=%d idx=%d id=(%d vs %d) wt=(%g vs %g)\n",
                                 c.n_tok, i, h_ids[(size_t) i], h_ids_ref[(size_t) i],
                                 h_wts[(size_t) i], h_wts_ref[(size_t) i]);
                    rc = 1;
                }
            }
        }
        if (rc != 0) break;

        if (c.do_plan) {
            if (c.miss_expert) {
                if (fail_if(h_perr != 1 || h_plan[0] != 0 || h_plan[1] != 0 || h_plan[2] != 0,
                            "missing expert must set plan_err=1 and zero plan counts")) {
                    rc = 1;
                    break;
                }
            } else {
                const int active_rows =
                    c.active_S < 0 ? c.n_tok : std::max(0, std::min(c.n_tok, c.active_S - c.row_off));
                if (fail_if(h_perr != 0, "all-resident router plan must leave plan_err=0")) {
                    rc = 1;
                    break;
                }
                const PlanOracle oracle = build_resident_plan_oracle(
                    h_ids.data(), active_rows, K, res_cur.data(),
                    reinterpret_cast<uint64_t>(fake_cache), reinterpret_cast<const uint64_t*>(h_slot_off.data()));
                if (h_plan[0] != oracle.groups || h_plan[1] != oracle.entries || h_plan[2] != 0) {
                    std::fprintf(stderr, "FAIL: plan counts T=%d act=%d got=(%d,%d,%d) exp=(%d,%d,0)\n",
                                 c.n_tok, active_rows, h_plan[0], h_plan[1], h_plan[2], oracle.groups, oracle.entries);
                    rc = 1;
                    break;
                }
                const int32_t* p_start = h_plan.data() + 4;
                const int32_t* p_dst = p_start + CAPX + 1;
                const int32_t* p_tok = p_dst + CAPX;
                const uint64_t* p_ptr = reinterpret_cast<const uint64_t*>(h_plan.data() + ptr_off);
                const int32_t* p_start2 = h_plan.data() + ptr_off + 4 * CAPX;
                if (p_start[oracle.groups] != oracle.entries || p_start2[0] != oracle.entries) {
                    std::fprintf(stderr, "FAIL: plan sentinel start/start2 mismatch T=%d act=%d\n",
                                 c.n_tok, active_rows);
                    rc = 1;
                    break;
                }
                for (int g = 0; g < oracle.groups && rc == 0; ++g) {
                    if (p_start[g] != oracle.start[(size_t) g] || p_ptr[g] != oracle.ptr[(size_t) g]) {
                        std::fprintf(stderr, "FAIL: plan group %d mismatch T=%d act=%d\n", g, c.n_tok, active_rows);
                        rc = 1;
                    }
                }
                for (int e = 0; e < oracle.entries && rc == 0; ++e) {
                    if (p_dst[e] != oracle.dst[(size_t) e] || p_tok[e] != oracle.tok[(size_t) e]) {
                        std::fprintf(stderr, "FAIL: plan entry %d mismatch T=%d act=%d\n", e, c.n_tok, active_rows);
                        rc = 1;
                    }
                }
            }
        }
        if (rc != 0) break;
    }

    cudaFree(d_x);
    cudaFree(d_w);
    cudaFree(d_waux);
    cudaFree(d_logits);
    cudaFree(d_logits_ref);
    cudaFree(d_yaux);
    cudaFree(d_yaux_ref);
    cudaFree(d_ids);
    cudaFree(d_ids_ref);
    cudaFree(d_wts);
    cudaFree(d_wts_ref);
    cudaFree(d_res);
    cudaFree(d_slot_off);
    cudaFree(d_plan);
    cudaFree(d_plan_ref);
    cudaFree(d_active_S);
    cudaFree(d_plan_err);
    cudaFree(d_plan_err_ref);
    cudaFree(d_ctr);
    if (rc == 0) std::printf("  router_gemv_and_plan_256x8 (T=9,12,16, d_active_S, row_off, plan_err): OK\n");
    return rc;
}
#endif  // STRATA_VERIFY_MAX_T >= 16

double compute_nmse(const float* got, const float* ref, size_t n, bool& has_nonfinite) {
    double err2 = 0.0, ref2 = 0.0;
    has_nonfinite = false;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) {
            has_nonfinite = true;
            return 1e9;
        }
        const double d = (double) got[i] - (double) ref[i];
        err2 += d * d;
        ref2 += (double) ref[i] * (double) ref[i];
    }
    return ref2 > 0.0 ? (err2 / ref2) : err2;
}

int test_compressed_handoff(cudaStream_t st) {
    using namespace strata::kernels;
    constexpr int64_t N = 2048;
    constexpr int64_t HC = 4;
    constexpr int64_t HB = (HC + 1) * N + HC;  // 10244 floats = 40976 B/row
    constexpr int MAX_ROWS = 24;               // supports hrow0 up to 6 + T up to 16 + guard rows
    constexpr uint32_t kPoison = 0xDEADBEEFu;

    std::mt19937 rng(0x4160003u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);

    const int64_t R_elems = HC * N;
    const int64_t bo_elems = N;
    const int64_t inj_elems = HC;

    std::vector<float> h_R((size_t) 16 * R_elems);
    std::vector<float> h_bo((size_t) 16 * bo_elems);
    std::vector<float> h_inj((size_t) 16 * inj_elems);
    for (size_t i = 0; i < h_R.size(); ++i) h_R[i] = nd(rng) * (ud(rng) < 0.02f ? 10.0f : 1.0f);
    for (size_t i = 0; i < h_bo.size(); ++i) h_bo[i] = nd(rng) * (ud(rng) < 0.02f ? 8.0f : 1.0f);
    for (size_t i = 0; i < h_inj.size(); ++i) h_inj[i] = nd(rng);
    // Explicit all-zero 32-element block in row 0 R and bo to stress Q8_0 amax == 0 edge case.
    for (int i = 64; i < 96; ++i) {
        h_R[(size_t) i] = 0.0f;
        h_bo[(size_t) i] = 0.0f;
    }

    float *d_R_in = nullptr, *d_bo_in = nullptr, *d_inj_in = nullptr;
    float *d_R_out = nullptr, *d_bo_out = nullptr, *d_inj_out = nullptr;
    uint32_t *d_hand0 = nullptr, *d_hand1 = nullptr;
    uint32_t *d_seq = nullptr, *d_counter = nullptr, *d_flag32 = nullptr, *d_drop = nullptr;
    uint64_t *d_flag64 = nullptr, *d_pub_seq = nullptr;
    BatchStepMeta* d_meta = nullptr;

    CHECK_CUDA(cudaMalloc(&d_R_in, h_R.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_bo_in, h_bo.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_inj_in, h_inj.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_R_out, h_R.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_bo_out, h_bo.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_inj_out, h_inj.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_hand0, (size_t) MAX_ROWS * HB * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_hand1, (size_t) MAX_ROWS * HB * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_seq, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_counter, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_flag32, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_drop, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_flag64, sizeof(uint64_t)));
    CHECK_CUDA(cudaMalloc(&d_pub_seq, sizeof(uint64_t)));
    CHECK_CUDA(cudaMalloc(&d_meta, sizeof(BatchStepMeta)));

    CHECK_CUDA(cudaMemcpy(d_R_in, h_R.data(), h_R.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_bo_in, h_bo.data(), h_bo.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_inj_in, h_inj.data(), h_inj.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<uint32_t> h_poison((size_t) MAX_ROWS * HB, kPoison);
    std::vector<uint32_t> h_hand_chk(h_poison.size());
    std::vector<float> h_R_out(h_R.size()), h_bo_out(h_bo.size()), h_inj_out(h_inj.size());

    auto verify_rows = [&](int mode, const char* tag, int n_rows, double nmse_lim = -1.0) -> int {
        CHECK_CUDA(cudaMemcpy(h_R_out.data(), d_R_out, (size_t) n_rows * R_elems * sizeof(float),
                              cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_bo_out.data(), d_bo_out, (size_t) n_rows * bo_elems * sizeof(float),
                              cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_inj_out.data(), d_inj_out, (size_t) n_rows * inj_elems * sizeof(float),
                              cudaMemcpyDeviceToHost));
        for (int64_t i = 0; i < (int64_t) n_rows * inj_elems; ++i) {
            if (f32_bits(h_inj_out[(size_t) i]) != f32_bits(h_inj[(size_t) i])) {
                std::fprintf(stderr, "FAIL: [%s mode=%d] inj2 not 0-ULP at %lld\n", tag, mode, (long long) i);
                return 1;
            }
        }
        for (int i = 64; i < 96; ++i) {
            if (h_R_out[(size_t) i] != 0.0f || h_bo_out[(size_t) i] != 0.0f) {
                std::fprintf(stderr, "FAIL: [%s mode=%d] zero block not exact 0.0f at %d\n", tag, mode, i);
                return 1;
            }
        }
        bool nf_r = false, nf_b = false;
        const double nmse_r = compute_nmse(h_R_out.data(), h_R.data(), (size_t) n_rows * R_elems, nf_r);
        const double nmse_b = compute_nmse(h_bo_out.data(), h_bo.data(), (size_t) n_rows * bo_elems, nf_b);
        // Mode 1 (pow2-FP16 e5m10): ~2.5e-8 NMSE -> strict 1e-6 bound.
        // Mode 2 (Block-32 Q8_0): ~2.5e-5 Gaussian, ~1.05e-4 under 2% 10x outliers -> strict 2e-4 bound.
        const double lim = (nmse_lim > 0.0) ? nmse_lim : (mode == 1 ? 1e-6 : 2e-4);
        if (nf_r || nf_b || nmse_r >= lim || nmse_b >= lim) {
            std::fprintf(stderr, "FAIL: [%s mode=%d] NMSE too high R=%g bo=%g (limit=%g)\n", tag, mode, nmse_r, nmse_b,
                         lim);
            return 1;
        }
        return 0;
    };

    int rc = 0;
    for (int mode : {1, 2}) {
        // 3a. Direct pack + unpack for T in {1, 8, 12, 16} with hrow0 in {0, 3}, checking poison guards.
        for (int hrow0 : {0, 3}) {
            for (int T : {1, 8, 12, 16}) {
                CHECK_CUDA(cudaMemcpy(d_hand0, h_poison.data(), h_poison.size() * sizeof(uint32_t),
                                      cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemset(d_R_out, 0xA5, h_R.size() * sizeof(float)));
                CHECK_CUDA(cudaMemset(d_bo_out, 0xA5, h_bo.size() * sizeof(float)));
                CHECK_CUDA(cudaMemset(d_inj_out, 0xA5, h_inj.size() * sizeof(float)));

                handoff_pack_compressed(d_hand0, HB, hrow0, T, N, HC, mode, d_R_in, d_bo_in, d_inj_in, nullptr,
                                        nullptr, st);
                handoff_unpack_compressed(d_hand0, HB, hrow0, T, N, HC, mode, d_R_out, d_bo_out, d_inj_out, nullptr,
                                          st);
                CHECK_CUDA(cudaStreamSynchronize(st));

                if (verify_rows(mode, "pack/unpack", T) != 0) {
                    rc = 1;
                    break;
                }
                // Check guard rows before hrow0 and after hrow0 + T were untouched.
                CHECK_CUDA(cudaMemcpy(h_hand_chk.data(), d_hand0, h_hand_chk.size() * sizeof(uint32_t),
                                      cudaMemcpyDeviceToHost));
                for (int r = 0; r < hrow0; ++r) {
                    if (h_hand_chk[(size_t) r * HB] != kPoison) {
                        std::fprintf(stderr, "FAIL: [mode=%d] OOB write before hrow0=%d at row %d\n", mode, hrow0, r);
                        rc = 1;
                        break;
                    }
                }
                if (rc == 0 && h_hand_chk[(size_t) (hrow0 + T) * HB] != kPoison) {
                    std::fprintf(stderr, "FAIL: [mode=%d] OOB write after hrow0+T=%d\n", mode, hrow0 + T);
                    rc = 1;
                }
                if (rc != 0) break;
            }
            if (rc != 0) break;
        }
        if (rc != 0) break;

        // 3b. Collapsed BatchStepMeta (hbase=2, active_S=7 on n_rows=12) + fused d_seq doorbell increment.
        {
            BatchStepMeta m{};
            m.hbase = 2;
            m.active_S = 7;
            m.cap_S = 12;
            CHECK_CUDA(cudaMemcpy(d_meta, &m, sizeof(m), cudaMemcpyHostToDevice));
            uint32_t seq0 = 17u;
            CHECK_CUDA(cudaMemcpy(d_seq, &seq0, sizeof(uint32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_hand0, h_poison.data(), h_poison.size() * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice));
            std::vector<float> sentinel_R(h_R.size(), -777.25f);
            CHECK_CUDA(cudaMemcpy(d_R_out, sentinel_R.data(), sentinel_R.size() * sizeof(float),
                                  cudaMemcpyHostToDevice));

            handoff_pack_compressed(d_hand0, HB, 0, 12, N, HC, mode, d_R_in, d_bo_in, d_inj_in, d_meta, d_seq, st);
            handoff_unpack_compressed(d_hand0, HB, 0, 12, N, HC, mode, d_R_out, d_bo_out, d_inj_out, d_meta, st);
            CHECK_CUDA(cudaStreamSynchronize(st));

            uint32_t seq1 = 0;
            CHECK_CUDA(cudaMemcpy(&seq1, d_seq, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (fail_if(seq1 != seq0 + 1u, "fused d_seq doorbell did not increment by +1")) {
                rc = 1;
                break;
            }
            if (verify_rows(mode, "meta+d_seq", 7) != 0) {
                rc = 1;
                break;
            }
            // Inactive row 7 in d_R_out must remain untouched sentinel.
            float chk_inactive = 0.0f;
            CHECK_CUDA(cudaMemcpy(&chk_inactive, d_R_out + (size_t) 7 * R_elems, sizeof(float),
                                  cudaMemcpyDeviceToHost));
            if (fail_if(chk_inactive != -777.25f, "inactive row >= active_S was overwritten by unpack")) {
                rc = 1;
                break;
            }
        }

        // 3c. handoff_publish_compressed (normal + drop=1).
        for (uint32_t drop_val : {0u, 1u}) {
            uint32_t zero = 0u;
            CHECK_CUDA(cudaMemcpy(d_counter, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_flag32, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_drop, &drop_val, sizeof(uint32_t), cudaMemcpyHostToDevice));
            handoff_publish_compressed(d_hand0, HB, 1, 12, N, HC, mode, d_R_in, d_bo_in, d_inj_in, d_counter,
                                       d_flag32, st, drop_val ? d_drop : nullptr);
            handoff_unpack_compressed(d_hand0, HB, 1, 12, N, HC, mode, d_R_out, d_bo_out, d_inj_out, nullptr, st);
            CHECK_CUDA(cudaStreamSynchronize(st));
            uint32_t h_ctr = 99, h_flg = 99;
            CHECK_CUDA(cudaMemcpy(&h_ctr, d_counter, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(&h_flg, d_flag32, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (fail_if(h_ctr != 0 || h_flg != (drop_val ? 0u : 1u),
                        "handoff_publish_compressed counter/flag contract")) {
                rc = 1;
                break;
            }
            if (verify_rows(mode, "publish", 12) != 0) {
                rc = 1;
                break;
            }
        }
        if (rc != 0) break;

        // 3d. handoff_publish_u64_compressed + handoff_consume_u64_compressed (even & odd ping-pong banks).
        for (uint64_t pseq : {42ull, 43ull}) {
            uint32_t zero32 = 0u;
            uint64_t zero64 = 0ull;
            CHECK_CUDA(cudaMemcpy(d_counter, &zero32, sizeof(uint32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_flag64, &zero64, sizeof(uint64_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_pub_seq, &pseq, sizeof(uint64_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_hand0, h_poison.data(), h_poison.size() * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_hand1, h_poison.data(), h_poison.size() * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice));

            handoff_publish_u64_compressed(d_hand0, d_hand1, HB, 2, 12, N, HC, mode, d_R_in, d_bo_in, d_inj_in,
                                           d_counter, d_flag64, d_pub_seq, st, nullptr);
            handoff_consume_u64_compressed(d_hand0, d_hand1, HB, 2, 12, N, HC, mode, d_R_out, d_bo_out, d_inj_out,
                                           d_pub_seq, st);
            CHECK_CUDA(cudaStreamSynchronize(st));

            uint32_t h_ctr = 99;
            uint64_t h_flg = 0;
            CHECK_CUDA(cudaMemcpy(&h_ctr, d_counter, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(&h_flg, d_flag64, sizeof(uint64_t), cudaMemcpyDeviceToHost));
            if (fail_if(h_ctr != 0 || h_flg != pseq, "handoff_publish_u64_compressed counter/flag mismatch")) {
                rc = 1;
                break;
            }
            // Unused ping-pong bank must remain poisoned.
            uint32_t unused_word = 0;
            CHECK_CUDA(cudaMemcpy(&unused_word, ((pseq & 1ull) ? d_hand0 : d_hand1) + (size_t) 2 * HB,
                                  sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (fail_if(unused_word != kPoison, "handoff_publish_u64_compressed wrote wrong ping-pong bank")) {
                rc = 1;
                break;
            }
            if (verify_rows(mode, "u64_pingpong", 12) != 0) {
                rc = 1;
                break;
            }
        }
        if (rc != 0) break;

        // 3e. CUDA Graph capture + replay x2 with mutated inputs.
        {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            handoff_pack_compressed(d_hand0, HB, 0, 12, N, HC, mode, d_R_in, d_bo_in, d_inj_in, nullptr, d_seq, st);
            handoff_unpack_compressed(d_hand0, HB, 0, 12, N, HC, mode, d_R_out, d_bo_out, d_inj_out, nullptr, st);
            CHECK_CUDA(cudaStreamEndCapture(st, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);

            uint32_t seq_start = 100u;
            CHECK_CUDA(cudaMemcpy(d_seq, &seq_start, sizeof(uint32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaGraphLaunch(exec, st));
            CHECK_CUDA(cudaStreamSynchronize(st));
            if (verify_rows(mode, "graph_replay1", 12) != 0) rc = 1;

            if (rc == 0) {
                // Negate inputs and replay captured graph to prove replay reads fresh memory.
                std::vector<float> h_R_neg(h_R.size()), h_bo_neg(h_bo.size()), h_inj_neg(h_inj.size());
                for (size_t i = 0; i < h_R.size(); ++i) h_R_neg[i] = -h_R[i];
                for (size_t i = 0; i < h_bo.size(); ++i) h_bo_neg[i] = -h_bo[i];
                for (size_t i = 0; i < h_inj.size(); ++i) h_inj_neg[i] = -h_inj[i];
                CHECK_CUDA(cudaMemcpy(d_R_in, h_R_neg.data(), h_R_neg.size() * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_bo_in, h_bo_neg.data(), h_bo_neg.size() * sizeof(float),
                                      cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_inj_in, h_inj_neg.data(), h_inj_neg.size() * sizeof(float),
                                      cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaGraphLaunch(exec, st));
                CHECK_CUDA(cudaStreamSynchronize(st));

                uint32_t seq_end = 0;
                CHECK_CUDA(cudaMemcpy(&seq_end, d_seq, sizeof(uint32_t), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_inj_out.data(), d_inj_out, (size_t) 12 * inj_elems * sizeof(float),
                                      cudaMemcpyDeviceToHost));
                if (fail_if(seq_end != seq_start + 2u, "graph replay d_seq did not advance by +2")) rc = 1;
                for (int64_t i = 0; i < 12 * inj_elems && rc == 0; ++i) {
                    if (f32_bits(h_inj_out[(size_t) i]) != f32_bits(h_inj_neg[(size_t) i])) {
                        std::fprintf(stderr, "FAIL: [graph_replay2 mode=%d] inj2 mismatch\n", mode);
                        rc = 1;
                    }
                }
                // Restore original device inputs for next mode iteration.
                CHECK_CUDA(cudaMemcpy(d_R_in, h_R.data(), h_R.size() * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_bo_in, h_bo.data(), h_bo.size() * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_inj_in, h_inj.data(), h_inj.size() * sizeof(float), cudaMemcpyHostToDevice));
            }
            cudaGraphExecDestroy(exec);
        }
        if (rc != 0) break;

        // 3f. 3-hop chained multi-stage (L9 -> L20 -> L31) + extreme scale (1e6 overflow & 1e-6 underflow)
        //     + heavy-tail 100x outlier regression test (catches BF16/FP16 dynamic range or precision drift).
        {
            std::vector<float> h_R_ext((size_t) 4 * R_elems);
            std::vector<float> h_bo_ext((size_t) 4 * bo_elems);
            std::vector<float> h_inj_ext((size_t) 4 * inj_elems);
            for (int r = 0; r < 4; ++r) {
                const float mult = (r == 0) ? 1.0f : (r == 1 ? 1e6f : (r == 2 ? 1e-6f : 2.0f));
                for (int64_t i = 0; i < R_elems; ++i) {
                    float v = h_R[(size_t) r * R_elems + i] * mult;
                    if (r == 3 && (i % 500 == 7)) v *= 100.0f;  // 100x heavy-tail mHC residual outlier
                    h_R_ext[(size_t) r * R_elems + i] = v;
                }
                for (int64_t i = 0; i < bo_elems; ++i) h_bo_ext[(size_t) r * bo_elems + i] = h_bo[(size_t) r * bo_elems + i] * mult;
                for (int64_t i = 0; i < inj_elems; ++i) h_inj_ext[(size_t) r * inj_elems + i] = h_inj[(size_t) r * inj_elems + i];
            }
            CHECK_CUDA(cudaMemcpy(d_R_out, h_R_ext.data(), h_R_ext.size() * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_bo_out, h_bo_ext.data(), h_bo_ext.size() * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_inj_out, h_inj_ext.data(), h_inj_ext.size() * sizeof(float), cudaMemcpyHostToDevice));
            for (int hop = 0; hop < 3; ++hop) {
                handoff_pack_compressed(d_hand0, HB, hop, 4, N, HC, mode, d_R_out, d_bo_out, d_inj_out, nullptr,
                                        nullptr, st);
                handoff_unpack_compressed(d_hand0, HB, hop, 4, N, HC, mode, d_R_out, d_bo_out, d_inj_out, nullptr, st);
            }
            CHECK_CUDA(cudaStreamSynchronize(st));
            std::vector<float> got_R(h_R_ext.size()), got_bo(h_bo_ext.size()), got_inj(h_inj_ext.size());
            CHECK_CUDA(cudaMemcpy(got_R.data(), d_R_out, got_R.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_bo.data(), d_bo_out, got_bo.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_inj.data(), d_inj_out, got_inj.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h_inj_ext.size(); ++i) {
                if (f32_bits(got_inj[i]) != f32_bits(h_inj_ext[i])) {
                    std::fprintf(stderr, "FAIL: [3hop-ext mode=%d] inj2 not 0-ULP\n", mode);
                    rc = 1;
                    break;
                }
            }
            for (int r = 0; r < 4 && rc == 0; ++r) {
                bool nf_r = false, nf_b = false;
                const double nr = compute_nmse(got_R.data() + (size_t) r * R_elems,
                                               h_R_ext.data() + (size_t) r * R_elems, (size_t) R_elems, nf_r);
                const double nb = compute_nmse(got_bo.data() + (size_t) r * bo_elems,
                                               h_bo_ext.data() + (size_t) r * bo_elems, (size_t) bo_elems, nf_b);
                // Mode 1 (pow2-FP16): < 5e-6 even across 3 hops at 1e6, 1e-6, and 100x outliers!
                // Mode 2 (Q8_0): < 2e-3 on 100x outlier row (r=3), < 6e-4 on standard/1e6/1e-6 rows.
                const double lim = (mode == 1) ? 5e-6 : (r == 3 ? 2e-3 : 6e-4);
                if (nf_r || nf_b || nr >= lim || nb >= lim) {
                    std::fprintf(stderr, "FAIL: [3hop-ext mode=%d row=%d] NMSE R=%g bo=%g (lim=%g)\n",
                                 mode, r, nr, nb, lim);
                    rc = 1;
                }
            }
        }
        if (rc != 0) break;
    }

    cudaFree(d_R_in);
    cudaFree(d_bo_in);
    cudaFree(d_inj_in);
    cudaFree(d_R_out);
    cudaFree(d_bo_out);
    cudaFree(d_inj_out);
    cudaFree(d_hand0);
    cudaFree(d_hand1);
    cudaFree(d_seq);
    cudaFree(d_counter);
    cudaFree(d_flag32);
    cudaFree(d_drop);
    cudaFree(d_flag64);
    cudaFree(d_pub_seq);
    cudaFree(d_meta);
    if (rc == 0)
        std::printf("  compressed decode handoff (pow2-FP16 + Q8_0, 3-hop 1e6/1e-6/100x, meta+d_seq, publish/u64, CUDA graph): OK\n");
    return rc;
}

int test_mtp_wide_kernels(cudaStream_t st) {
    using namespace strata::kernels;
    constexpr int MAX_ROWS = 16;
    constexpr int MAX_SLOTS = 8;
    constexpr int64_t R_STRIDE = 256;
    constexpr int64_t INJ_STRIDE = 8;
    constexpr int64_t MIX_STRIDE = 16;
    constexpr int MAX_J = 4;

    std::mt19937 rng(0x4160004u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> h_R_src((size_t) MAX_ROWS * R_STRIDE);
    std::vector<float> h_inj_src((size_t) MAX_ROWS * INJ_STRIDE);
    std::vector<float> h_mix_src((size_t) MAX_ROWS * MIX_STRIDE);
    for (auto& v : h_R_src) v = nd(rng);
    for (auto& v : h_inj_src) v = nd(rng);
    for (auto& v : h_mix_src) v = nd(rng);

    float *d_R_src = nullptr, *d_inj_src = nullptr, *d_mix_src = nullptr;
    float *d_R_dst = nullptr, *d_inj_dst = nullptr, *d_mix_dst = nullptr;
    int32_t *d_row_dev = nullptr, *d_ids = nullptr, *d_tok_dst = nullptr;
    float* d_probs = nullptr;
    MtpWideSelectCtrl* d_ctrl = nullptr;
    int32_t* d_mout[MAX_SLOTS] = {};
    float* d_mprob[MAX_SLOTS] = {};

    CHECK_CUDA(cudaMalloc(&d_R_src, h_R_src.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_inj_src, h_inj_src.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_mix_src, h_mix_src.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_R_dst, (size_t) (MAX_SLOTS + 1) * R_STRIDE * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_inj_dst, (size_t) (MAX_SLOTS + 1) * INJ_STRIDE * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_mix_dst, (size_t) (MAX_SLOTS + 1) * MIX_STRIDE * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_row_dev, (size_t) MAX_SLOTS * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ids, (size_t) MAX_SLOTS * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tok_dst, (size_t) MAX_SLOTS * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_probs, (size_t) MAX_SLOTS * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ctrl, sizeof(MtpWideSelectCtrl)));
    for (int s = 0; s < MAX_SLOTS; ++s) {
        CHECK_CUDA(cudaMalloc(&d_mout[s], (size_t) MAX_J * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_mprob[s], (size_t) MAX_J * sizeof(float)));
    }
    CHECK_CUDA(cudaMemcpy(d_R_src, h_R_src.data(), h_R_src.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_inj_src, h_inj_src.data(), h_inj_src.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_mix_src, h_mix_src.data(), h_mix_src.size() * sizeof(float), cudaMemcpyHostToDevice));

    int rc = 0;
    for (int n_slots : {6, 8}) {
        const int32_t rows[MAX_SLOTS] = {15, 2, 11, 0, 14, 7, 9, 4};
        CHECK_CUDA(cudaMemcpy(d_row_dev, rows, (size_t) n_slots * sizeof(int32_t), cudaMemcpyHostToDevice));
        std::vector<float> canary_R((size_t) (MAX_SLOTS + 1) * R_STRIDE, -123.5f);
        CHECK_CUDA(cudaMemcpy(d_R_dst, canary_R.data(), canary_R.size() * sizeof(float), cudaMemcpyHostToDevice));

        copy_rows_gather_quad(d_row_dev, n_slots, d_R_src, d_R_dst, R_STRIDE, d_inj_src, d_inj_dst, INJ_STRIDE,
                              d_mix_src, d_mix_dst, MIX_STRIDE, st);
        CHECK_CUDA(cudaStreamSynchronize(st));

        std::vector<float> h_R_dst((size_t) (MAX_SLOTS + 1) * R_STRIDE);
        std::vector<float> h_inj_dst((size_t) MAX_SLOTS * INJ_STRIDE);
        std::vector<float> h_mix_dst((size_t) MAX_SLOTS * MIX_STRIDE);
        CHECK_CUDA(cudaMemcpy(h_R_dst.data(), d_R_dst, h_R_dst.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_inj_dst.data(), d_inj_dst, h_inj_dst.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_mix_dst.data(), d_mix_dst, h_mix_dst.size() * sizeof(float), cudaMemcpyDeviceToHost));

        for (int s = 0; s < n_slots && rc == 0; ++s) {
            const int r = rows[s];
            for (int64_t i = 0; i < R_STRIDE; ++i)
                if (f32_bits(h_R_dst[(size_t) s * R_STRIDE + i]) != f32_bits(h_R_src[(size_t) r * R_STRIDE + i])) {
                    std::fprintf(stderr, "FAIL: copy_rows_gather_quad R mismatch n_slots=%d s=%d\n", n_slots, s);
                    rc = 1;
                    break;
                }
            for (int64_t i = 0; i < INJ_STRIDE && rc == 0; ++i)
                if (f32_bits(h_inj_dst[(size_t) s * INJ_STRIDE + i]) !=
                    f32_bits(h_inj_src[(size_t) r * INJ_STRIDE + i])) {
                    std::fprintf(stderr, "FAIL: copy_rows_gather_quad inj mismatch n_slots=%d s=%d\n", n_slots, s);
                    rc = 1;
                    break;
                }
            for (int64_t i = 0; i < MIX_STRIDE && rc == 0; ++i)
                if (f32_bits(h_mix_dst[(size_t) s * MIX_STRIDE + i]) !=
                    f32_bits(h_mix_src[(size_t) r * MIX_STRIDE + i])) {
                    std::fprintf(stderr, "FAIL: copy_rows_gather_quad mix mismatch n_slots=%d s=%d\n", n_slots, s);
                    rc = 1;
                    break;
                }
        }
        if (rc == 0 && h_R_dst[(size_t) n_slots * R_STRIDE] != -123.5f) {
            std::fprintf(stderr, "FAIL: copy_rows_gather_quad OOB write at slot %d\n", n_slots);
            rc = 1;
        }
        if (rc != 0) break;

        // Test mtp_select_wide_ctrl across j = 0, 2, 3 (with & without probs).
        MtpWideSelectCtrl h_ctrl{};
        for (int s = 0; s < n_slots; ++s) {
            h_ctrl.m_out[s] = d_mout[s];
            h_ctrl.m_prob[s] = d_mprob[s];
        }
        CHECK_CUDA(cudaMemcpy(d_ctrl, &h_ctrl, sizeof(h_ctrl), cudaMemcpyHostToDevice));
        for (int j : {0, 2, 3}) {
            int32_t ids[MAX_SLOTS];
            float probs[MAX_SLOTS];
            for (int s = 0; s < n_slots; ++s) {
                ids[s] = 1000 + j * 100 + s * 7;
                probs[s] = 0.1f + 0.09f * (float) s;
            }
            CHECK_CUDA(cudaMemcpy(d_ids, ids, (size_t) n_slots * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_probs, probs, (size_t) n_slots * sizeof(float), cudaMemcpyHostToDevice));
            const float* probs_arg = (j == 2) ? nullptr : d_probs;
            mtp_select_wide_ctrl(d_R_src, R_STRIDE, d_ids, d_R_dst, d_tok_dst, d_ctrl, n_slots, j, st, probs_arg);
            CHECK_CUDA(cudaStreamSynchronize(st));

            int32_t got_tok[MAX_SLOTS] = {};
            CHECK_CUDA(cudaMemcpy(got_tok, d_tok_dst, (size_t) n_slots * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_R_dst.data(), d_R_dst, (size_t) n_slots * R_STRIDE * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            for (int s = 0; s < n_slots && rc == 0; ++s) {
                int32_t mout_j = -1;
                float mprob_j = -1.0f;
                CHECK_CUDA(cudaMemcpy(&mout_j, d_mout[s] + j, sizeof(int32_t), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(&mprob_j, d_mprob[s] + j, sizeof(float), cudaMemcpyDeviceToHost));
                if (got_tok[s] != ids[s] || mout_j != ids[s]) {
                    std::fprintf(stderr, "FAIL: mtp_select_wide_ctrl id mismatch n_slots=%d j=%d s=%d\n",
                                 n_slots, j, s);
                    rc = 1;
                    break;
                }
                if (probs_arg != nullptr && f32_bits(mprob_j) != f32_bits(probs[s])) {
                    std::fprintf(stderr, "FAIL: mtp_select_wide_ctrl prob mismatch n_slots=%d j=%d s=%d\n",
                                 n_slots, j, s);
                    rc = 1;
                    break;
                }
                for (int64_t i = 0; i < R_STRIDE; ++i) {
                    if (f32_bits(h_R_dst[(size_t) s * R_STRIDE + i]) != f32_bits(h_R_src[(size_t) s * R_STRIDE + i])) {
                        std::fprintf(stderr, "FAIL: mtp_select_wide_ctrl R mismatch n_slots=%d j=%d s=%d\n",
                                     n_slots, j, s);
                        rc = 1;
                        break;
                    }
                }
            }
            if (rc != 0) break;
        }
        if (rc != 0) break;
    }

    cudaFree(d_R_src);
    cudaFree(d_inj_src);
    cudaFree(d_mix_src);
    cudaFree(d_R_dst);
    cudaFree(d_inj_dst);
    cudaFree(d_mix_dst);
    cudaFree(d_row_dev);
    cudaFree(d_ids);
    cudaFree(d_tok_dst);
    cudaFree(d_probs);
    cudaFree(d_ctrl);
    for (int s = 0; s < MAX_SLOTS; ++s) {
        cudaFree(d_mout[s]);
        cudaFree(d_mprob[s]);
    }
    if (rc == 0) std::printf("  wide MTP kernels (copy_rows_gather_quad & mtp_select_wide_ctrl, S=6,8): OK\n");
    return rc;
}

#endif  // STRATA_Q4_OPT

}  // namespace

int main() {
    set_env_var("STRATA_ROUTER_FUSED", "1");
    std::printf("r4_t16_handoff_parity:\n");
#ifndef STRATA_Q4_OPT
    std::printf("  STRATA_Q4_OPT not enabled in this build: skipping Q4 opt-in checks (77)\n");
    return 77;
#else
    if (test_layout_invariants_host() != 0) return 1;

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("  no CUDA device available: skipping GPU parity checks (77)\n");
        return 77;
    }
    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreate(&st));
    int rc = 0;
#if STRATA_VERIFY_MAX_T >= 16
    if (rc == 0) rc = test_bf16_mmvf_multi_aux_t16(st);
    if (rc == 0) rc = test_router_gemv_and_plan_t16(st);
#endif
    if (rc == 0) rc = test_compressed_handoff(st);
    if (rc == 0) rc = test_mtp_wide_kernels(st);
    cudaStreamDestroy(st);
    if (rc == 0) std::printf("r4_t16_handoff_parity: PASS\n");
    return rc;
#endif
}
