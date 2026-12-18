// tests/cuda/prefill_gemm_topk_parity.cu
// Parity and micro-benchmark verification for:
//   (a) STRATA_PF_GEMM_FUSED_SCALE_EPILOGUE=1 (int8_per_row fused scale epilogue vs cublasLt + y_i32_to_f32_scale_*)
//   (b) STRATA_QSA_TOPK_REG_NOSPILL=1 (spill-free float4 vectorized block top-k vs block_topk_reg_kernel / ref)
// Exit 77 without a CUDA device or when STRATA_Q4_OPT is not compiled in.
#include "strata/kernels/batch_meta.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/prefill/gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#if !defined(STRATA_Q4_OPT) || defined(STRATA_USE_HIP) || defined(__HIPCC__)
int main() {
    std::printf("prefill_gemm_topk_parity: skipped (STRATA_Q4_OPT CUDA not enabled)\n");
    return 77;
}
#else
namespace {

bool ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "FAIL: %s: %s\n", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}

void set_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

int32_t ulp_diff(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return INT32_MAX;
    if (a == 0.0f && b == 0.0f) return 0;
    int32_t ia = 0, ib = 0;
    std::memcpy(&ia, &a, 4);
    std::memcpy(&ib, &b, 4);
    if (ia < 0) ia = static_cast<int32_t>(0x80000000u) - ia;
    if (ib < 0) ib = static_cast<int32_t>(0x80000000u) - ib;
    const int64_t d = static_cast<int64_t>(ia) - static_cast<int64_t>(ib);
    return static_cast<int32_t>(d < 0 ? -d : d);
}

struct GemmCase {
    int64_t T;
    int64_t N;
    int64_t K;
    int64_t ldy_pad;
    float beta;
    bool check_cpu;
    const char* label;
};

bool run_gemm_case(strata::prefill::Gemm& gm, cudaStream_t st, const GemmCase& c, std::mt19937& rng) {
    const int64_t ldy = c.N + c.ldy_pad;
    const size_t x_elems = static_cast<size_t>(c.T) * static_cast<size_t>(c.K);
    const size_t w_elems = static_cast<size_t>(c.N) * static_cast<size_t>(c.K);
    const size_t y_elems = static_cast<size_t>(c.T) * static_cast<size_t>(ldy);

    std::vector<uint16_t> hX(x_elems);
    std::vector<int8_t> hW(w_elems);
    std::vector<float> hSw(static_cast<size_t>(c.N));
    std::vector<float> hY_init(y_elems);

    std::uniform_real_distribution<float> dist_x(-2.5f, 2.5f);
    std::uniform_int_distribution<int> dist_w(-127, 127);
    std::uniform_real_distribution<float> dist_s(0.002f, 0.08f);
    std::uniform_real_distribution<float> dist_y(-1.5f, 1.5f);

    for (size_t i = 0; i < x_elems; ++i) {
        hX[i] = __half_as_ushort(__float2half_rn(dist_x(rng)));
    }
    for (size_t i = 0; i < w_elems; ++i) {
        hW[i] = static_cast<int8_t>(dist_w(rng));
    }
    for (int64_t n = 0; n < c.N; ++n) {
        hSw[static_cast<size_t>(n)] = dist_s(rng);
    }
    // For beta == 0, poison Y with NaN so any unintended read of Y fails immediately.
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    for (size_t i = 0; i < y_elems; ++i) {
        hY_init[i] = (c.beta == 0.0f) ? qnan : dist_y(rng);
    }

    uint16_t* dX = nullptr;
    int8_t* dW = nullptr;
    float* dSw = nullptr;
    float* dY_ref = nullptr;
    float* dY_opt = nullptr;

    bool ok = ck(cudaMalloc(&dX, x_elems * sizeof(uint16_t)), "dX") &&
              ck(cudaMalloc(&dW, w_elems * sizeof(int8_t)), "dW") &&
              ck(cudaMalloc(&dSw, static_cast<size_t>(c.N) * sizeof(float)), "dSw") &&
              ck(cudaMalloc(&dY_ref, y_elems * sizeof(float)), "dY_ref") &&
              ck(cudaMalloc(&dY_opt, y_elems * sizeof(float)), "dY_opt");
    if (!ok) return false;

    ok = ck(cudaMemcpyAsync(dX, hX.data(), x_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, st), "H2D X") &&
         ck(cudaMemcpyAsync(dW, hW.data(), w_elems * sizeof(int8_t), cudaMemcpyHostToDevice, st), "H2D W") &&
         ck(cudaMemcpyAsync(dSw, hSw.data(), static_cast<size_t>(c.N) * sizeof(float), cudaMemcpyHostToDevice, st), "H2D Sw") &&
         ck(cudaMemcpyAsync(dY_ref, hY_init.data(), y_elems * sizeof(float), cudaMemcpyHostToDevice, st), "H2D Y_ref") &&
         ck(cudaMemcpyAsync(dY_opt, hY_init.data(), y_elems * sizeof(float), cudaMemcpyHostToDevice, st), "H2D Y_opt");

    if (ok) {
        set_env("STRATA_PF_GEMM_FUSED_SCALE_EPILOGUE", "0");
        if (!gm.int8_per_row(dX, dW, dSw, dY_ref, c.T, c.N, c.K, ldy, c.beta, c.K, nullptr)) {
            std::fprintf(stderr, "FAIL [%s]: ref int8_per_row returned false\n", c.label);
            ok = false;
        }
    }
    if (ok) {
        set_env("STRATA_PF_GEMM_FUSED_SCALE_EPILOGUE", "1");
        if (!gm.int8_per_row(dX, dW, dSw, dY_opt, c.T, c.N, c.K, ldy, c.beta, c.K, nullptr)) {
            std::fprintf(stderr, "FAIL [%s]: opt int8_per_row returned false\n", c.label);
            ok = false;
        }
    }

    std::vector<float> hY_ref(y_elems), hY_opt(y_elems);
    if (ok) {
        ok = ck(cudaMemcpyAsync(hY_ref.data(), dY_ref, y_elems * sizeof(float), cudaMemcpyDeviceToHost, st), "D2H ref") &&
             ck(cudaMemcpyAsync(hY_opt.data(), dY_opt, y_elems * sizeof(float), cudaMemcpyDeviceToHost, st), "D2H opt") &&
             ck(cudaStreamSynchronize(st), "sync");
    }

    if (ok) {
        int32_t max_ulp = 0;
        double max_abs = 0.0;
        int bad = 0;
        for (int64_t t = 0; t < c.T; ++t) {
            for (int64_t n = 0; n < c.N; ++n) {
                const size_t idx = static_cast<size_t>(t * ldy + n);
                const float r = hY_ref[idx];
                const float o = hY_opt[idx];
                const int32_t u = ulp_diff(r, o);
                if (u > max_ulp) max_ulp = u;
                const double d = std::fabs(static_cast<double>(r) - static_cast<double>(o));
                if (d > max_abs) max_abs = d;
                const int32_t ulp_tol = (c.beta == 0.0f) ? 0 : 1;
                if (!std::isfinite(r) || !std::isfinite(o) || u > ulp_tol) {
                    if (bad < 5) {
                        std::fprintf(stderr, "  MISMATCH [%s] (t=%lld,n=%lld): ref=%.8g opt=%.8g ulp=%d\n",
                                     c.label, (long long) t, (long long) n, r, o, u);
                    }
                    ++bad;
                }
            }
            // Verify padding columns [N, ldy) were NOT clobbered!
            for (int64_t n = c.N; n < ldy; ++n) {
                const size_t idx = static_cast<size_t>(t * ldy + n);
                uint32_t b_init = 0, b_opt = 0;
                std::memcpy(&b_init, &hY_init[idx], 4);
                std::memcpy(&b_opt, &hY_opt[idx], 4);
                if (b_init != b_opt) {
                    if (bad < 5) {
                        std::fprintf(stderr, "  CLOBBER [%s] pad (t=%lld,n=%lld)\n",
                                     c.label, (long long) t, (long long) n);
                    }
                    ++bad;
                }
            }
        }
        if (bad > 0) {
            std::fprintf(stderr, "FAIL [%s] T=%lld N=%lld K=%lld ldy=%lld beta=%.2f: %d mismatches (max_ulp=%d max_abs=%.3e)\n",
                         c.label, (long long) c.T, (long long) c.N, (long long) c.K, (long long) ldy, c.beta,
                         bad, max_ulp, max_abs);
            ok = false;
        } else {
            std::printf("  [PASS] GEMM %-28s T=%-4lld N=%-4lld K=%-4lld ldy=%-4lld beta=%.2f max_ulp=%d max_abs=%.2e\n",
                        c.label, (long long) c.T, (long long) c.N, (long long) c.K, (long long) ldy, c.beta,
                        max_ulp, max_abs);
        }
    }

    // Optional CPU exact integer reference check on smaller shapes
    if (ok && c.check_cpu) {
        int bad_cpu = 0;
        for (int64_t t = 0; t < c.T; ++t) {
            float amax = 0.0f;
            for (int64_t k = 0; k < c.K; ++k) {
                amax = std::max(amax, std::fabs(__half2float(__ushort_as_half(hX[static_cast<size_t>(t * c.K + k)]))));
            }
            const float sx = amax * (1.0f / 127.0f);
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            std::vector<int8_t> qx(static_cast<size_t>(c.K));
            for (int64_t k = 0; k < c.K; ++k) {
                const float xf = __half2float(__ushort_as_half(hX[static_cast<size_t>(t * c.K + k)]));
                const int q = std::max(-127, std::min(127, static_cast<int>(std::nearbyintf(xf * inv))));
                qx[static_cast<size_t>(k)] = static_cast<int8_t>(q);
            }
            for (int64_t n = 0; n < c.N; ++n) {
                int32_t acc = 0;
                for (int64_t k = 0; k < c.K; ++k) {
                    acc += static_cast<int32_t>(qx[static_cast<size_t>(k)]) *
                           static_cast<int32_t>(hW[static_cast<size_t>(n * c.K + k)]);
                }
                const float s = static_cast<float>(acc) * (sx * hSw[static_cast<size_t>(n)]);
                const size_t idx = static_cast<size_t>(t * ldy + n);
                const float term_b = (c.beta == 0.0f) ? 0.0f : (c.beta * hY_init[idx]);
                const float exp_y = (c.beta == 0.0f) ? s : (term_b + s);
                const float tol = (c.beta == 0.0f) ? (1e-5f * (1.0f + std::fabs(exp_y)))
                                                   : (1e-5f * (1.0f + std::fabs(term_b) + std::fabs(s)));
                if (std::fabs(exp_y - hY_opt[idx]) > tol) {
                    ++bad_cpu;
                }
            }
        }
        if (bad_cpu > 0) {
            std::fprintf(stderr, "FAIL [%s]: CPU exact check had %d mismatches\n", c.label, bad_cpu);
            ok = false;
        }
    }

    (void) cudaFree(dX);
    (void) cudaFree(dW);
    (void) cudaFree(dSw);
    (void) cudaFree(dY_ref);
    (void) cudaFree(dY_opt);
    return ok;
}

bool run_gemm_ticket_reuse_test(strata::prefill::Gemm& gm, cudaStream_t st, std::mt19937& rng) {
    // Verify act_ticket reuse across fused -> fused AND fused -> fallback transitions with odd T!
    const int64_t T = 65, N = 256, K = 512;
    std::vector<uint16_t> hX(static_cast<size_t>(T * K));
    std::vector<int8_t> hW1(static_cast<size_t>(N * K)), hW2(static_cast<size_t>(N * K));
    std::vector<float> hSw(static_cast<size_t>(N));
    std::uniform_real_distribution<float> dx(-1.5f, 1.5f), ds(0.005f, 0.05f);
    std::uniform_int_distribution<int> dw(-127, 127);
    for (auto& v : hX) v = __half_as_ushort(__float2half_rn(dx(rng)));
    for (auto& v : hW1) v = static_cast<int8_t>(dw(rng));
    for (auto& v : hW2) v = static_cast<int8_t>(dw(rng));
    for (auto& v : hSw) v = ds(rng);

    uint16_t* dX = nullptr;
    int8_t *dW1 = nullptr, *dW2 = nullptr;
    float *dSw = nullptr, *dY1_ref = nullptr, *dY2_ref = nullptr, *dY1_opt = nullptr, *dY2_opt = nullptr;
    const size_t y_bytes = static_cast<size_t>(T * N) * sizeof(float);
    bool ok = ck(cudaMalloc(&dX, hX.size() * 2), "X") &&
              ck(cudaMalloc(&dW1, hW1.size()), "W1") &&
              ck(cudaMalloc(&dW2, hW2.size()), "W2") &&
              ck(cudaMalloc(&dSw, hSw.size() * 4), "Sw") &&
              ck(cudaMalloc(&dY1_ref, y_bytes), "Y1r") &&
              ck(cudaMalloc(&dY2_ref, y_bytes), "Y2r") &&
              ck(cudaMalloc(&dY1_opt, y_bytes), "Y1o") &&
              ck(cudaMalloc(&dY2_opt, y_bytes), "Y2o");
    if (!ok) return false;
    ok = ck(cudaMemcpyAsync(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice, st), "cX") &&
         ck(cudaMemcpyAsync(dW1, hW1.data(), hW1.size(), cudaMemcpyHostToDevice, st), "cW1") &&
         ck(cudaMemcpyAsync(dW2, hW2.data(), hW2.size(), cudaMemcpyHostToDevice, st), "cW2") &&
         ck(cudaMemcpyAsync(dSw, hSw.data(), hSw.size() * 4, cudaMemcpyHostToDevice, st), "cSw");

    strata::prefill::PrefillFp8Activation ticket_ref{}, ticket_opt{};
    set_env("STRATA_PF_GEMM_FUSED_SCALE_EPILOGUE", "0");
    ok = ok && gm.int8_per_row(dX, dW1, dSw, dY1_ref, T, N, K, N, 0.0f, K, &ticket_ref);
    ok = ok && gm.int8_per_row(dX, dW2, dSw, dY2_ref, T, N, K, N, 0.0f, K, &ticket_ref);

    // Now fused first (populates ticket without pad_t memset), then fallback with SAME ticket (must pad cleanly!),
    // and fused second with same ticket.
    set_env("STRATA_PF_GEMM_FUSED_SCALE_EPILOGUE", "1");
    ok = ok && gm.int8_per_row(dX, dW1, dSw, dY1_opt, T, N, K, N, 0.0f, K, &ticket_opt);
    ok = ok && gm.int8_per_row(dX, dW2, dSw, dY2_opt, T, N, K, N, 0.0f, K, &ticket_opt);

    std::vector<float> y1r(static_cast<size_t>(T * N)), y1o(y1r.size()), y2r(y1r.size()), y2o(y1r.size());
    ok = ok && ck(cudaMemcpyAsync(y1r.data(), dY1_ref, y_bytes, cudaMemcpyDeviceToHost, st), "d1r") &&
               ck(cudaMemcpyAsync(y1o.data(), dY1_opt, y_bytes, cudaMemcpyDeviceToHost, st), "d1o") &&
               ck(cudaMemcpyAsync(y2r.data(), dY2_ref, y_bytes, cudaMemcpyDeviceToHost, st), "d2r") &&
               ck(cudaMemcpyAsync(y2o.data(), dY2_opt, y_bytes, cudaMemcpyDeviceToHost, st), "d2o") &&
               ck(cudaStreamSynchronize(st), "sync");

    if (ok) {
        int bad = 0;
        for (size_t i = 0; i < y1r.size(); ++i) {
            if (ulp_diff(y1r[i], y1o[i]) > 0 || ulp_diff(y2r[i], y2o[i]) > 0) ++bad;
        }
        // Also test fused -> fallback transition on SAME ticket_opt (odd T = 65 requires pad_t on fallback!)
        set_env("STRATA_PF_GEMM_FUSED_SCALE_EPILOGUE", "0");
        ok = ok && gm.int8_per_row(dX, dW2, dSw, dY2_opt, T, N, K, N, 0.0f, K, &ticket_opt);
        ok = ok && ck(cudaMemcpyAsync(y2o.data(), dY2_opt, y_bytes, cudaMemcpyDeviceToHost, st), "d2o_fb") &&
                   ck(cudaStreamSynchronize(st), "sync2");
        for (size_t i = 0; ok && i < y2r.size(); ++i) {
            if (ulp_diff(y2r[i], y2o[i]) > 0) ++bad;
        }
        if (bad > 0) {
            std::fprintf(stderr, "FAIL [ticket_reuse]: %d mismatches\n", bad);
            ok = false;
        } else {
            std::printf("  [PASS] GEMM ticket_reuse (fused->fused & fused->fallback odd T=65): 0 ULP\n");
        }
    }

    (void) cudaFree(dX); (void) cudaFree(dW1); (void) cudaFree(dW2); (void) cudaFree(dSw);
    (void) cudaFree(dY1_ref); (void) cudaFree(dY2_ref); (void) cudaFree(dY1_opt); (void) cudaFree(dY2_opt);
    return ok;
}

enum class ScorePattern {
    Realistic,
    HeavyTies,
    AllEqualZero,
    AllEqualConst,
    SpecialFloats,
    VerySparseTau,
};

bool run_topk_case(cudaStream_t st, int64_t nq, int64_t n_kv_base, int64_t max_blocks,
                   int64_t width, ScorePattern pat, bool use_meta, int active_s,
                   const char* label, std::mt19937& rng) {
    strata::kernels::QsaShapes s{};
    s.idx_block = 4;
    s.idx_top_k = width;
    const int64_t cap = std::max<int64_t>(width, strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s));

    std::vector<int32_t> hSteps(static_cast<size_t>(nq) * strata::kernels::kStepCount, 0);
    std::vector<float> hScores(static_cast<size_t>(nq) * static_cast<size_t>(max_blocks), 0.0f);

    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::normal_distribution<float> norm(0.0f, 3.0f);

    for (int64_t q = 0; q < nq; ++q) {
        // Vary n_kv tail remainder (0, 1, 2, 3) across queries!
        int64_t n_kv = n_kv_base - (q % 4);
        if (q == nq - 1 && nq >= 4 && pat == ScorePattern::Realistic && n_kv_base > width) {
            // Also verify n_kv <= width short-circuit in the same batch
            n_kv = std::min<int64_t>(width - 17, n_kv_base);
        }
        if (n_kv < 1) n_kv = 1;
        const int64_t n_bid = n_kv / 4;
        if (n_bid >= max_blocks) {
            std::fprintf(stderr, "INTERNAL: n_bid >= max_blocks\n");
            return false;
        }
        int32_t* stp = &hSteps[static_cast<size_t>(q) * strata::kernels::kStepCount];
        stp[strata::kernels::kStepPos] = static_cast<int32_t>(n_kv - 1);
        stp[strata::kernels::kStepNKv] = static_cast<int32_t>(n_kv);
        stp[strata::kernels::kStepNBid] = static_cast<int32_t>(n_bid);
        stp[strata::kernels::kStepWidth] = static_cast<int32_t>(width);

        float* row = &hScores[static_cast<size_t>(q) * static_cast<size_t>(max_blocks)];
        const int64_t nb = n_bid + 1;
        if (pat == ScorePattern::Realistic) {
            for (int64_t b = 0; b < nb; ++b) {
                const float r = u01(rng);
                if (r < 0.45f) row[b] = 0.0f;
                else if (r < 0.96f) row[b] = std::fabs(norm(rng)) * 0.5f;
                else row[b] = 5.0f + std::fabs(norm(rng)) * 4.0f;
            }
            if (n_kv % 4 != 0) row[n_bid] += 1e9f;
        } else if (pat == ScorePattern::HeavyTies) {
            // Put ~120 blocks strictly above 10.0, ~600 blocks tied at EXACTLY 10.0 (forcing lowest-index + partial-block cut),
            // and remaining blocks below 10.0 (including some tied with n_bid!).
            for (int64_t b = 0; b < nb; ++b) {
                const uint32_t h = static_cast<uint32_t>((b * 2654435761u + q * 40503u) >> 16);
                if (h % 67 == 0) row[b] = 10.0f;
                else if (h % 211 == 0) row[b] = 20.0f + static_cast<float>(h % 7);
                else row[b] = static_cast<float>(h % 9);
            }
            // Force tail block to tie at 10.0 on odd queries
            if ((q & 1) && n_bid < max_blocks) row[n_bid] = 10.0f;
        } else if (pat == ScorePattern::AllEqualZero) {
            std::fill(row, row + nb, 0.0f);
        } else if (pat == ScorePattern::AllEqualConst) {
            std::fill(row, row + nb, 1.375f);
        } else if (pat == ScorePattern::SpecialFloats) {
            for (int64_t b = 0; b < nb; ++b) {
                const int m = static_cast<int>((b + q * 13) % 11);
                if (m == 0) row[b] = -0.0f;
                else if (m == 1) row[b] = +0.0f;
                else if (m == 2) row[b] = -std::numeric_limits<float>::infinity();
                else if (m == 3) row[b] = std::numeric_limits<float>::quiet_NaN();
                else if (m == 4 && b < 20) row[b] = std::numeric_limits<float>::infinity();
                else if (m == 5) row[b] = -1e-20f * static_cast<float>((b % 7) + 1);
                else row[b] = static_cast<float>((b * 37 + q * 19) % 100) * 0.1f - 3.0f;
            }
        } else if (pat == ScorePattern::VerySparseTau) {
            // 1 huge score + almost all blocks tiny (< tau_cut) to trigger actual_sel < width (-1 fill) when tau_prune > 0
            std::fill(row, row + nb, 1e-4f);
            row[0] = 1000.0f;
            if (nb > 5) row[5] = 900.0f;
        }
    }

    float* dScores = nullptr;
    int32_t* dSteps = nullptr;
    int32_t* dIds_ref = nullptr;
    int32_t* dIds_opt = nullptr;
    strata::kernels::BatchStepMeta* dMeta = nullptr;

    const size_t ids_elems = static_cast<size_t>(nq) * static_cast<size_t>(cap);
    std::vector<int32_t> hInit(ids_elems, -777);

    bool ok = ck(cudaMalloc(&dScores, hScores.size() * sizeof(float)), "dScores") &&
              ck(cudaMalloc(&dSteps, hSteps.size() * sizeof(int32_t)), "dSteps") &&
              ck(cudaMalloc(&dIds_ref, ids_elems * sizeof(int32_t)), "dIds_ref") &&
              ck(cudaMalloc(&dIds_opt, ids_elems * sizeof(int32_t)), "dIds_opt");
    if (!ok) return false;
    if (use_meta) {
        ok = ok && ck(cudaMalloc(&dMeta, sizeof(strata::kernels::BatchStepMeta)), "dMeta");
        strata::kernels::BatchStepMeta hMeta{};
        hMeta.active_S = active_s;
        hMeta.cap_S = static_cast<int32_t>(nq);
        ok = ok && ck(cudaMemcpyAsync(dMeta, &hMeta, sizeof(hMeta), cudaMemcpyHostToDevice, st), "cMeta");
    }

    ok = ok && ck(cudaMemcpyAsync(dScores, hScores.data(), hScores.size() * sizeof(float), cudaMemcpyHostToDevice, st), "cSc") &&
               ck(cudaMemcpyAsync(dSteps, hSteps.data(), hSteps.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st), "cSt") &&
               ck(cudaMemcpyAsync(dIds_ref, hInit.data(), ids_elems * sizeof(int32_t), cudaMemcpyHostToDevice, st), "cIr") &&
               ck(cudaMemcpyAsync(dIds_opt, hInit.data(), ids_elems * sizeof(int32_t), cudaMemcpyHostToDevice, st), "cIo");

    if (ok) {
        set_env("STRATA_QSA_TOPK_REG_NOSPILL", "0");
        if (use_meta) {
            strata::kernels::qsa_block_topk_meta(dMeta, dScores, dSteps, nq, max_blocks, cap, s, dIds_ref, st);
        } else {
            strata::kernels::qsa_block_topk(dScores, dSteps, nq, max_blocks, cap, s, dIds_ref, st, max_blocks);
        }
        set_env("STRATA_QSA_TOPK_REG_NOSPILL", "1");
        if (use_meta) {
            strata::kernels::qsa_block_topk_meta(dMeta, dScores, dSteps, nq, max_blocks, cap, s, dIds_opt, st);
        } else {
            strata::kernels::qsa_block_topk(dScores, dSteps, nq, max_blocks, cap, s, dIds_opt, st, max_blocks);
        }
    }

    std::vector<int32_t> hIds_ref(ids_elems), hIds_opt(ids_elems);
    ok = ok && ck(cudaMemcpyAsync(hIds_ref.data(), dIds_ref, ids_elems * sizeof(int32_t), cudaMemcpyDeviceToHost, st), "dIr") &&
               ck(cudaMemcpyAsync(hIds_opt.data(), dIds_opt, ids_elems * sizeof(int32_t), cudaMemcpyDeviceToHost, st), "dIo") &&
               ck(cudaStreamSynchronize(st), "sync");

    if (ok) {
        int bad = 0;
        const int64_t check_q = use_meta ? active_s : nq;
        for (int64_t q = 0; q < check_q; ++q) {
            const int32_t* stp = &hSteps[static_cast<size_t>(q) * strata::kernels::kStepCount];
            const int64_t n_kv = stp[strata::kernels::kStepNKv];
            const int64_t w = stp[strata::kernels::kStepWidth];
            const int64_t n_check = std::min(n_kv, w);
            const int32_t* r = &hIds_ref[static_cast<size_t>(q * cap)];
            const int32_t* o = &hIds_opt[static_cast<size_t>(q * cap)];
            for (int64_t i = 0; i < n_check; ++i) {
                if (r[i] != o[i]) {
                    if (bad < 8) {
                        std::fprintf(stderr, "  TOPK MISMATCH [%s] q=%lld i=%lld (n_kv=%lld): ref=%d opt=%d\n",
                                     label, (long long) q, (long long) i, (long long) n_kv, r[i], o[i]);
                    }
                    ++bad;
                }
            }
        }
        // For meta mode, ensure inactive rows [active_s, nq) were untouched!
        if (use_meta) {
            for (int64_t q = active_s; q < nq; ++q) {
                const int32_t* o = &hIds_opt[static_cast<size_t>(q * cap)];
                for (int64_t i = 0; i < width; ++i) {
                    if (o[i] != -777) {
                        if (bad < 8) {
                            std::fprintf(stderr, "  TOPK META CLOBBER [%s] inactive q=%lld i=%lld val=%d\n",
                                         label, (long long) q, (long long) i, o[i]);
                        }
                        ++bad;
                    }
                }
            }
        }
        if (bad > 0) {
            std::fprintf(stderr, "FAIL [TOPK %s]: %d diffs (nq=%lld n_kv=%lld max_blocks=%lld)\n",
                         label, bad, (long long) nq, (long long) n_kv_base, (long long) max_blocks);
            ok = false;
        } else {
            std::printf("  [PASS] TOPK %-32s nq=%-3lld n_kv=%-6lld max_blk=%-6lld: 0 diffs (exact)\n",
                        label, (long long) nq, (long long) n_kv_base, (long long) max_blocks);
        }
    }

    (void) cudaFree(dScores);
    (void) cudaFree(dSteps);
    (void) cudaFree(dIds_ref);
    (void) cudaFree(dIds_opt);
    if (dMeta) (void) cudaFree(dMeta);
    return ok;
}

void run_benchmarks(strata::prefill::Gemm& gm, cudaStream_t st, std::mt19937& rng) {
    std::printf("\n=== MICRO-BENCHMARKS (ABBA interleaved CUDA events) ===\n");
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    (void) cudaEventCreate(&ev0);
    (void) cudaEventCreate(&ev1);

    struct GShape { int64_t T, N, K; const char* name; };
    const GShape gshapes[] = {
        {2048, 4096, 2048, "2048x4096x2048 (QKV/gate)"},
        {2048, 2048, 4096, "2048x2048x4096 (out_proj)"},
        {2048, 6144, 2048, "2048x6144x2048 (fused_qkv)"},
        {2048, 2048, 2048, "2048x2048x2048 (square)"},
        { 512, 4096, 2048, " 512x4096x2048 (med_T)"},
        { 256, 4096, 2048, " 256x4096x2048 (small_T)"},
    };
    for (const auto& gs : gshapes) {
        const size_t xe = static_cast<size_t>(gs.T * gs.K);
        const size_t we = static_cast<size_t>(gs.N * gs.K);
        const size_t ye = static_cast<size_t>(gs.T * gs.N);
        std::vector<uint16_t> hX(xe, __half_as_ushort(__float2half_rn(0.5f)));
        std::vector<int8_t> hW(we, 13);
        std::vector<float> hSw(static_cast<size_t>(gs.N), 0.01f);
        uint16_t* dX = nullptr; int8_t* dW = nullptr; float *dSw = nullptr, *dY = nullptr;
        (void) cudaMalloc(&dX, xe * 2); (void) cudaMalloc(&dW, we);
        (void) cudaMalloc(&dSw, static_cast<size_t>(gs.N) * 4); (void) cudaMalloc(&dY, ye * 4);
        (void) cudaMemcpy(dX, hX.data(), xe * 2, cudaMemcpyHostToDevice);
        (void) cudaMemcpy(dW, hW.data(), we, cudaMemcpyHostToDevice);
        (void) cudaMemcpy(dSw, hSw.data(), static_cast<size_t>(gs.N) * 4, cudaMemcpyHostToDevice);

        auto time_arm = [&](const char* flag_val, int iters) -> float {
            set_env("STRATA_PF_GEMM_FUSED_SCALE_EPILOGUE", flag_val);
            strata::prefill::PrefillFp8Activation tk{};
            // Warmup (includes quantize + plan cache)
            for (int i = 0; i < 5; ++i) gm.int8_per_row(dX, dW, dSw, dY, gs.T, gs.N, gs.K, gs.N, 0.0f, gs.K, &tk);
            (void) cudaStreamSynchronize(st);
            // Measure GEMM + epilogue with ticket reuse (isolating GEMM+epilogue from X quant)
            (void) cudaEventRecord(ev0, st);
            for (int i = 0; i < iters; ++i) {
                gm.int8_per_row(dX, dW, dSw, dY, gs.T, gs.N, gs.K, gs.N, 0.0f, gs.K, &tk);
            }
            (void) cudaEventRecord(ev1, st);
            (void) cudaEventSynchronize(ev1);
            float ms = 0.0f;
            (void) cudaEventElapsedTime(&ms, ev0, ev1);
            return ms / static_cast<float>(iters);
        };
        const int iters = 40;
        const float a1 = time_arm("0", iters);
        const float b1 = time_arm("1", iters);
        const float b2 = time_arm("1", iters);
        const float a2 = time_arm("0", iters);
        const float ref_ms = 0.5f * (a1 + a2);
        const float opt_ms = 0.5f * (b1 + b2);
        const double ops = 2.0 * static_cast<double>(gs.T) * static_cast<double>(gs.N) * static_cast<double>(gs.K);
        const double ref_tops = ops / (ref_ms * 1e9);
        const double opt_tops = ops / (opt_ms * 1e9);
        const double pct = (ref_ms - opt_ms) / ref_ms * 100.0;
        std::printf("  GEMM %-28s ref=%.4f ms (%.1f TOPS) | opt=%.4f ms (%.1f TOPS) | delta=%+.2f%%\n",
                    gs.name, ref_ms, ref_tops, opt_ms, opt_tops, pct);
        (void) cudaFree(dX); (void) cudaFree(dW); (void) cudaFree(dSw); (void) cudaFree(dY);
    }

    struct TShape { int64_t nq, n_kv, max_blocks; const char* name; };
    const TShape tshapes[] = {
        {256,  32768,   8193, " 32K (nq=256, nb=8192)"},
        {256, 131072,  32769, "131K (nq=256, nb=32768)"},
        {256, 524288, 131073, "512K (nq=256, nb=131072)"},
    };
    strata::kernels::QsaShapes s{};
    s.idx_block = 4;
    s.idx_top_k = 2048;
    const int64_t cap = std::max<int64_t>(2048, strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s));
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    for (const auto& ts : tshapes) {
        std::vector<int32_t> hSt(static_cast<size_t>(ts.nq) * strata::kernels::kStepCount, 0);
        std::vector<float> hSc(static_cast<size_t>(ts.nq) * static_cast<size_t>(ts.max_blocks), 0.0f);
        for (int64_t q = 0; q < ts.nq; ++q) {
            int32_t* stp = &hSt[static_cast<size_t>(q) * strata::kernels::kStepCount];
            stp[strata::kernels::kStepPos] = static_cast<int32_t>(ts.n_kv - 1);
            stp[strata::kernels::kStepNKv] = static_cast<int32_t>(ts.n_kv);
            stp[strata::kernels::kStepNBid] = static_cast<int32_t>(ts.n_kv / 4);
            stp[strata::kernels::kStepWidth] = 2048;
            float* row = &hSc[static_cast<size_t>(q) * static_cast<size_t>(ts.max_blocks)];
            for (int64_t b = 0; b <= ts.n_kv / 4; ++b) {
                const float r = u01(rng);
                row[b] = (r < 0.45f) ? 0.0f : r * 12.0f;
            }
        }
        float* dSc = nullptr; int32_t *dSt = nullptr, *dIds = nullptr;
        (void) cudaMalloc(&dSc, hSc.size() * 4);
        (void) cudaMalloc(&dSt, hSt.size() * 4);
        (void) cudaMalloc(&dIds, static_cast<size_t>(ts.nq * cap) * 4);
        (void) cudaMemcpy(dSc, hSc.data(), hSc.size() * 4, cudaMemcpyHostToDevice);
        (void) cudaMemcpy(dSt, hSt.data(), hSt.size() * 4, cudaMemcpyHostToDevice);

        auto time_tk = [&](const char* flag_val, int iters) -> float {
            set_env("STRATA_QSA_TOPK_REG_NOSPILL", flag_val);
            for (int i = 0; i < 3; ++i) {
                strata::kernels::qsa_block_topk(dSc, dSt, ts.nq, ts.max_blocks, cap, s, dIds, st, ts.max_blocks);
            }
            (void) cudaStreamSynchronize(st);
            (void) cudaEventRecord(ev0, st);
            for (int i = 0; i < iters; ++i) {
                strata::kernels::qsa_block_topk(dSc, dSt, ts.nq, ts.max_blocks, cap, s, dIds, st, ts.max_blocks);
            }
            (void) cudaEventRecord(ev1, st);
            (void) cudaEventSynchronize(ev1);
            float ms = 0.0f;
            (void) cudaEventElapsedTime(&ms, ev0, ev1);
            return ms / static_cast<float>(iters);
        };
        const int iters = 20;
        const float a1 = time_tk("0", iters);
        const float b1 = time_tk("1", iters);
        const float b2 = time_tk("1", iters);
        const float a2 = time_tk("0", iters);
        const float ref_ms = 0.5f * (a1 + a2);
        const float opt_ms = 0.5f * (b1 + b2);
        const double speedup = ref_ms / opt_ms;
        const double pct = (ref_ms - opt_ms) / ref_ms * 100.0;
        std::printf("  TOPK %-28s ref=%.4f ms | opt=%.4f ms | speedup=%.2fx (%+.1f%%)\n",
                    ts.name, ref_ms, opt_ms, speedup, pct);
        (void) cudaFree(dSc); (void) cudaFree(dSt); (void) cudaFree(dIds);
    }

    (void) cudaEventDestroy(ev0);
    (void) cudaEventDestroy(ev1);
}

bool run_cold_cuda_graph_capture_test(strata::prefill::Gemm& gm, cudaStream_t st, std::mt19937& rng) {
    // Verify true cold first-call of STRATA_PF_GEMM_FUSED_SCALE_EPILOGUE=1 and STRATA_QSA_TOPK_REG_NOSPILL=1
    // inside cudaStreamCaptureModeGlobal (zero capture errors, 0-ULP / 0-diff exact replay).
    const int64_t T = 65, N = 260, K = 256, ldy = 264;
    std::vector<uint16_t> hX(static_cast<size_t>(T * K));
    std::vector<int8_t> hW(static_cast<size_t>(N * K));
    std::vector<float> hSw(static_cast<size_t>(N));
    std::uniform_real_distribution<float> dx(-2.0f, 2.0f), ds(0.002f, 0.04f);
    std::uniform_int_distribution<int> dw(-127, 127);
    for (auto& v : hX) v = __half_as_ushort(__float2half_rn(dx(rng)));
    for (auto& v : hW) v = static_cast<int8_t>(dw(rng));
    for (auto& v : hSw) v = ds(rng);

    uint16_t* dX = nullptr; int8_t* dW = nullptr; float* dSw = nullptr;
    float *dY_ref = nullptr, *dY_cap = nullptr;
    const size_t y_bytes = static_cast<size_t>(T * ldy) * sizeof(float);
    bool ok = ck(cudaMalloc(&dX, hX.size() * 2), "gX") &&
              ck(cudaMalloc(&dW, hW.size()), "gW") &&
              ck(cudaMalloc(&dSw, hSw.size() * 4), "gSw") &&
              ck(cudaMalloc(&dY_ref, y_bytes), "gYr") &&
              ck(cudaMalloc(&dY_cap, y_bytes), "gYc");
    if (!ok) return false;
    ok = ck(cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice), "gcX") &&
         ck(cudaMemcpy(dW, hW.data(), hW.size(), cudaMemcpyHostToDevice), "gcW") &&
         ck(cudaMemcpy(dSw, hSw.data(), hSw.size() * 4, cudaMemcpyHostToDevice), "gcSw") &&
         ck(cudaMemset(dY_ref, 0, y_bytes), "gzYr") &&
         ck(cudaMemset(dY_cap, 0, y_bytes), "gzYc");

    // Pre-warm Gemm scratch allocations on baseline path (fused epilogue stays genuinely cold!)
    set_env("STRATA_PF_GEMM_FUSED_SCALE_EPILOGUE", "0");
    ok = ok && gm.int8_per_row(dX, dW, dSw, dY_ref, T, N, K, ldy, 0.0f, K, nullptr) &&
         ck(cudaStreamSynchronize(st), "gsync_ref");

    // Prepare Top-K input (32K, odd max_blocks=8193)
    const int64_t nq = 4, n_kv = 32768, max_blocks = 8193, width = 2048;
    const int64_t n_bid = n_kv / 4;
    strata::kernels::QsaShapes s{};
    s.idx_block = 4;
    s.idx_top_k = width;
    const int64_t cap = std::max<int64_t>(width, strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s));
    std::vector<float> hScores(static_cast<size_t>(nq * max_blocks), 0.0f);
    std::vector<int32_t> hSteps(static_cast<size_t>(nq) * strata::kernels::kStepCount, 0);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    for (int64_t q = 0; q < nq; ++q) {
        for (int64_t b = 0; b <= n_bid; ++b) hScores[static_cast<size_t>(q * max_blocks + b)] = nd(rng);
        int32_t* stp = &hSteps[static_cast<size_t>(q) * strata::kernels::kStepCount];
        stp[strata::kernels::kStepPos] = static_cast<int32_t>(n_kv - 1);
        stp[strata::kernels::kStepNKv] = static_cast<int32_t>(n_kv);
        stp[strata::kernels::kStepNBid] = static_cast<int32_t>(n_bid);
        stp[strata::kernels::kStepWidth] = static_cast<int32_t>(width);
    }
    float* dSc = nullptr; int32_t *dSteps = nullptr, *dIds_ref = nullptr, *dIds_cap = nullptr;
    ok = ok && ck(cudaMalloc(&dSc, hScores.size() * 4), "gSc") &&
               ck(cudaMalloc(&dSteps, hSteps.size() * 4), "gSt") &&
               ck(cudaMalloc(&dIds_ref, static_cast<size_t>(nq * cap) * 4), "gIr") &&
               ck(cudaMalloc(&dIds_cap, static_cast<size_t>(nq * cap) * 4), "gIc") &&
               ck(cudaMemcpy(dSc, hScores.data(), hScores.size() * 4, cudaMemcpyHostToDevice), "gcSc") &&
               ck(cudaMemcpy(dSteps, hSteps.data(), hSteps.size() * 4, cudaMemcpyHostToDevice), "gcSt");

    set_env("STRATA_QSA_TOPK_REG_NOSPILL", "0");
    if (ok) {
        strata::kernels::qsa_block_topk(dSc, dSteps, nq, max_blocks, cap, s, dIds_ref, st);
        ok = ck(cudaStreamSynchronize(st), "gsync_tkref");
    }

    // Cold graph capture with BOTH opt-in flags ON under cudaStreamCaptureModeGlobal
    set_env("STRATA_PF_GEMM_FUSED_SCALE_EPILOGUE", "1");
    set_env("STRATA_QSA_TOPK_REG_NOSPILL", "1");
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    bool cap_ok = ok;
    if (cap_ok) {
        cap_ok = ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "begin_cap");
        if (cap_ok) {
            const bool g_ok = gm.int8_per_row(dX, dW, dSw, dY_cap, T, N, K, ldy, 0.0f, K, nullptr);
            strata::kernels::qsa_block_topk(dSc, dSteps, nq, max_blocks, cap, s, dIds_cap, st);
            const bool e_ok = ck(cudaStreamEndCapture(st, &graph), "end_cap");
            cap_ok = g_ok && e_ok && (graph != nullptr);
        }
    }
    if (cap_ok) {
        cap_ok = ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "graph_inst") && (exec != nullptr);
    }
    if (cap_ok) {
        cap_ok = ck(cudaGraphLaunch(exec, st), "graph_launch") &&
                 ck(cudaStreamSynchronize(st), "graph_sync");
    }

    int32_t max_ulp = 0;
    int topk_diffs = 0;
    if (cap_ok) {
        std::vector<float> yr(static_cast<size_t>(T * ldy)), yc(static_cast<size_t>(T * ldy));
        cap_ok = ck(cudaMemcpy(yr.data(), dY_ref, y_bytes, cudaMemcpyDeviceToHost), "gdYr") &&
                 ck(cudaMemcpy(yc.data(), dY_cap, y_bytes, cudaMemcpyDeviceToHost), "gdYc");
        for (int64_t t = 0; cap_ok && t < T; ++t) {
            for (int64_t n = 0; n < N; ++n) {
                const int32_t u = ulp_diff(yr[static_cast<size_t>(t * ldy + n)], yc[static_cast<size_t>(t * ldy + n)]);
                if (u > max_ulp) max_ulp = u;
            }
        }
        std::vector<int32_t> ir(static_cast<size_t>(nq * cap)), ic(static_cast<size_t>(nq * cap));
        cap_ok = cap_ok &&
                 ck(cudaMemcpy(ir.data(), dIds_ref, ir.size() * 4, cudaMemcpyDeviceToHost), "gdIr") &&
                 ck(cudaMemcpy(ic.data(), dIds_cap, ic.size() * 4, cudaMemcpyDeviceToHost), "gdIc");
        for (int64_t q = 0; cap_ok && q < nq; ++q) {
            std::vector<int32_t> a(ir.begin() + q * cap, ir.begin() + q * cap + width);
            std::vector<int32_t> b(ic.begin() + q * cap, ic.begin() + q * cap + width);
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            for (int64_t i = 0; i < width; ++i) if (a[i] != b[i]) ++topk_diffs;
        }
    }

    if (exec) (void) cudaGraphExecDestroy(exec);
    if (graph) (void) cudaGraphDestroy(graph);
    (void) cudaFree(dX); (void) cudaFree(dW); (void) cudaFree(dSw); (void) cudaFree(dY_ref); (void) cudaFree(dY_cap);
    (void) cudaFree(dSc); (void) cudaFree(dSteps); (void) cudaFree(dIds_ref); (void) cudaFree(dIds_cap);

    const bool pass = cap_ok && max_ulp <= 1 && topk_diffs == 0;
    std::printf("  [%s] cold_cuda_graph_capture_global: gemm_max_ulp=%d topk_diffs=%d\n",
                pass ? "PASS" : "FAIL", max_ulp, topk_diffs);
    return pass;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    bool sanitizer_smoke = false;
    bool tau_prune_mode = false;
    bool bench_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitizer-smoke") == 0) sanitizer_smoke = true;
        else if (std::strcmp(argv[i], "--tau-prune") == 0) tau_prune_mode = true;
        else if (std::strcmp(argv[i], "--bench") == 0) bench_mode = true;
    }

    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("prefill_gemm_topk_parity: no CUDA device (skipped)\n");
        return 77;
    }

    if (tau_prune_mode) {
        set_env("STRATA_QSA_TAU_PRUNE", "0.05");
    } else {
        set_env("STRATA_QSA_TAU_PRUNE", "0");
    }

    cudaStream_t st = nullptr;
    if (!ck(cudaStreamCreate(&st), "stream")) return 1;

    std::mt19937 rng(20261218u);
    bool all_ok = true;

    if (!tau_prune_mode) {
        strata::prefill::Gemm gm;
        std::string err;
        if (!gm.init(st, 65536, err)) {
            std::fprintf(stderr, "FAIL: Gemm::init: %s\n", err.c_str());
            return 1;
        }

        std::printf("=== Part A: Fused INT8 GEMM Scale Epilogue Parity ===\n");
        all_ok = run_cold_cuda_graph_capture_test(gm, st, rng) && all_ok;
        if (sanitizer_smoke) {
            const GemmCase cases[] = {
                {   1,  256,  256, 0, 0.0f,  true, "smoke_T1_small"},
                {  65,  260,  272, 3, 0.0f,  true, "smoke_T65_oddtail_oddldy"},
                {  65,  260,  272, 4, 0.37f, true, "smoke_T65_beta_oddtail"},
                { 128, 1024,  256, 0, 0.0f, false, "smoke_T128_tilemed"},
                { 256, 2048,  256, 0, 0.0f, false, "smoke_T256_tilemed"},
                { 512, 4096,  256, 0, 0.0f, false, "smoke_T512_tilelarge"},
                { 512, 4096,  256, 0, 1.0f, false, "smoke_T512_tilelarge_beta"},
                {  33,  128,   68, 0, 0.0f,  true, "smoke_K68_fallback"},
            };
            for (const auto& c : cases) all_ok = run_gemm_case(gm, st, c, rng) && all_ok;
            all_ok = run_gemm_ticket_reuse_test(gm, st, rng) && all_ok;
        } else {
            const GemmCase cases[] = {
                {   1, 2048, 2048, 0, 0.0f, false, "M1_2048x2048"},
                {   1,  260,  272, 3, 0.0f,  true, "M1_oddtail_oddldy"},
                {  17,  132,   80, 0, 1.0f,  true, "M17_oddtail_beta1"},
                {  65, 2048, 2048, 0, 0.0f, false, "M65_2048x2048"},
                {  65, 4096, 2048, 0, 0.0f, false, "M65_4096x2048"},
                {  65,  260,  272, 4, 0.37f, true, "M65_oddtail_beta037"},
                { 137,  512, 1024, 0, 0.0f, false, "M137_512x1024"},
                { 256, 2048, 2048, 0, 0.0f, false, "M256_2048x2048"},
                { 256, 4096, 2048, 0, 0.0f, false, "M256_4096x2048"},
                { 256, 2048, 4096, 0, 1.0f, false, "M256_2048x4096_beta1"},
                { 513, 4096, 2048, 0, 0.0f, false, "M513_4096x2048_oddT"},
                {2048, 2048, 2048, 0, 0.0f, false, "M2048_2048x2048"},
                {2048, 4096, 2048, 0, 0.0f, false, "M2048_4096x2048"},
                {2048, 2048, 4096, 0, 0.0f, false, "M2048_2048x4096"},
                {2048, 6144, 2048, 0, 0.0f, false, "M2048_6144x2048"},
                {2048, 4096, 2048, 8, 0.5f, false, "M2048_4096x2048_ldy_beta"},
                {  65,   68,   48, 1, 0.0f,  true, "M65_68x48_oddldy"},
                {  65,  128,   68, 0, 0.0f,  true, "M65_K68_cublas_fallback"},
            };
            for (const auto& c : cases) all_ok = run_gemm_case(gm, st, c, rng) && all_ok;
            all_ok = run_gemm_ticket_reuse_test(gm, st, rng) && all_ok;
        }

        if (bench_mode && all_ok) {
            run_benchmarks(gm, st, rng);
        }
    }

    std::printf("=== Part B: Spill-Free Block Top-K Parity (%s) ===\n",
                tau_prune_mode ? "tau_prune=0.05" : "tau_prune=0");
    if (tau_prune_mode) {
        all_ok = run_topk_case(st, 8,  32768,   8193, 2048, ScorePattern::Realistic,     false, 0, "32K_tau_realistic", rng) && all_ok;
        all_ok = run_topk_case(st, 8, 131072,  32769, 2048, ScorePattern::Realistic,     false, 0, "131K_tau_realistic", rng) && all_ok;
        all_ok = run_topk_case(st, 8, 131072,  32769, 2048, ScorePattern::VerySparseTau, false, 0, "131K_tau_sparse_neg1", rng) && all_ok;
        all_ok = run_topk_case(st, 4, 131072,  32769, 2048, ScorePattern::AllEqualZero,  false, 0, "131K_tau_allzero_fb", rng) && all_ok;
        all_ok = run_topk_case(st, 4, 524288, 131073, 2048, ScorePattern::Realistic,     false, 0, "512K_tau_realistic", rng) && all_ok;
    } else if (sanitizer_smoke) {
        all_ok = run_topk_case(st, 4,  32768,   8193, 2048, ScorePattern::Realistic,     false, 0, "smoke_32K_real_align1", rng) && all_ok;
        all_ok = run_topk_case(st, 4,  32768,   8195, 2048, ScorePattern::HeavyTies,     false, 0, "smoke_32K_ties_align3", rng) && all_ok;
        all_ok = run_topk_case(st, 4, 131072,  32769, 2048, ScorePattern::Realistic,     false, 0, "smoke_131K_real", rng) && all_ok;
        all_ok = run_topk_case(st, 4, 131072,  32770, 2048, ScorePattern::AllEqualZero,  false, 0, "smoke_131K_allzero_fb", rng) && all_ok;
        all_ok = run_topk_case(st, 4, 131072,  32769, 2048, ScorePattern::SpecialFloats, false, 0, "smoke_131K_special", rng) && all_ok;
        all_ok = run_topk_case(st, 6, 131072,  32769, 2048, ScorePattern::HeavyTies,      true, 3, "smoke_131K_meta", rng) && all_ok;
        all_ok = run_topk_case(st, 2, 524288, 131073, 2048, ScorePattern::Realistic,     false, 0, "smoke_512K_real", rng) && all_ok;
    } else {
        // 32K (aligned + unaligned max_blocks%4 = 0,1,2,3 + ties + special + degenerate)
        all_ok = run_topk_case(st, 16,  32768,   8192 + 1, 2048, ScorePattern::Realistic,     false, 0, "32K_real_mod1", rng) && all_ok;
        all_ok = run_topk_case(st, 16,  32768,   8192 + 2, 2048, ScorePattern::HeavyTies,     false, 0, "32K_ties_mod2", rng) && all_ok;
        all_ok = run_topk_case(st, 16,  32768,   8192 + 3, 2048, ScorePattern::SpecialFloats, false, 0, "32K_special_mod3", rng) && all_ok;
        all_ok = run_topk_case(st,  8,  32768,   8192 + 4, 2048, ScorePattern::AllEqualZero,  false, 0, "32K_allzero_fallback", rng) && all_ok;
        all_ok = run_topk_case(st,  8,  32768,   8192 + 1, 2048, ScorePattern::AllEqualConst, false, 0, "32K_allconst_fallback", rng) && all_ok;
        // 131K (exact block_topk_reg_kernel<33> boundary!)
        all_ok = run_topk_case(st, 16, 131072,  32768 + 1, 2048, ScorePattern::Realistic,     false, 0, "131K_real_mod1", rng) && all_ok;
        all_ok = run_topk_case(st, 16, 131072,  32768 + 3, 2048, ScorePattern::HeavyTies,     false, 0, "131K_ties_mod3", rng) && all_ok;
        all_ok = run_topk_case(st,  8, 131072,  32768 + 2, 2048, ScorePattern::SpecialFloats, false, 0, "131K_special_mod2", rng) && all_ok;
        all_ok = run_topk_case(st,  8, 131072,  32768 + 1, 2048, ScorePattern::AllEqualConst, false, 0, "131K_allconst_fallback", rng) && all_ok;
        all_ok = run_topk_case(st, 12, 131072,  32768 + 1, 2048, ScorePattern::HeavyTies,      true, 7, "131K_meta_active7_cap12", rng) && all_ok;
        // 512K (long context!)
        all_ok = run_topk_case(st,  8, 524288, 131072 + 1, 2048, ScorePattern::Realistic,     false, 0, "512K_real_mod1", rng) && all_ok;
        all_ok = run_topk_case(st,  8, 524288, 131072 + 3, 2048, ScorePattern::HeavyTies,     false, 0, "512K_ties_mod3", rng) && all_ok;
        all_ok = run_topk_case(st,  4, 524288, 131072 + 2, 2048, ScorePattern::AllEqualZero,  false, 0, "512K_allzero_fallback", rng) && all_ok;
        all_ok = run_topk_case(st,  6, 524288, 131072 + 1, 2048, ScorePattern::Realistic,      true, 4, "512K_meta_active4_cap6", rng) && all_ok;
    }

    (void) cudaStreamDestroy(st);
    if (!all_ok) {
        std::fprintf(stderr, "prefill_gemm_topk_parity: FAILED\n");
        return 1;
    }
    std::printf("prefill_gemm_topk_parity: ALL PASS\n");
    return 0;
}
#endif
