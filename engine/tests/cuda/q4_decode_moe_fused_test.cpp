// q4_decode_moe_fused_test.cpp - Parity, invariance, sanitizer, and timing test for
// STRATA_QWEN4_DECODE_MOE_FUSED_IQ=1 (small-M register-level IQ LUT dequant + indirect-indexed grouped GEMM).
//
// Compares fused::experts_native with STRATA_QWEN4_DECODE_MOE_FUSED_IQ=1 directly against the engine's unfused
// FP16 fallback path (iq_dequant_gu_f16 + iq_dequant_f16 + gather_rows16 + Gemm::f16 (cutlass_80_wmma) +
// swiglu_interleaved + Gemm::f16), checking max_abs <= 1e-3 across all 5 signed IQ formats, small-M shapes
// (T = 1..127), skewed boundary m_e in {0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 48, 64}, all-zero tokens, and
// 2-byte aligned (non-4-byte aligned) expert blobs.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/moe_fused_iq.hpp"

#include "ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {
namespace fused = strata::prefill::fused;
namespace kern = strata::kernels;
namespace pf = strata::prefill;

constexpr int N = fused::kMoeEmbd;
constexpr int FF = fused::kMoeFF;
constexpr int FF2 = fused::kMoeGuRows;
constexpr int K = (int) strata::core::kCompiledGeometry.n_expert_used;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

void set_env_s(const char* name, const char* val) {
    if (val == nullptr) unsetenv(name);
    else setenv(name, val, 1);
}

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { ck(cudaMalloc(&p, std::max<size_t>(n, 16)), "cudaMalloc"); }
    ~Dev() { (void) cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    template <typename T> T* as() const { return reinterpret_cast<T*>(p); }
};

struct Pair {
    ggml_type gu, d;
    const char* name;
};

size_t row_bytes(ggml_type t, int cols) {
    return (size_t) (cols / ggml_blck_size(t)) * ggml_type_size(t);
}

void fill_iq_matrix(ggml_type t, int rows, int cols, float scale_d, std::mt19937& rng, uint8_t* dst) {
    const int nb_row = cols / (int) ggml_blck_size(t);
    const size_t bs = ggml_type_size(t);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> scale_u(0.4f * scale_d, 1.0f * scale_d);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb_row; ++b) {
            uint8_t* bp = dst + ((size_t) r * (size_t) nb_row + (size_t) b) * bs;
            for (size_t i = 2; i < bs; ++i) bp[i] = (uint8_t) byte_d(rng);
            const uint16_t dh = ggml_fp32_to_fp16(scale_u(rng));
            std::memcpy(bp, &dh, 2);
        }
    }
}

struct ExpertPool {
    fused::NativeGeom geo{};
    size_t blob_bytes = 0;
    size_t stride = 0;
    Dev mem;
    std::vector<const uint8_t*> ptrs;

    ExpertPool(const Pair& pr, int E, size_t shift, std::mt19937& rng)
        : mem(16) {
        geo.gu_type = (int) pr.gu;
        geo.d_type = (int) pr.d;
        geo.gu_row = row_bytes(pr.gu, N);
        geo.d_row = row_bytes(pr.d, FF);
        const size_t g_bytes = (size_t) FF * geo.gu_row;
        const size_t u_bytes = (size_t) FF * geo.gu_row;
        const size_t d_bytes = (size_t) N * geo.d_row;
        geo.up_off = (g_bytes + 15u) & ~15u;
        geo.down_off = (geo.up_off + u_bytes + 15u) & ~15u;
        blob_bytes = (geo.down_off + d_bytes + 15u) & ~15u;
        stride = ((blob_bytes + shift + 255u) & ~255u);

        // Scales calibrated so gate/up/down outputs are O(1), matching real Qwen4 layer activations.
        // IQ3_XXS grid magnitudes average ~20 -> d ~ 1 / (20 * sqrt(K)).
        auto scale_for = [](ggml_type t) -> float {
            switch (t) {
                case GGML_TYPE_IQ3_XXS: return 2.5e-4f;
                case GGML_TYPE_IQ3_S:   return 2.5e-4f;
                case GGML_TYPE_IQ2_XXS: return 5.0e-4f;
                case GGML_TYPE_IQ2_XS:  return 5.0e-4f;
                case GGML_TYPE_IQ2_S:   return 5.0e-4f;
                default:                return 2.5e-4f;
            }
        };
        const float d_gu = scale_for(pr.gu);
        const float d_dn = scale_for(pr.d);

        std::vector<uint8_t> host((size_t) E * stride, 0);
        for (int e = 0; e < E; ++e) {
            uint8_t* b = host.data() + (size_t) e * stride + shift;
            fill_iq_matrix(pr.gu, FF, N, d_gu, rng, b);
            fill_iq_matrix(pr.gu, FF, N, d_gu, rng, b + geo.up_off);
            fill_iq_matrix(pr.d, N, FF, d_dn, rng, b + geo.down_off);
        }
        cudaFree(mem.p);
        mem.p = nullptr;
        ck(cudaMalloc(&mem.p, host.size()), "pool malloc");
        ck(cudaMemcpy(mem.p, host.data(), host.size(), cudaMemcpyHostToDevice), "pool h2d");
        ptrs.resize((size_t) E);
        for (int e = 0; e < E; ++e) ptrs[(size_t) e] = mem.as<uint8_t>() + (size_t) e * stride + shift;
    }
};

std::vector<float> make_x(int T, std::mt19937& rng, int zero_tok) {
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x((size_t) T * N);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < N; ++c) x[(size_t) t * N + c] = (t == zero_tok) ? 0.0f : nd(rng);
    }
    return x;
}

std::vector<int32_t> make_uniform_ids(int T, int E, std::mt19937& rng) {
    std::vector<int32_t> ids((size_t) T * K);
    std::vector<int32_t> perm((size_t) E);
    for (int e = 0; e < E; ++e) perm[(size_t) e] = e;
    for (int t = 0; t < T; ++t) {
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int k = 0; k < K; ++k) ids[(size_t) t * K + k] = perm[(size_t) k];
    }
    return ids;
}

// Explicit skewed routing hitting exact edge counts {0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 48, 64}.
std::vector<int32_t> make_skewed_ids(int& T_out, int& E_out) {
    const int counts[] = {0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 48, 64, 0, 2, 16, 0};
    E_out = 16;
    int total = 0;
    for (int c : counts) total += c;
    // Pad total to a multiple of K on expert 15
    const int rem = (K - (total % K)) % K;
    const int rows = total + rem;
    T_out = rows / K;
    std::vector<int32_t> ids;
    ids.reserve((size_t) rows);
    for (int e = 0; e < E_out; ++e) {
        const int c = counts[e] + (e == 15 ? rem : 0);
        for (int i = 0; i < c; ++i) ids.push_back(e);
    }
    return ids;
}

struct DiffStats {
    double max_abs = 0.0;
    double max_ref = 0.0;
    double rel_rms = 0.0;
    int nans = 0;
};

DiffStats compare_vecs(const std::vector<float>& ref, const std::vector<float>& got) {
    DiffStats st;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) {
            ++st.nans;
            continue;
        }
        const double ar = std::abs((double) ref[i]);
        if (ar > st.max_ref) st.max_ref = ar;
        const double d = std::abs((double) ref[i] - (double) got[i]);
        if (d > st.max_abs) st.max_abs = d;
        num += d * d;
        den += (double) ref[i] * (double) ref[i];
    }
    st.rel_rms = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    return st;
}

// Run unfused dequant+wmma (exact prefill.cpp fp16_l sequence) into the same row layout as fused::group.
std::vector<float> run_dequant_wmma(const Pair& pr, const ExpertPool& pool, int E, int64_t rows,
                                    const std::vector<int32_t>& h_off, const uint16_t* x16_dev,
                                    const int32_t* src_dev, pf::Gemm& gemm, cudaStream_t s) {
    Dev dq_gu((size_t) FF2 * N * sizeof(uint16_t));
    Dev dq_d((size_t) N * FF * sizeof(uint16_t));
    Dev xs((size_t) rows * N * sizeof(uint16_t));
    Dev gu((size_t) rows * FF2 * sizeof(float));
    Dev hh((size_t) rows * FF * sizeof(uint16_t));
    Dev dm((size_t) rows * N * sizeof(float));
    ck(cudaMemsetAsync(dm.p, 0, (size_t) rows * N * sizeof(float), s), "ref zero dm");

    for (int e = 0; e < E; ++e) {
        const int64_t r0 = h_off[(size_t) e];
        const int64_t nr = h_off[(size_t) e + 1] - r0;
        if (nr <= 0) continue;
        const uint8_t* bl = pool.ptrs[(size_t) e];
        kern::iq_dequant_gu_f16((int) pr.gu, bl, bl + pool.geo.up_off, FF, N, dq_gu.as<uint16_t>(), s, nullptr);
        kern::iq_dequant_f16((int) pr.d, bl + pool.geo.down_off, (int64_t) N * FF, dq_d.as<uint16_t>(), s, nullptr);
        pf::gather_rows16(x16_dev, src_dev + r0, xs.as<uint16_t>() + r0 * N, nr, N, s);
        gemm.f16(xs.as<uint16_t>() + r0 * N, dq_gu.as<uint16_t>(), gu.as<float>() + r0 * FF2, nr, FF2, N);
        pf::swiglu_interleaved(gu.as<float>() + r0 * FF2, hh.as<uint16_t>() + r0 * FF, nr, s);
        gemm.f16(hh.as<uint16_t>() + r0 * FF, dq_d.as<uint16_t>(), dm.as<float>() + r0 * N, nr, N, FF);
    }
    ck(cudaStreamSynchronize(s), "ref sync");
    std::vector<float> out((size_t) rows * N);
    ck(cudaMemcpy(out.data(), dm.p, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "ref d2h");
    return out;
}

std::vector<float> run_fused(const ExpertPool& pool, int E, int64_t rows, const void* scratch, const void* xa,
                             const uint16_t* x16_dev, const int32_t* src_dev, void* ha16, size_t h16_bytes,
                             float* dm_dev, cudaStream_t s) {
    ck(cudaMemsetAsync(dm_dev, 0, (size_t) rows * N * sizeof(float), s), "fused zero dm");
    fused::p1a_input(x16_dev, h16_bytes);
    for (int e0 = 0; e0 < E; e0 += fused::kBatchRoom) {
        fused::WideBatch wb;
        wb.e0 = e0;
        wb.e1 = std::min(E, e0 + fused::kBatchRoom);
        for (int e = wb.e0; e < wb.e1; ++e) wb.blob[e - wb.e0] = pool.ptrs[(size_t) e];
        fused::experts_native(wb, pool.geo, E, rows, scratch, xa, src_dev, ha16, dm_dev, s);
    }
    fused::p1a_input(nullptr, 0);
    ck(cudaStreamSynchronize(s), "fused sync");
    std::vector<float> out((size_t) rows * N);
    ck(cudaMemcpy(out.data(), dm_dev, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "fused d2h");
    return out;
}

std::vector<float> run_fused_batch(const ExpertPool& pool, int E, int64_t rows, const void* scratch, const void* xa,
                                   const uint16_t* x16_dev, const int32_t* src_dev, void* ha16, size_t h16_bytes,
                                   float* dm_dev, cudaStream_t s) {
    ck(cudaMemsetAsync(dm_dev, 0, (size_t) rows * N * sizeof(float), s), "fused_b zero dm");
    fused::p1a_input(x16_dev, h16_bytes);
    for (int e0 = 0; e0 < E; e0 += fused::kMaxBatch) {
        fused::Batch b;
        b.e0 = e0;
        b.e1 = std::min(E, e0 + fused::kMaxBatch);
        for (int e = b.e0; e < b.e1; ++e) b.blob[e - b.e0] = pool.ptrs[(size_t) e];
        fused::experts_native(b, pool.geo, E, rows, scratch, xa, src_dev, ha16, dm_dev, s);
    }
    fused::p1a_input(nullptr, 0);
    ck(cudaStreamSynchronize(s), "fused_b sync");
    std::vector<float> out((size_t) rows * N);
    ck(cudaMemcpy(out.data(), dm_dev, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "fused_b d2h");
    return out;
}

void verify_case(const Pair& pr, const ExpertPool& pool, int T, int E, const std::vector<int32_t>& ids,
                 const char* label, std::mt19937& rng, pf::Gemm& gemm, cudaStream_t s, bool check_invariance, int sm_ver) {
    const int64_t rows = (int64_t) T * K;
    const std::vector<float> xf = make_x(T, rng, T > 2 ? 1 : -1);
    std::vector<uint16_t> xh(xf.size());
    for (size_t i = 0; i < xf.size(); ++i) xh[i] = ggml_fp32_to_fp16(xf[i]);

    Dev x16_dev(xh.size() * sizeof(uint16_t));
    Dev ids_dev(ids.size() * sizeof(int32_t));
    Dev scratch(fused::group_bytes(rows, E));
    Dev slot_dev((size_t) rows * sizeof(int32_t));
    Dev src_dev((size_t) rows * sizeof(int32_t));
    Dev xa_dev(fused::act_bytes(T, N));
    const size_t h16_bytes = (size_t) rows * FF * sizeof(uint16_t);
    Dev ha16_dev(h16_bytes);
    Dev dm_dev((size_t) rows * N * sizeof(float));

    ck(cudaMemcpy(x16_dev.p, xh.data(), xh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "x16 h2d");
    ck(cudaMemcpy(ids_dev.p, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "ids h2d");

    fused::group(ids_dev.as<int32_t>(), rows, K, E, scratch.p, slot_dev.as<int32_t>(), src_dev.as<int32_t>(), s);
    ck(cudaStreamSynchronize(s), "group sync");

    // Read tb.off = scratch + E ints (length E + 1)
    std::vector<int32_t> h_off((size_t) E + 1);
    ck(cudaMemcpy(h_off.data(), scratch.as<int32_t>() + E, ((size_t) E + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost), "off d2h");

    // 1. Unfused dequant+wmma reference
    const std::vector<float> ref = run_dequant_wmma(pr, pool, E, rows, h_off, x16_dev.as<uint16_t>(), src_dev.as<int32_t>(), gemm, s);

    // 2a. STRATA_QWEN4_DECODE_MOE_FUSED_IQ=1 (Hybrid exact: M==1 GEMV + M>=2 split-K HMMA, 0-ULP across M in [1,64])
    set_env_s("STRATA_QWEN4_DECODE_MOE_FUSED_IQ", "1");
    const std::vector<float> got = run_fused(pool, E, rows, scratch.p, xa_dev.p, x16_dev.as<uint16_t>(),
                                             src_dev.as<int32_t>(), ha16_dev.p, h16_bytes, dm_dev.as<float>(), s);
    const DiffStats st = compare_vecs(ref, got);
    int64_t bit_diff_m1_64 = 0, elems_m1_64 = 0;
    for (int e = 0; e < E; ++e) {
        const int m_e = h_off[(size_t) e + 1] - h_off[(size_t) e];
        if (m_e >= 1 && m_e <= 64) {
            for (int r = h_off[(size_t) e]; r < h_off[(size_t) e + 1]; ++r) {
                for (int c = 0; c < N; ++c) {
                    const size_t idx = (size_t) r * N + c;
                    uint32_t u0 = 0, u1 = 0;
                    std::memcpy(&u0, &ref[idx], 4);
                    std::memcpy(&u1, &got[idx], 4);
                    if (u0 != u1) ++bit_diff_m1_64;
                    ++elems_m1_64;
                }
            }
        }
    }
    // 2b. STRATA_QWEN4_DECODE_MOE_FUSED_IQ=2 (Pure small-M FMA across all M)
    set_env_s("STRATA_QWEN4_DECODE_MOE_FUSED_IQ", "2");
    const std::vector<float> got2 = run_fused(pool, E, rows, scratch.p, xa_dev.p, x16_dev.as<uint16_t>(),
                                              src_dev.as<int32_t>(), ha16_dev.p, h16_bytes, dm_dev.as<float>(), s);
    const DiffStats st2 = compare_vecs(ref, got2);
    std::printf("  [PARITY] %-16s %-14s T=%-3d E=%-3d m1(max=%.2e rms=%.2e m1_64_bdiff=%lld/%lld) m2(max=%.2e rms=%.2e) nans=%d\n",
                pr.name, label, T, E, st.max_abs, st.rel_rms, (long long) bit_diff_m1_64, (long long) elems_m1_64,
                st2.max_abs, st2.rel_rms, st.nans + st2.nans);
    if (st.nans != 0 || st.max_abs > 1e-4 || st.rel_rms > 1e-4) {
        throw std::runtime_error(std::string("PARITY(m=1) FAIL: ") + pr.name + " " + label +
                                 " max_abs=" + std::to_string(st.max_abs) + " rms=" + std::to_string(st.rel_rms));
    }
    if (sm_ver == 89 && bit_diff_m1_64 != 0) {
        throw std::runtime_error(std::string("0-ULP M in [1,64] FAIL: ") + pr.name + " " + label +
                                 " bit_diff=" + std::to_string(bit_diff_m1_64));
    }
    if (st2.nans != 0 || st2.max_abs > 3e-4 || st2.rel_rms > 2e-4) {
        throw std::runtime_error(std::string("PARITY(m=2) FAIL: ") + pr.name + " " + label +
                                 " max_abs=" + std::to_string(st2.max_abs) + " rms=" + std::to_string(st2.rel_rms));
    }

    // 3. Batch (fz_staged) overload bit-exactness + default=0 invariance check
    if (check_invariance) {
        set_env_s("STRATA_QWEN4_DECODE_MOE_FUSED_IQ", "1");
        const std::vector<float> got_b = run_fused_batch(pool, E, rows, scratch.p, xa_dev.p, x16_dev.as<uint16_t>(),
                                                         src_dev.as<int32_t>(), ha16_dev.p, h16_bytes, dm_dev.as<float>(), s);
        if (std::memcmp(got.data(), got_b.data(), got.size() * sizeof(float)) != 0) {
            throw std::runtime_error(std::string("BATCH-OVERLOAD FAIL: Batch != WideBatch on ") + pr.name);
        }
        set_env_s("STRATA_QWEN4_DECODE_MOE_FUSED_IQ", nullptr);
        const std::vector<float> base_unset = run_fused(pool, E, rows, scratch.p, xa_dev.p, x16_dev.as<uint16_t>(),
                                                        src_dev.as<int32_t>(), ha16_dev.p, h16_bytes, dm_dev.as<float>(), s);
        set_env_s("STRATA_QWEN4_DECODE_MOE_FUSED_IQ", "0");
        const std::vector<float> base_zero = run_fused(pool, E, rows, scratch.p, xa_dev.p, x16_dev.as<uint16_t>(),
                                                       src_dev.as<int32_t>(), ha16_dev.p, h16_bytes, dm_dev.as<float>(), s);
        if (std::memcmp(base_unset.data(), base_zero.data(), base_unset.size() * sizeof(float)) != 0) {
            throw std::runtime_error(std::string("INVARIANCE FAIL: unset != 0 on ") + pr.name);
        }
        // Also verify smallm matches native_f16a_kernel within 1e-3
        const DiffStats st0 = compare_vecs(base_zero, got);
        if (st0.nans != 0 || st0.max_abs > 1e-3) {
            throw std::runtime_error(std::string("VS-F16A FAIL: ") + pr.name + " max_abs=" + std::to_string(st0.max_abs));
        }
    }
    set_env_s("STRATA_QWEN4_DECODE_MOE_FUSED_IQ", "0");
}

void run_bench(pf::Gemm& gemm, cudaStream_t s) {
    const Pair pr{GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS, "IQ3_XXS/IQ3_XXS"};
    const int E = 256;
    std::mt19937 rng(4242);
    ExpertPool pool(pr, E, 0, rng);
    const int Ts[] = {1, 4, 8, 16, 32, 64, 75, 96, 115, 128, 160, 200};
    std::printf("\n=== Benchmark: IQ3_XXS/IQ3_XXS (E=256, K=%d, N=%d, FF=%d) ===\n", K, N, FF);
    std::printf("  %-5s  %-10s  %-10s  %-10s  %-10s  %-9s  %-9s\n", "T", "deq+wmma", "f16a(0)", "hyb(=1)", "sm(=2)", "hyb/wmma", "sm/wmma");
    cudaEvent_t ea, eb;
    ck(cudaEventCreate(&ea), "ea");
    ck(cudaEventCreate(&eb), "eb");

    for (int T : Ts) {
        const int64_t rows = (int64_t) T * K;
        const std::vector<float> xf = make_x(T, rng, -1);
        std::vector<uint16_t> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = ggml_fp32_to_fp16(xf[i]);
        const std::vector<int32_t> ids = make_uniform_ids(T, E, rng);

        Dev x16_dev(xh.size() * sizeof(uint16_t));
        Dev ids_dev(ids.size() * sizeof(int32_t));
        Dev scratch(fused::group_bytes(rows, E));
        Dev slot_dev((size_t) rows * sizeof(int32_t));
        Dev src_dev((size_t) rows * sizeof(int32_t));
        Dev xa_dev(fused::act_bytes(T, N));
        const size_t h16_bytes = (size_t) rows * FF * sizeof(uint16_t);
        Dev ha16_dev(h16_bytes);
        Dev dm_dev((size_t) rows * N * sizeof(float));

        ck(cudaMemcpy(x16_dev.p, xh.data(), xh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "x16");
        ck(cudaMemcpy(ids_dev.p, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "ids");
        fused::group(ids_dev.as<int32_t>(), rows, K, E, scratch.p, slot_dev.as<int32_t>(), src_dev.as<int32_t>(), s);
        ck(cudaStreamSynchronize(s), "group");
        std::vector<int32_t> h_off((size_t) E + 1);
        ck(cudaMemcpy(h_off.data(), scratch.as<int32_t>() + E, ((size_t) E + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost), "off");

        auto time_fn = [&](auto fn) -> float {
            fn(); fn();
            ck(cudaStreamSynchronize(s), "warm");
            std::vector<float> ms_v;
            for (int it = 0; it < 9; ++it) {
                ck(cudaEventRecord(ea, s), "ea");
                fn();
                ck(cudaEventRecord(eb, s), "eb");
                ck(cudaEventSynchronize(eb), "eb");
                float ms = 0.0f;
                ck(cudaEventElapsedTime(&ms, ea, eb), "elapsed");
                ms_v.push_back(ms);
            }
            std::sort(ms_v.begin(), ms_v.end());
            return ms_v[ms_v.size() / 2];
        };

        // 1. dequant + wmma
        Dev dq_gu((size_t) FF2 * N * sizeof(uint16_t));
        Dev dq_d((size_t) N * FF * sizeof(uint16_t));
        Dev xs((size_t) rows * N * sizeof(uint16_t));
        Dev gu((size_t) rows * FF2 * sizeof(float));
        Dev hh((size_t) rows * FF * sizeof(uint16_t));
        const float ms_wmma = time_fn([&] {
            for (int e = 0; e < E; ++e) {
                const int64_t r0 = h_off[(size_t) e], nr = h_off[(size_t) e + 1] - r0;
                if (nr <= 0) continue;
                const uint8_t* bl = pool.ptrs[(size_t) e];
                kern::iq_dequant_gu_f16((int) pr.gu, bl, bl + pool.geo.up_off, FF, N, dq_gu.as<uint16_t>(), s, nullptr);
                kern::iq_dequant_f16((int) pr.d, bl + pool.geo.down_off, (int64_t) N * FF, dq_d.as<uint16_t>(), s, nullptr);
                pf::gather_rows16(x16_dev.as<uint16_t>(), src_dev.as<int32_t>() + r0, xs.as<uint16_t>() + r0 * N, nr, N, s);
                gemm.f16(xs.as<uint16_t>() + r0 * N, dq_gu.as<uint16_t>(), gu.as<float>() + r0 * FF2, nr, FF2, N);
                pf::swiglu_interleaved(gu.as<float>() + r0 * FF2, hh.as<uint16_t>() + r0 * FF, nr, s);
                gemm.f16(hh.as<uint16_t>() + r0 * FF, dq_d.as<uint16_t>(), dm_dev.as<float>() + r0 * N, nr, N, FF);
            }
        });

        auto launch_f = [&](const char* env_v) {
            set_env_s("STRATA_QWEN4_DECODE_MOE_FUSED_IQ", env_v);
            fused::p1a_input(x16_dev.as<uint16_t>(), h16_bytes);
            fused::WideBatch wb;
            wb.e0 = 0;
            wb.e1 = E;
            for (int e = 0; e < E; ++e) wb.blob[e] = pool.ptrs[(size_t) e];
            fused::experts_native(wb, pool.geo, E, rows, scratch.p, xa_dev.p, src_dev.as<int32_t>(), ha16_dev.p, dm_dev.as<float>(), s);
            fused::p1a_input(nullptr, 0);
        };

        const float ms_f0 = time_fn([&] { launch_f("0"); });
        const float ms_m1 = time_fn([&] { launch_f("1"); });
        const float ms_m2 = time_fn([&] { launch_f("2"); });
        std::printf("  %-5d  %7.3f ms  %7.3f ms  %7.3f ms  %7.3f ms  %7.2fx   %7.2fx\n",
                    T, ms_wmma, ms_f0, ms_m1, ms_m2, ms_wmma / ms_m1, ms_wmma / ms_m2);
    }
    ck(cudaEventDestroy(ea), "da");
    ck(cudaEventDestroy(eb), "db");
    set_env_s("STRATA_QWEN4_DECODE_MOE_FUSED_IQ", "0");
}

void run_standalone_fallback_tests(pf::Gemm& gemm, cudaStream_t s, int sm_ver) {
    // Runs in a fresh process where STRATA_QWEN4_PF_MOE_GROUPED=0 (so q4_pf_moe_grouped() caches false)
    // and STRATA_QWEN4_DECODE_MOE_FUSED_IQ=1, verifying BOTH F16A standalone and INT8 fallback (x16=nullptr)
    // across NT=256 IQ-down (IQ3_XXS) and kMaxBatch->NT=512 IQ-down (IQ2_S) without misinterpreting weights as IQ4_NL.
    std::mt19937 rng(98765);
    const std::vector<Pair> pairs = {
        {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS, "IQ3_XXS/IQ3_XXS"},
        {GGML_TYPE_IQ2_S,   GGML_TYPE_IQ2_S,   "IQ2_S/IQ2_S"},
    };
    const int E = 32;
    const int T = 8;
    const int64_t rows = (int64_t) T * K;
    for (const Pair& pr : pairs) {
        ExpertPool pool(pr, E, /*shift=*/2, rng);
        const std::vector<int32_t> ids = make_uniform_ids(T, E, rng);
        const std::vector<float> xf = make_x(T, rng, 1);
        std::vector<uint16_t> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = ggml_fp32_to_fp16(xf[i]);

        Dev xf_dev(xf.size() * sizeof(float));
        Dev x16_dev(xh.size() * sizeof(uint16_t));
        Dev ids_dev(ids.size() * sizeof(int32_t));
        Dev scratch(fused::group_bytes(rows, E));
        Dev slot_dev((size_t) rows * sizeof(int32_t));
        Dev src_dev((size_t) rows * sizeof(int32_t));
        Dev xa_dev(fused::act_bytes(T, N));
        const size_t h16_bytes = (size_t) rows * FF * sizeof(uint16_t);
        const size_t ha_bytes = std::max(h16_bytes, fused::act_bytes(rows, FF));
        Dev ha_dev(ha_bytes);
        Dev dm_dev((size_t) rows * N * sizeof(float));

        ck(cudaMemcpy(xf_dev.p, xf.data(), xf.size() * sizeof(float), cudaMemcpyHostToDevice), "sf xf h2d");
        ck(cudaMemcpy(x16_dev.p, xh.data(), xh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "sf x16 h2d");
        ck(cudaMemcpy(ids_dev.p, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "sf ids h2d");

        fused::quantize_act_native(xf_dev.as<float>(), T, N, xa_dev.p, s);
        fused::group(ids_dev.as<int32_t>(), rows, K, E, scratch.p, slot_dev.as<int32_t>(), src_dev.as<int32_t>(), s);
        ck(cudaStreamSynchronize(s), "sf group sync");

        std::vector<int32_t> h_off((size_t) E + 1);
        ck(cudaMemcpy(h_off.data(), scratch.as<int32_t>() + E, ((size_t) E + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost), "sf off d2h");
        const std::vector<float> ref = run_dequant_wmma(pr, pool, E, rows, h_off, x16_dev.as<uint16_t>(), src_dev.as<int32_t>(), gemm, s);

        // 1. Standalone F16A (x16 != nullptr) -> 0-ULP on sm_89
        const std::vector<float> got_f16a = run_fused(pool, E, rows, scratch.p, xa_dev.p, x16_dev.as<uint16_t>(),
                                                      src_dev.as<int32_t>(), ha_dev.p, h16_bytes, dm_dev.as<float>(), s);
        const DiffStats st_f16a = compare_vecs(ref, got_f16a);
        if (st_f16a.nans != 0 || st_f16a.max_abs > 1e-4 || (sm_ver == 89 && std::memcmp(ref.data(), got_f16a.data(), ref.size() * sizeof(float)) != 0)) {
            throw std::runtime_error(std::string("STANDALONE-F16A FAIL: ") + pr.name + " max_abs=" + std::to_string(st_f16a.max_abs));
        }

        // 2. Standalone INT8 fallback (x16 == nullptr -> f16a_ok == false) via WideBatch AND Batch
        auto run_fb_wide = [&]() {
            ck(cudaMemsetAsync(dm_dev.p, 0, (size_t) rows * N * sizeof(float), s), "sf zero dm w");
            fused::p1a_input(nullptr, 0);
            fused::WideBatch wb;
            wb.e0 = 0;
            wb.e1 = E;
            for (int e = 0; e < E; ++e) wb.blob[e] = pool.ptrs[(size_t) e];
            fused::experts_native(wb, pool.geo, E, rows, scratch.p, xa_dev.p, src_dev.as<int32_t>(), ha_dev.p, dm_dev.as<float>(), s);
            ck(cudaStreamSynchronize(s), "sf fb wide sync");
            std::vector<float> out((size_t) rows * N);
            ck(cudaMemcpy(out.data(), dm_dev.p, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "sf fb wide d2h");
            return out;
        };
        auto run_fb_batch = [&]() {
            ck(cudaMemsetAsync(dm_dev.p, 0, (size_t) rows * N * sizeof(float), s), "sf zero dm b");
            fused::p1a_input(nullptr, 0);
            fused::Batch b;
            b.e0 = 0;
            b.e1 = E;
            for (int e = 0; e < E; ++e) b.blob[e] = pool.ptrs[(size_t) e];
            fused::experts_native(b, pool.geo, E, rows, scratch.p, xa_dev.p, src_dev.as<int32_t>(), ha_dev.p, dm_dev.as<float>(), s);
            ck(cudaStreamSynchronize(s), "sf fb batch sync");
            std::vector<float> out((size_t) rows * N);
            ck(cudaMemcpy(out.data(), dm_dev.p, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "sf fb batch d2h");
            return out;
        };
        const std::vector<float> fb_w = run_fb_wide();
        const std::vector<float> fb_b = run_fb_batch();
        const DiffStats st_w = compare_vecs(ref, fb_w);
        const DiffStats st_b = compare_vecs(ref, fb_b);
        std::printf("  [STANDALONE-FB] %-16s f16a(max=%.2e) fb_wide(max=%.2e rms=%.2e) fb_batch(max=%.2e rms=%.2e) nans=%d\n",
                    pr.name, st_f16a.max_abs, st_w.max_abs, st_w.rel_rms, st_b.max_abs, st_b.rel_rms,
                    st_f16a.nans + st_w.nans + st_b.nans);
        if (st_w.nans != 0 || st_w.max_abs > 0.08 || st_w.rel_rms > 0.03 ||
            st_b.nans != 0 || st_b.max_abs > 0.08 || st_b.rel_rms > 0.03) {
            throw std::runtime_error(std::string("STANDALONE-FALLBACK FAIL: ") + pr.name +
                                     " wide_max=" + std::to_string(st_w.max_abs) + " batch_max=" + std::to_string(st_b.max_abs));
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
#ifndef STRATA_Q4_OPT
    std::printf("q4_decode_moe_fused_test: skipped (STRATA_Q4_OPT not defined)\n");
    return 77;
#else
    try {
        bool sanitizer = false, bench = false, standalone_fallback = false;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--sanitizer") == 0) sanitizer = true;
            else if (std::strcmp(argv[i], "--bench") == 0) bench = true;
            else if (std::strcmp(argv[i], "--standalone-fallback") == 0) standalone_fallback = true;
        }
#if !defined(_WIN32)
        if (!sanitizer && !standalone_fallback) {
            const pid_t pid = fork();
            if (pid < 0) throw std::runtime_error("fork failed for standalone fallback test");
            if (pid == 0) {
                char arg1[] = "--standalone-fallback";
                char* child_argv[] = {argv[0], arg1, nullptr};
                execvp(argv[0], child_argv);
                _exit(127);
            }
            int status = 0;
            if (waitpid(pid, &status, 0) < 0 || !WIFEXITED(status) || (WEXITSTATUS(status) != 0 && WEXITSTATUS(status) != 77)) {
                throw std::runtime_error("standalone fallback subprocess failed");
            }
        }
#endif
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
            std::printf("q4_decode_moe_fused_test: skipped (no CUDA device)\n");
            return 77;
        }
        cudaDeviceProp prop{};
        ck(cudaGetDeviceProperties(&prop, 0), "props");
        if (prop.major * 10 + prop.minor < 80) {
            std::printf("q4_decode_moe_fused_test: skipped (sm_%d%d < sm_80)\n", prop.major, prop.minor);
            return 77;
        }
        std::printf("q4_decode_moe_fused_test%s on %s (sm_%d%d, %d SMs)\n",
                    standalone_fallback ? " [standalone-fallback]" : "",
                    prop.name, prop.major, prop.minor, prop.multiProcessorCount);

        set_env_s("STRATA_PF_FUSED", "1");
        set_env_s("STRATA_PF_FUSED_NT", "256");
        if (standalone_fallback) {
            set_env_s("STRATA_QWEN4_PF_MOE_GROUPED", "0");
            set_env_s("STRATA_QWEN4_DECODE_MOE_FUSED_IQ", "1");
            cudaStream_t s = nullptr;
            ck(cudaStreamCreate(&s), "stream");
            {
                pf::Gemm gemm;
                std::string err;
                if (!gemm.init(s, 1024, err)) throw std::runtime_error("gemm.init: " + err);
                run_standalone_fallback_tests(gemm, s, prop.major * 10 + prop.minor);
            }
            ck(cudaStreamDestroy(s), "destroy stream");
            std::printf("STANDALONE FALLBACK PASSED\n");
            return 0;
        }
        set_env_s("STRATA_QWEN4_PF_MOE_GROUPED", "1");
        set_env_s("STRATA_QWEN4_DECODE_MOE_FUSED_IQ", "0");

        cudaStream_t s = nullptr;
        ck(cudaStreamCreate(&s), "stream");
        {
        pf::Gemm gemm;
        std::string err;
        if (!gemm.init(s, 1024, err)) throw std::runtime_error("gemm.init: " + err);

        std::mt19937 rng(12345);
        std::vector<Pair> pairs;
        if (sanitizer) {
            pairs = {
                {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS, "IQ3_XXS/IQ3_XXS"},
                {GGML_TYPE_IQ3_S,   GGML_TYPE_IQ3_S,   "IQ3_S/IQ3_S"},
                {GGML_TYPE_IQ2_S,   GGML_TYPE_IQ2_S,   "IQ2_S/IQ2_S"},
            };
        } else {
            pairs = {
                {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS, "IQ3_XXS/IQ3_XXS"},
                {GGML_TYPE_IQ3_S,   GGML_TYPE_IQ3_S,   "IQ3_S/IQ3_S"},
                {GGML_TYPE_IQ2_S,   GGML_TYPE_IQ2_S,   "IQ2_S/IQ2_S"},
                {GGML_TYPE_IQ2_XS,  GGML_TYPE_IQ2_XS,  "IQ2_XS/IQ2_XS"},
                {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XXS, "IQ2_XXS/IQ2_XXS"},
                {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   "IQ3_XXS/IQ3_S"},
            };
        }

        for (size_t pi = 0; pi < pairs.size(); ++pi) {
            const Pair& pr = pairs[pi];
            // Skewed boundary test with 2-byte aligned (non-4-byte aligned!) blob pointers
            {
                int T_sk = 0, E_sk = 0;
                const std::vector<int32_t> ids_sk = make_skewed_ids(T_sk, E_sk);
                ExpertPool pool_sk(pr, E_sk, /*shift=*/2, rng);
                verify_case(pr, pool_sk, T_sk, E_sk, ids_sk, "skewed+align2", rng, gemm, s, pi == 0, prop.major * 10 + prop.minor);
            }

            if (sanitizer) {
                const int E_sm = 16;
                ExpertPool pool_sm(pr, E_sm, 2, rng);
                for (int T : {1, 4, 16}) {
                    verify_case(pr, pool_sm, T, E_sm, make_uniform_ids(T, E_sm, rng), "uniform", rng, gemm, s, false, prop.major * 10 + prop.minor);
                }
            } else {
                const int E_full = (pi == 0) ? 256 : 64;
                ExpertPool pool_full(pr, E_full, 0, rng);
                const std::vector<int> Ts = (pi == 0)
                    ? std::vector<int>{1, 4, 16, 32, 64, 115, 127}
                    : std::vector<int>{1, 16, 64};
                for (int T : Ts) {
                    verify_case(pr, pool_full, T, E_full, make_uniform_ids(T, E_full, rng), "uniform", rng, gemm, s, pi == 0 && T == 16, prop.major * 10 + prop.minor);
                }
            }
        }

        if (bench) run_bench(gemm, s);
        }

        ck(cudaStreamDestroy(s), "destroy stream");
        std::printf("ALL PASSED\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FAIL: %s\n", ex.what());
        return 1;
    }
#endif
}
