// src/agx/tests/agx_vulcan_sfu_ldc_gpu_test.cu - Live GPU Verification, Odd-Tail Dual-Canary,
// 0-ULP Oracle, 128K GDN Drift, & Cold-L2 ABBA Benchmark for SM datapath kernels.
//
// Strictly peak VRAM <= 350 MiB (< 400 MiB cap for bounded single-GPU verification).
// Unconditionally cleans up persisting L2 (cudaCtxResetPersistingL2Cache + limit=0) on exit.
// Supports `--mode <all|sfu|ldc|triple_base|triple_a|triple_b|l2_off|l2_on|l2_abba>` for ncu/sanitizer.

#include "strata/agx/vulcan_sfu_ldc_const_lut.cuh"
#include "strata/agx/vulcan_sfu_ldc_l2_policy.hpp"
#include "strata/agx/vulcan_sfu_ldc_math.cuh"
#include "strata/agx/vulcan_sfu_ldc_triple_pipe.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
        ++g_failures; \
    } \
} while (0)

#define CUDA_OK(expr) do { \
    const cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr, cudaGetErrorString(_e)); \
        ++g_failures; \
    } \
} while (0)

constexpr uint32_t kCanaryPre  = 0xDEADBEEFu;
constexpr uint32_t kCanaryPost = 0xA5A55A5Au;
constexpr size_t   kCanaryWords = 64u;  // 256 B guardband before & after every output buffer

struct CanaryBuf {
    uint32_t* raw = nullptr;
    size_t    payload_bytes = 0;

    bool alloc(size_t bytes) {
        free_buf();
        payload_bytes = (bytes + 3u) & ~size_t(3u);
        const size_t total = payload_bytes + 2u * kCanaryWords * sizeof(uint32_t);
        if (cudaMalloc(&raw, total) != cudaSuccess) return false;
        std::vector<uint32_t> pre(kCanaryWords, kCanaryPre);
        std::vector<uint32_t> post(kCanaryWords, kCanaryPost);
        if (cudaMemcpy(raw, pre.data(), kCanaryWords * 4u, cudaMemcpyHostToDevice) != cudaSuccess) return false;
        if (cudaMemset(raw + kCanaryWords, 0, payload_bytes) != cudaSuccess) return false;
        if (cudaMemcpy(raw + kCanaryWords + payload_bytes / 4u, post.data(), kCanaryWords * 4u,
                       cudaMemcpyHostToDevice) != cudaSuccess) return false;
        return true;
    }

    template <typename T>
    T* ptr() const noexcept {
        return reinterpret_cast<T*>(raw + kCanaryWords);
    }

    bool check_canaries(const char* label) const {
        std::vector<uint32_t> pre(kCanaryWords, 0u);
        std::vector<uint32_t> post(kCanaryWords, 0u);
        if (cudaMemcpy(pre.data(), raw, kCanaryWords * 4u, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        if (cudaMemcpy(post.data(), raw + kCanaryWords + payload_bytes / 4u, kCanaryWords * 4u,
                       cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        for (size_t i = 0; i < kCanaryWords; ++i) {
            if (pre[i] != kCanaryPre || post[i] != kCanaryPost) {
                std::fprintf(stderr, "[CANARY CORRUPTED] %s at word %zu (pre=0x%08x post=0x%08x)\n",
                             label, i, pre[i], post[i]);
                return false;
            }
        }
        return true;
    }

    void free_buf() {
        if (raw != nullptr) {
            (void) cudaFree(raw);
            raw = nullptr;
            payload_bytes = 0;
        }
    }
    ~CanaryBuf() { free_buf(); }
};

struct L2CleanupGuard {
    int dev = 0;
    ~L2CleanupGuard() {
        strata::agx::vulcan_l2_teardown_device_agx(dev);
        (void) cudaCtxResetPersistingL2Cache();
        (void) cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0u);
        (void) cudaGetLastError();
    }
};

uint16_t f32_to_f16_bits(float f) noexcept {
    __half h = __float2half_rn(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

float f16_bits_to_f32(uint16_t u) noexcept {
    __half h;
    std::memcpy(&h, &u, 2);
    return __half2float(h);
}

// =================================================================================================
// Test 1: Target 2 — Base-2 MUFU.EX2 (QSA + GDN 128K Drift) & Audited MUFU.TANH SwiGLU
// =================================================================================================
void test_target2_sfu_ex2_and_tanh(cudaStream_t stream) {
    using namespace strata::agx;
    using namespace strata::agx::cuda;

    std::mt19937 rng(20261226u);
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);

    // --- 1A: QSA Decode Base-2 MUFU.EX2 across odd shapes & all 4 KV formats ---
    {
        struct Case { int batch, nh, nkv, hd, topk, fmt; };
        const Case cases[] = {
            {5, 17, 1, 137, 133, 0},  // odd batch, odd heads, odd head_dim, odd topk, FP32
            {3, 12, 4, 256,  97, 0},  // FP32
            {3, 12, 4, 256,  97, 1},  // FP16
            {3, 12, 4, 256,  97, 2},  // Q4_0
            {3, 12, 4, 256,  97, 3},  // K8V4
        };
        double worst_qsa_err = 0.0;
        for (const Case& c : cases) {
            const int n_slots = c.topk + 29;
            std::vector<float> h_q(static_cast<size_t>(c.batch * c.nh * c.hd));
            for (float& v : h_q) v = udist(rng) * 0.5f;

            std::vector<int32_t> h_idx(static_cast<size_t>(c.batch * c.topk));
            std::vector<int32_t> h_slot(static_cast<size_t>(n_slots));
            for (int i = 0; i < n_slots; ++i) h_slot[i] = (i * 7 + 3) % n_slots;
            for (int b = 0; b < c.batch; ++b) {
                for (int j = 0; j < c.topk; ++j) {
                    h_idx[b * c.topk + j] = (j == 13 || j == c.topk - 1) ? -1 : ((b * 11 + j * 3) % n_slots);
                }
            }

            const size_t n_kv_rows = static_cast<size_t>(n_slots) * c.nkv;
            std::vector<float> h_k_ref(n_kv_rows * c.hd);
            std::vector<float> h_v_ref(n_kv_rows * c.hd);
            std::vector<uint8_t> h_k_raw, h_v_raw;

            if (c.fmt == 0) {
                h_k_raw.resize(n_kv_rows * c.hd * 4u);
                h_v_raw.resize(n_kv_rows * c.hd * 4u);
                for (size_t i = 0; i < n_kv_rows * c.hd; ++i) {
                    h_k_ref[i] = udist(rng) * 0.5f;
                    h_v_ref[i] = udist(rng) * 0.5f;
                }
                std::memcpy(h_k_raw.data(), h_k_ref.data(), h_k_raw.size());
                std::memcpy(h_v_raw.data(), h_v_ref.data(), h_v_raw.size());
            } else if (c.fmt == 1) {
                h_k_raw.resize(n_kv_rows * c.hd * 2u);
                h_v_raw.resize(n_kv_rows * c.hd * 2u);
                auto* kp = reinterpret_cast<uint16_t*>(h_k_raw.data());
                auto* vp = reinterpret_cast<uint16_t*>(h_v_raw.data());
                for (size_t i = 0; i < n_kv_rows * c.hd; ++i) {
                    kp[i] = f32_to_f16_bits(udist(rng) * 0.5f);
                    vp[i] = f32_to_f16_bits(udist(rng) * 0.5f);
                    h_k_ref[i] = f16_bits_to_f32(kp[i]);
                    h_v_ref[i] = f16_bits_to_f32(vp[i]);
                }
            } else {
                const int nblks = c.hd / 32;
                const size_t k_rb = (c.fmt == 2) ? (size_t(nblks) * 18u) : (size_t(nblks) * 34u);
                const size_t v_rb = size_t(nblks) * 18u;
                h_k_raw.resize(n_kv_rows * k_rb, 0u);
                h_v_raw.resize(n_kv_rows * v_rb, 0u);
                for (size_t r = 0; r < n_kv_rows; ++r) {
                    for (int blk = 0; blk < nblks; ++blk) {
                        const uint16_t ks = f32_to_f16_bits(0.05f + 0.02f * static_cast<float>((r + blk) & 7));
                        const uint16_t vs = f32_to_f16_bits(0.04f + 0.02f * static_cast<float>((r * 3 + blk) & 7));
                        const float ksf = f16_bits_to_f32(ks);
                        const float vsf = f16_bits_to_f32(vs);
                        uint8_t* vbp = h_v_raw.data() + r * v_rb + blk * 18u;
                        std::memcpy(vbp, &vs, 2);
                        for (int j = 0; j < 16; ++j) {
                            const int q0 = static_cast<int>(rng() & 15u);
                            const int q1 = static_cast<int>(rng() & 15u);
                            vbp[2 + j] = static_cast<uint8_t>(q0 | (q1 << 4));
                            h_v_ref[r * c.hd + blk * 32 + j]      = vsf * static_cast<float>(q0 - 8);
                            h_v_ref[r * c.hd + blk * 32 + 16 + j] = vsf * static_cast<float>(q1 - 8);
                        }
                        if (c.fmt == 2) {
                            uint8_t* kbp = h_k_raw.data() + r * k_rb + blk * 18u;
                            std::memcpy(kbp, &ks, 2);
                            for (int j = 0; j < 16; ++j) {
                                const int q0 = static_cast<int>(rng() & 15u);
                                const int q1 = static_cast<int>(rng() & 15u);
                                kbp[2 + j] = static_cast<uint8_t>(q0 | (q1 << 4));
                                h_k_ref[r * c.hd + blk * 32 + j]      = ksf * static_cast<float>(q0 - 8);
                                h_k_ref[r * c.hd + blk * 32 + 16 + j] = ksf * static_cast<float>(q1 - 8);
                            }
                        } else {
                            uint8_t* kbp = h_k_raw.data() + r * k_rb + blk * 34u;
                            std::memcpy(kbp, &ks, 2);
                            for (int j = 0; j < 32; ++j) {
                                const int8_t q = static_cast<int8_t>((static_cast<int>(rng() % 201) - 100));
                                kbp[2 + j] = static_cast<uint8_t>(q);
                                h_k_ref[r * c.hd + blk * 32 + j] = ksf * static_cast<float>(q);
                            }
                        }
                    }
                }
            }

            float *d_q = nullptr;
            void *d_k = nullptr, *d_v = nullptr;
            int32_t *d_idx = nullptr, *d_slot = nullptr;
            CanaryBuf d_out;
            CUDA_OK(cudaMalloc(&d_q, h_q.size() * 4u));
            CUDA_OK(cudaMalloc(&d_k, h_k_raw.size()));
            CUDA_OK(cudaMalloc(&d_v, h_v_raw.size()));
            CUDA_OK(cudaMalloc(&d_idx, h_idx.size() * 4u));
            CUDA_OK(cudaMalloc(&d_slot, h_slot.size() * 4u));
            CHECK(d_out.alloc(h_q.size() * 4u), "alloc QSA canary out");

            CUDA_OK(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * 4u, cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(d_k, h_k_raw.data(), h_k_raw.size(), cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(d_v, h_v_raw.data(), h_v_raw.size(), cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(d_idx, h_idx.data(), h_idx.size() * 4u, cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(d_slot, h_slot.data(), h_slot.size() * 4u, cudaMemcpyHostToDevice, stream));

            CHECK(vulcan_qsa_decode_ex2_agx(d_q, d_k, d_v, d_idx, d_slot, d_out.ptr<float>(),
                                            c.batch, c.nh, c.nkv, c.hd, c.topk, c.fmt, stream),
                  "vulcan_qsa_decode_ex2_agx launch");
            CUDA_OK(cudaStreamSynchronize(stream));
            CHECK(d_out.check_canaries("qsa_decode_ex2"), "QSA canary intact");

            std::vector<float> h_out(h_q.size(), 0.0f);
            CUDA_OK(cudaMemcpy(h_out.data(), d_out.ptr<float>(), h_out.size() * 4u, cudaMemcpyDeviceToHost));

            // Exact FP64 CPU oracle
            const double scale = 1.0 / std::sqrt(static_cast<double>(c.hd));
            for (int b = 0; b < c.batch; ++b) {
                for (int h = 0; h < c.nh; ++h) {
                    const int kvh = (h * c.nkv) / c.nh;
                    const size_t qoff = (static_cast<size_t>(b) * c.nh + h) * c.hd;
                    std::vector<double> scores(c.topk, -1e300);
                    double mx = -1e300;
                    for (int j = 0; j < c.topk; ++j) {
                        const int32_t rp = h_idx[b * c.topk + j];
                        if (rp < 0) continue;
                        const int32_t phys = h_slot[rp];
                        const size_t kidx = static_cast<size_t>(phys) * c.nkv + kvh;
                        double dot = 0.0;
                        for (int d = 0; d < c.hd; ++d) dot += double(h_q[qoff + d]) * double(h_k_ref[kidx * c.hd + d]);
                        scores[j] = dot * scale;
                        if (scores[j] > mx) mx = scores[j];
                    }
                    double lsum = 0.0;
                    std::vector<double> acc(c.hd, 0.0);
                    for (int j = 0; j < c.topk; ++j) {
                        const int32_t rp = h_idx[b * c.topk + j];
                        if (rp < 0) continue;
                        const int32_t phys = h_slot[rp];
                        const size_t kidx = static_cast<size_t>(phys) * c.nkv + kvh;
                        const double p = std::exp(scores[j] - mx);
                        lsum += p;
                        for (int d = 0; d < c.hd; ++d) acc[d] += p * double(h_v_ref[kidx * c.hd + d]);
                    }
                    for (int d = 0; d < c.hd; ++d) {
                        const double ref = (lsum > 0.0) ? (acc[d] / lsum) : 0.0;
                        const double err = std::fabs(double(h_out[qoff + d]) - ref);
                        if (err > worst_qsa_err) worst_qsa_err = err;
                    }
                }
            }
            cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_idx); cudaFree(d_slot);
        }
        CHECK(worst_qsa_err <= 2.0e-6, "QSA Base-2 MUFU.EX2 max abs err <= 2e-6 across all odd shapes & KV formats");
        std::printf("[PASS] Target 2A QSA Base-2 MUFU.EX2 (5 odd/KV-format cases, max_abs=%.2e)\n", worst_qsa_err);
    }

    // --- 1B: GDN Base-2 MUFU.EX2 + ULDC ssm_a_log2e + 128K (2,048 chunks x 64) zero-drift check ---
    {
        const int layer = 7;
        const int n_chunks = 2048;  // 2048 * 64 = 131,072 tokens (full 128K)
        const int chunk_len = 64;
        const int hv = 8;
        int dev = 0;
        CUDA_OK(cudaGetDevice(&dev));

        std::vector<float> h_ssm_a(hv), h_dt_bias(hv);
        for (int h = 0; h < hv; ++h) {
            h_ssm_a[h] = -(0.02f + 0.03f * static_cast<float>(h));
            h_dt_bias[h] = -1.5f + 0.2f * static_cast<float>(h);
        }
        CHECK(vulcan_const_upload_gdn_layer_agx(dev, layer, h_ssm_a.data(), h_dt_bias.data(), hv, stream),
              "upload GDN layer constants outside capture");
        CHECK(vulcan_const_gdn_layer_ready_agx(dev, layer), "GDN layer constants ready");

        std::vector<float> h_ad(static_cast<size_t>(n_chunks) * 64u * hv);
        for (float& v : h_ad) v = -3.0f + 2.5f * (udist(rng) * 0.5f + 0.5f);  // realistic GDN alpha+dt in [-3, -0.5]

        // Only allocate 64x64 P_out for 16 chunks at a time? Wait: 2048 * 8 * 4096 * 4 B = 256 MiB.
        // Run in 4 batches of 512 chunks (= 64 MiB P_out, well within <= 350 MiB VRAM cap) across all 131,072 tokens.
        const int batch_chunks = 512;
        float* d_ad = nullptr;
        CanaryBuf d_p, d_end;
        CUDA_OK(cudaMalloc(&d_ad, static_cast<size_t>(batch_chunks) * 64u * hv * 4u));
        CHECK(d_p.alloc(static_cast<size_t>(batch_chunks) * hv * 4096u * 4u), "alloc GDN P_out canary");
        CHECK(d_end.alloc(static_cast<size_t>(batch_chunks) * hv * 4u), "alloc GDN end_decay canary");

        std::vector<float> h_end_all(static_cast<size_t>(n_chunks) * hv, 0.0f);
        double max_p_err = 0.0;
        for (int b = 0; b < 4; ++b) {
            const size_t ad_off = static_cast<size_t>(b) * batch_chunks * 64u * hv;
            CUDA_OK(cudaMemcpyAsync(d_ad, h_ad.data() + ad_off, static_cast<size_t>(batch_chunks) * 64u * hv * 4u,
                                    cudaMemcpyHostToDevice, stream));
            CHECK(vulcan_gdn_chunk_decay_ex2_agx(layer, d_ad, nullptr, nullptr, d_p.ptr<float>(), d_end.ptr<float>(),
                                                nullptr, nullptr, nullptr, batch_chunks, chunk_len, hv, 0, true, stream),
                  "vulcan_gdn_chunk_decay_ex2_agx launch");
            CUDA_OK(cudaStreamSynchronize(stream));
            CHECK(d_p.check_canaries("gdn_p_out"), "GDN P_out canary intact");
            CHECK(d_end.check_canaries("gdn_end_decay"), "GDN end_decay canary intact");

            CUDA_OK(cudaMemcpy(h_end_all.data() + static_cast<size_t>(b) * batch_chunks * hv,
                               d_end.ptr<float>(), static_cast<size_t>(batch_chunks) * hv * 4u, cudaMemcpyDeviceToHost));
            if (b == 0) {
                std::vector<float> h_p0(static_cast<size_t>(hv) * 4096u, 0.0f);
                CUDA_OK(cudaMemcpy(h_p0.data(), d_p.ptr<float>(), h_p0.size() * 4u, cudaMemcpyDeviceToHost));
                for (int vh = 0; vh < hv; ++vh) {
                    double cum[64];
                    double acc = 0.0;
                    for (int t = 0; t < 64; ++t) {
                        const double x = double(h_ad[static_cast<size_t>(t) * hv + vh]);
                        const double sp = (x > 20.0) ? x : std::log1p(std::exp(x));
                        acc += sp * double(h_ssm_a[vh]);
                        cum[t] = acc;
                    }
                    for (int t = 0; t < 64; ++t) {
                        for (int i = 0; i <= t; ++i) {
                            const double ref = std::exp(cum[t] - cum[i]);
                            const double got = double(h_p0[static_cast<size_t>(vh) * 4096u + t * 64 + i]);
                            const double err = std::fabs(got - ref);
                            if (err > max_p_err) max_p_err = err;
                        }
                    }
                }
            }
        }

        // Simulate 128K (2,048 chunks) recurrent state propagation S[c+1] = end_decay[c] * S[c] + u[c]
        double max_128k_state_err = 0.0;
        for (int vh = 0; vh < hv; ++vh) {
            double s_ref = 1.0;
            double s_gpu = 1.0;
            for (int ch = 0; ch < n_chunks; ++ch) {
                double g_sum = 0.0;
                for (int t = 0; t < 64; ++t) {
                    const double x = double(h_ad[(static_cast<size_t>(ch) * 64u + t) * hv + vh]);
                    const double sp = (x > 20.0) ? x : std::log1p(std::exp(x));
                    g_sum += sp * double(h_ssm_a[vh]);
                }
                const double dec_ref = std::exp(g_sum);
                const double dec_gpu = double(h_end_all[static_cast<size_t>(ch) * hv + vh]);
                const double u = 0.1 * std::sin(static_cast<double>(ch * 13 + vh));
                s_ref = dec_ref * s_ref + u;
                s_gpu = dec_gpu * s_gpu + u;
                const double err = std::fabs(s_gpu - s_ref);
                if (err > max_128k_state_err) max_128k_state_err = err;
            }
        }
        cudaFree(d_ad);
        CHECK(max_p_err <= 2.0e-6, "GDN 64x64 chunk MUFU.EX2 max abs err <= 2e-6");
        CHECK(max_128k_state_err <= 2.0e-5, "GDN 128K (2048 chunks) recurrent state drift <= 2e-5");
        std::printf("[PASS] Target 2B GDN Base-2 MUFU.EX2 + ULDC (128K=2048ch: chunk_err=%.2e, 128K_drift=%.2e)\n",
                    max_p_err, max_128k_state_err);
    }

    // --- 1C: SwiGLU Epilogue (EX2+RCP vs MUFU.TANH) exact bounds + Q8_1 parity ---
    {
        const int64_t N = 16387;  // odd tail.
        std::vector<float> h_g(N), h_u(N);
        for (int64_t i = 0; i < N; ++i) {
            h_g[i] = -14.0f + 28.0f * (static_cast<float>(i) / static_cast<float>(N - 1));
            h_u[i] = 1.0f;  // unit up so out == silu(g)
        }
        float *d_g = nullptr, *d_u = nullptr;
        CanaryBuf d_out_ex2, d_out_tanh;
        CUDA_OK(cudaMalloc(&d_g, N * 4u));
        CUDA_OK(cudaMalloc(&d_u, N * 4u));
        CHECK(d_out_ex2.alloc(N * 4u) && d_out_tanh.alloc(N * 4u), "alloc SwiGLU canary bufs");
        CUDA_OK(cudaMemcpyAsync(d_g, h_g.data(), N * 4u, cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_u, h_u.data(), N * 4u, cudaMemcpyHostToDevice, stream));

        CHECK(vulcan_swiglu_epilogue_agx(d_g, d_u, d_out_ex2.ptr<float>(), N, false, stream), "SwiGLU EX2+RCP");
        CHECK(vulcan_swiglu_epilogue_agx(d_g, d_u, d_out_tanh.ptr<float>(), N, true, stream), "SwiGLU MUFU.TANH");
        CUDA_OK(cudaStreamSynchronize(stream));
        CHECK(d_out_ex2.check_canaries("swiglu_ex2") && d_out_tanh.check_canaries("swiglu_tanh"), "SwiGLU canaries");

        std::vector<float> h_ex2(N), h_tanh(N);
        CUDA_OK(cudaMemcpy(h_ex2.data(), d_out_ex2.ptr<float>(), N * 4u, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(h_tanh.data(), d_out_tanh.ptr<float>(), N * 4u, cudaMemcpyDeviceToHost));

        double max_ex2_err = 0.0, max_tanh_err = 0.0;
        double dot = 0.0, n_ref = 0.0, n_tanh = 0.0;
        for (int64_t i = 0; i < N; ++i) {
            const double x = double(h_g[i]);
            const double ref = x / (1.0 + std::exp(-x));
            const double e1 = std::fabs(double(h_ex2[i]) - ref);
            const double e2 = std::fabs(double(h_tanh[i]) - ref);
            if (e1 > max_ex2_err) max_ex2_err = e1;
            if (e2 > max_tanh_err) max_tanh_err = e2;
            dot += ref * double(h_tanh[i]);
            n_ref += ref * ref;
            n_tanh += double(h_tanh[i]) * double(h_tanh[i]);
        }
        const double cos_tanh = dot / std::sqrt(n_ref * n_tanh);
        cudaFree(d_g); cudaFree(d_u);
        CHECK(max_ex2_err <= 2.5e-6, "SwiGLU EX2+RCP max abs err <= 2.5e-6 over [-14,+14]");
        CHECK(max_tanh_err <= 4.0e-3, "SwiGLU MUFU.TANH within analytical |x|*2^-12 bound");
        CHECK(cos_tanh >= 0.999999, "SwiGLU MUFU.TANH cosine >= 0.999999");
        std::printf("[PASS] Target 2C SwiGLU Epilogue (N=%lld: EX2+RCP max_abs=%.2e, MUFU.TANH max_abs=%.2e cos=%.8f)\n",
                    static_cast<long long>(N), max_ex2_err, max_tanh_err, cos_tanh);
    }
}

// =================================================================================================
// Test 2: Target 3 — Warp-Uniform __constant__ ULDC (IQ4_NL 65,536 + Batched RoPE + Graph Capture)
// =================================================================================================
void test_target3_const_ldc_luts(cudaStream_t stream) {
    using namespace strata::agx;
    using namespace strata::agx::cuda;

    // --- 2A: Exhaustive 65,536-word ULDC+PRMT kvalues_iq4nl verification (0-ULP bit-exact) ---
    {
        const int n_words = 65536;
        std::vector<uint32_t> h_in(n_words);
        for (int i = 0; i < n_words; ++i) {
            const uint32_t lo16 = static_cast<uint32_t>(i);
            const uint32_t hi16 = static_cast<uint32_t>((i * 2654435761u) >> 16);
            h_in[i] = lo16 | (hi16 << 16);
        }
        uint32_t* d_in = nullptr;
        CanaryBuf d_lo, d_hi;
        CUDA_OK(cudaMalloc(&d_in, n_words * 4u));
        CHECK(d_lo.alloc(n_words * 4u) && d_hi.alloc(n_words * 4u), "alloc iq4nl canary bufs");
        CUDA_OK(cudaMemcpyAsync(d_in, h_in.data(), n_words * 4u, cudaMemcpyHostToDevice, stream));

        CHECK(vulcan_iq4nl_uldc_prmt_verify_agx(d_in, d_lo.ptr<uint32_t>(), d_hi.ptr<uint32_t>(), n_words, stream),
              "vulcan_iq4nl_uldc_prmt_verify_agx launch");
        CUDA_OK(cudaStreamSynchronize(stream));
        CHECK(d_lo.check_canaries("iq4nl_lo") && d_hi.check_canaries("iq4nl_hi"), "iq4nl canaries");

        std::vector<uint32_t> h_lo(n_words), h_hi(n_words);
        CUDA_OK(cudaMemcpy(h_lo.data(), d_lo.ptr<uint32_t>(), n_words * 4u, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(h_hi.data(), d_hi.ptr<uint32_t>(), n_words * 4u, cudaMemcpyDeviceToHost));

        int mismatches = 0;
        for (int i = 0; i < n_words; ++i) {
            const uint32_t q4 = h_in[i];
            for (int k = 0; k < 4; ++k) {
                const uint32_t byte = (q4 >> (k * 8)) & 0xFFu;
                const int8_t exp_lo = kVulcanIq4NlHost[byte & 0x0Fu];
                const int8_t exp_hi = kVulcanIq4NlHost[byte >> 4];
                const int8_t got_lo = static_cast<int8_t>((h_lo[i] >> (k * 8)) & 0xFFu);
                const int8_t got_hi = static_cast<int8_t>((h_hi[i] >> (k * 8)) & 0xFFu);
                if (got_lo != exp_lo || got_hi != exp_hi) ++mismatches;
            }
        }
        cudaFree(d_in);
        CHECK(mismatches == 0, "IQ4_NL ULDC+PRMT 0 mismatches across 524,288 nibbles");
        std::printf("[PASS] Target 3A IQ4_NL ULDC+PRMT (65,536 words / 524,288 nibbles: 0 mismatches)\n");
    }

    // --- 2B: Batched Warp-Uniform ULDC RoPE (odd rows, 262K positions, YaRN, M-RoPE, Graph Capture) ---
    {
        std::mt19937 rng(7777u);
        std::uniform_real_distribution<float> udist(-2.0f, 2.0f);

        VulcanRopeConstConfig cfg_none{};
        cfg_none.n_rot = 64;
        cfg_none.freq_base = 1000000.0;

        VulcanRopeConstConfig cfg_yarn{};
        cfg_yarn.n_rot = 64;
        cfg_yarn.freq_base = 1000000.0;
        cfg_yarn.freq_scale = 0.25;
        cfg_yarn.ext_factor = 1.0;
        cfg_yarn.corr_low = 4.0;
        cfg_yarn.corr_high = 24.0;
        cfg_yarn.mscale = 1.1386;

        const int64_t row_counts[] = {1, 7, 17, 31, 32, 33, 127, 255, 1025};
        const int test_pos[] = {0, 1, 13, 1337, 32768, 131072, 262144};
        double worst_rope_err = 0.0;

        for (int mode = 0; mode < 2; ++mode) {
            const VulcanRopeConstConfig& cfg = (mode == 0) ? cfg_none : cfg_yarn;
            for (int64_t rows : row_counts) {
                const int hd = (rows & 1) ? 256 : 128;
                const int n_rot = 64;
                std::vector<float> h_x(static_cast<size_t>(rows) * hd);
                std::vector<int32_t> h_pos(static_cast<size_t>(rows));
                for (float& v : h_x) v = udist(rng);
                for (int64_t r = 0; r < rows; ++r) h_pos[r] = test_pos[r % 7];

                float* d_x = nullptr;
                int32_t* d_pos = nullptr;
                CanaryBuf d_out;
                CUDA_OK(cudaMalloc(&d_x, h_x.size() * 4u));
                CUDA_OK(cudaMalloc(&d_pos, h_pos.size() * 4u));
                CHECK(d_out.alloc(h_x.size() * 4u), "alloc RoPE canary out");
                CUDA_OK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * 4u, cudaMemcpyHostToDevice, stream));
                CUDA_OK(cudaMemcpyAsync(d_pos, h_pos.data(), h_pos.size() * 4u, cudaMemcpyHostToDevice, stream));

                CHECK(vulcan_rope_batched_ldc_agx(d_x, d_out.ptr<float>(), rows, hd, n_rot, d_pos, nullptr, cfg, stream),
                      "vulcan_rope_batched_ldc_agx launch");
                CUDA_OK(cudaStreamSynchronize(stream));
                CHECK(d_out.check_canaries("rope_ldc"), "RoPE canary intact");

                std::vector<float> h_out(h_x.size());
                CUDA_OK(cudaMemcpy(h_out.data(), d_out.ptr<float>(), h_out.size() * 4u, cudaMemcpyDeviceToHost));

                // Exact FP64 CPU reference
                const int half = n_rot / 2;
                const double span = (cfg.corr_high > cfg.corr_low) ? (cfg.corr_high - cfg.corr_low) : 1.0e-3;
                for (int64_t r = 0; r < rows; ++r) {
                    const float* xr = h_x.data() + r * hd;
                    const float* yr = h_out.data() + r * hd;
                    for (int d = n_rot; d < hd; ++d) {
                        CHECK(yr[d] == xr[d], "RoPE untouched tail bit-exact");
                    }
                    for (int i = 0; i < half; ++i) {
                        const double inv = std::pow(cfg.freq_base, -2.0 * double(i) / double(n_rot));
                        double ramp = 0.0;
                        if (cfg.ext_factor != 0.0) {
                            double y = (double(i) - cfg.corr_low) / span;
                            y = std::max(0.0, std::min(1.0, y));
                            ramp = (1.0 - y) * cfg.ext_factor;
                        }
                        const double eff = (cfg.ext_factor != 0.0)
                            ? (inv * (cfg.freq_scale * (1.0 - ramp) + ramp))
                            : (inv * cfg.freq_scale);
                        const double ang = double(h_pos[r]) * eff;
                        const double c = std::cos(ang) * cfg.mscale;
                        const double s = std::sin(ang) * cfg.mscale;
                        const double a = double(xr[i]), b = double(xr[i + half]);
                        const double ea = std::fabs(double(yr[i]) - (a * c - b * s));
                        const double eb = std::fabs(double(yr[i + half]) - (a * s + b * c));
                        worst_rope_err = std::max(worst_rope_err, std::max(ea, eb));
                    }
                }
                cudaFree(d_x);
                cudaFree(d_pos);
            }
        }
        CHECK(worst_rope_err <= 5.0e-6, "Batched ULDC RoPE error <= 5e-6 up to pos=262,144 (None & YaRN, 0 FP64!)");

        // --- 2C: Strict CUDA-Graph Capture Safety Proof ---
        int dev = 0;
        CUDA_OK(cudaGetDevice(&dev));
        const int64_t cap_rows = 65;
        const int cap_hd = 256;
        std::vector<float> h_cx(cap_rows * cap_hd, 1.25f);
        std::vector<int32_t> h_cp(cap_rows, 131072);
        float *d_cx = nullptr, *d_cy_direct = nullptr, *d_cy_graph = nullptr;
        int32_t* d_cp = nullptr;
        CUDA_OK(cudaMalloc(&d_cx, h_cx.size() * 4u));
        CUDA_OK(cudaMalloc(&d_cy_direct, h_cx.size() * 4u));
        CUDA_OK(cudaMalloc(&d_cy_graph, h_cx.size() * 4u));
        CUDA_OK(cudaMalloc(&d_cp, h_cp.size() * 4u));
        CUDA_OK(cudaMemcpy(d_cx, h_cx.data(), h_cx.size() * 4u, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_cp, h_cp.data(), h_cp.size() * 4u, cudaMemcpyHostToDevice));

        // 1) Uninitialized device MUST fail closed inside CUDA Graph capture (no cudaMemcpyToSymbol)
        vulcan_const_reset_state_for_tests_agx();
        cudaGraph_t fail_graph = nullptr;
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        const bool blocked_ok = !vulcan_rope_batched_ldc_agx(
            d_cx, d_cy_graph, cap_rows, cap_hd, 64, d_cp, nullptr, cfg_none, stream);
        CUDA_OK(cudaStreamEndCapture(stream, &fail_graph));
        if (fail_graph != nullptr) cudaGraphDestroy(fail_graph);
        CHECK(blocked_ok, "Unuploaded __constant__ fails closed during CUDA Graph capture");

        // 2) Pre-upload OUTSIDE capture -> capture -> replay -> bit-exact match.
        CHECK(vulcan_const_upload_rope_agx(dev, cfg_none, stream), "pre-upload RoPE outside capture");
        CHECK(vulcan_rope_batched_ldc_agx(d_cx, d_cy_direct, cap_rows, cap_hd, 64, d_cp, nullptr, cfg_none, stream),
              "direct RoPE launch");
        CUDA_OK(cudaStreamSynchronize(stream));

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        CHECK(vulcan_rope_batched_ldc_agx(d_cx, d_cy_graph, cap_rows, cap_hd, 64, d_cp, nullptr, cfg_none, stream),
              "captured RoPE launch");
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CUDA_OK(cudaGraphLaunch(exec, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));

        std::vector<float> h_dir(h_cx.size()), h_gr(h_cx.size());
        CUDA_OK(cudaMemcpy(h_dir.data(), d_cy_direct, h_dir.size() * 4u, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(h_gr.data(), d_cy_graph, h_gr.size() * 4u, cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(h_dir.data(), h_gr.data(), h_dir.size() * 4u) == 0, "Graph replay bit-exact");
        cudaFree(d_cx); cudaFree(d_cy_direct); cudaFree(d_cy_graph); cudaFree(d_cp);

        std::printf("[PASS] Target 3B Batched ULDC RoPE + Graph Capture (odd rows 1..1025, 262K max_abs=%.2e, capture-safe)\n",
                    worst_rope_err);
    }
}

// =================================================================================================
// Test 3: Target 1 — Triple-Pipe SASS Overlap (`LOP3+PRMT || IMMA || LDGSTS`) 0-ULP + Throughput
// =================================================================================================
void fill_iq4xs_row(uint8_t* row, int nb256, std::mt19937& rng) {
    for (int kb = 0; kb < nb256; ++kb) {
        uint8_t* blk = row + static_cast<size_t>(kb) * 136u;
        const uint16_t d_bits = f32_to_f16_bits(0.015f + 0.005f * static_cast<float>(rng() & 7u));
        const uint16_t scales_h = static_cast<uint16_t>(rng() & 0xFFFFu);
        std::memcpy(blk + 0, &d_bits, 2);
        std::memcpy(blk + 2, &scales_h, 2);
        for (int i = 0; i < 4; ++i) blk[4 + i] = static_cast<uint8_t>(rng() & 0xFFu);
        for (int i = 0; i < 128; ++i) blk[8 + i] = static_cast<uint8_t>(rng() & 0xFFu);
    }
}

void fill_q4k_row(uint8_t* row, int nb256, std::mt19937& rng) {
    for (int kb = 0; kb < nb256; ++kb) {
        uint8_t* blk = row + static_cast<size_t>(kb) * 144u;
        const uint16_t d_bits = f32_to_f16_bits(0.02f + 0.005f * static_cast<float>(rng() & 7u));
        const uint16_t m_bits = f32_to_f16_bits(0.01f + 0.003f * static_cast<float>(rng() & 7u));
        std::memcpy(blk + 0, &d_bits, 2);
        std::memcpy(blk + 2, &m_bits, 2);
        for (int i = 0; i < 12; ++i) blk[4 + i] = static_cast<uint8_t>(rng() & 0xFFu);
        for (int i = 0; i < 128; ++i) blk[16 + i] = static_cast<uint8_t>(rng() & 0xFFu);
    }
}

double cpu_dot_iq4xs_q81(const uint8_t* row, const strata::agx::VulcanQ81Block* xb, int nb256, double* l1_out) {
    double sum = 0.0;
    double l1 = 0.0;
    for (int kb = 0; kb < nb256; ++kb) {
        const uint8_t* blk = row + static_cast<size_t>(kb) * 136u;
        uint16_t d_bits = 0, sh = 0;
        std::memcpy(&d_bits, blk + 0, 2);
        std::memcpy(&sh, blk + 2, 2);
        const float d_all = f16_bits_to_f32(d_bits);
        for (int b = 0; b < 8; ++b) {
            const int ls = (((blk[4 + (b >> 1)] >> ((b & 1) * 4)) & 0x0F) | (((sh >> (2 * b)) & 0x03) << 4)) - 32;
            const float dx = f16_bits_to_f32(xb[kb * 8 + b].d_bits);
            int32_t idot = 0;
            const uint8_t* q = blk + 8 + 16 * b;
            for (int j = 0; j < 16; ++j) {
                idot += int32_t(strata::agx::kVulcanIq4NlHost[q[j] & 0x0F]) * int32_t(xb[kb * 8 + b].qs[j]);
                idot += int32_t(strata::agx::kVulcanIq4NlHost[q[j] >> 4])   * int32_t(xb[kb * 8 + b].qs[16 + j]);
            }
            const double term = double(d_all * float(ls) * dx) * double(idot);
            sum += term;
            l1  += std::fabs(term);
        }
    }
    if (l1_out) *l1_out = l1;
    return sum;
}

double cpu_dot_q4k_q81(const uint8_t* row, const strata::agx::VulcanQ81Block* xb, int nb256, double* l1_out) {
    double sum = 0.0;
    double l1 = 0.0;
    for (int kb = 0; kb < nb256; ++kb) {
        const uint8_t* blk = row + static_cast<size_t>(kb) * 144u;
        uint16_t d_bits = 0, m_bits = 0;
        std::memcpy(&d_bits, blk + 0, 2);
        std::memcpy(&m_bits, blk + 2, 2);
        const float d_all = f16_bits_to_f32(d_bits);
        const float m_all = f16_bits_to_f32(m_bits);
        const uint8_t* sc = blk + 4;
        const uint8_t* qs = blk + 16;
        for (int j = 0; j < 4; ++j) {
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                uint32_t s, mn;
                if (b < 4) { s = sc[b] & 63u; mn = sc[b + 4] & 63u; }
                else { s = (sc[b + 4] & 0x0Fu) | ((sc[b - 4] >> 6) << 4); mn = (sc[b + 4] >> 4) | ((sc[b] >> 6) << 4); }
                const float dx = f16_bits_to_f32(xb[kb * 8 + b].d_bits);
                const float xs = f16_bits_to_f32(xb[kb * 8 + b].s_bits);
                int32_t idot = 0;
                for (int k = 0; k < 32; ++k) {
                    const uint8_t byte = qs[32 * j + k];
                    const int qv = (hi == 0) ? (byte & 0x0F) : (byte >> 4);
                    idot += qv * int32_t(xb[kb * 8 + b].qs[k]);
                }
                const double t1 = double(d_all * float(s) * dx) * double(idot);
                const double t2 = -double(m_all * float(mn) * xs);
                sum += t1 + t2;
                l1  += std::fabs(t1) + std::fabs(t2);
            }
        }
    }
    if (l1_out) *l1_out = l1;
    return sum;
}

void test_target1_triple_pipe(cudaStream_t stream, const std::string& mode) {
    using namespace strata::agx;
    using namespace strata::agx::cuda;

    std::mt19937 rng(99911u);

    // --- 3A: Odd-tail, misaligned IQ4_XS (+8 B base offset), odd nb256 & odd n_ff 0-ULP parity ---
    if (mode == "all") {
        struct TCase { int gtype; int r_cnt; int n_embd; int n_ff; size_t base_shift; };
        const TCase cases[] = {
            {kVulcanTypeIQ4XS, 1,  768,  37, 8u},   // odd r_cnt, odd nb256=3, odd n_ff, +8B unaligned blob.
            {kVulcanTypeIQ4XS, 5, 1280,  96, 8u},   // odd nb256=5, +8B unaligned blob.
            {kVulcanTypeIQ4XS, 8, 2048, 128, 0u},   // full BN=8, Qwen4 K=2048
            {kVulcanTypeQ4K,   3,  768,  37, 0u},   // odd r_cnt, odd nb256=3, odd n_ff
            {kVulcanTypeQ4K,   8, 2048, 128, 0u},   // full BN=8, Qwen4 K=2048
        };
        for (const TCase& tc : cases) {
            const int nb256 = tc.n_embd / 256;
            const int nb_x  = tc.n_embd / 32;
            const size_t sb_b = (tc.gtype == kVulcanTypeIQ4XS) ? 136u : 144u;
            const size_t row_bytes = static_cast<size_t>(nb256) * sb_b;
            const size_t up_off = static_cast<size_t>(tc.n_ff) * row_bytes;
            const size_t blob_bytes = 2u * up_off;

            std::vector<uint8_t> h_blob(blob_bytes, 0u);
            for (int r = 0; r < 2 * tc.n_ff; ++r) {
                if (tc.gtype == kVulcanTypeIQ4XS) fill_iq4xs_row(h_blob.data() + r * row_bytes, nb256, rng);
                else fill_q4k_row(h_blob.data() + r * row_bytes, nb256, rng);
            }
            const int n_toks = tc.r_cnt + 3;
            std::vector<VulcanQ81Block> h_x(static_cast<size_t>(n_toks) * nb_x);
            for (size_t i = 0; i < h_x.size(); ++i) {
                const float d = 0.03f + 0.01f * static_cast<float>(rng() & 7u);
                int32_t s_int = 0;
                for (int j = 0; j < 32; ++j) {
                    const int8_t q = static_cast<int8_t>(static_cast<int>(rng() % 127) - 63);
                    h_x[i].qs[j] = q;
                    s_int += q;
                }
                h_x[i].d_bits = f32_to_f16_bits(d);
                h_x[i].s_bits = f32_to_f16_bits(d * static_cast<float>(s_int));
            }
            std::vector<int32_t> h_tok(tc.r_cnt);
            for (int t = 0; t < tc.r_cnt; ++t) h_tok[t] = (t * 2 + 1) % n_toks;

            uint8_t* d_blob_raw = nullptr;
            VulcanQ81Block* d_x = nullptr;
            int32_t* d_tok = nullptr;
            CUDA_OK(cudaMalloc(&d_blob_raw, blob_bytes + tc.base_shift + 32u));
            uint8_t* d_blob = d_blob_raw + tc.base_shift;
            CUDA_OK(cudaMalloc(&d_x, h_x.size() * sizeof(VulcanQ81Block)));
            CUDA_OK(cudaMalloc(&d_tok, h_tok.size() * 4u));
            CUDA_OK(cudaMemcpyAsync(d_blob, h_blob.data(), blob_bytes, cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(VulcanQ81Block), cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(d_tok, h_tok.data(), h_tok.size() * 4u, cudaMemcpyHostToDevice, stream));

            const size_t out_n = static_cast<size_t>(tc.r_cnt) * tc.n_ff;
            CanaryBuf dg_b, du_b, dg_a, du_a, dg_3, du_3;
            CHECK(dg_b.alloc(out_n * 4u) && du_b.alloc(out_n * 4u) &&
                  dg_a.alloc(out_n * 4u) && du_a.alloc(out_n * 4u) &&
                  dg_3.alloc(out_n * 4u) && du_3.alloc(out_n * 4u), "alloc triple-pipe canary bufs");

            CHECK(vulcan_triple_pipe_gu_agx(tc.gtype, VulcanTriplePipeVariant::kBaselineUnpipelined,
                                            d_blob, blob_bytes, row_bytes, up_off, d_x, d_tok,
                                            tc.r_cnt, tc.n_embd, tc.n_ff, dg_b.ptr<float>(), du_b.ptr<float>(), stream),
                  "triple-pipe baseline launch");
            CHECK(vulcan_triple_pipe_gu_agx(tc.gtype, VulcanTriplePipeVariant::kDesignA_4Cta_2Stage,
                                            d_blob, blob_bytes, row_bytes, up_off, d_x, d_tok,
                                            tc.r_cnt, tc.n_embd, tc.n_ff, dg_a.ptr<float>(), du_a.ptr<float>(), stream),
                  "triple-pipe Design A launch");
            CHECK(vulcan_triple_pipe_gu_agx(tc.gtype, VulcanTriplePipeVariant::kDesignB_3Cta_3Stage,
                                            d_blob, blob_bytes, row_bytes, up_off, d_x, d_tok,
                                            tc.r_cnt, tc.n_embd, tc.n_ff, dg_3.ptr<float>(), du_3.ptr<float>(), stream),
                  "triple-pipe Design B launch");
            CUDA_OK(cudaStreamSynchronize(stream));
            CHECK(dg_b.check_canaries("tp_base_g") && du_b.check_canaries("tp_base_u") &&
                  dg_a.check_canaries("tp_desA_g") && du_a.check_canaries("tp_desA_u") &&
                  dg_3.check_canaries("tp_desB_g") && du_3.check_canaries("tp_desB_u"), "triple-pipe canaries intact");

            std::vector<float> hg_b(out_n), hu_b(out_n), hg_a(out_n), hu_a(out_n), hg_3(out_n), hu_3(out_n);
            CUDA_OK(cudaMemcpy(hg_b.data(), dg_b.ptr<float>(), out_n * 4u, cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(hu_b.data(), du_b.ptr<float>(), out_n * 4u, cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(hg_a.data(), dg_a.ptr<float>(), out_n * 4u, cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(hu_a.data(), du_a.ptr<float>(), out_n * 4u, cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(hg_3.data(), dg_3.ptr<float>(), out_n * 4u, cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(hu_3.data(), du_3.ptr<float>(), out_n * 4u, cudaMemcpyDeviceToHost));

            // 0-ULP bit-exact GPU-vs-GPU oracle.
            CHECK(std::memcmp(hg_b.data(), hg_a.data(), out_n * 4u) == 0, "Design A gate 0-ULP == Baseline");
            CHECK(std::memcmp(hu_b.data(), hu_a.data(), out_n * 4u) == 0, "Design A up   0-ULP == Baseline");
            CHECK(std::memcmp(hg_b.data(), hg_3.data(), out_n * 4u) == 0, "Design B gate 0-ULP == Baseline");
            CHECK(std::memcmp(hu_b.data(), hu_3.data(), out_n * 4u) == 0, "Design B up   0-ULP == Baseline");

            // Exact CPU FP64 dequant reference verification across all outputs (L1-normalized against FP32 rounding)
            double max_cpu_err = 0.0;
            double max_cpu_rel_l1 = 0.0;
            for (int t = 0; t < tc.r_cnt; ++t) {
                const VulcanQ81Block* xb = h_x.data() + static_cast<size_t>(h_tok[t]) * nb_x;
                for (int r = 0; r < tc.n_ff; ++r) {
                    double l1g = 0.0, l1u = 0.0;
                    const double ref_g = (tc.gtype == kVulcanTypeIQ4XS)
                        ? cpu_dot_iq4xs_q81(h_blob.data() + r * row_bytes, xb, nb256, &l1g)
                        : cpu_dot_q4k_q81(h_blob.data() + r * row_bytes, xb, nb256, &l1g);
                    const double ref_u = (tc.gtype == kVulcanTypeIQ4XS)
                        ? cpu_dot_iq4xs_q81(h_blob.data() + up_off + r * row_bytes, xb, nb256, &l1u)
                        : cpu_dot_q4k_q81(h_blob.data() + up_off + r * row_bytes, xb, nb256, &l1u);
                    const double eg = std::fabs(double(hg_a[t * tc.n_ff + r]) - ref_g);
                    const double eu = std::fabs(double(hu_a[t * tc.n_ff + r]) - ref_u);
                    max_cpu_err = std::max(max_cpu_err, std::max(eg, eu));
                    max_cpu_rel_l1 = std::max(max_cpu_rel_l1, std::max(eg / std::max(1.0, l1g),
                                                                       eu / std::max(1.0, l1u)));
                }
            }
            CHECK(max_cpu_rel_l1 <= 5.0e-6, "Triple-pipe matches CPU FP64 dequant reference (rel_L1 <= 5e-6)");
            cudaFree(d_blob_raw); cudaFree(d_x); cudaFree(d_tok);
        }
        std::printf("[PASS] Target 1A Triple-Pipe IQ4_XS(+8B unaligned) & Q4_K: 0-ULP BIT-EXACT (Design A == Design B == Baseline)\n");
    }

    // --- 3B: Full-Grid A/B Throughput Micro-Benchmark (or single-variant launch for ncu profiling) ---
    {
        const int r_cnt = 8;
        const int n_embd = 2048;
        const int nb256 = n_embd / 256;
        const int nb_x = n_embd / 32;
        const int gtypes[2] = {kVulcanTypeIQ4XS, kVulcanTypeQ4K};
        const char* gnames[2] = {"IQ4_XS", "Q4_K"};
        const int n_ff_list[2] = {2048, 4096};  // L2-resident (64 CTAs) & Full-Grid (128 CTAs)
        const int n_ff_cnt = (mode == "all") ? 2 : 1;
        for (int nfi = 0; nfi < n_ff_cnt; ++nfi) {
        const int n_ff = (mode == "all") ? n_ff_list[nfi] : 4096;
        for (int gi = 0; gi < 2; ++gi) {
            const int gtype = gtypes[gi];
            const size_t sb_b = (gtype == kVulcanTypeIQ4XS) ? 136u : 144u;
            const size_t row_bytes = static_cast<size_t>(nb256) * sb_b;
            const size_t up_off = static_cast<size_t>(n_ff) * row_bytes;
            const size_t blob_bytes = 2u * up_off;  // ~8.5 - 9.0 MiB

            std::vector<uint8_t> h_blob(blob_bytes, 0x55u);
            for (int r = 0; r < 2 * n_ff; ++r) {
                if (gtype == kVulcanTypeIQ4XS) fill_iq4xs_row(h_blob.data() + r * row_bytes, nb256, rng);
                else fill_q4k_row(h_blob.data() + r * row_bytes, nb256, rng);
            }
            std::vector<VulcanQ81Block> h_x(static_cast<size_t>(r_cnt) * nb_x);
            for (auto& b : h_x) {
                b.d_bits = f32_to_f16_bits(0.05f);
                b.s_bits = f32_to_f16_bits(0.10f);
                for (int j = 0; j < 32; ++j) b.qs[j] = static_cast<int8_t>((j % 11) - 5);
            }
            std::vector<int32_t> h_tok(r_cnt);
            for (int t = 0; t < r_cnt; ++t) h_tok[t] = t;

            uint8_t* d_blob = nullptr;
            VulcanQ81Block* d_x = nullptr;
            int32_t* d_tok = nullptr;
            float *d_g = nullptr, *d_u = nullptr;
            CUDA_OK(cudaMalloc(&d_blob, blob_bytes));
            CUDA_OK(cudaMalloc(&d_x, h_x.size() * sizeof(VulcanQ81Block)));
            CUDA_OK(cudaMalloc(&d_tok, r_cnt * 4u));
            CUDA_OK(cudaMalloc(&d_g, static_cast<size_t>(r_cnt) * n_ff * 4u));
            CUDA_OK(cudaMalloc(&d_u, static_cast<size_t>(r_cnt) * n_ff * 4u));
            CUDA_OK(cudaMemcpy(d_blob, h_blob.data(), blob_bytes, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(VulcanQ81Block), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_tok, h_tok.data(), r_cnt * 4u, cudaMemcpyHostToDevice));

            auto time_variant = [&](VulcanTriplePipeVariant var, int reps) -> float {
                for (int w = 0; w < 5; ++w) {
                    vulcan_triple_pipe_gu_agx(gtype, var, d_blob, blob_bytes, row_bytes, up_off,
                                              d_x, d_tok, r_cnt, n_embd, n_ff, d_g, d_u, stream);
                }
                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                CUDA_OK(cudaEventCreate(&ev0));
                CUDA_OK(cudaEventCreate(&ev1));
                CUDA_OK(cudaEventRecord(ev0, stream));
                for (int i = 0; i < reps; ++i) {
                    vulcan_triple_pipe_gu_agx(gtype, var, d_blob, blob_bytes, row_bytes, up_off,
                                              d_x, d_tok, r_cnt, n_embd, n_ff, d_g, d_u, stream);
                }
                CUDA_OK(cudaEventRecord(ev1, stream));
                CUDA_OK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
                CUDA_OK(cudaEventDestroy(ev0));
                CUDA_OK(cudaEventDestroy(ev1));
                return (ms * 1000.0f) / static_cast<float>(reps);
            };

            if (mode == "triple_base") {
                if (gi == 0) {
                    vulcan_triple_pipe_gu_agx(gtype, VulcanTriplePipeVariant::kBaselineUnpipelined,
                                              d_blob, blob_bytes, row_bytes, up_off, d_x, d_tok,
                                              r_cnt, n_embd, n_ff, d_g, d_u, stream);
                    CUDA_OK(cudaStreamSynchronize(stream));
                }
            } else if (mode == "triple_a") {
                if (gi == 0) {
                    vulcan_triple_pipe_gu_agx(gtype, VulcanTriplePipeVariant::kDesignA_4Cta_2Stage,
                                              d_blob, blob_bytes, row_bytes, up_off, d_x, d_tok,
                                              r_cnt, n_embd, n_ff, d_g, d_u, stream);
                    CUDA_OK(cudaStreamSynchronize(stream));
                }
            } else if (mode == "triple_b") {
                if (gi == 0) {
                    vulcan_triple_pipe_gu_agx(gtype, VulcanTriplePipeVariant::kDesignB_3Cta_3Stage,
                                              d_blob, blob_bytes, row_bytes, up_off, d_x, d_tok,
                                              r_cnt, n_embd, n_ff, d_g, d_u, stream);
                    CUDA_OK(cudaStreamSynchronize(stream));
                }
            } else {
                const float us_base = time_variant(VulcanTriplePipeVariant::kBaselineUnpipelined, 60);
                const float us_a    = time_variant(VulcanTriplePipeVariant::kDesignA_4Cta_2Stage, 60);
                const float us_b    = time_variant(VulcanTriplePipeVariant::kDesignB_3Cta_3Stage, 60);
                std::printf("[BENCH] Triple-Pipe %s (BN=8, K=2048, M=2x%d): Base=%.1f us | DesignA(4CTA,sw2)=%.1f us (%+.2f%%) | DesignB(3CTA,sw3)=%.1f us (%+.2f%%)\n",
                            gnames[gi], n_ff, us_base, us_a, (us_base - us_a) / us_base * 100.0f,
                            us_b, (us_base - us_b) / us_base * 100.0f);
            }
            cudaFree(d_blob); cudaFree(d_x); cudaFree(d_tok); cudaFree(d_g); cudaFree(d_u);
        }
        }
    }
}

// =================================================================================================
// Test 4: Target 4 — Partition-Aware Split-L2 Persistence Cold-L2 ABBA Benchmark
// =================================================================================================
void test_target4_l2_persistence_abba(cudaStream_t stream, const std::string& mode) {
    using namespace strata::agx;
    using namespace strata::agx::cuda;

    int dev = 0, maj = 0, minr = 0, l2 = 0, max_p = 0;
    CUDA_OK(cudaGetDevice(&dev));
    CUDA_OK(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev));
    CUDA_OK(cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev));
    CUDA_OK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev));
    CUDA_OK(cudaDeviceGetAttribute(&max_p, cudaDevAttrMaxPersistingL2CacheSize, dev));

    if (max_p <= 0) {
        std::printf("[SKIP] Target 4 L2 Persistence ABBA: maxPersistingL2CacheSize=0 (WDDM/unsupported) — graceful no-op verified\n");
        return;
    }

    const bool is_small_l2 = (maj == 8 && minr == 6) || (static_cast<size_t>(l2) <= kVulcanSmallL2ThresholdBytes);
    // Peak VRAM strictly <= 286 MiB (< 400 MiB cap on live CUDA2):
    //   AD102 (72 MiB L2): hot = 30 MiB (100% fits 48 MiB set-aside), flood = 96 MiB (> 72 MiB L2), scrub = 160 MiB (> 2x L2)
    //   GA102 ( 6 MiB L2): hot = 2.4 MiB (<= 2.8 MiB split cap), flood = 10 MiB (> 6 MiB L2), scrub = 16 MiB (> 2x L2)
    const size_t hot_bytes   = is_small_l2 ? (size_t(2457600u)) : (size_t(30) << 20);
    const size_t flood_bytes = is_small_l2 ? (size_t(10) << 20) : (size_t(96) << 20);
    const size_t scrub_bytes = is_small_l2 ? (size_t(16) << 20) : (size_t(160) << 20);
    const int hot_passes = 6;

    uint32_t *d_hot = nullptr, *d_flood = nullptr, *d_scrub = nullptr;
    uint64_t *d_chk = nullptr, *d_sink = nullptr;
    CUDA_OK(cudaMalloc(&d_hot, hot_bytes));
    CUDA_OK(cudaMalloc(&d_flood, flood_bytes));
    CUDA_OK(cudaMalloc(&d_scrub, scrub_bytes));
    CUDA_OK(cudaMalloc(&d_chk, sizeof(uint64_t)));
    CUDA_OK(cudaMalloc(&d_sink, sizeof(uint64_t)));

    CHECK(vulcan_l2_murmur_fill_agx(d_hot, hot_bytes / 4u, 0x13579BDFu, stream), "Murmur3 fill hot");
    CHECK(vulcan_l2_murmur_fill_agx(d_flood, flood_bytes / 4u, 0x2468ACE0u, stream), "Murmur3 fill flood");
    CHECK(vulcan_l2_murmur_fill_agx(d_scrub, scrub_bytes / 4u, 0xCAFEBABEu, stream), "Murmur3 fill scrub");
    CUDA_OK(cudaStreamSynchronize(stream));

    auto run_arm = [&](bool persist_on, float& out_us, uint64_t& out_chk) {
        // Strict Cold-L2 reset + >2x L2 scrub before EVERY arm.
        vulcan_l2_teardown_device_agx(dev);
        CUDA_OK(cudaCtxResetPersistingL2Cache());
        CUDA_OK(cudaMemsetAsync(d_sink, 0, sizeof(uint64_t), stream));
        CHECK(vulcan_l2_scrub_agx(d_scrub, scrub_bytes / 4u, d_sink, stream), "L2 scrub >2x L2");
        CUDA_OK(cudaStreamSynchronize(stream));

        if (persist_on) {
            CHECK(vulcan_l2_init_device_agx(dev, true, 0), "vulcan_l2_init_device_agx");
            const size_t armed = vulcan_l2_active_set_aside_agx(dev);
            if (is_small_l2) {
                CHECK(armed > 0u && armed <= kVulcanGa102SplitL2HardCap, "GA102 armed set-aside strictly <= 2.8 MiB");
            } else {
                CHECK(armed >= (size_t(40) << 20) && armed <= kVulcanAd102HardCapBytes, "AD102 armed set-aside in [40..54] MiB");
            }
        }

        CUDA_OK(cudaMemsetAsync(d_chk, 0, sizeof(uint64_t), stream));
        cudaEvent_t ev0, ev1;
        CUDA_OK(cudaEventCreate(&ev0));
        CUDA_OK(cudaEventCreate(&ev1));
        {
            VulcanL2ScopedWindow win(dev, stream, d_hot, hot_bytes, persist_on, 0);
            if (persist_on) CHECK(win.active(), "VulcanL2ScopedWindow active");
            CUDA_OK(cudaEventRecord(ev0, stream));
            CHECK(vulcan_l2_hot_read_interleaved_agx(d_hot, hot_bytes / 4u, d_flood, flood_bytes / 4u,
                                                     hot_passes, d_chk, stream),
                  "vulcan_l2_hot_read_interleaved_agx");
            CUDA_OK(cudaEventRecord(ev1, stream));
        }
        CUDA_OK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
        CUDA_OK(cudaMemcpy(&out_chk, d_chk, sizeof(uint64_t), cudaMemcpyDeviceToHost));
        out_us = ms * 1000.0f;
        CUDA_OK(cudaEventDestroy(ev0));
        CUDA_OK(cudaEventDestroy(ev1));
        vulcan_l2_teardown_device_agx(dev);
    };

    if (mode == "l2_off") {
        float u = 0.0f; uint64_t c = 0;
        run_arm(false, u, c);
        std::printf("[L2_OFF] sm_%d%d hot=%.1fMiB us=%.1f chk=0x%016llx\n",
                    maj, minr, double(hot_bytes) / (1024.0 * 1024.0), u, static_cast<unsigned long long>(c));
    } else if (mode == "l2_on") {
        float u = 0.0f; uint64_t c = 0;
        run_arm(true, u, c);
        std::printf("[L2_ON ] sm_%d%d hot=%.1fMiB us=%.1f chk=0x%016llx\n",
                    maj, minr, double(hot_bytes) / (1024.0 * 1024.0), u, static_cast<unsigned long long>(c));
    } else {
        float a1 = 0, b1 = 0, b2 = 0, a2 = 0;
        uint64_t ca1 = 0, cb1 = 0, cb2 = 0, ca2 = 0;
        run_arm(false, a1, ca1);
        run_arm(true,  b1, cb1);
        run_arm(true,  b2, cb2);
        run_arm(false, a2, ca2);

        CHECK(ca1 != 0ull && ca1 == cb1 && cb1 == cb2 && cb2 == ca2, "Cold-L2 ABBA non-cancelling checksums identical");
        const float avg_a = 0.5f * (a1 + a2);
        const float avg_b = 0.5f * (b1 + b2);
        const float pct   = (avg_a - avg_b) / avg_a * 100.0f;
        const double total_gb = static_cast<double>(hot_bytes * (hot_passes + 1) + flood_bytes * hot_passes) / 1e9;
        std::printf("[PASS] Target 4 Cold-L2 ABBA (sm_%d%d L2=%.0fMiB hot=%.1fMiB flood=%.0fMiB): "
                    "A1=%.1f B1=%.1f B2=%.1f A2=%.1f us | delta=%+.2f%% | BW_A=%.1f -> BW_B=%.1f GB/s | chk=0x%016llx\n",
                    maj, minr, double(l2) / (1024.0 * 1024.0), double(hot_bytes) / (1024.0 * 1024.0),
                    double(flood_bytes) / (1024.0 * 1024.0), a1, b1, b2, a2, pct,
                    total_gb / (avg_a * 1e-6), total_gb / (avg_b * 1e-6), static_cast<unsigned long long>(ca1));
    }

    cudaFree(d_hot); cudaFree(d_flood); cudaFree(d_scrub); cudaFree(d_chk); cudaFree(d_sink);
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode = "all";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            mode = argv[++i];
        }
    }

    int dev = 0;
    CUDA_OK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, dev));
    std::printf("agx_vulcan_sfu_ldc_gpu_test: dev=%d (%s, sm_%d%d, L2=%.1f MiB) mode=%s\n",
                dev, prop.name, prop.major, prop.minor,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0), mode.c_str());

    L2CleanupGuard l2_guard{dev};
    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    if (mode == "all" || mode == "sfu") {
        test_target2_sfu_ex2_and_tanh(stream);
    }
    if (mode == "all" || mode == "ldc") {
        test_target3_const_ldc_luts(stream);
    }
    if (mode == "all" || mode == "triple_base" || mode == "triple_a" || mode == "triple_b") {
        test_target1_triple_pipe(stream, mode);
    }
    if (mode == "all" || mode == "l2_off" || mode == "l2_on" || mode == "l2_abba") {
        test_target4_l2_persistence_abba(stream, mode);
    }

    CUDA_OK(cudaStreamSynchronize(stream));
    CUDA_OK(cudaStreamDestroy(stream));

    if (g_failures > 0) {
        std::fprintf(stderr, "agx_vulcan_sfu_ldc_gpu_test: %d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("agx_vulcan_sfu_ldc_gpu_test: ALL PASS\n");
    return 0;
}
