// src/agx/tests/agx_vulcan_sparsity_gpu_test.cu - Real-Silicon Verification, Test-0 Tagged-Lane
// Probe, Odd-Tail Dual-Canary Parity, CUDA-Graph Safety, and Cold-L2 ABBA Microbenchmark Suite
// for Dormant Tensor-Core Modes (STRATA_MTP_24_SPARSE, STRATA_QSA_COARSE_S4, STRATA_VIT_FP8_TC).

#include "strata/agx/vulcan_sparsity_mtp24.hpp"
#include "strata/agx/vulcan_sparsity_qsa_s4.hpp"
#include "strata/agx/vulcan_sparsity_vit_fp8.hpp"
#ifndef VULCAN_STANDALONE_NVCC
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/qsa_select.hpp"
#else
#include "strata/kernels/qsa.hpp"
#endif
#include "strata/quant/types.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

using namespace strata::agx;
using namespace strata::agx::cuda;

constexpr size_t kCanaryElems = 64;

#define CK(expr)                                                                                       \
    do {                                                                                               \
        cudaError_t _e = (expr);                                                                       \
        if (_e != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "FAIL CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

template <typename T>
struct GuardedBuf {
    T* raw = nullptr;
    T* ptr = nullptr;
    size_t count = 0;

    void alloc(size_t n) {
        free_buf();
        count = n;
        CK(cudaMalloc(&raw, (n + 2 * kCanaryElems) * sizeof(T)));
        ptr = raw + kCanaryElems;
        std::vector<uint8_t> pat(kCanaryElems * sizeof(T));
        for (size_t i = 0; i < pat.size(); ++i) pat[i] = static_cast<uint8_t>((i & 1) ? 0xC3u : 0x5Au);
        CK(cudaMemcpy(raw, pat.data(), pat.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ptr + count, pat.data(), pat.size(), cudaMemcpyHostToDevice));
        CK(cudaStreamSynchronize(nullptr));
    }

    bool check_canaries(const char* tag) const {
        std::vector<uint8_t> exp(kCanaryElems * sizeof(T));
        for (size_t i = 0; i < exp.size(); ++i) exp[i] = static_cast<uint8_t>((i & 1) ? 0xC3u : 0x5Au);
        std::vector<uint8_t> lo(exp.size()), hi(exp.size());
        CK(cudaMemcpy(lo.data(), raw, lo.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hi.data(), ptr + count, hi.size(), cudaMemcpyDeviceToHost));
        if (lo != exp || hi != exp) {
            std::fprintf(stderr, "FAIL CANARY [%s]: lo_ok=%d hi_ok=%d\n", tag, int(lo == exp), int(hi == exp));
            return false;
        }
        return true;
    }

    void upload(const std::vector<T>& h) {
        CK(cudaMemcpy(ptr, h.data(), count * sizeof(T), cudaMemcpyHostToDevice));
        CK(cudaStreamSynchronize(nullptr));
    }
    void download(std::vector<T>& h) const {
        h.resize(count);
        CK(cudaMemcpy(h.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    }
    void zero() {
        CK(cudaMemset(ptr, 0, count * sizeof(T)));
        CK(cudaStreamSynchronize(nullptr));
    }
    void free_buf() {
        if (raw) { (void) cudaFree(raw); raw = nullptr; ptr = nullptr; count = 0; }
    }
    ~GuardedBuf() { free_buf(); }
};

struct Q8_1Blk {
    uint16_t d;
    uint16_t s;
    int8_t   qs[32];
};
struct Q8_0Blk {
    uint16_t d;
    int8_t   qs[32];
};

std::vector<Q8_1Blk> make_q8_1_host(const float* x, int n_in, int ncols) {
    const int n_blk = n_in / 32;
    std::vector<Q8_1Blk> out(static_cast<size_t>(ncols) * n_blk);
    for (int c = 0; c < ncols; ++c) {
        for (int b = 0; b < n_blk; ++b) {
            const float* p = x + static_cast<size_t>(c) * n_in + b * 32;
            float amax = 0.0f, sum = 0.0f;
            for (int i = 0; i < 32; ++i) { amax = std::max(amax, std::fabs(p[i])); sum += p[i]; }
            const float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
            const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
            Q8_1Blk blk{};
            blk.d = vulcan_host_f32_to_f16(d);
            blk.s = vulcan_host_f32_to_f16(sum);
            for (int i = 0; i < 32; ++i) {
                blk.qs[i] = static_cast<int8_t>(std::clamp(static_cast<int>(std::nearbyint(p[i] * inv)), -127, 127));
            }
            out[static_cast<size_t>(c) * n_blk + b] = blk;
        }
    }
    return out;
}

std::vector<Q8_0Blk> make_q8_0_host(const float* w, int n_out, int n_in) {
    const int n_blk = n_in / 32;
    std::vector<Q8_0Blk> out(static_cast<size_t>(n_out) * n_blk);
    for (int r = 0; r < n_out; ++r) {
        for (int b = 0; b < n_blk; ++b) {
            const float* p = w + static_cast<size_t>(r) * n_in + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
            const float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
            const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
            Q8_0Blk blk{};
            blk.d = vulcan_host_f32_to_f16(d);
            for (int i = 0; i < 32; ++i) {
                blk.qs[i] = static_cast<int8_t>(std::clamp(static_cast<int>(std::nearbyint(p[i] * inv)), -127, 127));
            }
            out[static_cast<size_t>(r) * n_blk + b] = blk;
        }
    }
    return out;
}

__global__ void l2_scrub_kernel(uint4* __restrict__ buf, size_t n, uint32_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const uint32_t x = static_cast<uint32_t>(i) * 2654435761u ^ seed;
        buf[i] = make_uint4(x, x + 1u, x + 2u, x + 3u);
    }
}

void flush_l2(uint4* d_scrub, size_t n_u4, uint32_t seed, cudaStream_t st) {
    const unsigned blk = static_cast<unsigned>(std::min<size_t>((n_u4 + 255) / 256, 65535));
    l2_scrub_kernel<<<blk, 256, 0, st>>>(d_scrub, n_u4, seed);
    CK(cudaGetLastError());
}

#ifdef VULCAN_STANDALONE_NVCC
// Fast standalone reference kernels matching upstream Q8_0 MMVQ and FP32 QSA block_scores for quick
// 15-second direct-nvcc iteration (full CMake build links directly to real upstream strata_kernels).
__global__ void standalone_q8_0_mmvq_kernel(const uint8_t* __restrict__ w_q8,
                                            const uint8_t* __restrict__ x_q8_1,
                                            float* __restrict__ y,
                                            int n_in, int n_out, int ncols) {
    const int row = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int col = static_cast<int>(blockIdx.y);
    const int lane = threadIdx.x & 31;
    if (row >= n_out || col >= ncols) return;
    const int n_blk = n_in >> 5;
    const uint8_t* wr = w_q8 + static_cast<size_t>(row) * n_blk * 34u;
    const uint8_t* xc = x_q8_1 + static_cast<size_t>(col) * n_blk * 36u;
    float acc = 0.0f;
    for (int b = lane; b < n_blk; b += 32) {
        const uint8_t* wb = wr + b * 34u;
        const uint8_t* xb = xc + b * 36u;
        const float dw = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(wb)));
        const float dx = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(xb)));
        const int8_t* wq = reinterpret_cast<const int8_t*>(wb + 2);
        const int8_t* xq = reinterpret_cast<const int8_t*>(xb + 4);
        int dot = 0;
#pragma unroll
        for (int i = 0; i < 32; ++i) dot += static_cast<int>(wq[i]) * static_cast<int>(xq[i]);
        acc = fmaf(static_cast<float>(dot), dw * dx, acc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[static_cast<size_t>(col) * n_out + row] = acc;
}

__global__ void standalone_qsa_fp32_scores_kernel(const float* __restrict__ pooled,
                                                  const float* __restrict__ dead,
                                                  const float* __restrict__ q_idx,
                                                  const int32_t* __restrict__ steps,
                                                  int64_t max_blocks, float* __restrict__ out) {
    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * strata::kernels::kStepCount;
    const int64_t n_kv = st[strata::kernels::kStepNKv], n_bid = st[strata::kernels::kStepNBid];
    const int64_t b = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (b > n_bid || b >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const float* key = (b == n_bid) ? dead : (pooled + b * 128);
    const float4 k4 = *reinterpret_cast<const float4*>(key + lane * 4);
    const float* q = q_idx + qi * 4 * 128 + lane * 4;
    float sc = 0.0f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * 128);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        sc += (d > 0.0f) ? d : 0.0f;
    }
    if (lane == 0) {
        if (b == n_bid && (n_kv % 4) != 0) sc += 1e9f;
        out[qi * max_blocks + b] = sc;
    }
}

static void ref_q8_0_mmvq_dispatch(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t st) {
    const dim3 grid(static_cast<unsigned>((n_out + 3) / 4), static_cast<unsigned>(ncols));
    standalone_q8_0_mmvq_kernel<<<grid, 128, 0, st>>>(
        static_cast<const uint8_t*>(w), static_cast<const uint8_t*>(x), y, n_in, n_out, ncols);
    CK(cudaGetLastError());
}

static void ref_qsa_fp32_select_dispatch(const float* d_pooled, const float* d_dead, const float* d_q,
                                         const int32_t* d_steps, const std::vector<int32_t>& h_steps,
                                         int nq, int64_t max_blocks, int64_t cap,
                                         float* d_scores, int32_t* d_ids, cudaStream_t st, bool compute_ids) {
    const dim3 grid(static_cast<unsigned>((max_blocks + 7) / 8), static_cast<unsigned>(nq));
    standalone_qsa_fp32_scores_kernel<<<grid, 256, 0, st>>>(d_pooled, d_dead, d_q, d_steps, max_blocks, d_scores);
    CK(cudaGetLastError());
    if (!compute_ids) return;
    CK(cudaStreamSynchronize(st));
    std::vector<float> hs(static_cast<size_t>(nq) * max_blocks);
    CK(cudaMemcpy(hs.data(), d_scores, hs.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<int32_t> h_ids(static_cast<size_t>(nq) * cap, 0);
    for (int q = 0; q < nq; ++q) {
        const int32_t* s = h_steps.data() + q * strata::kernels::kStepCount;
        const int n_kv = s[strata::kernels::kStepNKv];
        const int n_bid = s[strata::kernels::kStepNBid];
        const int width = s[strata::kernels::kStepWidth];
        int32_t* out = h_ids.data() + q * cap;
        if (n_kv <= width) { for (int j = 0; j < n_kv; ++j) out[j] = j; continue; }
        struct E { uint32_t ok; int32_t b; int w; };
        std::vector<E> v;
        v.reserve(static_cast<size_t>(n_bid) + 1);
        for (int b = 0; b <= n_bid; ++b) {
            const int w = (b < n_bid) ? 4 : (n_kv - n_bid * 4);
            if (w <= 0) continue;
            v.push_back({vulcan_qsa_s4_ref::order_key_ref(hs[static_cast<size_t>(q) * max_blocks + b]), b, w});
        }
        std::sort(v.begin(), v.end(), [](const E& a, const E& b) {
            return (a.ok > b.ok) || (a.ok == b.ok && a.b < b.b);
        });
        std::vector<int32_t> blks;
        int cells = 0;
        for (const auto& e : v) { if (cells >= width) break; blks.push_back(e.b); cells += e.w; }
        std::sort(blks.begin(), blks.end());
        int pos = 0;
        for (int b : blks) {
            const int cnt = (b < n_bid) ? 4 : (n_kv - n_bid * 4);
            for (int c = 0; c < cnt && pos < width; ++c) out[pos++] = b * 4 + c;
        }
    }
    CK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
}
#endif

// =================================================================================================
// TEST-0: Mandatory Real-Silicon 0-ULP Proof Across 1,000 Pre-2:4-Zeroed Matrices + All 6 Nibbles
// =================================================================================================

bool run_test0_silicon_identity(cudaStream_t st) {
    std::printf("\n[Test-0] Mandatory Real-Silicon Identity Proof (IMMA.SP.16832/16864, HMMA.SP.16832.BF16, IMMA.8832.S4)\n");
    std::mt19937 rng(1337001u);

    // 1. Test 1,000 random pre-2:4-zeroed integer tiles across ALL 6 valid metadata nibbles {0x4,0x8,0x9,0xC,0xD,0xE}!
    constexpr int kTrials = 1000;
    constexpr int kM = 16, kN = 8, kK = 64;
    std::vector<VulcanSpInt8K32Tile> tiles_k32(kTrials);
    std::vector<VulcanSpInt8K64Tile> tiles_k64(kTrials);
    std::vector<VulcanSpW4A8K32Tile> tiles_w4(kTrials);
    std::vector<VulcanSpBf16K32TileCompact> tiles_bf16(kTrials * 2);

    std::vector<float> X(static_cast<size_t>(kN) * kK);
    std::vector<uint16_t> X_bf16(X.size());
    std::uniform_int_distribution<int> xdist(-6, 6);
    for (size_t i = 0; i < X.size(); ++i) {
        X[i] = static_cast<float>(xdist(rng));
        X_bf16[i] = vulcan_host_f32_to_bf16(X[i]);
    }
    // Unit-scale Q8_1 blocks (d=1.0) so integer arithmetic is 100.00% bit-exact (max_abs_err == 0.0f)
    std::vector<Q8_1Blk> xq(kN * 2);
    for (int c = 0; c < kN; ++c) {
        for (int b = 0; b < 2; ++b) {
            xq[c * 2 + b].d = vulcan_host_f32_to_f16(1.0f);
            xq[c * 2 + b].s = 0u;
            for (int i = 0; i < 32; ++i) xq[c * 2 + b].qs[i] = static_cast<int8_t>(X[c * kK + b * 32 + i]);
        }
    }

    std::uniform_int_distribution<int> wdist(-7, 7);
    std::vector<float> W_all(static_cast<size_t>(kTrials * kM) * kK, 0.0f);
    for (int tr = 0; tr < kTrials; ++tr) {
        for (int r = 0; r < kM; ++r) {
            for (int g = 0; g < 16; ++g) {
                const uint8_t nib = kVulcanValid24Meta[(tr + r + g) % 6];
                const int i0 = static_cast<int>(nib & 3u);
                const int i1 = static_cast<int>((nib >> 2) & 3u);
                int v0 = wdist(rng); if (v0 == 0) v0 = 3;
                int v1 = wdist(rng); if (v1 == 0) v1 = -5;
                W_all[static_cast<size_t>(tr * kM + r) * kK + g * 4 + i0] = static_cast<float>(v0);
                W_all[static_cast<size_t>(tr * kM + r) * kK + g * 4 + i1] = static_cast<float>(v1);
            }
        }
    }

    // Pack all 1,000 tiles (as one 16,000 x 64 matrix) and compare GPU vs exact CPU reference.
    constexpr int kOutAll = kTrials * kM;
    std::vector<VulcanSpInt8K32Tile> pk32;
    std::vector<VulcanSpInt8K64Tile> pk64;
    std::vector<VulcanSpW4A8K32Tile> pw4;
    std::vector<VulcanSpBf16K32TileCompact> pbf;
    if (!vulcan_pack_int8_24_k32_host(W_all.data(), nullptr, kOutAll, kK, pk32) ||
        !vulcan_pack_int8_24_k64_host(W_all.data(), nullptr, kOutAll, kK, pk64) ||
        !vulcan_pack_w4a8_24_k32_host(W_all.data(), nullptr, kOutAll, kK, pw4) ||
        !vulcan_pack_bf16_24_k32_host(W_all.data(), nullptr, kOutAll, kK, pbf)) {
        std::fprintf(stderr, "FAIL Test-0 host packing\n");
        return false;
    }

    std::vector<float> ref_k32(kN * kOutAll), ref_k64(kN * kOutAll), ref_w4(kN * kOutAll), ref_bf(kN * kOutAll);
    vulcan_ref_gemm_int8_24_k32(pk32.data(), xq.data(), ref_k32.data(), kOutAll, kK, kN);
    vulcan_ref_gemm_int8_24_k64(pk64.data(), xq.data(), ref_k64.data(), kOutAll, kK, kN);
    vulcan_ref_gemm_w4a8_24_k32(pw4.data(), xq.data(), ref_w4.data(), kOutAll, kK, kN);
    vulcan_ref_gemm_bf16_24_k32(pbf.data(), X_bf16.data(), ref_bf.data(), kOutAll, kK, kN);

    // Also compute exact dense FP32 reference for W_all * X^T (since W_all is ALREADY pre-2:4-zeroed with integers in [-7,+7])
    std::vector<float> ref_exact(kN * kOutAll, 0.0f);
    for (int c = 0; c < kN; ++c) {
        for (int r = 0; r < kOutAll; ++r) {
            float acc = 0.0f;
            for (int k = 0; k < kK; ++k) acc += W_all[static_cast<size_t>(r) * kK + k] * X[c * kK + k];
            ref_exact[static_cast<size_t>(c) * kOutAll + r] = acc;
        }
    }

    GuardedBuf<VulcanSpInt8K32Tile> d_k32; d_k32.alloc(pk32.size()); d_k32.upload(pk32);
    GuardedBuf<VulcanSpInt8K64Tile> d_k64; d_k64.alloc(pk64.size()); d_k64.upload(pk64);
    GuardedBuf<VulcanSpW4A8K32Tile> d_w4;  d_w4.alloc(pw4.size());   d_w4.upload(pw4);
    GuardedBuf<VulcanSpBf16K32TileCompact> d_bf; d_bf.alloc(pbf.size()); d_bf.upload(pbf);
    GuardedBuf<Q8_1Blk> d_xq; d_xq.alloc(xq.size()); d_xq.upload(xq);
    GuardedBuf<uint16_t> d_xbf; d_xbf.alloc(X_bf16.size()); d_xbf.upload(X_bf16);
    GuardedBuf<float> d_y; d_y.alloc(kN * kOutAll);

    auto check_err = [&](const char* label, const std::vector<float>& ref, float tol) -> bool {
        std::vector<float> got;
        d_y.download(got);
        if (!d_y.check_canaries(label)) return false;
        float max_abs = 0.0f;
        for (size_t i = 0; i < got.size(); ++i) max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
        std::printf("  %-26s : max_abs_err = %.6g (tol=%.1e) -> %s\n", label, max_abs, tol, (max_abs <= tol) ? "PASS" : "FAIL");
        return max_abs <= tol;
    };

    d_y.zero();
    if (!launch_vulcan_int8_24_k32_mmvq(d_k32.ptr, d_xq.ptr, d_y.ptr, kOutAll, kK, kN, st)) return false;
    CK(cudaStreamSynchronize(st));
    if (!check_err("IMMA.SP.16832.S8 (1000x)", ref_k32, 1e-4f)) return false;

    d_y.zero();
    if (!launch_vulcan_int8_24_k64_mmvq(d_k64.ptr, d_xq.ptr, d_y.ptr, kOutAll, kK, kN, st)) return false;
    CK(cudaStreamSynchronize(st));
    if (!check_err("IMMA.SP.16864.S8 (1000x)", ref_k64, 1e-4f)) return false;

    d_y.zero();
    if (!launch_vulcan_w4a8_24_k32_mmvq(d_w4.ptr, d_xq.ptr, d_y.ptr, kOutAll, kK, kN, st)) return false;
    CK(cudaStreamSynchronize(st));
    if (!check_err("W4A8->IMMA.SP.16832 (1000x)", ref_w4, 1e-4f)) return false;

    d_y.zero();
    if (!launch_vulcan_bf16_24_k32_gemm(d_bf.ptr, d_xbf.ptr, d_y.ptr, kOutAll, kK, kN, st)) return false;
    CK(cudaStreamSynchronize(st));
    // Pre-2:4-zeroed exact integers in BF16 have ZERO quantization error -> EXACT 0.000000 vs dense FP32.
    if (!check_err("HMMA.SP.16832.BF16 (0-ULP)", ref_exact, 0.0f)) return false;

    return true;
}

// =================================================================================================
// SUITE 1: STRATA_MTP_24_SPARSE Parity (Odd-Tail, GPU Compressor, Registry) + Cold-L2 ABBA Bench
// =================================================================================================

bool run_suite1_mtp24(cudaStream_t st, uint4* d_scrub, size_t scrub_u4) {
    std::printf("\n[Suite 1] STRATA_MTP_24_SPARSE: Odd-Tail Dual-Canary, GPU Compress, Registry & Cold-L2 ABBA\n");
    std::mt19937 rng(404040u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1. Odd-tail dual-canary across ncols in {1, 3, 7, 13, 24} and GPU compressor parity.
    constexpr int kOut = 2048, kIn = 2048;
    std::vector<float> W(static_cast<size_t>(kOut) * kIn);
    for (float& w : W) w = nd(rng);
    auto wq8 = make_q8_0_host(W.data(), kOut, kIn);
    std::vector<float> x_rms(kIn);
    for (int j = 0; j < kIn; ++j) x_rms[j] = 0.5f + ((j % 17 == 0) ? 8.0f : 0.5f);

    GuardedBuf<Q8_0Blk> d_q8; d_q8.alloc(wq8.size()); d_q8.upload(wq8);
    GuardedBuf<float> d_xr; d_xr.alloc(x_rms.size()); d_xr.upload(x_rms);
    const size_t n_tiles = static_cast<size_t>(kOut / 16) * (kIn / 64);
    GuardedBuf<VulcanSpW4A8K32Tile> d_w4; d_w4.alloc(n_tiles);
    GuardedBuf<VulcanSpInt8K32Tile> d_i8; d_i8.alloc(n_tiles);

    if (!launch_vulcan_compress_q8_0_to_24(d_q8.ptr, d_xr.ptr, d_w4.ptr, VulcanSparseFmt::kW4A8_24_K32, kOut, kIn, st)) return false;
    if (!launch_vulcan_compress_q8_0_to_24(d_q8.ptr, d_xr.ptr, d_i8.ptr, VulcanSparseFmt::kInt8_24_K32, kOut, kIn, st)) return false;
    CK(cudaStreamSynchronize(st));
    if (!d_w4.check_canaries("gpu_compress_w4") || !d_i8.check_canaries("gpu_compress_i8")) return false;

    std::vector<VulcanSpW4A8K32Tile> h_w4; d_w4.download(h_w4);
    std::vector<VulcanSpInt8K32Tile> h_i8; d_i8.download(h_i8);

    // Register into lock-free blk.40 registry and verify intercept + non-interference on unregistered ptr
    if (!vulcan_mtp24_register_prebuilt(d_q8.ptr, d_w4.ptr, VulcanSparseFmt::kW4A8_24_K32, kOut, kIn, 0, false)) return false;

    for (int nc : {1, 3, 7, 13, 24}) {
        std::vector<float> X(static_cast<size_t>(nc) * kIn);
        for (float& v : X) v = nd(rng);
        auto xq = make_q8_1_host(X.data(), kIn, nc);
        GuardedBuf<Q8_1Blk> d_xq; d_xq.alloc(xq.size()); d_xq.upload(xq);
        GuardedBuf<float> d_y; d_y.alloc(static_cast<size_t>(nc) * kOut);

        // Unregistered dummy pointer MUST return false immediately (0.000000 trunk KL invariant)
        if (try_vulcan_mtp24_mmvq(8, d_xr.ptr, d_xq.ptr, d_y.ptr, kIn, kOut, nc, st)) {
            std::fprintf(stderr, "FAIL: unregistered ptr intercepted!\n");
            return false;
        }
        if (!try_vulcan_mtp24_mmvq(8, d_q8.ptr, d_xq.ptr, d_y.ptr, kIn, kOut, nc, st)) {
            std::fprintf(stderr, "FAIL: registered blk.40 ptr not intercepted!\n");
            return false;
        }
        CK(cudaStreamSynchronize(st));
        if (!d_y.check_canaries("mtp24_odd_tail")) return false;
        std::vector<float> got, ref(static_cast<size_t>(nc) * kOut);
        d_y.download(got);
        vulcan_ref_gemm_w4a8_24_k32(h_w4.data(), xq.data(), ref.data(), kOut, kIn, nc);
        float max_err = 0.0f;
        for (size_t i = 0; i < got.size(); ++i) max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
        if (max_err > 1e-3f) {
            std::fprintf(stderr, "FAIL Suite 1 nc=%d max_err=%.6g\n", nc, max_err);
            return false;
        }
    }
    vulcan_mtp24_unregister_weight(d_q8.ptr);
    std::printf("  Odd-tail dual-canary (nc in {1,3,7,13,24}) + GPU compressor + O(1) registry: PASS\n");

    // 1d. Mode-5 W24C live Q8_1 collector round-trip -> save -> reload -> Wanda INT8 2:4 (#956)
    {
        const char* tmp_env = std::getenv("TMPDIR");
        const std::string w24c_path =
            std::string((tmp_env != nullptr && tmp_env[0] != '\0') ? tmp_env : ".") +
            "/vulcan_mode5_gpu_roundtrip.w24c";
        std::remove(w24c_path.c_str());

        constexpr int kCalCols = 8;
        std::vector<float> Xcal(static_cast<size_t>(kCalCols) * kIn);
        std::vector<float> exp_rms(kIn, 0.0f);
        for (int c = 0; c < kCalCols; ++c) {
            for (int j = 0; j < kIn; ++j) {
                const float v = nd(rng) * x_rms[j];
                Xcal[static_cast<size_t>(c) * kIn + j] = v;
                exp_rms[j] += v * v;
            }
        }
        for (int j = 0; j < kIn; ++j) exp_rms[j] = std::sqrt(exp_rms[j] / static_cast<float>(kCalCols));

        auto xq_cal = make_q8_1_host(Xcal.data(), kIn, kCalCols);
        GuardedBuf<Q8_1Blk> d_xq_cal; d_xq_cal.alloc(xq_cal.size()); d_xq_cal.upload(xq_cal);
        GuardedBuf<float> d_y_cal; d_y_cal.alloc(static_cast<size_t>(kCalCols) * kOut);

        if (!vulcan_mtp24_register_calib_collector(d_q8.ptr, "self_attn.q_proj.weight", kOut, kIn, 0, w24c_path.c_str())) {
            std::fprintf(stderr, "FAIL Suite 1d: register calib collector failed\n");
            return false;
        }
        // Mode-5 collector MUST return false so upstream dense native_mmvq executes bit-identically.
        if (try_vulcan_mtp24_mmvq(8, d_q8.ptr, d_xq_cal.ptr, d_y_cal.ptr, kIn, kOut, kCalCols, st)) {
            std::fprintf(stderr, "FAIL Suite 1d: mode=5 collector must return false (dense passthrough)!\n");
            return false;
        }
        CK(cudaStreamSynchronize(st));
        // Teardown triggers automatic W24C flush (same call site as MtpDrafter::~MtpDrafter())
        vulcan_mtp24_release_device(0);

        VulcanWandaCalibTable loaded;
        std::string err;
        if (!vulcan_wanda_calib_load(w24c_path, loaded, err)) {
            std::fprintf(stderr, "FAIL Suite 1d: reload W24C '%s' failed: %s\n", w24c_path.c_str(), err.c_str());
            return false;
        }
        std::remove(w24c_path.c_str());
        const float* got_rms = loaded.find("self_attn.q_proj.weight", kIn);
        if (got_rms == nullptr) {
            std::fprintf(stderr, "FAIL Suite 1d: loaded W24C missing self_attn.q_proj.weight!\n");
            return false;
        }
        double s2 = 0.0, e2 = 0.0;
        for (int j = 0; j < kIn; ++j) {
            s2 += static_cast<double>(exp_rms[j]) * exp_rms[j];
            const double d = static_cast<double>(got_rms[j]) - exp_rms[j];
            e2 += d * d;
        }
        const double rel_err = std::sqrt(e2 / std::max(s2, 1e-30));
        if (rel_err > 0.03) {
            std::fprintf(stderr, "FAIL Suite 1d: W24C collected x_rms rel_err=%.4f > 0.03\n", rel_err);
            return false;
        }
        // Verify reloaded W24C feeds Wanda INT8 2:4 cleanly (mode=3 path, zero mag_fallback)
        std::vector<VulcanSpInt8K32Tile> t_w3;
        if (!vulcan_pack_int8_24_k32_host(W.data(), got_rms, kOut, kIn, t_w3) || t_w3.empty()) {
            std::fprintf(stderr, "FAIL Suite 1d: Wanda INT8 pack from reloaded W24C failed\n");
            return false;
        }
        std::printf("  Suite 1d Mode-5 W24C collector round-trip (dense passthrough + save + reload rel_err=%.4f + Wanda INT8): PASS\n",
                    rel_err);
    }

    // 2. Cold-L2 ABBA microbenchmark on realistic blk.40 q_proj [8192, 2048] at T=1 and T=8.
    constexpr int kQOut = 8192, kQIn = 2048;
    std::vector<float> Wq(static_cast<size_t>(kQOut) * kQIn);
    for (float& v : Wq) v = nd(rng);
    auto wq8_q = make_q8_0_host(Wq.data(), kQOut, kQIn);
    std::vector<VulcanSpInt8K32Tile> t_i8q;
    std::vector<VulcanSpW4A8K32Tile> t_w4q;
    vulcan_pack_int8_24_k32_host(Wq.data(), nullptr, kQOut, kQIn, t_i8q);
    vulcan_pack_w4a8_24_k32_host(Wq.data(), nullptr, kQOut, kQIn, t_w4q);

    GuardedBuf<Q8_0Blk> d_wq8; d_wq8.alloc(wq8_q.size()); d_wq8.upload(wq8_q);
    GuardedBuf<VulcanSpInt8K32Tile> d_ti8; d_ti8.alloc(t_i8q.size()); d_ti8.upload(t_i8q);
    GuardedBuf<VulcanSpW4A8K32Tile> d_tw4; d_tw4.alloc(t_w4q.size()); d_tw4.upload(t_w4q);

    for (int T : {1, 8}) {
        std::vector<float> X(static_cast<size_t>(T) * kQIn, 0.25f);
        auto xq = make_q8_1_host(X.data(), kQIn, T);
        GuardedBuf<Q8_1Blk> d_xq; d_xq.alloc(xq.size()); d_xq.upload(xq);
        GuardedBuf<float> d_y; d_y.alloc(static_cast<size_t>(T) * kQOut);

        cudaEvent_t ev0, ev1;
        CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
        auto time_cold = [&](auto fn) -> double {
            const char* qsan_env = std::getenv("VULCAN_TEST_QUICK_SAN");
    const bool qsan = (qsan_env != nullptr && std::atoi(qsan_env) != 0);
            const int n_it = qsan ? 1 : 12;
            const int skip = qsan ? 0 : 2;
            std::vector<float> ms_list;
            for (int it = 0; it < n_it; ++it) {
                flush_l2(d_scrub, scrub_u4, static_cast<uint32_t>(it + 1), st);
                CK(cudaEventRecord(ev0, st));
                fn();
                CK(cudaEventRecord(ev1, st));
                CK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, ev0, ev1));
                if (it >= skip) ms_list.push_back(ms);
            }
            std::sort(ms_list.begin(), ms_list.end());
            return static_cast<double>(ms_list[ms_list.size() / 2]) * 1000.0;
        };

        const double us_dense_a1 = time_cold([&] {
#ifdef VULCAN_STANDALONE_NVCC
            ref_q8_0_mmvq_dispatch(d_wq8.ptr, d_xq.ptr, d_y.ptr, kQIn, kQOut, T, st);
#else
            strata::kernels::native_q8_0_mmvq(d_wq8.ptr, d_xq.ptr, d_y.ptr, kQIn, kQOut, T, st);
#endif
        });
        const double us_i8_24 = time_cold([&] {
            launch_vulcan_int8_24_k32_mmvq(d_ti8.ptr, d_xq.ptr, d_y.ptr, kQOut, kQIn, T, st);
        });
        const double us_w4_24 = time_cold([&] {
            launch_vulcan_w4a8_24_k32_mmvq(d_tw4.ptr, d_xq.ptr, d_y.ptr, kQOut, kQIn, T, st);
        });
        const double us_dense_a2 = time_cold([&] {
#ifdef VULCAN_STANDALONE_NVCC
            ref_q8_0_mmvq_dispatch(d_wq8.ptr, d_xq.ptr, d_y.ptr, kQIn, kQOut, T, st);
#else
            strata::kernels::native_q8_0_mmvq(d_wq8.ptr, d_xq.ptr, d_y.ptr, kQIn, kQOut, T, st);
#endif
        });
        const double us_dense = 0.5 * (us_dense_a1 + us_dense_a2);
        std::printf("  Cold-L2 ABBA blk.40 q_proj [8192x2048] T=%d: dense_Q8_0=%.1f us (A1=%.1f A2=%.1f) | "
                    "INT8_2:4=%.1f us (%.2fx) | W4A8_2:4=%.1f us (%.2fx)\n",
                    T, us_dense, us_dense_a1, us_dense_a2, us_i8_24, us_dense / us_i8_24,
                    us_w4_24, us_dense / us_w4_24);
        CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
    }
    return true;
}

// =================================================================================================
// SUITE 2: STRATA_QSA_COARSE_S4 (262K 10-Needle Parity, Odd w_tail, CUDA Graph, Cold-L2 ABBA)
// =================================================================================================

bool run_suite2_qsa_s4(cudaStream_t st, uint4* d_scrub, size_t scrub_u4) {
    std::printf("\n[Suite 2] STRATA_QSA_COARSE_S4 (IMMA.8832.S4.S4, 72 B/blk, 0 .nc): 262K 10-Needle, Graph & ABBA\n");
    constexpr int64_t kNBid = 65536;
    constexpr int64_t kMaxBlks = kNBid + 2;
    constexpr int64_t kCap = kQsaTcMaxWidth;
    constexpr int kNQ = 10;

    std::mt19937 rng(777888u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    // Pad pooled buffer by +32 zero blocks matching production QsaPooled stride so upstream
    // block_scores_wide_l8_kernel<32,16> never reads past end under memcheck --padding 256.
    std::vector<float> h_pooled(static_cast<size_t>(kNBid + 32) * 128, 0.0f);
    for (int64_t b = 0; b < kNBid; ++b) {
        float* row = h_pooled.data() + b * 128;
        double ss = 0.0;
        for (int d = 0; d < 128; ++d) { row[d] = nd(rng); ss += static_cast<double>(row[d]) * row[d]; }
        const float sc = 1.0f / std::sqrt(static_cast<float>(ss / 128.0) + 1e-6f);
        for (int d = 0; d < 128; ++d) row[d] *= sc;
    }
    std::vector<float> h_dead(128);
    std::memcpy(h_dead.data(), h_pooled.data(), 128 * sizeof(float));

    const int32_t needles[kNQ] = {1024, 6500, 14000, 21000, 28000, 32768, 41000, 49000, 56000, 64900};
    std::vector<float> h_q(static_cast<size_t>(kNQ) * 4 * 128);
    std::vector<int32_t> h_steps(static_cast<size_t>(kNQ) * strata::kernels::kStepCount, 0);
    for (int q = 0; q < kNQ; ++q) {
        const float* nk = h_pooled.data() + static_cast<size_t>(needles[q]) * 128;
        for (int h = 0; h < 4; ++h) {
            const float align = (h == 0 || h == 2) ? 0.80f : 0.12f;
            for (int d = 0; d < 128; ++d) {
                h_q[(q * 4 + h) * 128 + d] = align * nk[d] + (1.0f - align) * nd(rng);
            }
        }
        // Test all w_tail in {0, 1, 2, 3} AND short-context identity (q=9 has n_kv=1500 <= 2051)
        const int64_t n_kv = (q == 9) ? 1500 : (kNBid * 4 + (q % 4));
        int32_t* s = h_steps.data() + q * strata::kernels::kStepCount;
        s[0] = static_cast<int32_t>(n_kv - 1);
        s[strata::kernels::kStepNKv] = static_cast<int32_t>(n_kv);
        s[strata::kernels::kStepNBid] = static_cast<int32_t>(n_kv / 4);
        s[strata::kernels::kStepWidth] = static_cast<int32_t>(std::min<int64_t>(n_kv, kCap));
    }

    GuardedBuf<float> d_pooled; d_pooled.alloc(h_pooled.size()); d_pooled.upload(h_pooled);
    GuardedBuf<float> d_dead;   d_dead.alloc(128); d_dead.upload(h_dead);
    GuardedBuf<float> d_q;      d_q.alloc(h_q.size()); d_q.upload(h_q);
    GuardedBuf<int32_t> d_steps; d_steps.alloc(h_steps.size()); d_steps.upload(h_steps);
    GuardedBuf<VulcanQsaS4CodesRow> d_codes; d_codes.alloc(kNBid);
    GuardedBuf<VulcanQsaS4ScaleRow> d_scales; d_scales.alloc(kNBid);
    GuardedBuf<int32_t> d_ids_s4; d_ids_s4.alloc(static_cast<size_t>(kNQ) * kCap);
    GuardedBuf<int32_t> d_ids_ref; d_ids_ref.alloc(static_cast<size_t>(kNQ) * kCap); d_ids_ref.zero();
    GuardedBuf<float> d_scores_ref; d_scores_ref.alloc(static_cast<size_t>(kNQ) * kMaxBlks); d_scores_ref.zero();

    // 1. Quantize 262K pooled rows to 72 B/blk split-plane s4
    if (!vulcan_qsa_s4_quantize_range(d_pooled.ptr, d_codes.ptr, d_scales.ptr, 0, kNBid, st)) return false;

    // 2. Run upstream exact FP32 oracle (`qsa_block_scores` + `qsa_block_topk`)
    strata::kernels::QsaShapes sh{};
    sh.idx_dim = 128; sh.idx_n_head = 4; sh.idx_block = 4; sh.n_rot = 64; sh.idx_top_k = 2048;
    (void) sh;
#ifdef VULCAN_STANDALONE_NVCC
    ref_qsa_fp32_select_dispatch(d_pooled.ptr, d_dead.ptr, d_q.ptr, d_steps.ptr, h_steps,
                                 kNQ, kMaxBlks, kCap, d_scores_ref.ptr, d_ids_ref.ptr, st, true);
#else
    strata::kernels::qsa_block_scores(d_pooled.ptr, d_dead.ptr, d_q.ptr, d_steps.ptr, kNQ, kMaxBlks, sh, d_scores_ref.ptr, st);
    strata::kernels::qsa_block_topk(d_scores_ref.ptr, d_steps.ptr, kNQ, kMaxBlks, kCap, sh, d_ids_ref.ptr, st);
#endif

    // 3. Run Vulcan INT4 s4 Stage-1 -> Stage-2 exact FP32 rescore
    d_ids_s4.zero();
    if (!vulcan_qsa_s4_select_direct(d_pooled.ptr, d_codes.ptr, d_scales.ptr, d_dead.ptr, d_q.ptr,
                                     d_steps.ptr, kNQ, kMaxBlks, kCap, /*oversample=*/4, d_ids_s4.ptr, st)) {
        return false;
    }
    CK(cudaStreamSynchronize(st));
    if (!d_codes.check_canaries("qsa_s4_codes") || !d_scales.check_canaries("qsa_s4_scales") ||
        !d_ids_s4.check_canaries("qsa_s4_ids")) {
        return false;
    }

    std::vector<int32_t> h_s4, h_ref;
    d_ids_s4.download(h_s4);
    d_ids_ref.download(h_ref);

    double min_rec = 100.0;
    int needles_hit = 0;
    for (int q = 0; q < kNQ; ++q) {
        const int width = h_steps[q * strata::kernels::kStepCount + strata::kernels::kStepWidth];
        const int32_t* r = h_ref.data() + q * kCap;
        const int32_t* g = h_s4.data() + q * kCap;
        if (!std::is_sorted(g, g + width)) {
            std::fprintf(stderr, "FAIL Suite 2: query %d ids not ascending\n", q);
            return false;
        }
        std::unordered_set<int32_t> rs(r, r + width);
        int hits = 0;
        for (int i = 0; i < width; ++i) if (rs.count(g[i])) ++hits;
        const double rec = 100.0 * static_cast<double>(hits) / static_cast<double>(width);
        min_rec = std::min(min_rec, rec);
        if (q < 9) {
            bool nh = true;
            for (int c = 0; c < 4; ++c) if (!std::binary_search(g, g + width, needles[q] * 4 + c)) nh = false;
            if (nh) ++needles_hit;
        } else {
            // Short-context identity check (q=9, n_kv=1500): must be 100.00% bit-exact 0..1499
            if (hits != width) {
                std::fprintf(stderr, "FAIL Suite 2: short-context identity mismatch\n");
                return false;
            }
        }
    }
    std::printf("  262K Real-Silicon Parity (w_tail={0..3} + short-ctx): needles=%d/9 | min recall@2051=%.3f%%\n",
                needles_hit, min_rec);
    if (needles_hit != 9 || min_rec < 99.9) return false;

    // 4. CUDA-Graph Capture & 3x Replay Bitwise Determinism Test (Self-Zeroing Histogram)
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    if (!vulcan_qsa_s4_select_direct(d_pooled.ptr, d_codes.ptr, d_scales.ptr, d_dead.ptr, d_q.ptr,
                                     d_steps.ptr, kNQ, kMaxBlks, kCap, 4, d_ids_s4.ptr, st)) {
        cudaGraph_t abandon = nullptr;
        if (cudaStreamEndCapture(st, &abandon) == cudaSuccess && abandon != nullptr) {
            (void) cudaGraphDestroy(abandon);
        }
        (void) cudaGetLastError();
        return false;
    }
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int rep = 0; rep < 3; ++rep) {
        d_ids_s4.zero();
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        std::vector<int32_t> h_rep;
        d_ids_s4.download(h_rep);
        if (h_rep != h_s4) {
            std::fprintf(stderr, "FAIL Suite 2: CUDA Graph replay %d differed from eager!\n", rep);
            return false;
        }
    }
    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    std::printf("  CUDA-Graph capture + 3x replay bitwise determinism: PASS\n");

    // 4b. Suite 2b: Adversarial Determinism & Tie-Break Gauntlet (#853 P0 #2)
    //   - q=0,1: Clustered cut_bin (~1,800 blocks packed in 1 coarse bin -> admit_all_cut=1 + exact rescore)
    //   - q=2,3: Degenerate 65,536-block ALL-ZERO ReLU tie (w_tail=0 & w_tail=3 -> !admit_all_cut + n_tie_raw=4096>1024)
    //   - 8x repeated launches MUST be 100% bitwise identical (memcmp == 0) AND match exact lowest-ID oracle.
    {
        constexpr int kAdvNQ = 4;
        std::vector<float> h_p_adv(static_cast<size_t>(kNBid) * 128, 0.0f);
        for (int64_t b = 0; b < kNBid; ++b) {
            float* row = h_p_adv.data() + b * 128;
            // All keys have positive dim-0 so negative q_adv produces exact 0.0f ReLU everywhere,
            // while positive q_adv produces a massive tight cluster in dims 1..3.
            row[0] = 1.0f;
            if (b < 200) {
                row[1] = 2.0f + 1e-4f * static_cast<float>(b);
            } else if (b < 2000) {
                // 1,800 blocks inside ONE coarse bin (scores ~1.0000 +/- 1e-4, with exact ties every 4 blocks)
                row[1] = 1.0f + 1e-5f * static_cast<float>(b >> 2);
            } else {
                row[1] = 0.05f;
            }
        }
        std::vector<float> h_d_adv(128, 0.0f);
        h_d_adv[0] = 1.0f;
        std::vector<float> h_q_adv(static_cast<size_t>(kAdvNQ) * 4 * 128, 0.0f);
        // q=0,1: clustered positive scores on dim 1
        for (int q = 0; q < 2; ++q) {
            for (int h = 0; h < 4; ++h) h_q_adv[(q * 4 + h) * 128 + 1] = 1.0f;
        }
        // q=2,3: negative alignment on dim 0 -> ALL 65,536 blocks have exact ReLU score 0.0f.
        for (int q = 2; q < 4; ++q) {
            for (int h = 0; h < 4; ++h) h_q_adv[(q * 4 + h) * 128 + 0] = -1.0f;
        }
        std::vector<int32_t> h_st_adv(static_cast<size_t>(kAdvNQ) * strata::kernels::kStepCount, 0);
        const int64_t adv_nkv[kAdvNQ] = {kNBid * 4, kNBid * 4 + 3, kNBid * 4, kNBid * 4 + 3};
        for (int q = 0; q < kAdvNQ; ++q) {
            int32_t* s = h_st_adv.data() + q * strata::kernels::kStepCount;
            s[0] = static_cast<int32_t>(adv_nkv[q] - 1);
            s[strata::kernels::kStepNKv]   = static_cast<int32_t>(adv_nkv[q]);
            s[strata::kernels::kStepNBid]  = static_cast<int32_t>(adv_nkv[q] / 4);
            s[strata::kernels::kStepWidth] = static_cast<int32_t>(std::min<int64_t>(adv_nkv[q], kCap));
        }

        GuardedBuf<float> d_pa; d_pa.alloc(h_p_adv.size()); d_pa.upload(h_p_adv);
        GuardedBuf<float> d_da; d_da.alloc(128); d_da.upload(h_d_adv);
        GuardedBuf<float> d_qa; d_qa.alloc(h_q_adv.size()); d_qa.upload(h_q_adv);
        GuardedBuf<int32_t> d_sa; d_sa.alloc(h_st_adv.size()); d_sa.upload(h_st_adv);
        GuardedBuf<VulcanQsaS4CodesRow> d_ca; d_ca.alloc(kNBid);
        GuardedBuf<VulcanQsaS4ScaleRow> d_sca; d_sca.alloc(kNBid);
        GuardedBuf<int32_t> d_ia; d_ia.alloc(static_cast<size_t>(kAdvNQ) * kCap);

        if (!vulcan_qsa_s4_quantize_range(d_pa.ptr, d_ca.ptr, d_sca.ptr, 0, kNBid, st)) return false;
        std::vector<int32_t> first_run;
        for (int rep = 0; rep < 8; ++rep) {
            d_ia.zero();
            if (!vulcan_qsa_s4_select_direct(d_pa.ptr, d_ca.ptr, d_sca.ptr, d_da.ptr, d_qa.ptr,
                                             d_sa.ptr, kAdvNQ, kMaxBlks, kCap, 4, d_ia.ptr, st)) {
                return false;
            }
            CK(cudaStreamSynchronize(st));
            if (!d_ia.check_canaries("qsa_s4_adv_det")) return false;
            std::vector<int32_t> cur;
            d_ia.download(cur);
            if (rep == 0) {
                first_run = cur;
            } else if (std::memcmp(cur.data(), first_run.data(), cur.size() * sizeof(int32_t)) != 0) {
                std::fprintf(stderr, "FAIL Suite 2b: non-deterministic output on rep %d!\n", rep);
                return false;
            }
        }
        // Verify exact lowest-ID tie-break on q=2 (all-zero w_tail=0 -> 0..2047) & q=3 (w_tail=3 -> 0..2047 + tail)
        for (int i = 0; i < 2048; ++i) {
            if (first_run[2 * kCap + i] != i) {
                std::fprintf(stderr, "FAIL Suite 2b: all-zero w_tail=0 mismatch at %d (got %d exp %d)\n",
                             i, first_run[2 * kCap + i], i);
                return false;
            }
            if (first_run[3 * kCap + i] != i) {
                std::fprintf(stderr, "FAIL Suite 2b: all-zero w_tail=3 mismatch at %d (got %d exp %d)\n",
                             i, first_run[3 * kCap + i], i);
                return false;
            }
        }
        for (int c = 0; c < 3; ++c) {
            const int exp_id = static_cast<int>(kNBid * 4 + c);
            if (first_run[3 * kCap + 2048 + c] != exp_id) {
                std::fprintf(stderr, "FAIL Suite 2b: all-zero w_tail=3 tail mismatch at %d (got %d exp %d)\n",
                             2048 + c, first_run[3 * kCap + 2048 + c], exp_id);
                return false;
            }
        }
        // Verify q=0,1 clustered queries are sorted and contain all 200 strictly higher blocks (0..799)
        for (int q = 0; q < 2; ++q) {
            const int width = h_st_adv[q * strata::kernels::kStepCount + strata::kernels::kStepWidth];
            const int32_t* g = first_run.data() + q * kCap;
            if (!std::is_sorted(g, g + width)) {
                std::fprintf(stderr, "FAIL Suite 2b: clustered q=%d not ascending!\n", q);
                return false;
            }
            for (int id = 0; id < 800; ++id) {
                if (g[id] != id) {
                    std::fprintf(stderr, "FAIL Suite 2b: clustered q=%d missing top block id %d (got %d)\n",
                                 q, id, g[id]);
                    return false;
                }
            }
        }
        std::printf("  Suite 2b Adversarial Determinism (clustered cut_bin + 65536 all-zero tie, 8x memcmp==0, exact lowest-ID): PASS\n");
    }

    // 4c. Fail-closed cap > 4092 guard check (#897 P0 #1)
    if (vulcan_qsa_s4_select_direct(d_pooled.ptr, d_codes.ptr, d_scales.ptr, d_dead.ptr, d_q.ptr,
                                    d_steps.ptr, 1, kMaxBlks, /*cap=*/4096, 4, d_ids_s4.ptr, st)) {
        std::fprintf(stderr, "FAIL Suite 2c: direct QSA s4 must fail closed when cap=4096 > 4092!\n");
        return false;
    }
    std::printf("  Suite 2c Fail-closed cap>4092 guard: PASS\n");

    // 5. Cold-L2 ABBA microbenchmark at 262K (65,536 blocks), nq=8 (full 262K queries)
    constexpr int kBenchNQ = 8;
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
    auto time_cold = [&](auto fn) -> double {
        const char* qsan_env = std::getenv("VULCAN_TEST_QUICK_SAN");
    const bool qsan = (qsan_env != nullptr && std::atoi(qsan_env) != 0);
        const int n_it = qsan ? 1 : 10;
        const int skip = qsan ? 0 : 2;
        std::vector<float> ms_list;
        for (int it = 0; it < n_it; ++it) {
            flush_l2(d_scrub, scrub_u4, static_cast<uint32_t>(it + 100), st);
            CK(cudaEventRecord(ev0, st));
            fn();
            CK(cudaEventRecord(ev1, st));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            if (it >= skip) ms_list.push_back(ms);
        }
        std::sort(ms_list.begin(), ms_list.end());
        return static_cast<double>(ms_list[ms_list.size() / 2]) * 1000.0;
    };
    const double us_fp32_a1 = time_cold([&] {
#ifdef VULCAN_STANDALONE_NVCC
        ref_qsa_fp32_select_dispatch(d_pooled.ptr, d_dead.ptr, d_q.ptr, d_steps.ptr, h_steps,
                                     kBenchNQ, kMaxBlks, kCap, d_scores_ref.ptr, d_ids_ref.ptr, st, false);
#else
        strata::kernels::qsa_block_scores(d_pooled.ptr, d_dead.ptr, d_q.ptr, d_steps.ptr, kBenchNQ, kMaxBlks, sh, d_scores_ref.ptr, st);
        strata::kernels::qsa_block_topk(d_scores_ref.ptr, d_steps.ptr, kBenchNQ, kMaxBlks, kCap, sh, d_ids_ref.ptr, st);
#endif
    });
    const double us_s4_b1 = time_cold([&] {
        vulcan_qsa_s4_select_direct(d_pooled.ptr, d_codes.ptr, d_scales.ptr, d_dead.ptr, d_q.ptr,
                                    d_steps.ptr, kBenchNQ, kMaxBlks, kCap, 4, d_ids_s4.ptr, st);
    });
    const double us_fp32_a2 = time_cold([&] {
#ifdef VULCAN_STANDALONE_NVCC
        ref_qsa_fp32_select_dispatch(d_pooled.ptr, d_dead.ptr, d_q.ptr, d_steps.ptr, h_steps,
                                     kBenchNQ, kMaxBlks, kCap, d_scores_ref.ptr, d_ids_ref.ptr, st, false);
#else
        strata::kernels::qsa_block_scores(d_pooled.ptr, d_dead.ptr, d_q.ptr, d_steps.ptr, kBenchNQ, kMaxBlks, sh, d_scores_ref.ptr, st);
        strata::kernels::qsa_block_topk(d_scores_ref.ptr, d_steps.ptr, kBenchNQ, kMaxBlks, kCap, sh, d_ids_ref.ptr, st);
#endif
    });
    const double us_fp32 = 0.5 * (us_fp32_a1 + us_fp32_a2);
    std::printf("  Cold-L2 ABBA 262K QSA Select (nq=%d): FP32_upstream=%.1f us (A1=%.1f A2=%.1f) | "
                "Vulcan_S4_72B+ExactFP32=%.1f us (%.2fx speedup!)\n",
                kBenchNQ, us_fp32, us_fp32_a1, us_fp32_a2, us_s4_b1, us_fp32 / us_s4_b1);
    CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
    vulcan_qsa_s4_release_device(0);
    return true;
}

// =================================================================================================
// SUITE 3: STRATA_VIT_FP8_TC (1440p, 1080p M=120, Odd 1337x777 M=1029, Mode 1 vs Mode 2, TFLOPS)
// =================================================================================================

bool run_suite3_vit_fp8(cudaStream_t st) {
    std::printf("\n[Suite 3] STRATA_VIT_FP8_TC (AD102 sm_89 cuBLASLt FP8 + Custom Per-Row QMMA.16832.F32.E4M3)\n");
    int maj = 0, min = 0;
    CK(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, 0));
    CK(cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, 0));
    const int cc = maj * 10 + min;
    std::printf("  Active GPU compute capability: sm_%d\n", cc);
    if (cc < 89) {
        std::printf("  sm_%d < 89 -> verifying clean fallback returns false!\n", cc);
        if (vulcan_vit_fp8_tc_active(0)) return false;
        return true;
    }

    cublasHandle_t blas = nullptr;
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) return false;
    (void) cublasSetStream(blas, st);

    std::mt19937 rng(202689u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    struct Shape { const char* name; int M; int N; int K; bool outlier_rows; };
    const Shape shapes[] = {
        {"1440p_qkv_512",     512,  3456, 1152, false},
        {"1440p_up_2048",     2048, 4304, 1152, false},
        {"1440p_down_2048",   2048, 1152, 4304, false},
        {"1440p_merger_mm0",  512,  4608, 4608, false},
        {"1080p_merger_M120", 120,  4608, 4608, false},  // M % 16 == 8. (exercises ceil16 scratch pad)
        {"odd_1337x777_M1029",1029, 1152, 1152, true},   // Odd M + 25x high-contrast 1px micro-text outlier rows.
        {"odd_down_M1029_K4304", 1029, 1152, 4304, true}, // Both M%16=5 AND K%64=16 simultaneously.
    };

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));

    for (const auto& s : shapes) {
        std::vector<uint16_t> hA(static_cast<size_t>(s.M) * s.K);
        std::vector<uint16_t> hW(static_cast<size_t>(s.N) * s.K);
        for (int m = 0; m < s.M; ++m) {
            // Simulate 1px high-contrast IDE text edge patches (25x larger than dark canvas)
            const float row_gain = (s.outlier_rows && (m % 29 == 0)) ? 25.0f : 1.0f;
            for (int k = 0; k < s.K; ++k) {
                hA[static_cast<size_t>(m) * s.K + k] = vulcan_host_f32_to_f16(nd(rng) * row_gain);
            }
        }
        for (size_t i = 0; i < hW.size(); ++i) hW[i] = vulcan_host_f32_to_f16(nd(rng) * 0.5f);

        GuardedBuf<uint16_t> dA; dA.alloc(hA.size()); dA.upload(hA);
        GuardedBuf<uint16_t> dW; dW.alloc(hW.size()); dW.upload(hW);
        GuardedBuf<float> dY_ref;    dY_ref.alloc(static_cast<size_t>(s.M) * s.N);
        GuardedBuf<float> dY_m1;     dY_m1.alloc(static_cast<size_t>(s.M) * s.N);
        GuardedBuf<float> dY_m1_f16; dY_m1_f16.alloc(static_cast<size_t>(s.M) * s.N);
        GuardedBuf<float> dY_m2;     dY_m2.alloc(static_cast<size_t>(s.M) * s.N);

        // Reference FP16 -> FP32 cublasGemmEx (same call as vit_gpu.cu)
        const float alpha = 1.0f, beta = 0.0f;
        if (cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, s.N, s.M, s.K, &alpha,
                         dW.ptr, CUDA_R_16F, s.K, dA.ptr, CUDA_R_16F, s.K, &beta,
                         dY_ref.ptr, CUDA_R_32F, s.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }

        if (!vulcan_vit_fp8_register_weight(0, dW.ptr, dW.ptr, kVulcanVitF16, s.N, s.K, "v.blk.5.ffn_up.weight", st)) {
            std::fprintf(stderr, "FAIL Suite 3: register weight %s\n", s.name);
            return false;
        }

        std::string err;
        dY_m1.zero();
        if (!vulcan_vit_fp8_gemm_explicit(0, dW.ptr, dA.ptr, kVulcanVitF16, s.M, s.N, s.K, dY_m1.ptr,
                                          /*mode=*/1, /*fast_accum=*/true, err, st, /*out_f16=*/false)) {
            std::fprintf(stderr, "FAIL Suite 3 Mode 1 F32 %s: %s\n", s.name, err.c_str());
            return false;
        }
        dY_m1_f16.zero();
        const bool f16_ok = vulcan_vit_fp8_gemm_explicit(0, dW.ptr, dA.ptr, kVulcanVitF16, s.M, s.N, s.K,
                                                         dY_m1_f16.ptr, /*mode=*/1, /*fast_accum=*/true,
                                                         err, st, /*out_f16=*/true);
        if (!f16_ok) {
            std::fprintf(stderr, "FAIL Suite 3 Mode 1 F16+widen %s: %s\n", s.name, err.c_str());
            return false;
        }
        dY_m2.zero();
        if (!vulcan_vit_fp8_gemm_explicit(0, dW.ptr, dA.ptr, kVulcanVitF16, s.M, s.N, s.K, dY_m2.ptr,
                                          /*mode=*/2, /*fast_accum=*/false, err, st, /*out_f16=*/false)) {
            std::fprintf(stderr, "FAIL Suite 3 Mode 2 %s: %s\n", s.name, err.c_str());
            return false;
        }
        CK(cudaStreamSynchronize(st));
        if (!dY_m1.check_canaries(s.name) || !dY_m1_f16.check_canaries(s.name) || !dY_m2.check_canaries(s.name)) {
            return false;
        }

        std::vector<float> hRef, hM1, hM1f16, hM2;
        dY_ref.download(hRef); dY_m1.download(hM1); dY_m1_f16.download(hM1f16); dY_m2.download(hM2);

        auto rel_l2 = [&](const std::vector<float>& got, bool non_outlier_only) -> double {
            double s2 = 0.0, e2 = 0.0;
            for (int m = 0; m < s.M; ++m) {
                if (non_outlier_only && (m % 29 == 0)) continue;
                for (int n = 0; n < s.N; ++n) {
                    const size_t i = static_cast<size_t>(m) * s.N + n;
                    if (!std::isfinite(got[i])) return 1e9;
                    s2 += static_cast<double>(hRef[i]) * hRef[i];
                    const double d = static_cast<double>(got[i]) - hRef[i];
                    e2 += d * d;
                }
            }
            return 100.0 * std::sqrt(e2 / std::max(s2, 1e-30));
        };

        const double err_m1    = rel_l2(hM1, s.outlier_rows);
        const double err_m1f16 = rel_l2(hM1f16, s.outlier_rows);
        const double err_m2    = rel_l2(hM2, s.outlier_rows);

        // Benchmark BOTH E2E (quant+GEMM[+widen]) AND pure GEMM-only TFLOPS.
        auto bench_tflops = [&](auto fn) -> double {
            const char* qsan_env = std::getenv("VULCAN_TEST_QUICK_SAN");
    const bool qsan = (qsan_env != nullptr && std::atoi(qsan_env) != 0);
            const int n_w = qsan ? 0 : 3;
            const int kReps = qsan ? 1 : 12;
            for (int w = 0; w < n_w; ++w) fn();
            CK(cudaStreamSynchronize(st));
            CK(cudaEventRecord(ev0, st));
            for (int r = 0; r < kReps; ++r) fn();
            CK(cudaEventRecord(ev1, st));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            const double flops = 2.0 * static_cast<double>(s.M) * s.N * s.K * kReps;
            return flops / (static_cast<double>(ms) * 1e9);
        };

        const double tf_hmma = bench_tflops([&] {
            (void) cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, s.N, s.M, s.K, &alpha,
                                dW.ptr, CUDA_R_16F, s.K, dA.ptr, CUDA_R_16F, s.K, &beta,
                                dY_ref.ptr, CUDA_R_32F, s.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        });
        const double tf_lt_f32_e2e = bench_tflops([&] {
            std::string e;
            (void) vulcan_vit_fp8_gemm_explicit(0, dW.ptr, dA.ptr, kVulcanVitF16, s.M, s.N, s.K, dY_m1.ptr, 1, true, e, st, false);
        });
        const double tf_lt_f32_gemm = bench_tflops([&] {
            std::string e;
            (void) vulcan_vit_fp8_gemm_only_prequant(0, dW.ptr, s.M, s.N, s.K, dY_m1.ptr, 1, true, false, e, st);
        });
        const double tf_lt_fa0_gemm = bench_tflops([&] {
            std::string e;
            (void) vulcan_vit_fp8_gemm_only_prequant(0, dW.ptr, s.M, s.N, s.K, dY_m1.ptr, 1, false, false, e, st);
        });
        const double tf_lt_f16_e2e = bench_tflops([&] {
            std::string e;
            (void) vulcan_vit_fp8_gemm_explicit(0, dW.ptr, dA.ptr, kVulcanVitF16, s.M, s.N, s.K, dY_m1_f16.ptr, 1, true, e, st, true);
        });
        const double tf_lt_f16_gemm = bench_tflops([&] {
            std::string e;
            (void) vulcan_vit_fp8_gemm_only_prequant(0, dW.ptr, s.M, s.N, s.K, dY_m1_f16.ptr, 1, true, true, e, st);
        });
        const double tf_qmma2_e2e = bench_tflops([&] {
            std::string e;
            (void) vulcan_vit_fp8_gemm_explicit(0, dW.ptr, dA.ptr, kVulcanVitF16, s.M, s.N, s.K, dY_m2.ptr, 2, false, e, st, false);
        });
        const double tf_qmma2_gemm = bench_tflops([&] {
            std::string e;
            (void) vulcan_vit_fp8_gemm_only_prequant(0, dW.ptr, s.M, s.N, s.K, dY_m2.ptr, 2, false, false, e, st);
        });

        std::printf("  %-20s [%4dx%4dx%4d]: relL2 F32=%.2f%% F16=%.2f%% M2=%.2f%% | "
                    "HMMA=%.1f | LtF32=%.1f/%.1f (FA0=%.1f) | LtF16=%.1f/%.1f | QMMA2=%.1f/%.1f TF/s (E2E/GEMM)\n",
                    s.name, s.M, s.N, s.K, err_m1, err_m1f16, err_m2, tf_hmma,
                    tf_lt_f32_e2e, tf_lt_f32_gemm, tf_lt_fa0_gemm,
                    tf_lt_f16_e2e, tf_lt_f16_gemm, tf_qmma2_e2e, tf_qmma2_gemm);
        if (err_m2 > 4.0) {
            std::fprintf(stderr, "FAIL Suite 3: Mode 2 relL2 %.2f%% > 4.0%%\n", err_m2);
            return false;
        }
        if (!s.outlier_rows && (err_m1 > 5.0 || err_m1f16 > 5.0)) {
            std::fprintf(stderr, "FAIL Suite 3: Mode 1 non-outlier relL2 F32=%.2f%% F16=%.2f%% > 5.0%%\n",
                         err_m1, err_m1f16);
            return false;
        }
        if (!std::isfinite(err_m1) || !std::isfinite(err_m1f16) || err_m1 > 1e6 || err_m1f16 > 1e6) {
            std::fprintf(stderr, "FAIL Suite 3: Mode 1 non-finite output F32=%.2f%% F16=%.2f%%\n",
                         err_m1, err_m1f16);
            return false;
        }
        if (s.outlier_rows && !(err_m2 < err_m1)) {
            std::fprintf(stderr, "FAIL Suite 3: Mode 2 per-row must beat Mode 1 per-tensor on 25x outlier rows!\n");
            return false;
        }
    }

    const auto st_fp8 = vulcan_vit_fp8_stats(0);
    std::printf("  ViT FP8 stats: lt_calls=%llu qmma_per_row_calls=%llu fallbacks=%llu weights=%llu\n",
                static_cast<unsigned long long>(st_fp8.lt_calls),
                static_cast<unsigned long long>(st_fp8.qmma_per_row_calls),
                static_cast<unsigned long long>(st_fp8.fallbacks),
                static_cast<unsigned long long>(st_fp8.weight_count));
    if (st_fp8.lt_calls == 0 || st_fp8.qmma_per_row_calls == 0 || st_fp8.fallbacks != 0) return false;

    CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
    (void) cublasDestroy(blas);
    vulcan_vit_fp8_release_device(0);
    return true;
}

}  // namespace

int main() {
    CK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Vulcan Sparsity / INT4 s4 / FP8 QMMA Real-Silicon Test (%s, sm_%d%d) ===\n",
                prop.name, prop.major, prop.minor);

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    // Allocate 160 MiB Cold-L2 scrub buffer (> 2x AD102 72 MiB L2)
    constexpr size_t kScrubU4 = (size_t(160) << 20) / sizeof(uint4);
    uint4* d_scrub = nullptr;
    CK(cudaMalloc(&d_scrub, kScrubU4 * sizeof(uint4)));

    bool ok = true;
    ok = ok && run_test0_silicon_identity(st);
    ok = ok && run_suite1_mtp24(st, d_scrub, kScrubU4);
    ok = ok && run_suite2_qsa_s4(st, d_scrub, kScrubU4);
    ok = ok && run_suite3_vit_fp8(st);

    CK(cudaFree(d_scrub));
    CK(cudaStreamDestroy(st));
    if (!ok) {
        std::fprintf(stderr, "VULCAN SPARSITY GPU TEST SUITE FAILED!\n");
        return 1;
    }
    std::printf("\nALL VULCAN SPARSITY REAL-SILICON GPU SUITES PASS!\n");
    return 0;
}
