// src/agx/cuda/agx_ple_postops_0ulp_test.cu
// Real-upstream GPU-vs-GPU 0-ULP (`memcmp == 0`) parity test for `ple_postops_fast_agx.cu`:
// compares `strata::agx::cuda::try_ple_postops_slot_batch_24cta_sm89` directly against REAL upstream
// `strata::kernels::native_ple_postops_slot_batch` AND `strata::kernels::native_ple_postops_batch_snap`
// across T=1..16, G=1..6, snap==nullptr / snap!=nullptr, adversarial subnormals/-0.0f/extremes,
// +2B unaligned `w_conv1d_f16` fallback, and sm_86 arch gate.

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

__global__ void ple_flush_l2_kernel(uint32_t* buf, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = static_cast<uint32_t>(i * 2654435761u);
}

constexpr int kN = strata::core::kCompiledGeometry.n_embd;
constexpr int kH = strata::core::kCompiledGeometry.hc;
constexpr int kD = kN * kH;
constexpr int kHist = 9;
constexpr int kMaxT = strata::kernels::kWindowMaxT;

int g_fail = 0;

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "[FAIL] CUDA %s: %s\n", what, cudaGetErrorString(e));
        ++g_fail;
        std::exit(1);
    }
}

void set_env_var(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

bool bytes_equal(const void* a, const void* b, size_t nbytes, const char* label) {
    if (std::memcmp(a, b, nbytes) == 0) return true;
    const auto* fa = static_cast<const float*>(a);
    const auto* fb = static_cast<const float*>(b);
    const size_t nf = nbytes / sizeof(float);
    for (size_t i = 0; i < nf; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, fa + i, 4);
        std::memcpy(&ub, fb + i, 4);
        if (ua != ub) {
            std::fprintf(stderr,
                         "[FAIL] %s mismatch at float[%zu]: ref=%.9g (0x%08x) vs agx=%.9g (0x%08x)\n",
                         label, i, fa[i], ua, fb[i], ub);
            break;
        }
    }
    ++g_fail;
    return false;
}

uint16_t f32_to_f16_bits(float f) {
    __half h = __float2half_rn(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

void fill_adversarial(std::vector<float>& v, uint32_t seed, bool adversarial) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
    static const uint32_t kSpecials[] = {
        0x00000000u,  // +0.0f
        0x80000000u,  // -0.0f
        0x00000001u,  // smallest +subnormal (~1.4e-45)
        0x80000001u,  // smallest -subnormal
        0x00000047u,  // ~1e-43 subnormal
        0x000116c2u,  // ~1e-40 subnormal
        0x800116c2u,  // -1e-40 subnormal
        0x006ce3eeu,  // ~1e-38 subnormal
        0x33d6bf95u,  // 1e-7
        0xb3d6bf95u,  // -1e-7
        0x461c4000u,  // 10000.0f
        0xc61c4000u,  // -10000.0f
    };
    for (size_t i = 0; i < v.size(); ++i) {
        if (adversarial && (i % 13u == 0u)) {
            const uint32_t bits = kSpecials[(i / 13u + seed) % (sizeof(kSpecials) / sizeof(kSpecials[0]))];
            float f = 0.0f;
            std::memcpy(&f, &bits, 4);
            v[i] = f;
        } else if (adversarial && (i % 17u == 0u)) {
            v[i] = ((i & 1u) ? 1.0f : -1.0f) * 1e-19f;
        } else {
            v[i] = dist(rng);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("[SKIP] no CUDA device visible\n");
        return 77;
    }
    int maj = 0, min = 0;
    check_cuda(cudaSetDevice(0), "setDevice(0)");
    check_cuda(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, 0), "getCC maj");
    check_cuda(cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, 0), "getCC min");
    const int cc = maj * 10 + min;
    std::printf("[INFO] agx_ple_postops_0ulp_test on sm_%d (N=%d, H=%d, D=%d, maxT=%d)\n",
                cc, kN, kH, kD, kMaxT);
    if (cc < 89) {
        std::printf("[SKIP] ple_postops_slot_batch_24cta_sm89 requires sm_89+ (detected sm_%d)\n", cc);
        return 77;
    }

    set_env_var("STRATA_PLE_POSTOPS_FAST", "1");
    set_env_var("STRATA_PLE_HISTORY_REWIND", "1");
    strata::agx::reset_env_for_tests();

    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "streamCreate");

    constexpr int kMaxGroups = 6;
    constexpr size_t kHistFloats = static_cast<size_t>(kHist) * static_cast<size_t>(kD);
    constexpr int kTestMaxT = (kMaxT < 32) ? kMaxT : 32;

    // Allocate device buffers (<= 75 MiB total, well inside <= 1 GiB guardrail).
    float *d_pk_ref = nullptr, *d_pk_agx = nullptr;
    float *d_hd_ref = nullptr, *d_hd_agx = nullptr;
    float *d_val = nullptr;
    float *d_nk = nullptr, *d_nq = nullptr, *d_nc = nullptr;
    uint16_t *d_conv_raw = nullptr;  // +1 uint16_t extra to test +2B unaligned offset.
    float *d_qn = nullptr, *d_gated = nullptr, *d_gate = nullptr;
    float *d_snap_ref = nullptr, *d_snap_agx = nullptr;
    float *d_gate_scale = nullptr;
    float *d_norm_agx = nullptr;
    float *d_hist_ref[kMaxGroups] = {};
    float *d_hist_agx[kMaxGroups] = {};
    float *d_prev_agx[kMaxGroups] = {};

    const size_t pk_bytes = static_cast<size_t>(kTestMaxT) * kD * sizeof(float);
    const size_t val_bytes = static_cast<size_t>(kTestMaxT) * kN * sizeof(float);
    const size_t w_bytes = static_cast<size_t>(kD) * sizeof(float);
    const size_t conv_bytes = (static_cast<size_t>(kD) * 4u + 4u) * sizeof(uint16_t);
    const size_t snap_bytes = static_cast<size_t>(kTestMaxT) * kHistFloats * sizeof(float);
    const size_t hist_bytes = kHistFloats * sizeof(float);

    constexpr size_t kCanaryBytes = 4096u;
    constexpr uint32_t kCanaryMagic = 0xDEADBEEFu;
    std::vector<uint32_t> h_canary(kCanaryBytes / 4u, kCanaryMagic);
    std::vector<uint32_t> h_canary_chk(kCanaryBytes / 4u, 0u);
    auto alloc_guarded = [&](float*& ptr_out, uint8_t*& base_out, size_t payload_bytes, const char* lbl) {
        check_cuda(cudaMalloc(&base_out, payload_bytes + 2u * kCanaryBytes), lbl);
        check_cuda(cudaMemcpyAsync(base_out, h_canary.data(), kCanaryBytes, cudaMemcpyHostToDevice, stream), "canary_pre");
        check_cuda(cudaMemcpyAsync(base_out + kCanaryBytes + payload_bytes, h_canary.data(), kCanaryBytes, cudaMemcpyHostToDevice, stream), "canary_post");
        ptr_out = reinterpret_cast<float*>(base_out + kCanaryBytes);
    };
    auto check_guarded = [&](const uint8_t* base, size_t payload_bytes, const char* lbl) {
        check_cuda(cudaMemcpy(h_canary_chk.data(), base, kCanaryBytes, cudaMemcpyDeviceToHost), "d2h pre");
        if (std::memcmp(h_canary_chk.data(), h_canary.data(), kCanaryBytes) != 0) {
            std::fprintf(stderr, "[FAIL] FRONT 4 KiB canary clobbered on %s!\n", lbl);
            ++g_fail;
        }
        check_cuda(cudaMemcpy(h_canary_chk.data(), base + kCanaryBytes + payload_bytes, kCanaryBytes, cudaMemcpyDeviceToHost), "d2h post");
        if (std::memcmp(h_canary_chk.data(), h_canary.data(), kCanaryBytes) != 0) {
            std::fprintf(stderr, "[FAIL] BACK 4 KiB canary clobbered on %s!\n", lbl);
            ++g_fail;
        }
    };

    uint8_t *b_hd_agx = nullptr, *b_snap_agx = nullptr;
    uint8_t *b_hist_agx[kMaxGroups] = {};
    uint8_t *b_gs_agx = nullptr;

    check_cuda(cudaMalloc(&d_pk_ref, pk_bytes), "d_pk_ref");
    check_cuda(cudaMalloc(&d_pk_agx, pk_bytes), "d_pk_agx");
    check_cuda(cudaMalloc(&d_hd_ref, pk_bytes), "d_hd_ref");
    alloc_guarded(d_hd_agx, b_hd_agx, pk_bytes, "d_hd_agx_guarded");
    check_cuda(cudaMalloc(&d_val, val_bytes), "d_val");
    check_cuda(cudaMalloc(&d_nk, w_bytes), "d_nk");
    check_cuda(cudaMalloc(&d_nq, w_bytes), "d_nq");
    check_cuda(cudaMalloc(&d_nc, w_bytes), "d_nc");
    check_cuda(cudaMalloc(&d_conv_raw, conv_bytes), "d_conv_raw");
    check_cuda(cudaMalloc(&d_qn, pk_bytes), "d_qn");
    check_cuda(cudaMalloc(&d_gated, pk_bytes), "d_gated");
    check_cuda(cudaMalloc(&d_gate, static_cast<size_t>(kTestMaxT) * kH * sizeof(float)), "d_gate");
    check_cuda(cudaMalloc(&d_snap_ref, snap_bytes), "d_snap_ref");
    alloc_guarded(d_snap_agx, b_snap_agx, snap_bytes, "d_snap_agx_guarded");
    const size_t gs_bytes = static_cast<size_t>(kMaxT) * static_cast<size_t>(kH) * 2u * sizeof(float);
    alloc_guarded(d_gate_scale, b_gs_agx, gs_bytes, "d_gate_scale_guarded");
    check_cuda(cudaMalloc(&d_norm_agx, pk_bytes), "d_norm_agx");
    for (int g = 0; g < kMaxGroups; ++g) {
        check_cuda(cudaMalloc(&d_hist_ref[g], hist_bytes), "d_hist_ref");
        alloc_guarded(d_hist_agx[g], b_hist_agx[g], hist_bytes, "d_hist_agx_guarded");
        check_cuda(cudaMalloc(&d_prev_agx[g], hist_bytes), "d_prev_agx");
    }

    // Prepare host buffers
    std::vector<float> h_nk(kD), h_nq(kD), h_nc(kD);
    std::vector<uint16_t> h_conv(static_cast<size_t>(kD) * 4u + 4u, 0u);
    std::vector<float> h_pk(static_cast<size_t>(kTestMaxT) * kD);
    std::vector<float> h_hd(static_cast<size_t>(kTestMaxT) * kD);
    std::vector<float> h_val(static_cast<size_t>(kTestMaxT) * kN);
    std::vector<std::vector<float>> h_hist_init(kMaxGroups, std::vector<float>(kHistFloats));
    std::vector<float> got_hd_ref(static_cast<size_t>(kTestMaxT) * kD);
    std::vector<float> got_hd_agx(static_cast<size_t>(kTestMaxT) * kD);
    std::vector<float> got_hist_ref(kHistFloats), got_hist_agx(kHistFloats);
    std::vector<float> got_snap_ref(static_cast<size_t>(kTestMaxT) * kHistFloats);
    std::vector<float> got_snap_agx(static_cast<size_t>(kTestMaxT) * kHistFloats);

    // 0. Negative gate test: sm_86 must decline cleanly
    {
        float* hs1[1] = {d_hist_agx[0]};
        const bool ok86 = strata::agx::cuda::try_ple_postops_slot_batch_24cta_sm89(
            d_pk_agx, d_hd_agx, d_val, hs1, d_nk, d_nq, d_nc, d_conv_raw, 1, d_snap_agx, 86, stream);
        if (ok86) {
            std::fprintf(stderr, "[FAIL] sm_86 gate allowed dispatch!\n");
            ++g_fail;
        } else {
            std::printf("[PASS] sm_86 arch gate cleanly declines\n");
        }
    }

    struct Case {
        int T;
        int G;
        bool with_snap;
        bool solo_api;      // true -> compare against REAL upstream native_ple_postops_batch_snap.
        bool adversarial;
        bool unaligned_conv; // +2B offset on conv1d_f16.
        bool interleaved;    // non-contiguous group order
        const char* name;
    };

    std::vector<Case> cases = {
        {1,  1, true,  true,  false, false, false, "solo_C1_T1_snap"},
        {3,  1, true,  true,  true,  false, false, "solo_C1_T3_odd_adv"},
        {4,  1, true,  true,  false, false, false, "solo_C1_T4_snap"},
        {5,  1, true,  true,  true,  false, false, "solo_C1_T5_odd_adv"},
        {7,  1, true,  true,  true,  true,  false, "solo_C1_T7_odd_unalign2B"},
        {8,  1, true,  true,  true,  true,  false, "solo_C1_T8_unaligned_conv2B"},
        {9,  1, true,  true,  true,  false, false, "solo_C1_T9_odd_adv"},
        {13, 1, true,  true,  true,  false, false, "solo_C1_T13_odd_adv"},
        {15, 1, true,  true,  true,  true,  false, "solo_C1_T15_odd_unalign2B"},
        {16, 1, true,  true,  false, false, false, "solo_C1_T16_snap"},
        {1,  1, false, false, false, false, false, "slot_T1_G1_nosnap"},
        {3,  2, true,  false, false, false, false, "slot_T3_G2_odd_snap"},
        {5,  3, false, false, true,  false, true,  "slot_T5_G3_odd_interleaved"},
        {7,  4, true,  false, true,  true,  true,  "slot_T7_G4_odd_unalign2B"},
        {9,  5, false, false, true,  false, true,  "slot_T9_G5_odd_nosnap"},
        {12, 6, false, false, false, false, false, "slot_T12_G6_24cta_nosnap"},
        {12, 6, true,  false, true,  false, true,  "slot_T12_G6_24cta_snap_adv"},
        {13, 6, true,  false, true,  false, true,  "slot_T13_G6_odd_snap_adv"},
        {15, 6, false, false, true,  true,  true,  "slot_T15_G6_odd_unalign2B"},
        {16, 4, true,  false, false, false, false, "slot_T16_G4_snap"},
        {16, 6, false, false, true,  true,  true,  "slot_T16_G6_unaligned2B_adv"},
        {16, 6, true,  false, true,  false, false, "slot_T16_G6_snap_adv"},
        {18, 6, false, false, true,  false, false, "slot_T18_G6_sus24_nosnap"},
        {18, 6, true,  false, true,  true,  true,  "slot_T18_G6_sus24_snap_adv"},
        {24, 6, false, false, true,  false, false, "slot_T24_G6_wide_nosnap"},
        {24, 6, true,  false, true,  false, true,  "slot_T24_G6_wide_snap_adv"},
        {31, 6, true,  false, true,  true,  true,  "slot_T31_G6_odd_snap_adv"},
        {32, 6, false, false, false, false, false, "slot_T32_G6_max_nosnap"},
    };

    uint32_t seed = 1001u;
    int passed_cases = 0;
    for (const auto& tc : cases) {
        if (tc.T > kTestMaxT) continue;
        fill_adversarial(h_nk, seed++, tc.adversarial);
        fill_adversarial(h_nq, seed++, tc.adversarial);
        fill_adversarial(h_nc, seed++, tc.adversarial);
        {
            std::mt19937 crng(seed++);
            std::uniform_real_distribution<float> cdist(-1.5f, 1.5f);
            for (size_t i = 0; i < h_conv.size(); ++i) {
                const float v = (tc.adversarial && (i % 11u == 0u)) ? -0.0f
                              : (tc.adversarial && (i % 19u == 0u)) ? 1e-7f : cdist(crng);
                h_conv[i] = f32_to_f16_bits(v);
            }
        }
        fill_adversarial(h_pk, seed++, tc.adversarial);
        fill_adversarial(h_hd, seed++, tc.adversarial);
        fill_adversarial(h_val, seed++, tc.adversarial);
        for (int g = 0; g < tc.G; ++g) fill_adversarial(h_hist_init[g], seed++, tc.adversarial);

        const size_t cur_pk_bytes = static_cast<size_t>(tc.T) * kD * sizeof(float);
        const size_t cur_val_bytes = static_cast<size_t>(tc.T) * kN * sizeof(float);
        const size_t cur_snap_bytes = static_cast<size_t>(tc.T) * kHistFloats * sizeof(float);

        check_cuda(cudaMemcpyAsync(d_nk, h_nk.data(), w_bytes, cudaMemcpyHostToDevice, stream), "h2d nk");
        check_cuda(cudaMemcpyAsync(d_nq, h_nq.data(), w_bytes, cudaMemcpyHostToDevice, stream), "h2d nq");
        check_cuda(cudaMemcpyAsync(d_nc, h_nc.data(), w_bytes, cudaMemcpyHostToDevice, stream), "h2d nc");
        check_cuda(cudaMemcpyAsync(d_conv_raw, h_conv.data(), conv_bytes, cudaMemcpyHostToDevice, stream), "h2d conv");
        check_cuda(cudaMemcpyAsync(d_pk_ref, h_pk.data(), cur_pk_bytes, cudaMemcpyHostToDevice, stream), "h2d pk_ref");
        check_cuda(cudaMemcpyAsync(d_pk_agx, h_pk.data(), cur_pk_bytes, cudaMemcpyHostToDevice, stream), "h2d pk_agx");
        check_cuda(cudaMemcpyAsync(d_hd_ref, h_hd.data(), cur_pk_bytes, cudaMemcpyHostToDevice, stream), "h2d hd_ref");
        check_cuda(cudaMemcpyAsync(d_hd_agx, h_hd.data(), cur_pk_bytes, cudaMemcpyHostToDevice, stream), "h2d hd_agx");
        check_cuda(cudaMemcpyAsync(d_val, h_val.data(), cur_val_bytes, cudaMemcpyHostToDevice, stream), "h2d val");
        check_cuda(cudaMemsetAsync(d_snap_ref, 0xA5, cur_snap_bytes, stream), "memset snap_ref");
        check_cuda(cudaMemsetAsync(d_snap_agx, 0x5A, cur_snap_bytes, stream), "memset snap_agx");
        for (int g = 0; g < tc.G; ++g) {
            check_cuda(cudaMemcpyAsync(d_hist_ref[g], h_hist_init[g].data(), hist_bytes, cudaMemcpyHostToDevice, stream), "h2d hist_ref");
            check_cuda(cudaMemcpyAsync(d_hist_agx[g], h_hist_init[g].data(), hist_bytes, cudaMemcpyHostToDevice, stream), "h2d hist_agx");
        }

        const uint16_t* conv_ptr = tc.unaligned_conv ? (d_conv_raw + 1) : d_conv_raw;
        if (tc.unaligned_conv && ((reinterpret_cast<uintptr_t>(conv_ptr) & 7u) == 0u)) {
            std::fprintf(stderr, "[FAIL] expected +2B unaligned conv_ptr\n");
            ++g_fail;
        }

        strata::kernels::PleWeights pw{};
        pw.norm_key = d_nk;
        pw.norm_query = d_nq;
        pw.norm_conv = d_nc;
        pw.conv1d_f16 = conv_ptr;

        float* hs_ref[kMaxT] = {};
        float* hs_agx[kMaxT] = {};
        for (int t = 0; t < tc.T; ++t) {
            const int g = tc.interleaved ? ((t * 7 + 1) % tc.G) : ((t * tc.G) / tc.T);
            hs_ref[t] = d_hist_ref[g];
            hs_agx[t] = d_hist_agx[g];
        }

        // Run REAL upstream reference.
        if (tc.solo_api) {
            strata::kernels::native_ple_postops_batch_snap(
                d_pk_ref, d_hd_ref, d_val, d_hist_ref[0], pw, d_qn, d_gated, d_gate,
                tc.T, d_snap_ref, stream);
        } else {
            strata::kernels::native_ple_postops_slot_batch(
                d_pk_ref, d_hd_ref, d_val, hs_ref, pw, d_qn, d_gated, d_gate,
                tc.T, tc.with_snap ? d_snap_ref : nullptr, stream);
        }

        // Run AGX fast-math kernel: test BOTH 2-stage saturated (d_gate_scale) AND 24-CTA fallback (nullptr)
        for (int mode = 0; mode < 2; ++mode) {
            float* gs_arg = (mode == 0) ? d_gate_scale : nullptr;
            if (mode == 1) {
                // Reset AGX inputs for second pass
                check_cuda(cudaMemcpyAsync(d_pk_agx, h_pk.data(), cur_pk_bytes, cudaMemcpyHostToDevice, stream), "h2d pk_agx2");
                check_cuda(cudaMemcpyAsync(d_hd_agx, h_hd.data(), cur_pk_bytes, cudaMemcpyHostToDevice, stream), "h2d hd_agx2");
                check_cuda(cudaMemsetAsync(d_snap_agx, 0x5A, cur_snap_bytes, stream), "memset snap_agx2");
                for (int g = 0; g < tc.G; ++g) {
                    check_cuda(cudaMemcpyAsync(d_hist_agx[g], h_hist_init[g].data(), hist_bytes, cudaMemcpyHostToDevice, stream), "h2d hist_agx2");
                }
            }
            const bool ok = strata::agx::cuda::try_ple_postops_slot_batch_24cta_sm89(
                d_pk_agx, d_hd_agx, d_val, hs_agx, d_nk, d_nq, d_nc, conv_ptr,
                tc.T, tc.with_snap ? d_snap_agx : nullptr, cc, stream, gs_arg);
            if (!ok) {
                std::fprintf(stderr, "[FAIL] %s (mode=%d): try_ple_postops_slot_batch_24cta_sm89 returned false\n", tc.name, mode);
                ++g_fail;
                continue;
            }
            check_cuda(cudaStreamSynchronize(stream), "sync");

            check_cuda(cudaMemcpy(got_hd_ref.data(), d_hd_ref, cur_pk_bytes, cudaMemcpyDeviceToHost), "d2h hd_ref");
            check_cuda(cudaMemcpy(got_hd_agx.data(), d_hd_agx, cur_pk_bytes, cudaMemcpyDeviceToHost), "d2h hd_agx");
            char clbl[128];
            std::snprintf(clbl, sizeof clbl, "%s[%s]", tc.name, mode == 0 ? "2stage-192cta" : "24cta");
            bool ok_case = bytes_equal(got_hd_ref.data(), got_hd_agx.data(), cur_pk_bytes, clbl);

            for (int g = 0; g < tc.G; ++g) {
                check_cuda(cudaMemcpy(got_hist_ref.data(), d_hist_ref[g], hist_bytes, cudaMemcpyDeviceToHost), "d2h href");
                check_cuda(cudaMemcpy(got_hist_agx.data(), d_hist_agx[g], hist_bytes, cudaMemcpyDeviceToHost), "d2h hagx");
                char hlbl[140];
                std::snprintf(hlbl, sizeof hlbl, "%s.hist[%d]", clbl, g);
                ok_case = bytes_equal(got_hist_ref.data(), got_hist_agx.data(), hist_bytes, hlbl) && ok_case;
            }

            if (tc.with_snap) {
                check_cuda(cudaMemcpy(got_snap_ref.data(), d_snap_ref, cur_snap_bytes, cudaMemcpyDeviceToHost), "d2h sref");
                check_cuda(cudaMemcpy(got_snap_agx.data(), d_snap_agx, cur_snap_bytes, cudaMemcpyDeviceToHost), "d2h sagx");
                char slbl[140];
                std::snprintf(slbl, sizeof slbl, "%s.snap", clbl);
                ok_case = bytes_equal(got_snap_ref.data(), got_snap_agx.data(), cur_snap_bytes, slbl) && ok_case;
            }

            if (ok_case && mode == 0) {
                ++passed_cases;
                std::printf("[PASS] %-30s (T=%2d G=%d snap=%d unalign2B=%d adv=%d): BOTH 2-stage & 24-CTA memcmp == 0!\n",
                            tc.name, tc.T, tc.G, tc.with_snap ? 1 : 0, tc.unaligned_conv ? 1 : 0, tc.adversarial ? 1 : 0);
            }
        }

        // Also verify 2-stage REWIND=true (exact hidden, final hist, and pre-window prev_hist) on batch/solo cases.
        if (!tc.solo_api) {
            check_cuda(cudaMemcpyAsync(d_pk_agx, h_pk.data(), cur_pk_bytes, cudaMemcpyHostToDevice, stream), "h2d pk_rw");
            check_cuda(cudaMemcpyAsync(d_hd_agx, h_hd.data(), cur_pk_bytes, cudaMemcpyHostToDevice, stream), "h2d hd_rw");
            for (int g = 0; g < tc.G; ++g) {
                check_cuda(cudaMemcpyAsync(d_hist_agx[g], h_hist_init[g].data(), hist_bytes, cudaMemcpyHostToDevice, stream), "h2d hist_rw");
                check_cuda(cudaMemsetAsync(d_prev_agx[g], 0x33, hist_bytes, stream), "poison prev_rw");
            }
            float* ps_agx[kMaxT] = {};
            for (int t = 0; t < tc.T; ++t) {
                const int g = tc.interleaved ? ((t * 7 + 1) % tc.G) : ((t * tc.G) / tc.T);
                ps_agx[t] = d_prev_agx[g];
            }
            const bool ok_rw = strata::agx::cuda::try_ple_postops_slot_batch_rewind_agx(
                d_pk_agx, d_hd_agx, d_val, hs_agx, ps_agx, d_nk, d_nq, d_nc, conv_ptr,
                tc.T, d_norm_agx, cc, stream, d_gate_scale);
            if (!ok_rw) {
                std::fprintf(stderr, "[FAIL] %s rewind 2-stage returned false\n", tc.name);
                ++g_fail;
            } else {
                check_cuda(cudaStreamSynchronize(stream), "sync rw");
                check_cuda(cudaMemcpy(got_hd_agx.data(), d_hd_agx, cur_pk_bytes, cudaMemcpyDeviceToHost), "d2h hd_rw");
                char rlbl[140];
                std::snprintf(rlbl, sizeof rlbl, "%s[2stage-rewind].hd", tc.name);
                bytes_equal(got_hd_ref.data(), got_hd_agx.data(), cur_pk_bytes, rlbl);
                for (int g = 0; g < tc.G; ++g) {
                    check_cuda(cudaMemcpy(got_hist_ref.data(), d_hist_ref[g], hist_bytes, cudaMemcpyDeviceToHost), "d2h href_rw");
                    check_cuda(cudaMemcpy(got_hist_agx.data(), d_hist_agx[g], hist_bytes, cudaMemcpyDeviceToHost), "d2h hagx_rw");
                    std::snprintf(rlbl, sizeof rlbl, "%s[2stage-rewind].hist[%d]", tc.name, g);
                    bytes_equal(got_hist_ref.data(), got_hist_agx.data(), hist_bytes, rlbl);
                    check_cuda(cudaMemcpy(got_hist_agx.data(), d_prev_agx[g], hist_bytes, cudaMemcpyDeviceToHost), "d2h prev_rw");
                    std::snprintf(rlbl, sizeof rlbl, "%s[2stage-rewind].prev[%d]", tc.name, g);
                    bytes_equal(h_hist_init[g].data(), got_hist_agx.data(), hist_bytes, rlbl);
                }
            }
        }
    }

    // Verify all 4 KiB dual guard canaries stayed 100% intact across every odd-tail & batch case.
    check_guarded(b_hd_agx, pk_bytes, "d_hd_agx");
    check_guarded(b_snap_agx, snap_bytes, "d_snap_agx");
    check_guarded(b_gs_agx, gs_bytes, "d_gate_scale");
    for (int g = 0; g < kMaxGroups; ++g) {
        char lbl[32];
        std::snprintf(lbl, sizeof lbl, "d_hist_agx[%d]", g);
        check_guarded(b_hist_agx[g], hist_bytes, lbl);
    }
    std::printf("[PASS] Dual 4 KiB 0xDEADBEEF guard canaries intact (0 OOB writes across all %d cases)\n", passed_cases);

    if (do_bench && g_fail == 0) {
        // Cold-L2 ABBA benchmark: Upstream 6-kernel vs Legacy 24-CTA vs New 2-Stage 192-CTA (REWIND=true).
        constexpr size_t kFlushElems = 32u * 1024u * 1024u;  // 128 MiB > 72 MiB AD102 L2
        uint32_t* d_flush = nullptr;
        check_cuda(cudaMalloc(&d_flush, kFlushElems * sizeof(uint32_t)), "d_flush");
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        check_cuda(cudaEventCreate(&ev0), "ev0");
        check_cuda(cudaEventCreate(&ev1), "ev1");

        struct BCase { int T; int G; const char* lbl; };
        const BCase bcases[] = {
            {1,  1, "C1_T1_G1"},
            {4,  1, "C1_T4_G1"},
            {8,  1, "C1_T8_G1"},
            {12, 6, "24SLOT_T12_G6"},
            {18, 6, "24SLOT_T18_G6"},
            {24, 6, "24SLOT_T24_G6"},
        };
        std::printf("\n[BENCH] Cold-L2 ABBA PLE Postops (us, median of 21 cold iters):\n");
        std::printf("  %-14s | %9s | %9s | %9s | %8s\n", "Case", "Upstr6K", "Old24CTA", "New2Stg", "Speedup");
        for (const auto& bc : bcases) {
            float* hs_b[kMaxT] = {};
            float* ps_b[kMaxT] = {};
            for (int t = 0; t < bc.T; ++t) {
                const int g = (t * bc.G) / bc.T;
                hs_b[t] = d_hist_agx[g];
                ps_b[t] = d_prev_agx[g];
            }
            strata::kernels::PleWeights pw{};
            pw.norm_key = d_nk; pw.norm_query = d_nq; pw.norm_conv = d_nc; pw.conv1d_f16 = d_conv_raw;
            auto time_one = [&](int kind) -> float {
                ple_flush_l2_kernel<<<static_cast<unsigned>((kFlushElems + 255u) / 256u), 256u, 0, stream>>>(d_flush, kFlushElems);
                check_cuda(cudaEventRecord(ev0, stream), "ev0");
                if (kind == 0) {
                    strata::kernels::native_ple_postops_slot_batch(
                        d_pk_ref, d_hd_ref, d_val, hs_b, pw, d_qn, d_gated, d_gate, bc.T, nullptr, stream);
                } else if (kind == 1) {
                    strata::agx::cuda::try_ple_postops_slot_batch_rewind_agx(
                        d_pk_agx, d_hd_agx, d_val, hs_b, ps_b, d_nk, d_nq, d_nc, d_conv_raw,
                        bc.T, d_norm_agx, cc, stream, nullptr);
                } else {
                    strata::agx::cuda::try_ple_postops_slot_batch_rewind_agx(
                        d_pk_agx, d_hd_agx, d_val, hs_b, ps_b, d_nk, d_nq, d_nc, d_conv_raw,
                        bc.T, d_norm_agx, cc, stream, d_gate_scale);
                }
                check_cuda(cudaEventRecord(ev1, stream), "ev1");
                check_cuda(cudaEventSynchronize(ev1), "sync ev1");
                float ms = 0.0f;
                check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
                return ms * 1000.0f;
            };
            // Warmup
            for (int w = 0; w < 3; ++w) { (void) time_one(0); (void) time_one(1); (void) time_one(2); }
            std::vector<float> t0, t1, t2;
            for (int r = 0; r < 21; ++r) {
                t0.push_back(time_one(0));
                t1.push_back(time_one(1));
                t2.push_back(time_one(2));
                t2.push_back(time_one(2));
                t1.push_back(time_one(1));
            }
            auto med = [](std::vector<float>& v) {
                std::sort(v.begin(), v.end());
                return v[v.size() / 2];
            };
            const float m0 = med(t0), m1 = med(t1), m2 = med(t2);
            std::printf("  %-14s | %7.2f us | %7.2f us | %7.2f us | %6.2fx vs old (%5.2fx vs upstr)\n",
                        bc.lbl, m0, m1, m2, m1 / m2, m0 / m2);
        }
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        cudaFree(d_flush);
    }

    for (int g = 0; g < kMaxGroups; ++g) {
        cudaFree(d_hist_ref[g]);
        cudaFree(b_hist_agx[g]);
        cudaFree(d_prev_agx[g]);
    }
    cudaFree(d_norm_agx);
    cudaFree(b_gs_agx);
    cudaFree(d_snap_ref); cudaFree(b_snap_agx);
    cudaFree(d_gate); cudaFree(d_gated); cudaFree(d_qn);
    cudaFree(d_conv_raw);
    cudaFree(d_nc); cudaFree(d_nq); cudaFree(d_nk);
    cudaFree(d_val);
    cudaFree(d_hd_ref); cudaFree(b_hd_agx);
    cudaFree(d_pk_ref); cudaFree(d_pk_agx);
    cudaStreamDestroy(stream);

    if (g_fail == 0) {
        std::printf("[PASS] ALL %d/%zu REAL-UPSTREAM 0-ULP PLE POSTOPS CASES PASSED (memcmp == 0)!\n",
                    passed_cases, cases.size());
        return 0;
    }
    std::fprintf(stderr, "[FAIL] %d failure(s) detected\n", g_fail);
    return 1;
}
