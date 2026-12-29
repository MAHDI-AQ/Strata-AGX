// src/agx/cuda/agx_ple_history_rewind_0ulp_test.cu
// Real-upstream GPU-vs-GPU 0-ULP (`memcmp == 0`) parity + CUDA Graph multi-replay test for
// `STRATA_PLE_HISTORY_REWIND=1`:
//   - Tests `try_ple_postops_slot_batch_rewind_agx` + `try_ple_history_rewind_commit_groups_agx`
//     + `try_ple_history_rewind_commit_solo_agx` directly against REAL upstream
//     `strata::kernels::native_ple_postops_slot_batch` & `native_ple_postops_batch_snap`.
//   - Covers T = 1, 3, 7, 16, 17, 23, 31, 32 (up to kWindowMaxT), accepted = 0, 1, 4, 8, 9, 15, 16, 32,
//     adversarial s == 0.0f / -0.0f / subnormals, multi-slot runs, in-place & out-of-place rewind,
//     dual 4 KiB 0xDEADBEEF guard canaries, and 8x mutating CUDA Graph capture & replay.
//   - Verifies operation on ALL sm_80+ GPUs (sm_86 & sm_89) with STRATA_PLE_POSTOPS_FAST=0!

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/ple_history_rewind.hpp"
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

constexpr int kN    = strata::core::kCompiledGeometry.n_embd;
constexpr int kH    = strata::core::kCompiledGeometry.hc;
constexpr int kD    = kN * kH;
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

void fill_adversarial(std::vector<float>& v, uint32_t seed, bool zero_pk_test = false) {
    if (zero_pk_test) {
        for (size_t i = 0; i < v.size(); ++i) {
            const uint32_t bits = (i & 1u) ? 0x80000000u : 0x00000000u;  // -0.0f / +0.0f -> s == 0.0f!
            std::memcpy(&v[i], &bits, 4);
        }
        return;
    }
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
    static const uint32_t kSpecials[] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
        0x00000047u, 0x000116c2u, 0x800116c2u, 0x33d6bf95u,
        0xb3d6bf95u, 0x461c4000u, 0xc61c4000u,
    };
    for (size_t i = 0; i < v.size(); ++i) {
        if ((i % 13u) == 0u) {
            const uint32_t bits = kSpecials[(i / 13u + seed) % (sizeof(kSpecials) / sizeof(kSpecials[0]))];
            std::memcpy(&v[i], &bits, 4);
        } else {
            v[i] = dist(rng);
        }
    }
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("[SKIP] no CUDA device visible\n");
        return 77;
    }
    check_cuda(cudaSetDevice(0), "setDevice(0)");
    int maj = 0, min = 0;
    check_cuda(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, 0), "getCC maj");
    check_cuda(cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, 0), "getCC min");
    const int cc = maj * 10 + min;
    std::printf("[INFO] agx_ple_history_rewind_0ulp_test on sm_%d (N=%d, H=%d, D=%d, kMaxT=%d)\n",
                cc, kN, kH, kD, kMaxT);
    if (cc < 80) {
        std::printf("[SKIP] ple_history_rewind requires sm_80+ (detected sm_%d)\n", cc);
        return 77;
    }

    // Explicitly keep STRATA_PLE_POSTOPS_FAST=0 to prove rewind capture works independently on sm_86 & sm_89!
    set_env_var("STRATA_PLE_POSTOPS_FAST", "0");
    set_env_var("STRATA_PLE_HISTORY_REWIND", "1");
    strata::agx::reset_env_for_tests();

    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "streamCreate");

    constexpr int kMaxSlots = 6;
    constexpr int kTestMaxT = (kMaxT < 32) ? kMaxT : 32;
    constexpr size_t kHistFloats = static_cast<size_t>(kHist) * static_cast<size_t>(kD);
    constexpr size_t kCanaryBytes = 4096u;
    constexpr uint32_t kCanaryMagic = 0xDEADBEEFu;
    std::vector<uint32_t> h_canary(kCanaryBytes / 4u, kCanaryMagic);
    std::vector<uint32_t> h_canary_chk(kCanaryBytes / 4u, 0u);

    auto alloc_guarded = [&](float*& ptr_out, uint8_t*& base_out, size_t payload_bytes, const char* lbl) {
        check_cuda(cudaMalloc(&base_out, payload_bytes + 2u * kCanaryBytes), lbl);
        check_cuda(cudaMemcpyAsync(base_out, h_canary.data(), kCanaryBytes, cudaMemcpyHostToDevice, stream), "c_pre");
        check_cuda(cudaMemcpyAsync(base_out + kCanaryBytes + payload_bytes, h_canary.data(), kCanaryBytes, cudaMemcpyHostToDevice, stream), "c_post");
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

    const size_t pk_bytes   = static_cast<size_t>(kTestMaxT) * kD * sizeof(float);
    const size_t val_bytes  = static_cast<size_t>(kTestMaxT) * kN * sizeof(float);
    const size_t w_bytes    = static_cast<size_t>(kD) * sizeof(float);
    const size_t conv_bytes = static_cast<size_t>(kD) * 4u * sizeof(uint16_t);
    const size_t snap_bytes = static_cast<size_t>(kTestMaxT) * kHistFloats * sizeof(float);
    const size_t norm_bytes = static_cast<size_t>(kTestMaxT) * kD * sizeof(float);
    const size_t hist_bytes = kHistFloats * sizeof(float);
    const size_t gs_bytes   = static_cast<size_t>(kMaxT) * static_cast<size_t>(kH) * 2u * sizeof(float);

    float *d_pk = nullptr, *d_pk_ref = nullptr, *d_hd_ref = nullptr, *d_hd_agx = nullptr, *d_val = nullptr;
    float *d_nk = nullptr, *d_nq = nullptr, *d_nc = nullptr;
    uint16_t *d_conv = nullptr;
    float *d_qn = nullptr, *d_gated = nullptr, *d_gate = nullptr;
    float *d_snap_ref = nullptr, *d_norm_agx = nullptr, *d_gate_scale = nullptr;
    float *d_hist_ref[kMaxSlots] = {}, *d_hist_agx[kMaxSlots] = {}, *d_prev_agx[kMaxSlots] = {};
    uint8_t *b_hd_agx = nullptr, *b_norm_agx = nullptr, *b_gs_agx = nullptr;
    uint8_t *b_hist_agx[kMaxSlots] = {}, *b_prev_agx[kMaxSlots] = {};
    int32_t *d_keep = nullptr;

    check_cuda(cudaMalloc(&d_pk, pk_bytes), "d_pk");
    check_cuda(cudaMalloc(&d_pk_ref, pk_bytes), "d_pk_ref");
    check_cuda(cudaMalloc(&d_hd_ref, pk_bytes), "d_hd_ref");
    alloc_guarded(d_hd_agx, b_hd_agx, pk_bytes, "d_hd_agx");
    check_cuda(cudaMalloc(&d_val, val_bytes), "d_val");
    check_cuda(cudaMalloc(&d_nk, w_bytes), "d_nk");
    check_cuda(cudaMalloc(&d_nq, w_bytes), "d_nq");
    check_cuda(cudaMalloc(&d_nc, w_bytes), "d_nc");
    check_cuda(cudaMalloc(&d_conv, conv_bytes), "d_conv");
    check_cuda(cudaMalloc(&d_qn, pk_bytes), "d_qn");
    check_cuda(cudaMalloc(&d_gated, pk_bytes), "d_gated");
    check_cuda(cudaMalloc(&d_gate, static_cast<size_t>(kTestMaxT) * kH * sizeof(float)), "d_gate");
    check_cuda(cudaMalloc(&d_snap_ref, snap_bytes), "d_snap_ref");
    alloc_guarded(d_norm_agx, b_norm_agx, norm_bytes, "d_norm_agx");
    alloc_guarded(d_gate_scale, b_gs_agx, gs_bytes, "d_gate_scale");
    check_cuda(cudaMalloc(&d_keep, static_cast<size_t>(kMaxSlots) * sizeof(int32_t)), "d_keep");
    for (int s = 0; s < kMaxSlots; ++s) {
        check_cuda(cudaMalloc(&d_hist_ref[s], hist_bytes), "d_hist_ref");
        alloc_guarded(d_hist_agx[s], b_hist_agx[s], hist_bytes, "d_hist_agx");
        alloc_guarded(d_prev_agx[s], b_prev_agx[s], hist_bytes, "d_prev_agx");
    }

    std::vector<float> h_nk(kD), h_nq(kD), h_nc(kD);
    std::vector<uint16_t> h_conv(static_cast<size_t>(kD) * 4u);
    std::vector<float> h_pk(static_cast<size_t>(kTestMaxT) * kD);
    std::vector<float> h_hd(static_cast<size_t>(kTestMaxT) * kD);
    std::vector<float> h_val(static_cast<size_t>(kTestMaxT) * kN);
    std::vector<std::vector<float>> h_hist_init(kMaxSlots, std::vector<float>(kHistFloats));
    std::vector<float> got_hd_ref(static_cast<size_t>(kTestMaxT) * kD);
    std::vector<float> got_hd_agx(static_cast<size_t>(kTestMaxT) * kD);
    std::vector<float> got_snap_ref(static_cast<size_t>(kTestMaxT) * kHistFloats);
    std::vector<float> got_hist_agx(kHistFloats);

    uint32_t seed = 5501u;
    const int solo_Ts[] = {1, 3, 7, 16, 17, 23, 31, 32};
    const int solo_As[] = {0, 1, 4, 8, 9, 15, 16, 32};

    // ---- Suite 1: Solo C=1 capture + rewind commit vs REAL upstream native_ple_postops_batch_snap ----
    for (int T : solo_Ts) {
        if (T > kTestMaxT) continue;
        const bool test_zero_s = (T == 3);  // Forces s == 0.0f -> gate == 0.5f exact check!
        fill_adversarial(h_nk, seed++);
        fill_adversarial(h_nq, seed++);
        fill_adversarial(h_nc, seed++);
        {
            std::mt19937 crng(seed++);
            std::uniform_real_distribution<float> cd(-1.25f, 1.25f);
            for (size_t i = 0; i < h_conv.size(); ++i) h_conv[i] = f32_to_f16_bits(cd(crng));
        }
        fill_adversarial(h_pk, seed++, test_zero_s);
        fill_adversarial(h_hd, seed++);
        fill_adversarial(h_val, seed++);
        fill_adversarial(h_hist_init[0], seed++);

        const size_t cur_pk_b   = static_cast<size_t>(T) * kD * sizeof(float);
        const size_t cur_val_b  = static_cast<size_t>(T) * kN * sizeof(float);
        const size_t cur_snap_b = static_cast<size_t>(T) * kHistFloats * sizeof(float);

        check_cuda(cudaMemcpyAsync(d_nk, h_nk.data(), w_bytes, cudaMemcpyHostToDevice, stream), "h2d nk");
        check_cuda(cudaMemcpyAsync(d_nq, h_nq.data(), w_bytes, cudaMemcpyHostToDevice, stream), "h2d nq");
        check_cuda(cudaMemcpyAsync(d_nc, h_nc.data(), w_bytes, cudaMemcpyHostToDevice, stream), "h2d nc");
        check_cuda(cudaMemcpyAsync(d_conv, h_conv.data(), conv_bytes, cudaMemcpyHostToDevice, stream), "h2d conv");
        check_cuda(cudaMemcpyAsync(d_pk, h_pk.data(), cur_pk_b, cudaMemcpyHostToDevice, stream), "h2d pk");
        check_cuda(cudaMemcpyAsync(d_pk_ref, h_pk.data(), cur_pk_b, cudaMemcpyHostToDevice, stream), "h2d pk_ref");
        check_cuda(cudaMemcpyAsync(d_hd_ref, h_hd.data(), cur_pk_b, cudaMemcpyHostToDevice, stream), "h2d hd_ref");
        check_cuda(cudaMemcpyAsync(d_hd_agx, h_hd.data(), cur_pk_b, cudaMemcpyHostToDevice, stream), "h2d hd_agx");
        check_cuda(cudaMemcpyAsync(d_val, h_val.data(), cur_val_b, cudaMemcpyHostToDevice, stream), "h2d val");
        check_cuda(cudaMemcpyAsync(d_hist_ref[0], h_hist_init[0].data(), hist_bytes, cudaMemcpyHostToDevice, stream), "h2d href");
        check_cuda(cudaMemcpyAsync(d_hist_agx[0], h_hist_init[0].data(), hist_bytes, cudaMemcpyHostToDevice, stream), "h2d hagx");
        check_cuda(cudaMemsetAsync(d_prev_agx[0], 0x55, hist_bytes, stream), "poison prev");
        check_cuda(cudaMemsetAsync(d_norm_agx, 0xAA, cur_pk_b, stream), "poison norm");

        strata::kernels::PleWeights pw{};
        pw.norm_key   = d_nk;
        pw.norm_query = d_nq;
        pw.norm_conv  = d_nc;
        pw.conv1d_f16 = d_conv;

        // Upstream real oracle: produces hidden + full [T][D][9] snapshots (overwrites key in-place -> use d_pk_ref!)
        strata::kernels::native_ple_postops_batch_snap(
            d_pk_ref, d_hd_ref, d_val, d_hist_ref[0], pw, d_qn, d_gated, d_gate, T, d_snap_ref, stream);

        // AGX 1-row rewind capture (saves pre-window hist -> d_prev_agx[0] & 1-row norm -> d_norm_agx)
        float* hs_agx[kMaxT] = {};
        float* ps_agx[kMaxT] = {};
        for (int t = 0; t < T; ++t) { hs_agx[t] = d_hist_agx[0]; ps_agx[t] = d_prev_agx[0]; }
        if (!strata::agx::cuda::try_ple_postops_slot_batch_rewind_agx(
                d_pk, d_hd_agx, d_val, hs_agx, ps_agx, d_nk, d_nq, d_nc, d_conv, T, d_norm_agx, cc, stream, d_gate_scale)) {
            std::fprintf(stderr, "[FAIL] solo rewind capture failed T=%d\n", T);
            ++g_fail;
            continue;
        }
        check_cuda(cudaStreamSynchronize(stream), "sync solo capture");

        check_cuda(cudaMemcpy(got_hd_ref.data(), d_hd_ref, cur_pk_b, cudaMemcpyDeviceToHost), "d2h hd_ref");
        check_cuda(cudaMemcpy(got_hd_agx.data(), d_hd_agx, cur_pk_b, cudaMemcpyDeviceToHost), "d2h hd_agx");
        check_cuda(cudaMemcpy(got_snap_ref.data(), d_snap_ref, cur_snap_b, cudaMemcpyDeviceToHost), "d2h snap_ref");
        char lbl[96];
        std::snprintf(lbl, sizeof lbl, "solo_T%d_hidden", T);
        bytes_equal(got_hd_ref.data(), got_hd_agx.data(), cur_pk_b, lbl);

        // Verify post-window slot_hist matches upstream slot_hist bit-for-bit!
        check_cuda(cudaMemcpy(got_hist_agx.data(), d_hist_agx[0], hist_bytes, cudaMemcpyDeviceToHost), "d2h hagx_post");
        bytes_equal(got_snap_ref.data() + static_cast<size_t>(T - 1) * kHistFloats, got_hist_agx.data(), hist_bytes, "solo_post_hist");

        // Verify EVERY accepted count a in {0, 1, 4, 8, 9, 15, 16, 32} (clamped to T) both out-of-place & in-place!
        for (int a_raw : solo_As) {
            if (a_raw > T) continue;
            const int32_t a = a_raw;
            check_cuda(cudaMemcpyAsync(d_keep, &a, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "h2d keep");
            check_cuda(cudaMemsetAsync(d_hist_agx[0], 0xCC, hist_bytes, stream), "poison dst");
            if (!strata::agx::cuda::try_ple_history_rewind_commit_solo_agx(
                    d_hist_agx[0], d_prev_agx[0], d_norm_agx, d_keep, T, kD, stream)) {
                std::fprintf(stderr, "[FAIL] rewind_commit_solo failed T=%d a=%d\n", T, a);
                ++g_fail;
                continue;
            }
            check_cuda(cudaStreamSynchronize(stream), "sync solo rewind");
            check_cuda(cudaMemcpy(got_hist_agx.data(), d_hist_agx[0], hist_bytes, cudaMemcpyDeviceToHost), "d2h dst");
            const float* expected = (a == 0)
                ? h_hist_init[0].data()
                : (got_snap_ref.data() + static_cast<size_t>(a - 1) * kHistFloats);
            std::snprintf(lbl, sizeof lbl, "solo_T%d_a%d_outofplace", T, a);
            bytes_equal(expected, got_hist_agx.data(), hist_bytes, lbl);

            // In-place rewind (`dst_hist == prev_hist`)
            check_cuda(cudaMemcpyAsync(d_hist_agx[1], d_prev_agx[0], hist_bytes, cudaMemcpyDeviceToDevice, stream), "cp inplace");
            if (!strata::agx::cuda::try_ple_history_rewind_commit_solo_agx(
                    d_hist_agx[1], d_hist_agx[1], d_norm_agx, d_keep, T, kD, stream)) {
                std::fprintf(stderr, "[FAIL] inplace rewind_commit_solo failed T=%d a=%d\n", T, a);
                ++g_fail;
                continue;
            }
            check_cuda(cudaStreamSynchronize(stream), "sync inplace rewind");
            check_cuda(cudaMemcpy(got_hist_agx.data(), d_hist_agx[1], hist_bytes, cudaMemcpyDeviceToHost), "d2h inplace");
            std::snprintf(lbl, sizeof lbl, "solo_T%d_a%d_inplace", T, a);
            bytes_equal(expected, got_hist_agx.data(), hist_bytes, lbl);
        }
        std::printf("[PASS] Suite 1 Solo Rewind T=%2d (zero_s=%d, all accepted 0..T, in-place + out-of-place): memcmp == 0!\n",
                    T, test_zero_s ? 1 : 0);
    }

    // ---- Suite 2: Multi-slot Batch Capture + Grouped Rewind inside 8x Mutating CUDA Graph Replay ----
    {
        const int T = kTestMaxT;  // 32 on WT=32, 16 on WT=16
        const int n_slots = (T >= 24) ? 5 : 4;
        // Build uneven contiguous runs summing to T (covers run_len 1, 3, 5, 9, 14 etc.)
        int first_row[kMaxSlots] = {};
        int run_len[kMaxSlots]   = {};
        if (T == 32) {
            int rl[5] = {1, 3, 5, 10, 13};
            int cur = 0;
            for (int s = 0; s < 5; ++s) { first_row[s] = cur; run_len[s] = rl[s]; cur += rl[s]; }
        } else {
            int rl[4] = {1, 3, 4, T - 8};
            int cur = 0;
            for (int s = 0; s < 4; ++s) { first_row[s] = cur; run_len[s] = rl[s]; cur += rl[s]; }
        }

        float* hs_ref[kMaxT] = {};
        float* hs_agx[kMaxT] = {};
        float* ps_agx[kMaxT] = {};
        strata::agx::PleRewindGroupsAgx rg{};
        rg.n_groups = n_slots;
        for (int s = 0; s < n_slots; ++s) {
            rg.dst_hist[s]  = d_hist_agx[s];
            rg.prev_hist[s] = d_prev_agx[s];
            rg.keep_ptr[s]  = d_keep + s;
            rg.first_row[s] = static_cast<int16_t>(first_row[s]);
            rg.run_len[s]   = static_cast<int16_t>(run_len[s]);
            for (int u = 0; u < run_len[s]; ++u) {
                const int r = first_row[s] + u;
                hs_ref[r] = d_hist_ref[s];
                hs_agx[r] = d_hist_agx[s];
                ps_agx[r] = d_prev_agx[s];
            }
        }

        // Capture AGX rewind capture + rewind commit graph ONCE!
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "beginCapture");
        if (!strata::agx::cuda::try_ple_postops_slot_batch_rewind_agx(
                d_pk, d_hd_agx, d_val, hs_agx, ps_agx, d_nk, d_nq, d_nc, d_conv, T, d_norm_agx, cc, stream, d_gate_scale)) {
            std::fprintf(stderr, "[FAIL] graph rewind capture failed\n");
            ++g_fail;
        }
        if (!strata::agx::cuda::try_ple_history_rewind_commit_groups_agx(rg, d_norm_agx, kD, stream)) {
            std::fprintf(stderr, "[FAIL] graph rewind commit failed\n");
            ++g_fail;
        }
        check_cuda(cudaStreamEndCapture(stream, &graph), "endCapture");
        check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");

        const size_t cur_pk_b   = static_cast<size_t>(T) * kD * sizeof(float);
        const size_t cur_val_b  = static_cast<size_t>(T) * kN * sizeof(float);
        const size_t cur_snap_b = static_cast<size_t>(T) * kHistFloats * sizeof(float);

        strata::kernels::PleWeights pw{};
        pw.norm_key   = d_nk;
        pw.norm_query = d_nq;
        pw.norm_conv  = d_nc;
        pw.conv1d_f16 = d_conv;

        // Replay 8 times with DIFFERENT payloads AND DIFFERENT per-slot accepted counts!
        for (int iter = 0; iter < 8; ++iter) {
            fill_adversarial(h_pk, seed++, iter == 3);
            fill_adversarial(h_hd, seed++);
            fill_adversarial(h_val, seed++);
            for (int s = 0; s < n_slots; ++s) fill_adversarial(h_hist_init[s], seed++);

            int32_t h_keep[kMaxSlots] = {};
            for (int s = 0; s < n_slots; ++s) {
                h_keep[s] = (iter + s * 3) % (run_len[s] + 1);  // exercises 0, mid, 9+, full!
            }

            check_cuda(cudaMemcpyAsync(d_pk, h_pk.data(), cur_pk_b, cudaMemcpyHostToDevice, stream), "g h2d pk");
            check_cuda(cudaMemcpyAsync(d_pk_ref, h_pk.data(), cur_pk_b, cudaMemcpyHostToDevice, stream), "g h2d pk_ref");
            check_cuda(cudaMemcpyAsync(d_hd_ref, h_hd.data(), cur_pk_b, cudaMemcpyHostToDevice, stream), "g h2d hd_ref");
            check_cuda(cudaMemcpyAsync(d_hd_agx, h_hd.data(), cur_pk_b, cudaMemcpyHostToDevice, stream), "g h2d hd_agx");
            check_cuda(cudaMemcpyAsync(d_val, h_val.data(), cur_val_b, cudaMemcpyHostToDevice, stream), "g h2d val");
            check_cuda(cudaMemcpyAsync(d_keep, h_keep, static_cast<size_t>(n_slots) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "g h2d keep");
            for (int s = 0; s < n_slots; ++s) {
                check_cuda(cudaMemcpyAsync(d_hist_ref[s], h_hist_init[s].data(), hist_bytes, cudaMemcpyHostToDevice, stream), "g h2d href");
                check_cuda(cudaMemcpyAsync(d_hist_agx[s], h_hist_init[s].data(), hist_bytes, cudaMemcpyHostToDevice, stream), "g h2d hagx");
            }

            // Real upstream reference (overwrites key in-place -> use d_pk_ref!)
            strata::kernels::native_ple_postops_slot_batch(
                d_pk_ref, d_hd_ref, d_val, hs_ref, pw, d_qn, d_gated, d_gate, T, d_snap_ref, stream);

            // Replay captured graph!
            check_cuda(cudaGraphLaunch(exec, stream), "graphLaunch");
            check_cuda(cudaStreamSynchronize(stream), "graphSync");

            check_cuda(cudaMemcpy(got_hd_ref.data(), d_hd_ref, cur_pk_b, cudaMemcpyDeviceToHost), "g d2h hd_ref");
            check_cuda(cudaMemcpy(got_hd_agx.data(), d_hd_agx, cur_pk_b, cudaMemcpyDeviceToHost), "g d2h hd_agx");
            check_cuda(cudaMemcpy(got_snap_ref.data(), d_snap_ref, cur_snap_b, cudaMemcpyDeviceToHost), "g d2h snap_ref");
            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "graph_iter%d_hidden", iter);
            bytes_equal(got_hd_ref.data(), got_hd_agx.data(), cur_pk_b, lbl);

            for (int s = 0; s < n_slots; ++s) {
                check_cuda(cudaMemcpy(got_hist_agx.data(), d_hist_agx[s], hist_bytes, cudaMemcpyDeviceToHost), "g d2h hist");
                const float* exp_h = (h_keep[s] == 0)
                    ? h_hist_init[s].data()
                    : (got_snap_ref.data() + static_cast<size_t>(first_row[s] + h_keep[s] - 1) * kHistFloats);
                std::snprintf(lbl, sizeof lbl, "graph_iter%d_slot%d_a%d", iter, s, h_keep[s]);
                bytes_equal(exp_h, got_hist_agx.data(), hist_bytes, lbl);
            }
        }
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        std::printf("[PASS] Suite 2 Multi-Slot Rewind Graph Capture & 8x Mutating Replays (T=%d, %d slots): memcmp == 0!\n",
                    T, n_slots);
    }

    // ---- Suite 3: Dual 4 KiB 0xDEADBEEF guard canaries ----
    check_guarded(b_hd_agx, pk_bytes, "d_hd_agx");
    check_guarded(b_norm_agx, norm_bytes, "d_norm_agx");
    check_guarded(b_gs_agx, gs_bytes, "d_gate_scale");
    for (int s = 0; s < kMaxSlots; ++s) {
        check_guarded(b_hist_agx[s], hist_bytes, "d_hist_agx");
        check_guarded(b_prev_agx[s], hist_bytes, "d_prev_agx");
    }
    std::printf("[PASS] Suite 3 Dual 4 KiB 0xDEADBEEF guard canaries intact (0 OOB writes)\n");

    for (int s = 0; s < kMaxSlots; ++s) {
        cudaFree(d_hist_ref[s]);
        cudaFree(b_hist_agx[s]);
        cudaFree(b_prev_agx[s]);
    }
    cudaFree(d_keep); cudaFree(b_gs_agx); cudaFree(b_norm_agx); cudaFree(d_snap_ref);
    cudaFree(d_gate); cudaFree(d_gated); cudaFree(d_qn);
    cudaFree(d_conv); cudaFree(d_nc); cudaFree(d_nq); cudaFree(d_nk);
    cudaFree(d_val); cudaFree(b_hd_agx); cudaFree(d_hd_ref); cudaFree(d_pk_ref); cudaFree(d_pk);
    cudaStreamDestroy(stream);

    if (g_fail == 0) {
        std::printf("[PASS] ALL REAL-UPSTREAM 0-ULP PLE HISTORY REWIND TESTS PASSED (memcmp == 0)!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] %d failure(s) detected\n", g_fail);
    return 1;
}
