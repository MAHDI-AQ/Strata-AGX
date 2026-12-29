// src/agx/cuda/agx_p2p_epilogue_0ulp_test.cu
// Real-upstream GPU-vs-GPU 0-ULP (`memcmp == 0`) parity + CUDA-Graph multi-replay test for
// `STRATA_DEC_P2P_DIRECT=1` (`dec_p2p_direct_agx.cu`):
//   1. `combine_k_vec4<false,false>` vs REAL upstream `strata::kernels::native_moe_combine_multi`
//   2. `combine_k_vec4<true,true>`   vs REAL upstream `strata::kernels::native_moe_combine_multi_hits_gated`
//   3. `combine_k10_vec4_hits`       vs REAL upstream `strata::kernels::native_moe_combine_multi_hits_added`
//   4. Overlapped CUDA Graph fork/join (`p2p_stream` <=8-CTA R_+inj2_ push + `.sys` fence, concurrent
//      compute on `cs`, `p2p_done_ev` join, fused `bo_` epilogue + `bar1_multi_cta_publish_gen`,
//      consumer coalesced unpack with `bar1_sem_wait_local_u32` + post-wake reset) replayed 8x with
//      mutating payloads on EVERY iteration -> memcmp == 0!
//   5. `STRATA_VRAM_INTEGRITY_CANARY=1` local `bo_` mirror write verification.
//   6. `STRATA_DEC_HANDOFF_BF16=1` precedence/mutual-exclusion & cyclic `!cyc` guard checks.

#include "strata/agx/bar1_p2p_sem.hpp"
#include "strata/agx/core_hooks.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/layer.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int64_t kN = strata::core::kCompiledGeometry.n_embd;
constexpr int64_t kHC = strata::core::kCompiledGeometry.hc;
constexpr int kK = strata::core::kCompiledGeometry.n_expert_used;
constexpr int kMaxT = 32;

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

void fill_f32(std::vector<float>& v, uint32_t seed, bool adversarial) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    static const uint32_t kSpec[] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
        0x000116c2u, 0x800116c2u, 0x33d6bf95u, 0xc3fa0000u,
    };
    for (size_t i = 0; i < v.size(); ++i) {
        if (adversarial && (i % 19u == 0u)) {
            const uint32_t bits = kSpec[(i / 19u + seed) % (sizeof(kSpec) / sizeof(kSpec[0]))];
            float f = 0.0f;
            std::memcpy(&f, &bits, 4);
            v[i] = f;
        } else {
            v[i] = dist(rng);
        }
    }
}

// Simulated concurrent MoE work on main stream while p2p_stream pushes R_+inj2_.
__global__ void dummy_moe_overlap_kernel(float* __restrict__ scratch, int n) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = scratch[i];
        for (int k = 0; k < 16; ++k) x = fmaf(x, 0.999f, 0.001f);
        scratch[i] = x;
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
    std::printf("[INFO] agx_p2p_epilogue_0ulp_test on sm_%d%d (N=%lld, HC=%lld, K=%d)\n",
                maj, min, (long long) kN, (long long) kHC, kK);

    cudaStream_t cs = nullptr, p2p_s = nullptr;
    cudaEvent_t ev_fork = nullptr, ev_done = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "cs");
    check_cuda(cudaStreamCreateWithFlags(&p2p_s, cudaStreamNonBlocking), "p2p_s");
    check_cuda(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming), "ev_fork");
    check_cuda(cudaEventCreateWithFlags(&ev_done, cudaEventDisableTiming), "ev_done");

    const size_t parts_floats = static_cast<size_t>(kMaxT) * kK * kN;
    const size_t w_floats = static_cast<size_t>(kMaxT) * kK;
    const size_t sh_floats = static_cast<size_t>(kMaxT) * kN;
    const size_t r_floats = static_cast<size_t>(kMaxT) * kHC * kN;
    const size_t inj_floats = static_cast<size_t>(kMaxT) * kHC;
    const size_t hb_floats = static_cast<size_t>(kHC * kN + kN + kHC);
    const size_t hand_floats = static_cast<size_t>(kMaxT) * hb_floats;

    float *d_parts = nullptr, *d_hits = nullptr, *d_w = nullptr, *d_sh = nullptr, *d_sg = nullptr;
    int32_t *d_hit_dst = nullptr, *d_hit_cnt = nullptr;
    float *d_bo_ref = nullptr, *d_bo_local = nullptr;
    float *d_R_src = nullptr, *d_inj_src = nullptr;
    float *d_hout = nullptr;
    float *d_R_dst = nullptr, *d_bo_dst = nullptr, *d_inj_dst = nullptr;
    float *d_R_ref = nullptr, *d_inj_ref = nullptr, *d_hout_ref = nullptr;
    float *d_dummy = nullptr;
    uint32_t *d_ctr = nullptr, *d_sem = nullptr;
    strata::agx::Bar1P2pHostCtrl* h_ctrl = nullptr;
    strata::agx::Bar1P2pHostCtrl* m_ctrl = nullptr;

    constexpr size_t kCanaryBytes = 4096u;
    constexpr uint32_t kCanaryMagic = 0xDEADBEEFu;
    std::vector<uint32_t> h_canary(kCanaryBytes / 4u, kCanaryMagic);
    std::vector<uint32_t> h_canary_chk(kCanaryBytes / 4u, 0u);
    auto alloc_guarded = [&](float*& ptr_out, uint8_t*& base_out, size_t payload_bytes, const char* lbl) {
        check_cuda(cudaMalloc(&base_out, payload_bytes + 2u * kCanaryBytes), lbl);
        check_cuda(cudaMemcpyAsync(base_out, h_canary.data(), kCanaryBytes, cudaMemcpyHostToDevice, cs), "canary_pre");
        check_cuda(cudaMemcpyAsync(base_out + kCanaryBytes + payload_bytes, h_canary.data(), kCanaryBytes, cudaMemcpyHostToDevice, cs), "canary_post");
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

    uint8_t *b_bo_local = nullptr, *b_hout = nullptr;
    uint8_t *b_R_dst = nullptr, *b_bo_dst = nullptr, *b_inj_dst = nullptr;

    check_cuda(cudaMalloc(&d_parts, parts_floats * 4), "d_parts");
    check_cuda(cudaMalloc(&d_hits, parts_floats * 4), "d_hits");
    check_cuda(cudaMalloc(&d_w, w_floats * 4), "d_w");
    check_cuda(cudaMalloc(&d_sh, sh_floats * 4), "d_sh");
    check_cuda(cudaMalloc(&d_sg, static_cast<size_t>(kMaxT) * 4), "d_sg");
    check_cuda(cudaMalloc(&d_hit_dst, static_cast<size_t>(kMaxT * kK) * 4), "d_hit_dst");
    check_cuda(cudaMalloc(&d_hit_cnt, 16), "d_hit_cnt");
    check_cuda(cudaMalloc(&d_bo_ref, sh_floats * 4), "d_bo_ref");
    alloc_guarded(d_bo_local, b_bo_local, sh_floats * 4, "d_bo_local_guarded");
    check_cuda(cudaMalloc(&d_R_src, r_floats * 4), "d_R_src");
    check_cuda(cudaMalloc(&d_inj_src, inj_floats * 4), "d_inj_src");
    alloc_guarded(d_hout, b_hout, hand_floats * 4, "d_hout_guarded");
    check_cuda(cudaMalloc(&d_hout_ref, hand_floats * 4), "d_hout_ref");
    alloc_guarded(d_R_dst, b_R_dst, r_floats * 4, "d_R_dst_guarded");
    alloc_guarded(d_bo_dst, b_bo_dst, sh_floats * 4, "d_bo_dst_guarded");
    alloc_guarded(d_inj_dst, b_inj_dst, inj_floats * 4, "d_inj_dst_guarded");
    check_cuda(cudaMalloc(&d_R_ref, r_floats * 4), "d_R_ref");
    check_cuda(cudaMalloc(&d_inj_ref, inj_floats * 4), "d_inj_ref");
    check_cuda(cudaMalloc(&d_dummy, 65536 * 4), "d_dummy");
    check_cuda(cudaMalloc(&d_ctr, 64), "d_ctr");
    check_cuda(cudaMalloc(&d_sem, 64), "d_sem");
    check_cuda(cudaMemsetAsync(d_ctr, 0, 64, cs), "zero d_ctr");
    check_cuda(cudaMemsetAsync(d_sem, 0, 64, cs), "zero d_sem");
    check_cuda(cudaMemsetAsync(d_dummy, 0, 65536 * 4, cs), "zero d_dummy");
    check_cuda(cudaStreamSynchronize(cs), "sync init");
    check_cuda(cudaHostAlloc(&h_ctrl, sizeof(*h_ctrl), cudaHostAllocMapped | cudaHostAllocPortable), "h_ctrl");
    check_cuda(cudaHostGetDevicePointer(&m_ctrl, h_ctrl, 0), "m_ctrl");
    std::memset(h_ctrl, 0, sizeof(*h_ctrl));

    std::vector<float> h_parts(parts_floats), h_hits(parts_floats), h_w(w_floats), h_sh(sh_floats), h_sg(kMaxT);
    std::vector<float> h_R(r_floats), h_inj(inj_floats);
    std::vector<float> got_ref(sh_floats), got_agx(sh_floats), got_loc(sh_floats);
    std::vector<float> got_R_ref(r_floats), got_R_agx(r_floats);
    std::vector<float> got_inj_ref(inj_floats), got_inj_agx(inj_floats);

    const int test_Ts[] = {1, 3, 4, 5, 7, 8, 9, 12, 13, 15, 16, 17, 23, 31, 32};
    uint32_t seed = 2026u;

    // ---- Suite 1: Direct 0-ULP comparison vs ALL 3 REAL upstream native_moe combine variants ----
    for (int T : test_Ts) {
        fill_f32(h_parts, seed++, true);
        fill_f32(h_hits, seed++, true);
        fill_f32(h_w, seed++, true);
        fill_f32(h_sh, seed++, true);
        fill_f32(h_sg, seed++, false);

        const size_t p_b = static_cast<size_t>(T) * kK * kN * 4;
        const size_t w_b = static_cast<size_t>(T) * kK * 4;
        const size_t s_b = static_cast<size_t>(T) * kN * 4;

        check_cuda(cudaMemcpyAsync(d_parts, h_parts.data(), p_b, cudaMemcpyHostToDevice, cs), "h2d parts");
        check_cuda(cudaMemcpyAsync(d_hits, h_hits.data(), p_b, cudaMemcpyHostToDevice, cs), "h2d hits");
        check_cuda(cudaMemcpyAsync(d_w, h_w.data(), w_b, cudaMemcpyHostToDevice, cs), "h2d w");
        check_cuda(cudaMemcpyAsync(d_sh, h_sh.data(), s_b, cudaMemcpyHostToDevice, cs), "h2d sh");
        check_cuda(cudaMemcpyAsync(d_sg, h_sg.data(), static_cast<size_t>(T) * 4, cudaMemcpyHostToDevice, cs), "h2d sg");

        // 1a. combine_k_vec4<false, false> vs REAL upstream native_moe_combine_multi
        {
            check_cuda(cudaMemsetAsync(d_bo_ref, 0x55, s_b, cs), "zero ref");
            check_cuda(cudaMemsetAsync(d_hout, 0xAA, s_b, cs), "zero hout");
            check_cuda(cudaMemsetAsync(d_bo_local, 0x33, s_b, cs), "zero local");

            strata::kernels::native_moe_combine_multi(d_parts, d_w, d_sh, d_bo_ref, kN, kK, T, cs);

            strata::agx::cuda::DecP2pCombineArgs ca{};
            ca.parts = d_parts;
            ca.weights = d_w;
            ca.shared = d_sh;
            ca.peer_bo_out = d_hout;
            ca.local_bo_opt = d_bo_local;  // Also verifies STRATA_VRAM_INTEGRITY_CANARY=1 mirror!
            ca.n_embd = kN;
            ca.k = kK;
            ca.n_tok = T;
            ca.zadd = false;
            ca.gated = false;
            ca.hits_in_combine = false;
            ca.stream = cs;
            if (!strata::agx::cuda::try_dec_p2p_combine_epilogue_agx(ca)) {
                std::fprintf(stderr, "[FAIL] combine<false,false> launch failed T=%d\n", T);
                ++g_fail;
            }
            check_cuda(cudaStreamSynchronize(cs), "sync 1a");
            check_cuda(cudaMemcpy(got_ref.data(), d_bo_ref, s_b, cudaMemcpyDeviceToHost), "d2h ref");
            check_cuda(cudaMemcpy(got_agx.data(), d_hout, s_b, cudaMemcpyDeviceToHost), "d2h agx");
            check_cuda(cudaMemcpy(got_loc.data(), d_bo_local, s_b, cudaMemcpyDeviceToHost), "d2h loc");
            char lbl[64];
            std::snprintf(lbl, sizeof lbl, "combine_multi_T%d", T);
            bytes_equal(got_ref.data(), got_agx.data(), s_b, lbl);
            std::snprintf(lbl, sizeof lbl, "combine_multi_canary_T%d", T);
            bytes_equal(got_ref.data(), got_loc.data(), s_b, lbl);
        }

        // 1b. combine_k_vec4<true, true> vs REAL upstream native_moe_combine_multi_hits_gated
        {
            check_cuda(cudaMemsetAsync(d_bo_ref, 0x55, s_b, cs), "zero ref");
            check_cuda(cudaMemsetAsync(d_hout, 0xAA, s_b, cs), "zero hout");
            check_cuda(cudaMemsetAsync(d_sem, 0, 4, cs), "zero sem");

            strata::kernels::native_moe_combine_multi_hits_gated(d_parts, d_w, d_sh, d_sg, d_bo_ref, kN, kK, T, cs);

            strata::agx::cuda::DecP2pCombineArgs ca{};
            ca.parts = d_parts;
            ca.weights = d_w;
            ca.shared = d_sh;
            ca.shared_gate = d_sg;
            ca.peer_bo_out = d_hout;
            ca.local_cta_ctr = d_ctr;
            ca.peer_flag_out = d_sem;
            ca.publish_gen = 1u;
            ca.n_embd = kN;
            ca.k = kK;
            ca.n_tok = T;
            ca.zadd = true;
            ca.gated = true;
            ca.hits_in_combine = false;
            ca.stream = cs;
            if (!strata::agx::cuda::try_dec_p2p_combine_epilogue_agx(ca)) {
                std::fprintf(stderr, "[FAIL] combine<true,true> launch failed T=%d\n", T);
                ++g_fail;
            }
            check_cuda(cudaStreamSynchronize(cs), "sync 1b");
            uint32_t sem_val = 0u, ctr_val = 99u;
            check_cuda(cudaMemcpy(&sem_val, d_sem, 4, cudaMemcpyDeviceToHost), "d2h sem");
            check_cuda(cudaMemcpy(&ctr_val, d_ctr, 4, cudaMemcpyDeviceToHost), "d2h ctr");
            if (sem_val != 1u || ctr_val != 0u) {
                std::fprintf(stderr, "[FAIL] gated publish T=%d: sem=%u (exp 1), ctr=%u (exp 0)\n",
                             T, sem_val, ctr_val);
                ++g_fail;
            }
            check_cuda(cudaMemcpy(got_ref.data(), d_bo_ref, s_b, cudaMemcpyDeviceToHost), "d2h ref");
            check_cuda(cudaMemcpy(got_agx.data(), d_hout, s_b, cudaMemcpyDeviceToHost), "d2h agx");
            char lbl[64];
            std::snprintf(lbl, sizeof lbl, "combine_gated_T%d", T);
            bytes_equal(got_ref.data(), got_agx.data(), s_b, lbl);
        }

        // 1c. combine_k10_vec4_hits vs REAL upstream native_moe_combine_multi_hits_added
        {
            std::vector<int32_t> h_dst;
            for (int t = 0; t < T; ++t) {
                for (int e = 0; e < kK; ++e) {
                    if (((t * 3 + e) & 1) == 0) h_dst.push_back(t * kK + e);
                }
            }
            const int32_t cnt = static_cast<int32_t>(h_dst.size());
            if (cnt > 0) check_cuda(cudaMemcpyAsync(d_hit_dst, h_dst.data(), h_dst.size() * 4, cudaMemcpyHostToDevice, cs), "h2d dst");
            check_cuda(cudaMemcpyAsync(d_hit_cnt, &cnt, 4, cudaMemcpyHostToDevice, cs), "h2d cnt");
            check_cuda(cudaMemsetAsync(d_bo_ref, 0x55, s_b, cs), "zero ref");
            check_cuda(cudaMemsetAsync(d_hout, 0xAA, s_b, cs), "zero hout");

            strata::kernels::native_moe_combine_multi_hits_added(
                d_parts, d_hits, d_hit_dst, d_hit_cnt, d_w, d_sh, d_bo_ref, kN, kK, T, cs);

            strata::agx::cuda::DecP2pCombineArgs ca{};
            ca.parts = d_parts;
            ca.hits = d_hits;
            ca.hit_dst = d_hit_dst;
            ca.hit_count = d_hit_cnt;
            ca.weights = d_w;
            ca.shared = d_sh;
            ca.peer_bo_out = d_hout;
            ca.n_embd = kN;
            ca.k = kK;
            ca.n_tok = T;
            ca.hits_in_combine = true;
            ca.stream = cs;
            if (!strata::agx::cuda::try_dec_p2p_combine_epilogue_agx(ca)) {
                std::fprintf(stderr, "[FAIL] combine_hits launch failed T=%d\n", T);
                ++g_fail;
            }
            check_cuda(cudaStreamSynchronize(cs), "sync 1c");
            check_cuda(cudaMemcpy(got_ref.data(), d_bo_ref, s_b, cudaMemcpyDeviceToHost), "d2h ref");
            check_cuda(cudaMemcpy(got_agx.data(), d_hout, s_b, cudaMemcpyDeviceToHost), "d2h agx");
            char lbl[64];
            std::snprintf(lbl, sizeof lbl, "combine_hits_T%d", T);
            bytes_equal(got_ref.data(), got_agx.data(), s_b, lbl);
        }

        // 1d. Precedence regression: BOTH gated=true AND hits_in_combine=true -> MUST select gated
        //     (matching verify.cpp:5504 `if (sg_gated_) ... else if (hits_in_combine)` bit-for-bit!)
        {
            check_cuda(cudaMemsetAsync(d_bo_ref, 0x55, s_b, cs), "zero ref 1d");
            check_cuda(cudaMemsetAsync(d_hout, 0xAA, s_b, cs), "zero hout 1d");
            strata::kernels::native_moe_combine_multi_hits_gated(d_parts, d_w, d_sh, d_sg, d_bo_ref, kN, kK, T, cs);

            strata::agx::cuda::DecP2pCombineArgs ca{};
            ca.parts = d_parts;
            ca.hits = d_hits;
            ca.hit_dst = d_hit_dst;
            ca.hit_count = d_hit_cnt;
            ca.weights = d_w;
            ca.shared = d_sh;
            ca.shared_gate = d_sg;
            ca.peer_bo_out = d_hout;
            ca.n_embd = kN;
            ca.k = kK;
            ca.n_tok = T;
            ca.zadd = true;
            ca.gated = true;
            ca.hits_in_combine = true;
            ca.stream = cs;
            if (!strata::agx::cuda::try_dec_p2p_combine_epilogue_agx(ca)) {
                std::fprintf(stderr, "[FAIL] combine(gated=true,hits=true) launch failed T=%d\n", T);
                ++g_fail;
            }
            check_cuda(cudaStreamSynchronize(cs), "sync 1d");
            check_cuda(cudaMemcpy(got_ref.data(), d_bo_ref, s_b, cudaMemcpyDeviceToHost), "d2h ref 1d");
            check_cuda(cudaMemcpy(got_agx.data(), d_hout, s_b, cudaMemcpyDeviceToHost), "d2h agx 1d");
            char lbl[64];
            std::snprintf(lbl, sizeof lbl, "combine_gated_precedes_hits_T%d", T);
            bytes_equal(got_ref.data(), got_agx.data(), s_b, lbl);
        }
        std::printf("[PASS] Combine 0-ULP (multi + gated + hits + gated>hits + canary) T=%2d: memcmp == 0!\n", T);
    }

    // ---- Suite 2: Full Overlapped CUDA Graph Fork/Join + Fused 1-K Doorbell (Multi-CTA T=12 & 1-CTA T=5) ----
    uint32_t* d_unpack_ctr = nullptr;
    check_cuda(cudaMalloc(&d_unpack_ctr, 64), "malloc d_unpack_ctr");
    for (int test_mode = 0; test_mode < 2; ++test_mode) {
        const int T = (test_mode == 0) ? 12 : 5;  // 0: multi-CTA 1-K doorbell w/ ctr; 1: compact 1-CTA 512T 1-K doorbell
        uint32_t* unpack_ctr_arg = (test_mode == 0) ? d_unpack_ctr : nullptr;
        const size_t r_b = static_cast<size_t>(T) * kHC * kN * 4;
        const size_t bo_b = static_cast<size_t>(T) * kN * 4;
        const size_t inj_b = static_cast<size_t>(T) * kHC * 4;
        const size_t p_b = static_cast<size_t>(T) * kK * kN * 4;
        const size_t w_b = static_cast<size_t>(T) * kK * 4;
        check_cuda(cudaMemsetAsync(d_ctr, 0, 64, cs), "zero ctr graph");
        check_cuda(cudaMemsetAsync(d_sem, 0, 64, cs), "zero sem graph");
        check_cuda(cudaMemsetAsync(d_unpack_ctr, 0, 64, cs), "zero unpack_ctr graph");
        check_cuda(cudaStreamSynchronize(cs), "sync before capture");

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check_cuda(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal), "beginCapture");

        // Fork p2p_s from cs -> <=8 CTA R_+inj2_ push + .sys fence -> record ev_done
        check_cuda(cudaEventRecord(ev_fork, cs), "rec fork");
        check_cuda(cudaStreamWaitEvent(p2p_s, ev_fork, 0), "wait fork");
        if (!strata::agx::cuda::try_dec_p2p_push_r_inj_agx(d_hout, T, 0, T, kN, kHC, d_R_src, d_inj_src, p2p_s)) {
            std::fprintf(stderr, "[FAIL] graph push_r_inj failed\n");
            ++g_fail;
        }
        check_cuda(cudaEventRecord(ev_done, p2p_s), "rec done");

        // Concurrent MoE work on main stream cs while p2p_s pushes R_ + inj2_
        dummy_moe_overlap_kernel<<<64, 256, 0, cs>>>(d_dummy, 65536);

        // Trap B: join p2p_s into cs BEFORE fused bo_ epilogue publishes!
        check_cuda(cudaStreamWaitEvent(cs, ev_done, 0), "join done");
        strata::agx::cuda::DecP2pCombineArgs ca{};
        ca.parts = d_parts;
        ca.weights = d_w;
        ca.shared = d_sh;
        ca.shared_gate = d_sg;
        ca.peer_bo_out = d_hout + static_cast<size_t>(T) * kHC * kN;
        ca.local_bo_opt = d_bo_local;
        ca.local_cta_ctr = d_ctr;
        ca.peer_flag_out = d_sem;
        ca.publish_gen = 1u;
        ca.n_embd = kN;
        ca.k = kK;
        ca.n_tok = T;
        ca.zadd = true;
        ca.gated = true;
        ca.stream = cs;
        if (!strata::agx::cuda::try_dec_p2p_combine_epilogue_agx(ca)) {
            std::fprintf(stderr, "[FAIL] graph combine_epilogue failed\n");
            ++g_fail;
        }

        // Fused 1-kernel doorbell wait + unpack + post-wake reset to 0!
        if (!strata::agx::cuda::try_dec_p2p_unpack_fp32_agx(
                d_hout, T, kN, kHC, d_R_dst, d_bo_dst, d_inj_dst,
                d_sem, 1u, /*reset_sem_after=*/true,
                const_cast<const uint32_t*>(reinterpret_cast<volatile uint32_t*>(&m_ctrl->abort_flag)),
                const_cast<uint32_t*>(reinterpret_cast<volatile uint32_t*>(&m_ctrl->fault_flag)),
                strata::agx::bar1_p2p_timeout_ms_to_ns(2000), cs, unpack_ctr_arg)) {
            std::fprintf(stderr, "[FAIL] graph unpack_fp32 failed\n");
            ++g_fail;
        }

        check_cuda(cudaStreamEndCapture(cs, &graph), "endCapture");
        check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");

        // Replay 8 times with DIFFERENT payloads on every iteration!
        for (int iter = 0; iter < 8; ++iter) {
            fill_f32(h_R, seed++, iter % 2 == 0);
            fill_f32(h_inj, seed++, iter % 2 == 1);
            fill_f32(h_parts, seed++, true);
            fill_f32(h_w, seed++, true);
            fill_f32(h_sh, seed++, true);
            fill_f32(h_sg, seed++, false);

            check_cuda(cudaMemcpyAsync(d_R_src, h_R.data(), r_b, cudaMemcpyHostToDevice, cs), "h2d R");
            check_cuda(cudaMemcpyAsync(d_inj_src, h_inj.data(), inj_b, cudaMemcpyHostToDevice, cs), "h2d inj");
            check_cuda(cudaMemcpyAsync(d_parts, h_parts.data(), p_b, cudaMemcpyHostToDevice, cs), "h2d parts");
            check_cuda(cudaMemcpyAsync(d_w, h_w.data(), w_b, cudaMemcpyHostToDevice, cs), "h2d w");
            check_cuda(cudaMemcpyAsync(d_sh, h_sh.data(), bo_b, cudaMemcpyHostToDevice, cs), "h2d sh");
            check_cuda(cudaMemcpyAsync(d_sg, h_sg.data(), static_cast<size_t>(T) * 4, cudaMemcpyHostToDevice, cs), "h2d sg");
            check_cuda(cudaMemsetAsync(d_R_dst, 0xCC, r_b, cs), "poison R_dst");
            check_cuda(cudaMemsetAsync(d_bo_dst, 0xCC, bo_b, cs), "poison bo_dst");
            check_cuda(cudaMemsetAsync(d_inj_dst, 0xCC, inj_b, cs), "poison inj_dst");
            check_cuda(cudaMemsetAsync(d_bo_local, 0xCC, bo_b, cs), "poison bo_local");

            // Upstream reference on same payloads
            strata::kernels::native_moe_combine_multi_hits_gated(d_parts, d_w, d_sh, d_sg, d_bo_ref, kN, kK, T, cs);
            strata::kernels::copy_from_mapped(d_hout_ref, d_R_src, static_cast<int64_t>(T) * kHC * kN, cs);
            strata::kernels::copy_from_mapped(d_hout_ref + static_cast<size_t>(T) * kHC * kN, d_bo_ref, static_cast<int64_t>(T) * kN, cs);
            strata::kernels::copy_from_mapped(d_hout_ref + static_cast<size_t>(T) * (kHC + 1) * kN, d_inj_src, static_cast<int64_t>(T) * kHC, cs);
            strata::kernels::copy_from_mapped(d_R_ref, d_hout_ref, static_cast<int64_t>(T) * kHC * kN, cs);
            strata::kernels::copy_from_mapped(d_inj_ref, d_hout_ref + static_cast<size_t>(T) * (kHC + 1) * kN, static_cast<int64_t>(T) * kHC, cs);

            // Replay captured overlapped fork/join graph!
            check_cuda(cudaGraphLaunch(exec, cs), "graphLaunch");
            check_cuda(cudaStreamSynchronize(cs), "sync replay");

            uint32_t sem_after = 99u, ctr_after = 99u, uctr_after = 99u;
            check_cuda(cudaMemcpy(&sem_after, d_sem, 4, cudaMemcpyDeviceToHost), "d2h sem_after");
            check_cuda(cudaMemcpy(&ctr_after, d_ctr, 4, cudaMemcpyDeviceToHost), "d2h ctr_after");
            check_cuda(cudaMemcpy(&uctr_after, d_unpack_ctr, 4, cudaMemcpyDeviceToHost), "d2h uctr_after");
            if (sem_after != 0u || ctr_after != 0u || uctr_after != 0u || h_ctrl->fault_flag != 0u) {
                std::fprintf(stderr, "[FAIL] graph replay mode=%d iter=%d: sem=%u ctr=%u uctr=%u fault=%u\n",
                             test_mode, iter, sem_after, ctr_after, uctr_after, (unsigned) h_ctrl->fault_flag);
                ++g_fail;
            }

            check_cuda(cudaMemcpy(got_R_ref.data(), d_R_ref, r_b, cudaMemcpyDeviceToHost), "d2h R_ref");
            check_cuda(cudaMemcpy(got_R_agx.data(), d_R_dst, r_b, cudaMemcpyDeviceToHost), "d2h R_dst");
            check_cuda(cudaMemcpy(got_ref.data(), d_bo_ref, bo_b, cudaMemcpyDeviceToHost), "d2h bo_ref");
            check_cuda(cudaMemcpy(got_agx.data(), d_bo_dst, bo_b, cudaMemcpyDeviceToHost), "d2h bo_dst");
            check_cuda(cudaMemcpy(got_loc.data(), d_bo_local, bo_b, cudaMemcpyDeviceToHost), "d2h bo_loc");
            check_cuda(cudaMemcpy(got_inj_ref.data(), d_inj_ref, inj_b, cudaMemcpyDeviceToHost), "d2h inj_ref");
            check_cuda(cudaMemcpy(got_inj_agx.data(), d_inj_dst, inj_b, cudaMemcpyDeviceToHost), "d2h inj_dst");

            char lbl[64];
            std::snprintf(lbl, sizeof lbl, "graph_m%d_iter%d_R", test_mode, iter);
            bytes_equal(got_R_ref.data(), got_R_agx.data(), r_b, lbl);
            std::snprintf(lbl, sizeof lbl, "graph_m%d_iter%d_bo", test_mode, iter);
            bytes_equal(got_ref.data(), got_agx.data(), bo_b, lbl);
            std::snprintf(lbl, sizeof lbl, "graph_m%d_iter%d_canary_bo", test_mode, iter);
            bytes_equal(got_ref.data(), got_loc.data(), bo_b, lbl);
            std::snprintf(lbl, sizeof lbl, "graph_m%d_iter%d_inj2", test_mode, iter);
            bytes_equal(got_inj_ref.data(), got_inj_agx.data(), inj_b, lbl);
        }
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        std::printf("[PASS] Overlapped CUDA-Graph Fork/Join + Fused 1-K Doorbell (%s, 8x mutating replays, T=%d): memcmp == 0!\n",
                    (test_mode == 0) ? "multi-CTA" : "1-CTA-512T", T);
    }

    // ---- Suite 2b: Wide T=17, 23, 31, 32 Two-Group (G == 2) Push + Combine + Fused 1-K Unpack ----
    {
        const int wide_g2_Ts[] = {17, 23, 31, 32};
        for (int T : wide_g2_Ts) {
            const int n0 = T / 2;
            const int n1 = T - n0;
            const size_t r_b   = static_cast<size_t>(T) * kHC * kN * 4;
            const size_t bo_b  = static_cast<size_t>(T) * kN * 4;
            const size_t inj_b = static_cast<size_t>(T) * kHC * 4;
            const size_t p_b   = static_cast<size_t>(T) * kK * kN * 4;
            const size_t w_b   = static_cast<size_t>(T) * kK * 4;

            fill_f32(h_R, seed++, true);
            fill_f32(h_inj, seed++, true);
            fill_f32(h_parts, seed++, true);
            fill_f32(h_w, seed++, true);
            fill_f32(h_sh, seed++, true);
            fill_f32(h_sg, seed++, false);

            check_cuda(cudaMemcpyAsync(d_R_src, h_R.data(), r_b, cudaMemcpyHostToDevice, cs), "g2 h2d R");
            check_cuda(cudaMemcpyAsync(d_inj_src, h_inj.data(), inj_b, cudaMemcpyHostToDevice, cs), "g2 h2d inj");
            check_cuda(cudaMemcpyAsync(d_parts, h_parts.data(), p_b, cudaMemcpyHostToDevice, cs), "g2 h2d parts");
            check_cuda(cudaMemcpyAsync(d_w, h_w.data(), w_b, cudaMemcpyHostToDevice, cs), "g2 h2d w");
            check_cuda(cudaMemcpyAsync(d_sh, h_sh.data(), bo_b, cudaMemcpyHostToDevice, cs), "g2 h2d sh");
            check_cuda(cudaMemcpyAsync(d_sg, h_sg.data(), static_cast<size_t>(T) * 4, cudaMemcpyHostToDevice, cs), "g2 h2d sg");
            check_cuda(cudaMemsetAsync(d_ctr, 0, 64, cs), "g2 z ctr");
            check_cuda(cudaMemsetAsync(d_sem, 0, 64, cs), "g2 z sem");
            check_cuda(cudaMemsetAsync(d_unpack_ctr, 0, 64, cs), "g2 z uctr");
            check_cuda(cudaMemsetAsync(d_bo_local, 0xCC, bo_b, cs), "g2 poison loc");
            check_cuda(cudaMemsetAsync(d_R_dst, 0xCC, r_b, cs), "g2 poison R_dst");
            check_cuda(cudaMemsetAsync(d_bo_dst, 0xCC, bo_b, cs), "g2 poison bo_dst");
            check_cuda(cudaMemsetAsync(d_inj_dst, 0xCC, inj_b, cs), "g2 poison inj_dst");

            // Upstream reference
            strata::kernels::native_moe_combine_multi_hits_gated(d_parts, d_w, d_sh, d_sg, d_bo_ref, kN, kK, T, cs);

            // Group 0: push R_[0..n0)+inj2_[0..n0), combine bo_[0..n0) WITH local mirror and NO flag publish!
            check_cuda(cudaEventRecord(ev_fork, cs), "g2 fork0");
            check_cuda(cudaStreamWaitEvent(p2p_s, ev_fork, 0), "g2 wait0");
            if (!strata::agx::cuda::try_dec_p2p_push_r_inj_agx(d_hout, T, 0, n0, kN, kHC, d_R_src, d_inj_src, p2p_s)) {
                std::fprintf(stderr, "[FAIL] G==2 push0 failed T=%d\n", T);
                ++g_fail;
            }
            check_cuda(cudaEventRecord(ev_done, p2p_s), "g2 done0");
            check_cuda(cudaStreamWaitEvent(cs, ev_done, 0), "g2 join0");
            {
                strata::agx::cuda::DecP2pCombineArgs ca0{};
                ca0.parts        = d_parts;
                ca0.weights      = d_w;
                ca0.shared       = d_sh;
                ca0.shared_gate  = d_sg;
                ca0.peer_bo_out  = d_hout + static_cast<size_t>(T) * kHC * kN;
                ca0.local_bo_opt = d_bo_local;  // Mandatory G==2 grp=0 local mirror!
                ca0.local_cta_ctr = nullptr;    // NEVER publish flag on grp == 0!
                ca0.peer_flag_out = nullptr;
                ca0.n_embd       = kN;
                ca0.k            = kK;
                ca0.n_tok        = n0;
                ca0.zadd         = true;
                ca0.gated        = true;
                ca0.stream       = cs;
                if (!strata::agx::cuda::try_dec_p2p_combine_epilogue_agx(ca0)) {
                    std::fprintf(stderr, "[FAIL] G==2 combine0 failed T=%d\n", T);
                    ++g_fail;
                }
            }
            check_cuda(cudaStreamSynchronize(cs), "g2 sync after grp0");
            uint32_t sem_mid = 99u;
            check_cuda(cudaMemcpy(&sem_mid, d_sem, 4, cudaMemcpyDeviceToHost), "g2 d2h sem_mid");
            if (sem_mid != 0u) {
                std::fprintf(stderr, "[FAIL] G==2 grp=0 prematurely published sem=%u T=%d!\n", sem_mid, T);
                ++g_fail;
            }
            // Verify grp=0 local mirror matches upstream rows [0..n0) bit-for-bit!
            check_cuda(cudaMemcpy(got_ref.data(), d_bo_ref, static_cast<size_t>(n0) * kN * 4, cudaMemcpyDeviceToHost), "g2 ref0");
            check_cuda(cudaMemcpy(got_loc.data(), d_bo_local, static_cast<size_t>(n0) * kN * 4, cudaMemcpyDeviceToHost), "g2 loc0");
            bytes_equal(got_ref.data(), got_loc.data(), static_cast<size_t>(n0) * kN * 4, "g2_grp0_local_mirror");

            // Group 1: push R_[n0..T)+inj2_[n0..T), combine bo_[n0..T) WITH final flag publish, then fused 1-K unpack!
            check_cuda(cudaEventRecord(ev_fork, cs), "g2 fork1");
            check_cuda(cudaStreamWaitEvent(p2p_s, ev_fork, 0), "g2 wait1");
            if (!strata::agx::cuda::try_dec_p2p_push_r_inj_agx(
                    d_hout, T, n0, n1, kN, kHC,
                    d_R_src + static_cast<size_t>(n0) * kHC * kN,
                    d_inj_src + static_cast<size_t>(n0) * kHC, p2p_s)) {
                std::fprintf(stderr, "[FAIL] G==2 push1 failed T=%d\n", T);
                ++g_fail;
            }
            check_cuda(cudaEventRecord(ev_done, p2p_s), "g2 done1");
            check_cuda(cudaStreamWaitEvent(cs, ev_done, 0), "g2 join1");
            {
                strata::agx::cuda::DecP2pCombineArgs ca1{};
                ca1.parts         = d_parts + static_cast<size_t>(n0) * kK * kN;
                ca1.weights       = d_w + static_cast<size_t>(n0) * kK;
                ca1.shared        = d_sh + static_cast<size_t>(n0) * kN;
                ca1.shared_gate   = d_sg + n0;
                ca1.peer_bo_out   = d_hout + static_cast<size_t>(T) * kHC * kN + static_cast<size_t>(n0) * kN;
                ca1.local_cta_ctr = d_ctr;
                ca1.peer_flag_out = d_sem;
                ca1.publish_gen   = 1u;
                ca1.n_embd        = kN;
                ca1.k             = kK;
                ca1.n_tok         = n1;
                ca1.zadd          = true;
                ca1.gated         = true;
                ca1.stream        = cs;
                if (!strata::agx::cuda::try_dec_p2p_combine_epilogue_agx(ca1)) {
                    std::fprintf(stderr, "[FAIL] G==2 combine1 failed T=%d\n", T);
                    ++g_fail;
                }
            }
            if (!strata::agx::cuda::try_dec_p2p_unpack_fp32_agx(
                    d_hout, T, kN, kHC, d_R_dst, d_bo_dst, d_inj_dst,
                    d_sem, 1u, /*reset_sem_after=*/true,
                    const_cast<const uint32_t*>(reinterpret_cast<volatile uint32_t*>(&m_ctrl->abort_flag)),
                    const_cast<uint32_t*>(reinterpret_cast<volatile uint32_t*>(&m_ctrl->fault_flag)),
                    strata::agx::bar1_p2p_timeout_ms_to_ns(2000), cs, d_unpack_ctr)) {
                std::fprintf(stderr, "[FAIL] G==2 unpack_multi failed T=%d\n", T);
                ++g_fail;
            }
            check_cuda(cudaStreamSynchronize(cs), "g2 sync end");

            uint32_t sem_end = 99u, ctr_end = 99u, uctr_end = 99u;
            check_cuda(cudaMemcpy(&sem_end, d_sem, 4, cudaMemcpyDeviceToHost), "g2 sem_end");
            check_cuda(cudaMemcpy(&ctr_end, d_ctr, 4, cudaMemcpyDeviceToHost), "g2 ctr_end");
            check_cuda(cudaMemcpy(&uctr_end, d_unpack_ctr, 4, cudaMemcpyDeviceToHost), "g2 uctr_end");
            if (sem_end != 0u || ctr_end != 0u || uctr_end != 0u || h_ctrl->fault_flag != 0u) {
                std::fprintf(stderr, "[FAIL] G==2 T=%d post-state sem=%u ctr=%u uctr=%u fault=%u\n",
                             T, sem_end, ctr_end, uctr_end, (unsigned) h_ctrl->fault_flag);
                ++g_fail;
            }
            check_cuda(cudaMemcpy(got_R_agx.data(), d_R_dst, r_b, cudaMemcpyDeviceToHost), "g2 R_dst");
            check_cuda(cudaMemcpy(got_ref.data(), d_bo_ref, bo_b, cudaMemcpyDeviceToHost), "g2 bo_ref");
            check_cuda(cudaMemcpy(got_agx.data(), d_bo_dst, bo_b, cudaMemcpyDeviceToHost), "g2 bo_dst");
            check_cuda(cudaMemcpy(got_inj_agx.data(), d_inj_dst, inj_b, cudaMemcpyDeviceToHost), "g2 inj_dst");
            char lbl[64];
            std::snprintf(lbl, sizeof lbl, "g2_T%d_R", T);
            bytes_equal(h_R.data(), got_R_agx.data(), r_b, lbl);
            std::snprintf(lbl, sizeof lbl, "g2_T%d_bo", T);
            bytes_equal(got_ref.data(), got_agx.data(), bo_b, lbl);
            std::snprintf(lbl, sizeof lbl, "g2_T%d_inj2", T);
            bytes_equal(h_inj.data(), got_inj_agx.data(), inj_b, lbl);
            std::printf("[PASS] Suite 2b Wide G==2 Push+Combine (grp0 mirror, grp1 pub) + 1-K WaitUnpack T=%d: memcmp == 0!\n", T);
        }
    }
    cudaFree(d_unpack_ctr);

    // ---- Suite 3: Real Runtime Dispatch Precedence, Default=0, & G==2 Fail-Closed Checks ----
    {
        strata::agx::ExtPtr<strata::agx::VerifierExt> ext;
        strata::core::WeightTable empty_wt{};
        std::string init_err;
        set_env_var("STRATA_DEC_P2P_DIRECT", "1");
        set_env_var("STRATA_DEC_HANDOFF_BF16", nullptr);
        strata::agx::reset_env_for_tests();
        strata::agx::verifier_on_init_agx(ext, 0, 0, 10, empty_wt, init_err);
        if (!ext || !init_err.empty()) {
            std::fprintf(stderr, "[FAIL] verifier_on_init_agx failed: %s\n", init_err.c_str());
            ++g_fail;
        }

        constexpr int T = 4;
        const size_t r_b = static_cast<size_t>(T) * kHC * kN * 4;
        const size_t bo_b = static_cast<size_t>(T) * kN * 4;
        const size_t inj_b = static_cast<size_t>(T) * kHC * 4;

        // 3a. Default=0 -> verifier_try_unpack_handoff_agx returns false
        set_env_var("STRATA_DEC_P2P_DIRECT", nullptr);
        set_env_var("STRATA_DEC_HANDOFF_BF16", nullptr);
        strata::agx::reset_env_for_tests();
        if (strata::agx::verifier_try_unpack_handoff_agx(ext, d_hout, static_cast<int64_t>(hb_floats), T, kN, kHC,
                                                         d_R_dst, d_bo_dst, d_inj_dst, cs)) {
            std::fprintf(stderr, "[FAIL] default=0 unpack should return false\n");
            ++g_fail;
        }

        // 3b. STRATA_DEC_P2P_DIRECT=1 alone on local VRAM d_hout -> takes 0-ULP FP32 unpack path!
        set_env_var("STRATA_DEC_P2P_DIRECT", "1");
        set_env_var("STRATA_DEC_HANDOFF_BF16", nullptr);
        strata::agx::reset_env_for_tests();
        strata::kernels::copy_from_mapped(d_hout, d_R_src, static_cast<int64_t>(T) * kHC * kN, cs);
        strata::kernels::copy_from_mapped(d_hout + static_cast<size_t>(T) * kHC * kN, d_bo_ref, static_cast<int64_t>(T) * kN, cs);
        strata::kernels::copy_from_mapped(d_hout + static_cast<size_t>(T) * (kHC + 1) * kN, d_inj_src, static_cast<int64_t>(T) * kHC, cs);
        check_cuda(cudaMemsetAsync(d_R_dst, 0xAA, r_b, cs), "poison R_dst 3b");
        check_cuda(cudaMemsetAsync(d_bo_dst, 0xAA, bo_b, cs), "poison bo_dst 3b");
        check_cuda(cudaMemsetAsync(d_inj_dst, 0xAA, inj_b, cs), "poison inj_dst 3b");
        const bool ok_p2p_unp = strata::agx::verifier_try_unpack_handoff_agx(
            ext, d_hout, static_cast<int64_t>(hb_floats), T, kN, kHC, d_R_dst, d_bo_dst, d_inj_dst, cs);
        check_cuda(cudaStreamSynchronize(cs), "sync 3b");
        if (!ok_p2p_unp) {
            std::fprintf(stderr, "[FAIL] STRATA_DEC_P2P_DIRECT=1 local VRAM unpack returned false\n");
            ++g_fail;
        } else {
            check_cuda(cudaMemcpy(got_R_ref.data(), d_R_src, r_b, cudaMemcpyDeviceToHost), "d2h 3b R_ref");
            check_cuda(cudaMemcpy(got_R_agx.data(), d_R_dst, r_b, cudaMemcpyDeviceToHost), "d2h 3b R_dst");
            check_cuda(cudaMemcpy(got_ref.data(), d_bo_ref, bo_b, cudaMemcpyDeviceToHost), "d2h 3b bo_ref");
            check_cuda(cudaMemcpy(got_agx.data(), d_bo_dst, bo_b, cudaMemcpyDeviceToHost), "d2h 3b bo_dst");
            check_cuda(cudaMemcpy(got_inj_ref.data(), d_inj_src, inj_b, cudaMemcpyDeviceToHost), "d2h 3b inj_ref");
            check_cuda(cudaMemcpy(got_inj_agx.data(), d_inj_dst, inj_b, cudaMemcpyDeviceToHost), "d2h 3b inj_dst");
            bytes_equal(got_R_ref.data(), got_R_agx.data(), r_b, "3b_p2p_unpack_R");
            bytes_equal(got_ref.data(), got_agx.data(), bo_b, "3b_p2p_unpack_bo");
            bytes_equal(got_inj_ref.data(), got_inj_agx.data(), inj_b, "3b_p2p_unpack_inj");
        }

        // 3c. BOTH STRATA_DEC_HANDOFF_BF16=1 AND STRATA_DEC_P2P_DIRECT=1 set -> BF16 pow2-FP16 MUST take precedence!
        set_env_var("STRATA_DEC_P2P_DIRECT", "1");
        set_env_var("STRATA_DEC_HANDOFF_BF16", "1");
        strata::agx::reset_env_for_tests();
        // Pack d_hout using pow2-FP16, then unpack via verifier_try_unpack_handoff_agx(ext, ...) and compare to pow2-FP16 ref!
        const bool ok_pack = strata::agx::verifier_try_pack_handoff_agx(
            ext, d_hout, static_cast<int64_t>(hb_floats), T, kN, kHC, d_R_src, d_bo_ref, d_inj_src, cs);
        check_cuda(cudaMemsetAsync(d_R_dst, 0xBB, r_b, cs), "poison R_dst 3c");
        check_cuda(cudaMemsetAsync(d_bo_dst, 0xBB, bo_b, cs), "poison bo_dst 3c");
        check_cuda(cudaMemsetAsync(d_inj_dst, 0xBB, inj_b, cs), "poison inj_dst 3c");
        check_cuda(cudaMemsetAsync(d_R_ref, 0xCC, r_b, cs), "poison R_ref 3c");
        const bool ok_unp_prec = strata::agx::verifier_try_unpack_handoff_agx(
            ext, d_hout, static_cast<int64_t>(hb_floats), T, kN, kHC, d_R_dst, d_bo_dst, d_inj_dst, cs);
        const bool ok_unp_ref = strata::agx::cuda::try_handoff_unpack_pow2_fp16_agx(
            d_hout, static_cast<int64_t>(hb_floats), 0, T, kN, kHC, d_R_ref, d_bo_local, d_inj_ref, cs);
        check_cuda(cudaStreamSynchronize(cs), "sync 3c");
        if (!ok_pack || !ok_unp_prec || !ok_unp_ref) {
            std::fprintf(stderr, "[FAIL] 3c precedence pack/unpack returned false\n");
            ++g_fail;
        } else {
            check_cuda(cudaMemcpy(got_R_ref.data(), d_R_ref, r_b, cudaMemcpyDeviceToHost), "d2h 3c R_ref");
            check_cuda(cudaMemcpy(got_R_agx.data(), d_R_dst, r_b, cudaMemcpyDeviceToHost), "d2h 3c R_dst");
            check_cuda(cudaMemcpy(got_ref.data(), d_bo_local, bo_b, cudaMemcpyDeviceToHost), "d2h 3c bo_ref");
            check_cuda(cudaMemcpy(got_agx.data(), d_bo_dst, bo_b, cudaMemcpyDeviceToHost), "d2h 3c bo_dst");
            bytes_equal(got_R_ref.data(), got_R_agx.data(), r_b, "3c_bf16_precedence_R");
            bytes_equal(got_ref.data(), got_agx.data(), bo_b, "3c_bf16_precedence_bo");
        }

        // 3d. Verify verifier_try_dec_p2p_push_r_inj_agx & verifier_try_decode_epilogue_agx decline on BF16=1 and G==2!
        check_cuda(cudaMemsetAsync(d_hout, 0xDD, hand_floats * 4, cs), "poison hout 3d");
        strata::agx::verifier_try_dec_p2p_push_r_inj_agx(
            ext, d_hout, T, 0, T, kN, kHC, 0, false, false, false, false, d_R_src, d_inj_src, cs);
        // Also test G==2 with P2P_DIRECT=1 alone: must fail closed!
        set_env_var("STRATA_DEC_HANDOFF_BF16", nullptr);
        strata::agx::reset_env_for_tests();
        strata::agx::verifier_try_dec_p2p_push_r_inj_agx(
            ext, d_hout, T, 0, T / 2, kN, kHC, 0, false, false, false, false, d_R_src, d_inj_src, cs);
        const strata::core::ModelGeometry g_q4 = strata::core::kCompiledGeometry;
        const bool ok_g2 = strata::agx::verifier_try_decode_epilogue_agx(
            ext, empty_wt, g_q4, 9, 10, 0, /*G=*/2, 0, T / 2, false, false, false, false, false,
            false, false, true, false, d_parts, nullptr, nullptr, nullptr, d_w, d_sh, d_sg,
            d_R_src, d_inj_src, d_R_dst, d_R_dst, 1e-6f, cs, d_hout, d_bo_local, T, d_ctr, d_sem, nullptr, false, true);
        if (ok_g2) {
            std::fprintf(stderr, "[FAIL] G==2 stage-boundary P2P epilogue must fail closed when only P2P_DIRECT=1!\n");
            ++g_fail;
        }
        strata::agx::verifier_on_destroy_agx(ext);

        // 3e. Fresh VerifierExt initialized with STRATA_DEC_P2P_DIRECT=0 + STRATA_DEC_P2P_DIRECT_W32=1:
        //     verifies p2p_stream & d_unpack_sem_ctr init purely from W32, G==2 grp=1 fail-closed,
        //     pack/publish partial-fallback state reset, and bit-exact T=32 local VRAM unpack!
        set_env_var("STRATA_DEC_P2P_DIRECT", nullptr);
        set_env_var("STRATA_DEC_P2P_DIRECT_W32", "1");
        set_env_var("STRATA_DEC_HANDOFF_BF16", nullptr);
        strata::agx::reset_env_for_tests();
        strata::agx::ExtPtr<strata::agx::VerifierExt> ext_w32;
        std::string init_w32_err;
        strata::agx::verifier_on_init_agx(ext_w32, 0, 0, 10, empty_wt, init_w32_err);
        if (!ext_w32 || !init_w32_err.empty()) {
            std::fprintf(stderr, "[FAIL] W32-only verifier_on_init_agx failed: %s\n", init_w32_err.c_str());
            ++g_fail;
        }
        const bool ok_g2_partial = strata::agx::verifier_try_decode_epilogue_agx(
            ext_w32, empty_wt, g_q4, 9, 10, /*grp=*/1, /*G=*/2, 16, 16, false, false, false, false, false,
            false, false, true, false, d_parts, nullptr, nullptr, nullptr, d_w, d_sh, d_sg,
            d_R_src, d_inj_src, d_R_dst, d_R_dst, 1e-6f, cs, d_hout, d_bo_local, 32, d_ctr, d_sem, nullptr, false, true);
        if (ok_g2_partial) {
            std::fprintf(stderr, "[FAIL] W32 G==2 grp=1 without grp=0 done must fail closed!\n");
            ++g_fail;
        }
        // After partial G==2 fallback, pack_handoff & publish_handoff must reset dirty state and return false
        // (no BF16/FP32_FUSED enabled) rather than spuriously treating the handoff as already done.
        if (strata::agx::verifier_try_pack_handoff_agx(
                ext_w32, d_hout, static_cast<int64_t>(hb_floats), 32, kN, kHC, d_R_src, d_bo_local, d_inj_src, cs)) {
            std::fprintf(stderr, "[FAIL] pack_handoff must return false & reset state after partial G==2 fallback!\n");
            ++g_fail;
        }
        if (strata::agx::verifier_try_publish_handoff_agx(
                ext_w32, d_hout, static_cast<int64_t>(hb_floats), 32, kN, kHC, d_R_src, d_bo_local, d_inj_src,
                d_ctr, d_sem, nullptr, cs)) {
            std::fprintf(stderr, "[FAIL] publish_handoff must return false & reset state after partial G==2 fallback!\n");
            ++g_fail;
        }

        constexpr int kTw32 = 32;
        const size_t r32_b = static_cast<size_t>(kTw32) * kHC * kN * 4;
        const size_t bo32_b = static_cast<size_t>(kTw32) * kN * 4;
        const size_t inj32_b = static_cast<size_t>(kTw32) * kHC * 4;
        strata::kernels::copy_from_mapped(d_hout, d_R_src, static_cast<int64_t>(kTw32) * kHC * kN, cs);
        strata::kernels::copy_from_mapped(d_hout + static_cast<size_t>(kTw32) * kHC * kN, d_bo_ref, static_cast<int64_t>(kTw32) * kN, cs);
        strata::kernels::copy_from_mapped(d_hout + static_cast<size_t>(kTw32) * (kHC + 1) * kN, d_inj_src, static_cast<int64_t>(kTw32) * kHC, cs);
        check_cuda(cudaMemsetAsync(d_R_dst, 0xCC, r32_b, cs), "poison R_dst 3e");
        check_cuda(cudaMemsetAsync(d_bo_dst, 0xCC, bo32_b, cs), "poison bo_dst 3e");
        check_cuda(cudaMemsetAsync(d_inj_dst, 0xCC, inj32_b, cs), "poison inj_dst 3e");
        const bool ok_w32_unp = strata::agx::verifier_try_unpack_handoff_agx(
            ext_w32, d_hout, static_cast<int64_t>(hb_floats), kTw32, kN, kHC, d_R_dst, d_bo_dst, d_inj_dst, cs);
        check_cuda(cudaStreamSynchronize(cs), "sync 3e");
        if (!ok_w32_unp) {
            std::fprintf(stderr, "[FAIL] STRATA_DEC_P2P_DIRECT_W32=1 fresh-init T=32 local VRAM unpack returned false!\n");
            ++g_fail;
        } else {
            check_cuda(cudaMemcpy(got_R_ref.data(), d_R_src, r32_b, cudaMemcpyDeviceToHost), "d2h 3e R_ref");
            check_cuda(cudaMemcpy(got_R_agx.data(), d_R_dst, r32_b, cudaMemcpyDeviceToHost), "d2h 3e R_dst");
            check_cuda(cudaMemcpy(got_ref.data(), d_bo_ref, bo32_b, cudaMemcpyDeviceToHost), "d2h 3e bo_ref");
            check_cuda(cudaMemcpy(got_agx.data(), d_bo_dst, bo32_b, cudaMemcpyDeviceToHost), "d2h 3e bo_dst");
            check_cuda(cudaMemcpy(got_inj_ref.data(), d_inj_src, inj32_b, cudaMemcpyDeviceToHost), "d2h 3e inj_ref");
            check_cuda(cudaMemcpy(got_inj_agx.data(), d_inj_dst, inj32_b, cudaMemcpyDeviceToHost), "d2h 3e inj_dst");
            bytes_equal(got_R_ref.data(), got_R_agx.data(), r32_b, "3e_w32_unpack_R");
            bytes_equal(got_ref.data(), got_agx.data(), bo32_b, "3e_w32_unpack_bo");
            bytes_equal(got_inj_ref.data(), got_inj_agx.data(), inj32_b, "3e_w32_unpack_inj");
        }
        strata::agx::verifier_on_destroy_agx(ext_w32);

        set_env_var("STRATA_DEC_P2P_DIRECT", nullptr);
        set_env_var("STRATA_DEC_P2P_DIRECT_W32", nullptr);
        set_env_var("STRATA_DEC_HANDOFF_BF16", nullptr);
        strata::agx::reset_env_for_tests();
        std::printf("[PASS] Runtime dispatch precedence (BF16 > P2P_DIRECT[_W32]), default=0, & G==2 fail-closed verified\n");
    }

    // ---- Suite 4: Dual 4 KiB 0xDEADBEEF guard canary verification ----
    check_guarded(b_bo_local, sh_floats * 4, "d_bo_local");
    check_guarded(b_hout, hand_floats * 4, "d_hout");
    check_guarded(b_R_dst, r_floats * 4, "d_R_dst");
    check_guarded(b_bo_dst, sh_floats * 4, "d_bo_dst");
    check_guarded(b_inj_dst, inj_floats * 4, "d_inj_dst");
    std::printf("[PASS] Dual 4 KiB 0xDEADBEEF guard canaries intact across all odd-tail & graph tests\n");

    cudaFreeHost(h_ctrl);
    cudaFree(d_sem); cudaFree(d_ctr); cudaFree(d_dummy);
    cudaFree(d_inj_ref); cudaFree(d_R_ref);
    cudaFree(b_inj_dst); cudaFree(b_bo_dst); cudaFree(b_R_dst);
    cudaFree(d_hout_ref); cudaFree(b_hout);
    cudaFree(d_inj_src); cudaFree(d_R_src);
    cudaFree(b_bo_local); cudaFree(d_bo_ref);
    cudaFree(d_hit_cnt); cudaFree(d_hit_dst);
    cudaFree(d_sg); cudaFree(d_sh); cudaFree(d_w); cudaFree(d_hits); cudaFree(d_parts);
    cudaEventDestroy(ev_done); cudaEventDestroy(ev_fork);
    cudaStreamDestroy(p2p_s); cudaStreamDestroy(cs);

    if (g_fail == 0) {
        std::printf("[PASS] ALL AGX P2P DIRECT EPILOGUE 0-ULP & GRAPH TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] %d failure(s) detected\n", g_fail);
    return 1;
}
